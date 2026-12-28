//! Enrollment with an enrollment token, and device access tokens.
//!
//! A managed device joins its organization with `POST /device/v1/enroll`:
//! the enrollment token from the managed configuration, the device's public
//! key, and a proof (a compact ES256 JWS signed with the device key) that
//! binds the request to that key. It then gets short-lived access tokens
//! from `POST /device/v1/token` with an assertion (an ES256 JWT, again
//! signed with the device key). There is no refresh token: the device key is
//! the long-lived secret, and access tokens live in memory only.
//!
//! The enrollment token, proofs, assertions and access tokens are never
//! logged: the types that carry them redact them from `Debug`.

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use nodea_p2p::keystore::{sha256, DeviceKey};
use nodea_p2p::secret::write_private;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;

/// The enrollment state, in the data dir.
pub const ENROLLMENT_FILE: &str = "enrollment.json";

/// How long a proof or an assertion is valid for.
pub const JWT_LIFETIME_SECS: u64 = 60;

/// An access token this close to its expiry is replaced before use.
pub const TOKEN_REFRESH_MARGIN: Duration = Duration::from_secs(60);

/// The first wait while the device waits for approval, and the longest.
const PENDING_FIRST: Duration = Duration::from_secs(30);
const PENDING_MAX: Duration = Duration::from_secs(600);

/// How long to wait before the `attempt`th poll (0-based) while the device
/// is pending: 30 seconds, doubling, at most 10 minutes.
pub fn pending_backoff(attempt: u32) -> Duration {
    let factor = 1u64.checked_shl(attempt).unwrap_or(u64::MAX);
    PENDING_FIRST
        .checked_mul(u32::try_from(factor).unwrap_or(u32::MAX))
        .map_or(PENDING_MAX, |d| d.min(PENDING_MAX))
}

/// Whether the organization approved the device yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EnrollmentStatus {
    Active,
    Pending,
}

/// What enrolling told the device, kept in `enrollment.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Enrollment {
    pub device_id: String,
    pub org_id: String,
    pub org_name: String,
    pub status: EnrollmentStatus,
}

impl Enrollment {
    /// The state stored in `dir`, or None if the device never enrolled.
    pub fn load(dir: &Path) -> io::Result<Option<Self>> {
        match std::fs::read(dir.join(ENROLLMENT_FILE)) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    pub fn save(&self, dir: &Path) -> io::Result<()> {
        let json = serde_json::to_vec_pretty(self).map_err(io::Error::other)?;
        write_private(&dir.join(ENROLLMENT_FILE), &json)
    }

    /// Forget the enrollment (a missing file is not an error).
    pub fn remove(dir: &Path) -> io::Result<()> {
        match std::fs::remove_file(dir.join(ENROLLMENT_FILE)) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }
}

/// Why enrolling or getting an access token failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnrollError {
    /// 400 `invalid_request`: the body or the proof is malformed (with the
    /// server's message).
    InvalidRequest(String),
    /// 401 `invalid_enrollment_token`: unknown or revoked token.
    InvalidEnrollmentToken,
    /// 403 `enrollment_token_expired`.
    EnrollmentTokenExpired,
    /// 403 `enrollment_token_exhausted`: its use limit is reached.
    EnrollmentTokenExhausted,
    /// 403 `device_revoked`: an administrator removed this device.
    DeviceRevoked,
    /// 409 `device_key_mismatch`: this device id is enrolled with another key.
    DeviceKeyMismatch,
    /// 429 `rate_limited`, with the server's `Retry-After`.
    RateLimited { retry_after: Option<Duration> },
    /// 401 `invalid_assertion`: bad signature, unknown device, expired or
    /// replayed assertion.
    InvalidAssertion,
    /// 403 `device_pending`: waiting for approval; keep polling.
    DevicePending,
    /// 403 `device_archived`: handled like pending.
    DeviceArchived,
    /// 503 `device_tokens_unavailable`: the server cannot sign tokens now.
    TokensUnavailable { retry_after: Option<Duration> },
    /// 404: managed enrollment is not enabled on this server.
    NotEnabled,
    /// The server could not be reached, or its answer could not be read.
    Network(String),
    /// A status or code this client does not know.
    Unexpected { status: u16, code: Option<String> },
    /// The device key could not sign.
    Signing(String),
}

impl EnrollError {
    /// How long the server asked to wait, for the codes that carry it.
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::RateLimited { retry_after } | Self::TokensUnavailable { retry_after } => {
                *retry_after
            }
            _ => None,
        }
    }
}

impl fmt::Display for EnrollError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(m) => write!(f, "invalid_request: {m}"),
            Self::InvalidEnrollmentToken => f.write_str("invalid_enrollment_token"),
            Self::EnrollmentTokenExpired => f.write_str("enrollment_token_expired"),
            Self::EnrollmentTokenExhausted => f.write_str("enrollment_token_exhausted"),
            Self::DeviceRevoked => f.write_str("device_revoked"),
            Self::DeviceKeyMismatch => f.write_str("device_key_mismatch"),
            Self::RateLimited { retry_after } => {
                write!(f, "rate_limited (retry after {retry_after:?})")
            }
            Self::InvalidAssertion => f.write_str("invalid_assertion"),
            Self::DevicePending => f.write_str("device_pending"),
            Self::DeviceArchived => f.write_str("device_archived"),
            Self::TokensUnavailable { retry_after } => {
                write!(f, "device_tokens_unavailable (retry after {retry_after:?})")
            }
            Self::NotEnabled => f.write_str("managed enrollment is not enabled on the server"),
            Self::Network(e) => write!(f, "network error: {e}"),
            Self::Unexpected { status, code } => {
                write!(f, "unexpected answer: HTTP {status}, code {code:?}")
            }
            Self::Signing(e) => write!(f, "device key signing failed: {e}"),
        }
    }
}

impl std::error::Error for EnrollError {}

/// What the device says about itself when it enrolls.
#[derive(Clone, Debug, Default)]
pub struct DeviceFacts {
    /// The email from the managed configuration. A label, not a proof.
    pub claimed_user_email: Option<String>,
    pub hostname: Option<String>,
    pub app_version: String,
    pub hardware_serial: Option<String>,
}

/// A device access token, held in memory only.
#[derive(Clone)]
pub struct AccessToken {
    token: String,
    expires_at: Instant,
}

impl AccessToken {
    /// The bearer token, for an `authorization` header.
    pub fn secret(&self) -> &str {
        &self.token
    }

    pub fn expires_at(&self) -> Instant {
        self.expires_at
    }
}

impl fmt::Debug for AccessToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AccessToken")
            .field("token", &"<redacted>")
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

#[derive(Serialize)]
struct EnrollBody<'a> {
    enrollment_token: &'a str,
    device_id: &'a str,
    public_key: String,
    key_storage: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    claimed_user_email: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hostname: Option<&'a str>,
    os: &'a str,
    arch: &'a str,
    app_version: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    hardware_serial: Option<&'a str>,
    proof: String,
}

impl fmt::Debug for EnrollBody<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnrollBody")
            .field("enrollment_token", &"<redacted>")
            .field("device_id", &self.device_id)
            .field("key_storage", &self.key_storage)
            .field("claimed_user_email", &self.claimed_user_email)
            .field("hostname", &self.hostname)
            .field("os", &self.os)
            .field("arch", &self.arch)
            .field("app_version", &self.app_version)
            .field("proof", &"<redacted>")
            .finish_non_exhaustive()
    }
}

#[derive(Serialize)]
struct TokenBody<'a> {
    assertion: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    claimed_user_email: Option<&'a str>,
    app_version: &'a str,
}

impl fmt::Debug for TokenBody<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TokenBody")
            .field("assertion", &"<redacted>")
            .field("claimed_user_email", &self.claimed_user_email)
            .field("app_version", &self.app_version)
            .finish()
    }
}

#[derive(Serialize)]
struct Claims<'a> {
    iss: &'a str,
    sub: &'a str,
    aud: &'a str,
    iat: u64,
    exp: u64,
    jti: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    tok: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    spk: Option<String>,
}

#[derive(Deserialize)]
struct EnrollResponse {
    device_id: String,
    org_id: String,
    org_name: String,
    status: EnrollmentStatus,
}

#[derive(Deserialize)]
struct TokenResponse {
    access_token: String,
    expires_in: u64,
}

#[derive(Deserialize, Default)]
struct ErrorBody {
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    message: Option<String>,
}

/// Enrolls this device and gets its access tokens.
pub struct DeviceAuth {
    api_base: String,
    device_id: String,
    key: Arc<DeviceKey>,
    http: reqwest::Client,
    cache: Mutex<Option<AccessToken>>,
}

impl DeviceAuth {
    /// `api_base` is the backend's base URL, without `/device/v1`.
    pub fn new(api_base: &str, device_id: &str, key: Arc<DeviceKey>) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_default();
        Self {
            api_base: api_base.trim_end_matches('/').to_string(),
            device_id: device_id.to_string(),
            key,
            http,
            cache: Mutex::new(None),
        }
    }

    pub fn device_id(&self) -> &str {
        &self.device_id
    }

    pub fn enroll_url(&self) -> String {
        format!("{}/device/v1/enroll", self.api_base)
    }

    pub fn token_url(&self) -> String {
        format!("{}/device/v1/token", self.api_base)
    }

    /// Enroll with `enrollment_token`. A device that enrolled before with the
    /// same key gets its current state back.
    pub async fn enroll(
        &self,
        enrollment_token: &str,
        facts: &DeviceFacts,
    ) -> Result<Enrollment, EnrollError> {
        let body = EnrollBody {
            enrollment_token,
            device_id: &self.device_id,
            public_key: URL_SAFE_NO_PAD.encode(self.key.spki_der()),
            key_storage: self.key.key_storage(),
            claimed_user_email: facts.claimed_user_email.as_deref(),
            hostname: facts.hostname.as_deref(),
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            app_version: &facts.app_version,
            hardware_serial: facts.hardware_serial.as_deref(),
            proof: self.proof(enrollment_token)?,
        };
        let response = self.post(&self.enroll_url(), &body).await?;
        let r: EnrollResponse = read_json(response).await?;
        Ok(Enrollment {
            device_id: r.device_id,
            org_id: r.org_id,
            org_name: r.org_name,
            status: r.status,
        })
    }

    /// A device access token good for at least another minute: the cached
    /// one, or a new one from the token endpoint.
    pub async fn access_token(
        &self,
        claimed_user_email: Option<&str>,
        app_version: &str,
    ) -> Result<AccessToken, EnrollError> {
        let mut cache = self.cache.lock().await;
        if let Some(token) = cache.as_ref() {
            if token.expires_at > Instant::now() + TOKEN_REFRESH_MARGIN {
                return Ok(token.clone());
            }
        }
        *cache = None;
        let body = TokenBody {
            assertion: self.assertion()?,
            claimed_user_email,
            app_version,
        };
        let response = self.post(&self.token_url(), &body).await?;
        let r: TokenResponse = read_json(response).await?;
        let token = AccessToken {
            token: r.access_token,
            expires_at: Instant::now() + Duration::from_secs(r.expires_in),
        };
        *cache = Some(token.clone());
        Ok(token)
    }

    /// Drop the cached access token, e.g. after the backend refused it.
    pub async fn invalidate(&self) {
        *self.cache.lock().await = None;
    }

    async fn post<B: Serialize>(
        &self,
        url: &str,
        body: &B,
    ) -> Result<reqwest::Response, EnrollError> {
        let response = self
            .http
            .post(url)
            .json(body)
            .send()
            .await
            .map_err(|e| EnrollError::Network(e.without_url().to_string()))?;
        if response.status().is_success() {
            return Ok(response);
        }
        let status = response.status().as_u16();
        let retry_after = response
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(Duration::from_secs);
        let body: ErrorBody = response.json().await.unwrap_or_default();
        Err(error_from(status, retry_after, body))
    }

    /// The enroll proof: binds the request to the enrollment token and to
    /// this device's key.
    fn proof(&self, enrollment_token: &str) -> Result<String, EnrollError> {
        let aud = self.enroll_url();
        let tok = URL_SAFE_NO_PAD.encode(sha256(enrollment_token.as_bytes()));
        let spk = URL_SAFE_NO_PAD.encode(self.key.spki_sha256());
        self.sign_jwt(&aud, Some(tok), Some(spk))
    }

    /// The token endpoint's assertion.
    fn assertion(&self) -> Result<String, EnrollError> {
        self.sign_jwt(&self.token_url(), None, None)
    }

    fn sign_jwt(
        &self,
        aud: &str,
        tok: Option<String>,
        spk: Option<String>,
    ) -> Result<String, EnrollError> {
        let iat = now_secs();
        let claims = Claims {
            iss: &self.device_id,
            sub: &self.device_id,
            aud,
            iat,
            exp: iat + JWT_LIFETIME_SECS,
            jti: new_jti(),
            tok,
            spk,
        };
        let header = URL_SAFE_NO_PAD.encode(br#"{"alg":"ES256","typ":"JWT"}"#);
        let payload = URL_SAFE_NO_PAD
            .encode(serde_json::to_vec(&claims).map_err(|e| EnrollError::Signing(e.to_string()))?);
        let signing_input = format!("{header}.{payload}");
        let der = self
            .key
            .sign(signing_input.as_bytes())
            .map_err(|e| EnrollError::Signing(e.to_string()))?;
        let raw = der_to_raw_p256(&der)
            .ok_or_else(|| EnrollError::Signing("unexpected signature encoding".into()))?;
        Ok(format!("{signing_input}.{}", URL_SAFE_NO_PAD.encode(raw)))
    }
}

impl fmt::Debug for DeviceAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceAuth")
            .field("api_base", &self.api_base)
            .field("device_id", &self.device_id)
            .field("key", &self.key)
            .finish_non_exhaustive()
    }
}

fn error_from(status: u16, retry_after: Option<Duration>, body: ErrorBody) -> EnrollError {
    match body.error.as_deref() {
        Some("invalid_request") => EnrollError::InvalidRequest(body.message.unwrap_or_default()),
        Some("invalid_enrollment_token") => EnrollError::InvalidEnrollmentToken,
        Some("enrollment_token_expired") => EnrollError::EnrollmentTokenExpired,
        Some("enrollment_token_exhausted") => EnrollError::EnrollmentTokenExhausted,
        Some("device_revoked") => EnrollError::DeviceRevoked,
        Some("device_key_mismatch") => EnrollError::DeviceKeyMismatch,
        Some("rate_limited") => EnrollError::RateLimited { retry_after },
        Some("invalid_assertion") => EnrollError::InvalidAssertion,
        Some("device_pending") => EnrollError::DevicePending,
        Some("device_archived") => EnrollError::DeviceArchived,
        Some("device_tokens_unavailable") => EnrollError::TokensUnavailable { retry_after },
        _ if status == 404 => EnrollError::NotEnabled,
        _ if status == 429 => EnrollError::RateLimited { retry_after },
        code => EnrollError::Unexpected {
            status,
            code: code.map(str::to_string),
        },
    }
}

async fn read_json<T: serde::de::DeserializeOwned>(
    response: reqwest::Response,
) -> Result<T, EnrollError> {
    let status = response.status().as_u16();
    let bytes = response
        .bytes()
        .await
        .map_err(|e| EnrollError::Network(e.without_url().to_string()))?;
    serde_json::from_slice(&bytes).map_err(|_| EnrollError::Unexpected { status, code: None })
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// 128 random bits, base64url.
fn new_jti() -> String {
    use ring::rand::SecureRandom;
    let mut b = [0u8; 16];
    ring::rand::SystemRandom::new()
        .fill(&mut b)
        .expect("the OS random number generator");
    URL_SAFE_NO_PAD.encode(b)
}

/// An ASN.1 DER ECDSA P-256 signature (`SEQUENCE { INTEGER r, INTEGER s }`)
/// as the 64-byte `r || s` a JWS carries.
fn der_to_raw_p256(der: &[u8]) -> Option<[u8; 64]> {
    fn integer(input: &[u8]) -> Option<(&[u8], &[u8])> {
        let (&tag, rest) = input.split_first()?;
        let (&len, rest) = rest.split_first()?;
        if tag != 0x02 || len & 0x80 != 0 || rest.len() < len as usize {
            return None;
        }
        Some(rest.split_at(len as usize))
    }
    fn put(out: &mut [u8], value: &[u8]) -> Option<()> {
        let value = match value.iter().position(|&b| b != 0) {
            Some(start) => &value[start..],
            None => &[],
        };
        if value.len() > out.len() {
            return None;
        }
        let start = out.len() - value.len();
        out[start..].copy_from_slice(value);
        Some(())
    }
    let (&tag, rest) = der.split_first()?;
    let (&len, body) = rest.split_first()?;
    if tag != 0x30 || len & 0x80 != 0 || body.len() != len as usize {
        return None;
    }
    let (r, rest) = integer(body)?;
    let (s, rest) = integer(rest)?;
    if !rest.is_empty() {
        return None;
    }
    let mut out = [0u8; 64];
    put(&mut out[..32], r)?;
    put(&mut out[32..], s)?;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{HeaderMap, StatusCode};
    use axum::response::IntoResponse;
    use serde_json::{json, Value};
    use std::collections::VecDeque;
    use std::sync::Mutex as StdMutex;

    const TOKEN: &str = "nde_secret_enrollment_token";
    const DEVICE: &str = "7b0c0000-0000-4000-8000-000000000001";

    /// A canned answer: status, headers, body.
    type Answer = (u16, Vec<(&'static str, String)>, Value);

    #[derive(Default)]
    struct Mock {
        answers: StdMutex<VecDeque<Answer>>,
        requests: StdMutex<Vec<(String, Value)>>,
    }

    impl Mock {
        fn requests(&self) -> Vec<(String, Value)> {
            self.requests.lock().unwrap().clone()
        }
    }

    /// A server that answers every POST with the next canned answer (the
    /// last one repeats) and records path and body.
    async fn serve(answers: Vec<Answer>) -> (String, Arc<Mock>) {
        let mock = Arc::new(Mock {
            answers: StdMutex::new(answers.into()),
            requests: StdMutex::default(),
        });
        let state = mock.clone();
        let app = axum::Router::new().fallback(move |uri: axum::http::Uri, body: String| {
            let mock = state.clone();
            async move {
                mock.requests
                    .lock()
                    .unwrap()
                    .push((uri.path().to_string(), serde_json::from_str(&body).unwrap()));
                let mut answers = mock.answers.lock().unwrap();
                let (status, headers, body) = if answers.len() > 1 {
                    answers.pop_front().unwrap()
                } else {
                    answers.front().cloned().unwrap()
                };
                let mut map = HeaderMap::new();
                map.insert("content-type", "application/json".parse().unwrap());
                for (name, value) in headers {
                    map.insert(name, value.parse().unwrap());
                }
                (StatusCode::from_u16(status).unwrap(), map, body.to_string()).into_response()
            }
        });
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(
            axum::Server::from_tcp(listener)
                .unwrap()
                .serve(app.into_make_service()),
        );
        (format!("http://{addr}"), mock)
    }

    fn auth(base: &str) -> DeviceAuth {
        DeviceAuth::new(base, DEVICE, Arc::new(DeviceKey::ephemeral()))
    }

    fn facts() -> DeviceFacts {
        DeviceFacts {
            claimed_user_email: Some("ana@example.com".into()),
            hostname: Some("ANA-MBP".into()),
            app_version: "0.9.3".into(),
            hardware_serial: None,
        }
    }

    fn enrolled(status: &str) -> Value {
        json!({"device_id": DEVICE, "org_id": "org-1", "org_name": "Acme", "status": status})
    }

    fn error(code: &str) -> Value {
        json!({"error": code, "message": "m"})
    }

    fn decode_part(part: &str) -> Value {
        serde_json::from_slice(&URL_SAFE_NO_PAD.decode(part).unwrap()).unwrap()
    }

    /// Verifies a compact ES256 JWS with the `p256` crate (not ring, which
    /// signed it) and returns its header and claims.
    fn verify_es256(jws: &str, spki_der: &[u8]) -> (Value, Value) {
        use p256::ecdsa::signature::Verifier;
        let parts: Vec<&str> = jws.split('.').collect();
        assert_eq!(parts.len(), 3);
        let point = &spki_der[spki_der.len() - 65..];
        let key = p256::ecdsa::VerifyingKey::from_sec1_bytes(point).unwrap();
        let signature =
            p256::ecdsa::Signature::from_slice(&URL_SAFE_NO_PAD.decode(parts[2]).unwrap()).unwrap();
        key.verify(format!("{}.{}", parts[0], parts[1]).as_bytes(), &signature)
            .expect("a valid ES256 signature");
        (decode_part(parts[0]), decode_part(parts[1]))
    }

    #[test]
    fn pending_backoff_doubles_from_30_seconds_to_10_minutes() {
        let secs: Vec<u64> = (0..8).map(|a| pending_backoff(a).as_secs()).collect();
        assert_eq!(secs, [30, 60, 120, 240, 480, 600, 600, 600]);
        assert_eq!(pending_backoff(u32::MAX), PENDING_MAX);
        assert_eq!(pending_backoff(64), PENDING_MAX);
    }

    #[test]
    fn der_signatures_become_raw_r_s() {
        // Short r (leading zeros dropped in DER) and s with a sign byte.
        let mut der = vec![0x30, 0x00, 0x02, 0x02, 0x01, 0x02, 0x02, 0x21, 0x00];
        der.extend([0xffu8; 32]);
        der[1] = (der.len() - 2) as u8;
        let raw = der_to_raw_p256(&der).unwrap();
        assert_eq!(&raw[..30], &[0u8; 30]);
        assert_eq!(&raw[30..32], &[1, 2]);
        assert_eq!(&raw[32..], &[0xffu8; 32]);
        assert!(der_to_raw_p256(&der[..der.len() - 1]).is_none());
        assert!(der_to_raw_p256(&[0x31, 0x00]).is_none());
    }

    #[test]
    fn many_signatures_convert_and_verify() {
        // Some of these have an r or s shorter than 32 bytes in DER.
        use p256::ecdsa::signature::Verifier;
        let key = DeviceKey::ephemeral();
        let verifier = p256::ecdsa::VerifyingKey::from_sec1_bytes(&key.spki_der()[26..]).unwrap();
        for i in 0..512u32 {
            let message = i.to_be_bytes();
            let raw = der_to_raw_p256(&key.sign(&message).unwrap()).unwrap();
            let signature = p256::ecdsa::Signature::from_slice(&raw).unwrap();
            verifier.verify(&message, &signature).unwrap();
        }
    }

    #[test]
    fn the_proof_verifies_with_an_independent_es256_verifier() {
        let auth = auth("https://api.example.com/");
        let proof = auth.proof(TOKEN).unwrap();
        let (header, claims) = verify_es256(&proof, auth.key.spki_der());
        assert_eq!(header["alg"], "ES256");
        assert_eq!(claims["iss"], DEVICE);
        assert_eq!(claims["sub"], DEVICE);
        assert_eq!(claims["aud"], "https://api.example.com/device/v1/enroll");
        let (iat, exp) = (
            claims["iat"].as_u64().unwrap(),
            claims["exp"].as_u64().unwrap(),
        );
        assert!(exp > iat && exp - iat <= 60);
        assert!(iat.abs_diff(now_secs()) <= 5);
        assert_eq!(
            claims["tok"],
            URL_SAFE_NO_PAD.encode(sha256(TOKEN.as_bytes()))
        );
        assert_eq!(
            claims["spk"],
            URL_SAFE_NO_PAD.encode(sha256(auth.key.spki_der()))
        );
        assert!(!proof.contains(TOKEN));
        // A unique jti per proof.
        let (_, again) = verify_es256(&auth.proof(TOKEN).unwrap(), auth.key.spki_der());
        assert_ne!(claims["jti"], again["jti"]);
    }

    #[test]
    fn the_assertion_verifies_and_has_no_proof_claims() {
        let auth = auth("https://api.example.com");
        let (_, claims) = verify_es256(&auth.assertion().unwrap(), auth.key.spki_der());
        assert_eq!(claims["iss"], DEVICE);
        assert_eq!(claims["sub"], DEVICE);
        assert_eq!(claims["aud"], "https://api.example.com/device/v1/token");
        assert!(claims["exp"].as_u64().unwrap() - claims["iat"].as_u64().unwrap() <= 60);
        assert!(claims["jti"].as_str().is_some_and(|j| !j.is_empty()));
        assert!(claims.get("tok").is_none() && claims.get("spk").is_none());
    }

    #[tokio::test]
    async fn enroll_sends_the_body_and_a_proof_bound_to_it() {
        let (base, mock) = serve(vec![(201, vec![], enrolled("active"))]).await;
        let auth = auth(&base);
        let enrollment = auth.enroll(TOKEN, &facts()).await.unwrap();
        assert_eq!(
            enrollment,
            Enrollment {
                device_id: DEVICE.into(),
                org_id: "org-1".into(),
                org_name: "Acme".into(),
                status: EnrollmentStatus::Active,
            }
        );
        let requests = mock.requests();
        let (path, body) = &requests[0];
        assert_eq!(path, "/device/v1/enroll");
        assert_eq!(body["enrollment_token"], TOKEN);
        assert_eq!(body["device_id"], DEVICE);
        assert_eq!(body["key_storage"], "ephemeral");
        assert_eq!(body["claimed_user_email"], "ana@example.com");
        assert_eq!(body["hostname"], "ANA-MBP");
        assert_eq!(body["os"], std::env::consts::OS);
        assert_eq!(body["arch"], std::env::consts::ARCH);
        assert_eq!(body["app_version"], "0.9.3");
        assert!(body.get("hardware_serial").is_none());
        let spki = URL_SAFE_NO_PAD
            .decode(body["public_key"].as_str().unwrap())
            .unwrap();
        assert_eq!(spki, auth.key.spki_der());
        let (_, claims) = verify_es256(body["proof"].as_str().unwrap(), &spki);
        assert_eq!(claims["aud"], format!("{base}/device/v1/enroll"));
        assert_eq!(
            claims["tok"],
            URL_SAFE_NO_PAD.encode(sha256(
                body["enrollment_token"].as_str().unwrap().as_bytes()
            ))
        );
        assert_eq!(claims["spk"], URL_SAFE_NO_PAD.encode(sha256(&spki)));
    }

    #[tokio::test]
    async fn enroll_success_statuses() {
        for (status, state, want) in [
            (201, "active", EnrollmentStatus::Active),
            (202, "pending", EnrollmentStatus::Pending),
            (200, "active", EnrollmentStatus::Active),
            (200, "pending", EnrollmentStatus::Pending),
        ] {
            let (base, _) = serve(vec![(status, vec![], enrolled(state))]).await;
            let got = auth(&base).enroll(TOKEN, &facts()).await.unwrap();
            assert_eq!(got.status, want, "{status} {state}");
        }
    }

    #[tokio::test]
    async fn every_error_code_maps_to_its_variant() {
        let retry = || vec![("retry-after", "7".to_string())];
        let seven = Some(Duration::from_secs(7));
        type Case = (u16, Vec<(&'static str, String)>, Value, EnrollError);
        let cases: Vec<Case> = vec![
            (
                400,
                vec![],
                error("invalid_request"),
                EnrollError::InvalidRequest("m".into()),
            ),
            (
                401,
                vec![],
                error("invalid_enrollment_token"),
                EnrollError::InvalidEnrollmentToken,
            ),
            (
                403,
                vec![],
                error("enrollment_token_expired"),
                EnrollError::EnrollmentTokenExpired,
            ),
            (
                403,
                vec![],
                error("enrollment_token_exhausted"),
                EnrollError::EnrollmentTokenExhausted,
            ),
            (
                403,
                vec![],
                error("device_revoked"),
                EnrollError::DeviceRevoked,
            ),
            (
                409,
                vec![],
                error("device_key_mismatch"),
                EnrollError::DeviceKeyMismatch,
            ),
            (
                429,
                retry(),
                error("rate_limited"),
                EnrollError::RateLimited { retry_after: seven },
            ),
            (
                429,
                vec![],
                json!({}),
                EnrollError::RateLimited { retry_after: None },
            ),
            (
                401,
                vec![],
                error("invalid_assertion"),
                EnrollError::InvalidAssertion,
            ),
            (
                403,
                vec![],
                error("device_pending"),
                EnrollError::DevicePending,
            ),
            (
                403,
                vec![],
                error("device_archived"),
                EnrollError::DeviceArchived,
            ),
            (
                503,
                retry(),
                error("device_tokens_unavailable"),
                EnrollError::TokensUnavailable { retry_after: seven },
            ),
            (
                404,
                vec![],
                json!({"detail": "Not Found"}),
                EnrollError::NotEnabled,
            ),
            (
                500,
                vec![],
                json!({}),
                EnrollError::Unexpected {
                    status: 500,
                    code: None,
                },
            ),
            (
                403,
                vec![],
                error("something_new"),
                EnrollError::Unexpected {
                    status: 403,
                    code: Some("something_new".into()),
                },
            ),
        ];
        for (status, headers, body, want) in cases {
            let (base, _) = serve(vec![(status, headers.clone(), body.clone())]).await;
            let auth = auth(&base);
            let enroll = auth.enroll(TOKEN, &facts()).await.unwrap_err();
            assert_eq!(enroll, want, "enroll: {status} {body}");
            let token = auth.access_token(None, "0.9.3").await.unwrap_err();
            assert_eq!(token, want, "token: {status} {body}");
        }
    }

    #[test]
    fn retry_after_is_exposed_for_the_codes_that_carry_it() {
        let d = Some(Duration::from_secs(3));
        assert_eq!(EnrollError::RateLimited { retry_after: d }.retry_after(), d);
        assert_eq!(
            EnrollError::TokensUnavailable { retry_after: d }.retry_after(),
            d
        );
        assert_eq!(EnrollError::DevicePending.retry_after(), None);
    }

    #[tokio::test]
    async fn an_unreachable_server_is_a_network_error() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        let auth = auth(&base);
        assert!(matches!(
            auth.enroll(TOKEN, &facts()).await,
            Err(EnrollError::Network(_))
        ));
        assert!(matches!(
            auth.access_token(None, "1").await,
            Err(EnrollError::Network(_))
        ));
    }

    #[tokio::test]
    async fn a_success_with_an_unreadable_body_is_unexpected() {
        let (base, _) = serve(vec![(201, vec![], json!({"status": "weird"}))]).await;
        assert_eq!(
            auth(&base).enroll(TOKEN, &facts()).await,
            Err(EnrollError::Unexpected {
                status: 201,
                code: None
            })
        );
    }

    #[tokio::test]
    async fn access_token_sends_an_assertion_and_caches_the_token() {
        let (base, mock) = serve(vec![(
            200,
            vec![],
            json!({"access_token": "device-access-1", "expires_in": 900}),
        )])
        .await;
        let auth = auth(&base);
        let first = auth
            .access_token(Some("ana@example.com"), "0.9.3")
            .await
            .unwrap();
        let second = auth
            .access_token(Some("ana@example.com"), "0.9.3")
            .await
            .unwrap();
        assert_eq!(first.secret(), "device-access-1");
        assert_eq!(second.secret(), "device-access-1");
        let requests = mock.requests();
        assert_eq!(
            requests.len(),
            1,
            "the second call is served from the cache"
        );
        let (path, body) = &requests[0];
        assert_eq!(path, "/device/v1/token");
        assert_eq!(body["claimed_user_email"], "ana@example.com");
        assert_eq!(body["app_version"], "0.9.3");
        let (_, claims) = verify_es256(body["assertion"].as_str().unwrap(), auth.key.spki_der());
        assert_eq!(claims["aud"], format!("{base}/device/v1/token"));

        auth.invalidate().await;
        auth.access_token(None, "0.9.3").await.unwrap();
        assert_eq!(mock.requests().len(), 2, "invalidate drops the cache");
        assert!(mock.requests()[1].1.get("claimed_user_email").is_none());
    }

    #[tokio::test]
    async fn a_token_within_a_minute_of_expiry_is_replaced() {
        let (base, mock) = serve(vec![
            (
                200,
                vec![],
                json!({"access_token": "short", "expires_in": 60}),
            ),
            (
                200,
                vec![],
                json!({"access_token": "long", "expires_in": 900}),
            ),
        ])
        .await;
        let auth = auth(&base);
        assert_eq!(
            auth.access_token(None, "1").await.unwrap().secret(),
            "short"
        );
        assert_eq!(auth.access_token(None, "1").await.unwrap().secret(), "long");
        assert_eq!(auth.access_token(None, "1").await.unwrap().secret(), "long");
        assert_eq!(mock.requests().len(), 2);
        // Each request carries a fresh assertion.
        let jtis: Vec<Value> = mock
            .requests()
            .iter()
            .map(|(_, b)| {
                verify_es256(b["assertion"].as_str().unwrap(), auth.key.spki_der()).1["jti"].clone()
            })
            .collect();
        assert_ne!(jtis[0], jtis[1]);
    }

    #[tokio::test]
    async fn a_failed_refresh_leaves_no_stale_token() {
        let (base, _) = serve(vec![
            (
                200,
                vec![],
                json!({"access_token": "short", "expires_in": 30}),
            ),
            (403, vec![], error("device_revoked")),
        ])
        .await;
        let auth = auth(&base);
        auth.access_token(None, "1").await.unwrap();
        assert_eq!(
            auth.access_token(None, "1").await.unwrap_err(),
            EnrollError::DeviceRevoked
        );
        assert!(auth.cache.lock().await.is_none());
    }

    #[test]
    fn enrollment_state_round_trips_in_the_data_dir() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(Enrollment::load(dir.path()).unwrap(), None);
        let state = Enrollment {
            device_id: DEVICE.into(),
            org_id: "org-1".into(),
            org_name: "Acme".into(),
            status: EnrollmentStatus::Pending,
        };
        state.save(dir.path()).unwrap();
        let text = std::fs::read_to_string(dir.path().join(ENROLLMENT_FILE)).unwrap();
        assert!(text.contains("\"pending\""));
        assert_eq!(Enrollment::load(dir.path()).unwrap(), Some(state));
        Enrollment::remove(dir.path()).unwrap();
        Enrollment::remove(dir.path()).unwrap();
        assert_eq!(Enrollment::load(dir.path()).unwrap(), None);
        std::fs::write(dir.path().join(ENROLLMENT_FILE), "{").unwrap();
        assert!(Enrollment::load(dir.path()).is_err());
    }

    #[test]
    fn debug_output_redacts_tokens_proofs_and_assertions() {
        let auth = auth("https://api.example.com");
        let proof = auth.proof(TOKEN).unwrap();
        let enroll = EnrollBody {
            enrollment_token: TOKEN,
            device_id: DEVICE,
            public_key: URL_SAFE_NO_PAD.encode(auth.key.spki_der()),
            key_storage: "file",
            claimed_user_email: None,
            hostname: None,
            os: "linux",
            arch: "x86_64",
            app_version: "1",
            hardware_serial: None,
            proof: proof.clone(),
        };
        let shown = format!("{enroll:?}");
        assert!(!shown.contains(TOKEN) && !shown.contains(&proof), "{shown}");

        let assertion = auth.assertion().unwrap();
        let token_body = TokenBody {
            assertion: assertion.clone(),
            claimed_user_email: None,
            app_version: "1",
        };
        assert!(!format!("{token_body:?}").contains(&assertion));

        let access = AccessToken {
            token: "device-access-secret".into(),
            expires_at: Instant::now(),
        };
        assert!(!format!("{access:?}").contains("device-access-secret"));
        assert!(format!("{access:?}").contains("redacted"));
        assert!(!format!("{auth:?}").contains(&hex_of_pkcs8(&auth)));
    }

    fn hex_of_pkcs8(auth: &DeviceAuth) -> String {
        nodea_p2p::keystore::hex(auth.key.pkcs8_der())
    }
}
