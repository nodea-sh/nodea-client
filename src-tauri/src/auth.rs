//! Desktop sign-in through Nodea's own endpoints (SSO spec §13): password,
//! Google and SSO all end in a Nodea access token and a rotating refresh
//! token. Sessions an older build stored from Supabase keep working - they are
//! validated and refreshed against Supabase until the refresh fails, and the
//! user then signs in again here.

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::oneshot;
use tokio::time::timeout;

// Load Supabase configuration from environment variables (set at compile
// time). Only sessions stored by an older build still use it.
const SUPABASE_URL: &str = env!("SUPABASE_URL");
const SUPABASE_ANON_KEY: &str = env!("SUPABASE_ANON_KEY");
// Same REST API base URL the frontend's ApiClient uses (VITE_API_BASE_URL),
// forwarded to compile time by build.rs. It ends in `/site`.
const BACKEND_URL: &str = env!("VITE_API_BASE_URL");

#[derive(Debug)]
pub struct AuthResult {
    pub access_token: String,
    pub refresh_token: String,
}

/// The token response of `/v1/auth/password` and `/v1/auth/token` (§6.4).
#[derive(Debug, Deserialize)]
struct NodeaTokenResponse {
    access_token: String,
    refresh_token: String,
}

#[derive(Debug, Deserialize)]
struct SupabaseAuthResponse {
    access_token: String,
    refresh_token: String,
}

#[derive(Debug, Serialize)]
struct EmailPasswordRequest {
    email: String,
    password: String,
}

#[derive(Debug, Deserialize)]
struct SignupResponse {
    message: String,
    #[allow(dead_code)]
    email: String,
}

/// The backend's error body: `{"error": "...", "code": "..."}`.
#[derive(Debug, Default, Deserialize)]
struct ApiError {
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    code: Option<String>,
}

/// Plain words for a sign-in error code, the same wording as the web
/// console's (frontend/src/lib/nodeaLogin.ts in nodea).
pub fn error_message(code: &str) -> String {
    match code {
        "invalid_credentials" => "Invalid email or password.",
        "rate_limited" => "Too many attempts. Wait a minute and try again.",
        "auth_unavailable" => "Sign-in is unavailable right now. Please try again.",
        "invalid_request" => "Enter your work email.",
        "access_denied" => "Sign-in was cancelled.",
        "google_failed" => "Google sign-in failed. Please try again.",
        "account_deleted" => "This account was deleted.",
        "state_mismatch" => "Sign-in could not be verified. Please try again.",
        "invalid_grant" => "This sign-in link has expired. Please try again.",
        "sso_not_configured" | "sso_not_enabled" => "SSO isn't set up for this domain.",
        "sso_plan_required" => {
            "Your organization's plan doesn't include SSO. Ask an admin to upgrade."
        }
        "sso_domain_mismatch" => {
            "Your identity provider returned an email outside your organization's verified domains."
        }
        "sso_no_matching_group" => {
            "You aren't in a group that has access to Nodea. Ask your IT admin to add you."
        }
        "sso_account_in_other_organization" => {
            "This email already belongs to another Nodea organization."
        }
        "sso_account_inactive" => {
            "Your account in this organization was deactivated. Ask an admin to restore it."
        }
        "sso_email_missing" => {
            "Your identity provider didn't send an email address. Ask your IT admin to check the SSO setup."
        }
        "sso_groups_overage" => {
            "You are in too many groups for your identity provider to send them. Ask your IT admin to send only the groups assigned to Nodea."
        }
        "sso_link_failed" => {
            "Your Nodea account couldn't be linked to your company account. Please try again."
        }
        "sso_replayed_response" => "This sign-in response was already used. Please sign in again.",
        "sso_invalid_response" | "sso_token_exchange_failed" | "sso_idp_error"
        | "sso_idp_misconfigured" => {
            "Your identity provider's response couldn't be verified. Ask your IT admin to check the SSO setup."
        }
        "sso_idp_unavailable" | "sso_unavailable" => {
            "Your identity provider couldn't be reached. Please try again."
        }
        _ => "Sign-in failed. Please try again.",
    }
    .to_string()
}

/// An error answer from the backend as something to show the user. Never
/// includes the request, which may carry a password, code or token.
async fn api_error(response: reqwest::Response) -> String {
    let status = response.status();
    let body: ApiError = response.json().await.unwrap_or_default();
    match body.code.as_deref() {
        Some(code) if error_message(code) != error_message("") => error_message(code),
        _ => body
            .error
            .unwrap_or_else(|| format!("Sign-in failed (HTTP {})", status.as_u16())),
    }
}

async fn token_response(response: reqwest::Response) -> Result<AuthResult, String> {
    if !response.status().is_success() {
        return Err(api_error(response).await);
    }
    let body = response
        .json::<NodeaTokenResponse>()
        .await
        .map_err(|e| format!("Unexpected sign-in response: {}", e))?;
    Ok(AuthResult {
        access_token: body.access_token,
        refresh_token: body.refresh_token,
    })
}

/// Authenticate with email and password through `POST /v1/auth/password`.
pub async fn authenticate_email_password(
    email: String,
    password: String,
) -> Result<AuthResult, Box<dyn std::error::Error>> {
    Ok(password_sign_in(BACKEND_URL, email, password).await?)
}

async fn password_sign_in(
    api_base: &str,
    email: String,
    password: String,
) -> Result<AuthResult, String> {
    let response = reqwest::Client::new()
        .post(format!(
            "{}/v1/auth/password",
            api_base.trim_end_matches('/')
        ))
        .json(&EmailPasswordRequest { email, password })
        .send()
        .await
        .map_err(|e| format!("Could not reach Nodea: {}", e))?;
    token_response(response).await
}

/// Where the browser finally hands sign-in back to the app.
///
/// The scheme is the one already registered with the OS for invitation and
/// confirm-email links (`DEEP_LINK_SCHEME` in main.rs), which is why the app
/// needs no loopback listener: the OS hands the whole URL - fragment included -
/// straight to the running app.
pub const OAUTH_REDIRECT_URI: &str = "nodea://auth/callback";

/// Where the *backend* redirects the browser to, which is not the same thing.
///
/// A custom-scheme redirect never commits a document, so pointing the sign-in
/// at `nodea://` directly leaves the browser tab spinning on the identity
/// provider's page for as long as the user tolerates it, even though sign-in
/// succeeded. The backend serves a page at this path that forwards the query
/// (`code`, `state` or `error`) to the deep link and says the sign-in is done.
///
/// Derived from the API base URL rather than configured separately, so it is
/// automatically right for whichever backend this build points at - but that
/// URL must be on the backend's NODEA_AUTH_CLIENT_REDIRECTS, or the start
/// endpoints refuse it with `invalid_redirect_uri`.
fn desktop_callback_url(api_base: &str) -> String {
    format!(
        "{}/v1/auth/desktop-callback",
        api_base.trim_end_matches('/')
    )
}

/// How long to wait for the user to finish in the browser before giving up.
const OAUTH_TIMEOUT: Duration = Duration::from_secs(300);

/// The sign-in attempt currently waiting for a deep link, if any. A sign-in
/// starts in one thread (the Tauri command) and finishes in another (the OS
/// delivering the URL), so the two have to meet somewhere.
///
/// Tagged with an id because attempts overlap: a user who gives up, clicks
/// again and then finishes has two attempts in flight, and the first one's
/// timeout must not clear the second one's sender.
type PendingAttempt = Option<(u64, oneshot::Sender<String>)>;

fn pending_callback() -> &'static Mutex<PendingAttempt> {
    static PENDING: OnceLock<Mutex<PendingAttempt>> = OnceLock::new();
    PENDING.get_or_init(|| Mutex::new(None))
}

fn next_attempt_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Clear the pending attempt, but only if it is still the one we registered.
fn abandon_attempt(id: u64) {
    let mut pending = pending_callback()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    if matches!(*pending, Some((pending_id, _)) if pending_id == id) {
        *pending = None;
    }
}

/// Whether a deep link is an OAuth callback rather than an invitation or
/// confirm-email link, which the frontend router handles instead.
pub fn is_oauth_callback(url: &str) -> bool {
    url.starts_with(OAUTH_REDIRECT_URI)
}

/// Hands a deep link to the sign-in waiting for it.
///
/// Returns false when this is not an OAuth callback, or when nothing is
/// waiting for one, so the caller can forward the link to the frontend as
/// usual - a stale callback should not be mistaken for an invitation.
pub fn deliver_oauth_callback(url: &str) -> bool {
    if !is_oauth_callback(url) {
        return false;
    }

    let sender = pending_callback()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take();

    match sender {
        Some((_, tx)) => tx.send(url.to_string()).is_ok(),
        None => false,
    }
}

/// A PKCE code verifier: 43-128 unreserved characters, per RFC 7636.
fn generate_code_verifier() -> String {
    let mut bytes = [0u8; 32];
    rand::RngCore::fill_bytes(&mut rand::thread_rng(), &mut bytes);
    URL_SAFE_NO_PAD.encode(bytes)
}

/// Its S256 challenge - the only thing that travels through the browser, so an
/// intercepted authorization code is useless without the verifier this process
/// kept in memory.
fn code_challenge(verifier: &str) -> String {
    URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()))
}

/// The `state` this attempt expects back: random, so a callback from another
/// attempt (or another app) is refused.
fn generate_state() -> String {
    let mut bytes = [0u8; 16];
    rand::RngCore::fill_bytes(&mut rand::thread_rng(), &mut bytes);
    URL_SAFE_NO_PAD.encode(bytes)
}

/// One browser sign-in: the PKCE verifier and `state` stay in this process;
/// only the challenge and `state` travel.
pub struct BrowserAttempt {
    verifier: String,
    state: String,
    api_base: String,
}

impl BrowserAttempt {
    fn new(api_base: &str) -> Self {
        Self {
            verifier: generate_code_verifier(),
            state: generate_state(),
            api_base: api_base.trim_end_matches('/').to_string(),
        }
    }

    fn redirect_uri(&self) -> String {
        desktop_callback_url(&self.api_base)
    }

    /// Where the browser starts a Google sign-in (§6.2).
    fn google_start_url(&self) -> String {
        format!(
            "{}/v1/auth/google/start?redirect_uri={}&code_challenge={}&code_challenge_method=S256&state={}",
            self.api_base,
            urlencoding::encode(&self.redirect_uri()),
            urlencoding::encode(&code_challenge(&self.verifier)),
            urlencoding::encode(&self.state),
        )
    }

    /// Asks the backend where this email's identity provider is (§7.3).
    async fn sso_start(&self, email: &str) -> Result<String, String> {
        #[derive(Serialize)]
        struct Body<'a> {
            email: &'a str,
            redirect_uri: String,
            code_challenge: String,
            code_challenge_method: &'a str,
            state: &'a str,
        }
        #[derive(Deserialize)]
        struct Started {
            redirect_url: String,
        }
        let response = reqwest::Client::new()
            .post(format!("{}/v1/auth/sso/start", self.api_base))
            .json(&Body {
                email: email.trim(),
                redirect_uri: self.redirect_uri(),
                code_challenge: code_challenge(&self.verifier),
                code_challenge_method: "S256",
                state: &self.state,
            })
            .send()
            .await
            .map_err(|e| format!("Could not reach Nodea: {}", e))?;
        if !response.status().is_success() {
            return Err(api_error(response).await);
        }
        response
            .json::<Started>()
            .await
            .map(|s| s.redirect_url)
            .map_err(|e| format!("Unexpected SSO response: {}", e))
    }

    /// Finishes the sign-in from the deep link the callback page forwarded.
    async fn finish(&self, callback_url: &str) -> Result<AuthResult, String> {
        let code = parse_callback(callback_url, &self.state)?;
        exchange_code(&self.api_base, &code, &self.verifier).await
    }
}

/// Reads the deep link the backend's callback page forwards to:
/// `nodea://auth/callback?code=...&state=...` or `?error=...&state=...`.
/// A `state` other than this attempt's is refused before anything else, so a
/// stray or forged link can neither sign in nor show its error.
pub fn parse_callback(url: &str, expected_state: &str) -> Result<String, String> {
    let after_scheme = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let params: HashMap<String, String> = after_scheme
        .split(['?', '#'])
        .skip(1)
        .flat_map(|section| section.split('&'))
        .filter_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            let value = urlencoding::decode(&value.replace('+', " "))
                .ok()?
                .into_owned();
            Some((key.to_string(), value))
        })
        .collect();

    if params.get("state").map(String::as_str) != Some(expected_state) {
        return Err(error_message("state_mismatch"));
    }
    if let Some(error) = params.get("error") {
        return Err(error_message(error));
    }
    match params.get("code") {
        Some(code) if !code.is_empty() => Ok(code.clone()),
        _ => Err("Sign-in was cancelled or returned no credentials".to_string()),
    }
}

/// Trades the one-time code for a session (§6.4). The verifier never left
/// this process, which is what proves the exchange belongs to the sign-in
/// that started it.
async fn exchange_code(api_base: &str, code: &str, verifier: &str) -> Result<AuthResult, String> {
    let response = reqwest::Client::new()
        .post(format!("{}/v1/auth/token", api_base.trim_end_matches('/')))
        .json(&serde_json::json!({
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": verifier,
        }))
        .send()
        .await
        .map_err(|e| format!("Could not reach Nodea: {}", e))?;
    token_response(response).await
}

/// Opens the browser and waits for the deep link this attempt is owed.
async fn wait_for_browser(url: &str) -> Result<String, String> {
    // Registered before the browser opens, so a callback that arrives while
    // this thread is still starting up is not dropped.
    let attempt = next_attempt_id();
    let (tx, rx) = oneshot::channel();
    *pending_callback()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some((attempt, tx));

    if let Err(e) = open::that(url) {
        abandon_attempt(attempt);
        return Err(format!("Could not open a browser for sign-in: {}", e));
    }

    match timeout(OAUTH_TIMEOUT, rx).await {
        Ok(Ok(url)) => Ok(url),
        Ok(Err(_)) => Err("Sign-in was superseded by another attempt".into()),
        Err(_) => {
            abandon_attempt(attempt);
            Err("Timed out waiting for the browser to complete sign-in".into())
        }
    }
}

/// Authenticate with Google through the backend (§6.2).
///
/// The browser does the talking; the backend redirects to its hand-off page,
/// which forwards to `OAUTH_REDIRECT_URI`, and the OS delivers that back to
/// this process. Using the deep link rather than a loopback listener avoids
/// binding a port the backend may already hold.
pub async fn authenticate_oauth(provider: &str) -> Result<AuthResult, Box<dyn std::error::Error>> {
    if provider != "google" {
        return Err(format!("Unsupported sign-in provider: {}", provider).into());
    }
    let attempt = BrowserAttempt::new(BACKEND_URL);
    let callback = wait_for_browser(&attempt.google_start_url()).await?;
    Ok(attempt.finish(&callback).await?)
}

/// Authenticate with the organization's identity provider (§7.3, §13): the
/// backend finds the connection from the email's domain and returns the
/// IdP's sign-in URL, which the browser opens.
pub async fn authenticate_sso(email: &str) -> Result<AuthResult, Box<dyn std::error::Error>> {
    let attempt = BrowserAttempt::new(BACKEND_URL);
    let redirect_url = attempt.sso_start(email).await?;
    let callback = wait_for_browser(&redirect_url).await?;
    Ok(attempt.finish(&callback).await?)
}

/// Sign up a new user with email and password.
///
/// Routes through our own backend rather than Supabase's `/auth/v1/signup`
/// directly, so the desktop app gets the same server-side validation and
/// Admin-API-based account creation as the web app - our own verification
/// email is what confirms the address, not Supabase's mailer. There is no
/// session to return here: the account can log in straight away, so the
/// caller signs in with the same credentials next.
pub async fn sign_up_email_password(
    email: String,
    password: String,
) -> Result<String, Box<dyn std::error::Error>> {
    let client = reqwest::Client::new();

    let response = client
        .post(format!("{}/v1/signup", BACKEND_URL))
        .header("Content-Type", "application/json")
        .json(&EmailPasswordRequest { email, password })
        .send()
        .await?;

    if !response.status().is_success() {
        let error_text = response.text().await?;
        return Err(format!("Sign up failed: {}", error_text).into());
    }

    let signup_response = response.json::<SignupResponse>().await?;

    Ok(signup_response.message)
}

/// The claims of a JWT, read without checking its signature. Only used to
/// tell which issuer a stored session came from and when it expires - the
/// backend checks the token on every call.
fn unverified_claims(token: &str) -> Option<serde_json::Value> {
    let payload = token.split('.').nth(1)?;
    serde_json::from_slice(&URL_SAFE_NO_PAD.decode(payload.trim_end_matches('=')).ok()?).ok()
}

/// Whether a stored access token was issued by Supabase (an older build's
/// session): Supabase's issuer is `<project>/auth/v1`.
pub fn is_supabase_token(access_token: &str) -> bool {
    unverified_claims(access_token)
        .and_then(|c| {
            c.get("iss")?
                .as_str()
                .map(|s| s.trim_end_matches('/').ends_with("/auth/v1"))
        })
        .unwrap_or(false)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Refresh the session the access token belongs to: Nodea's token endpoint
/// for Nodea sessions, Supabase's for one an older build stored.
pub async fn refresh_access_token(
    access_token: Option<&str>,
    refresh_token: String,
) -> Result<AuthResult, String> {
    if access_token.is_some_and(is_supabase_token) {
        return refresh_supabase_session(refresh_token).await;
    }
    refresh_nodea_session(BACKEND_URL, &refresh_token).await
}

async fn refresh_nodea_session(api_base: &str, refresh_token: &str) -> Result<AuthResult, String> {
    let response = reqwest::Client::new()
        .post(format!("{}/v1/auth/token", api_base.trim_end_matches('/')))
        .json(&serde_json::json!({
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        }))
        .send()
        .await
        .map_err(|e| format!("Failed to send refresh request: {}", e))?;
    token_response(response)
        .await
        .map_err(|e| format!("Token refresh failed: {}", e))
}

async fn refresh_supabase_session(refresh_token: String) -> Result<AuthResult, String> {
    let client = reqwest::Client::new();

    #[derive(Serialize)]
    struct RefreshTokenRequest {
        refresh_token: String,
    }

    let response = client
        .post(format!(
            "{}/auth/v1/token?grant_type=refresh_token",
            SUPABASE_URL
        ))
        .header("apikey", SUPABASE_ANON_KEY)
        .header("Content-Type", "application/json")
        .json(&RefreshTokenRequest { refresh_token })
        .send()
        .await
        .map_err(|e| format!("Failed to send refresh request: {}", e))?;

    if !response.status().is_success() {
        let error_text = response
            .text()
            .await
            .unwrap_or_else(|_| "Unknown error".to_string());
        return Err(format!("Token refresh failed: {}", error_text));
    }

    let auth_response = response
        .json::<SupabaseAuthResponse>()
        .await
        .map_err(|e| format!("Failed to parse refresh response: {}", e))?;

    Ok(AuthResult {
        access_token: auth_response.access_token,
        refresh_token: auth_response.refresh_token,
    })
}

/// Whether a stored access token is still usable. A Nodea token is checked
/// for expiry locally, with no network call (the backend verifies it on
/// every request, and a refused token is refreshed then); one from Supabase
/// is checked against Supabase, as older builds did.
pub async fn validate_access_token(access_token: String) -> Result<(), String> {
    if !is_supabase_token(&access_token) {
        let exp = unverified_claims(&access_token)
            .and_then(|c| c.get("exp")?.as_u64())
            .ok_or("Not a Nodea access token")?;
        // A minute's margin, so a token about to expire is refreshed now.
        return if exp > now_secs() + 60 {
            Ok(())
        } else {
            Err("Access token expired".to_string())
        };
    }

    let response = reqwest::Client::new()
        .get(format!("{}/auth/v1/user", SUPABASE_URL))
        .header("apikey", SUPABASE_ANON_KEY)
        .header("Authorization", format!("Bearer {}", access_token))
        .send()
        .await
        .map_err(|e| format!("Failed to send validation request: {}", e))?;

    if !response.status().is_success() {
        let error_text = response
            .text()
            .await
            .unwrap_or_else(|_| "Unknown error".to_string());
        return Err(format!("Token validation failed: {}", error_text));
    }
    Ok(())
}

/// Ends a Nodea session on the backend (§6.4). Best effort and idempotent:
/// signing out locally must not wait on the network. Supabase sessions from an
/// older build are just forgotten, as before.
pub async fn logout(access_token: Option<&str>, refresh_token: &str) {
    if access_token.is_some_and(is_supabase_token) {
        return;
    }
    let _ = reqwest::Client::new()
        .post(format!(
            "{}/v1/auth/logout",
            BACKEND_URL.trim_end_matches('/')
        ))
        .timeout(Duration::from_secs(5))
        .json(&serde_json::json!({ "refresh_token": refresh_token }))
        .send()
        .await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// The pending attempt is process-wide state and cargo runs tests in
    /// parallel threads, so the tests that touch it take turns.
    fn pending_state_guard() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[test]
    fn challenge_is_the_url_safe_sha256_of_the_verifier() {
        // RFC 7636 appendix B's worked example.
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";

        assert_eq!(
            code_challenge(verifier),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }
    #[test]
    fn verifier_is_long_enough_and_unpredictable() {
        let first = generate_code_verifier();

        assert!((43..=128).contains(&first.len()));
        assert_ne!(first, generate_code_verifier());
    }
    #[test]
    fn only_the_auth_path_is_an_oauth_callback() {
        assert!(is_oauth_callback("nodea://auth/callback?code=abc"));
        // Invitation and confirm-email links must still reach the frontend.
        assert!(!is_oauth_callback("nodea://invitation/some-token"));
        assert!(!is_oauth_callback("https://app.nodea.ai/auth/callback"));
    }
    // The guard only serialises these tests against each other; holding it
    // across the await is the point, and the runtime is single-threaded.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn an_abandoned_attempt_does_not_disarm_the_one_that_replaced_it() {
        let _guard = pending_state_guard();

        // A user who gives up, clicks again, and then finishes: the first
        // attempt's timeout fires while the second is waiting for its callback.
        let first = next_attempt_id();
        let (tx_first, _rx_first) = oneshot::channel();
        *pending_callback().lock().unwrap() = Some((first, tx_first));

        let second = next_attempt_id();
        let (tx_second, rx_second) = oneshot::channel();
        *pending_callback().lock().unwrap() = Some((second, tx_second));

        abandon_attempt(first);

        assert!(deliver_oauth_callback("nodea://auth/callback?code=abc"));
        assert_eq!(rx_second.await.unwrap(), "nodea://auth/callback?code=abc");
    }
    // The guard only serialises these tests against each other; holding it
    // across the await is the point, and the runtime is single-threaded.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn a_deep_link_reaches_the_sign_in_waiting_for_it() {
        let _guard = pending_state_guard();

        // Nothing waiting: the link belongs to the frontend, not to us.
        assert!(!deliver_oauth_callback("nodea://auth/callback?code=abc"));

        let (tx, rx) = oneshot::channel();
        *pending_callback().lock().unwrap() = Some((next_attempt_id(), tx));

        // An invitation link must not consume a sign-in that is still waiting.
        assert!(!deliver_oauth_callback("nodea://invitation/token"));

        assert!(deliver_oauth_callback("nodea://auth/callback?code=abc"));
        assert_eq!(rx.await.unwrap(), "nodea://auth/callback?code=abc");

        // Taken, not merely read: a second delivery resolves nothing.
        assert!(!deliver_oauth_callback("nodea://auth/callback?code=abc"));
    }

    /// A JWT-shaped string with these claims (unsigned: only the app's own
    /// unverified reading is under test).
    fn jwt(claims: serde_json::Value) -> String {
        format!(
            "e30.{}.sig",
            URL_SAFE_NO_PAD.encode(serde_json::to_vec(&claims).unwrap())
        )
    }

    /// A one-request-per-connection HTTP server answering every request with
    /// `status` and `body`; it hands back each request's line and body.
    async fn mock_backend(
        status: u16,
        body: &'static str,
    ) -> (
        String,
        tokio::sync::mpsc::UnboundedReceiver<(String, String)>,
    ) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/site", listener.local_addr().unwrap());
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                // Read headers, then as much body as Content-Length says.
                loop {
                    let n = socket.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    let text = String::from_utf8_lossy(&buf);
                    if let Some(end) = text.find("\r\n\r\n") {
                        let len = text[..end]
                            .lines()
                            .find_map(|l| {
                                l.to_ascii_lowercase()
                                    .strip_prefix("content-length:")
                                    .map(|v| v.trim().parse::<usize>().unwrap_or(0))
                            })
                            .unwrap_or(0);
                        if buf.len() >= end + 4 + len {
                            break;
                        }
                    }
                }
                let text = String::from_utf8_lossy(&buf).into_owned();
                let (head, req_body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
                let line = head.lines().next().unwrap_or("").to_string();
                let _ = tx.send((line, req_body.to_string()));
                let reply = format!(
                    "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(reply.as_bytes()).await;
            }
        });
        (url, rx)
    }

    const TOKENS: &str = r#"{"access_token":"at","token_type":"Bearer","expires_in":900,"refresh_token":"rt","user":{"email":"a@acme.test","full_name":null}}"#;

    #[test]
    fn the_backend_redirects_to_the_callback_page_of_the_api_this_build_points_at() {
        // Not a separate setting: a build talking to the local API must not
        // send the browser to the production hand-off page, or the code lands
        // in the wrong place and the app waits forever.
        let url = desktop_callback_url(BACKEND_URL);
        assert!(url.starts_with(BACKEND_URL.trim_end_matches('/')));
        assert!(url.ends_with("/v1/auth/desktop-callback"));
        assert!(!url.contains("//v1/"));
    }

    #[test]
    fn google_start_url_carries_the_redirect_a_challenge_and_state() {
        let attempt = BrowserAttempt::new("https://api.example.com/site/");
        let url = attempt.google_start_url();

        assert!(url.starts_with("https://api.example.com/site/v1/auth/google/start?"));
        // Encoded, or the backend reads the redirect as ending at the first colon.
        assert!(url.contains(
            "redirect_uri=https%3A%2F%2Fapi.example.com%2Fsite%2Fv1%2Fauth%2Fdesktop-callback"
        ));
        assert!(url.contains(&format!(
            "code_challenge={}",
            code_challenge(&attempt.verifier)
        )));
        assert!(url.contains("code_challenge_method=S256"));
        assert!(url.contains(&format!("state={}", attempt.state)));
        // The verifier itself never travels.
        assert!(!url.contains(&attempt.verifier));
    }

    #[test]
    fn each_attempt_has_its_own_state() {
        assert_ne!(
            BrowserAttempt::new("x").state,
            BrowserAttempt::new("x").state
        );
    }

    #[test]
    fn reads_the_code_when_the_state_matches() {
        assert_eq!(
            parse_callback("nodea://auth/callback?code=abc123&state=s1", "s1"),
            Ok("abc123".to_string())
        );
    }

    #[test]
    fn refuses_a_callback_for_another_attempt() {
        let refused = Err(error_message("state_mismatch"));
        assert_eq!(
            parse_callback("nodea://auth/callback?code=abc&state=other", "s1"),
            refused
        );
        assert_eq!(
            parse_callback("nodea://auth/callback?code=abc", "s1"),
            refused
        );
        // Even an error from another attempt is not shown as this one's.
        assert_eq!(
            parse_callback(
                "nodea://auth/callback?error=sso_no_matching_group&state=x",
                "s1"
            ),
            refused
        );
    }

    #[test]
    fn an_sso_refusal_reads_as_a_sentence() {
        assert_eq!(
            parse_callback(
                "nodea://auth/callback?error=sso_no_matching_group&state=s1",
                "s1"
            ),
            Err(
                "You aren't in a group that has access to Nodea. Ask your IT admin to add you."
                    .to_string()
            )
        );
        assert_eq!(
            parse_callback("nodea://auth/callback?error=something_new&state=s1", "s1"),
            Err("Sign-in failed. Please try again.".to_string())
        );
    }

    #[test]
    fn rejects_a_callback_with_nothing_in_it() {
        assert!(parse_callback("nodea://auth/callback?state=s1", "s1").is_err());
    }

    #[test]
    fn tells_supabase_sessions_from_nodea_ones() {
        assert!(is_supabase_token(&jwt(serde_json::json!({
            "iss": "https://ref.supabase.co/auth/v1", "exp": 1
        }))));
        assert!(!is_supabase_token(&jwt(serde_json::json!({
            "iss": "https://api.nodea.ai", "exp": 1
        }))));
        assert!(!is_supabase_token("not-a-jwt"));
    }

    #[tokio::test]
    async fn a_nodea_token_is_validated_locally_by_its_expiry() {
        let fresh =
            jwt(serde_json::json!({"iss": "https://api.nodea.ai", "exp": now_secs() + 600}));
        let stale = jwt(serde_json::json!({"iss": "https://api.nodea.ai", "exp": now_secs() + 30}));
        assert!(validate_access_token(fresh).await.is_ok());
        assert!(validate_access_token(stale).await.is_err());
        assert!(validate_access_token("garbage".into()).await.is_err());
    }

    #[tokio::test]
    async fn password_sign_in_posts_to_the_nodea_endpoint() {
        let (url, mut requests) = mock_backend(200, TOKENS).await;
        let result = password_sign_in(&url, "a@acme.test".into(), "pw".into())
            .await
            .unwrap();
        assert_eq!(
            (result.access_token.as_str(), result.refresh_token.as_str()),
            ("at", "rt")
        );
        let (line, body) = requests.recv().await.unwrap();
        assert!(line.starts_with("POST /site/v1/auth/password "), "{line}");
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            body,
            serde_json::json!({"email": "a@acme.test", "password": "pw"})
        );
    }

    #[tokio::test]
    async fn a_wrong_password_reads_as_a_sentence() {
        let (url, _requests) = mock_backend(
            401,
            r#"{"error":"Invalid email or password","code":"invalid_credentials"}"#,
        )
        .await;
        let err = password_sign_in(&url, "a@acme.test".into(), "bad".into())
            .await
            .unwrap_err();
        assert_eq!(err, "Invalid email or password.");
    }

    #[tokio::test]
    async fn sso_start_sends_the_email_challenge_state_and_desktop_redirect() {
        let (url, mut requests) = mock_backend(
            200,
            r#"{"redirect_url":"https://idp.acme.test/authorize?x=1"}"#,
        )
        .await;
        let attempt = BrowserAttempt::new(&url);
        assert_eq!(
            attempt.sso_start(" alice@acme.test ").await.unwrap(),
            "https://idp.acme.test/authorize?x=1"
        );
        let (line, body) = requests.recv().await.unwrap();
        assert!(line.starts_with("POST /site/v1/auth/sso/start "), "{line}");
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["email"], "alice@acme.test");
        assert_eq!(
            body["redirect_uri"],
            format!("{url}/v1/auth/desktop-callback")
        );
        assert_eq!(body["code_challenge"], code_challenge(&attempt.verifier));
        assert_eq!(body["code_challenge_method"], "S256");
        assert_eq!(body["state"], attempt.state.as_str());
    }

    #[tokio::test]
    async fn sso_start_for_an_unknown_domain_says_so() {
        let (url, _requests) =
            mock_backend(404, r#"{"error":"No SSO","code":"sso_not_configured"}"#).await;
        let err = BrowserAttempt::new(&url)
            .sso_start("x@gmail.com")
            .await
            .unwrap_err();
        assert_eq!(err, "SSO isn't set up for this domain.");
    }

    #[tokio::test]
    async fn finishing_exchanges_the_code_with_the_verifier() {
        let (url, mut requests) = mock_backend(200, TOKENS).await;
        let attempt = BrowserAttempt::new(&url);
        let callback = format!("nodea://auth/callback?code=c0de&state={}", attempt.state);

        let result = attempt.finish(&callback).await.unwrap();
        assert_eq!(result.access_token, "at");
        let (line, body) = requests.recv().await.unwrap();
        assert!(line.starts_with("POST /site/v1/auth/token "), "{line}");
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            body,
            serde_json::json!({
                "grant_type": "authorization_code",
                "code": "c0de",
                "code_verifier": attempt.verifier,
            })
        );
    }

    #[tokio::test]
    async fn finishing_with_another_attempts_state_sends_nothing() {
        let (url, mut requests) = mock_backend(200, TOKENS).await;
        let attempt = BrowserAttempt::new(&url);
        assert!(attempt
            .finish("nodea://auth/callback?code=c0de&state=forged")
            .await
            .is_err());
        assert!(requests.try_recv().is_err());
    }

    #[tokio::test]
    async fn a_nodea_refresh_uses_the_token_endpoint_and_rotates() {
        let (url, mut requests) = mock_backend(200, TOKENS).await;
        let result = refresh_nodea_session(&url, "old-rt").await.unwrap();
        assert_eq!(result.refresh_token, "rt");
        let (line, body) = requests.recv().await.unwrap();
        assert!(line.starts_with("POST /site/v1/auth/token "), "{line}");
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            body,
            serde_json::json!({"grant_type": "refresh_token", "refresh_token": "old-rt"})
        );
    }

    /// The desktop sign-in against a real local stack (`scripts/local-dev-up.sh
    /// --sso` in nodea, with an active SSO connection for `acme.test`): the
    /// app's own start, callback parsing, code exchange and refresh, with
    /// Keycloak's login form submitted over HTTP in place of the browser.
    ///
    /// Run with `NODEA_E2E_API_URL=http://localhost:8081/site cargo test --bin
    /// ai4all-tauri -- --ignored desktop_sso_e2e`. Optional:
    /// NODEA_E2E_SSO_EMAIL (default bob@acme.test), NODEA_E2E_SSO_PASSWORD
    /// (default `password`).
    #[tokio::test]
    #[ignore = "needs the local stack with Keycloak; see the doc comment"]
    async fn desktop_sso_e2e() {
        let Ok(api) = std::env::var("NODEA_E2E_API_URL") else {
            panic!("set NODEA_E2E_API_URL, e.g. http://localhost:8081/site");
        };
        let email = std::env::var("NODEA_E2E_SSO_EMAIL").unwrap_or_else(|_| "bob@acme.test".into());
        let password =
            std::env::var("NODEA_E2E_SSO_PASSWORD").unwrap_or_else(|_| "password".into());
        let user = email.split('@').next().unwrap().to_string();

        let attempt = BrowserAttempt::new(&api);
        let idp_url = attempt.sso_start(&email).await.expect("sso start");

        // The browser: Keycloak's login page, its form, then the redirects up
        // to the backend's desktop-callback page. Cookies are kept by hand:
        // Keycloak marks them Secure, and a cookie store would not send those
        // back over the local realm's plain HTTP.
        let browser = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap();
        let mut jar: HashMap<String, String> = HashMap::new();
        fn keep(jar: &mut HashMap<String, String>, response: &reqwest::Response) {
            for value in response.headers().get_all("set-cookie") {
                if let Some((name, rest)) = value.to_str().unwrap_or("").split_once('=') {
                    let value = rest.split(';').next().unwrap_or("");
                    jar.insert(name.to_string(), value.to_string());
                }
            }
        }
        fn cookies(jar: &HashMap<String, String>) -> String {
            jar.iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join("; ")
        }
        fn first_form(body: &str, marker: &str) -> Option<String> {
            let form = body.split("<form").find(|f| f.contains(marker))?;
            let action = form.split("action=\"").nth(1)?.split('"').next()?;
            Some(action.replace("&amp;", "&"))
        }

        let mut response = browser.get(&idp_url).send().await.unwrap();
        keep(&mut jar, &response);
        while response.status().is_redirection() {
            let next = response.headers()["location"].to_str().unwrap().to_string();
            response = browser
                .get(&next)
                .header("cookie", cookies(&jar))
                .send()
                .await
                .unwrap();
            keep(&mut jar, &response);
        }
        let page = response.text().await.unwrap();
        let action = first_form(&page, "kc-form-login").expect("Keycloak login form");
        let mut response = browser
            .post(&action)
            .header("cookie", cookies(&jar))
            .form(&[
                ("username", user.as_str()),
                ("password", password.as_str()),
                ("credentialId", ""),
            ])
            .send()
            .await
            .unwrap();
        keep(&mut jar, &response);
        let mut forwarded = None;
        // OIDC: redirects to the backend callback, then to the desktop page.
        // SAML: Keycloak answers with an auto-posting form to the ACS.
        for _ in 0..10 {
            if response.status().is_redirection() {
                let next = response.headers()["location"].to_str().unwrap().to_string();
                if next.contains("/v1/auth/desktop-callback") {
                    forwarded = Some(next);
                    break;
                }
                response = browser
                    .get(&next)
                    .header("cookie", cookies(&jar))
                    .send()
                    .await
                    .unwrap();
                keep(&mut jar, &response);
                continue;
            }
            let body = response.text().await.unwrap();
            let action = first_form(&body, "method=\"post\"")
                .or_else(|| first_form(&body, "method=\"POST\""))
                .unwrap_or_else(|| {
                    panic!("no redirect and no form: {}", &body[..body.len().min(600)])
                });
            let fields: Vec<(String, String)> = body
                .split("<input")
                .skip(1)
                .filter_map(|input| {
                    let attr = |n: &str| {
                        input
                            .split(&format!("{n}=\""))
                            .nth(1)
                            .and_then(|s| s.split('"').next())
                            .map(|s| s.replace("&amp;", "&"))
                    };
                    Some((attr("name")?, attr("value").unwrap_or_default()))
                })
                .collect();
            response = browser.post(&action).form(&fields).send().await.unwrap();
        }
        let page_url = forwarded.expect("reached the desktop-callback page");

        // The desktop-callback page forwards its query to the deep link.
        let page = browser
            .get(&page_url)
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(page.contains(OAUTH_REDIRECT_URI));
        let query = page_url.split_once('?').map(|(_, q)| q).unwrap_or("");
        let deep_link = format!("{OAUTH_REDIRECT_URI}?{query}");
        assert!(is_oauth_callback(&deep_link));

        let session = attempt.finish(&deep_link).await.expect("code exchange");
        assert!(!is_supabase_token(&session.access_token));
        validate_access_token(session.access_token.clone())
            .await
            .expect("fresh token");

        // The token works on the API, and says who signed in.
        let me: serde_json::Value = reqwest::Client::new()
            .get(format!("{api}/v1/me"))
            .bearer_auth(&session.access_token)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(me["email"], email.as_str());
        assert_eq!(me["auth_method"], "sso");

        // Refresh rotates; the old refresh token is then refused.
        let refreshed = refresh_nodea_session(&api, &session.refresh_token)
            .await
            .expect("refresh");
        assert_ne!(refreshed.refresh_token, session.refresh_token);
        println!(
            "desktop SSO e2e: signed in as {} ({})",
            me["email"], me["role"]
        );
        if let Ok(path) = std::env::var("NODEA_E2E_TOKEN_OUT") {
            // For the gRPC check that follows (test harness only).
            std::fs::write(path, &refreshed.access_token).unwrap();
        }
    }
}
