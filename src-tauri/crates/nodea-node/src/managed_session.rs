//! A managed node's credential: enroll with the enrollment token when the
//! device has not enrolled yet, wait while the organization has not approved
//! it, and hand out device access tokens for the gRPC stream.
//!
//! The decisions are plain functions so the headless node and the desktop
//! app take the same ones and they can be tested without a backend: what a
//! stream refusal means (`classify_stream_error`), what an enroll or token
//! answer means (`after_enroll`, `after_token_error`), and how long to wait
//! (`retry_delay`, `CAPACITY_RETRY`, `enroll::pending_backoff`).
//! `ManagedSession::ready_token` runs them in a loop.

use crate::enroll::{
    pending_backoff, AccessToken, DeviceAuth, DeviceFacts, EnrollError, Enrollment,
    EnrollmentStatus,
};
use crate::managed::ManagedConfig;
use crate::reconnect;
use nodea_p2p::keystore::DeviceKey;
use serde::Serialize;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Reported in `DeviceIdentity.capabilities` by a managed node.
pub const MANAGED_CAPABILITY: &str = "managed_v1";

/// How long a managed node waits before trying again when its organization
/// is at its plan's device limit.
pub const CAPACITY_RETRY: Duration = Duration::from_secs(15 * 60);

/// Where a managed node is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ManagedState {
    /// Enrolling with the enrollment token.
    Enrolling,
    /// Enrolled, waiting for the organization to approve the device.
    Pending,
    /// Approved: it has, or can get, device access tokens.
    Active,
    /// The organization is at its plan's device limit; retried every
    /// `CAPACITY_RETRY`.
    WaitingForCapacity,
    /// Something only an administrator can fix: the device key cannot be
    /// read, the enrollment token is refused, the server does not offer
    /// managed enrollment.
    ConfigError,
    /// An administrator removed the device.
    Revoked,
}

/// How a `StreamEvents` call or stream ended, for a managed node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamEnd {
    /// UNAUTHENTICATED or PERMISSION_DENIED (device pending, revoked,
    /// archived, key or id mismatch, managed enrollment disabled): drop the
    /// cached token and let the token endpoint say what changed.
    Refused(String),
    /// RESOURCE_EXHAUSTED: the organization's plan device limit.
    DeviceLimit(String),
    /// Anything else: a network blip, a deploy; the usual backoff.
    Retryable(String),
}

pub fn classify_stream_error(status: &tonic::Status) -> StreamEnd {
    let message = status.message().to_string();
    if reconnect::is_device_limit_error(status) {
        StreamEnd::DeviceLimit(message)
    } else if reconnect::is_auth_error(status) {
        StreamEnd::Refused(message)
    } else {
        StreamEnd::Retryable(message)
    }
}

/// What to do after the enroll or token endpoint answered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decision {
    /// The device is approved.
    Active,
    /// Waiting for approval: poll again after `pending_backoff`.
    Pending,
    /// The token endpoint does not know this device (or its key): enroll
    /// again with the same key, which returns its current state.
    Reenroll,
    /// Stop, and forget the enrollment and the key.
    Revoked,
    /// Stop: retrying cannot help until an administrator acts.
    ConfigError(String),
    /// Try again later: after the server's `Retry-After`, or the backoff.
    RetryLater(Option<Duration>),
}

/// What an enroll answer means.
pub fn after_enroll(result: &Result<Enrollment, EnrollError>) -> Decision {
    match result {
        Ok(e) if e.status == EnrollmentStatus::Active => Decision::Active,
        Ok(_) => Decision::Pending,
        Err(e) => after_error(e, false),
    }
}

/// What a token endpoint error means.
pub fn after_token_error(error: &EnrollError) -> Decision {
    after_error(error, true)
}

fn after_error(error: &EnrollError, from_token: bool) -> Decision {
    use EnrollError::*;
    match error {
        DevicePending | DeviceArchived => Decision::Pending,
        DeviceRevoked => Decision::Revoked,
        InvalidAssertion if from_token => Decision::Reenroll,
        NotEnabled => Decision::ConfigError(error.to_string()),
        RateLimited { retry_after } | TokensUnavailable { retry_after } => {
            Decision::RetryLater(*retry_after)
        }
        Network(_) => Decision::RetryLater(None),
        Unexpected { status, .. } if *status >= 500 => Decision::RetryLater(None),
        InvalidRequest(_)
        | InvalidEnrollmentToken
        | EnrollmentTokenExpired
        | EnrollmentTokenExhausted
        | DeviceKeyMismatch
        | InvalidAssertion
        | Unexpected { .. }
        | Signing(_) => Decision::ConfigError(error.to_string()),
    }
}

/// The wait before the `attempt`th retry (1-based) of a transient failure:
/// the server's `Retry-After` when it gave one, the reconnect backoff
/// otherwise.
pub fn retry_delay(retry_after: Option<Duration>, attempt: u32) -> Duration {
    retry_after.unwrap_or_else(|| Duration::from_secs(reconnect::retry_delay_secs(attempt)))
}

/// Why `ready_token` gave up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    /// An administrator removed the device. The enrollment is forgotten;
    /// the caller deletes the device key, wherever it keeps it.
    Revoked,
    /// Needs an administrator (the message says what).
    ConfigError(String),
}

impl std::fmt::Display for Stop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Stop::Revoked => f.write_str("this device was removed from its organization"),
            Stop::ConfigError(m) => write!(f, "managed configuration error: {m}"),
        }
    }
}

type Sleeper = Arc<dyn Fn(Duration) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync>;

/// The managed node's credential.
pub struct ManagedSession {
    config: ManagedConfig,
    auth: DeviceAuth,
    data_dir: PathBuf,
    facts: DeviceFacts,
    enrollment: Mutex<Option<Enrollment>>,
    sleep: Sleeper,
}

impl ManagedSession {
    /// `data_dir` holds `enrollment.json`; `api_base` is the backend's HTTP
    /// base URL. An unreadable `enrollment.json` counts as never enrolled:
    /// enrolling again with the same key returns the device's state.
    pub fn new(
        config: ManagedConfig,
        api_base: &str,
        device_id: &str,
        key: Arc<DeviceKey>,
        data_dir: &Path,
        app_version: &str,
        hostname: Option<String>,
    ) -> Self {
        let enrollment = match Enrollment::load(data_dir) {
            Ok(e) => e.filter(|e| e.device_id == device_id),
            Err(e) => {
                eprintln!("enrollment state unreadable, enrolling again: {e}");
                None
            }
        };
        let facts = DeviceFacts {
            claimed_user_email: config.user_email.clone(),
            hostname,
            app_version: app_version.to_string(),
            hardware_serial: None,
        };
        Self {
            config,
            auth: DeviceAuth::new(api_base, device_id, key),
            data_dir: data_dir.to_path_buf(),
            facts,
            enrollment: Mutex::new(enrollment),
            sleep: Arc::new(|d| Box::pin(tokio::time::sleep(d))),
        }
    }

    /// Replace the waits (for tests: record them instead of sleeping).
    pub fn with_sleeper<F, Fut>(mut self, sleep: F) -> Self
    where
        F: Fn(Duration) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.sleep = Arc::new(move |d| Box::pin(sleep(d)));
        self
    }

    pub fn config(&self) -> &ManagedConfig {
        &self.config
    }

    pub fn device_id(&self) -> &str {
        self.auth.device_id()
    }

    /// What enrolling last said, if the device enrolled.
    pub fn enrollment(&self) -> Option<Enrollment> {
        self.enrollment
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// The state the stored enrollment implies, before talking to anyone.
    pub fn initial_state(&self) -> ManagedState {
        match self.enrollment().map(|e| e.status) {
            None => ManagedState::Enrolling,
            Some(EnrollmentStatus::Pending) => ManagedState::Pending,
            Some(EnrollmentStatus::Active) => ManagedState::Active,
        }
    }

    /// Enroll once and store the answer.
    pub async fn enroll(&self) -> Result<Enrollment, EnrollError> {
        let enrollment = self
            .auth
            .enroll(&self.config.enrollment_token, &self.facts)
            .await?;
        self.store(enrollment.clone());
        Ok(enrollment)
    }

    /// A device access token, enrolling first when needed, waiting while the
    /// device is pending and retrying transient failures. Reports every
    /// state it reaches. Returns only with a token or when retrying cannot
    /// help; on `Stop::Revoked` the enrollment is already forgotten.
    pub async fn ready_token(
        &self,
        report: &(dyn Fn(ManagedState) + Send + Sync),
    ) -> Result<AccessToken, Stop> {
        let mut pending_attempt = 0u32;
        let mut retry_attempt = 0u32;
        let mut reenrolled = false;
        loop {
            let decision = if self.enrollment().is_none() {
                report(ManagedState::Enrolling);
                let result = self.enroll().await;
                match after_enroll(&result) {
                    // Approved or not, the token endpoint has the last word.
                    Decision::Active | Decision::Pending => None,
                    other => Some(other),
                }
            } else {
                None
            };
            let decision = match decision {
                Some(d) => d,
                None => match self.access_token().await {
                    Ok(token) => {
                        self.mark(EnrollmentStatus::Active);
                        report(ManagedState::Active);
                        return Ok(token);
                    }
                    Err(e) => after_token_error(&e),
                },
            };
            match decision {
                Decision::Active => continue,
                Decision::Pending => {
                    self.mark(EnrollmentStatus::Pending);
                    report(ManagedState::Pending);
                    (self.sleep)(pending_backoff(pending_attempt)).await;
                    pending_attempt = pending_attempt.saturating_add(1);
                    retry_attempt = 0;
                }
                Decision::Reenroll if !reenrolled => {
                    reenrolled = true;
                    *self.enrollment.lock().unwrap_or_else(|e| e.into_inner()) = None;
                }
                Decision::Reenroll => {
                    retry_attempt = retry_attempt.saturating_add(1);
                    (self.sleep)(retry_delay(None, retry_attempt)).await;
                }
                Decision::Revoked => {
                    self.forget();
                    report(ManagedState::Revoked);
                    return Err(Stop::Revoked);
                }
                Decision::ConfigError(message) => {
                    report(ManagedState::ConfigError);
                    return Err(Stop::ConfigError(message));
                }
                Decision::RetryLater(after) => {
                    retry_attempt = retry_attempt.saturating_add(1);
                    (self.sleep)(retry_delay(after, retry_attempt)).await;
                }
            }
        }
    }

    /// The current device access token (cached, or fetched once), without
    /// enrolling, waiting or retrying: for a caller that only needs one now.
    pub async fn access_token(&self) -> Result<AccessToken, EnrollError> {
        self.auth
            .access_token(
                self.facts.claimed_user_email.as_deref(),
                &self.facts.app_version,
            )
            .await
    }

    /// Drop the cached access token, after the backend refused the stream.
    pub async fn invalidate(&self) {
        self.auth.invalidate().await;
    }

    /// Forget the enrollment, in memory and in the data dir.
    pub fn forget(&self) {
        *self.enrollment.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if let Err(e) = Enrollment::remove(&self.data_dir) {
            eprintln!("could not delete the enrollment state: {e}");
        }
    }

    fn store(&self, enrollment: Enrollment) {
        if let Err(e) = enrollment.save(&self.data_dir) {
            eprintln!("could not save the enrollment state: {e}");
        }
        *self.enrollment.lock().unwrap_or_else(|e| e.into_inner()) = Some(enrollment);
    }

    /// Record a status change (pending → active, or back).
    fn mark(&self, status: EnrollmentStatus) {
        let changed = {
            let mut slot = self.enrollment.lock().unwrap_or_else(|e| e.into_inner());
            match slot.as_mut() {
                Some(e) if e.status != status => {
                    e.status = status;
                    Some(e.clone())
                }
                _ => None,
            }
        };
        if let Some(e) = changed {
            self.store(e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enroll::ENROLLMENT_FILE;
    use axum::http::{StatusCode, Uri};
    use axum::response::IntoResponse;
    use serde_json::{json, Value};
    use std::collections::{HashMap, VecDeque};
    use tonic::Code;

    const DEVICE: &str = "7b0c0000-0000-4000-8000-000000000002";

    fn config() -> ManagedConfig {
        ManagedConfig {
            enrollment_token: "nde_test_token".into(),
            user_email: Some("ana@example.com".into()),
            sharing_default: true,
            allow_pause: true,
            disable_self_update: true,
        }
    }

    fn enrolled(status: &str) -> Value {
        json!({"device_id": DEVICE, "org_id": "org-1", "org_name": "Acme", "status": status})
    }

    fn token() -> Value {
        json!({"access_token": "device-access", "expires_in": 900})
    }

    fn error(code: &str) -> Value {
        json!({"error": code})
    }

    type Answers = HashMap<&'static str, VecDeque<(u16, Value)>>;

    /// Answers each path from its own queue (the last answer repeats) and
    /// counts the calls per path.
    #[derive(Default)]
    struct Mock {
        answers: Mutex<Answers>,
        calls: Mutex<Vec<String>>,
    }

    async fn serve(answers: Vec<(&'static str, u16, Value)>) -> (String, Arc<Mock>) {
        let mut map: Answers = HashMap::new();
        for (path, status, body) in answers {
            map.entry(path).or_default().push_back((status, body));
        }
        let mock = Arc::new(Mock {
            answers: Mutex::new(map),
            calls: Mutex::default(),
        });
        let state = mock.clone();
        let app = axum::Router::new().fallback(move |uri: Uri| {
            let mock = state.clone();
            async move {
                let path = uri.path().to_string();
                mock.calls.lock().unwrap().push(path.clone());
                let mut answers = mock.answers.lock().unwrap();
                let queue = answers.get_mut(path.as_str()).expect("an answer");
                let (status, body) = if queue.len() > 1 {
                    queue.pop_front().unwrap()
                } else {
                    queue.front().cloned().unwrap()
                };
                (
                    StatusCode::from_u16(status).unwrap(),
                    [("content-type", "application/json")],
                    body.to_string(),
                )
                    .into_response()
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

    const ENROLL: &str = "/device/v1/enroll";
    const TOKEN: &str = "/device/v1/token";

    struct Run {
        session: ManagedSession,
        waits: Arc<Mutex<Vec<Duration>>>,
        states: Arc<Mutex<Vec<ManagedState>>>,
        _dir: tempfile::TempDir,
        dir: PathBuf,
    }

    fn session(base: &str, dir: Option<tempfile::TempDir>) -> Run {
        let dir = dir.unwrap_or_else(|| tempfile::tempdir().unwrap());
        let path = dir.path().to_path_buf();
        let waits = Arc::new(Mutex::new(Vec::new()));
        let recorded = waits.clone();
        let session = ManagedSession::new(
            config(),
            base,
            DEVICE,
            Arc::new(DeviceKey::ephemeral()),
            &path,
            "1.2.3",
            Some("host".into()),
        )
        .with_sleeper(move |d| {
            recorded.lock().unwrap().push(d);
            std::future::ready(())
        });
        Run {
            session,
            waits,
            states: Arc::new(Mutex::new(Vec::new())),
            _dir: dir,
            dir: path,
        }
    }

    impl Run {
        async fn ready(&self) -> Result<AccessToken, Stop> {
            let states = self.states.clone();
            self.session
                .ready_token(&move |s| states.lock().unwrap().push(s))
                .await
        }
        fn states(&self) -> Vec<ManagedState> {
            self.states.lock().unwrap().clone()
        }
        fn waits(&self) -> Vec<u64> {
            self.waits
                .lock()
                .unwrap()
                .iter()
                .map(|d| d.as_secs())
                .collect()
        }
    }

    #[test]
    fn stream_refusals_are_classified() {
        for code in [Code::Unauthenticated, Code::PermissionDenied] {
            assert_eq!(
                classify_stream_error(&tonic::Status::new(code, "device_revoked")),
                StreamEnd::Refused("device_revoked".into())
            );
        }
        assert_eq!(
            classify_stream_error(&tonic::Status::resource_exhausted("limit")),
            StreamEnd::DeviceLimit("limit".into())
        );
        for code in [Code::Unavailable, Code::Internal, Code::Cancelled] {
            assert!(matches!(
                classify_stream_error(&tonic::Status::new(code, "x")),
                StreamEnd::Retryable(_)
            ));
        }
    }

    #[test]
    fn token_errors_decide_the_state() {
        let d = Some(Duration::from_secs(9));
        let cases = [
            (EnrollError::DeviceRevoked, Decision::Revoked),
            (EnrollError::DevicePending, Decision::Pending),
            (EnrollError::DeviceArchived, Decision::Pending),
            (EnrollError::InvalidAssertion, Decision::Reenroll),
            (
                EnrollError::TokensUnavailable { retry_after: d },
                Decision::RetryLater(d),
            ),
            (
                EnrollError::RateLimited { retry_after: None },
                Decision::RetryLater(None),
            ),
            (
                EnrollError::Network("down".into()),
                Decision::RetryLater(None),
            ),
            (
                EnrollError::Unexpected {
                    status: 502,
                    code: None,
                },
                Decision::RetryLater(None),
            ),
        ];
        for (error, want) in cases {
            assert_eq!(after_token_error(&error), want, "{error:?}");
        }
        for error in [
            EnrollError::NotEnabled,
            EnrollError::DeviceKeyMismatch,
            EnrollError::Unexpected {
                status: 418,
                code: None,
            },
            EnrollError::Signing("no".into()),
        ] {
            assert!(
                matches!(after_token_error(&error), Decision::ConfigError(_)),
                "{error:?}"
            );
        }
    }

    #[test]
    fn enroll_answers_decide_the_state() {
        let ok = |status| {
            Ok(Enrollment {
                device_id: DEVICE.into(),
                org_id: "o".into(),
                org_name: "Acme".into(),
                status,
            })
        };
        assert_eq!(
            after_enroll(&ok(EnrollmentStatus::Active)),
            Decision::Active
        );
        assert_eq!(
            after_enroll(&ok(EnrollmentStatus::Pending)),
            Decision::Pending
        );
        assert_eq!(
            after_enroll(&Err(EnrollError::DeviceRevoked)),
            Decision::Revoked
        );
        for error in [
            EnrollError::InvalidEnrollmentToken,
            EnrollError::EnrollmentTokenExpired,
            EnrollError::EnrollmentTokenExhausted,
            EnrollError::InvalidRequest("bad".into()),
            EnrollError::NotEnabled,
            // At enroll time an assertion error is not "enroll again".
            EnrollError::InvalidAssertion,
        ] {
            assert!(
                matches!(after_enroll(&Err(error.clone())), Decision::ConfigError(_)),
                "{error:?}"
            );
        }
        assert_eq!(
            after_enroll(&Err(EnrollError::Network("x".into()))),
            Decision::RetryLater(None)
        );
    }

    #[test]
    fn retry_policy() {
        let after = Duration::from_secs(42);
        assert_eq!(retry_delay(Some(after), 5), after);
        let secs: Vec<u64> = (1..=7).map(|a| retry_delay(None, a).as_secs()).collect();
        assert_eq!(secs, [2, 4, 8, 16, 32, 60, 60]);
        assert_eq!(CAPACITY_RETRY, Duration::from_secs(900));
    }

    #[test]
    fn states_serialize_in_snake_case() {
        assert_eq!(
            serde_json::to_value(ManagedState::WaitingForCapacity).unwrap(),
            "waiting_for_capacity"
        );
        assert_eq!(
            serde_json::to_value(ManagedState::ConfigError).unwrap(),
            "config_error"
        );
    }

    #[tokio::test]
    async fn enrolls_then_waits_while_pending_then_becomes_active() {
        let (base, mock) = serve(vec![
            (ENROLL, 202, enrolled("pending")),
            (TOKEN, 403, error("device_pending")),
            (TOKEN, 403, error("device_pending")),
            (TOKEN, 200, token()),
        ])
        .await;
        let run = session(&base, None);
        assert_eq!(run.session.initial_state(), ManagedState::Enrolling);
        let token = run.ready().await.unwrap();
        assert_eq!(token.secret(), "device-access");
        assert_eq!(
            run.states(),
            [
                ManagedState::Enrolling,
                ManagedState::Pending,
                ManagedState::Pending,
                ManagedState::Active
            ]
        );
        assert_eq!(run.waits(), [30, 60]);
        assert_eq!(
            *mock.calls.lock().unwrap(),
            [ENROLL, TOKEN, TOKEN, TOKEN],
            "enrolls once"
        );
        // pending → active is written back.
        let stored = Enrollment::load(&run.dir).unwrap().unwrap();
        assert_eq!(stored.status, EnrollmentStatus::Active);
        assert_eq!(stored.org_name, "Acme");
    }

    #[tokio::test]
    async fn an_enrolled_device_goes_straight_to_the_token_endpoint() {
        let (base, mock) = serve(vec![(TOKEN, 200, token())]).await;
        let dir = tempfile::tempdir().unwrap();
        Enrollment {
            device_id: DEVICE.into(),
            org_id: "org-1".into(),
            org_name: "Acme".into(),
            status: EnrollmentStatus::Active,
        }
        .save(dir.path())
        .unwrap();
        let run = session(&base, Some(dir));
        assert_eq!(run.session.initial_state(), ManagedState::Active);
        run.ready().await.unwrap();
        assert_eq!(*mock.calls.lock().unwrap(), [TOKEN]);
        assert_eq!(run.states(), [ManagedState::Active]);
    }

    #[tokio::test]
    async fn revoked_forgets_the_enrollment_and_stops() {
        let (base, _) = serve(vec![
            (ENROLL, 201, enrolled("active")),
            (TOKEN, 403, error("device_revoked")),
        ])
        .await;
        let run = session(&base, None);
        assert_eq!(run.ready().await.unwrap_err(), Stop::Revoked);
        assert_eq!(run.states().last(), Some(&ManagedState::Revoked));
        assert!(!run.dir.join(ENROLLMENT_FILE).exists());
        assert!(run.session.enrollment().is_none());
    }

    #[tokio::test]
    async fn not_enabled_is_a_configuration_error() {
        let (base, _) = serve(vec![(ENROLL, 404, json!({"detail": "Not Found"}))]).await;
        let run = session(&base, None);
        assert!(matches!(run.ready().await, Err(Stop::ConfigError(_))));
        assert_eq!(
            run.states(),
            [ManagedState::Enrolling, ManagedState::ConfigError]
        );
    }

    #[tokio::test]
    async fn tokens_unavailable_backs_off_then_succeeds() {
        let (base, _) = serve(vec![
            (ENROLL, 201, enrolled("active")),
            (TOKEN, 503, error("device_tokens_unavailable")),
            (TOKEN, 503, json!({})),
            (TOKEN, 200, token()),
        ])
        .await;
        let run = session(&base, None);
        run.ready().await.unwrap();
        // No Retry-After header here: the reconnect backoff.
        assert_eq!(run.waits(), [2, 4]);
        assert_eq!(run.states().last(), Some(&ManagedState::Active));
    }

    #[tokio::test]
    async fn an_unknown_assertion_enrolls_again_once() {
        let (base, mock) = serve(vec![
            (ENROLL, 200, enrolled("active")),
            (TOKEN, 401, error("invalid_assertion")),
            (TOKEN, 200, token()),
        ])
        .await;
        let run = session(&base, None);
        run.ready().await.unwrap();
        assert_eq!(*mock.calls.lock().unwrap(), [ENROLL, TOKEN, ENROLL, TOKEN]);
    }

    #[tokio::test]
    async fn invalidate_forces_a_new_token_request() {
        let (base, mock) = serve(vec![
            (ENROLL, 201, enrolled("active")),
            (TOKEN, 200, token()),
        ])
        .await;
        let run = session(&base, None);
        run.ready().await.unwrap();
        run.ready().await.unwrap();
        assert_eq!(mock.calls.lock().unwrap().len(), 2, "cached");
        run.session.invalidate().await;
        run.ready().await.unwrap();
        assert_eq!(mock.calls.lock().unwrap().len(), 3);
    }
}
