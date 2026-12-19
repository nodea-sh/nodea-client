//! Unattended sign-in for the headless node: Supabase's email+password grant,
//! then the refresh grant, so `nodea-node` can run for days with no one at a
//! browser. The desktop app has its own sign-in (src-tauri/src/auth.rs, with
//! compile-time Supabase settings); this one is configured at run time.
//!
//! The session (access token, refresh token, expiry) is kept in an owner-only
//! file in the data dir, so a restart refreshes instead of signing in again.
//! The backend checks the access token only when a stream opens, so a token is
//! needed per connection, not per message.

use nodea_p2p::secret::SecretStore;
use serde::{Deserialize, Serialize};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;

/// The file the session is kept in, inside the data dir.
pub const SESSION_FILE: &str = "supabase_session";

/// A token this close to its expiry is refreshed before use: a connection
/// attempt with it could otherwise be refused.
const EXPIRY_MARGIN_SECS: u64 = 120;

/// What signing in needs.
#[derive(Clone)]
pub struct PasswordLogin {
    /// The project URL, e.g. https://xyz.supabase.co (no trailing /auth/v1).
    pub supabase_url: String,
    /// The project's anon (publishable) key, sent as `apikey`.
    pub anon_key: String,
    pub email: String,
    pub password: String,
}

/// Why no token could be had.
#[derive(Debug, PartialEq, Eq)]
pub enum AuthError {
    /// Supabase refused the credentials: retrying cannot help.
    Refused(String),
    /// Supabase could not be reached or failed: worth another attempt.
    Unavailable(String),
}

impl std::fmt::Display for AuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AuthError::Refused(e) => write!(f, "sign-in refused: {e}"),
            AuthError::Unavailable(e) => write!(f, "sign-in unavailable: {e}"),
        }
    }
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Debug)]
struct Session {
    access_token: String,
    refresh_token: String,
    /// Unix seconds.
    expires_at: u64,
}

#[derive(Deserialize)]
struct TokenResponse {
    access_token: String,
    refresh_token: String,
    #[serde(default)]
    expires_at: Option<u64>,
    #[serde(default)]
    expires_in: Option<u64>,
}

pub struct SupabaseSession {
    login: PasswordLogin,
    store: SecretStore,
    client: reqwest::Client,
    session: Mutex<Option<Session>>,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl SupabaseSession {
    /// Picks up the session a previous run stored, if it can be read.
    pub fn new(login: PasswordLogin, store: SecretStore) -> Self {
        let session = store
            .load()
            .ok()
            .flatten()
            .and_then(|bytes| serde_json::from_slice::<Session>(&bytes).ok());
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_default();
        Self {
            login,
            store,
            client,
            session: Mutex::new(session),
        }
    }

    /// A token good for opening a stream now: the stored one while it is
    /// fresh, else a refreshed one, else a new sign-in.
    pub async fn access_token(&self) -> Result<String, AuthError> {
        let mut guard = self.session.lock().await;
        if let Some(s) = guard.as_ref() {
            if s.expires_at > now() + EXPIRY_MARGIN_SECS {
                return Ok(s.access_token.clone());
            }
        }
        let refreshed = match guard.as_ref() {
            Some(s) => match self.refresh(&s.refresh_token).await {
                Ok(s) => Some(s),
                // A refresh token that was revoked or already used: sign in.
                Err(AuthError::Refused(e)) => {
                    eprintln!("nodea-node: refresh refused ({e}); signing in again");
                    None
                }
                Err(e) => return Err(e),
            },
            None => None,
        };
        let session = match refreshed {
            Some(s) => s,
            None => self.sign_in().await?,
        };
        if let Err(e) = self
            .store
            .save(&serde_json::to_vec(&session).unwrap_or_default())
        {
            // Not fatal: the next start signs in again.
            eprintln!("nodea-node: cannot store the session: {e}");
        }
        let token = session.access_token.clone();
        *guard = Some(session);
        Ok(token)
    }

    /// The backend refused the token: forget the session so the next
    /// `access_token` signs in with the password.
    pub async fn invalidate(&self) {
        *self.session.lock().await = None;
        let _ = self.store.delete();
    }

    async fn sign_in(&self) -> Result<Session, AuthError> {
        #[derive(Serialize)]
        struct Body<'a> {
            email: &'a str,
            password: &'a str,
        }
        let session = self
            .grant(
                "password",
                &Body {
                    email: &self.login.email,
                    password: &self.login.password,
                },
            )
            .await?;
        println!("signed in as {}", self.login.email);
        Ok(session)
    }

    async fn refresh(&self, refresh_token: &str) -> Result<Session, AuthError> {
        #[derive(Serialize)]
        struct Body<'a> {
            refresh_token: &'a str,
        }
        self.grant("refresh_token", &Body { refresh_token }).await
    }

    async fn grant<B: Serialize>(&self, grant_type: &str, body: &B) -> Result<Session, AuthError> {
        let url = format!(
            "{}/auth/v1/token?grant_type={grant_type}",
            self.login.supabase_url.trim_end_matches('/')
        );
        let response = self
            .client
            .post(&url)
            .header("apikey", &self.login.anon_key)
            .json(body)
            .send()
            .await
            .map_err(|e| AuthError::Unavailable(format!("{grant_type} grant: {e}")))?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            let error = format!("{grant_type} grant: HTTP {status}: {text}");
            // 400/401/403/422: bad credentials or token. 429 and 5xx pass.
            return Err(
                if status.is_client_error() && status != reqwest::StatusCode::TOO_MANY_REQUESTS {
                    AuthError::Refused(error)
                } else {
                    AuthError::Unavailable(error)
                },
            );
        }
        let r: TokenResponse = response
            .json()
            .await
            .map_err(|e| AuthError::Unavailable(format!("{grant_type} grant: {e}")))?;
        let expires_at = r
            .expires_at
            .or_else(|| r.expires_in.map(|s| now() + s))
            .unwrap_or_else(|| now() + 3600);
        Ok(Session {
            access_token: r.access_token,
            refresh_token: r.refresh_token,
            expires_at,
        })
    }
}
