//! The headless node's unattended Supabase sign-in, against a mock
//! `/auth/v1/token` endpoint.

use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode, Uri};
use axum::response::IntoResponse;
use axum::routing::post;
use axum::Router;
use nodea_node::supabase_auth::{AuthError, PasswordLogin, SupabaseSession, SESSION_FILE};
use nodea_p2p::secret::SecretStore;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Default)]
struct Mock {
    /// "password" or "refresh_token", in order.
    grants: Vec<String>,
    /// Bodies, in order.
    bodies: Vec<Value>,
    /// The anon key each request carried.
    apikeys: Vec<String>,
    /// Status to answer each grant type with; 200 when absent.
    status: HashMap<String, u16>,
    issued: u32,
}

type Shared = Arc<Mutex<Mock>>;

fn reply(status: StatusCode, body: Value) -> axum::response::Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

async fn token(
    State(mock): State<Shared>,
    uri: Uri,
    headers: HeaderMap,
    body: String,
) -> axum::response::Response {
    let mut m = mock.lock().unwrap();
    let grant = uri
        .query()
        .and_then(|q| q.strip_prefix("grant_type="))
        .unwrap_or("")
        .to_string();
    m.grants.push(grant.clone());
    m.bodies.push(serde_json::from_str(&body).unwrap());
    m.apikeys.push(
        headers
            .get("apikey")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string(),
    );
    let status = *m.status.get(&grant).unwrap_or(&200);
    if status != 200 {
        return reply(
            StatusCode::from_u16(status).unwrap(),
            json!({"error": "nope"}),
        );
    }
    m.issued += 1;
    let n = m.issued;
    reply(
        StatusCode::OK,
        json!({
            "access_token": format!("access-{n}"),
            "refresh_token": format!("refresh-{n}"),
            "expires_in": 3600,
            "token_type": "bearer",
        }),
    )
}

async fn serve() -> (String, Shared) {
    let mock: Shared = Arc::default();
    let app = Router::new()
        .route("/auth/v1/token", post(token))
        .with_state(mock.clone());
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(
        axum::Server::from_tcp(listener)
            .unwrap()
            .serve(app.into_make_service()),
    );
    (url, mock)
}

fn login(url: &str) -> PasswordLogin {
    PasswordLogin {
        supabase_url: format!("{url}/"),
        anon_key: "anon-key".into(),
        email: "demo+maya@getnodea.com".into(),
        password: "s3cret".into(),
    }
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

fn store(dir: &tempfile::TempDir) -> SecretStore {
    SecretStore::File(dir.path().join(SESSION_FILE))
}

fn stored(dir: &tempfile::TempDir, access: &str, refresh: &str, expires_at: u64) {
    let session =
        json!({"access_token": access, "refresh_token": refresh, "expires_at": expires_at});
    store(dir).save(session.to_string().as_bytes()).unwrap();
}

#[tokio::test]
async fn with_no_session_it_signs_in_with_the_password_and_keeps_the_session() {
    let (url, mock) = serve().await;
    let dir = tempfile::tempdir().unwrap();
    let session = SupabaseSession::new(login(&url), store(&dir));

    assert_eq!(session.access_token().await.unwrap(), "access-1");
    // Fresh: the second call does not go to Supabase.
    assert_eq!(session.access_token().await.unwrap(), "access-1");

    let m = mock.lock().unwrap();
    assert_eq!(m.grants, ["password"]);
    assert_eq!(
        m.bodies[0],
        json!({"email": "demo+maya@getnodea.com", "password": "s3cret"})
    );
    assert_eq!(m.apikeys[0], "anon-key");
    let kept: Value = serde_json::from_slice(&store(&dir).load().unwrap().unwrap()).unwrap();
    assert_eq!(kept["refresh_token"], "refresh-1");
}

#[cfg(unix)]
#[tokio::test]
async fn the_session_file_is_readable_by_its_owner_only() {
    use std::os::unix::fs::PermissionsExt;
    let (url, _mock) = serve().await;
    let dir = tempfile::tempdir().unwrap();
    SupabaseSession::new(login(&url), store(&dir))
        .access_token()
        .await
        .unwrap();
    let mode = std::fs::metadata(dir.path().join(SESSION_FILE))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o077, 0, "mode {mode:o}");
}

#[tokio::test]
async fn a_fresh_stored_session_is_used_without_signing_in() {
    let (url, mock) = serve().await;
    let dir = tempfile::tempdir().unwrap();
    stored(&dir, "kept-access", "kept-refresh", now() + 3000);

    let session = SupabaseSession::new(login(&url), store(&dir));
    assert_eq!(session.access_token().await.unwrap(), "kept-access");
    assert!(mock.lock().unwrap().grants.is_empty());
}

#[tokio::test]
async fn an_expiring_session_is_refreshed() {
    let (url, mock) = serve().await;
    let dir = tempfile::tempdir().unwrap();
    stored(&dir, "old-access", "kept-refresh", now() + 30);

    let session = SupabaseSession::new(login(&url), store(&dir));
    assert_eq!(session.access_token().await.unwrap(), "access-1");
    let m = mock.lock().unwrap();
    assert_eq!(m.grants, ["refresh_token"]);
    assert_eq!(m.bodies[0], json!({"refresh_token": "kept-refresh"}));
}

#[tokio::test]
async fn a_refused_refresh_falls_back_to_the_password() {
    let (url, mock) = serve().await;
    mock.lock()
        .unwrap()
        .status
        .insert("refresh_token".into(), 400);
    let dir = tempfile::tempdir().unwrap();
    stored(&dir, "old-access", "revoked-refresh", 0);

    let session = SupabaseSession::new(login(&url), store(&dir));
    assert_eq!(session.access_token().await.unwrap(), "access-1");
    assert_eq!(mock.lock().unwrap().grants, ["refresh_token", "password"]);
}

#[tokio::test]
async fn a_failing_refresh_is_retried_later_not_replaced_by_a_sign_in() {
    let (url, mock) = serve().await;
    mock.lock()
        .unwrap()
        .status
        .insert("refresh_token".into(), 503);
    let dir = tempfile::tempdir().unwrap();
    stored(&dir, "old-access", "kept-refresh", 0);

    let session = SupabaseSession::new(login(&url), store(&dir));
    assert!(matches!(
        session.access_token().await,
        Err(AuthError::Unavailable(_))
    ));
    assert_eq!(mock.lock().unwrap().grants, ["refresh_token"]);
}

#[tokio::test]
async fn a_wrong_password_is_refused_and_rate_limits_are_not() {
    let (url, mock) = serve().await;
    let dir = tempfile::tempdir().unwrap();
    let session = SupabaseSession::new(login(&url), store(&dir));

    mock.lock().unwrap().status.insert("password".into(), 400);
    assert!(matches!(
        session.access_token().await,
        Err(AuthError::Refused(_))
    ));

    mock.lock().unwrap().status.insert("password".into(), 429);
    assert!(matches!(
        session.access_token().await,
        Err(AuthError::Unavailable(_))
    ));
}

#[tokio::test]
async fn an_unreachable_supabase_is_unavailable() {
    let dir = tempfile::tempdir().unwrap();
    let session = SupabaseSession::new(login("http://127.0.0.1:9"), store(&dir));
    assert!(matches!(
        session.access_token().await,
        Err(AuthError::Unavailable(_))
    ));
}

#[tokio::test]
async fn after_invalidate_it_signs_in_again() {
    let (url, mock) = serve().await;
    let dir = tempfile::tempdir().unwrap();
    stored(&dir, "kept-access", "kept-refresh", now() + 3000);
    let session = SupabaseSession::new(login(&url), store(&dir));
    assert_eq!(session.access_token().await.unwrap(), "kept-access");

    session.invalidate().await;
    assert!(store(&dir).load().unwrap().is_none());
    assert_eq!(session.access_token().await.unwrap(), "access-1");
    assert_eq!(mock.lock().unwrap().grants, ["password"]);
}
