// Settings › Local API (P2P project 2 §4.7, US-071): the app's switch for the
// node's local endpoint. Off by default. Turning it on creates the local token
// and opens the port; off closes the port and keeps the token; signing out
// closes it and deletes the token. Whether it is on, and its port, outlive a
// restart in `local_api.json`; the token is in the platform's secret store.

use nodea_node::local_endpoint::{self, LocalApi};
use nodea_node::local_token::LocalToken;
use nodea_node::p2p::P2pRuntime;
use nodea_p2p::secret::SecretStore;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{oneshot, Mutex};

/// The port tried first; when it is taken, one the OS picks. Either way the
/// port is kept, so apps configured once keep working.
pub const DEFAULT_PORT: u16 = 47615;
const CONFIG_FILE: &str = "local_api.json";

#[derive(serde::Serialize, serde::Deserialize, Default, Clone, Copy)]
struct Config {
    enabled: bool,
    port: Option<u16>,
}

/// What Settings and the Node page show.
#[derive(serde::Serialize, Debug, Clone, PartialEq, Eq)]
pub struct LocalApiView {
    pub enabled: bool,
    /// Set while the port is open.
    pub url: Option<String>,
    pub port: Option<u16>,
    /// Set while it is on; the page masks it until Show.
    pub token: Option<String>,
    pub served_last_hour: usize,
    /// Why it is not serving although on (the port is taken, say).
    pub error: Option<String>,
    /// The organization's "Direct only" (P2P project 2 §5.2).
    pub private_mode: bool,
    /// Requests refused with `private_route_unavailable` in the last hour.
    pub private_refusals_last_hour: usize,
}

struct Running {
    api: Arc<LocalApi>,
    stop: oneshot::Sender<()>,
    task: tokio::task::JoinHandle<()>,
}

pub struct LocalApiService {
    dir: PathBuf,
    token: LocalToken,
    p2p: P2pRuntime,
    default_port: u16,
    running: Mutex<Option<Running>>,
    error: std::sync::Mutex<Option<String>>,
}

impl LocalApiService {
    /// The desktop's: the token in the Keychain (macOS), DPAPI (Windows) or an
    /// owner-only file in `dir`.
    pub fn for_desktop(dir: &Path, p2p: P2pRuntime) -> Self {
        let store = SecretStore::for_desktop(
            dir,
            crate::token_store::KEYCHAIN_SERVICE,
            nodea_node::local_token::SECRET_NAME,
        );
        Self::new(dir, store, p2p, DEFAULT_PORT)
    }

    pub fn new(dir: &Path, store: SecretStore, p2p: P2pRuntime, default_port: u16) -> Self {
        Self {
            dir: dir.to_path_buf(),
            token: LocalToken::new(store),
            p2p,
            default_port,
            running: Mutex::new(None),
            error: std::sync::Mutex::new(None),
        }
    }

    /// At launch: open the port again if it was on.
    pub async fn start_saved(&self) {
        if self.config().enabled {
            if let Err(e) = self.open().await {
                eprintln!("Local API not started: {e}");
            }
        }
    }

    pub async fn set_enabled(&self, on: bool) -> Result<LocalApiView, String> {
        if on {
            let opened = self.open().await;
            // On even when the port is taken: it is tried again at launch,
            // and the page says why it is not serving.
            let config = Config {
                enabled: true,
                ..self.config()
            };
            self.save(config)?;
            opened?;
        } else {
            self.close().await;
            self.save(Config {
                enabled: false,
                ..self.config()
            })?;
        }
        Ok(self.view().await)
    }

    /// A new token; the old one stops working at once.
    pub async fn regenerate(&self) -> Result<LocalApiView, String> {
        let token = self.token.regenerate().map_err(|e| e.to_string())?;
        if let Some(running) = self.running.lock().await.as_ref() {
            running.api.set_token(token);
        }
        Ok(self.view().await)
    }

    /// Signing out closes the port and deletes the token.
    pub async fn sign_out(&self) {
        self.close().await;
        if let Err(e) = self.token.delete() {
            eprintln!("Local API: could not delete the local token: {e}");
        }
        let _ = self.save(Config {
            enabled: false,
            ..self.config()
        });
    }

    pub async fn view(&self) -> LocalApiView {
        let enabled = self.config().enabled;
        let running = self.running.lock().await;
        let port = running.as_ref().map(|r| r.api.port());
        LocalApiView {
            enabled,
            url: port.map(|p| format!("http://127.0.0.1:{p}/openai/v1")),
            port,
            token: if enabled {
                self.token.current().ok().flatten()
            } else {
                None
            },
            served_last_hour: running.as_ref().map_or(0, |r| r.api.served_last_hour()),
            error: if enabled && running.is_none() {
                self.error.lock().unwrap().clone()
            } else {
                None
            },
            private_mode: self.p2p.private(),
            private_refusals_last_hour: self.p2p.private_refusals_last_hour(),
        }
    }

    async fn open(&self) -> Result<(), String> {
        let mut running = self.running.lock().await;
        if running.is_some() {
            return Ok(());
        }
        let result = self.bind_and_serve().await;
        match result {
            Ok(r) => {
                *self.error.lock().unwrap() = None;
                *running = Some(r);
                Ok(())
            }
            Err(e) => {
                *self.error.lock().unwrap() = Some(e.clone());
                Err(e)
            }
        }
    }

    async fn bind_and_serve(&self) -> Result<Running, String> {
        let token = self.token.get_or_create().map_err(|e| e.to_string())?;
        let config = self.config();
        let listener = match config.port {
            Some(port) => local_endpoint::bind(port)
                .map_err(|e| format!("port {port} is not available: {e}"))?,
            None => local_endpoint::bind(self.default_port)
                .or_else(|_| local_endpoint::bind(0))
                .map_err(|e| format!("no port available: {e}"))?,
        };
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        if config.port != Some(port) {
            self.save(Config {
                port: Some(port),
                ..config
            })?;
        }
        let api = LocalApi::new(self.p2p.clone(), token, port);
        let (stop, stopped) = oneshot::channel();
        let task = tokio::spawn({
            let api = api.clone();
            async move {
                let shutdown = async {
                    let _ = stopped.await;
                };
                if let Err(e) = local_endpoint::serve(listener, api, shutdown).await {
                    eprintln!("Local API stopped: {e}");
                }
            }
        });
        Ok(Running { api, stop, task })
    }

    /// Returns once the port is closed.
    async fn close(&self) {
        if let Some(running) = self.running.lock().await.take() {
            let _ = running.stop.send(());
            let _ = running.task.await;
        }
    }

    fn config(&self) -> Config {
        std::fs::read(self.dir.join(CONFIG_FILE))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    fn save(&self, config: Config) -> Result<(), String> {
        let json = serde_json::to_vec(&config).map_err(|e| e.to_string())?;
        std::fs::write(self.dir.join(CONFIG_FILE), json).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn service(dir: &Path, default_port: u16) -> LocalApiService {
        LocalApiService::new(
            dir,
            SecretStore::File(dir.join("local_token")),
            P2pRuntime::disabled(),
            default_port,
        )
    }

    fn free_port() -> u16 {
        std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    async fn listening(port: u16) -> bool {
        tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .is_ok()
    }

    #[tokio::test]
    async fn it_is_off_by_default_with_no_token() {
        let dir = tempfile::tempdir().unwrap();
        let s = service(dir.path(), free_port());
        s.start_saved().await;
        let view = s.view().await;
        assert!(!view.enabled);
        assert_eq!((view.url, view.token), (None, None));
        assert!(!dir.path().join("local_token").exists());
    }

    #[tokio::test]
    async fn on_creates_the_token_and_opens_the_port_off_closes_it_and_keeps_the_token() {
        let dir = tempfile::tempdir().unwrap();
        let port = free_port();
        let s = service(dir.path(), port);
        let on = s.set_enabled(true).await.unwrap();
        assert_eq!(on.port, Some(port));
        assert_eq!(
            on.url.as_deref(),
            Some(&*format!("http://127.0.0.1:{port}/openai/v1"))
        );
        let token = on.token.clone().unwrap();
        assert!(token.starts_with("nodea_local_"));
        assert!(listening(port).await);

        let off = s.set_enabled(false).await.unwrap();
        assert_eq!((off.enabled, off.url, off.token), (false, None, None));
        assert!(!listening(port).await);

        let again = s.set_enabled(true).await.unwrap();
        assert_eq!(again.token, Some(token));
        assert_eq!(again.port, Some(port));
    }

    #[tokio::test]
    async fn on_survives_a_restart_on_the_same_port() {
        let dir = tempfile::tempdir().unwrap();
        let port = free_port();
        let token = {
            let s = service(dir.path(), port);
            let token = s.set_enabled(true).await.unwrap().token;
            s.close().await;
            token
        };
        let s = service(dir.path(), port);
        s.start_saved().await;
        let view = s.view().await;
        assert_eq!((view.port, view.token), (Some(port), token));
        assert!(listening(port).await);
    }

    #[tokio::test]
    async fn a_taken_default_port_falls_back_to_one_the_os_picks_and_keeps_it() {
        let dir = tempfile::tempdir().unwrap();
        let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let busy = taken.local_addr().unwrap().port();
        let s = service(dir.path(), busy);
        let port = s.set_enabled(true).await.unwrap().port.unwrap();
        assert_ne!(port, busy);
        s.set_enabled(false).await.unwrap();
        assert_eq!(s.set_enabled(true).await.unwrap().port, Some(port));
    }

    #[tokio::test]
    async fn a_kept_port_that_is_taken_is_reported_not_changed() {
        let dir = tempfile::tempdir().unwrap();
        let port = free_port();
        let s = service(dir.path(), port);
        s.set_enabled(true).await.unwrap();
        s.set_enabled(false).await.unwrap();
        let _taken = std::net::TcpListener::bind(("127.0.0.1", port)).unwrap();
        assert!(s.set_enabled(true).await.is_err());
        let view = s.view().await;
        assert!(view.enabled);
        assert_eq!(view.url, None);
        assert!(view.error.unwrap().contains(&port.to_string()));
    }

    /// The status of an empty-bodied request with `token`.
    async fn status_with(port: u16, token: &str) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut c = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();
        let request = format!(
            "POST /openai/v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\
             Authorization: Bearer {token}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
        );
        c.write_all(request.as_bytes()).await.unwrap();
        let mut response = String::new();
        c.read_to_string(&mut response).await.unwrap();
        response.split_whitespace().nth(1).unwrap().to_string()
    }

    #[tokio::test]
    async fn regenerate_replaces_the_token_of_the_running_endpoint_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let port = free_port();
        let s = service(dir.path(), port);
        let old = s.set_enabled(true).await.unwrap().token.unwrap();
        assert_eq!(status_with(port, &old).await, "400");
        let new = s.regenerate().await.unwrap().token.unwrap();
        assert_ne!(old, new);
        assert_eq!(status_with(port, &old).await, "401");
        // Past the token: refused for its empty body.
        assert_eq!(status_with(port, &new).await, "400");
    }

    #[tokio::test]
    async fn signing_out_closes_the_port_and_deletes_the_token() {
        let dir = tempfile::tempdir().unwrap();
        let port = free_port();
        let s = service(dir.path(), port);
        let old = s.set_enabled(true).await.unwrap().token.unwrap();
        s.sign_out().await;
        assert!(!listening(port).await);
        assert!(!dir.path().join("local_token").exists());
        assert!(!s.view().await.enabled);
        // Signing in again and turning it on makes a new one.
        assert_ne!(s.set_enabled(true).await.unwrap().token.unwrap(), old);
    }
}
