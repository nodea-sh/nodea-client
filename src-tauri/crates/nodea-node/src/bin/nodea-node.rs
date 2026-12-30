//! A headless node: connects to a backend over gRPC and does everything the
//! app's node does - no Tauri, no UI.
//!
//!   cargo run -p nodea-node -- \
//!     --backend http://localhost:50051 --cache-dir /tmp/node-a [--data-dir /tmp/node-a-data] \
//!     [--device-id node-a] [--token <jwt> | NODEA_ACCESS_TOKEN=<jwt>] [--memory-mb N] \
//!     (or NODEA_EMAIL, NODEA_PASSWORD, NODEA_SUPABASE_URL, NODEA_SUPABASE_ANON_KEY) \
//!     [--quic-port N] [--mdns on|off] [--local-endpoint-port N]
//!     [--p2p-test [--p2p-test-announce-fake-key]
//!      [--p2p-test-announce-as <device-id>] [--p2p-test-no-clock-offset]]
//!   cargo run -p nodea-node -- --show-local-token [--data-dir <dir>] [--local-endpoint-port N]
//!   cargo run -p nodea-node -- --enroll [--managed-config <path>] [--api-url <url>] [--data-dir <dir>]
//!
//! Every message from the backend goes to `node::handle_message`, the same
//! code the app runs: LoadModel (a whole model, downloaded into the cache dir)
//! and plain ChatCompletionRequests, LoadShard and the pool stages,
//! CancelGeneration and UnloadModel. It reports what is loaded and the files
//! in its cache dir, and reconnects with the app's backoff when the stream
//! ends (a backend restart), keeping the loaded model warm; it exits only when
//! retrying cannot help, such as refused credentials.
//! With NODEA_EMAIL and NODEA_PASSWORD it signs in to Supabase itself and
//! refreshes the token before each connection, so it runs unattended.
//! With a managed configuration and no token it enrolls with the enrollment
//! token instead, waits while the organization has not approved the device,
//! and connects with device access tokens (managed_session.rs).
//! The connection loop is this file's own; the app's, in grpc_client.rs, is
//! fuller (connection status, the user pausing).

use futures::stream::{self, StreamExt};
use nodea_node::catalogue;
use nodea_node::data_dir;
use nodea_node::local_endpoint;
use nodea_node::managed::{self, ManagedConfig};
use nodea_node::managed_session::{self, ManagedSession, ManagedState, StreamEnd};
use nodea_node::model_manager::DownloadProgress;
use nodea_node::node::{self, NodeCore, NodeEvents, PoolPart};
use nodea_node::proto::ai4_all_service_client::Ai4AllServiceClient;
use nodea_node::proto::{stream_events_request, DeviceIdentity, Heartbeat, StreamEventsRequest};
use nodea_node::reconnect;
use nodea_node::status::ModelStatus;
use nodea_node::supabase_auth::{AuthError, PasswordLogin, SupabaseSession};
use nodea_p2p::keystore::DeviceKey;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tonic::metadata::MetadataValue;
use tonic::transport::{Channel, ClientTlsConfig};
use tonic::Request;

const USAGE: &str = "usage: nodea-node --backend <grpc url> --cache-dir <dir> [--data-dir <dir>]
                  [--device-id <id>] [--token <jwt>] [--memory-mb N]
                  [--quic-port N] [--mdns on|off] [--local-endpoint-port N]
                  [--p2p-test [--p2p-test-announce-fake-key] [--p2p-test-announce-as <id>]
                              [--p2p-test-no-clock-offset]]
                  [--managed-config <path>] [--api-url <url>]
       nodea-node --show-local-token [--data-dir <dir>] [--local-endpoint-port N]
       nodea-node --enroll [--managed-config <path>] [--api-url <url>] [--data-dir <dir>]

  --backend    the backend's gRPC endpoint, e.g. http://localhost:50051
  --cache-dir  where models and parts are downloaded or cut to (and found again)
  --data-dir   where the device id and device key are kept (default ~/.nodea)
  --device-id  this node's device id; defaults to the one in --data-dir
  --token      the access token; defaults to $NODEA_ACCESS_TOKEN. Instead,
               sign in unattended with $NODEA_EMAIL, $NODEA_PASSWORD,
               $NODEA_SUPABASE_URL and $NODEA_SUPABASE_ANON_KEY: the token is
               refreshed as needed and the session kept in
               <data-dir>/supabase_session, readable by its owner only
  --managed-config
               the managed configuration (TOML with enrollment_token); default
               $NODEA_MANAGED_CONFIG, else this OS's location
               (/etc/nodea/managed.toml on Linux). Used when no token is given:
               the node enrolls with the enrollment token, waits for approval
               and connects with device access tokens
  --api-url    the backend's HTTP API base URL, for enrollment and device
               access tokens; defaults to $NODEA_API_URL
  --enroll     enroll with the managed configuration, print the status and
               exit (0 when active or pending)
  --memory-mb  total memory to report instead of the probed amount
  --quic-port  UDP port for P2P links (default: chosen by the OS)
  --mdns       announce and browse over mDNS when P2P is active (default on)
  --traversal  on|off: reach devices beyond the LAN through the reflector,
               hole punching and the blind relay nodea offers (default on)
  --port-mapping
               on|off: with traversal, ask the router to forward a port to
               the link with NAT-PMP (default on)
  --local-endpoint-port
               serve the Local API, OpenAI-compatible, on 127.0.0.1 at this
               port (0: chosen by the OS); apps call it with the local token
  --show-local-token
               print the Local API's URL and the local token, creating the
               token on first use, and exit. The token is kept in
               <data-dir>/local_token, readable by its owner only

Test only (the network e2e harness; never used by the desktop app):
  --p2p-test   register the echo/1 test purpose and obey the backend's
               P2PTestCommand, which it sends only with P2P_TEST_PURPOSES=1
  --p2p-test-announce-fake-key   announce a key that is not this device's
  --p2p-test-announce-as <id>    announce another device's id, with a fake key
  --p2p-test-no-clock-offset     check certificates and grants on the system
                                 clock, ignoring the backend's time";

const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);

struct Args {
    backend: String,
    device_id: String,
    cache_dir: PathBuf,
    data_dir: PathBuf,
    /// None in managed mode: the device credential needs the device key,
    /// loaded after the arguments.
    credentials: Option<Credentials>,
    /// The managed configuration and the API base URL, in managed mode.
    managed: Option<(ManagedConfig, String)>,
    memory_mb: Option<u32>,
    p2p: nodea_node::p2p::P2pOptions,
    local_endpoint_port: Option<u16>,
}

/// Where the access token comes from.
enum Credentials {
    /// --token or NODEA_ACCESS_TOKEN: used as given, never refreshed.
    Token(String),
    /// NODEA_EMAIL and friends: signed in and refreshed as needed.
    Supabase(Box<SupabaseSession>),
    /// A managed configuration: device access tokens.
    Device(Arc<ManagedSession>),
}

impl Credentials {
    /// The token for the next connection, or how this attempt ended.
    async fn access_token(&self) -> Result<String, Ended> {
        let result = match self {
            Credentials::Token(t) => Ok(t.clone()),
            Credentials::Supabase(s) => s.access_token().await,
            Credentials::Device(session) => {
                return session
                    .ready_token(&|state| println!("managed: {}", state_name(state)))
                    .await
                    .map(|t| t.secret().to_string())
                    .map_err(Ended::Stopped)
            }
        };
        result.map_err(|e| match e {
            AuthError::Refused(e) => Ended::Fatal(format!("sign-in refused: {e}")),
            AuthError::Unavailable(error) => Ended::Retry {
                error,
                established: false,
            },
        })
    }
}

/// The machine's hostname, sent at enrollment so an administrator can tell
/// a pending device apart. `None` if it can't be read or isn't UTF-8.
fn host_name() -> Option<String> {
    hostname::get().ok().and_then(|h| h.into_string().ok())
}

fn state_name(state: ManagedState) -> String {
    serde_json::to_value(state)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default()
}

/// The password sign-in, when all four variables are set; an error when only
/// some are, so a typo is not mistaken for "no sign-in configured".
fn password_login() -> Result<Option<PasswordLogin>, String> {
    const VARS: [&str; 4] = [
        "NODEA_EMAIL",
        "NODEA_PASSWORD",
        "NODEA_SUPABASE_URL",
        "NODEA_SUPABASE_ANON_KEY",
    ];
    let values: Vec<Option<String>> = VARS
        .iter()
        .map(|v| std::env::var(v).ok().filter(|s| !s.is_empty()))
        .collect();
    if values.iter().all(Option::is_none) {
        return Ok(None);
    }
    let missing: Vec<&str> = VARS
        .iter()
        .zip(&values)
        .filter(|(_, v)| v.is_none())
        .map(|(n, _)| *n)
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "password sign-in also needs {}",
            missing.join(", ")
        ));
    }
    let mut it = values.into_iter().map(Option::unwrap);
    Ok(Some(PasswordLogin {
        email: it.next().unwrap(),
        password: it.next().unwrap(),
        supabase_url: it.next().unwrap(),
        anon_key: it.next().unwrap(),
    }))
}

enum Mode {
    Run(Box<Args>),
    ShowLocalToken {
        data_dir: PathBuf,
        port: Option<u16>,
    },
    Enroll {
        data_dir: PathBuf,
        device_id: String,
        api_url: String,
        config: Box<ManagedConfig>,
    },
}

fn parse_args() -> Result<Mode, String> {
    let (mut backend, mut device_id, mut cache_dir) = (None, None, None);
    let mut data_dir = None;
    let mut token = std::env::var("NODEA_ACCESS_TOKEN").ok();
    let mut memory_mb = None;
    let mut p2p = nodea_node::p2p::P2pOptions::default();
    let (mut fake_key, mut announce_as) = (false, None);
    let (mut local_endpoint_port, mut show_local_token) = (None, false);
    let (mut managed_config, mut enroll) = (None, false);
    let mut api_url = std::env::var("NODEA_API_URL")
        .ok()
        .filter(|s| !s.is_empty());
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--backend" => backend = Some(value()?),
            "--device-id" => device_id = Some(value()?),
            "--cache-dir" => cache_dir = Some(PathBuf::from(value()?)),
            "--data-dir" => data_dir = Some(PathBuf::from(value()?)),
            "--token" => token = Some(value()?),
            "--memory-mb" => {
                memory_mb = Some(value()?.parse().map_err(|e| format!("--memory-mb: {e}"))?)
            }
            "--quic-port" => {
                p2p.quic_port = value()?.parse().map_err(|e| format!("--quic-port: {e}"))?
            }
            "--mdns" => {
                p2p.mdns = match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("--mdns: expected on or off, got {other:?}")),
                }
            }
            "--traversal" => {
                p2p.traversal = match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("--traversal: expected on or off, got {other:?}")),
                }
            }
            "--port-mapping" => {
                p2p.port_mapping = match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    other => {
                        return Err(format!("--port-mapping: expected on or off, got {other:?}"))
                    }
                }
            }
            "--local-endpoint-port" => {
                local_endpoint_port = Some(
                    value()?
                        .parse()
                        .map_err(|e| format!("--local-endpoint-port: {e}"))?,
                )
            }
            "--show-local-token" => show_local_token = true,
            "--managed-config" => managed_config = Some(PathBuf::from(value()?)),
            "--api-url" => api_url = Some(value()?),
            "--enroll" => enroll = true,
            "--p2p-test" => p2p.test_mode = true,
            "--p2p-test-announce-fake-key" => fake_key = true,
            "--p2p-test-announce-as" => announce_as = Some(value()?),
            "--p2p-test-no-clock-offset" => p2p.no_clock_offset = true,
            "-h" | "--help" => return Err(String::new()),
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    let data_dir = match data_dir.or_else(data_dir::default_dir) {
        Some(dir) => dir,
        None => return Err("--data-dir is required: no home directory".into()),
    };
    std::fs::create_dir_all(&data_dir).map_err(|e| format!("{}: {e}", data_dir.display()))?;
    if show_local_token {
        return Ok(Mode::ShowLocalToken {
            data_dir,
            port: local_endpoint_port,
        });
    }
    // An explicit --device-id wins (the e2e harness names its nodes); the
    // stored one otherwise, so the id is not something to pass around.
    let device_id = match device_id {
        Some(id) => id,
        None => data_dir::device_id(&data_dir).map_err(|e| format!("device id: {e}"))?,
    };
    // The managed configuration only matters without a token, so with one
    // nothing changes.
    let managed = if token.is_none() || enroll {
        managed::load(managed_config.as_deref()).map_err(|e| e.to_string())?
    } else {
        None
    };
    let managed_api = |config: ManagedConfig| match api_url.clone() {
        Some(url) => Ok((config, url)),
        None => Err("a managed configuration needs --api-url or NODEA_API_URL".to_string()),
    };
    if enroll {
        let config = managed.ok_or("--enroll needs a managed configuration")?;
        let (config, api_url) = managed_api(config)?;
        return Ok(Mode::Enroll {
            data_dir,
            device_id,
            api_url,
            config: Box::new(config),
        });
    }
    if (fake_key || announce_as.is_some()) && !p2p.test_mode {
        return Err("--p2p-test-announce-* need --p2p-test".into());
    }
    if p2p.no_clock_offset && !p2p.test_mode {
        return Err("--p2p-test-no-clock-offset needs --p2p-test".into());
    }
    // An explicit token wins over the managed configuration, which wins
    // over the password sign-in.
    let password = password_login()?;
    let (credentials, managed) = match (token, managed) {
        (Some(t), _) => (Some(Credentials::Token(t)), None),
        (None, Some(config)) => (None, Some(managed_api(config)?)),
        (None, None) => match password {
            Some(login) => (
                Some(Credentials::Supabase(Box::new(SupabaseSession::new(
                    login,
                    nodea_p2p::secret::SecretStore::File(
                        data_dir.join(nodea_node::supabase_auth::SESSION_FILE),
                    ),
                )))),
                None,
            ),
            None => return Err(
                "--token, NODEA_ACCESS_TOKEN, NODEA_EMAIL/NODEA_PASSWORD or a managed configuration is required"
                    .into(),
            ),
        },
    };
    if fake_key || announce_as.is_some() {
        let fake = nodea_p2p::keystore::DeviceKey::ephemeral().spki_sha256();
        p2p.announce_as = Some((announce_as.unwrap_or_else(|| device_id.clone()), fake));
    }
    Ok(Mode::Run(Box::new(Args {
        backend: backend.ok_or("--backend is required")?,
        device_id,
        cache_dir: cache_dir.ok_or("--cache-dir is required")?,
        data_dir,
        credentials,
        managed,
        memory_mb,
        p2p,
        local_endpoint_port,
    })))
}

fn local_token(data_dir: &std::path::Path) -> nodea_node::local_token::LocalToken {
    nodea_node::local_token::LocalToken::new(nodea_p2p::secret::SecretStore::File(
        data_dir.join(nodea_node::local_token::SECRET_NAME),
    ))
}

/// `--show-local-token`: what an app on this machine needs, on stdout only.
fn show_local_token(data_dir: &std::path::Path, port: Option<u16>) -> ! {
    match local_token(data_dir).get_or_create() {
        Ok(token) => {
            match port {
                Some(port) => println!("url: http://127.0.0.1:{port}/openai/v1"),
                None => println!("url: http://127.0.0.1:<--local-endpoint-port>/openai/v1"),
            }
            println!("token: {token}");
            std::process::exit(0)
        }
        Err(e) => {
            eprintln!("nodea-node: local token in {}: {e}", data_dir.display());
            std::process::exit(1)
        }
    }
}

/// `--local-endpoint-port`: the Local API, for as long as the process runs.
fn start_local_endpoint(args: &Args, p2p: &nodea_node::p2p::P2pRuntime) -> Result<(), String> {
    let Some(port) = args.local_endpoint_port else {
        return Ok(());
    };
    let token = local_token(&args.data_dir)
        .get_or_create()
        .map_err(|e| format!("local token in {}: {e}", args.data_dir.display()))?;
    let listener = local_endpoint::bind(port)
        .map_err(|e| format!("local endpoint on 127.0.0.1:{port}: {e}"))?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let api = local_endpoint::LocalApi::new(p2p.clone(), token, port);
    tokio::spawn(async move {
        if let Err(e) = local_endpoint::serve(listener, api, std::future::pending()).await {
            eprintln!("nodea-node: local endpoint: {e}");
        }
    });
    // Never the token itself.
    println!(
        "local API on http://127.0.0.1:{port}/openai/v1 (token: nodea-node --show-local-token)"
    );
    Ok(())
}

/// The headless node shows what it does on stdout.
/// Prints what the node does, and builds its DeviceIdentity again when the
/// resident set changes.
#[derive(Clone)]
struct Console {
    identity: Arc<IdentityArgs>,
}

impl NodeEvents for Console {
    async fn model_status(&self, status: ModelStatus) {
        // Download progress is already printed per update by the download.
        if !matches!(status, ModelStatus::Downloading { .. }) {
            println!("model: {status:?}");
        }
    }

    async fn pool_part(&self, part: Option<PoolPart>) {
        match part {
            Some(part) => println!("pool part: {:?}", part.view),
            None => println!("pool part: none"),
        }
    }

    async fn log(&self, message_type: &str, content: &str) {
        println!("[{message_type}] {content}");
    }

    fn download_progress(&self, _progress: &DownloadProgress) {}

    async fn residents_changed(&self, core: &NodeCore) -> Option<DeviceIdentity> {
        Some(identity(&self.identity, core).await)
    }
}

/// What a DeviceIdentity needs from the command line.
struct IdentityArgs {
    device_id: String,
    cache_dir: PathBuf,
    memory_mb: Option<u32>,
    traversal: bool,
    managed: bool,
}

impl IdentityArgs {
    fn from(args: &Args) -> Self {
        Self {
            device_id: args.device_id.clone(),
            cache_dir: args.cache_dir.clone(),
            memory_mb: args.memory_mb,
            traversal: args.p2p.traversal,
            managed: args.managed.is_some(),
        }
    }
}

#[tokio::main]
async fn main() {
    let mut args = match parse_args() {
        Ok(Mode::Run(args)) => *args,
        Ok(Mode::ShowLocalToken { data_dir, port }) => show_local_token(&data_dir, port),
        Ok(Mode::Enroll {
            data_dir,
            device_id,
            api_url,
            config,
        }) => enroll_and_exit(&data_dir, &device_id, &api_url, *config).await,
        Err(error) => {
            if !error.is_empty() {
                eprintln!("{error}\n");
            }
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    if let Err(e) = std::fs::create_dir_all(&args.cache_dir) {
        eprintln!("nodea-node: {}: {e}", args.cache_dir.display());
        std::process::exit(1);
    }
    let device_key = match data_dir::device_key(&args.data_dir) {
        Ok(key) => key,
        Err(e) => {
            let what = if args.managed.is_some() {
                "configuration error: "
            } else {
                ""
            };
            eprintln!(
                "nodea-node: {what}device key in {}: {e}",
                args.data_dir.display()
            );
            std::process::exit(1);
        }
    };
    println!(
        "device key {} ({})",
        nodea_p2p::keystore::hex(&device_key.spki_sha256()),
        device_key.key_storage()
    );
    if args.p2p.test_mode {
        println!("P2P TEST MODE: echo/1 registered; obeying P2PTestCommand");
    }
    let device_key = std::sync::Arc::new(device_key);
    let credentials = match (args.credentials.take(), args.managed.clone()) {
        (Some(credentials), _) => credentials,
        (None, Some((config, api_url))) => Credentials::Device(Arc::new(ManagedSession::new(
            config,
            &api_url,
            &args.device_id,
            device_key.clone(),
            &args.data_dir,
            env!("CARGO_PKG_VERSION"),
            host_name(),
        ))),
        (None, None) => unreachable!("parse_args sets one of them"),
    };
    let p2p = nodea_node::p2p::P2pRuntime::new(
        &args.device_id,
        Some(device_key.clone()),
        args.p2p.clone(),
    );
    // Outlives every connection, so a reconnect finds the model still loaded.
    let core = NodeCore::new(args.cache_dir.clone()).with_p2p(p2p);
    if let Some(mb) = args.memory_mb {
        // Size contexts for the memory this node reports, not the machine's.
        core.model_manager
            .lock()
            .await
            .set_budget_mb(nodea_node::memory::budget_mb(
                &nodea_node::memory::MemoryReport {
                    total_memory_mb: mb,
                    available_memory_mb: mb,
                    accelerator_memory_mb: None,
                },
            ));
    }
    if let Err(e) = start_local_endpoint(&args, &core.p2p) {
        eprintln!("nodea-node: {e}");
        std::process::exit(1);
    }
    let mut attempt = 0;
    // One fresh sign-in per refusal: a refused token after it means the
    // account itself is refused (removed from the org, deactivated).
    let mut signed_in_again = false;
    loop {
        let ended = match credentials.access_token().await {
            Ok(token) => run(&args, &core, &device_key, &token).await,
            Err(ended) => ended,
        };
        match ended {
            Ended::Fatal(error) => {
                eprintln!("nodea-node: {error}");
                std::process::exit(1);
            }
            Ended::Stopped(stop) => managed_stop(&args.data_dir, stop),
            Ended::Refused(error) => match &credentials {
                Credentials::Supabase(session) if !signed_in_again => {
                    eprintln!("nodea-node: {error}; signing in again");
                    session.invalidate().await;
                    signed_in_again = true;
                }
                // The token endpoint says what changed (pending, revoked...)
                // before the next attempt, after the usual backoff.
                Credentials::Device(session) => {
                    session.invalidate().await;
                    attempt += 1;
                    let delay = reconnect::retry_delay_secs(attempt);
                    eprintln!("nodea-node: {error}; checking the device in {delay}s");
                    tokio::time::sleep(Duration::from_secs(delay)).await;
                }
                _ => {
                    eprintln!("nodea-node: {error}");
                    std::process::exit(1);
                }
            },
            Ended::DeviceLimit(error) => {
                attempt = 0;
                let delay = managed_session::CAPACITY_RETRY.as_secs();
                println!("managed: {}", state_name(ManagedState::WaitingForCapacity));
                eprintln!("nodea-node: {error}; trying again in {delay}s");
                tokio::time::sleep(managed_session::CAPACITY_RETRY).await;
            }
            Ended::Retry { error, established } => {
                if established {
                    signed_in_again = false;
                }
                attempt = reconnect::attempt_after_failure(attempt + 1, established);
                let delay = reconnect::retry_delay_secs(attempt);
                eprintln!("nodea-node: {error}; reconnecting in {delay}s");
                tokio::time::sleep(Duration::from_secs(delay)).await;
            }
        }
    }
}

/// `--enroll`: enroll once, print the status, exit 0 when active or pending.
async fn enroll_and_exit(
    data_dir: &std::path::Path,
    device_id: &str,
    api_url: &str,
    config: ManagedConfig,
) -> ! {
    let key = match data_dir::device_key(data_dir) {
        Ok(key) => Arc::new(key),
        Err(e) => {
            eprintln!(
                "nodea-node: configuration error: device key in {}: {e}",
                data_dir.display()
            );
            std::process::exit(1);
        }
    };
    let session = ManagedSession::new(
        config,
        api_url,
        device_id,
        key,
        data_dir,
        env!("CARGO_PKG_VERSION"),
        host_name(),
    );
    match session.enroll().await {
        Ok(enrollment) => {
            let status = match enrollment.status {
                nodea_node::enroll::EnrollmentStatus::Active => "active",
                nodea_node::enroll::EnrollmentStatus::Pending => "pending",
            };
            println!(
                "enrolled in {} as {}: {status}",
                enrollment.org_name, enrollment.device_id
            );
            std::process::exit(0)
        }
        Err(nodea_node::enroll::EnrollError::DeviceRevoked) => {
            session.forget();
            managed_stop(data_dir, managed_session::Stop::Revoked)
        }
        Err(e) => {
            eprintln!("nodea-node: enrollment failed: {e}");
            std::process::exit(1)
        }
    }
}

/// A managed node that cannot go on. Revoked: the enrollment is already
/// forgotten and the device key goes too. The device id stays, and the backend
/// refuses it for good, so rejoining means a new id: the message says how.
fn managed_stop(data_dir: &std::path::Path, stop: managed_session::Stop) -> ! {
    if stop == managed_session::Stop::Revoked {
        if let Err(e) = data_dir::remove_device_key(data_dir) {
            eprintln!("nodea-node: could not delete the device key: {e}");
        }
        eprintln!("nodea-node: {}", removed_message(&stop, data_dir));
    } else {
        eprintln!("nodea-node: {stop}");
    }
    std::process::exit(exit_status(&stop))
}

/// What a removed node says. A removed device id can't enroll again, even
/// with a new token, so it names the file that makes the next start a new
/// device.
fn removed_message(stop: &managed_session::Stop, data_dir: &std::path::Path) -> String {
    format!(
        "{stop}; its device key and enrollment were deleted. This device can't \
         enroll again. To rejoin as a new device, delete {} and start nodea-node \
         again.",
        data_dir.join(data_dir::DEVICE_ID_FILE).display()
    )
}

/// The exit status when an administrator removed this device. Restarting
/// cannot help, so the systemd unit lists it in RestartPreventExitStatus.
const EXIT_REMOVED: i32 = 10;

fn exit_status(stop: &managed_session::Stop) -> i32 {
    match stop {
        managed_session::Stop::Revoked => EXIT_REMOVED,
        // The managed configuration can be fixed in place: try again.
        managed_session::Stop::ConfigError(_) => 1,
    }
}

/// Why a connection ended.
enum Ended {
    /// Worth another attempt. `established`: the stream had been up, so the
    /// backend was reachable moments ago and the backoff starts again.
    Retry { error: String, established: bool },
    /// The backend refused the token. Fatal for a given token; with the
    /// password sign-in, worth one new sign-in.
    Refused(String),
    /// Retrying cannot help: refused credentials, an invalid token.
    Fatal(String),
    /// Managed mode: at the organization's device limit; retried every
    /// CAPACITY_RETRY.
    DeviceLimit(String),
    /// Managed mode: revoked, or a configuration error.
    Stopped(managed_session::Stop),
}

impl Ended {
    fn from_status(context: &str, status: tonic::Status, established: bool, managed: bool) -> Self {
        let error = format!("{context}: {status}");
        if managed {
            return match managed_session::classify_stream_error(&status) {
                StreamEnd::Refused(_) => Ended::Refused(error),
                StreamEnd::DeviceLimit(_) => Ended::DeviceLimit(error),
                StreamEnd::Retryable(_) => Ended::Retry { error, established },
            };
        }
        if reconnect::is_auth_error(&status) {
            Ended::Refused(error)
        } else {
            Ended::Retry { error, established }
        }
    }
}

fn envelope(device_id: &str, msg: stream_events_request::Msg) -> StreamEventsRequest {
    StreamEventsRequest {
        msg: Some(msg),
        user_id: String::new(),
        device_id: device_id.to_string(),
    }
}

async fn identity(args: &IdentityArgs, core: &NodeCore) -> DeviceIdentity {
    let memory = nodea_node::memory::probe();
    let (total, accelerator) = match args.memory_mb {
        Some(mb) => (mb, None),
        None => (memory.total_memory_mb, memory.accelerator_memory_mb),
    };
    // What is already resident, as registry keys, so the backend adopts a
    // warm node after a reconnect instead of reloading it.
    let resident = catalogue::resident(&*core.model_manager.lock().await, &args.cache_dir);
    DeviceIdentity {
        device_id: args.device_id.clone(),
        device_type: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        device_name: format!("node {}", args.device_id),
        device_model: "nodea-node".to_string(),
        free_memory_mb: total,
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        capabilities: nodea_node::node_capabilities()
            .into_iter()
            .filter(|c| args.traversal || c != "p2p_traversal_v1")
            .chain(
                args.managed
                    .then(|| managed_session::MANAGED_CAPABILITY.to_string()),
            )
            .collect(),
        total_memory_mb: total,
        available_memory_mb: memory.available_memory_mb.min(total),
        accelerator_memory_mb: accelerator,
        loaded_model_ref: resident.model_ref,
        cached_model_refs: catalogue::cached_model_refs(&args.cache_dir),
        holdings: catalogue::scan_holdings(&args.cache_dir),
        loaded_model_n_ctx: resident.n_ctx,
        loaded_models: resident.models,
    }
}

async fn connect(backend: &str) -> Result<Channel, String> {
    let mut endpoint = Channel::from_shared(backend.to_string())
        .map_err(|e| format!("invalid backend URL {backend}: {e}"))?;
    if backend.starts_with("https://") {
        endpoint = endpoint
            .tls_config(ClientTlsConfig::new())
            .map_err(|e| format!("invalid TLS config for {backend}: {e}"))?;
    }
    // The app's keepalive: a backend cut off without a reset (the office
    // line pulled) ends the stream instead of leaving it open forever.
    endpoint
        .http2_keep_alive_interval(Duration::from_secs(reconnect::KEEPALIVE_INTERVAL_SECS))
        .keep_alive_timeout(Duration::from_secs(reconnect::KEEPALIVE_TIMEOUT_SECS))
        .keep_alive_while_idle(true)
        .connect()
        .await
        .map_err(|e| format!("cannot connect to {backend}: {e}"))
}

async fn run(args: &Args, core: &NodeCore, device_key: &DeviceKey, token: &str) -> Ended {
    let managed = args.managed.is_some();
    let mut client = match connect(&args.backend).await {
        Ok(channel) => Ai4AllServiceClient::new(channel),
        Err(error) => {
            return Ended::Retry {
                error,
                established: false,
            }
        }
    };

    let (tx, rx) = tokio::sync::mpsc::channel::<StreamEventsRequest>(100);
    let console = Console {
        identity: Arc::new(IdentityArgs::from(args)),
    };
    // DeviceIdentity, then DeviceKey (p2p shared base §4.2).
    let hello = nodea_node::p2p::hello(
        &args.device_id,
        identity(&console.identity, core).await,
        Some(device_key),
    );
    // Everything after the hello passes the telemetry sanitizer (§5.3).
    let p2p = core.p2p.clone();
    let outbound = stream::iter(hello)
        .chain(tokio_stream::wrappers::ReceiverStream::new(rx).map(move |m| p2p.sanitize(m)));
    let mut request = Request::new(outbound);
    let metadata = request.metadata_mut();
    match MetadataValue::try_from(format!("Bearer {token}")) {
        Ok(value) => metadata.insert("authorization", value),
        Err(e) => return Ended::Fatal(format!("invalid token: {e}")),
    };
    match MetadataValue::try_from(args.device_id.clone()) {
        Ok(value) => metadata.insert("device-id", value),
        Err(e) => return Ended::Fatal(format!("invalid device id: {e}")),
    };
    let mut inbound = match client.stream_events(request).await {
        Ok(response) => response.into_inner(),
        Err(status) => return Ended::from_status("stream_events refused", status, false, managed),
    };
    println!("connected to {} as {}", args.backend, args.device_id);
    core.p2p.connected(tx.clone()).await;

    let heartbeat = {
        let (tx, device_id) = (tx.clone(), args.device_id.clone());
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(HEARTBEAT_INTERVAL);
            loop {
                ticker.tick().await;
                let beat = envelope(
                    &device_id,
                    stream_events_request::Msg::Heartbeat(Heartbeat {}),
                );
                if tx.send(beat).await.is_err() {
                    return;
                }
            }
        })
    };

    let ended = loop {
        match inbound.message().await {
            Ok(Some(message)) => {
                node::handle_message(core, &console, &tx, &args.device_id, message).await
            }
            Ok(None) => {
                break Ended::Retry {
                    error: "the backend closed the stream".into(),
                    established: true,
                }
            }
            Err(status) => break Ended::from_status("stream ended", status, true, managed),
        }
    };
    heartbeat.abort();
    core.p2p.disconnected();
    ended
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_removed_device_says_how_to_rejoin_as_a_new_device() {
        let message = removed_message(
            &managed_session::Stop::Revoked,
            std::path::Path::new("/var/lib/nodea"),
        );
        assert!(message.contains("can't enroll again"), "{message}");
        assert!(
            message.contains("delete /var/lib/nodea/device_id"),
            "{message}"
        );
        assert!(!message.contains("new enrollment token"), "{message}");
    }

    #[test]
    fn a_removed_device_exits_with_the_status_the_unit_does_not_restart() {
        assert_eq!(exit_status(&managed_session::Stop::Revoked), EXIT_REMOVED);
        assert_eq!(
            exit_status(&managed_session::Stop::ConfigError("x".into())),
            1
        );
        let unit = include_str!("../../../../../packaging/linux/nodea-node/nodea-node.service");
        assert!(
            unit.lines()
                .any(|l| l == format!("RestartPreventExitStatus={EXIT_REMOVED}")),
            "nodea-node.service must not restart a removed device"
        );
    }

    #[test]
    fn host_name_is_the_machine_hostname() {
        let expected = hostname::get().unwrap().into_string().unwrap();
        assert_eq!(host_name().as_deref(), Some(expected.as_str()));
        assert!(!expected.is_empty());
    }
}
