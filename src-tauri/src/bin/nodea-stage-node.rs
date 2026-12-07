//! A headless pool member: connects to a backend over gRPC and serves only
//! the stage half of the protocol (spec §8.4, ADR-011) - no Tauri, no UI.
//!
//!   cargo run --bin nodea-stage-node -- \
//!     --backend http://localhost:50051 --device-id stage-a --cache-dir /tmp/stage-a \
//!     [--token <jwt> | NODEA_ACCESS_TOKEN=<jwt>] [--memory-mb N]
//!
//! It handles LoadShard (a cached partial, or the app's local cut / ranged
//! download), pooled ChatCompletionRequests, StageForward, EndStage and
//! CancelGeneration, through the same `stage` module the app uses. Whole-model
//! work (LoadModel, plain requests) is refused: a stage node only holds a part.
//! It reports the files in its cache dir as holdings, and reconnects with the
//! app's backoff when the stream ends (a backend restart); it exits only when
//! retrying cannot help, such as refused credentials.
//! Used by the two-node end-to-end test (task 028); the app's own connection
//! loop in grpc_client.rs is a separate, fuller implementation.

use ai4all_tauri::catalogue;
use ai4all_tauri::generations::Generations;
use ai4all_tauri::model_manager::{create_model_manager, SharedModelManager};
use ai4all_tauri::proto::ai4_all_service_client::Ai4AllServiceClient;
use ai4all_tauri::proto::{
    stream_events_request, DeviceIdentity, Heartbeat, LoadShard, ModelLoadStatus, PoolPlacement,
    StreamEventsRequest,
};
use ai4all_tauri::protocol::{self, ServerAction};
use ai4all_tauri::reconnect;
use ai4all_tauri::stage::{self, Outbox, SliceEngine, StageRouter, StageSessions};
use futures::stream::{self, StreamExt};
use nodea_inference::wire;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tonic::metadata::MetadataValue;
use tonic::transport::{Channel, ClientTlsConfig};
use tonic::Request;

const USAGE: &str =
    "usage: nodea-stage-node --backend <grpc url> --device-id <id> --cache-dir <dir>
                        [--token <jwt>] [--memory-mb N]

  --backend    the backend's gRPC endpoint, e.g. http://localhost:50051
  --device-id  this node's device id
  --cache-dir  where parts are cut or downloaded to (and found again)
  --token      the access token; defaults to $NODEA_ACCESS_TOKEN
  --memory-mb  total memory to report instead of the probed amount";

const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);

struct Args {
    backend: String,
    device_id: String,
    cache_dir: PathBuf,
    token: String,
    memory_mb: Option<u32>,
}

fn parse_args() -> Result<Args, String> {
    let (mut backend, mut device_id, mut cache_dir) = (None, None, None);
    let mut token = std::env::var("NODEA_ACCESS_TOKEN").ok();
    let mut memory_mb = None;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--backend" => backend = Some(value()?),
            "--device-id" => device_id = Some(value()?),
            "--cache-dir" => cache_dir = Some(PathBuf::from(value()?)),
            "--token" => token = Some(value()?),
            "--memory-mb" => {
                memory_mb = Some(value()?.parse().map_err(|e| format!("--memory-mb: {e}"))?)
            }
            "-h" | "--help" => return Err(String::new()),
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(Args {
        backend: backend.ok_or("--backend is required")?,
        device_id: device_id.ok_or("--device-id is required")?,
        cache_dir: cache_dir.ok_or("--cache-dir is required")?,
        token: token.ok_or("--token or NODEA_ACCESS_TOKEN is required")?,
        memory_mb,
    })
}

#[tokio::main]
async fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(error) => {
            if !error.is_empty() {
                eprintln!("{error}\n");
            }
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    let mut attempt = 0;
    loop {
        match run(&args).await {
            Ended::Fatal(error) => {
                eprintln!("nodea-stage-node: {error}");
                std::process::exit(1);
            }
            Ended::Retry { error, established } => {
                attempt = reconnect::attempt_after_failure(attempt + 1, established);
                let delay = reconnect::retry_delay_secs(attempt);
                eprintln!("nodea-stage-node: {error}; reconnecting in {delay}s");
                tokio::time::sleep(Duration::from_secs(delay)).await;
            }
        }
    }
}

/// Why a connection ended.
enum Ended {
    /// Worth another attempt. `established`: the stream had been up, so the
    /// backend was reachable moments ago and the backoff starts again.
    Retry { error: String, established: bool },
    /// Retrying cannot help: refused credentials, an unusable cache dir.
    Fatal(String),
}

impl Ended {
    fn from_status(context: &str, status: tonic::Status, established: bool) -> Self {
        let error = format!("{context}: {status}");
        if reconnect::is_auth_error(&status) {
            Ended::Fatal(error)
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

fn identity(args: &Args) -> DeviceIdentity {
    let memory = ai4all_tauri::memory::probe();
    let (total, accelerator) = match args.memory_mb {
        Some(mb) => (mb, None),
        None => (memory.total_memory_mb, memory.accelerator_memory_mb),
    };
    DeviceIdentity {
        device_id: args.device_id.clone(),
        device_type: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        device_name: format!("stage node {}", args.device_id),
        device_model: "nodea-stage-node".to_string(),
        free_memory_mb: total,
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        capabilities: ai4all_tauri::node_capabilities(),
        total_memory_mb: total,
        available_memory_mb: memory.available_memory_mb.min(total),
        accelerator_memory_mb: accelerator,
        loaded_model_ref: None,
        cached_model_refs: catalogue::cached_model_refs(&args.cache_dir),
        holdings: catalogue::scan_holdings(&args.cache_dir),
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
    endpoint
        .connect()
        .await
        .map_err(|e| format!("cannot connect to {backend}: {e}"))
}

async fn run(args: &Args) -> Ended {
    if let Err(e) = std::fs::create_dir_all(&args.cache_dir) {
        return Ended::Fatal(format!("{}: {e}", args.cache_dir.display()));
    }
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
    let hello = envelope(
        &args.device_id,
        stream_events_request::Msg::DeviceIdentity(identity(args)),
    );
    let outbound =
        stream::once(async move { hello }).chain(tokio_stream::wrappers::ReceiverStream::new(rx));
    let mut request = Request::new(outbound);
    let metadata = request.metadata_mut();
    match MetadataValue::try_from(format!("Bearer {}", args.token)) {
        Ok(value) => metadata.insert("authorization", value),
        Err(e) => return Ended::Fatal(format!("invalid token: {e}")),
    };
    match MetadataValue::try_from(args.device_id.clone()) {
        Ok(value) => metadata.insert("device-id", value),
        Err(e) => return Ended::Fatal(format!("invalid device id: {e}")),
    };
    let mut inbound = match client.stream_events(request).await {
        Ok(response) => response.into_inner(),
        Err(status) => return Ended::from_status("stream_events refused", status, false),
    };
    println!("connected to {} as {}", args.backend, args.device_id);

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

    let model_manager = create_model_manager(args.cache_dir.clone());
    let generations = Arc::new(Generations::new());
    let router = StageRouter {
        sessions: Arc::new(StageSessions::new()),
        generations: generations.clone(),
        engine: Arc::new(SliceEngine {
            model_manager: model_manager.clone(),
        }),
        outbox: tx.clone(),
        device_id: args.device_id.clone(),
    };
    // One load at a time, as the app's model_switch lock does.
    let switch = Arc::new(tokio::sync::Mutex::new(()));

    let ended = loop {
        let message = match inbound.message().await {
            Ok(Some(message)) => message,
            Ok(None) => {
                break Ended::Retry {
                    error: "the backend closed the stream".into(),
                    established: true,
                }
            }
            Err(status) => break Ended::from_status("stream ended", status, true),
        };
        let Some(action) = router.route(protocol::classify(message)).await else {
            continue;
        };
        match action {
            ServerAction::LoadShard(shard) => {
                let (model_manager, outbox, device_id, cache_dir, switch) = (
                    model_manager.clone(),
                    tx.clone(),
                    args.device_id.clone(),
                    args.cache_dir.clone(),
                    switch.clone(),
                );
                tokio::spawn(async move {
                    let _switch = switch.lock().await;
                    load_shard(&model_manager, &cache_dir, &outbox, &device_id, *shard).await;
                });
            }
            ServerAction::Cancel { request_id } => {
                generations.cancel(&request_id).await;
            }
            ServerAction::Unload => {
                let _switch = switch.lock().await;
                model_manager.lock().await.unload();
                println!("unloaded");
            }
            ServerAction::Generate { request_id, .. } => {
                let error = wire::generation_error(
                    &request_id,
                    "this stage node serves pooled requests only",
                );
                let _ = tx
                    .send(envelope(
                        &args.device_id,
                        stream_events_request::Msg::GeneratedText(error),
                    ))
                    .await;
            }
            ServerAction::LoadModel { model_key, .. } => {
                let status = load_status(&model_key, "failed", None);
                let _ = tx
                    .send(envelope(
                        &args.device_id,
                        stream_events_request::Msg::ModelLoadStatus(ModelLoadStatus {
                            error: Some("this stage node loads pool parts only".into()),
                            ..status
                        }),
                    ))
                    .await;
            }
            ServerAction::Malformed { request_id } => {
                eprintln!("ignoring a message with nothing in it (request {request_id})");
            }
            // The router consumes every stage message.
            ServerAction::Stage { .. }
            | ServerAction::StageForward(_)
            | ServerAction::EndStage { .. } => {}
        }
    };
    heartbeat.abort();
    ended
}

fn load_status(model_key: &str, status: &str, placement: Option<PoolPlacement>) -> ModelLoadStatus {
    ModelLoadStatus {
        model_ref: model_key.to_string(),
        status: status.to_string(),
        progress_pct: None,
        load_ms: None,
        error: None,
        placement,
    }
}

/// LoadShard: get the part on disk the way the app does (a cached partial, or
/// a local cut / ranged download of only its bytes), load it, and report
/// "loading" then "ready" or "failed" with the placement.
async fn load_shard(
    model_manager: &SharedModelManager,
    cache_dir: &Path,
    outbox: &Outbox,
    device_id: &str,
    shard: LoadShard,
) {
    let report = |status: &str, error: Option<String>| {
        let message = envelope(
            device_id,
            stream_events_request::Msg::ModelLoadStatus(ModelLoadStatus {
                error,
                ..load_status(&shard.model_key, status, shard.placement.clone())
            }),
        );
        async move {
            if outbox.send(message).await.is_err() {
                eprintln!("could not report a load status: the connection is gone");
            }
        }
    };
    report("loading", None).await;
    let started = std::time::Instant::now();
    match fetch_and_load(model_manager, cache_dir, &shard).await {
        Ok(file_name) => {
            println!("loaded {file_name} in {} ms", started.elapsed().as_millis());
            report("ready", None).await;
        }
        Err(error) => {
            eprintln!("LoadShard failed: {error}");
            report("failed", Some(error)).await;
        }
    }
}

async fn fetch_and_load(
    model_manager: &SharedModelManager,
    cache_dir: &Path,
    shard: &LoadShard,
) -> Result<String, String> {
    let plan = stage::plan_shard(shard)?;
    println!(
        "LoadShard: {} layers [{}, {})",
        plan.file_name, plan.range.start, plan.range.end
    );
    if model_manager
        .lock()
        .await
        .is_model_loaded_and_matches(&plan.file_name)
    {
        return Ok(plan.file_name);
    }
    let dest = cache_dir.join(&plan.file_name);
    if !dest.exists() {
        let local = local_sources(cache_dir, &shard.model_name);
        let (dest, shard, range) = (dest.clone(), shard.clone(), plan.range);
        tokio::task::spawn_blocking(move || {
            use nodea_inference::partial::{download_partial, http::HttpRangeSource, Source};
            let net = HttpRangeSource::new(&shard.model_ref, &shard.revision, &shard.model_name)?;
            let source = Source {
                net: &net,
                repo: shard.model_ref.clone(),
                revision: shard.revision.clone(),
                filename: shard.model_name.clone(),
                expected_file_sha256: shard.file_sha256.clone(),
            };
            download_partial(&source, range.start, range.end, &dest, &local)
                .map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| format!("the part download panicked: {e}"))??;
    }
    model_manager
        .lock()
        .await
        .load_part(&dest, plan.range)
        .await?;
    Ok(plan.file_name)
}

/// Local files of the same model a part can be cut from (§9.3): the whole
/// file, and any partial of it. The same selection the app makes.
fn local_sources(cache_dir: &Path, model_name: &str) -> Vec<PathBuf> {
    use nodea_inference::partial::{self, naming::gguf_stem, Holding};
    let Some(stem) = gguf_stem(model_name) else {
        return Vec::new();
    };
    let Ok(scan) = partial::scan(cache_dir) else {
        return Vec::new();
    };
    scan.holdings
        .into_iter()
        .filter_map(|holding| match holding {
            Holding::Whole { path, file_name } if file_name == model_name => Some(path),
            Holding::Partial {
                path, file_name, ..
            } => partial::parse_partial_file_name(&file_name)
                .filter(|(s, _)| s == stem)
                .map(|_| path),
            _ => None,
        })
        .collect()
}
