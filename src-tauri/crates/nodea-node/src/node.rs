//! What a node does with the backend's messages, without Tauri: load a whole
//! model or a pool part, generate, cancel, unload, and run pool stages. The
//! app (grpc_client.rs) and the headless `nodea-node` binary both hand every
//! inbound message to [`handle_message`]; each owns its own connection loop
//! and shows what happens through its own [`NodeEvents`].

use crate::catalogue;
use crate::generations::{DrainOutcome, Generations};
use crate::model_manager::{self, SharedModelManager, INSUFFICIENT_DISK};
use crate::proto::{
    stream_events_request, DeviceIdentity, LoadShard, ModelLoadStatus, PoolPlacement,
    StreamEventsRequest, StreamEventsResponse,
};
use crate::protocol::{self, ServerAction};
use crate::reload::{self, LoadTarget, ReloadEvent, ReloadTimeouts};
use crate::stage::{self, SliceEngine, StageRouter, StageSessions};
use crate::status;
use nodea_inference::wire;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

/// Where the node's messages to the backend go.
pub type Outbox = tokio::sync::mpsc::Sender<StreamEventsRequest>;

/// The node's model state. Lives as long as the process, across reconnects,
/// so a reconnect finds the model it had still warm.
#[derive(Clone)]
pub struct NodeCore {
    pub model_manager: SharedModelManager,
    /// In-flight generations: per-request cancellation, and the gate a model
    /// switch closes to drain them (see generations.rs).
    pub generations: Arc<Generations>,
    /// Open pool stage sessions, by request id (see stage.rs).
    pub stage_sessions: Arc<StageSessions>,
    /// Also inside model_manager, but a download has to reach it without
    /// taking that lock (see reload.rs).
    pub model_cache_dir: Arc<PathBuf>,
    /// Held for a whole model switch. A reconnect re-sends LoadModel, and with
    /// the download outside the model_manager lock nothing else would stop two
    /// switches downloading the same file at once.
    pub model_switch: Arc<Mutex<()>>,
    /// The P2P shared base on this node; disabled until set with `with_p2p`.
    pub p2p: crate::p2p::P2pRuntime,
}

impl NodeCore {
    pub fn new(cache_dir: PathBuf) -> Self {
        Self {
            model_manager: model_manager::create_model_manager(cache_dir.clone()),
            generations: Arc::new(Generations::new()),
            stage_sessions: Arc::new(StageSessions::new()),
            model_cache_dir: Arc::new(cache_dir),
            model_switch: Arc::new(Mutex::new(())),
            p2p: crate::p2p::P2pRuntime::disabled(),
        }
    }

    pub fn with_p2p(mut self, p2p: crate::p2p::P2pRuntime) -> Self {
        p2p.serve_stages(self.stage_sessions.clone());
        p2p.serve_inference(
            Arc::new(crate::infer::ModelGenerator {
                model_manager: self.model_manager.clone(),
                cache_dir: (*self.model_cache_dir).clone(),
            }),
            self.generations.clone(),
        );
        p2p.serve_embeddings(
            Arc::new(crate::infer::ModelGenerator {
                model_manager: self.model_manager.clone(),
                cache_dir: (*self.model_cache_dir).clone(),
            }),
            self.generations.clone(),
        );
        self.p2p = p2p;
        self
    }
}

/// How a node shows what it is doing. The app updates its status, tray and
/// message log; the headless node prints.
pub trait NodeEvents: Clone + Send + Sync + 'static {
    fn model_status(&self, status: status::ModelStatus) -> impl Future<Output = ()> + Send;
    /// The pool part this device holds, or None once it holds none.
    fn pool_part(&self, part: Option<PoolPart>) -> impl Future<Output = ()> + Send;
    fn log(&self, message_type: &str, content: &str) -> impl Future<Output = ()> + Send;
    /// Every progress callback of a whole-model download.
    fn download_progress(&self, progress: &model_manager::DownloadProgress);
    /// The set of resident models changed (a load, a failed load, an
    /// unload). Returns the DeviceIdentity to send the backend again, so it
    /// sees every resident (R2.7); None sends nothing.
    fn residents_changed(
        &self,
        _core: &NodeCore,
    ) -> impl Future<Output = Option<DeviceIdentity>> + Send {
        async { None }
    }
}

/// After a change to the resident set: tell `events`, and send the backend
/// the DeviceIdentity it returns.
async fn residents_changed<E: NodeEvents>(
    core: &NodeCore,
    events: &E,
    tx: &Outbox,
    device_id: &str,
) {
    let Some(identity) = events.residents_changed(core).await else {
        return;
    };
    let message = StreamEventsRequest {
        msg: Some(stream_events_request::Msg::DeviceIdentity(identity)),
        user_id: String::new(),
        device_id: device_id.to_string(),
    };
    if let Err(e) = tx.send(message).await {
        eprintln!("Could not send the DeviceIdentity again: {}", e);
    }
}

/// The error_code a request gets when the model it names is not resident,
/// or when it names none and the node has no single chat model (R1.4).
pub const MODEL_NOT_LOADED: &str = "model_not_loaded";

/// Handle one message from the backend. Stage messages (a pooled request,
/// StageForward, EndStage) go to `stage::StageRouter`; it hands back
/// everything else, and a cancel too, after dropping any stage session.
pub async fn handle_message<E: NodeEvents>(
    core: &NodeCore,
    events: &E,
    tx: &Outbox,
    device_id: &str,
    message: StreamEventsResponse,
) {
    let router = StageRouter {
        sessions: core.stage_sessions.clone(),
        generations: core.generations.clone(),
        engine: Arc::new(SliceEngine {
            model_manager: core.model_manager.clone(),
        }),
        outbox: tx.clone(),
        device_id: device_id.to_string(),
        p2p: core.p2p.clone(),
    };
    let action = protocol::classify(message);
    // P2P project 2 §5.2: an org whose policy turns the public API off has
    // its devices serve none of it, even if nodea dispatched some.
    if core.p2p.policy().public_api_disabled {
        if let ServerAction::Embed { request_id, .. } = &action {
            let result = wire::embedding_result(
                request_id,
                Err(nodea_inference::EmbedError {
                    code: "public_api_disabled",
                    message: "Your organization turned the public API off for its devices.".into(),
                    index: None,
                }),
            );
            let _ = tx
                .send(StreamEventsRequest {
                    msg: Some(stream_events_request::Msg::EmbeddingResult(result)),
                    user_id: String::new(),
                    device_id: device_id.to_string(),
                })
                .await;
            return;
        }
        if let ServerAction::Generate { request_id, .. } | ServerAction::Stage { request_id, .. } =
            &action
        {
            let error = wire::generation_error(
                request_id,
                &nodea_inference::GenerationError {
                    code: Some("public_api_disabled"),
                    message: "Your organization turned the public API off for its devices.".into(),
                    prompt_tokens: None,
                    retry_after_ms: None,
                },
            );
            let _ = tx
                .send(StreamEventsRequest {
                    msg: Some(stream_events_request::Msg::GeneratedText(error)),
                    user_id: String::new(),
                    device_id: device_id.to_string(),
                })
                .await;
            return;
        }
    }
    let Some(action) = router.route(action).await else {
        return;
    };
    match action {
        ServerAction::Generate {
            request_id,
            turns,
            options,
            model_key,
        } => {
            let content = format!("ChatCompletionRequest with {} messages", turns.len());
            events.log("ChatCompletionRequest", &content).await;

            // Registered before the task starts, so a cancel that arrives
            // while the model manager lock is still being acquired is not lost.
            let Some(cancel) = core.generations.begin(&request_id).await else {
                // Draining for a model switch: the model this was routed for
                // is about to be unloaded. Fail it now rather than run it on
                // whatever replaces it.
                let error = "Node is switching models; retry on another node";
                events.log("ChatError", error).await;
                send_generation_error(tx, device_id, &request_id, &error.into()).await;
                return;
            };

            let (core, events, tx, device_id) = (
                core.clone(),
                events.clone(),
                tx.clone(),
                device_id.to_string(),
            );
            tokio::spawn(async move {
                let result = handle_chat_completion(
                    &core.model_manager,
                    &core.generations,
                    &events,
                    &tx,
                    &device_id,
                    &request_id,
                    model_key.as_deref(),
                    turns,
                    *options,
                    &cancel,
                )
                .await;

                core.generations.finish(&request_id).await;

                if let Err(e) = result {
                    eprintln!("Failed to handle chat completion: {}", e);
                    events
                        .log("ChatError", &format!("Failed to generate response: {}", e))
                        .await;

                    // Tell the backend. Previously this was logged here and
                    // dropped, so the backend waited out its timeout and the
                    // caller got an empty HTTP 200 - the failure was invisible
                    // to everyone but whoever had the node's console open.
                    send_generation_error(&tx, &device_id, &request_id, &e).await;
                }
            });
        }
        ServerAction::Embed {
            request_id,
            request,
        } => {
            events
                .log(
                    "EmbeddingRequest",
                    &format!(
                        "EmbeddingRequest for {} with {} input(s)",
                        request.model_key,
                        request.inputs.len()
                    ),
                )
                .await;
            let (core, tx, device_id) = (core.clone(), tx.clone(), device_id.to_string());
            tokio::spawn(async move {
                let result = handle_embedding(&core, &request_id, request).await;
                let _ = tx
                    .send(StreamEventsRequest {
                        msg: Some(stream_events_request::Msg::EmbeddingResult(result)),
                        user_id: String::new(),
                        device_id,
                    })
                    .await;
            });
        }
        ServerAction::Cancel { request_id } => {
            // The backend's client went away. Cancelling matters because
            // handle_chat_completion holds its model's lock for the whole
            // generation, so an abandoned request otherwise pins that model
            // until it finishes on its own.
            if core.generations.cancel(&request_id).await {
                events
                    .log(
                        "CancelGeneration",
                        &format!("Cancelling generation for {}", request_id),
                    )
                    .await;
            }
            // Otherwise normal: the generation already finished, and the
            // cancel lost the race.
        }
        ServerAction::LoadModel {
            model_name,
            model_ref,
            model_key,
            keep_others,
            revision,
            file_sha256,
        } => {
            let content = format!(
                "LoadModel: {} (ref: {}, key: {}, keep_others: {})",
                model_name, model_ref, model_key, keep_others
            );
            events.log("LoadModel", &content).await;

            let (core, events) = (core.clone(), events.clone());
            let reporter = LoadStatusReporter {
                tx: tx.clone(),
                device_id: device_id.to_string(),
                placement: None,
            };
            tokio::spawn(async move {
                if let Err(e) = handle_load_model(
                    &core,
                    &events,
                    &reporter,
                    &model_name,
                    &model_ref,
                    &model_key,
                    keep_others,
                    FilePin {
                        revision: revision.as_deref(),
                        file_sha256: file_sha256.as_deref(),
                    },
                )
                .await
                {
                    eprintln!("Failed to load model: {}", e);
                    events
                        .log("ModelError", &format!("Failed to load model: {}", e))
                        .await;
                }
            });
        }
        ServerAction::Unload { model_key } => {
            // With no key, no model the organization permits fits this node
            // (e.g. it disabled the one this node served); with one, the
            // backend moves that model elsewhere (R1.3). It has already
            // stopped routing it here; free it so the node matches.
            let content = match &model_key {
                Some(key) => format!("UnloadModel received; freeing {key}"),
                None => "UnloadModel received; freeing every model".to_string(),
            };
            events.log("UnloadModel", &content).await;

            let (core, events, tx, device_id) = (
                core.clone(),
                events.clone(),
                tx.clone(),
                device_id.to_string(),
            );
            tokio::spawn(async move {
                handle_unload_model(&core, &events, &tx, &device_id, model_key.as_deref()).await;
            });
        }
        ServerAction::LoadShard(shard) => {
            let placement = shard.placement.clone();
            let content = format!(
                "LoadShard: {} layers {:?} (ref: {}, key: {})",
                shard.model_name,
                placement
                    .as_ref()
                    .and_then(|p| p.layers.as_ref())
                    .map(|l| (l.start, l.end)),
                shard.model_ref,
                shard.model_key
            );
            events.log("LoadShard", &content).await;

            let (core, events) = (core.clone(), events.clone());
            let reporter = LoadStatusReporter {
                tx: tx.clone(),
                device_id: device_id.to_string(),
                placement,
            };
            tokio::spawn(async move {
                if let Err(e) = handle_load_shard(&core, &events, &reporter, *shard).await {
                    eprintln!("Failed to load pool part: {}", e);
                    events
                        .log("ModelError", &format!("Failed to load pool part: {}", e))
                        .await;
                }
            });
        }
        // Handled by the router above, which never hands these back.
        ServerAction::Stage { .. }
        | ServerAction::StageForward(_)
        | ServerAction::EndStage { .. } => {}
        ServerAction::P2p(message) => core.p2p.handle(message).await,
        ServerAction::Malformed { request_id } => {
            // Log empty/malformed message but don't crash the connection
            let warning_msg = format!(
                "Received empty or malformed message (request_id: {})",
                request_id
            );
            events.log("MalformedMessage", &warning_msg).await;
            eprintln!("Warning: {}", warning_msg);
        }
    }
}

/// Report a terminal generation failure to the backend.
///
/// Shaped as a GeneratedText with `last` set and `error` populated - the same
/// shape the backend's own timeout sentinel already produces - so no new
/// message type or correlation logic is needed.
async fn send_generation_error(
    tx: &Outbox,
    device_id: &str,
    request_id: &str,
    error: &model_manager::GenerationError,
) {
    let request = StreamEventsRequest {
        msg: Some(stream_events_request::Msg::GeneratedText(
            wire::generation_error(request_id, error),
        )),
        user_id: String::new(),
        device_id: device_id.to_string(),
    };

    if let Err(e) = tx.send(request).await {
        eprintln!("Could not report generation error to the backend: {}", e);
    }
}

/// Embed `request`'s inputs with the resident it names. The node lock only
/// to find the model; the embedding holds that model's own lock (ADR-001).
pub async fn handle_embedding(
    core: &NodeCore,
    request_id: &str,
    request: crate::proto::EmbeddingRequest,
) -> crate::proto::EmbeddingResult {
    let not_loaded = |message: String| {
        wire::embedding_result(
            request_id,
            Err(nodea_inference::EmbedError {
                code: MODEL_NOT_LOADED,
                message,
                index: None,
            }),
        )
    };
    let resident = core
        .model_manager
        .lock()
        .await
        .resident(Some(&request.model_key));
    let Some(resident) = resident else {
        return not_loaded(format!(
            "Model {} is not loaded on this node",
            request.model_key
        ));
    };
    // Tracked like a generation, so a reload of this model waits for it.
    if core.generations.begin(request_id).await.is_none()
        || !core.generations.attach(request_id, resident.key()).await
    {
        core.generations.finish(request_id).await;
        return not_loaded("Node is switching models; retry on another node".to_string());
    }
    let outcome = resident.embed(request.inputs, request.dimensions).await;
    core.generations.finish(request_id).await;
    wire::embedding_result(request_id, outcome)
}

#[allow(clippy::too_many_arguments)]
async fn handle_chat_completion<E: NodeEvents>(
    model_manager: &SharedModelManager,
    generations: &Generations,
    events: &E,
    tx: &Outbox,
    device_id: &str,
    request_id: &str,
    model_key: Option<&str>,
    turns: Vec<model_manager::ChatTurn>,
    options: model_manager::GenerationOptions,
    cancel: &CancellationToken,
) -> Result<(), model_manager::GenerationError> {
    if turns.is_empty() {
        return Err(model_manager::GenerationError::invalid_request(
            "No messages in chat request",
        ));
    }

    events
        .log("ChatGenerate", &describe_chat_request(&turns))
        .await;

    // The node lock only to find the model; the generation holds that
    // model's own lock, so other residents keep serving (ADR-001).
    let resident = model_manager.lock().await.resident(model_key);
    let Some(resident) = resident else {
        let message = match model_key {
            Some(key) => format!("Model {key} is not loaded on this node"),
            None => "Model not loaded".to_string(),
        };
        return Err(model_manager::GenerationError {
            code: Some(MODEL_NOT_LOADED),
            message,
            prompt_tokens: None,
            retry_after_ms: None,
        });
    };
    if !generations.attach(request_id, resident.key()).await {
        return Err("Node is switching models; retry on another node".into());
    }

    // Prepare variables for the callback
    let tx_clone = tx.clone();
    let device_id_clone = device_id.to_string();
    let request_id_clone = request_id.to_string();

    // Generate response with streaming - NOTE: This is now async
    let outcome = resident
        .generate_streaming(&turns, &options, cancel, move |update| {
            let generated_text = wire::generated_text(&request_id_clone, &update);

            // Create the StreamEventsRequest
            let request = StreamEventsRequest {
                msg: Some(stream_events_request::Msg::GeneratedText(generated_text)),
                user_id: String::new(),
                device_id: device_id_clone.clone(),
            };

            // One line per choice, not per token: stdout is not free.
            if update.is_last {
                println!("{}", describe_token_update(&request_id_clone, &update));
            }

            // Send the message through the gRPC channel
            // Use block_in_place to safely block from within the runtime
            // SendError hands the whole unsent request back, hence its size.
            #[allow(clippy::result_large_err)]
            let send_result = tokio::task::block_in_place(|| tx_clone.blocking_send(request));

            if let Err(ref e) = send_result {
                eprintln!("✗ Failed to send token: {}", e);
            }

            send_result.map_err(|e| format!("Failed to send generated text: {}", e))?;

            Ok(())
        })
        .await?;

    // A cancellation is not a failure: the backend already gave up on this
    // request, so there is nobody to report anything to.
    let content = match outcome {
        model_manager::GenerationOutcome::Completed => "Response generation complete",
        model_manager::GenerationOutcome::Cancelled => "Generation cancelled by the backend",
    };

    events.log("ChatComplete", content).await;

    Ok(())
}

/// The longest a paused pool member waits for its requests in progress
/// (spec §12.8, `POOL_DRAIN_TIMEOUT_SECONDS` default).
pub const POOL_DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// The pool part this device holds: what the Node page shows, and how a
/// pause reports it draining on the connection that loaded it.
#[derive(Clone)]
pub struct PoolPart {
    pub view: status::PoolPlacementView,
    reporter: LoadStatusReporter,
    registry_key: Option<String>,
}

/// Pause a pool member (spec §12.8): `draining` first, so the pool takes no
/// new requests, then wait for the ones in progress - cancelling what is
/// still running at `timeout`. The gate stays closed until resume().
pub async fn drain_pool_part(
    part: &PoolPart,
    generations: &Generations,
    timeout: std::time::Duration,
) -> DrainOutcome {
    part.reporter
        .send(part.registry_key.as_deref(), "draining", None, None, None)
        .await;
    generations.drain(timeout).await
}

/// Sends ModelLoadStatus for one connection.
#[derive(Clone)]
struct LoadStatusReporter {
    tx: Outbox,
    device_id: String,
    /// Set while loading a pool part: every status names the pool and range.
    placement: Option<PoolPlacement>,
}

impl LoadStatusReporter {
    fn message(
        model_ref: &str,
        status: &str,
        progress_pct: Option<u32>,
        load_ms: Option<u32>,
        error: Option<String>,
        device_id: &str,
        placement: Option<PoolPlacement>,
    ) -> StreamEventsRequest {
        StreamEventsRequest {
            msg: Some(stream_events_request::Msg::ModelLoadStatus(
                ModelLoadStatus {
                    model_ref: model_ref.to_string(),
                    status: status.to_string(),
                    progress_pct,
                    load_ms,
                    error,
                    placement,
                    n_ctx: None,
                    error_code: None,
                },
            )),
            user_id: String::new(),
            device_id: device_id.to_string(),
        }
    }

    fn ready_message(
        model_ref: &str,
        load_ms: Option<u32>,
        n_ctx: Option<u32>,
        device_id: &str,
        placement: Option<PoolPlacement>,
    ) -> StreamEventsRequest {
        let mut message = Self::message(
            model_ref,
            "ready",
            Some(100),
            load_ms,
            None,
            device_id,
            placement,
        );
        if let Some(stream_events_request::Msg::ModelLoadStatus(status)) = &mut message.msg {
            status.n_ctx = n_ctx;
        }
        message
    }

    async fn send(
        &self,
        model_ref: Option<&str>,
        status: &str,
        progress_pct: Option<u32>,
        load_ms: Option<u32>,
        error: Option<String>,
    ) {
        // The backend knows models only by registry key; a file outside the
        // catalogue has nothing it could match.
        let Some(model_ref) = model_ref else { return };
        let message = Self::message(
            model_ref,
            status,
            progress_pct,
            load_ms,
            error,
            &self.device_id,
            self.placement.clone(),
        );
        if let Err(e) = self.tx.send(message).await {
            eprintln!("Could not report {} for {}: {}", status, model_ref, e);
        }
    }

    /// "failed", with the error and, for a cause the backend acts on, its code.
    async fn failed(&self, model_ref: Option<&str>, error: String, error_code: Option<&str>) {
        let Some(model_ref) = model_ref else { return };
        let mut message = Self::message(
            model_ref,
            "failed",
            None,
            None,
            Some(error),
            &self.device_id,
            self.placement.clone(),
        );
        if let Some(stream_events_request::Msg::ModelLoadStatus(status)) = &mut message.msg {
            status.error_code = error_code.map(str::to_string);
        }
        if let Err(e) = self.tx.send(message).await {
            eprintln!("Could not report failed for {}: {}", model_ref, e);
        }
    }

    /// "ready", with the context the model or pool part was loaded with:
    /// the backend lists it as the model's context_length, or the pool's.
    async fn ready(&self, model_ref: Option<&str>, load_ms: Option<u32>, n_ctx: Option<u32>) {
        let Some(model_ref) = model_ref else { return };
        let message = Self::ready_message(
            model_ref,
            load_ms,
            n_ctx,
            &self.device_id,
            self.placement.clone(),
        );
        if let Err(e) = self.tx.send(message).await {
            eprintln!("Could not report ready for {}: {}", model_ref, e);
        }
    }

    /// For the download's progress callback, which cannot await. A dropped
    /// progress update is harmless; the next one supersedes it.
    fn try_send_progress(&self, model_ref: Option<&str>, progress_pct: u32) {
        let Some(model_ref) = model_ref else { return };
        let message = Self::message(
            model_ref,
            "downloading",
            Some(progress_pct),
            None,
            None,
            &self.device_id,
            self.placement.clone(),
        );
        let _ = self.tx.try_send(message);
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .and_then(|f| f.to_str())
        .unwrap_or_default()
        .to_string()
}

async fn handle_unload_model<E: NodeEvents>(
    core: &NodeCore,
    events: &E,
    tx: &Outbox,
    device_id: &str,
    model_key: Option<&str>,
) {
    // Serialised with LoadModel, so an unload cannot land mid-switch.
    let _switch = core.model_switch.lock().await;
    let was_loaded = reload::unload(
        &*core.model_manager,
        &core.generations,
        model_key,
        ReloadTimeouts::default().drain,
    )
    .await;
    let (latest, part) = {
        let manager = core.model_manager.lock().await;
        (
            manager.loaded_model_path().map(file_name),
            manager.loaded_part(),
        )
    };
    let status = match latest {
        Some(model_name) => status::ModelStatus::Ready {
            model_name,
            load_ms: None,
        },
        None => status::ModelStatus::NoModel,
    };
    events.model_status(status).await;
    if part.is_none() {
        events.pool_part(None).await;
    }
    events
        .log(
            "UnloadModel",
            if was_loaded {
                "Model unloaded"
            } else {
                "No model was loaded"
            },
        )
        .await;
    if was_loaded {
        residents_changed(core, events, tx, device_id).await;
    }
}

/// Which commit of a model file to download, and the sha256 it must have.
#[derive(Clone, Copy, Debug, Default)]
struct FilePin<'a> {
    revision: Option<&'a str>,
    file_sha256: Option<&'a str>,
}

#[allow(clippy::too_many_arguments)]
async fn handle_load_model<E: NodeEvents>(
    core: &NodeCore,
    events: &E,
    reporter: &LoadStatusReporter,
    model_name: &str,
    model_ref: &str,
    model_key: &str,
    keep_others: bool,
    pin: FilePin<'_>,
) -> Result<(), String> {
    let _switch = core.model_switch.lock().await;
    // Replacing unloads any pool part; adding never loads next to one
    // (R2.1), so the part view goes only when no part will be resident.
    if !keep_others || core.model_manager.lock().await.loaded_part().is_none() {
        events.pool_part(None).await;
    }

    // What every ModelLoadStatus names: the registry key, never the filename.
    // Stated by the backend, never derived - and remembered, so this file can
    // still be named in cached_model_refs after a restart.
    let registry_key: Option<String> = (!model_key.is_empty()).then(|| model_key.to_string());

    // Both strings become a path and a URL below; refuse anything that is not
    // a plain file name and an owner/repo id before touching either.
    let model_url = match catalogue::validate_model_file_name(model_name)
        .and_then(|_| catalogue::validate_model_ref(model_ref))
        .and_then(|_| whole_model_url(model_ref, model_name, pin.revision))
    {
        Ok(url) => url,
        Err(e) => {
            events
                .model_status(status::ModelStatus::Error { message: e.clone() })
                .await;
            reporter
                .send(
                    registry_key.as_deref(),
                    "failed",
                    None,
                    None,
                    Some(e.clone()),
                )
                .await;
            return Err(e);
        }
    };

    if registry_key.is_none() {
        eprintln!(
            "LoadModel for {} carried no model_key; its load status will not be reported",
            model_name
        );
    } else {
        catalogue::remember(&core.model_cache_dir, model_name, model_key);
    }

    // Residents are keyed by registry key; without one, by file name.
    let resident_key = registry_key.as_deref().unwrap_or(model_name);

    // The server sends LoadModel on every fresh connection, including a
    // reconnect after the user just paused and resumed sharing - it has no
    // way to know this device already has the model warm in memory.
    let warm = core
        .model_manager
        .lock()
        .await
        .resident(Some(resident_key))
        .filter(|r| r.path().file_name() == Some(std::ffi::OsStr::new(model_name)));
    if let Some(warm) = warm {
        println!("Model {} already loaded - skipping reload", model_name);
        // Replacing with a model already resident leaves only that one.
        if !keep_others {
            let others: Vec<String> = core
                .model_manager
                .lock()
                .await
                .residents()
                .iter()
                .map(|r| r.key().to_string())
                .filter(|k| k != resident_key)
                .collect();
            for key in &others {
                reload::unload(
                    &*core.model_manager,
                    &core.generations,
                    Some(key),
                    ReloadTimeouts::default().drain,
                )
                .await;
            }
            if !others.is_empty() {
                residents_changed(core, events, &reporter.tx, &reporter.device_id).await;
            }
        }
        events
            .model_status(status::ModelStatus::Ready {
                model_name: model_name.to_string(),
                load_ms: None,
            })
            .await;
        reporter
            .ready(registry_key.as_deref(), None, warm.n_ctx())
            .await;
        return Ok(());
    }
    core.model_manager
        .lock()
        .await
        .set_model_ref(resident_key, model_ref);

    events
        .log(
            "ModelInit",
            &format!("Starting model load: {} from {}", model_name, model_ref),
        )
        .await;

    // Set when the download is refused for disk space, so the failure
    // carries the code the backend acts on.
    let disk_refused = std::sync::atomic::AtomicBool::new(false);
    let file_sha256 = pin.file_sha256.map(str::to_string);
    // No model_manager lock anywhere in here: the current model keeps serving
    // for the whole download (see reload.rs).
    let cache_dir = core.model_cache_dir.clone();
    let download = async {
        let cached_path = cache_dir.join(model_name);
        if cached_path.exists() {
            println!("Model found in cache: {}", model_name);
            return Ok(LoadTarget::Whole(cached_path));
        }

        println!("Model not in cache, downloading...");
        events
            .log("ModelDownload", &format!("Downloading from: {}", model_url))
            .await;
        events
            .model_status(status::ModelStatus::Downloading {
                model_name: model_name.to_string(),
                progress: 0,
                downloaded_bytes: 0,
                total_bytes: 0,
                bytes_per_sec: 0,
            })
            .await;
        reporter
            .send(registry_key.as_deref(), "downloading", Some(0), None, None)
            .await;

        let progress_events = events.clone();
        let model_name_clone = model_name.to_string();
        let progress_reporter = reporter.clone();
        // Owned: the callback outlives this frame.
        let progress_key = registry_key.clone();
        // The callback is Fn, so the meter needs interior mutability.
        let rate = std::sync::Mutex::new(crate::download_rate::RateMeter::default());

        let progress_callback = move |progress: model_manager::DownloadProgress| {
            println!(
                "Download progress: {:.1}% - {}",
                progress.percentage, progress.status
            );

            progress_events.download_progress(&progress);

            // At 100% the switch moves on to draining/loading, which report themselves.
            if progress.percentage < 100.0 {
                progress_reporter
                    .try_send_progress(progress_key.as_deref(), progress.percentage as u32);
                let bytes_per_sec = rate
                    .lock()
                    .map(|mut meter| meter.record(Instant::now(), progress.downloaded_bytes))
                    .unwrap_or(0);

                let events = progress_events.clone();
                let model_name_clone2 = model_name_clone.clone();

                tokio::spawn(async move {
                    events
                        .model_status(status::ModelStatus::Downloading {
                            model_name: model_name_clone2,
                            progress: progress.percentage as u8,
                            downloaded_bytes: progress.downloaded_bytes,
                            total_bytes: progress.total_bytes,
                            bytes_per_sec,
                        })
                        .await;
                });
            }
        };

        model_manager::download_model_to(
            &cache_dir,
            &model_url,
            model_name,
            file_sha256.as_deref(),
            model_manager::DownloadTimeouts::default(),
            progress_callback,
        )
        .await
        .map(LoadTarget::Whole)
        .map_err(|e| {
            if failure_code(&e).is_some() {
                disk_refused.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            e.to_string()
        })
    };

    // reload() reports synchronously; the reports need awaiting, in order.
    let (events_tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ReloadEvent>();
    let switch = reload::reload(
        &*core.model_manager,
        &core.generations,
        resident_key,
        // keep_others adds the model next to the residents (R1.2); without
        // it the node replaces what it holds, as a one-model node did, and
        // restores it if the load fails.
        if keep_others {
            reload::Others::Keep
        } else {
            reload::Others::Replace
        },
        download,
        ReloadTimeouts::default(),
        move |event| {
            let _ = events_tx.send(event);
        },
    );
    let report_events = async {
        while let Some(event) = events_rx.recv().await {
            report_reload_event(
                core,
                events,
                reporter,
                model_name,
                resident_key,
                registry_key.as_deref(),
                event,
                &disk_refused,
            )
            .await;
        }
    };
    let (result, ()) = tokio::join!(switch, report_events);
    residents_changed(core, events, &reporter.tx, &reporter.device_id).await;
    result
}

/// LoadShard (spec §8.4, §9.3): get this node's layer range on disk — a local
/// cut or a ranged download of only the bytes it needs — then drain, unload
/// and load it as a pool part, exactly as a whole-model switch does. Every
/// status carries the placement.
async fn handle_load_shard<E: NodeEvents>(
    core: &NodeCore,
    events: &E,
    reporter: &LoadStatusReporter,
    shard: LoadShard,
) -> Result<(), String> {
    let _switch = core.model_switch.lock().await;
    let registry_key: Option<String> =
        (!shard.model_key.is_empty()).then(|| shard.model_key.clone());

    let plan = match stage::plan_shard(&shard) {
        Ok(plan) => plan,
        Err(e) => {
            events
                .model_status(status::ModelStatus::Error { message: e.clone() })
                .await;
            reporter
                .send(
                    registry_key.as_deref(),
                    "failed",
                    None,
                    None,
                    Some(e.clone()),
                )
                .await;
            return Err(e);
        }
    };
    if let Some(key) = &registry_key {
        // So the partial is named in holdings after a restart.
        catalogue::remember(&core.model_cache_dir, &plan.file_name, key);
    }
    events
        .pool_part(Some(PoolPart {
            view: plan.view(&shard.model_key),
            reporter: reporter.clone(),
            registry_key: registry_key.clone(),
        }))
        .await;

    // The same part at the same requested context is already loaded: a part
    // asked for at another context is reloaded with it.
    let loaded = core
        .model_manager
        .lock()
        .await
        .residents()
        .into_iter()
        .find(|r| {
            r.is_part()
                && r.path().file_name() == Some(std::ffi::OsStr::new(&plan.file_name))
                && r.requested_n_ctx() == plan.placement.n_ctx
        });
    if let Some(loaded) = loaded {
        println!(
            "Pool part {} already loaded - skipping reload",
            plan.file_name
        );
        events
            .model_status(status::ModelStatus::Ready {
                model_name: plan.file_name.clone(),
                load_ms: None,
            })
            .await;
        reporter
            .ready(registry_key.as_deref(), None, loaded.n_ctx())
            .await;
        return Ok(());
    }

    let resident_key = registry_key.as_deref().unwrap_or(&plan.file_name);
    let cache_dir = core.model_cache_dir.clone();
    let dest = cache_dir.join(&plan.file_name);
    let range = plan.range;
    // The context the backend planned for the pool; None from one that
    // predates it, and the part loads with the old fixed size.
    let n_ctx = plan.placement.n_ctx;
    // A part's download is never refused for disk space (yet).
    let disk_refused = std::sync::atomic::AtomicBool::new(false);
    let download = async {
        if dest.exists() {
            println!("Pool part found in cache: {}", plan.file_name);
            return Ok(LoadTarget::Part {
                path: dest.clone(),
                range,
                n_ctx,
            });
        }
        events
            .model_status(status::ModelStatus::Downloading {
                model_name: plan.file_name.clone(),
                progress: 0,
                downloaded_bytes: 0,
                total_bytes: 0,
                bytes_per_sec: 0,
            })
            .await;
        reporter
            .send(registry_key.as_deref(), "downloading", Some(0), None, None)
            .await;

        // Local files of the same model to cut from before downloading (§9.3):
        // the whole file, and any partial of it.
        let local = local_sources(&cache_dir, &shard.model_name);
        let (dest_for_task, shard_for_task) = (dest.clone(), shard.clone());
        // Progress in this part's own bytes (§17.1: the share, not the model).
        let runtime = tokio::runtime::Handle::current();
        let progress_events = events.clone();
        let (progress_name, progress_key) = (plan.file_name.clone(), registry_key.clone());
        let progress_reporter = reporter.clone();
        let mut rate = crate::download_rate::RateMeter::default();
        let mut last_pct: Option<u8> = None;
        let mut on_progress = move |done: u64, total: u64| {
            let pct = (done * 100).checked_div(total).unwrap_or(0) as u8;
            let bytes_per_sec = rate.record(Instant::now(), done);
            // At 100% the switch moves on to draining/loading, which report themselves.
            if pct >= 100 || last_pct == Some(pct) {
                return;
            }
            last_pct = Some(pct);
            progress_reporter.try_send_progress(progress_key.as_deref(), pct as u32);
            let (events, model_name) = (progress_events.clone(), progress_name.clone());
            runtime.spawn(async move {
                events
                    .model_status(status::ModelStatus::Downloading {
                        model_name,
                        progress: pct,
                        downloaded_bytes: done,
                        total_bytes: total,
                        bytes_per_sec,
                    })
                    .await;
            });
        };
        tokio::task::spawn_blocking(move || {
            use nodea_inference::partial::{
                download_partial_with_progress, http::HttpRangeSource, Source,
            };
            let net = HttpRangeSource::new(
                &shard_for_task.model_ref,
                &shard_for_task.revision,
                &shard_for_task.model_name,
            )?;
            let source = Source {
                net: &net,
                repo: shard_for_task.model_ref.clone(),
                revision: shard_for_task.revision.clone(),
                filename: shard_for_task.model_name.clone(),
                expected_file_sha256: shard_for_task.file_sha256.clone(),
            };
            download_partial_with_progress(
                &source,
                range.start,
                range.end,
                &dest_for_task,
                &local,
                &mut on_progress,
            )
            .map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| format!("The part download panicked: {e}"))??;
        Ok(LoadTarget::Part {
            path: dest.clone(),
            range,
            n_ctx,
        })
    };

    let (events_tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<ReloadEvent>();
    let switch = reload::reload(
        &*core.model_manager,
        &core.generations,
        resident_key,
        // A pool part always replaces everything (R2.1).
        reload::Others::Replace,
        download,
        ReloadTimeouts::default(),
        move |event| {
            let _ = events_tx.send(event);
        },
    );
    let report_events = async {
        while let Some(event) = events_rx.recv().await {
            report_reload_event(
                core,
                events,
                reporter,
                &plan.file_name,
                resident_key,
                registry_key.as_deref(),
                event,
                &disk_refused,
            )
            .await;
        }
    };
    let (result, ()) = tokio::join!(switch, report_events);
    residents_changed(core, events, &reporter.tx, &reporter.device_id).await;
    result
}

/// The cached files a part of `model_name` can be cut from: the whole file
/// and any partial of the same model.
fn local_sources(cache_dir: &Path, model_name: &str) -> Vec<PathBuf> {
    use nodea_inference::partial::{self, naming::gguf_stem, Holding as CacheHolding};
    let Some(stem) = gguf_stem(model_name) else {
        return Vec::new();
    };
    let Ok(scan) = partial::scan(cache_dir) else {
        return Vec::new();
    };
    scan.holdings
        .into_iter()
        .filter_map(|holding| match holding {
            CacheHolding::Whole { path, file_name } if file_name == model_name => Some(path),
            CacheHolding::Partial {
                path, file_name, ..
            } => partial::parse_partial_file_name(&file_name)
                .filter(|(s, _)| s == stem)
                .map(|_| path),
            _ => None,
        })
        .collect()
}

/// Where a whole model file downloads from: the commit the backend pins it
/// to, or the main branch from a backend that names none. Either way the
/// file is checked against a sha256.
fn whole_model_url(
    model_ref: &str,
    model_name: &str,
    revision: Option<&str>,
) -> Result<String, String> {
    let revision = match revision {
        Some(r) if model_manager::is_safe_segment(r) => r,
        Some(r) => return Err(format!("Invalid model revision {r:?}")),
        None => "main",
    };
    Ok(format!(
        "https://huggingface.co/{model_ref}/resolve/{revision}/{model_name}"
    ))
}

/// The error_code a failed download reports, for the causes the backend
/// acts on.
fn failure_code(error: &model_manager::WholeError) -> Option<&'static str> {
    matches!(error, model_manager::WholeError::InsufficientDisk { .. }).then_some(INSUFFICIENT_DISK)
}

#[allow(clippy::too_many_arguments)]
async fn report_reload_event<E: NodeEvents>(
    core: &NodeCore,
    events: &E,
    reporter: &LoadStatusReporter,
    model_name: &str,
    resident_key: &str,
    registry_key: Option<&str>,
    event: ReloadEvent,
    disk_refused: &std::sync::atomic::AtomicBool,
) {
    match event {
        ReloadEvent::Draining => {
            events
                .log(
                    "ModelDrain",
                    &format!(
                        "Draining in-flight generations before loading {}",
                        model_name
                    ),
                )
                .await;
            reporter
                .send(registry_key, "draining", None, None, None)
                .await;
        }
        ReloadEvent::Loading { load_ms } => {
            if load_ms == 0 {
                events
                    .model_status(status::ModelStatus::Loading {
                        model_name: model_name.to_string(),
                        started_at_ms: status::unix_ms_now(),
                    })
                    .await;
            }
            reporter
                .send(registry_key, "loading", None, Some(load_ms), None)
                .await;
        }
        ReloadEvent::Ready { load_ms } => {
            events
                .log(
                    "ModelLoaded",
                    &format!(
                        "Model loaded successfully: {} in {} ms",
                        model_name, load_ms
                    ),
                )
                .await;
            events
                .model_status(status::ModelStatus::Ready {
                    model_name: model_name.to_string(),
                    load_ms: Some(load_ms),
                })
                .await;
            let n_ctx = core
                .model_manager
                .lock()
                .await
                .resident(Some(resident_key))
                .and_then(|r| r.n_ctx());
            reporter.ready(registry_key, Some(load_ms), n_ctx).await;
        }
        ReloadEvent::Failed { error } => {
            events
                .log("ModelError", &format!("Model load failed: {}", error))
                .await;
            events
                .model_status(status::ModelStatus::Error {
                    message: error.clone(),
                })
                .await;
            // A part that never loaded is not this device's to show.
            if reporter.placement.is_some() {
                events.pool_part(None).await;
            }
            let code = disk_refused
                .load(std::sync::atomic::Ordering::SeqCst)
                .then_some(INSUFFICIENT_DISK);
            reporter.failed(registry_key, error, code).await;
        }
        ReloadEvent::Restored { path, load_ms } => {
            let previous = file_name(&path);
            events
                .log(
                    "ModelLoaded",
                    &format!("Restored previous model {} in {} ms", previous, load_ms),
                )
                .await;
            events
                .model_status(status::ModelStatus::Ready {
                    model_name: previous.clone(),
                    load_ms: Some(load_ms),
                })
                .await;
            let previous_key = catalogue::registry_key(&core.model_cache_dir, &previous);
            if reporter.placement.is_some() {
                events.pool_part(None).await;
            }
            // The placement is the failed shard's, not the restored model's.
            let reporter = LoadStatusReporter {
                placement: None,
                ..reporter.clone()
            };
            let n_ctx = core
                .model_manager
                .lock()
                .await
                .residents()
                .into_iter()
                .find(|r| r.path() == path)
                .and_then(|r| r.n_ctx());
            reporter
                .ready(previous_key.as_deref(), Some(load_ms), n_ctx)
                .await;
        }
    }
}

/// Log lines for inference traffic carry metadata only - counts and lengths,
/// never the text. The message log is shown in the node's UI, and a node
/// serves other people's prompts.
fn describe_chat_request(turns: &[model_manager::ChatTurn]) -> String {
    format!(
        "Generating response to {} message(s), last: {} chars",
        turns.len(),
        turns.last().map(|t| t.content.chars().count()).unwrap_or(0),
    )
}

fn describe_token_update(request_id: &str, update: &model_manager::TokenUpdate) -> String {
    format!(
        "Sending token to backend - chars: {}, choice: {}, is_last: {}, is_final: {}, request_id: {}",
        update.text.chars().count(),
        update.choice_index,
        update.is_last,
        update.is_final,
        request_id,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::LayerRange;

    #[test]
    fn ready_carries_the_context_the_model_loaded_with() {
        let message = LoadStatusReporter::ready_message(
            "qwen3-8b",
            Some(900),
            Some(40_960),
            "device-1",
            None,
        );
        match message.msg {
            Some(stream_events_request::Msg::ModelLoadStatus(status)) => {
                assert_eq!(status.status, "ready");
                assert_eq!(status.progress_pct, Some(100));
                assert_eq!(status.load_ms, Some(900));
                assert_eq!(status.n_ctx, Some(40_960));
            }
            other => panic!("expected a ModelLoadStatus, got {other:?}"),
        }
    }

    #[test]
    fn a_whole_model_downloads_from_its_pinned_commit_or_main() {
        assert_eq!(
            whole_model_url("owner/Repo-GGUF", "m.gguf", Some("0123abcd")).unwrap(),
            "https://huggingface.co/owner/Repo-GGUF/resolve/0123abcd/m.gguf"
        );
        assert_eq!(
            whole_model_url("owner/Repo-GGUF", "m.gguf", None).unwrap(),
            "https://huggingface.co/owner/Repo-GGUF/resolve/main/m.gguf"
        );
        // A revision that is not one path segment is refused, not replaced.
        assert!(whole_model_url("owner/Repo-GGUF", "m.gguf", Some("../x")).is_err());
    }

    #[tokio::test]
    async fn a_download_refused_for_disk_space_reports_insufficient_disk() {
        let refused = model_manager::WholeError::InsufficientDisk {
            remaining: 40_000_000_000,
            free: 20_000_000_000,
        };
        assert_eq!(failure_code(&refused), Some(INSUFFICIENT_DISK));
        assert_eq!(
            failure_code(&model_manager::WholeError::Failed("reset".into())),
            None
        );

        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        let reporter = LoadStatusReporter {
            tx,
            device_id: "device-1".to_string(),
            placement: None,
        };
        reporter
            .failed(
                Some("qwen3-8b"),
                refused.to_string(),
                failure_code(&refused),
            )
            .await;
        match rx.try_recv().unwrap().msg {
            Some(stream_events_request::Msg::ModelLoadStatus(status)) => {
                assert_eq!(status.status, "failed");
                assert_eq!(status.error_code.as_deref(), Some("insufficient_disk"));
                assert!(status.error.unwrap().contains("Not enough disk space"));
            }
            other => panic!("expected a ModelLoadStatus, got {other:?}"),
        }
    }

    #[test]
    fn other_statuses_carry_no_context() {
        let message = LoadStatusReporter::message(
            "qwen3-8b",
            "loading",
            Some(50),
            None,
            None,
            "device-1",
            None,
        );
        match message.msg {
            Some(stream_events_request::Msg::ModelLoadStatus(status)) => {
                assert_eq!(status.n_ctx, None)
            }
            other => panic!("expected a ModelLoadStatus, got {other:?}"),
        }
    }

    #[test]
    fn a_pool_part_status_carries_its_placement_and_range() {
        let placement = PoolPlacement {
            pool_id: "pool-1".to_string(),
            role: crate::proto::PoolRole::Head as i32,
            layers: Some(LayerRange { start: 0, end: 14 }),
            position: 0,
            pool_size: 2,
            n_layer: 28,
            n_ctx: None,
        };
        let message = LoadStatusReporter::message(
            "qwen3-8b",
            "ready",
            Some(100),
            Some(1200),
            None,
            "device-1",
            Some(placement.clone()),
        );
        match message.msg {
            Some(stream_events_request::Msg::ModelLoadStatus(status)) => {
                assert_eq!(status.model_ref, "qwen3-8b");
                assert_eq!(status.placement, Some(placement));
            }
            other => panic!("expected a ModelLoadStatus, got {other:?}"),
        }

        // A whole model reports no placement, as before.
        let whole =
            LoadStatusReporter::message("qwen3-8b", "ready", None, None, None, "device-1", None);
        assert!(matches!(
            whole.msg,
            Some(stream_events_request::Msg::ModelLoadStatus(
                ModelLoadStatus {
                    placement: None,
                    ..
                }
            ))
        ));
    }

    #[tokio::test]
    async fn pausing_a_pool_member_reports_draining_then_lets_requests_finish() {
        let placement = PoolPlacement {
            pool_id: "pool-1".to_string(),
            role: crate::proto::PoolRole::Head as i32,
            layers: Some(LayerRange { start: 0, end: 14 }),
            position: 0,
            pool_size: 2,
            n_layer: 28,
            n_ctx: None,
        };
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let part = PoolPart {
            view: status::PoolPlacementView {
                pool_id: "pool-1".to_string(),
                model_ref: "qwen3-8b".to_string(),
                part: 1,
                of: 2,
                first_layer: 0,
                last_layer: 13,
                n_layer: 28,
            },
            reporter: LoadStatusReporter {
                tx,
                device_id: "device-1".to_string(),
                placement: Some(placement.clone()),
            },
            registry_key: Some("qwen3-8b".to_string()),
        };
        let generations = Arc::new(Generations::new());
        generations.begin("in-flight").await.unwrap();
        let finishing = generations.clone();
        let finished = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            finishing.finish("in-flight").await;
        });

        let outcome = drain_pool_part(&part, &generations, std::time::Duration::from_secs(5)).await;

        // The request in progress finished on its own; nothing was cut off.
        assert_eq!(outcome.cancelled, 0);
        assert_eq!(generations.in_flight().await, 0);
        assert!(finished.is_finished());
        // No new work until the device resumes.
        assert!(generations.is_draining().await);
        assert!(generations.begin("new").await.is_none());
        // The backend heard `draining` for this pool part first.
        match rx.try_recv().unwrap().msg {
            Some(stream_events_request::Msg::ModelLoadStatus(status)) => {
                assert_eq!(status.status, "draining");
                assert_eq!(status.model_ref, "qwen3-8b");
                assert_eq!(status.placement, Some(placement));
            }
            other => panic!("expected a ModelLoadStatus, got {other:?}"),
        }
    }

    #[test]
    fn describe_chat_request_carries_counts_not_content() {
        let turns = vec![
            model_manager::ChatTurn::user("first secret"),
            model_manager::ChatTurn::user("second secret!"),
        ];
        let line = describe_chat_request(&turns);
        assert!(!line.contains("secret"));
        assert!(line.contains("2 message(s)"));
        assert!(line.contains("14 chars"));
    }

    #[test]
    fn describe_token_update_carries_metadata_not_text() {
        let update = model_manager::TokenUpdate {
            text: "private reply".to_string(),
            choice_index: 1,
            is_last: true,
            is_final: true,
            ..Default::default()
        };
        let line = describe_token_update("req-1", &update);
        assert!(!line.contains("private"));
        assert!(line.contains("chars: 13"));
        assert!(line.contains("request_id: req-1"));
    }
}
