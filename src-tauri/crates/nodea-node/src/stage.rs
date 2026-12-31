//! A pool member's stage sessions (spec §8.4, §11.2).
//!
//! A pooled request reaches each member as a `ChatCompletionRequest` with a
//! placement. The member opens a stage session for it and runs its stage — head,
//! middle or tail — on a blocking thread, fed by `StageForward`s from the
//! relay and answering with `StageResult`s (and, on the tail, the same
//! `GeneratedText` a whole-model node sends). `EndStage` and `CancelGeneration`
//! drop the session.
//!
//! The pieces, each testable without llama.cpp:
//! - `OrderMachine`: the `(step, chunk)` check — a gap or a duplicate fails the
//!   request rather than corrupting it;
//! - `StageSessions`: request id → the session's ordered inbox and cancel token;
//! - `StageEngine`: the seam to the model. `SliceEngine` runs the real slice;
//!   tests substitute a fake.
//!
//! Sessions register with `Generations`, so a model switch drains them like
//! any other generation and `CancelGeneration` reaches them the same way.
//!
//! A request sent `stage_transport = DIRECT` (P2P project 1 §4.4) runs the same
//! way over a `crate::direct::DirectLink`: its inputs arrive on `pool_stage/1`
//! instead of as relayed `StageForward`s, through the same order check.

use crate::generations::Generations;
use crate::proto::{
    stage_forward, stage_result, stream_events_request, HiddenDtype, HiddenStates, LoadShard,
    PoolPlacement, PoolRole, StageForward, StageResult, StreamEventsRequest,
};
use crate::protocol::ServerAction;
use futures::future::BoxFuture;
use nodea_inference::slice::{self, Hidden, StageEmit, StageInput, StageLink};
use nodea_inference::{wire, ChatTurn, GenerationError, GenerationOptions};
use std::collections::HashMap;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// Where the node's messages to the backend go.
pub type Outbox = tokio::sync::mpsc::Sender<StreamEventsRequest>;

/// How often a stage blocked on its inbox re-checks for a cancel.
const RECV_POLL: Duration = Duration::from_millis(50);

/// How long a stage waits for its next input before it gives up on a silent
/// member: the request fails as `pool_member_lost`, which the backend answers
/// with 503 and Retry-After, and the part is free for the next request.
pub const RECV_IDLE: Duration = Duration::from_secs(30);

/// The error code of a request that failed because a member went silent.
pub const POOL_MEMBER_LOST: &str = "pool_member_lost";

/// How long a stage waits for its next input: `RECV_IDLE` for each message it
/// has sent since its last input of a new step, and at least once. A head or
/// middle that has sent a long prompt in many chunks waits for the members
/// after it to read them all before the next step comes back; each chunk gets
/// its own allowance.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IdleWait {
    idle: Duration,
    sent: u32,
    step: u32,
}

impl IdleWait {
    pub(crate) fn new(idle: Duration) -> Self {
        Self {
            idle,
            sent: 0,
            step: 0,
        }
    }

    pub(crate) fn sent(&mut self) {
        self.sent = self.sent.saturating_add(1);
    }

    fn limit(&self) -> Duration {
        self.idle.saturating_mul(self.sent.max(1))
    }
}

/// Wait on `inbox` for the next input, re-checking `cancel` (and `failed`,
/// for a DIRECT link) every `RECV_POLL`. After `wait`'s limit with nothing,
/// the failure is recorded as `pool_member_lost` and returned.
pub(crate) fn recv_input(
    inbox: &mpsc::Receiver<StageInput>,
    cancel: &CancellationToken,
    failure: &LinkFailure,
    wait: &mut IdleWait,
) -> Result<Option<StageInput>, String> {
    let started = std::time::Instant::now();
    let limit = wait.limit();
    loop {
        if let Some((_, error)) = failure.get() {
            return Err(error);
        }
        if cancel.is_cancelled() {
            return Ok(None);
        }
        match inbox.recv_timeout(RECV_POLL) {
            Ok(input) => {
                let step = match &input {
                    StageInput::Hidden { step, .. } | StageInput::Token { step, .. } => *step,
                };
                if step > wait.step {
                    wait.step = step;
                    wait.sent = 0;
                }
                return Ok(Some(input));
            }
            Err(mpsc::RecvTimeoutError::Timeout) if started.elapsed() >= limit => {
                let message = format!(
                    "a pool member sent nothing for {} s; retry the request",
                    limit.as_secs()
                );
                failure.set(Some(POOL_MEMBER_LOST), message);
                return Err(failure.get().map(|(_, m)| m).unwrap_or_default());
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            // The session was dropped: EndStage, cancel, or an order error.
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(None),
        }
    }
}

/// A `(step, chunk)` out of order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderError {
    /// Something before this was never delivered.
    Gap {
        expected: (u32, u32),
        got: (u32, u32),
    },
    /// This was already delivered.
    Duplicate {
        expected: (u32, u32),
        got: (u32, u32),
    },
}

impl std::fmt::Display for OrderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, expected, got) = match self {
            OrderError::Gap { expected, got } => ("gap", expected, got),
            OrderError::Duplicate { expected, got } => ("duplicate", expected, got),
        };
        write!(
            f,
            "stage input {kind}: got step {} chunk {}, expected step {} chunk {}",
            got.0, got.1, expected.0, expected.1
        )
    }
}

/// The next `(step, chunk)` a stage expects. Step 1 is the prefill, in chunks
/// `0..` up to the one marked last; every decode step after it is one chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrderMachine {
    step: u32,
    chunk: u32,
}

impl OrderMachine {
    /// What a member in `role` receives first: the head computes the prefill
    /// itself and is first fed the token for step 2; every other member starts
    /// at the prefill.
    pub fn for_role(role: PoolRole) -> Self {
        let step = if role == PoolRole::Head { 2 } else { 1 };
        Self { step, chunk: 0 }
    }

    pub fn expected(&self) -> (u32, u32) {
        (self.step, self.chunk)
    }

    /// Accept the next input, or say why it is out of order. A rejected input
    /// leaves the machine where it was.
    pub fn accept(&mut self, step: u32, chunk: u32, last_chunk: bool) -> Result<(), OrderError> {
        let expected = self.expected();
        let got = (step, chunk);
        if got < expected {
            return Err(OrderError::Duplicate { expected, got });
        }
        if got > expected {
            return Err(OrderError::Gap { expected, got });
        }
        if last_chunk {
            self.step += 1;
            self.chunk = 0;
        } else {
            self.chunk += 1;
        }
        Ok(())
    }
}

/// `StageForward` → the engine's input. Hidden states arrive as little-endian
/// f32 or bf16 bytes (`hidden_bf16_v1`).
pub fn stage_input(forward: &StageForward) -> Result<StageInput, String> {
    match &forward.payload {
        Some(stage_forward::Payload::Hidden(hidden)) => Ok(StageInput::Hidden {
            step: forward.step,
            chunk: forward.chunk,
            last_chunk: forward.last_chunk,
            pos: forward.pos,
            hidden: hidden_from_wire(hidden)?,
        }),
        Some(stage_forward::Payload::TokenId(token)) => Ok(StageInput::Token {
            step: forward.step,
            pos: forward.pos,
            token: *token,
        }),
        None => Err("a StageForward with no payload".into()),
    }
}

pub fn hidden_from_wire(hidden: &HiddenStates) -> Result<Hidden, String> {
    wire::hidden_from_states(hidden)
}

/// `hidden` as `dtype` on the wire: f32, or bf16 when the pool's placement asks
/// for it (`hidden_bf16_v1`).
pub fn hidden_to_wire(hidden: &Hidden, dtype: HiddenDtype) -> HiddenStates {
    wire::hidden_states(hidden, dtype)
}

/// The wire format a pool part sends its hidden states in, from its placement.
pub fn wire_dtype(placement: &PoolPlacement) -> HiddenDtype {
    if placement.hidden_bf16 == Some(true) {
        HiddenDtype::Bf16
    } else {
        HiddenDtype::F32
    }
}

/// The engine's output → `StageResult` for the relay.
pub fn stage_result(request_id: &str, emit: StageEmit, dtype: HiddenDtype) -> StageResult {
    match emit {
        StageEmit::Hidden {
            step,
            chunk,
            last_chunk,
            hidden,
            prompt_tokens,
        } => StageResult {
            request_id: request_id.to_string(),
            step,
            chunk,
            last_chunk,
            payload: Some(stage_result::Payload::Hidden(hidden_to_wire(
                &hidden, dtype,
            ))),
            prompt_tokens,
            error: None,
            error_code: None,
        },
        StageEmit::Token { step, token } => StageResult {
            request_id: request_id.to_string(),
            step,
            chunk: 0,
            last_chunk: true,
            payload: Some(stage_result::Payload::TokenId(token)),
            prompt_tokens: None,
            error: None,
            error_code: None,
        },
    }
}

/// A `StageResult` that fails the pooled request (§12.7). `error_code` says
/// when the request itself was the cause, as on `GeneratedText`.
/// A prompt too long for this node's context also carries its size as
/// `prompt_tokens`, as `GeneratedText.usage` does.
pub fn stage_error(request_id: &str, error: &GenerationError) -> StageResult {
    StageResult {
        prompt_tokens: error.prompt_tokens,
        ..stage_error_with(request_id, &error.message, error.code)
    }
}

/// The same, with the error code the backend maps (`context_length_exceeded`,
/// `invalid_request`, `pool_link_failed`, `pool_backpressure`); None is a node
/// failure.
pub fn stage_error_with(request_id: &str, error: &str, code: Option<&str>) -> StageResult {
    StageResult {
        request_id: request_id.to_string(),
        error: Some(error.to_string()),
        error_code: code.map(str::to_string),
        ..Default::default()
    }
}

pub(crate) fn envelope(device_id: &str, msg: stream_events_request::Msg) -> StreamEventsRequest {
    StreamEventsRequest {
        msg: Some(msg),
        user_id: String::new(),
        device_id: device_id.to_string(),
    }
}

/// Send a `StageResult` from async code.
pub async fn send_stage_result(outbox: &Outbox, device_id: &str, result: StageResult) {
    let message = envelope(device_id, stream_events_request::Msg::StageResult(result));
    if outbox.send(message).await.is_err() {
        eprintln!("Could not send a StageResult: the connection is gone");
    }
}

/// A stage's end of the relay: its ordered inbox in, `StageResult`s out.
/// Used from the stage's blocking thread.
pub struct ClientLink {
    request_id: String,
    device_id: String,
    inbox: mpsc::Receiver<StageInput>,
    outbox: Outbox,
    cancel: CancellationToken,
    failure: LinkFailure,
    dtype: HiddenDtype,
    wait: IdleWait,
}

impl StageLink for ClientLink {
    fn recv(&mut self) -> Result<Option<StageInput>, String> {
        recv_input(&self.inbox, &self.cancel, &self.failure, &mut self.wait)
    }

    fn send(&mut self, out: StageEmit) -> Result<(), String> {
        self.wait.sent();
        let message = envelope(
            &self.device_id,
            stream_events_request::Msg::StageResult(stage_result(
                &self.request_id,
                out,
                self.dtype,
            )),
        );
        self.outbox
            .blocking_send(message)
            .map_err(|_| "the connection to the backend is gone".to_string())
    }

    fn hidden_value_bytes(&self) -> usize {
        value_bytes(self.dtype)
    }
}

/// Bytes per hidden-state value in `dtype` on the wire.
pub fn value_bytes(dtype: HiddenDtype) -> usize {
    match dtype {
        HiddenDtype::Bf16 => 2,
        // `wire::hidden_states` writes anything but bf16 as f32.
        HiddenDtype::F32 | HiddenDtype::F16 => 4,
    }
}

/// What a stage task runs for one pooled request.
pub struct StageJob {
    pub request_id: String,
    pub device_id: String,
    pub placement: PoolPlacement,
    pub role: PoolRole,
    pub turns: Vec<ChatTurn>,
    pub options: GenerationOptions,
    /// Set for a DIRECT request: where its inputs come from.
    pub direct: Option<DirectTarget>,
    /// How long the stage waits for an input (`RECV_IDLE`; shorter in tests).
    pub recv_idle: Duration,
}

/// Runs one request's stage to its end. The real one drives the loaded slice;
/// tests use a fake.
pub trait StageEngine: Send + Sync {
    fn run(
        &self,
        job: StageJob,
        link: Box<dyn StageLink + Send>,
        outbox: Outbox,
        cancel: CancellationToken,
    ) -> BoxFuture<'static, Result<(), GenerationError>>;
}

/// A DIRECT session's place in its pool (P2P project 1 §4.4): what the
/// `pool_stage/1` handler checks an incoming stream against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirectTarget {
    pub pool_id: String,
    pub position: u32,
}

/// Why a DIRECT stage failed, set by its link or its incoming stream and
/// reported when the stage ends: the backend's error code (None: a node
/// failure) and the message. The first failure wins.
#[derive(Clone, Default)]
pub struct LinkFailure(Arc<Mutex<Option<Failure>>>);

/// A failure's error code (None: a node failure) and message.
pub type Failure = (Option<&'static str>, String);

impl LinkFailure {
    pub fn set(&self, code: Option<&'static str>, message: impl Into<String>) {
        let mut slot = self.0.lock().unwrap();
        if slot.is_none() {
            *slot = Some((code, message.into()));
        }
    }

    pub fn get(&self) -> Option<Failure> {
        self.0.lock().unwrap().clone()
    }
}

/// Why a `StageForward` was not delivered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ForwardError {
    /// No session for the request: it already ended or was cancelled, and the
    /// relay just had this in flight. Dropped quietly.
    NoSession,
    /// Out of order or unreadable: the request fails.
    Failed(String),
}

struct Session {
    inbox: mpsc::Sender<StageInput>,
    order: OrderMachine,
    cancel: CancellationToken,
    direct: Option<DirectTarget>,
    failure: LinkFailure,
}

impl Session {
    /// The order check and decoding both transports share (§4.4): the input
    /// reaches the stage only if it is the next one expected.
    fn accept(&mut self, forward: &StageForward) -> Result<(), String> {
        self.order
            .accept(forward.step, forward.chunk, forward.last_chunk)
            .map_err(|e| e.to_string())
            .and_then(|()| stage_input(forward))
            .and_then(|input| {
                self.inbox
                    .send(input)
                    .map_err(|_| "the stage already stopped".to_string())
            })
    }
}

/// The node's open stage sessions, by request id.
#[derive(Default)]
pub struct StageSessions {
    sessions: Mutex<HashMap<String, Session>>,
}

impl StageSessions {
    pub fn new() -> Self {
        Self::default()
    }

    fn open(
        &self,
        request_id: &str,
        role: PoolRole,
        cancel: CancellationToken,
        direct: Option<DirectTarget>,
    ) -> Result<(mpsc::Receiver<StageInput>, LinkFailure), String> {
        let mut sessions = self.sessions.lock().unwrap();
        if sessions.contains_key(request_id) {
            return Err(format!("a stage session for {request_id} is already open"));
        }
        // A pool part serves one request at a time (pooling spec Q1): its one
        // context holds one request's KV cache. The backend sends a pool one
        // request at a time, after the previous one's EndStage; one that
        // arrives while another is open is refused, never queued.
        if let Some(other) = sessions.keys().next() {
            return Err(format!(
                "this pool part is already serving request {other}; it serves one at a time"
            ));
        }
        let (inbox, rx) = mpsc::channel();
        let failure = LinkFailure::default();
        sessions.insert(
            request_id.to_string(),
            Session {
                inbox,
                order: OrderMachine::for_role(role),
                cancel,
                direct,
                failure: failure.clone(),
            },
        );
        Ok((rx, failure))
    }

    /// Deliver a relayed `StageForward` to its session's inbox, in order. On a
    /// gap, a duplicate, a bad payload or a DIRECT session (whose inputs never
    /// come through the backend) the session is dropped and cancelled, and the
    /// error is returned for the caller to report.
    pub fn forward(&self, forward: &StageForward) -> Result<(), ForwardError> {
        let mut sessions = self.sessions.lock().unwrap();
        let Some(session) = sessions.get_mut(&forward.request_id) else {
            return Err(ForwardError::NoSession);
        };
        let delivered = if session.direct.is_some() {
            Err("a relayed stage input for a direct request".to_string())
        } else {
            session.accept(forward)
        };
        if delivered.is_err() {
            if let Some(session) = sessions.remove(&forward.request_id) {
                session.cancel.cancel();
            }
        }
        delivered.map_err(ForwardError::Failed)
    }

    /// Deliver a `StageForward` read from `pool_stage/1` in `pool_id`. On an
    /// error the session's failure is set, so its stage stops and reports it.
    pub fn forward_direct(
        &self,
        pool_id: &str,
        forward: &StageForward,
    ) -> Result<(), ForwardError> {
        let mut sessions = self.sessions.lock().unwrap();
        let Some(session) = sessions.get_mut(&forward.request_id) else {
            return Err(ForwardError::NoSession);
        };
        let delivered = match &session.direct {
            Some(target) if target.pool_id == pool_id => session.accept(forward),
            _ => Err("a direct stage input for a request not running direct in this pool".into()),
        };
        if let Err(error) = &delivered {
            session.failure.set(None, error.clone());
        }
        delivered.map_err(ForwardError::Failed)
    }

    /// Where a DIRECT request's inputs come from, if it is open and direct.
    pub fn direct_target(&self, request_id: &str) -> Option<DirectTarget> {
        let sessions = self.sessions.lock().unwrap();
        sessions.get(request_id).and_then(|s| s.direct.clone())
    }

    /// A DIRECT request's link failed: its stage stops and reports `code`.
    pub fn fail_link(&self, request_id: &str, code: &'static str, message: &str) {
        if let Some(session) = self.sessions.lock().unwrap().get(request_id) {
            session.failure.set(Some(code), message);
        }
    }

    /// A DIRECT request's input was unusable: its stage stops and reports it
    /// as a node failure.
    pub fn fail_stage(&self, request_id: &str, message: &str) {
        if let Some(session) = self.sessions.lock().unwrap().get(request_id) {
            session.failure.set(None, message);
        }
    }

    /// EndStage: drop the session; its stage sees the inbox close and stops.
    pub fn end(&self, request_id: &str) -> bool {
        self.sessions.lock().unwrap().remove(request_id).is_some()
    }

    /// CancelGeneration: drop the session and cancel its stage.
    pub fn cancel(&self, request_id: &str) -> bool {
        match self.sessions.lock().unwrap().remove(request_id) {
            Some(session) => {
                session.cancel.cancel();
                true
            }
            None => false,
        }
    }

    pub fn is_open(&self, request_id: &str) -> bool {
        self.sessions.lock().unwrap().contains_key(request_id)
    }

    pub fn len(&self) -> usize {
        self.sessions.lock().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Open a stage session for `job` and run it on `engine` in the background.
/// Refused (with the reason, for the caller to report) while the node drains
/// for a model switch, or for a request id already open. When the stage fails
/// for any reason other than being cancelled or ended, a `StageResult{error}`
/// fails the request at the relay.
pub async fn start_stage(
    sessions: Arc<StageSessions>,
    generations: Arc<Generations>,
    engine: Arc<dyn StageEngine>,
    job: StageJob,
    outbox: Outbox,
    direct: Option<crate::direct::DirectDeps>,
) -> Result<tokio::task::JoinHandle<()>, String> {
    let request_id = job.request_id.clone();
    let device_id = job.device_id.clone();
    // Checked before registering with `generations`, whose entry for this id
    // belongs to the session already running.
    if sessions.is_open(&request_id) {
        return Err(format!("a stage session for {request_id} is already open"));
    }
    let Some(cancel) = generations.begin(&request_id).await else {
        return Err("Node is switching models; retry on another node".into());
    };
    let (inbox, failure) =
        match sessions.open(&request_id, job.role, cancel.clone(), job.direct.clone()) {
            Ok(opened) => opened,
            Err(error) => {
                generations.finish(&request_id).await;
                return Err(error);
            }
        };
    let link: Box<dyn StageLink + Send> = match (&job.direct, direct) {
        (None, _) => Box::new(ClientLink {
            request_id: request_id.clone(),
            device_id: device_id.clone(),
            inbox,
            outbox: outbox.clone(),
            cancel: cancel.clone(),
            failure: failure.clone(),
            dtype: wire_dtype(&job.placement),
            wait: IdleWait::new(job.recv_idle),
        }),
        (Some(target), Some(deps)) => Box::new(crate::direct::DirectLink::start(
            &deps,
            &request_id,
            &device_id,
            target,
            inbox,
            cancel.clone(),
            failure.clone(),
            outbox.clone(),
            wire_dtype(&job.placement),
            job.recv_idle,
        )),
        (Some(_), None) => {
            sessions.end(&request_id);
            generations.finish(&request_id).await;
            return Err("a direct stage with no P2P link on this node".into());
        }
    };
    let run = engine.run(job, link, outbox.clone(), cancel.clone());
    Ok(tokio::spawn(async move {
        let result = run.await;
        sessions.end(&request_id);
        generations.finish(&request_id).await;
        if let Err(error) = result {
            if !cancel.is_cancelled() {
                // A link's own failure says what went wrong better than the
                // driver's "the link is gone".
                let result = match failure.get() {
                    Some((code, message)) => stage_error_with(&request_id, &message, code),
                    None => stage_error(&request_id, &error),
                };
                eprintln!(
                    "Stage for {request_id} failed: {}",
                    result.error.as_deref().unwrap_or_default()
                );
                send_stage_result(&outbox, &device_id, result).await;
            }
        }
    }))
}

/// What a `LoadShard` resolves to on this node: the partial file to hold and
/// the layer range to load from it.
#[derive(Clone, Debug, PartialEq)]
pub struct ShardPlan {
    /// `{stem}.layers-{first}-{last}-of-{n}.gguf` in the cache (§9.2).
    pub file_name: String,
    pub range: slice::LayerRange,
    pub placement: PoolPlacement,
}

/// Check a `LoadShard` and name the file it asks for. Everything here becomes
/// a path or a URL, so nothing is trusted: a plain file name, an owner/repo
/// id, a pinned commit SHA (never a branch, §9.3) and a range inside the model.
pub fn plan_shard(shard: &LoadShard) -> Result<ShardPlan, String> {
    crate::catalogue::validate_model_file_name(&shard.model_name)?;
    crate::catalogue::validate_model_ref(&shard.model_ref)?;
    let is_sha =
        shard.revision.len() == 40 && shard.revision.chars().all(|c| c.is_ascii_hexdigit());
    if !is_sha {
        return Err(format!(
            "Refusing revision {:?}: a LoadShard must pin a commit SHA",
            shard.revision
        ));
    }
    let placement = shard
        .placement
        .clone()
        .ok_or("LoadShard carries no placement")?;
    let layers = placement
        .layers
        .clone()
        .ok_or("LoadShard carries no layer range")?;
    if layers.start >= layers.end || layers.end > placement.n_layer {
        return Err(format!(
            "invalid layer range [{}, {}) for a model with {} layers",
            layers.start, layers.end, placement.n_layer
        ));
    }
    let stem = nodea_inference::partial::naming::gguf_stem(&shard.model_name)
        .ok_or_else(|| format!("{:?} is not a .gguf file", shard.model_name))?;
    let file_name = nodea_inference::partial::partial_file_name(
        stem,
        nodea_inference::partial::naming::NameRange::from_half_open(
            layers.start,
            layers.end,
            placement.n_layer,
        ),
    );
    Ok(ShardPlan {
        file_name,
        range: slice::LayerRange {
            start: layers.start,
            end: layers.end,
        },
        placement,
    })
}

impl ShardPlan {
    /// What the Node page shows of this part (spec §17.1): part k of N and
    /// its inclusive layer range. `model_ref` is the shard's registry key.
    pub fn view(&self, model_ref: &str) -> crate::status::PoolPlacementView {
        crate::status::PoolPlacementView {
            pool_id: self.placement.pool_id.clone(),
            model_ref: model_ref.to_string(),
            part: self.placement.position + 1,
            of: self.placement.pool_size,
            first_layer: self.range.start,
            last_layer: self.range.end - 1,
            n_layer: self.placement.n_layer,
        }
    }
}

/// Routes the stage half of the backend's messages (spec §8.4). What
/// `grpc_client::handle_server_message` hands over before its own handling.
pub struct StageRouter {
    pub sessions: Arc<StageSessions>,
    pub generations: Arc<Generations>,
    pub engine: Arc<dyn StageEngine>,
    pub outbox: Outbox,
    pub device_id: String,
    /// The P2P link, for DIRECT requests (P2P project 1).
    pub p2p: crate::p2p::P2pRuntime,
    /// How long a stage waits for its next input: `RECV_IDLE`.
    pub recv_idle: Duration,
}

impl StageRouter {
    /// Handle `action` if it is a stage message, else hand it back. A cancel
    /// drops the request's stage session and is also handed back, for the
    /// generation side to cancel the token and log as it always has.
    pub async fn route(&self, action: ServerAction) -> Option<ServerAction> {
        match action {
            ServerAction::Stage {
                request_id,
                placement,
                turns,
                options,
                direct,
            } => {
                let role = crate::protocol::pool_role(&Some(placement.clone()))
                    .unwrap_or(PoolRole::Unspecified);
                let deps = match direct {
                    true => match self.p2p.links().await {
                        Some(links) => Some(crate::direct::DirectDeps {
                            links,
                            table: self.p2p.pool_links(),
                        }),
                        None => {
                            let error = "no P2P link on this node for a direct request";
                            eprintln!("Could not open a stage for {request_id}: {error}");
                            self.fail_with(
                                &request_id,
                                error,
                                Some(crate::direct::POOL_LINK_FAILED),
                            )
                            .await;
                            return None;
                        }
                    },
                    false => None,
                };
                let job = StageJob {
                    request_id: request_id.clone(),
                    device_id: self.device_id.clone(),
                    direct: direct.then(|| DirectTarget {
                        pool_id: placement.pool_id.clone(),
                        position: placement.position,
                    }),
                    placement,
                    role,
                    turns,
                    options: *options,
                    recv_idle: self.recv_idle,
                };
                if let Err(error) = start_stage(
                    self.sessions.clone(),
                    self.generations.clone(),
                    self.engine.clone(),
                    job,
                    self.outbox.clone(),
                    deps,
                )
                .await
                {
                    eprintln!("Could not open a stage for {request_id}: {error}");
                    self.fail(&request_id, &error).await;
                }
                None
            }
            ServerAction::StageForward(forward) => {
                match self.sessions.forward(&forward) {
                    Ok(()) => {}
                    Err(ForwardError::NoSession) => {
                        eprintln!(
                            "Dropping a StageForward for {}: no open stage session",
                            forward.request_id
                        );
                    }
                    Err(ForwardError::Failed(error)) => {
                        eprintln!("Failing {}: {error}", forward.request_id);
                        self.fail(&forward.request_id, &error).await;
                    }
                }
                None
            }
            ServerAction::EndStage { request_id } => {
                self.sessions.end(&request_id);
                None
            }
            ServerAction::Cancel { ref request_id } => {
                self.sessions.cancel(request_id);
                Some(action)
            }
            other => Some(other),
        }
    }

    async fn fail(&self, request_id: &str, error: &str) {
        self.fail_with(request_id, error, None).await;
    }

    async fn fail_with(&self, request_id: &str, error: &str, code: Option<&str>) {
        send_stage_result(
            &self.outbox,
            &self.device_id,
            stage_error_with(request_id, error, code),
        )
        .await;
    }
}

/// How long a stage waits for the previous, already ended, request to leave
/// the pool part's context.
const STAGE_TEARDOWN_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// The real engine: the slice loaded in the model manager.
pub struct SliceEngine {
    pub model_manager: crate::model_manager::SharedModelManager,
}

impl StageEngine for SliceEngine {
    fn run(
        &self,
        job: StageJob,
        mut link: Box<dyn StageLink + Send>,
        outbox: Outbox,
        cancel: CancellationToken,
    ) -> BoxFuture<'static, Result<(), GenerationError>> {
        let model_manager = self.model_manager.clone();
        Box::pin(async move {
            // Held only to take the slice: a stage lives for the whole request
            // and must not pin the model manager while it waits on the relay.
            let slice = model_manager
                .lock()
                .await
                .loaded_part()
                .ok_or("No pool part is loaded on this node")?;
            // Only one request's session is open at a time, so a stage still
            // on the slice belongs to a request that has already ended and is
            // clearing its cache: wait for it rather than refuse this one.
            let idle = slice.clone();
            let ready = tokio::task::spawn_blocking(move || idle.wait_idle(STAGE_TEARDOWN_WAIT))
                .await
                .map_err(|e| format!("Waiting for the pool part panicked: {e}"))?;
            if !ready {
                return Err("the pool part is still busy with an earlier request".into());
            }
            // The context the part loaded with, which every member of the
            // pool shares.
            let n_ctx = slice.n_ctx();
            match job.role {
                PoolRole::Head => tokio::task::spawn_blocking(move || {
                    slice::run_head(&slice, &job.turns, &job.options, n_ctx, &mut link)
                })
                .await
                .map_err(|e| format!("The head stage panicked: {e}"))?,
                PoolRole::Middle => Ok(tokio::task::spawn_blocking(move || {
                    slice::run_middle(&slice, n_ctx, &mut link)
                })
                .await
                .map_err(|e| format!("The middle stage panicked: {e}"))??),
                PoolRole::Tail => {
                    let request_id = job.request_id.clone();
                    let device_id = job.device_id.clone();
                    slice::generate_tail_streaming(
                        slice,
                        &job.turns,
                        &job.options,
                        n_ctx,
                        &cancel,
                        link,
                        |update| {
                            // The tail answers the caller exactly as a
                            // whole-model node does (D016).
                            let message = envelope(
                                &device_id,
                                stream_events_request::Msg::GeneratedText(wire::generated_text(
                                    &request_id,
                                    &update,
                                )),
                            );
                            tokio::task::block_in_place(|| {
                                outbox
                                    .blocking_send(message)
                                    .map_err(|_| "Failed to send generated text".to_string())
                            })
                        },
                    )
                    .await
                    .map(|_| ())
                }
                PoolRole::Unspecified => Err("a stage with no pool role".into()),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prefill_arrives_in_chunks_then_one_message_per_step() {
        let mut order = OrderMachine::for_role(PoolRole::Tail);
        assert_eq!(order.expected(), (1, 0));
        order.accept(1, 0, false).unwrap();
        order.accept(1, 1, false).unwrap();
        order.accept(1, 2, true).unwrap();
        assert_eq!(order.expected(), (2, 0));
        order.accept(2, 0, true).unwrap();
        order.accept(3, 0, true).unwrap();
        assert_eq!(order.expected(), (4, 0));
    }

    #[test]
    fn the_head_is_first_fed_the_token_for_step_two() {
        let mut order = OrderMachine::for_role(PoolRole::Head);
        assert_eq!(order.expected(), (2, 0));
        order.accept(2, 0, true).unwrap();
        assert_eq!(order.expected(), (3, 0));
    }

    #[test]
    fn a_skipped_chunk_or_step_is_a_gap() {
        let mut order = OrderMachine::for_role(PoolRole::Middle);
        order.accept(1, 0, false).unwrap();
        assert_eq!(
            order.accept(1, 2, true),
            Err(OrderError::Gap {
                expected: (1, 1),
                got: (1, 2)
            })
        );
        assert_eq!(
            order.accept(2, 0, true),
            Err(OrderError::Gap {
                expected: (1, 1),
                got: (2, 0)
            })
        );
        // Rejected inputs do not move it.
        assert_eq!(order.expected(), (1, 1));
    }

    #[test]
    fn a_repeated_input_is_a_duplicate() {
        let mut order = OrderMachine::for_role(PoolRole::Tail);
        order.accept(1, 0, true).unwrap();
        order.accept(2, 0, true).unwrap();
        assert_eq!(
            order.accept(2, 0, true),
            Err(OrderError::Duplicate {
                expected: (3, 0),
                got: (2, 0)
            })
        );
        assert_eq!(
            order.accept(1, 0, true),
            Err(OrderError::Duplicate {
                expected: (3, 0),
                got: (1, 0)
            })
        );
    }

    #[test]
    fn hidden_states_survive_the_wire_bytes() {
        let hidden = Hidden {
            n_tokens: 2,
            n_embd: 3,
            dtype: slice::HiddenDtype::F32,
            data: vec![0.0, -1.5, 2.25, f32::MAX, f32::MIN_POSITIVE, 7.0],
        };
        let wire = hidden_to_wire(&hidden, HiddenDtype::F32);
        assert_eq!(wire.data.len(), 2 * 3 * 4);
        assert_eq!(&wire.data[4..8], &(-1.5f32).to_le_bytes());
        assert_eq!(hidden_from_wire(&wire).unwrap(), hidden);
    }

    #[test]
    fn malformed_hidden_states_are_refused() {
        let mut wire = hidden_to_wire(
            &Hidden {
                n_tokens: 1,
                n_embd: 2,
                dtype: slice::HiddenDtype::F32,
                data: vec![1.0, 2.0],
            },
            HiddenDtype::F32,
        );
        wire.data.pop();
        assert!(hidden_from_wire(&wire).unwrap_err().contains("bytes"));

        let f16 = HiddenStates {
            dtype: HiddenDtype::F16 as i32,
            ..hidden_to_wire(
                &Hidden {
                    n_tokens: 1,
                    n_embd: 2,
                    dtype: slice::HiddenDtype::F32,
                    data: vec![1.0, 2.0],
                },
                HiddenDtype::F32,
            )
        };
        assert!(hidden_from_wire(&f16).unwrap_err().contains("f32"));
    }

    #[test]
    fn a_sampled_token_becomes_a_last_chunk_token_result() {
        let result = stage_result(
            "r1",
            StageEmit::Token { step: 3, token: 42 },
            HiddenDtype::F32,
        );
        assert_eq!(result.request_id, "r1");
        assert_eq!((result.step, result.chunk, result.last_chunk), (3, 0, true));
        assert_eq!(result.payload, Some(stage_result::Payload::TokenId(42)));
    }

    // --- routing, through `protocol::classify` and a fake engine ---

    use crate::proto::{
        stream_events_response, ChatCompletionRequest, ChatMessage, EndStage, LayerRange,
        StreamEventsResponse,
    };
    use crate::protocol::classify;

    /// Records every input its stage receives, answers each with a token
    /// result, and stops when the link ends. `fail_with` makes it fail instead.
    #[derive(Default)]
    struct FakeEngine {
        received: Arc<Mutex<Vec<(String, StageInput)>>>,
        roles: Arc<Mutex<Vec<(String, PoolRole, String)>>>,
        cancelled: Arc<Mutex<Vec<String>>>,
        fail_with: Option<GenerationError>,
    }

    impl StageEngine for FakeEngine {
        fn run(
            &self,
            job: StageJob,
            mut link: Box<dyn StageLink + Send>,
            _outbox: Outbox,
            cancel: CancellationToken,
        ) -> BoxFuture<'static, Result<(), GenerationError>> {
            let received = self.received.clone();
            let cancelled = self.cancelled.clone();
            let fail_with = self.fail_with.clone();
            self.roles.lock().unwrap().push((
                job.request_id.clone(),
                job.role,
                job.placement.pool_id.clone(),
            ));
            Box::pin(async move {
                if let Some(error) = fail_with {
                    return Err(error);
                }
                tokio::task::spawn_blocking(move || {
                    while let Some(input) = link.recv()? {
                        let step = match &input {
                            StageInput::Hidden { step, .. } | StageInput::Token { step, .. } => {
                                *step
                            }
                        };
                        received
                            .lock()
                            .unwrap()
                            .push((job.request_id.clone(), input));
                        link.send(StageEmit::Token { step, token: 7 })?;
                    }
                    if cancel.is_cancelled() {
                        cancelled.lock().unwrap().push(job.request_id.clone());
                    }
                    Ok::<(), String>(())
                })
                .await
                .unwrap()
                .map_err(GenerationError::from)
            })
        }
    }

    struct Harness {
        router: StageRouter,
        sent: tokio::sync::mpsc::Receiver<StreamEventsRequest>,
        received: Arc<Mutex<Vec<(String, StageInput)>>>,
        roles: Arc<Mutex<Vec<(String, PoolRole, String)>>>,
        cancelled: Arc<Mutex<Vec<String>>>,
    }

    fn harness(engine: FakeEngine) -> Harness {
        let (outbox, sent) = tokio::sync::mpsc::channel(64);
        let (received, roles, cancelled) = (
            engine.received.clone(),
            engine.roles.clone(),
            engine.cancelled.clone(),
        );
        Harness {
            router: StageRouter {
                sessions: Arc::new(StageSessions::new()),
                generations: Arc::new(Generations::new()),
                engine: Arc::new(engine),
                outbox,
                device_id: "device-1".into(),
                p2p: crate::p2p::P2pRuntime::disabled(),
                recv_idle: RECV_IDLE,
            },
            sent,
            received,
            roles,
            cancelled,
        }
    }

    fn placement(role: PoolRole) -> PoolPlacement {
        PoolPlacement {
            pool_id: "pool-1".into(),
            role: role as i32,
            layers: Some(LayerRange { start: 14, end: 28 }),
            position: 1,
            pool_size: 2,
            n_layer: 28,
            n_ctx: None,
            hidden_bf16: None,
        }
    }

    fn chat(request_id: &str, placement: Option<PoolPlacement>) -> StreamEventsResponse {
        StreamEventsResponse {
            request_id: request_id.into(),
            msg: Some(stream_events_response::Msg::ChatCompletionRequest(
                ChatCompletionRequest {
                    messages: vec![ChatMessage {
                        role: "user".into(),
                        content: "hi".into(),
                        ..Default::default()
                    }],
                    placement,
                    ..Default::default()
                },
            )),
        }
    }

    fn hidden_forward(request_id: &str, step: u32, chunk: u32, last: bool) -> StreamEventsResponse {
        let hidden = hidden_to_wire(
            &Hidden {
                n_tokens: 1,
                n_embd: 2,
                dtype: slice::HiddenDtype::F32,
                data: vec![step as f32, chunk as f32],
            },
            HiddenDtype::F32,
        );
        StreamEventsResponse {
            request_id: request_id.into(),
            msg: Some(stream_events_response::Msg::StageForward(StageForward {
                request_id: request_id.into(),
                step,
                chunk,
                last_chunk: last,
                pos: 0,
                payload: Some(stage_forward::Payload::Hidden(hidden)),
            })),
        }
    }

    fn end_stage(request_id: &str) -> StreamEventsResponse {
        StreamEventsResponse {
            request_id: request_id.into(),
            msg: Some(stream_events_response::Msg::EndStage(EndStage {
                request_id: request_id.into(),
            })),
        }
    }

    impl Harness {
        async fn deliver(&self, message: StreamEventsResponse) -> Option<ServerAction> {
            self.router.route(classify(message)).await
        }

        /// The next StageResult the node sent, within a second.
        async fn next_result(&mut self) -> StageResult {
            let message = tokio::time::timeout(Duration::from_secs(1), self.sent.recv())
                .await
                .expect("no StageResult was sent")
                .unwrap();
            match message.msg {
                Some(stream_events_request::Msg::StageResult(result)) => result,
                other => panic!("expected a StageResult, got {other:?}"),
            }
        }

        async fn until_closed(&self, request_id: &str) {
            let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
            while self.router.sessions.is_open(request_id)
                || self.router.generations.in_flight().await > 0
            {
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "the session never closed"
                );
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }

        fn steps_received(&self) -> Vec<(u32, u32)> {
            self.received
                .lock()
                .unwrap()
                .iter()
                .map(|(_, input)| match input {
                    StageInput::Hidden { step, chunk, .. } => (*step, *chunk),
                    StageInput::Token { step, .. } => (*step, 0),
                })
                .collect()
        }
    }

    #[tokio::test]
    async fn a_pooled_request_opens_a_stage_session_in_its_role() {
        let h = harness(FakeEngine::default());

        assert_eq!(
            h.deliver(chat("r1", Some(placement(PoolRole::Tail)))).await,
            None
        );

        assert!(h.router.sessions.is_open("r1"));
        assert_eq!(
            h.router.generations.in_flight().await,
            1,
            "drainable like a generation"
        );
        assert_eq!(
            *h.roles.lock().unwrap(),
            vec![("r1".to_string(), PoolRole::Tail, "pool-1".to_string())]
        );
    }

    #[tokio::test]
    async fn a_request_without_a_pool_role_is_left_to_whole_model_generation() {
        let h = harness(FakeEngine::default());

        let whole = h.deliver(chat("r1", None)).await;
        let unspecified = h
            .deliver(chat("r2", Some(placement(PoolRole::Unspecified))))
            .await;

        assert!(matches!(whole, Some(ServerAction::Generate { .. })));
        assert!(matches!(unspecified, Some(ServerAction::Generate { .. })));
        assert!(h.router.sessions.is_empty());
    }

    #[tokio::test]
    async fn stage_forwards_reach_the_stage_in_order_and_its_results_go_out() {
        let mut h = harness(FakeEngine::default());
        h.deliver(chat("r1", Some(placement(PoolRole::Tail)))).await;

        h.deliver(hidden_forward("r1", 1, 0, false)).await;
        h.deliver(hidden_forward("r1", 1, 1, true)).await;
        h.deliver(hidden_forward("r1", 2, 0, true)).await;

        for step in [1, 1, 2] {
            let result = h.next_result().await;
            assert_eq!(result.request_id, "r1");
            assert_eq!(result.step, step);
            assert_eq!(result.payload, Some(stage_result::Payload::TokenId(7)));
            assert_eq!(result.error, None);
        }
        assert_eq!(h.steps_received(), vec![(1, 0), (1, 1), (2, 0)]);
        // The hidden bytes arrived as the f32 rows that were sent.
        match &h.received.lock().unwrap()[1].1 {
            StageInput::Hidden { hidden, .. } => assert_eq!(hidden.data, vec![1.0, 1.0]),
            other => panic!("expected hidden states, got {other:?}"),
        };
    }

    #[tokio::test]
    async fn a_gap_fails_the_request_and_drops_the_session() {
        let mut h = harness(FakeEngine::default());
        h.deliver(chat("r1", Some(placement(PoolRole::Middle))))
            .await;

        h.deliver(hidden_forward("r1", 1, 0, false)).await;
        assert_eq!(h.next_result().await.error, None);
        h.deliver(hidden_forward("r1", 1, 2, true)).await; // chunk 1 never came

        let failure = h.next_result().await;
        assert_eq!(failure.request_id, "r1");
        assert!(
            failure.error.as_deref().unwrap().contains("gap"),
            "{failure:?}"
        );
        h.until_closed("r1").await;
        assert_eq!(
            h.steps_received(),
            vec![(1, 0)],
            "the gap never reached the stage"
        );
        assert_eq!(*h.cancelled.lock().unwrap(), vec!["r1".to_string()]);
    }

    #[tokio::test]
    async fn a_duplicate_fails_the_request_and_drops_the_session() {
        let mut h = harness(FakeEngine::default());
        h.deliver(chat("r1", Some(placement(PoolRole::Tail)))).await;

        h.deliver(hidden_forward("r1", 1, 0, true)).await;
        assert_eq!(h.next_result().await.error, None);
        h.deliver(hidden_forward("r1", 1, 0, true)).await;

        let failure = h.next_result().await;
        assert!(
            failure.error.as_deref().unwrap().contains("duplicate"),
            "{failure:?}"
        );
        h.until_closed("r1").await;
        assert_eq!(h.steps_received(), vec![(1, 0)]);
    }

    #[tokio::test]
    async fn end_stage_drops_the_session_and_the_stage_ends_cleanly() {
        let mut h = harness(FakeEngine::default());
        h.deliver(chat("r1", Some(placement(PoolRole::Head)))).await;

        assert_eq!(h.deliver(end_stage("r1")).await, None);

        h.until_closed("r1").await;
        assert!(
            h.cancelled.lock().unwrap().is_empty(),
            "ended, not cancelled"
        );
        assert!(
            h.sent.try_recv().is_err(),
            "a stage that ended normally reports nothing"
        );
        // A forward the relay still had in flight is dropped quietly.
        h.deliver(hidden_forward("r1", 2, 0, true)).await;
        assert!(h.sent.try_recv().is_err());
    }

    #[tokio::test]
    async fn cancel_drops_the_session_and_cancels_the_stage() {
        let mut h = harness(FakeEngine::default());
        h.deliver(chat("r1", Some(placement(PoolRole::Tail)))).await;
        let cancel = StreamEventsResponse {
            request_id: "r1".into(),
            msg: Some(stream_events_response::Msg::CancelGeneration(
                crate::proto::CancelGeneration {},
            )),
        };

        let passed_on = h.deliver(cancel).await;

        assert_eq!(
            passed_on,
            Some(ServerAction::Cancel {
                request_id: "r1".into()
            }),
            "handed back for the generation side too"
        );
        h.until_closed("r1").await;
        assert_eq!(*h.cancelled.lock().unwrap(), vec!["r1".to_string()]);
        assert!(
            h.sent.try_recv().is_err(),
            "a cancelled stage reports nothing"
        );
    }

    #[tokio::test]
    async fn a_failing_stage_fails_the_request() {
        let mut h = harness(FakeEngine {
            fail_with: Some("No pool part is loaded on this node".into()),
            ..Default::default()
        });
        h.deliver(chat("r1", Some(placement(PoolRole::Head)))).await;

        let failure = h.next_result().await;
        assert_eq!(failure.request_id, "r1");
        assert_eq!(
            failure.error.as_deref(),
            Some("No pool part is loaded on this node")
        );
        // The node's own failure: no code, so the backend answers 502.
        assert_eq!(failure.error_code, None);
        h.until_closed("r1").await;
    }

    #[tokio::test]
    async fn a_request_caused_stage_failure_carries_its_code() {
        let mut h = harness(FakeEngine {
            fail_with: Some(GenerationError::context_length_exceeded(
                9000,
                "The prompt is 9000 tokens, which does not fit this node's 8192-token context",
            )),
            ..Default::default()
        });
        h.deliver(chat("r1", Some(placement(PoolRole::Head)))).await;

        let failure = h.next_result().await;
        assert_eq!(
            failure.error_code.as_deref(),
            Some("context_length_exceeded")
        );
        assert!(failure.error.as_deref().unwrap().contains("9000"));
        assert_eq!(failure.prompt_tokens, Some(9000));
        h.until_closed("r1").await;
    }

    #[tokio::test]
    async fn a_silent_peer_fails_the_request_as_member_lost_and_the_part_takes_the_next() {
        let mut h = harness(FakeEngine::default());
        h.router.recv_idle = Duration::from_millis(200);
        h.deliver(chat("r1", Some(placement(PoolRole::Tail)))).await;

        // Nothing ever arrives for r1.
        let failure = h.next_result().await;
        assert_eq!(failure.request_id, "r1");
        assert_eq!(failure.error_code.as_deref(), Some(POOL_MEMBER_LOST));
        assert!(failure.error.as_deref().unwrap().contains("sent nothing"));
        h.until_closed("r1").await;

        h.deliver(chat("r2", Some(placement(PoolRole::Tail)))).await;
        assert!(h.router.sessions.is_open("r2"));
    }

    #[test]
    fn a_stage_that_sent_several_chunks_waits_for_each_of_them() {
        let idle = Duration::from_millis(200);
        let failure = LinkFailure::default();
        let cancel = CancellationToken::new();
        let (tx, rx) = mpsc::channel();
        let late = |tx: mpsc::Sender<StageInput>| {
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(400));
                let _ = tx.send(StageInput::Token {
                    step: 2,
                    pos: 3,
                    token: 7,
                });
            })
        };

        // A head that sent three chunks may wait three times the limit.
        let mut wait = IdleWait::new(idle);
        for _ in 0..3 {
            wait.sent();
        }
        let sender = late(tx.clone());
        assert!(matches!(
            recv_input(&rx, &cancel, &failure, &mut wait),
            Ok(Some(StageInput::Token { step: 2, .. }))
        ));
        sender.join().unwrap();

        // After that input, one message sent: one limit, and it fails.
        wait.sent();
        let sender = late(tx);
        let error = recv_input(&rx, &cancel, &failure, &mut wait).unwrap_err();
        assert!(error.contains("sent nothing"), "{error}");
        assert_eq!(failure.get().unwrap().0, Some(POOL_MEMBER_LOST));
        sender.join().unwrap();
    }

    /// A middle part forwards every prompt chunk as it arrives, then waits for
    /// the next step while the tail works through all of them: the chunks of
    /// one step do not reset its allowance.
    #[test]
    fn a_middle_that_forwarded_a_long_prompt_waits_for_each_chunk() {
        let idle = Duration::from_millis(200);
        let failure = LinkFailure::default();
        let cancel = CancellationToken::new();
        let (tx, rx) = mpsc::channel();
        let input = |step: u32, chunk: u32| StageInput::Hidden {
            step,
            chunk,
            last_chunk: false,
            pos: chunk,
            hidden: Hidden {
                n_tokens: 1,
                n_embd: 1,
                dtype: slice::HiddenDtype::F32,
                data: vec![0.0],
            },
        };
        let late = |tx: mpsc::Sender<StageInput>, step: u32| {
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(400));
                let _ = tx.send(input(step, 0));
            })
        };

        let mut wait = IdleWait::new(idle);
        for chunk in 0..3 {
            tx.send(input(1, chunk)).unwrap();
            assert!(recv_input(&rx, &cancel, &failure, &mut wait).is_ok());
            wait.sent();
        }
        // Three chunks forwarded: three limits for the next step.
        let sender = late(tx.clone(), 2);
        assert!(matches!(
            recv_input(&rx, &cancel, &failure, &mut wait),
            Ok(Some(StageInput::Hidden { step: 2, .. }))
        ));
        sender.join().unwrap();

        // A new step resets it: one message forwarded, one limit.
        wait.sent();
        let sender = late(tx, 3);
        let error = recv_input(&rx, &cancel, &failure, &mut wait).unwrap_err();
        assert!(error.contains("sent nothing"), "{error}");
        sender.join().unwrap();
    }

    #[test]
    fn the_placement_picks_the_wire_dtype() {
        let mut p = placement(PoolRole::Head);
        assert_eq!(wire_dtype(&p), HiddenDtype::F32);
        p.hidden_bf16 = Some(false);
        assert_eq!(wire_dtype(&p), HiddenDtype::F32);
        p.hidden_bf16 = Some(true);
        assert_eq!(wire_dtype(&p), HiddenDtype::Bf16);

        let emit = StageEmit::Hidden {
            step: 1,
            chunk: 0,
            last_chunk: true,
            hidden: Hidden {
                n_tokens: 2,
                n_embd: 3,
                dtype: slice::HiddenDtype::F32,
                data: vec![1.0; 6],
            },
            prompt_tokens: None,
        };
        let result = stage_result("r1", emit, HiddenDtype::Bf16);
        match result.payload {
            Some(stage_result::Payload::Hidden(h)) => {
                assert_eq!(h.dtype, HiddenDtype::Bf16 as i32);
                assert_eq!(h.data.len(), 2 * 3 * 2);
            }
            other => panic!("expected hidden states, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_draining_node_refuses_a_stage() {
        let mut h = harness(FakeEngine::default());
        h.router.generations.drain(Duration::from_millis(1)).await;

        h.deliver(chat("r1", Some(placement(PoolRole::Tail)))).await;

        let failure = h.next_result().await;
        assert!(failure
            .error
            .as_deref()
            .unwrap()
            .contains("switching models"));
        assert!(h.router.sessions.is_empty());
    }

    #[tokio::test]
    async fn a_second_stage_for_the_same_request_is_refused() {
        let mut h = harness(FakeEngine::default());
        h.deliver(chat("r1", Some(placement(PoolRole::Tail)))).await;

        h.deliver(chat("r1", Some(placement(PoolRole::Tail)))).await;

        let failure = h.next_result().await;
        assert!(failure.error.as_deref().unwrap().contains("already open"));
        assert!(
            h.router.sessions.is_open("r1"),
            "the first one keeps running"
        );
        assert_eq!(h.router.generations.in_flight().await, 1);
    }

    // --- LoadShard ---

    #[tokio::test]
    async fn a_second_request_while_one_is_open_is_refused_not_queued() {
        let mut h = harness(FakeEngine::default());
        h.deliver(chat("r1", Some(placement(PoolRole::Tail)))).await;

        h.deliver(chat("r2", Some(placement(PoolRole::Tail)))).await;

        let failure = h.next_result().await;
        assert_eq!(failure.request_id, "r2");
        assert!(failure.error.as_deref().unwrap().contains("one at a time"));
        assert!(!h.router.sessions.is_open("r2"));
        assert!(
            h.router.sessions.is_open("r1"),
            "the first one keeps running"
        );

        // Once the first has ended, the next one gets the part.
        h.deliver(end_stage("r1")).await;
        h.until_closed("r1").await;
        h.deliver(chat("r3", Some(placement(PoolRole::Tail)))).await;
        assert!(h.router.sessions.is_open("r3"));
    }

    fn shard() -> LoadShard {
        LoadShard {
            model_key: "qwen3-8b".into(),
            model_ref: "Qwen/Qwen3-8B-GGUF".into(),
            model_name: "Qwen3-8B-Q4_K_M.gguf".into(),
            revision: "0123456789abcdef0123456789abcdef01234567".into(),
            placement: Some(placement(PoolRole::Tail)),
            file_sha256: None,
        }
    }

    #[test]
    fn a_load_shard_names_its_partial_file_and_range() {
        let plan = plan_shard(&shard()).unwrap();
        assert_eq!(plan.file_name, "Qwen3-8B-Q4_K_M.layers-14-27-of-28.gguf");
        assert_eq!(plan.range, slice::LayerRange { start: 14, end: 28 });
        assert_eq!(plan.placement.pool_id, "pool-1");
    }

    #[test]
    fn a_shard_plan_shows_as_part_k_of_n_with_an_inclusive_range() {
        let view = plan_shard(&shard()).unwrap().view("qwen3-8b");
        assert_eq!(
            view,
            crate::status::PoolPlacementView {
                pool_id: "pool-1".into(),
                model_ref: "qwen3-8b".into(),
                part: 2,
                of: 2,
                first_layer: 14,
                last_layer: 27,
                n_layer: 28,
            }
        );
    }

    #[test]
    fn a_load_shard_is_classified_for_the_shard_path() {
        let message = StreamEventsResponse {
            request_id: String::new(),
            msg: Some(stream_events_response::Msg::LoadShard(shard())),
        };
        assert_eq!(
            classify(message),
            ServerAction::LoadShard(Box::new(shard()))
        );
    }

    #[test]
    fn an_unsafe_or_unpinned_load_shard_is_refused() {
        let unpinned = LoadShard {
            revision: "main".into(),
            ..shard()
        };
        assert!(plan_shard(&unpinned).unwrap_err().contains("commit SHA"));

        let traversal = LoadShard {
            model_name: "../evil.gguf".into(),
            ..shard()
        };
        assert!(plan_shard(&traversal).is_err());

        let bad_ref = LoadShard {
            model_ref: "not-a-repo".into(),
            ..shard()
        };
        assert!(plan_shard(&bad_ref).is_err());

        let mut out_of_range = shard();
        out_of_range.placement.as_mut().unwrap().layers = Some(LayerRange { start: 20, end: 40 });
        assert!(plan_shard(&out_of_range)
            .unwrap_err()
            .contains("invalid layer range"));

        let no_placement = LoadShard {
            placement: None,
            ..shard()
        };
        assert!(plan_shard(&no_placement).is_err());
    }
}
