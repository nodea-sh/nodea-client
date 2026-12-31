//! The `infer/1` purpose (P2P project 2 §4.2): a request served device to
//! device on a route lease's grant, with no content through the backend.
//!
//! Requester → provider: `ChatCompletionRequest`, then optionally
//! `CancelGeneration`. Provider → requester: `GeneratedText` until `last`,
//! then a `UsageReceipt` signed by the provider (§8), then FIN. The requester
//! countersigns the receipt; both report their copy in `UsageReceipts`.
//!
//! The provider runs the same generation code as a dispatched request
//! (`Generator` for the model manager), refuses with `overloaded` while the
//! model asked for is busy so the requester fails over (§4.1), and accepts
//! only a grant whose scope names a model it has resident and the stream's
//! lease. Different resident models serve in parallel (R2.6). There is no
//! token budget (M2 decision).

use crate::generations::Generations;
use crate::model_manager::{ChatTurn, GenerationOptions, SharedModelManager};
use crate::openai_request::{chat_turns, generation_options};
use crate::proto::{
    CancelGeneration, ChatCompletionRequest, GeneratedText, InferContext, Path, UsageReceipt,
};
use nodea_inference::types::{GenerationOutcome, TokenUpdate};
use nodea_inference::wire;
use nodea_p2p::grant::Grant;
use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::links::{BoxFuture, OpenedStream, PeerStream};
use nodea_p2p::{codes, frame, receipt, AllowEntry, LinkError, PeerLinks, StreamHandler};
use nodea_proto::StreamHeader;
use prost::Message;
use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

pub const PURPOSE: &str = "infer/1";
/// Largest frame either side accepts: a long conversation in one request.
pub const MAX_FRAME: usize = 16 * 1024 * 1024;
pub(crate) const MAX_REQUEST_ID: usize = 64;
/// Receipts kept for the next `UsageReceipts` report; beyond this the oldest
/// go (the backend then counts "one missing").
const MAX_PENDING_RECEIPTS: usize = 4096;
/// How long a reported receipt is kept in case its report was lost: a backend
/// cut off silently takes up to the keepalive (30 s) to notice, and what was
/// written to the stream meanwhile never arrived. Past the report interval
/// and that, with room to spare.
pub const REDELIVER_WINDOW: std::time::Duration = std::time::Duration::from_secs(60);

/// A running generation.
pub type GenFuture<'a> = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<GenerationOutcome, String>> + Send + 'a>,
>;

/// What a provider generates with. The model manager in production; a fake
/// in tests (`cargo test` on macOS can't create a Metal device).
pub trait Generator: Send + Sync + 'static {
    /// Whether a generation is running on the model `model_ref` (a dispatched
    /// one or another `infer/1`): the provider then refuses with
    /// `overloaded`. Other models do not count.
    fn busy(&self, model_ref: &str) -> bool;
    /// How many requests the model `model_ref` runs at once: the provider
    /// accepts that many `infer/1` streams for it before `overloaded`.
    fn lanes(&self, _model_ref: &str) -> usize {
        1
    }
    /// The registry keys of every model resident now, whole or a pool part.
    fn loaded_model_refs(&self) -> Vec<String>;
    /// What runs a pool member's stage (§4.3); None where pools are not
    /// served over `infer/1`.
    fn stage_engine(&self) -> Option<Arc<dyn crate::stage::StageEngine>> {
        None
    }
    /// Generate with the resident model `model_ref`.
    fn generate<'a>(
        &'a self,
        model_ref: &'a str,
        turns: Vec<ChatTurn>,
        options: GenerationOptions,
        cancel: CancellationToken,
        on_update: Box<dyn FnMut(TokenUpdate) -> Result<(), String> + Send + 'a>,
    ) -> GenFuture<'a>;
}

/// The model manager as a `Generator`: the same lock and generation code as
/// a request the backend dispatches.
pub struct ModelGenerator {
    pub model_manager: SharedModelManager,
    pub cache_dir: PathBuf,
}

impl ModelGenerator {
    /// The resident `model_ref` names: loaded under that key, or (loaded
    /// without one) from a file the manifest knows by it.
    pub(crate) fn find(
        &self,
        mm: &crate::model_manager::ModelManager,
        model_ref: &str,
    ) -> Option<Arc<crate::model_manager::Resident>> {
        mm.resident(Some(model_ref)).or_else(|| {
            mm.residents()
                .into_iter()
                .find(|r| self.registry_key(r).as_deref() == Some(model_ref))
        })
    }

    pub(crate) fn registry_key(&self, r: &crate::model_manager::Resident) -> Option<String> {
        let name = r.path().file_name()?.to_str()?;
        if r.key() != name {
            return Some(r.key().to_string());
        }
        crate::catalogue::registry_key(&self.cache_dir, name)
    }
}

impl Generator for ModelGenerator {
    fn busy(&self, model_ref: &str) -> bool {
        // A set change holds the node lock; a generation, its model's lock.
        self.model_manager.try_lock().map_or(true, |mm| {
            self.find(&mm, model_ref).is_some_and(|r| r.busy())
        })
    }

    fn lanes(&self, model_ref: &str) -> usize {
        self.model_manager.try_lock().map_or(1, |mm| {
            self.find(&mm, model_ref)
                .and_then(|r| r.lanes())
                .map_or(1, |n| n as usize)
        })
    }

    fn loaded_model_refs(&self) -> Vec<String> {
        let Ok(mm) = self.model_manager.try_lock() else {
            return Vec::new();
        };
        // Chat models and pool parts: embedding models are served on embed/1.
        mm.residents()
            .iter()
            .filter(|r| r.kind() == nodea_inference::ModelKind::Chat)
            .filter_map(|r| self.registry_key(r))
            .collect()
    }

    fn stage_engine(&self) -> Option<Arc<dyn crate::stage::StageEngine>> {
        Some(Arc::new(crate::stage::SliceEngine {
            model_manager: self.model_manager.clone(),
        }))
    }

    fn generate<'a>(
        &'a self,
        model_ref: &'a str,
        turns: Vec<ChatTurn>,
        options: GenerationOptions,
        cancel: CancellationToken,
        on_update: Box<dyn FnMut(TokenUpdate) -> Result<(), String> + Send + 'a>,
    ) -> GenFuture<'a> {
        Box::pin(async move {
            let resident = {
                let mm = self.model_manager.lock().await;
                self.find(&mm, model_ref).ok_or("Model not loaded")?
            };
            resident
                .generate_streaming(&turns, &options, &cancel, on_update)
                .await
                .map_err(|e| e.to_string())
        })
    }
}

/// Signed receipts waiting for the next `UsageReceipts` report, and those
/// reported in the last `REDELIVER_WINDOW`, sent again on the next session
/// when the stream they went out on ends: the protocol has no acknowledgement,
/// and the backend counts a copy it already has as a duplicate (§8, T10).
#[derive(Clone, Default)]
pub struct ReceiptBox(Arc<Mutex<Receipts>>);

#[derive(Default)]
struct Receipts {
    pending: Vec<UsageReceipt>,
    reported: std::collections::VecDeque<(Instant, UsageReceipt)>,
}

impl ReceiptBox {
    pub fn push(&self, receipt: UsageReceipt) {
        let mut r = self.0.lock().unwrap();
        if r.pending.len() >= MAX_PENDING_RECEIPTS {
            r.pending.remove(0);
        }
        r.pending.push(receipt);
    }

    pub fn take(&self) -> Vec<UsageReceipt> {
        std::mem::take(&mut self.0.lock().unwrap().pending)
    }

    /// `receipts` were written to the backend stream at `now`.
    pub fn reported(&self, receipts: &[UsageReceipt], now: Instant) {
        let mut r = self.0.lock().unwrap();
        while r
            .reported
            .front()
            .is_some_and(|(at, _)| now.duration_since(*at) > REDELIVER_WINDOW)
        {
            r.reported.pop_front();
        }
        r.reported
            .extend(receipts.iter().map(|receipt| (now, receipt.clone())));
        while r.reported.len() > MAX_PENDING_RECEIPTS {
            r.reported.pop_front();
        }
    }

    /// The stream ended at `now`: what it carried in the last
    /// `REDELIVER_WINDOW` goes out again with the next report.
    pub fn redeliver(&self, now: Instant) {
        let mut r = self.0.lock().unwrap();
        let reported = std::mem::take(&mut r.reported);
        let mut again: Vec<UsageReceipt> = reported
            .into_iter()
            .filter(|(at, _)| now.duration_since(*at) <= REDELIVER_WINDOW)
            .map(|(_, receipt)| receipt)
            .collect();
        again.append(&mut r.pending);
        let excess = again.len().saturating_sub(MAX_PENDING_RECEIPTS);
        again.drain(..excess);
        r.pending = again;
    }
}

/// What a pool member needs to serve its part of a pooled request over
/// `infer/1` (§4.3): its stage sessions and the pool's direct links, over
/// which the stages talk (`pool_stage/1`).
#[derive(Clone)]
pub struct PooledDeps {
    pub sessions: Arc<crate::stage::StageSessions>,
    pub direct: crate::direct::DirectDeps,
}

/// The provider side: registered on `PeerLinks` for `infer/1`.
pub struct InferHandler {
    pub generator: Arc<dyn Generator>,
    pub generations: Arc<Generations>,
    pub key: Arc<DeviceKey>,
    pub device_id: String,
    pub receipts: ReceiptBox,
    /// Set where this device can serve its part of a pool (§4.3).
    pub pooled: Option<PooledDeps>,
    /// `infer/1` streams open, per model: up to the model's lanes.
    in_flight: Arc<InFlight>,
    /// (lease, request id) already accepted, until the grant's exp: no replay.
    seen: Mutex<HashMap<(String, String), i64>>,
}

impl InferHandler {
    pub fn new(
        generator: Arc<dyn Generator>,
        generations: Arc<Generations>,
        key: Arc<DeviceKey>,
        device_id: &str,
        receipts: ReceiptBox,
    ) -> Self {
        Self {
            generator,
            generations,
            key,
            device_id: device_id.to_string(),
            receipts,
            pooled: None,
            in_flight: Arc::default(),
            seen: Mutex::new(HashMap::new()),
        }
    }

    /// Count the streams in `in_flight`, which the runtime reports.
    pub(crate) fn with_in_flight(mut self, in_flight: Arc<InFlight>) -> Self {
        self.in_flight = in_flight;
        self
    }

    pub fn with_pools(mut self, pooled: Option<PooledDeps>) -> Self {
        self.pooled = pooled;
        self
    }

    async fn serve_stream(&self, stream: &mut PeerStream) {
        let Ok(ctx) = InferContext::decode(stream.context.as_slice()) else {
            return;
        };
        let _slot = Slot::take(&self.in_flight, &ctx.model_ref);
        let started = Instant::now();
        let request = match frame::read_link_frame(&mut stream.recv, MAX_FRAME).await {
            Ok(Some(bytes)) => ChatCompletionRequest::decode(bytes.as_slice()).ok(),
            _ => return,
        };
        let mut usage = crate::proto::Usage::default();
        let mut sent_last = false;
        let failure = match request {
            None => Some((
                "The request is not a ChatCompletionRequest",
                "invalid_request",
            )),
            Some(request) if request.placement.is_some() => {
                match self.serve_pooled(stream, &ctx, request).await {
                    Ok(((prompt_tokens, completion_tokens), last)) => {
                        usage.prompt_tokens = prompt_tokens;
                        usage.completion_tokens = completion_tokens;
                        sent_last = last;
                        None
                    }
                    Err(f) => Some(f),
                }
            }
            Some(request) => {
                let turns = chat_turns(&request);
                if turns.is_empty() {
                    Some(("No messages in chat request", "invalid_request"))
                } else {
                    let options = generation_options(&request);
                    match self.generate(stream, &ctx, turns, options).await {
                        Ok((u, last)) => {
                            usage = u;
                            sent_last = last;
                            None
                        }
                        Err(e) => {
                            eprintln!("[infer] request {}: {e}", ctx.request_id);
                            Some(("Generation failed on the provider", "provider_error"))
                        }
                    }
                }
            }
        };
        if !sent_last {
            let end = wire::generation_error(
                &ctx.request_id,
                &nodea_inference::GenerationError {
                    code: failure.map(|f| f.1),
                    message: failure.map(|f| f.0).unwrap_or("Generation ended").into(),
                    prompt_tokens: None,
                    retry_after_ms: None,
                },
            );
            let _ = stream.write_frame(&end.encode_to_vec()).await;
        }
        let mut r = UsageReceipt {
            request_id: ctx.request_id.clone(),
            lease_id: ctx.lease_id.clone(),
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            // The engine's timings, so nodea learns this device's speed.
            cached_tokens: usage.cached_tokens,
            prompt_ms: usage.prompt_ms,
            decode_ms: usage.decode_ms,
            duration_ms: started.elapsed().as_millis().min(u32::MAX as u128) as u32,
            path: path_to(stream.remote) as i32,
            provider_device_id: self.device_id.clone(),
            model_ref: ctx.model_ref.clone(),
            ..Default::default()
        };
        if receipt::sign_as_provider(&mut r, &self.key).is_err() {
            return;
        }
        let _ = stream.write_frame(&r.encode_to_vec()).await;
        let _ = stream.send.finish();
        self.receipts.push(r);
    }

    /// A pooled request (§4.3): this device's stage of it, run as a request
    /// nodea dispatched with `stage_transport = DIRECT` is, its messages
    /// for nodea caught instead: the tail's `GeneratedText` goes to the
    /// requester, the head's prompt token count into its receipt. The head
    /// streams no text; it ends when the requester says the tail finished (a
    /// `CancelGeneration` frame). Returns the usage and whether the stream
    /// needs no closing error frame.
    async fn serve_pooled(
        &self,
        stream: &mut PeerStream,
        ctx: &InferContext,
        request: ChatCompletionRequest,
    ) -> Result<((u32, u32), bool), (&'static str, &'static str)> {
        use crate::proto::{stream_events_request::Msg, PoolRole, StageTransport};
        const NO_POOL: (&str, &str) = (
            "This device does not serve pools directly",
            "invalid_request",
        );
        let (Some(pooled), Some(engine)) = (self.pooled.clone(), self.generator.stage_engine())
        else {
            return Err(NO_POOL);
        };
        let placement = request.placement.clone().unwrap_or_default();
        let role = crate::protocol::pool_role(&Some(placement.clone()));
        let tail = match role {
            Some(PoolRole::Head) => false,
            Some(PoolRole::Tail) => true,
            _ => return Err(NO_POOL),
        };
        if request.stage_transport != Some(StageTransport::Direct as i32) {
            return Err((
                "A pooled request over infer/1 runs its stages directly",
                "invalid_request",
            ));
        }
        let turns = chat_turns(&request);
        if turns.is_empty() {
            return Err(("No messages in chat request", "invalid_request"));
        }
        let job = crate::stage::StageJob {
            request_id: ctx.request_id.clone(),
            device_id: self.device_id.clone(),
            direct: Some(crate::stage::DirectTarget {
                pool_id: placement.pool_id.clone(),
                position: placement.position,
            }),
            role: if tail { PoolRole::Tail } else { PoolRole::Head },
            placement,
            turns,
            options: generation_options(&request),
            recv_idle: crate::stage::RECV_IDLE,
        };
        // The stage's messages for nodea, caught here: none of it reaches nodea.
        let (outbox, mut caught) = tokio::sync::mpsc::channel(256);
        let sessions = pooled.sessions.clone();
        crate::stage::start_stage(
            sessions.clone(),
            self.generations.clone(),
            engine,
            job,
            outbox,
            Some(pooled.direct),
        )
        .await
        .map_err(|e| {
            eprintln!("[infer] pooled request {}: {e}", ctx.request_id);
            ("Generation failed on the provider", "provider_error")
        })?;
        let request_id = ctx.request_id.clone();
        let (send, recv) = (&mut stream.send, &mut stream.recv);
        let writer = async {
            let (mut usage, mut last, mut failed) = ((0, 0), !tail, false);
            while let Some(msg) = caught.recv().await {
                match msg.msg {
                    Some(Msg::GeneratedText(text)) if tail => {
                        if let Some(u) = &text.usage {
                            usage = (u.prompt_tokens, u.completion_tokens);
                        }
                        last |= text.last;
                        failed |= text.error.is_some();
                        if frame::write_frame(send, &text.encode_to_vec())
                            .await
                            .is_err()
                        {
                            sessions.cancel(&request_id);
                        }
                    }
                    Some(Msg::StageResult(r)) => {
                        if let Some(n) = r.prompt_tokens {
                            usage.0 = n;
                        }
                        if r.error.is_some() {
                            failed = true;
                        }
                    }
                    _ => {}
                }
            }
            (usage, last && !failed)
        };
        let reader = async {
            loop {
                match frame::read_link_frame(recv, MAX_FRAME).await {
                    // The tail finished (head), or the caller went away (tail).
                    Ok(Some(_)) if tail => {
                        sessions.cancel(&request_id);
                    }
                    Ok(Some(_)) => {
                        sessions.end(&request_id);
                    }
                    Ok(None) => std::future::pending::<()>().await,
                    Err(_) => {
                        sessions.cancel(&request_id);
                        std::future::pending::<()>().await
                    }
                }
            }
        };
        let (usage, ok) = tokio::select! {
            done = writer => done,
            _ = reader => unreachable!("the reader never ends"),
        };
        if ok {
            Ok((usage, true))
        } else {
            Err(("Generation failed on the provider", "provider_error"))
        }
    }

    /// Run the generation, streaming its frames; a frame from the requester
    /// (`CancelGeneration`) or its reset stops it. Returns the usage and
    /// whether the `last` frame went out.
    async fn generate(
        &self,
        stream: &mut PeerStream,
        ctx: &InferContext,
        turns: Vec<ChatTurn>,
        options: GenerationOptions,
    ) -> Result<(crate::proto::Usage, bool), String> {
        let gen_id = format!("infer:{}:{}", ctx.lease_id, ctx.request_id);
        let Some(cancel) = self.generations.begin(&gen_id).await else {
            return Err("the node is switching models".into());
        };
        if !self.generations.attach(&gen_id, &ctx.model_ref).await {
            self.generations.finish(&gen_id).await;
            return Err("the node is switching this model".into());
        }
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<GeneratedText>();
        let request_id = ctx.request_id.clone();
        let generation = self.generator.generate(
            &ctx.model_ref,
            turns,
            options,
            cancel.clone(),
            Box::new(move |update| {
                tx.send(wire::generated_text(&request_id, &update))
                    .map_err(|_| "the requester went away".to_string())
            }),
        );
        let (send, recv) = (&mut stream.send, &mut stream.recv);
        let writer = async {
            let (mut usage, mut last) = (crate::proto::Usage::default(), false);
            while let Some(text) = rx.recv().await {
                if let Some(u) = &text.usage {
                    usage = u.clone();
                }
                last |= text.last;
                if frame::write_frame(send, &text.encode_to_vec())
                    .await
                    .is_err()
                {
                    cancel.cancel();
                }
            }
            (usage, last)
        };
        let reader = async {
            loop {
                match frame::read_link_frame(recv, MAX_FRAME).await {
                    Ok(Some(_)) => cancel.cancel(),                 // CancelGeneration
                    Ok(None) => std::future::pending::<()>().await, // FIN: keep going
                    Err(_) => {
                        cancel.cancel();
                        std::future::pending::<()>().await
                    }
                }
            }
        };
        let (outcome, written) = tokio::select! {
            done = async { tokio::join!(generation, writer) } => done,
            _ = reader => unreachable!("the reader never ends"),
        };
        self.generations.finish(&gen_id).await;
        outcome.map(|_| written)
    }
}

/// Open `infer/1` streams by model. Each change wakes `changed`: the
/// runtime reports the counts to nodea (`DirectLoad`).
#[derive(Default)]
pub(crate) struct InFlight(Mutex<HashMap<String, usize>>, tokio::sync::Notify);

impl InFlight {
    /// The streams open now, by model, in model order.
    pub(crate) fn snapshot(&self) -> Vec<(String, usize)> {
        let mut counts: Vec<_> = self
            .0
            .lock()
            .unwrap()
            .iter()
            .map(|(m, n)| (m.clone(), *n))
            .collect();
        counts.sort();
        counts
    }

    /// Wait for the next change (or one since the last wait).
    pub(crate) async fn changed(&self) {
        self.1.notified().await
    }

    pub(crate) fn any_for(&self, model_ref: &str) -> bool {
        self.count(model_ref) > 0
    }

    pub(crate) fn count(&self, model_ref: &str) -> usize {
        self.0.lock().unwrap().get(model_ref).copied().unwrap_or(0)
    }
}

pub(crate) struct Slot(Arc<InFlight>, String);

impl Slot {
    pub(crate) fn take(counter: &Arc<InFlight>, model_ref: &str) -> Self {
        *counter
            .0
            .lock()
            .unwrap()
            .entry(model_ref.to_string())
            .or_default() += 1;
        counter.1.notify_one();
        Slot(counter.clone(), model_ref.to_string())
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let mut counts = self.0 .0.lock().unwrap();
        if let Some(n) = counts.get_mut(&self.1) {
            *n -= 1;
            if *n == 0 {
                counts.remove(&self.1);
            }
        }
        drop(counts);
        self.0 .1.notify_one();
    }
}

pub(crate) fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or_default()
}

/// The receipt's path: through a blind relay session (its synthetic
/// address, §7); a peer on a private, link-local or loopback address is on
/// the LAN; anything else is direct over WAN.
pub(crate) fn path_to(remote: SocketAddr) -> Path {
    if nodea_p2p::traversal::is_synthetic(&remote) {
        return Path::BlindRelay;
    }
    let lan = match remote.ip() {
        IpAddr::V4(v4) => v4.is_private() || v4.is_link_local() || v4.is_loopback(),
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || (v6.segments()[0] & 0xfe00) == 0xfc00
                || (v6.segments()[0] & 0xffc0) == 0xfe80
                || v6
                    .to_ipv4_mapped()
                    .is_some_and(|v4| v4.is_private() || v4.is_loopback())
        }
    };
    if lan {
        Path::DirectLan
    } else {
        Path::DirectWan
    }
}

impl StreamHandler for InferHandler {
    /// `infer/1` takes grants only, never an allow entry.
    fn check(&self, _entry: Option<&AllowEntry>, _header: &StreamHeader) -> Result<(), u32> {
        Err(codes::NOT_ALLOWED)
    }

    fn check_grant(&self, grant: &Grant, header: &StreamHeader) -> Result<(), u32> {
        let ctx =
            InferContext::decode(header.context.as_slice()).map_err(|_| codes::SCOPE_REFUSED)?;
        if ctx.request_id.is_empty() || ctx.request_id.len() > MAX_REQUEST_ID {
            return Err(codes::SCOPE_REFUSED);
        }
        if grant.scope_text("model") != Some(ctx.model_ref.as_str())
            || grant.scope_text("lease") != Some(ctx.lease_id.as_str())
        {
            return Err(codes::SCOPE_REFUSED);
        }
        let stages_busy = self.pooled.as_ref().is_some_and(|p| !p.sessions.is_empty());
        // Busy is per model: another resident's generation does not count.
        // A model with lanes takes that many streams at once; the engine's
        // own check also counts the requests the backend dispatched.
        if self.in_flight.count(&ctx.model_ref) >= self.generator.lanes(&ctx.model_ref)
            || self.generator.busy(&ctx.model_ref)
            || stages_busy
        {
            return Err(codes::OVERLOADED);
        }
        if !self.generator.loaded_model_refs().contains(&ctx.model_ref) {
            return Err(codes::SCOPE_REFUSED);
        }
        let mut seen = self.seen.lock().unwrap();
        let now = unix_now();
        seen.retain(|_, exp| *exp >= now);
        let key = (ctx.lease_id, ctx.request_id);
        if seen.contains_key(&key) {
            return Err(codes::SCOPE_REFUSED);
        }
        seen.insert(key, grant.exp);
        Ok(())
    }

    fn serve<'a>(&'a self, stream: &'a mut PeerStream) -> BoxFuture<'a> {
        Box::pin(self.serve_stream(stream))
    }
}

/// Why a direct request did not complete; the requester then tries the
/// next unit (§4.1) or falls back (§4.5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InferError {
    /// The provider refused with `overloaded`: try the next unit.
    Busy,
    /// No connection: try the next unit.
    Unreachable(String),
    /// The provider refused the grant or its scope (code).
    Refused(u32),
    /// The stream broke after it was accepted: an error to the caller, never
    /// a silent resend (§4.5).
    Broken(String),
}

impl InferError {
    /// Whether the next unit may be tried for the same request.
    pub fn try_next(&self) -> bool {
        !matches!(self, InferError::Broken(_))
    }

    /// The fallback reason reported for it (§4.5).
    pub fn reason(&self) -> &'static str {
        match self {
            InferError::Busy => "primary_busy",
            InferError::Unreachable(_) => "connect_failed",
            InferError::Refused(_) => "refused",
            InferError::Broken(_) => "provider_failed",
        }
    }
}

pub(crate) fn link_error(e: LinkError) -> InferError {
    match e {
        LinkError::Refused { code, .. } if code == codes::OVERLOADED => InferError::Busy,
        LinkError::Refused { code, .. } => InferError::Refused(code),
        other => InferError::Unreachable(other.to_string()),
    }
}

/// The requester side: send one request to `provider` on its lease grant,
/// calling `on_text` with every `GeneratedText` (the last has `last` set).
/// Returns the provider's receipt, countersigned, when it arrives intact.
#[allow(clippy::too_many_arguments)]
pub async fn request(
    links: &PeerLinks,
    key: &DeviceKey,
    provider: &str,
    grant: Vec<u8>,
    ctx: InferContext,
    chat: &ChatCompletionRequest,
    on_text: impl FnMut(GeneratedText),
    cancel: CancellationToken,
) -> Result<Option<UsageReceipt>, InferError> {
    let s = links
        .open_stream_with_grant(provider, PURPOSE, ctx.encode_to_vec(), grant)
        .await
        .map_err(link_error)?;
    run_request(s, key, provider, &ctx, chat, on_text, cancel).await
}

/// One request on an accepted `infer/1` stream: send it, stream the answer
/// to `on_text`, then read the provider's receipt and countersign it.
async fn run_request(
    mut s: OpenedStream,
    key: &DeviceKey,
    provider: &str,
    ctx: &InferContext,
    chat: &ChatCompletionRequest,
    mut on_text: impl FnMut(GeneratedText),
    cancel: CancellationToken,
) -> Result<Option<UsageReceipt>, InferError> {
    s.write_frame(&chat.encode_to_vec())
        .await
        .map_err(|e| InferError::Broken(e.to_string()))?;
    let mut cancel_sent = false;
    loop {
        let next = tokio::select! {
            _ = cancel.cancelled(), if !cancel_sent => {
                cancel_sent = true;
                let _ = s.write_frame(&CancelGeneration {}.encode_to_vec()).await;
                continue;
            }
            next = s.read_frame() => next,
        };
        let bytes = match next {
            Ok(Some(bytes)) => bytes,
            Ok(None) => return Err(InferError::Broken("the provider closed early".into())),
            Err(e) => return Err(InferError::Broken(e.to_string())),
        };
        let text = GeneratedText::decode(bytes.as_slice())
            .map_err(|_| InferError::Broken("not a GeneratedText".into()))?;
        let last = text.last;
        on_text(text);
        if last {
            break;
        }
    }
    let _ = s.send.finish();
    let receipt = match s.read_frame().await {
        Ok(Some(bytes)) => UsageReceipt::decode(bytes.as_slice()).ok(),
        _ => None,
    };
    Ok(countersigned(receipt, key, provider, ctx))
}

/// The provider's receipt, countersigned, if it is the one for `ctx`.
pub(crate) fn countersigned(
    receipt: Option<UsageReceipt>,
    key: &DeviceKey,
    provider: &str,
    ctx: &InferContext,
) -> Option<UsageReceipt> {
    let mut r = receipt.filter(|r| {
        r.request_id == ctx.request_id
            && r.lease_id == ctx.lease_id
            && r.model_ref == ctx.model_ref
            && r.provider_device_id == provider
    })?;
    receipt::countersign(&mut r, key).ok()?;
    Some(r)
}

/// One target of a pooled request: the device, its grant and its place.
pub struct PoolTarget<'a> {
    pub device_id: &'a str,
    pub grant: Vec<u8>,
    pub placement: crate::proto::PoolPlacement,
}

/// A pooled request (§4.3): the same request, with each member's
/// placement and `stage_transport = DIRECT`, to the pool's head and tail
/// under one request id. The tail streams the answer; the head streams
/// nothing and ends when told the tail finished. Returns the tail's and the
/// head's receipts, countersigned, when they came intact.
#[allow(clippy::too_many_arguments)]
pub async fn pooled_request(
    links: &PeerLinks,
    key: &DeviceKey,
    head: PoolTarget<'_>,
    tail: PoolTarget<'_>,
    ctx: InferContext,
    chat: &ChatCompletionRequest,
    on_text: impl FnMut(GeneratedText),
    cancel: CancellationToken,
) -> Result<(Option<UsageReceipt>, Option<UsageReceipt>), InferError> {
    let part = |placement: crate::proto::PoolPlacement| {
        let mut c = chat.clone();
        c.placement = Some(placement);
        c.stage_transport = Some(crate::proto::StageTransport::Direct as i32);
        c
    };
    let context = ctx.encode_to_vec();
    let (head_stream, tail_stream) = tokio::join!(
        links.open_stream_with_grant(head.device_id, PURPOSE, context.clone(), head.grant),
        links.open_stream_with_grant(tail.device_id, PURPOSE, context, tail.grant),
    );
    let mut h = head_stream.map_err(link_error)?;
    let t = tail_stream.map_err(link_error)?;
    h.write_frame(&part(head.placement).encode_to_vec())
        .await
        .map_err(|e| InferError::Broken(e.to_string()))?;
    let answer = run_request(
        t,
        key,
        tail.device_id,
        &ctx,
        &part(tail.placement),
        on_text,
        cancel,
    )
    .await;
    // Done, or failed: the head ends either way, then sends its receipt.
    let _ = h.write_frame(&CancelGeneration {}.encode_to_vec()).await;
    let _ = h.send.finish();
    let mut last = None;
    while let Ok(Some(bytes)) = h.read_frame().await {
        last = Some(bytes);
    }
    let head_receipt = last.and_then(|b| UsageReceipt::decode(b.as_slice()).ok());
    let head_receipt = countersigned(head_receipt, key, head.device_id, &ctx);
    answer.map(|tail_receipt| (tail_receipt, head_receipt))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn receipt(id: &str) -> UsageReceipt {
        UsageReceipt {
            request_id: id.into(),
            ..Default::default()
        }
    }

    fn ids(v: Vec<UsageReceipt>) -> Vec<String> {
        v.into_iter().map(|r| r.request_id).collect()
    }

    #[test]
    fn the_path_is_the_relay_the_lan_or_the_wan() {
        let at = |s: &str| path_to(s.parse().unwrap());
        assert_eq!(at("240.0.0.7:443"), Path::BlindRelay);
        assert_eq!(at("192.168.1.20:51000"), Path::DirectLan);
        assert_eq!(at("10.201.0.12:51000"), Path::DirectLan);
        assert_eq!(at("[fe80::1]:51000"), Path::DirectLan);
        // Shared address space (CGNAT, the e2e harness's WAN) is not a LAN.
        assert_eq!(at("100.80.0.3:40001"), Path::DirectWan);
        assert_eq!(at("198.51.100.7:40001"), Path::DirectWan);
        assert_eq!(at("[2a01:4f8::5]:51000"), Path::DirectWan);
    }

    #[test]
    fn receipts_reported_on_a_stream_that_ended_go_out_again_before_the_new_ones() {
        let (book, now) = (ReceiptBox::default(), Instant::now());
        book.push(receipt("a"));
        book.reported(&book.take(), now);
        book.push(receipt("b"));
        book.redeliver(now + Duration::from_secs(30));
        assert_eq!(ids(book.take()), ["a", "b"]);
        // Once: a second end of stream has nothing more to send again.
        book.redeliver(now + Duration::from_secs(31));
        assert!(book.take().is_empty());
    }

    #[test]
    fn only_the_last_window_of_reports_is_sent_again() {
        let (book, now) = (ReceiptBox::default(), Instant::now());
        book.reported(&[receipt("old")], now);
        book.reported(&[receipt("recent")], now + Duration::from_secs(50));
        book.redeliver(now + REDELIVER_WINDOW + Duration::from_secs(1));
        assert_eq!(ids(book.take()), ["recent"]);
    }
}
