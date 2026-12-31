//! A layer-range slice of a model and the per-request stage that runs it.
//!
//! Ported from `nodea-pipeline/src/stage.rs` (PR #42), with its GGUF rewrite
//! replaced by the fork's range load: a `ModelSlice` loads only `[start, end)`
//! of a whole or partial GGUF through the `layer_range` metadata override,
//! instead of writing a sliced file to disk and loading that.
//!
//! The fork renumbers a loaded range from 0, with one empty layer in front when
//! the range does not start the model. `model.n_layer()` counts that layer, so
//! it is only used to name the captured output tensor (`l_out-{n_layer()-1}`);
//! `SliceInfo::n_layer` is the range size. Each layer keeps its original
//! behaviour, which is why layer-index-sensitive models such as gemma3 stay
//! token-exact.
//!
//! - The head takes tokens; every other stage takes the previous stage's
//!   hidden states as input embeddings.
//! - Every stage but the tail hands on its last layer's output, captured from
//!   the graph. All tokens in a chunk are marked as output, or the capture
//!   would keep only the last row.
//! - The tail produces logits for the last row; the shared generation loop
//!   samples them with the same sampler chain whole-model generation uses.
//!
//! A slice allocates one context, with its KV cache, at load and keeps it for
//! as long as it is loaded, as a whole model does (`decoder.rs`). It lives on
//! a thread of its own, which runs one request's stage at a time and clears
//! the cache when the stage ends, however it ends.

use llama_cpp_4::chat::ChatTemplates;
use llama_cpp_4::context::params::LlamaContextParams;
use llama_cpp_4::context::tensor_capture::TensorCapture;
use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::llama_batch::LlamaBatch;
use llama_cpp_4::llama_batch_ext::{EmbeddingRows, LlamaBatchExt, LlamaProcessType};
use llama_cpp_4::model::params::kv_overrides::ParamOverrideValue;
use llama_cpp_4::model::params::LlamaModelParams;
use llama_cpp_4::model::{AddBos, LlamaModel};
use llama_cpp_4::sampling::LlamaSampler;
use llama_cpp_4::token::LlamaToken;
use std::mem::ManuallyDrop;
use std::num::NonZeroU32;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::pin::pin;
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use super::backend;
use super::chat::ChatInputs;
use super::context::ContextSettings;
pub use super::distributed::{
    generate_tail_streaming, prefill_chunk_tokens, run_head, run_middle, StageEmit, StageInput,
    StageLink, DIRECT_MAX_STAGE_MESSAGE_BYTES, MAX_STAGE_MESSAGE_BYTES, PREFILL_CHUNK_TOKENS,
};
use crate::types::{ChatTurn, GenerationError, GenerationOptions, LoadOptions};

/// Largest batch one forward takes. The capture keeps one tensor per name, so
/// a batch split into several ubatches would lose all but the last; a single
/// ubatch of this size avoids that. Matches the engine's prompt batch size.
pub const N_BATCH: u32 = 512;

/// Architectures the fork can split by layer range. The backend never sends a
/// `LoadShard` for an arch outside this set, and `ModelSlice::load` refuses one
/// before it touches llama.cpp, so the error is ours and specific.
///
/// The architectures that write text and that the engine's layer-range test
/// covers, each also checked through our own partial files
/// (tests/contract_split_archs.rs). A checked-in fixture shared with the backend
/// guards against drift (§8.1).
pub const SPLITTABLE_ARCHS: &[&str] = &[
    "afmoe",
    "aion",
    "apertus",
    "arcee",
    "arctic",
    "baichuan",
    "bailingmoe",
    "bailingmoe2",
    "bailingmoe3",
    "bienenelfe1",
    "bloom",
    "chatglm",
    "clover_moe",
    "codeshell",
    "cohere2",
    "cohere2moe",
    "command-r",
    "dbrx",
    "deci",
    "deepseek",
    "deepseek2",
    "deepseek32",
    "deepseek4",
    "domynedge",
    "dots1",
    "dots3note",
    "ergo",
    "ernie4_5",
    "exaone",
    "exaone-moe",
    "exaone4",
    "falcon",
    "falcon-h1",
    "flint",
    "gemma",
    "gemma2",
    "gemma3",
    "gemma4",
    "glm-dsa",
    "glm4",
    "glm4moe",
    "glm5-next",
    "gpt-oss",
    "gpt2",
    "gptneox",
    "granite",
    "granite_swa",
    "granitehybrid",
    "granitemoe",
    "grok",
    "grovemoe",
    "hunyuan-dense",
    "hunyuan-moe",
    "hy_v3",
    "internlm2",
    "jais",
    "jais2",
    "jamba",
    "k2-horizon",
    "kimi-linear",
    "laguna",
    "lfm2",
    "lfm2moe",
    "lfm3",
    "llama",
    "maincoder",
    "mamba",
    "mamba2",
    "maple",
    "mellum",
    "mimo2",
    "minicpm",
    "minicpm5_moe",
    "minimax-m2",
    "minimax-m3",
    "mistral3",
    "mistral4",
    "mpt",
    "muse-glimmer",
    "muse-spark",
    "nemotron",
    "nemotron_h",
    "nemotron_h_moe",
    "olmo",
    "olmo2",
    "olmoe",
    "openelm",
    "orion",
    "pangu-embedded",
    "phi2",
    "phi3",
    "phimoe",
    "plamo",
    "plamo3",
    "qwen",
    "qwen2",
    "qwen2moe",
    "qwen2vl",
    "qwen3",
    "qwen35",
    "qwen35moe",
    "qwen3moe",
    "qwen3next",
    "qwen3vl",
    "qwen3vlmoe",
    "qwen4exp",
    "refact",
    "seed_oss",
    "smallthinker",
    "smollm3",
    "spark2_5",
    "stablelm",
    "starcoder",
    "starcoder2",
    "xing4_0",
    "xverse",
];

/// Whether the model with this header can be split by layer range. Not every
/// Gemma 4 can: the small ones feed each layer an embedding of its own and
/// share caches between layers. Nor can Command R+: from 64 layers on, that
/// family has other tensors, and the engine counts the layers of the part.
/// Nor can models with Hadamard-folded weights: their metadata names layers.
pub fn is_splittable(header: &crate::partial::gguf::Header) -> bool {
    let is_set = |key| header.get_u32(key).is_some_and(|v| v > 0);
    header
        .arch()
        .is_some_and(|arch| SPLITTABLE_ARCHS.contains(&arch))
        && !is_set("gemma4.embedding_length_per_layer_input")
        && !is_set("gemma4.attention.shared_kv_layers")
        && !is_set("prism.hadamard.version")
        && header
            .get_u32("command-r.block_count")
            .is_none_or(|n| n < 64)
}

/// Half-open layer range `[start, end)`. `end == 0` means "to the last layer".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerRange {
    pub start: u32,
    pub end: u32,
}

impl LayerRange {
    /// The whole model: every layer.
    pub fn all() -> Self {
        Self { start: 0, end: 0 }
    }
}

/// Where a range sits in the model, and so what the stage must do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageRole {
    /// Owns layer 0: tokenizes and takes tokens.
    Head,
    /// Neither first nor last: hidden states in, hidden states out.
    Middle,
    /// Owns the last layer: hidden states in, logits out.
    Tail,
    /// One slice that is the whole model: both head and tail.
    Whole,
}

/// What a loaded slice can tell us about itself.
#[derive(Clone, Debug, PartialEq)]
pub struct SliceInfo {
    pub arch: String,
    /// Layers in this slice (`range.end - range.start`), not the whole model.
    pub n_layer: u32,
    /// Values per token in the hidden states between this part and its
    /// neighbours. More than the embedding width when the model passes several
    /// streams from layer to layer.
    pub row_width: u32,
    pub n_vocab: u32,
    pub range: LayerRange,
    pub role: StageRole,
}

/// Row-major hidden states handed between stages: `n_tokens` rows of `n_embd`,
/// the parts' `row_width`.
#[derive(Clone, Debug, PartialEq)]
pub struct Hidden {
    pub n_tokens: u32,
    pub n_embd: u32,
    pub dtype: HiddenDtype,
    pub data: Vec<f32>,
}

/// The element type of a `Hidden`'s data. v1 is always `F32` (Q3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HiddenDtype {
    F32,
    F16,
}

/// What a stage forward produced.
#[derive(Debug, PartialEq)]
pub enum StageOutput {
    /// A middle/head stage: this stage's last-layer hidden states.
    Hidden(Hidden),
    /// A tail stage: the logits of its last row are ready in its context for
    /// the sampler chain (`StageSession::last_output_row`).
    Logits,
}

/// Where one row of a forward goes: its request's lane and position. `last`
/// marks the row whose logits a tail samples from, its request's last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneRow {
    pub lane: u32,
    pub pos: u32,
    pub last: bool,
}

impl LaneRow {
    /// `n` rows of one request on lane 0 from `pos`, the last marked.
    pub fn one_request(pos: u32, n: usize) -> Vec<LaneRow> {
        (0..n)
            .map(|i| LaneRow {
                lane: 0,
                pos: pos + i as u32,
                last: i + 1 == n,
            })
            .collect()
    }
}

/// The batch index of the last row marked `last`: whose logits a tail's
/// shared loop reads after a one-request forward.
fn last_row_of(rows: &[LaneRow]) -> i32 {
    rows.iter().rposition(|r| r.last).unwrap_or(0) as i32
}

/// What a head stage renders a `ChatCompletionRequest` down to: the prompt
/// tokens the chain forwards, and the count the tail reports as `prompt_tokens`
/// (§8.3). The head renders and tokenizes authoritatively; a distributed tail
/// re-renders the same request only for its own grammar/stop/parse state.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedPrompt {
    pub tokens: Vec<u32>,
}

impl PreparedPrompt {
    /// The prompt as `LlamaToken`s for the forward path.
    pub fn as_tokens(&self) -> Vec<LlamaToken> {
        self.tokens.iter().map(|&t| LlamaToken(t as i32)).collect()
    }
}

/// One token the tail sampled. Its logits stay in the tail context, where the
/// shared loop reads logprobs for it after sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampledToken {
    pub token: u32,
}

/// Why a slice could not be loaded or run.
#[derive(Debug)]
pub enum SliceError {
    /// The architecture is not on `SPLITTABLE_ARCHS`.
    NotSplittable(String),
    /// A range that cannot be loaded, e.g. `start >= end` or past the model.
    BadRange(String),
    /// llama.cpp refused the load; carries its logged reason when there is one.
    Load(String),
    /// A forward failed, or was called on the wrong stage role.
    Forward(String),
}

impl std::fmt::Display for SliceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SliceError::NotSplittable(arch) => {
                write!(f, "architecture {arch:?} cannot be split by layer range")
            }
            SliceError::BadRange(m) => write!(f, "invalid layer range: {m}"),
            SliceError::Load(m) => write!(f, "could not load the slice: {m}"),
            SliceError::Forward(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for SliceError {}

/// A loaded range of a model, with the one context its stages run on.
pub struct ModelSlice {
    core: Arc<SliceModel>,
    stage: StageThread,
}

/// What a slice loaded: the model range and what a stage needs of it.
pub(super) struct SliceModel {
    model: LlamaModel,
    /// The chat templates, read from the GGUF header metadata (present on every
    /// slice, head or not, since they are not layer tensors). A head renders
    /// the prompt from these; a tail re-renders the same request for its parse
    /// state. `None` only if the slice's file has no usable template.
    templates: Option<ChatTemplates>,
    info: SliceInfo,
    n_ctx: u32,
    context: ContextSettings,
}

impl ModelSlice {
    /// Load `range` from the GGUF at `path`. Refuses an architecture that is
    /// not splittable before touching llama.cpp.
    pub async fn load(
        path: &Path,
        range: LayerRange,
        opts: LoadOptions,
    ) -> Result<Self, SliceError> {
        if !path.exists() {
            return Err(SliceError::Load(format!("model file not found: {path:?}")));
        }
        let path = path.to_path_buf();
        tokio::task::spawn_blocking(move || load_blocking(&path, range, opts))
            .await
            .map_err(|e| SliceError::Load(format!("slice load panicked: {e}")))?
    }

    pub fn info(&self) -> &SliceInfo {
        &self.core.info
    }

    /// Open a stage on a context of its own, apart from the slice's: for an
    /// in-process chain, whose stages all run on one thread. `n_ctx` is
    /// clamped to the context this slice was loaded with.
    pub fn open(&self, n_ctx: u32) -> Result<StageSession<'_>, SliceError> {
        self.open_lanes(n_ctx, 1)
    }

    /// `open` with `lanes` sequences over one shared set of cells, one per
    /// request running at once (`LaneRow::lane`).
    pub fn open_lanes(&self, n_ctx: u32, lanes: u32) -> Result<StageSession<'_>, SliceError> {
        StageSession::new(&self.core, n_ctx.min(self.core.n_ctx), lanes)
    }

    /// The context this slice was loaded with, in tokens: the size of the
    /// context its stages run on. `open` clamps to it.
    pub fn n_ctx(&self) -> u32 {
        self.core.n_ctx
    }

    /// What this slice takes in memory - its layers' weights, its KV cache
    /// and compute buffers - in MB, measured once its context was allocated.
    /// None when the measurement came back empty.
    pub fn memory_mb(&self) -> Option<u32> {
        Some(self.stage.memory_mb).filter(|&mb| mb > 0)
    }

    /// The slice's own model: vocabulary and tokenizer for a distributed tail.
    pub(super) fn model(&self) -> &LlamaModel {
        &self.core.model
    }

    pub(super) fn templates(&self) -> Option<&ChatTemplates> {
        self.core.templates.as_ref()
    }

    /// Run `stage` on the slice's own context and wait for it. One request at
    /// a time: while a stage runs, another is refused, never queued behind it
    /// nor let onto the same cache. The cache is cleared when `stage` returns
    /// or panics, so the next request starts from position 0.
    pub(super) fn run<R, F>(&self, stage: F) -> Result<R, String>
    where
        R: Send,
        F: for<'c> FnOnce(&mut StageSession<'c>) -> R + Send,
    {
        self.stage.run(stage)
    }

    /// Wait up to `timeout` for the stage running on this slice, if any, to
    /// end. Returns whether the slice is idle. For a caller that knows the
    /// request on it has already ended and is only tearing down.
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        self.stage.wait_idle(timeout)
    }
}

/// A stage to run on a slice's context, its lifetime erased (see `run`).
type Job = Box<dyn for<'c> FnOnce(&mut StageSession<'c>) + Send + 'static>;

/// A job, and what the thread drops once the job is done and the cache
/// cleared: its caller waits for that.
struct Message {
    job: Job,
    done: mpsc::SyncSender<()>,
}

/// The thread that owns a slice's one context. Inference contexts are not
/// `Send` and borrow their model, so the context lives on its own thread,
/// which runs stages one after another.
struct StageThread {
    jobs: Option<mpsc::Sender<Message>>,
    thread: Option<JoinHandle<()>>,
    /// Set while a stage runs; notified when it is done.
    busy: Mutex<bool>,
    idle: Condvar,
    memory_mb: u32,
}

/// Clears `busy` when the stage that set it is done.
struct Busy<'a>(&'a StageThread);

impl Drop for Busy<'_> {
    fn drop(&mut self) {
        *self.0.busy.lock().unwrap_or_else(|e| e.into_inner()) = false;
        self.0.idle.notify_all();
    }
}

impl StageThread {
    /// Start the thread and allocate the context on it. Fails, with nothing
    /// left running, when the context cannot be allocated.
    fn start(core: Arc<SliceModel>) -> Result<Self, SliceError> {
        let (jobs, queue) = mpsc::channel::<Message>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<u32, SliceError>>();
        let thread = std::thread::Builder::new()
            .name("nodea-stage".to_string())
            .spawn(move || {
                let mut session = match StageSession::new(&core, core.n_ctx, 1) {
                    Ok(session) => session,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                let bytes: usize = session
                    .ctx
                    .memory_breakdown()
                    .iter()
                    .map(|e| e.total())
                    .sum();
                let _ = ready_tx.send(Ok(crate::memory::bytes_to_mb(bytes as u64)));
                for Message { job, done } in queue {
                    // A panicking stage must not take the slice down with it:
                    // its caller sees no result, and the cache is cleared for
                    // the next request as after any other.
                    let _ = catch_unwind(AssertUnwindSafe(|| job(&mut session)));
                    session.reset();
                    drop(done);
                }
                // `session` (the context) drops here, before this thread's
                // reference to the model it borrows.
            })
            .map_err(|e| SliceError::Load(format!("could not start the stage thread: {e}")))?;

        match ready_rx.recv() {
            Ok(Ok(memory_mb)) => Ok(Self {
                jobs: Some(jobs),
                thread: Some(thread),
                busy: Mutex::new(false),
                idle: Condvar::new(),
                memory_mb,
            }),
            Ok(Err(error)) => {
                let _ = thread.join();
                Err(error)
            }
            Err(_) => {
                let _ = thread.join();
                Err(SliceError::Load(
                    "the stage thread stopped while allocating the context".into(),
                ))
            }
        }
    }

    fn run<R, F>(&self, stage: F) -> Result<R, String>
    where
        R: Send,
        F: for<'c> FnOnce(&mut StageSession<'c>) -> R + Send,
    {
        {
            let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
            if *busy {
                return Err("this pool part is already serving another request".into());
            }
            *busy = true;
        }
        let _busy = Busy(self);

        let (result_tx, result_rx) = mpsc::sync_channel::<R>(1);
        let job: Box<dyn for<'c> FnOnce(&mut StageSession<'c>) + Send + '_> =
            Box::new(move |session: &mut StageSession<'_>| {
                let _ = result_tx.send(stage(session));
            });
        // SAFETY: only the lifetime of what `stage` borrows is erased. This
        // call does not return until the thread has dropped the job (run or
        // not) together with `done`, so nothing the job borrows is used after
        // it returns. If the job never reaches the thread, the failed send
        // hands it back and it drops here.
        let job: Job = unsafe { std::mem::transmute(job) };
        let (done, finished) = mpsc::sync_channel::<()>(0);
        let jobs = self.jobs.as_ref().ok_or("the stage thread has stopped")?;
        jobs.send(Message { job, done })
            .map_err(|_| "the stage thread has stopped".to_string())?;
        // Returns once `done` is dropped: after the job and the cache clear.
        let _ = finished.recv();
        result_rx
            .try_recv()
            .map_err(|_| "the stage panicked".to_string())
    }
}

impl StageThread {
    fn wait_idle(&self, timeout: Duration) -> bool {
        let busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        let (busy, _) = self
            .idle
            .wait_timeout_while(busy, timeout, |busy| *busy)
            .unwrap_or_else(|e| e.into_inner());
        !*busy
    }
}

impl Drop for StageThread {
    /// Free the context before the model: closing the queue ends the thread
    /// once any running stage is done.
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn load_blocking(
    path: &Path,
    range: LayerRange,
    opts: LoadOptions,
) -> Result<ModelSlice, SliceError> {
    let backend = backend();

    // Read the architecture and the whole-model layer count straight from the
    // GGUF header KVs, without loading any tensors. A tensor-mapping probe (a
    // whole-range load) would fail on a *partial* file, which physically holds
    // only its range's tensors — so reading `{arch}.block_count` from the header
    // is both cheaper and the only thing that works for both whole and partial
    // files. The refusal for a non-splittable arch stays ours and specific.
    let header = crate::partial::gguf::read_header(path)
        .map_err(|e| SliceError::Load(format!("reading GGUF header: {e}")))?;
    let arch = header.arch().unwrap_or_default().to_string();
    if !is_splittable(&header) {
        return Err(SliceError::NotSplittable(arch));
    }
    let n_layer_all = header
        .n_layer()
        .ok_or_else(|| SliceError::Load("header has no block_count".into()))?;

    let end = if range.end == 0 {
        n_layer_all
    } else {
        range.end
    };
    if range.start >= end || end > n_layer_all {
        return Err(SliceError::BadRange(format!(
            "[{}, {}) for a model with {n_layer_all} layers",
            range.start, range.end
        )));
    }

    super::take_last_error();
    let layers = format!("{}:{end}", range.start);
    let mut value = [0; 128];
    for (to, from) in value.iter_mut().zip(layers.bytes()) {
        *to = from as std::ffi::c_char;
    }
    let mut params = pin!(LlamaModelParams::default().with_n_gpu_layers(opts.n_gpu_layers));
    params
        .as_mut()
        .append_kv_override(c"layer_range", ParamOverrideValue::Str(value));
    let model = LlamaModel::load_from_file(backend, path, &params)
        .map_err(|e| load_error(e.to_string()))?;

    // An engine without layer ranges ignores the override and loads the whole
    // model. One with them reports the range it loaded.
    if model.meta_val_str("layer_range", 32).ok().as_ref() != Some(&layers) {
        return Err(SliceError::Load(format!(
            "asked for layers {layers}, but this engine loads only whole models"
        )));
    }

    // A slice is not fitted (the backend plans a pool's context): a `Fit`
    // loads at its floor.
    let n_ctx = super::context_fit::clamp_to_trained(opts.n_ctx.floor(), model.n_ctx_train());

    let role = role_of(range.start, end, n_layer_all);
    let info = SliceInfo {
        arch,
        n_layer: end - range.start,
        row_width: match role {
            StageRole::Head | StageRole::Whole => model.n_embd_out(),
            StageRole::Middle | StageRole::Tail => model.n_embd_inp(),
        } as u32,
        n_vocab: model.n_vocab() as u32,
        range,
        role,
    };
    // The template lives in the header KVs, so even a non-head slice carries
    // it; building it here is cheap and keeps `prepare` a pure session call.
    let templates = ChatTemplates::from_model(&model, None).ok();
    let context = ContextSettings::new(&model, &opts);
    let core = Arc::new(SliceModel {
        model,
        templates,
        info,
        n_ctx,
        context,
    });
    // The context is allocated here, not per request, so a load that cannot
    // hold it fails now rather than on the first request.
    let stage = StageThread::start(core.clone())?;
    Ok(ModelSlice { core, stage })
}

fn load_error(fallback: String) -> SliceError {
    let reason = super::take_last_error();
    SliceError::Load(if reason.is_empty() { fallback } else { reason })
}

/// The role a range plays in the model.
fn role_of(start: u32, end: u32, n_layer_all: u32) -> StageRole {
    let is_first = start == 0;
    let is_last = end == n_layer_all;
    match (is_first, is_last) {
        (true, true) => StageRole::Whole,
        (true, false) => StageRole::Head,
        (false, true) => StageRole::Tail,
        (false, false) => StageRole::Middle,
    }
}

/// A stage: a llama context over the slice's layers, holding this stage's KV
/// cache. The head forwards tokens, a middle forwards hidden states to hidden
/// states, the tail forwards hidden states to logits.
pub struct StageSession<'s> {
    slice: &'s SliceModel,
    /// Freed in `Drop`, after the context, so llama.cpp cannot call back into
    /// it. `None` on a tail stage, which captures nothing.
    capture: Option<*mut TensorCapture>,
    ctx: ManuallyDrop<LlamaContext<'s>>,
    /// Batch index of the row whose logits the last tail forward left in the
    /// context, for `get_logits_ith`.
    last_output_row: i32,
}

impl Drop for StageSession<'_> {
    fn drop(&mut self) {
        // SAFETY: the context goes first, so nothing can call back into the
        // capture; `capture` came from `Box::into_raw` and is freed once.
        unsafe {
            ManuallyDrop::drop(&mut self.ctx);
            if let Some(capture) = self.capture {
                drop(Box::from_raw(capture));
            }
        }
    }
}

impl<'s> StageSession<'s> {
    fn new(slice: &'s SliceModel, n_ctx: u32, lanes: u32) -> Result<Self, SliceError> {
        let is_tail = matches!(slice.info.role, StageRole::Tail | StageRole::Whole);
        // The tensor to capture is this slice's last layer, which the fork
        // renumbers to `n_layer() - 1`.
        let last_layer = slice.model.n_layer() as usize - 1;
        let capture = if is_tail {
            None
        } else {
            Some(Box::into_raw(Box::new(TensorCapture::for_layers(&[
                last_layer,
            ]))))
        };

        let params = slice.context.apply(
            LlamaContextParams::default()
                .with_n_ctx(NonZeroU32::new(n_ctx))
                .with_n_batch(N_BATCH)
                .with_n_ubatch(N_BATCH),
        );
        let params = if lanes > 1 {
            params.with_n_seq_max(lanes).with_kv_unified(true)
        } else {
            params
        };
        let params = match capture {
            // SAFETY: `capture` is a heap allocation that stays put and
            // outlives the context (see `Drop`), read only between forwards.
            Some(capture) => unsafe { params.with_tensor_capture(&mut *capture) },
            None => params,
        };

        super::take_last_error();
        let ctx = match slice.model.new_context(backend(), params) {
            Ok(ctx) => ctx,
            Err(e) => {
                // SAFETY: no context holds it.
                if let Some(capture) = capture {
                    drop(unsafe { Box::from_raw(capture) });
                }
                return Err(load_error(format!(
                    "could not create a llama.cpp context: {e}"
                )));
            }
        };
        Ok(Self {
            slice,
            capture,
            ctx: ManuallyDrop::new(ctx),
            last_output_row: 0,
        })
    }

    pub fn info(&self) -> &SliceInfo {
        &self.slice.info
    }

    /// Forget the request this stage ran: an empty KV cache, so the next one
    /// starts from position 0 with no stale cells.
    fn reset(&mut self) {
        self.ctx.clear_kv_cache();
        self.clear_capture();
        self.last_output_row = 0;
    }

    /// A tail stage's context, so the shared generation loop can sample and
    /// read logprobs from it exactly as it does from a whole model.
    pub(super) fn ctx(&self) -> &LlamaContext<'s> {
        &self.ctx
    }

    /// Batch index of the row whose logits the last tail forward produced.
    pub(super) fn last_output_row(&self) -> i32 {
        self.last_output_row
    }

    fn is_head(&self) -> bool {
        matches!(self.slice.info.role, StageRole::Head | StageRole::Whole)
    }

    fn is_tail(&self) -> bool {
        matches!(self.slice.info.role, StageRole::Tail | StageRole::Whole)
    }

    fn row_width(&self) -> usize {
        self.slice.info.row_width as usize
    }

    fn check_len(n: usize) -> Result<(), SliceError> {
        if n == 0 || n > N_BATCH as usize {
            return Err(SliceError::Forward(format!(
                "a forward takes 1..={N_BATCH} tokens, got {n}"
            )));
        }
        Ok(())
    }

    /// Head only: `tokens` at positions `pos..`. Returns this stage's hidden
    /// states, or (for a whole-model slice) logits for the last token.
    pub fn forward_tokens(
        &mut self,
        tokens: &[LlamaToken],
        pos: u32,
    ) -> Result<StageOutput, SliceError> {
        self.forward_tokens_on(tokens, &LaneRow::one_request(pos, tokens.len()))
    }

    /// Head only: `tokens[i]` at `rows[i]`, rows of several requests in one
    /// batch. A tail (whole slice) gives logits for each row marked `last`.
    pub fn forward_tokens_on(
        &mut self,
        tokens: &[LlamaToken],
        rows: &[LaneRow],
    ) -> Result<StageOutput, SliceError> {
        if !self.is_head() {
            return Err(SliceError::Forward("only a head stage takes tokens".into()));
        }
        Self::check_rows(tokens.len(), rows)?;
        let mut batch = LlamaBatch::new(tokens.len(), self.lanes());
        for (&token, row) in tokens.iter().zip(rows) {
            batch
                .add(token, row.pos as i32, &[row.lane as i32], self.outputs(row))
                .map_err(|e| SliceError::Forward(format!("could not batch a token: {e}")))?;
        }
        self.clear_capture();
        self.ctx
            .decode(&mut batch)
            .map_err(|e| SliceError::Forward(format!("decode failed: {e}")))?;
        self.output(tokens.len(), last_row_of(rows))
    }

    /// Middle/tail: the previous stage's hidden states at positions `pos..`.
    /// A middle returns its hidden states; the tail returns logits.
    pub fn forward_hidden(&mut self, hidden: &Hidden, pos: u32) -> Result<StageOutput, SliceError> {
        let rows = LaneRow::one_request(pos, hidden.n_tokens as usize);
        self.forward_hidden_on(hidden, &rows)
    }

    /// Middle/tail: row `i` of `hidden` at `rows[i]`, rows of several
    /// requests in one batch. A tail gives logits for each row marked `last`.
    pub fn forward_hidden_on(
        &mut self,
        hidden: &Hidden,
        rows: &[LaneRow],
    ) -> Result<StageOutput, SliceError> {
        if self.is_head() {
            return Err(SliceError::Forward(
                "a head stage takes tokens, not hidden states".into(),
            ));
        }
        let n_tokens = hidden.n_tokens as usize;
        Self::check_rows(n_tokens, rows)?;
        let row_width = self.row_width();
        if hidden.data.len() != n_tokens * row_width {
            return Err(SliceError::Forward(format!(
                "hidden state has {} values, expected {n_tokens} × {row_width}",
                hidden.data.len()
            )));
        }
        let mut batch =
            LlamaBatchExt::new(&self.ctx).map_err(|e| SliceError::Forward(e.to_string()))?;
        // Some models take several positions per embedding (time, height, width
        // and one unused): text has the same one on the first three.
        let n_pos = batch.n_pos_per_embd();
        for (values, row) in hidden.data.chunks_exact(row_width).zip(rows) {
            let p = row.pos as i32;
            let positions = [p, p, p, 0];
            let entry = batch
                .add_embedding(EmbeddingRows::row(values), row.lane as i32)
                .map_err(|e| SliceError::Forward(format!("could not batch a hidden state: {e}")))?;
            batch
                .set_positions(entry, &positions[..n_pos])
                .map_err(|e| SliceError::Forward(e.to_string()))?;
            if self.outputs(row) {
                batch
                    .set_output(entry, true)
                    .map_err(|e| SliceError::Forward(e.to_string()))?;
            }
        }
        self.clear_capture();
        self.ctx
            .process(&mut batch, LlamaProcessType::Decode)
            .map_err(|e| SliceError::Forward(format!("process failed: {e}")))?;
        self.output(n_tokens, last_row_of(rows))
    }

    /// A tail's logits for batch row `row` of its last forward, which must be
    /// marked `last`; read in place.
    pub fn logits_of_row(&self, row: usize) -> &[f32] {
        self.ctx.get_logits_ith(row as i32)
    }

    fn lanes(&self) -> i32 {
        self.ctx.n_seq_max() as i32
    }

    /// Whether `row` produces an output: every row of a head or middle (its
    /// hidden state goes on), only a request's last row of a tail.
    fn outputs(&self, row: &LaneRow) -> bool {
        !self.is_tail() || row.last
    }

    fn check_rows(n: usize, rows: &[LaneRow]) -> Result<(), SliceError> {
        Self::check_len(n)?;
        if rows.len() != n {
            return Err(SliceError::Forward(format!(
                "{n} rows of input but {} positions",
                rows.len()
            )));
        }
        Ok(())
    }

    /// Head only: render the chat template and tokenize the request against
    /// this slice's own model (§8.2 `prepare`). A distributed head needs no
    /// whole model — the tokenizer and template are header metadata every slice
    /// carries. Returns the prompt tokens and their count for the tail's usage.
    pub fn prepare(
        &self,
        turns: &[ChatTurn],
        options: &GenerationOptions,
    ) -> Result<PreparedPrompt, SliceError> {
        if !self.is_head() {
            return Err(SliceError::Forward(
                "only a head stage renders and tokenizes the prompt".into(),
            ));
        }
        let model = &self.slice.model;
        let templates =
            self.slice.templates.as_ref().ok_or_else(|| {
                SliceError::Forward("this slice has no usable chat template".into())
            })?;
        let inputs = ChatInputs::from_request(turns, options).map_err(SliceError::Forward)?;
        let params = inputs.apply_params(model.add_bos_token(), model.add_eos_token());
        let applied = templates
            .apply(&params)
            .map_err(|e| SliceError::Forward(format!("the chat template could not render: {e}")))?;
        let add_bos = if model.add_bos_token() {
            AddBos::Always
        } else {
            AddBos::Never
        };
        let tokens = applied
            .tokenize_prompt(model, add_bos)
            .map_err(|e| SliceError::Forward(format!("could not tokenize the prompt: {e}")))?;
        Ok(PreparedPrompt {
            tokens: tokens.into_iter().map(|t| t.0 as u32).collect(),
        })
    }

    /// The tail's logits for the last row of its last forward, read in place.
    pub fn last_logits(&self) -> &[f32] {
        self.ctx.get_logits_ith(self.last_output_row)
    }

    /// Tail only: sample one token from the logits the last forward produced,
    /// using the shared sampler chain (§8.2 `sample`). This is the one sampling
    /// primitive both the in-process split and a distributed tail call, so the
    /// token stream is identical. Read logprobs straight from `ctx()` after.
    pub fn sample(&mut self, sampler: &LlamaSampler) -> Result<SampledToken, SliceError> {
        if !self.is_tail() {
            return Err(SliceError::Forward("only a tail stage samples".into()));
        }
        let token = sampler
            .try_sample(&self.ctx, self.last_output_row)
            .map_err(|e| SliceError::Forward(format!("sampling failed: {e}")))?;
        Ok(SampledToken {
            token: token.0 as u32,
        })
    }

    fn clear_capture(&mut self) {
        if let Some(capture) = self.capture {
            // SAFETY: no forward is running, so llama.cpp is not writing to it.
            unsafe { (*capture).clear() }
        }
    }

    /// The tail's logits for `last_row`, or this stage's last-layer hidden
    /// states. Records `last_row` for `last_output_row` so the shared loop can
    /// read the same logits straight from the context.
    fn output(&mut self, n_tokens: usize, last_row: i32) -> Result<StageOutput, SliceError> {
        if self.is_tail() {
            // The logits stay in the context: the shared loop reads them
            // there (`last_output_row`), so nothing is copied out.
            self.last_output_row = last_row;
            return Ok(StageOutput::Logits);
        }

        let layer = self.slice.model.n_layer() as usize - 1;
        // SAFETY: the forward has finished, so llama.cpp is not writing to it.
        let capture = unsafe { &*self.capture.unwrap() };
        let t = capture
            .get_layer(layer)
            .ok_or_else(|| SliceError::Forward(format!("l_out-{layer} was not captured")))?;
        if t.n_tokens() != n_tokens || t.n_embd() != self.row_width() {
            return Err(SliceError::Forward(format!(
                "l_out-{layer} is {} × {}, expected {n_tokens} × {}",
                t.n_tokens(),
                t.n_embd(),
                self.row_width()
            )));
        }
        Ok(StageOutput::Hidden(Hidden {
            n_tokens: n_tokens as u32,
            n_embd: self.row_width() as u32,
            dtype: HiddenDtype::F32,
            data: t.data.clone(),
        }))
    }
}

/// Run a request through a chain of slices as a distributed pool, driving it
/// purely through the public per-stage entry points: the head renders and
/// tokenizes (`StageSession::prepare`), each stage forwards, and the tail
/// samples (`StageSession::sample`) and streams `GeneratedText` through the
/// same assembly as whole-model generation (§8.2 `TailDriver`). This is the
/// engine entry a pooled request uses; the backend relay (task 013) and the
/// client routing (task 012) drive it. `slices` must be a head (or a whole
/// slice alone), zero or more middles, then a tail.
///
/// Unlike `Model::generate_split_streaming`, this needs no whole model: the
/// head's own slice tokenizes and the tail's own slice provides the vocabulary.
/// Decoding runs on a blocking thread (the llama.cpp contexts are not `Send`),
/// so `slices` is moved in and the sessions are opened there.
pub async fn generate_pooled_streaming<F>(
    slices: Vec<ModelSlice>,
    turns: &[ChatTurn],
    options: &GenerationOptions,
    n_ctx: u32,
    cancel: &tokio_util::sync::CancellationToken,
    mut callback: F,
) -> Result<crate::types::GenerationOutcome, GenerationError>
where
    F: FnMut(crate::types::TokenUpdate) -> Result<(), String>,
{
    if slices.is_empty() {
        return Err("a pool needs at least one slice".into());
    }
    if turns.is_empty() {
        return Err(GenerationError::invalid_request(
            "No messages in chat request",
        ));
    }

    // Everything that can reject the request does so here, before a token: the
    // tail's own slice renders (for its parse/grammar state) and provides the
    // vocabulary the decode loop needs.
    let inputs =
        ChatInputs::from_request(turns, options).map_err(GenerationError::invalid_request)?;
    let turns = turns.to_vec();
    let options = options.clone();
    let cancel = cancel.clone();

    let (tx, mut rx) = tokio::sync::mpsc::channel(64);
    let task = tokio::task::spawn_blocking(move || -> Result<_, GenerationError> {
        let n_ctx = n_ctx.min(slices[0].n_ctx());
        let mut stages = Vec::with_capacity(slices.len());
        for slice in &slices {
            stages.push(slice.open(n_ctx).map_err(|e| e.to_string())?);
        }
        // The head renders and tokenizes from its own slice — no whole model.
        let prompt = stages[0]
            .prepare(&turns, &options)
            .map_err(|e| e.to_string())?
            .as_tokens();

        let tail = slices.last().unwrap();
        let params =
            inputs.apply_params(tail.model().add_bos_token(), tail.model().add_eos_token());
        let applied = tail
            .templates()
            .ok_or_else(|| "the tail slice has no usable chat template".to_string())?
            .apply(&params)
            .map_err(|e| format!("the chat template could not render this request: {e}"))?;

        super::generate::run_stages(
            tail.model(),
            stages,
            &inputs,
            applied,
            &options,
            prompt,
            n_ctx,
            &cancel,
            &tx,
        )
    });

    while let Some(update) = rx.recv().await {
        if let Err(error) = callback(update) {
            drop(rx);
            let _ = task.await;
            return Err(error.into());
        }
    }
    task.await
        .map_err(|e| format!("Pooled generation panicked: {e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_of_classifies_each_position() {
        assert_eq!(role_of(0, 8, 8), StageRole::Whole);
        assert_eq!(role_of(0, 4, 8), StageRole::Head);
        assert_eq!(role_of(4, 8, 8), StageRole::Tail);
        assert_eq!(role_of(2, 6, 8), StageRole::Middle);
    }

    /// A GGUF whose header names an arch outside the allowlist is refused with
    /// `NotSplittable` naming it, from the header alone, before llama.cpp loads
    /// anything (§8.1). The file holds a header and one dummy tensor only.
    #[tokio::test]
    async fn a_non_splittable_arch_is_refused_at_load() {
        use crate::partial::gguf::{build_header_image, pack_offsets, TensorInfo, Value};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("not-splittable.gguf");
        let kv = vec![
            (
                "general.architecture".to_string(),
                Value::String("bert".into()),
            ),
            ("bert.block_count".to_string(), Value::U32(8)),
        ];
        let tensor = TensorInfo {
            name: "token_embd.weight".to_string(),
            dims: vec![32],
            ggml_type: 0,
            offset: 0,
            n_bytes: 32,
        };
        let (kept, data_len) = pack_offsets(&[tensor], 32);
        let mut image = build_header_image(&kv, &kept, 32);
        image.resize(image.len() + data_len as usize, 0);
        std::fs::write(&path, image).unwrap();

        let result = ModelSlice::load(
            &path,
            LayerRange { start: 0, end: 4 },
            LoadOptions::default(),
        )
        .await;

        match result {
            Err(SliceError::NotSplittable(arch)) => assert_eq!(arch, "bert"),
            Err(other) => panic!("expected NotSplittable, got {other}"),
            Ok(_) => panic!("a non-splittable arch was loaded"),
        }
    }

    /// The large Gemma 4 models set both keys to 0 or leave them out.
    #[test]
    fn some_models_of_a_splittable_arch_are_not() {
        use crate::partial::gguf::{Header, Value};
        for (arch, key, value, expected) in [
            ("gemma4", "gemma4.embedding_length_per_layer_input", 0, true),
            (
                "gemma4",
                "gemma4.embedding_length_per_layer_input",
                256,
                false,
            ),
            ("gemma4", "gemma4.attention.shared_kv_layers", 20, false),
            ("command-r", "command-r.block_count", 40, true),
            ("command-r", "command-r.block_count", 64, false),
            ("qwen3", "prism.hadamard.version", 1, false),
        ] {
            let header = Header {
                kv: vec![
                    (
                        "general.architecture".to_string(),
                        Value::String(arch.into()),
                    ),
                    (key.to_string(), Value::U32(value)),
                ],
                tensors: Vec::new(),
                data_offset: 0,
                alignment: 32,
            };
            assert_eq!(is_splittable(&header), expected, "{key} = {value}");
        }
    }

    #[test]
    fn the_splittable_list_holds_the_suite_archs() {
        for arch in ["llama", "qwen3", "gemma3", "lfm2"] {
            assert!(SPLITTABLE_ARCHS.contains(&arch), "{arch} is not splittable");
        }
    }

    /// The allowlist must not drift from the shared fixture, which is committed
    /// byte-identical into the backend too. The backend's own drift test guards its
    /// copy against the same fixture, so together they pin both sides (§8.1).
    #[test]
    fn splittable_archs_match_the_shared_fixture() {
        let fixture = include_str!("../../../fixtures/splittable_archs.json");
        let parsed: serde_json::Value = serde_json::from_str(fixture).unwrap();
        let fixture_archs: std::collections::BTreeSet<String> = parsed["archs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let ours: std::collections::BTreeSet<String> =
            SPLITTABLE_ARCHS.iter().map(|s| s.to_string()).collect();
        assert_eq!(
            ours, fixture_archs,
            "SPLITTABLE_ARCHS has drifted from fixtures/splittable_archs.json; \
             edit the fixture and both repos' copies together"
        );
    }
}
