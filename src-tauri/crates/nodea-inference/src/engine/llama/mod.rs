//! The llama.cpp engine, through `llama-cpp-4`.

mod chat;
mod checkpoints;
mod context;
mod context_fit;
mod decoder;
mod distributed;
mod embed;
mod generate;
mod lanes;
mod logits_source;
mod logprobs;
mod reasoning_closed;
mod sampling;
pub mod slice;
mod speculate;
mod stop;
mod tool_deltas;
mod utf8;

use crate::types::{
    ChatTurn, GenerationError, GenerationOptions, GenerationOutcome, LoadOptions, ModelInfo,
    RenderedPrompt, TokenUpdate,
};
use chat::ChatInputs;
pub use embed::{estimate_embedding_memory_mb, model_kind, EmbeddingModel};
use llama_cpp_4::chat::{ChatParams, ChatTemplates};
use llama_cpp_4::llama_backend::LlamaBackend;
use llama_cpp_4::model::params::LlamaModelParams;
use llama_cpp_4::model::{AddBos, LlamaModel};
use std::ffi::{c_char, c_void, CStr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tokio_util::sync::CancellationToken;

/// The engine's switch for its per-sequence attention over a shared pool.
const KV_ROWS_DISABLE: &str = "LLAMA_KV_ROWS_DISABLE";

/// llama.cpp must be initialised exactly once per process, test binaries
/// included.
fn backend() -> &'static LlamaBackend {
    static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();
    BACKEND.get_or_init(|| {
        // Lanes share one KV pool. The engine's attention over each
        // sequence's own rows of a shared pool decodes a request running alone
        // about 8% slower than attending to the pool's used cells with a mask
        // (measured with 4 lanes on Metal), and a fast first token matters more
        // than the 5% it gains with several long requests at once. The engine
        // reads this when it creates a context; it is set once, here, before
        // any context exists, unless the environment already sets it.
        if std::env::var_os(KV_ROWS_DISABLE).is_none() {
            std::env::set_var(KV_ROWS_DISABLE, "1");
        }
        install_log_callback();
        LlamaBackend::init().expect("llama.cpp backend was initialised outside nodea-inference")
    })
}

/// llama.cpp's most recent error-level log lines. It reports *why* a load
/// failed only in its log (the Rust error is a bare null result), and that
/// reason - an unknown architecture, out of memory - is what the backend
/// needs in `ModelLoadStatus.error`.
static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

fn install_log_callback() {
    const ERROR: u32 = 4; // GGML_LOG_LEVEL_ERROR
    const WARN: u32 = 3;
    const CONT: u32 = 5;
    static VERBOSE: OnceLock<bool> = OnceLock::new();
    static LAST_LEVEL: Mutex<u32> = Mutex::new(0);

    // The level's integer type is the C enum's, which differs by platform.
    #[allow(clippy::unnecessary_cast)]
    unsafe extern "C" fn log(
        level: llama_cpp_sys_4::ggml_log_level,
        text: *const c_char,
        _: *mut c_void,
    ) {
        let level = level as u32;
        if text.is_null() {
            return;
        }
        // SAFETY: llama.cpp passes a NUL-terminated string valid for the call.
        let text = unsafe { CStr::from_ptr(text) }.to_string_lossy();
        let mut last = LAST_LEVEL.lock().unwrap_or_else(|e| e.into_inner());
        let level = if level == CONT { *last } else { level };
        *last = level;
        if level == ERROR {
            let mut error = LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner());
            error.push_str(&text);
        }
        // Loading a model logs every tensor; only warnings and errors by
        // default, everything with NODEA_LLAMA_LOG=1.
        if level >= WARN || *VERBOSE.get_or_init(|| std::env::var_os("NODEA_LLAMA_LOG").is_some()) {
            eprint!("{text}");
        }
    }

    // SAFETY: `log` is a plain function that lives for the whole process and
    // touches only statics; no user data pointer is passed.
    unsafe {
        llama_cpp_sys_4::llama_log_set(Some(log), std::ptr::null_mut());
    }
}

fn take_last_error() -> String {
    let mut error = LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner());
    std::mem::take(&mut *error).trim().to_string()
}

/// A loaded model, its chat templates and the context size it runs with.
pub struct Model {
    // Declared first so it drops first: the context goes before the model.
    decoder: decoder::Decoder,
    inner: Arc<Inner>,
}

pub(super) struct Inner {
    model: LlamaModel,
    templates: ChatTemplates,
    /// The context the decoder holds now. It changes only on the decoder
    /// thread, between requests (`Model::resize_context`).
    n_ctx: AtomicU32,
    /// The context the model loaded with: a resize never grows past it.
    loaded_n_ctx: u32,
    /// The smallest context a resize may shrink to.
    min_ctx: u32,
    context: context::ContextSettings,
    info: ModelInfo,
    /// llama.cpp's projection of what this load takes at its current
    /// context, in MB; 0 when it could not project.
    memory_mb: AtomicU32,
    path: PathBuf,
    n_gpu_layers: u32,
    /// Prompt tokens run through the model since it loaded; tokens a prompt
    /// reused from the cache are not counted.
    prefilled: AtomicU64,
    /// The lanes the load asked for; None: one per `LANE_CONTEXT` tokens.
    asked_lanes: Option<u32>,
    /// Requests the context runs at once now; it follows a resize.
    lanes: AtomicU32,
    /// Requests running and waiting for a lane, as the decoder last saw them.
    running: AtomicU32,
    queued: AtomicU32,
    /// Whether replies draft tokens to check several per step (on by
    /// default; `Model::set_speculation`).
    speculate: AtomicBool,
    /// Draft tokens proposed and kept since the model loaded.
    drafted: AtomicU64,
    accepted: AtomicU64,
    /// Moves on `Model::forget_cached_prompts`: a lane's cache filled under
    /// an earlier value is never reused.
    cache_epoch: AtomicU64,
}

impl Model {
    pub async fn load(path: &Path, options: LoadOptions) -> Result<Model, String> {
        // llama-cpp-4 debug-asserts the file exists; fail as an Err instead.
        if !path.exists() {
            return Err(format!("Model file not found: {:?}", path));
        }
        let path = path.to_path_buf();
        tokio::task::spawn_blocking(move || load_blocking(&path, options))
            .await
            .map_err(|e| format!("Model load panicked: {e}"))?
    }

    pub fn info(&self) -> ModelInfo {
        ModelInfo {
            n_ctx: Some(self.inner.n_ctx()),
            lanes: Some(self.inner.lanes()),
            ..self.inner.info.clone()
        }
    }

    /// The context window the model runs with now.
    pub fn n_ctx(&self) -> u32 {
        self.inner.n_ctx()
    }

    /// Prompt tokens this model has run since it loaded. A prompt's start
    /// that the cache already held is not run, so it does not count.
    pub fn prefilled_tokens(&self) -> u64 {
        self.inner.prefilled.load(Ordering::Relaxed)
    }

    /// Drop every cached conversation and checkpoint: a request made after
    /// this reads its whole prompt. One made before finishes, and nothing it
    /// leaves is reused.
    pub fn forget_cached_prompts(&self) {
        self.inner.cache_epoch.fetch_add(1, Ordering::SeqCst);
    }

    /// Turn drafting on or off for the steps that follow. On by default; a
    /// model whose cache cannot be cut back never drafts.
    pub fn set_speculation(&self, on: bool) {
        self.inner.speculate.store(on, Ordering::Relaxed);
    }

    /// Draft tokens proposed, and of those the ones kept, since the model
    /// loaded.
    pub fn draft_tokens(&self) -> (u64, u64) {
        (
            self.inner.drafted.load(Ordering::Relaxed),
            self.inner.accepted.load(Ordering::Relaxed),
        )
    }

    /// Requests this model runs at once.
    pub fn lanes(&self) -> u32 {
        self.inner.lanes()
    }

    /// Whether a request now would wait: every lane is running, or others
    /// already wait.
    pub fn busy(&self) -> bool {
        self.inner.queued.load(Ordering::Relaxed) > 0
            || self.inner.running.load(Ordering::Relaxed) >= self.inner.lanes()
    }

    /// The memory this load takes - weights, KV cache and compute buffers at
    /// the context it loaded with - in MB, as llama.cpp projects it. None
    /// when it could not project.
    pub fn memory_mb(&self) -> Option<u32> {
        Some(self.inner.memory_mb.load(Ordering::Relaxed)).filter(|&mb| mb > 0)
    }

    /// Rebuild the context at the largest size whose weights, KV cache and
    /// compute buffers fit `budget_mb`, never above the context the model
    /// loaded with nor below its floor. Only the context is rebuilt: the
    /// weights stay loaded. It runs on the decoder thread, after the request
    /// in progress, so the caller must not start a generation it plans with
    /// the old size in the meantime (the node holds the model's lock).
    /// Returns the new context size.
    pub async fn resize_context(&self, budget_mb: u32) -> Result<u32, String> {
        let inner = self.inner.clone();
        let target = tokio::task::spawn_blocking(move || {
            context_fit::resize_target(
                &inner.path,
                inner.n_gpu_layers,
                budget_mb,
                inner.min_ctx,
                inner.loaded_n_ctx,
                &inner.context,
            )
        })
        .await
        .map_err(|e| format!("The context estimate panicked: {e}"))?;
        let previous = self.inner.n_ctx();
        // No projection: stay where the model is rather than guess.
        let Some(target) = target.filter(|&n| n != previous) else {
            return Ok(previous);
        };
        let started = std::time::Instant::now();
        self.decoder.resize(target).await?;
        let rebuilt = started.elapsed();
        let inner = self.inner.clone();
        let memory = tokio::task::spawn_blocking(move || {
            context_fit::projected_mb(&inner.path, inner.n_gpu_layers, target, &inner.context)
        })
        .await
        .map_err(|e| format!("The memory projection panicked: {e}"))?;
        self.inner
            .memory_mb
            .store(memory.unwrap_or(0), Ordering::Relaxed);
        eprintln!("Context resized from {previous} to {target} tokens in {rebuilt:?}");
        Ok(target)
    }

    /// The prompt, grammar and chat format a request renders to.
    pub fn render_prompt(
        &self,
        turns: &[ChatTurn],
        options: &GenerationOptions,
    ) -> Result<RenderedPrompt, String> {
        let applied = self
            .inner
            .apply(&ChatInputs::from_request(turns, options)?)?;
        Ok(RenderedPrompt {
            prompt: applied.prompt.clone(),
            grammar: applied.grammar.clone(),
            grammar_lazy: applied.grammar_lazy,
            chat_format: applied.format_name().unwrap_or_default(),
        })
    }

    /// Token ids for `text`, with no BOS and no special-token parsing.
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        self.inner
            .model
            .str_to_token(text, AddBos::Never)
            .map(|tokens| tokens.into_iter().map(|t| t.0 as u32).collect())
            .map_err(|e| format!("Could not tokenize: {e}"))
    }

    /// Generate a response, streaming each `TokenUpdate` to `callback`.
    ///
    /// Decoding runs on a blocking thread (the llama.cpp context is not
    /// `Send`), and updates come back over a channel. If `callback` fails -
    /// the gRPC stream closed - the channel closes and decoding stops at its
    /// next token.
    pub async fn generate_streaming<F>(
        &self,
        turns: &[ChatTurn],
        options: &GenerationOptions,
        cancel: &CancellationToken,
        mut callback: F,
    ) -> Result<GenerationOutcome, GenerationError>
    where
        F: FnMut(TokenUpdate) -> Result<(), String>,
    {
        if turns.is_empty() {
            return Err(GenerationError::invalid_request(
                "No messages in chat request",
            ));
        }

        // Everything that can reject the request does so here, before a
        // single token is generated. A request the chat layer cannot accept
        // (tool_choice naming a tool that is not there, an unknown
        // reasoning_effort) is the request's fault, not the node's.
        let inputs =
            ChatInputs::from_request(turns, options).map_err(GenerationError::invalid_request)?;
        let applied = self.inner.apply(&inputs)?;
        let plan = generate::Plan::new(&self.inner, &inputs, applied, options)?;

        eprintln!(
            "Generating streaming response for {} message(s)",
            turns.len()
        );

        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let (reply, task) = tokio::sync::oneshot::channel();
        self.decoder.generate(lanes::Request {
            plan,
            cancel: cancel.clone(),
            tx,
            reply,
            queued: std::time::Instant::now(),
            epoch: self.inner.cache_epoch.load(Ordering::SeqCst),
        })?;

        while let Some(update) = rx.recv().await {
            if let Err(error) = callback(update) {
                drop(rx);
                let _ = task.await;
                return Err(error.into());
            }
        }
        task.await.map_err(|_| "Generation panicked".to_string())?
    }

    /// Generate a response by running `slices` as a stage chain in process,
    /// streaming each `TokenUpdate` to `callback`. The plan — prompt, template,
    /// sampler chain, grammar, stop, logprobs — is this (whole) model's, and
    /// the shared decode loop runs it, so a correct split is token-exact with
    /// `generate_streaming` (§8.2). The in-process reference for a pool.
    ///
    /// `self` must be the whole model the slices were cut from; it provides the
    /// template, tokenizer and vocabulary every slice shares.
    pub async fn generate_split_streaming<F>(
        &self,
        slices: Vec<slice::ModelSlice>,
        turns: &[ChatTurn],
        options: &GenerationOptions,
        cancel: &CancellationToken,
        mut callback: F,
    ) -> Result<GenerationOutcome, GenerationError>
    where
        F: FnMut(TokenUpdate) -> Result<(), String>,
    {
        if turns.is_empty() {
            return Err(GenerationError::invalid_request(
                "No messages in chat request",
            ));
        }

        let inputs =
            ChatInputs::from_request(turns, options).map_err(GenerationError::invalid_request)?;
        let applied = self.inner.apply(&inputs)?;
        let plan = generate::Plan::new(&self.inner, &inputs, applied, options)?;
        let n_ctx = self.inner.n_ctx();

        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let inner = self.inner.clone();
        let cancel = cancel.clone();
        let task = tokio::task::spawn_blocking(move || {
            generate::run_split(&inner.model, &slices, n_ctx, &plan, &cancel, &tx)
        });

        while let Some(update) = rx.recv().await {
            if let Err(error) = callback(update) {
                drop(rx);
                let _ = task.await;
                return Err(error.into());
            }
        }
        task.await
            .map_err(|e| format!("Generation panicked: {e}"))?
            .map_err(GenerationError::from)
    }
}

impl Inner {
    fn n_ctx(&self) -> u32 {
        self.n_ctx.load(Ordering::Relaxed)
    }

    /// Requests the context runs at once.
    fn lanes(&self) -> u32 {
        self.lanes.load(Ordering::Relaxed).max(1)
    }

    /// The lanes a context of `n_ctx` tokens gets.
    fn lanes_for(&self, n_ctx: u32) -> u32 {
        self.asked_lanes
            .unwrap_or_else(|| lanes::lane_count(n_ctx))
            .clamp(1, lanes::MAX_LANES)
    }

    fn set_n_ctx(&self, n_ctx: u32) {
        self.lanes.store(self.lanes_for(n_ctx), Ordering::Relaxed);
        self.n_ctx.store(n_ctx, Ordering::Relaxed);
    }

    fn apply(&self, inputs: &ChatInputs) -> Result<ChatParams, String> {
        self.render(inputs, true)
    }

    /// `apply` without the marker that starts the reply.
    fn apply_history(&self, inputs: &ChatInputs) -> Result<ChatParams, String> {
        self.render(inputs, false)
    }

    fn render(&self, inputs: &ChatInputs, reply_marker: bool) -> Result<ChatParams, String> {
        let params = inputs
            .apply_params(self.model.add_bos_token(), self.model.add_eos_token())
            .with_add_generation_prompt(reply_marker);
        self.templates
            .apply(&params)
            .map_err(|e| format!("The chat template could not render this request: {e}"))
    }
}

/// What the model at `path` would take loaded with `options` at its smallest
/// context (`options.n_ctx.floor()`): weights, KV cache and compute buffers,
/// in MB, as llama.cpp projects it. Allocates nothing. None when it cannot
/// project, e.g. the file is not a GGUF.
pub fn estimate_memory_mb(path: &Path, options: LoadOptions) -> Option<u32> {
    if !path.exists() {
        return None;
    }
    backend();
    let settings = context::ContextSettings::for_estimate(&options);
    context_fit::projected_mb(path, options.n_gpu_layers, options.n_ctx.floor(), &settings)
}

fn load_blocking(path: &Path, options: LoadOptions) -> Result<Model, String> {
    eprintln!("Loading GGUF model from: {:?}", path);
    let backend = backend();
    take_last_error();

    let params = LlamaModelParams::default().with_n_gpu_layers(options.n_gpu_layers);
    let model = LlamaModel::load_from_file(backend, path, &params).map_err(|e| {
        let reason = take_last_error();
        if reason.is_empty() {
            format!("Failed to load model: {e}")
        } else {
            format!("Failed to load model: {reason}")
        }
    })?;

    let (settings, n_ctx) = context_fit::choose_kv_cache(
        context::ContextSettings::new(&model, &options),
        model.n_ctx_train(),
        |settings| {
            context_fit::resolve(
                backend,
                path,
                options.n_gpu_layers,
                options.n_ctx,
                model.n_ctx_train(),
                settings,
            )
        },
    );

    let memory_mb = context_fit::projected_mb(path, options.n_gpu_layers, n_ctx, &settings);

    let templates = ChatTemplates::from_model(&model, None)
        .map_err(|e| format!("Failed to load model: it has no usable chat template: {e}"))?;

    let mut inner = Inner {
        info: ModelInfo::default(),
        model,
        templates,
        n_ctx: AtomicU32::new(n_ctx),
        loaded_n_ctx: n_ctx,
        min_ctx: options.n_ctx.floor().min(n_ctx),
        context: settings,
        memory_mb: AtomicU32::new(memory_mb.unwrap_or(0)),
        path: path.to_path_buf(),
        n_gpu_layers: options.n_gpu_layers,
        prefilled: AtomicU64::new(0),
        cache_epoch: AtomicU64::new(0),
        asked_lanes: options.lanes,
        lanes: AtomicU32::new(0),
        running: AtomicU32::new(0),
        queued: AtomicU32::new(0),
        speculate: AtomicBool::new(true),
        drafted: AtomicU64::new(0),
        accepted: AtomicU64::new(0),
    };
    inner.lanes = AtomicU32::new(inner.lanes_for(n_ctx));
    inner.info = describe(&inner);
    let inner = Arc::new(inner);
    // The context is allocated here, not per request, so a load that cannot
    // hold it fails now rather than on the first request.
    let decoder =
        decoder::Decoder::start(inner.clone()).map_err(|e| format!("Failed to load model: {e}"))?;
    eprintln!("Model loaded successfully! {:?}", inner.info);
    Ok(Model { decoder, inner })
}

/// What the model can do, probed once at load.
fn describe(inner: &Inner) -> ModelInfo {
    let probe = |tools: bool| {
        let mut options = GenerationOptions::default();
        if tools {
            options.tools = Some(
                r#"[{"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{}}}}]"#
                    .to_string(),
            );
        }
        ChatInputs::from_request(&[ChatTurn::user("hi")], &options)
            .and_then(|inputs| inner.apply(&inputs))
    };
    let caps: serde_json::Value = inner
        .templates
        .caps_json()
        .ok()
        .and_then(|caps| serde_json::from_str(&caps).ok())
        .unwrap_or_default();
    let with_tools = probe(true);
    let plain = probe(false);

    ModelInfo {
        engine: "llama.cpp",
        architecture: inner.model.meta_val_str("general.architecture", 128).ok(),
        n_ctx: Some(inner.n_ctx()),
        lanes: Some(inner.lanes()),
        n_vocab: Some(inner.model.n_vocab() as u32),
        chat_format: with_tools
            .as_ref()
            .or(plain.as_ref())
            .ok()
            .and_then(|applied| applied.format_name().ok()),
        // The template must accept tools *and* llama.cpp must have a parser
        // for its output; a template it cannot parse fails `apply`.
        supports_tools: caps["supports_tool_calls"].as_bool().unwrap_or(false)
            && with_tools.is_ok(),
        supports_thinking: plain.map(|a| a.supports_thinking).unwrap_or(false)
            || inner.templates.supports_enable_thinking(),
        kind: crate::types::ModelKind::Chat,
        n_ctx_train: Some(inner.model.n_ctx_train()).filter(|&n| n > 0),
        n_embd_out: None,
        pooling: None,
        kv_cache: Some(inner.context.kv_cache().as_str()),
    }
}
