//! Fixtures for the proto contract suite.
//!
//! Every contract test goes through the real path the node uses:
//! `ChatCompletionRequest` -> `request::{chat_turns, generation_options}` ->
//! `Model::generate_streaming` -> `wire::generated_text`, and then checks the
//! `GeneratedText` messages the backend would receive against the wire
//! invariants in `assert_invariants`.
//!
//! A test whose model has not been fetched prints `SKIP` and passes, so plain
//! `cargo test` works anywhere. CI sets `NODEA_REQUIRE_TEST_MODELS=1`, which
//! turns a missing model into a failure.
#![allow(dead_code)]

use nodea_inference::proto::{ChatCompletionRequest, GeneratedText, HiddenDtype};
use nodea_inference::slice::{
    generate_tail_streaming, run_head, run_middle, LayerRange, ModelSlice, StageEmit, StageInput,
    StageLink,
};
use nodea_inference::{
    request, test_models, wire, ContextSize, GenerationError, GenerationOutcome, KvCacheType,
    LoadOptions, Model, RenderedPrompt,
};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// One runtime for the whole test binary. A model outlives any single test,
/// so it must not be tied to a per-test runtime that shuts down after it.
pub fn rt() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap()
    })
}

/// The options every fixture loads with: CPU only, and a context small enough
/// to be quick but big enough for the tool prompts.
pub const FIXTURE_LOAD: LoadOptions = LoadOptions {
    n_ctx: ContextSize::Fixed(FIXTURE_CTX),
    n_gpu_layers: 0,
    kv_cache: KvCacheType::F16,
    lanes: None,
};

/// The context FIXTURE_LOAD loads with, in tokens.
pub const FIXTURE_CTX: u32 = 4096;

fn require_models() -> bool {
    std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1")
}

fn test_name() -> String {
    std::thread::current()
        .name()
        .unwrap_or("<unnamed test>")
        .to_string()
}

/// The pinned file for `name`, or `None` (after printing SKIP) when it has not
/// been fetched and CI is not requiring it.
pub fn model_path(name: &str) -> Option<std::path::PathBuf> {
    let model = test_models::get(name).unwrap_or_else(|| panic!("unknown test model {name:?}"));
    let path = model.path();
    if path.exists() {
        return Some(path);
    }
    if require_models() {
        panic!(
            "test model {name} is missing at {}. Run:\n  cargo run -p nodea-inference --bin fetch-test-models -- --only {name}",
            path.display()
        );
    }
    eprintln!("SKIP {}: model {name} not fetched", test_name());
    None
}

static MODELS: OnceLock<Mutex<HashMap<String, Arc<Model>>>> = OnceLock::new();

/// The shared fixture for `name`, loaded once per test binary.
pub fn model(name: &str) -> Option<Arc<Model>> {
    let path = model_path(name)?;
    let mut models = MODELS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(model) = models.get(name) {
        return Some(model.clone());
    }
    let loaded = Arc::new(
        rt().block_on(Model::load(&path, FIXTURE_LOAD))
            .unwrap_or_else(|e| panic!("could not load test model {name}: {e}")),
    );
    free_models_at_exit();
    models.insert(name.to_string(), loaded.clone());
    Some(loaded)
}

/// `req` on a model that has served nothing before it. For replies compared
/// word for word: on a shared fixture, what an earlier request left in the
/// cache may change a close word (accepted).
pub fn run_fresh(name: &str, req: &ChatCompletionRequest) -> Option<Run> {
    let path = model_path(name)?;
    let model = rt().block_on(Model::load(&path, FIXTURE_LOAD)).unwrap();
    Some(run(&model, req))
}

/// A loaded model keeps its context's GPU memory, and exiting with it still
/// held fails llama.cpp's Metal teardown (`GGML_ASSERT([rsets->data count] ==
/// 0)`); the app unloads first (`release_for_exit`). Statics are never
/// dropped, so free the shared fixtures in an exit handler. Registered after
/// the first load, so it runs before ggml's own static destructors.
fn free_models_at_exit() {
    extern "C" {
        fn atexit(callback: extern "C" fn()) -> i32;
    }
    extern "C" fn free_models() {
        if let Some(models) = MODELS.get() {
            models.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }
    static REGISTERED: std::sync::Once = std::sync::Once::new();
    // SAFETY: registers a plain function that touches only a static.
    REGISTERED.call_once(|| unsafe {
        atexit(free_models);
    });
}

/// Generations run one at a time, so CPU contention between parallel tests
/// cannot make the timing-sensitive ones flaky.
pub fn generation_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A request from JSON with proto field names (see `request::from_json`).
pub fn req(json: &str) -> ChatCompletionRequest {
    request::from_json(json).unwrap_or_else(|e| panic!("{e}\n{json}"))
}

/// What one request put on the wire.
#[derive(Debug)]
pub struct Run {
    /// Every `GeneratedText` the backend would have received, in order. A
    /// failure is the terminal error message grpc_client sends.
    pub messages: Vec<GeneratedText>,
    pub outcome: Result<GenerationOutcome, GenerationError>,
    pub elapsed: Duration,
}

impl Run {
    /// The concatenated text of one choice.
    pub fn text(&self, choice: u32) -> String {
        self.messages
            .iter()
            .filter(|m| m.choice_index == Some(choice))
            .map(|m| m.text.as_str())
            .collect()
    }

    /// The concatenated reasoning of one choice.
    pub fn reasoning(&self, choice: u32) -> String {
        self.messages
            .iter()
            .filter(|m| m.choice_index == Some(choice))
            .filter_map(|m| m.reasoning.as_deref())
            .collect()
    }

    /// This choice's tool call deltas, in order, and how many messages
    /// carried them.
    pub fn tool_call_deltas(&self, choice: u32) -> (Vec<serde_json::Value>, usize) {
        let carried: Vec<_> = self
            .messages
            .iter()
            .filter(|m| m.choice_index == Some(choice))
            .filter_map(|m| m.tool_call_deltas.as_deref())
            .collect();
        let deltas = carried
            .iter()
            .flat_map(|raw| {
                match serde_json::from_str::<serde_json::Value>(raw)
                    .unwrap_or_else(|e| panic!("tool_call_deltas {raw:?}: {e}"))
                {
                    serde_json::Value::Array(d) => d,
                    other => panic!("tool_call_deltas is not an array: {other}"),
                }
            })
            .collect();
        (deltas, carried.len())
    }

    /// The deltas joined into whole tool calls.
    pub fn joined_tool_call_deltas(&self, choice: u32) -> Vec<serde_json::Value> {
        let mut calls: Vec<serde_json::Value> = Vec::new();
        for d in self.tool_call_deltas(choice).0 {
            let k = d["index"].as_u64().expect("a delta has an index") as usize;
            if k == calls.len() {
                assert!(
                    d["id"].is_string() && d["function"]["name"].is_string(),
                    "{d}"
                );
                calls.push(serde_json::json!({"id": d["id"], "type": d["type"],
                    "function": {"name": d["function"]["name"], "arguments": ""}}));
            }
            assert!(k < calls.len(), "a delta for a call never announced: {d}");
            let piece = d["function"]["arguments"].as_str().unwrap_or_default();
            let joined = calls[k]["function"]["arguments"]
                .as_str()
                .unwrap()
                .to_string()
                + piece;
            calls[k]["function"]["arguments"] = serde_json::json!(joined);
        }
        calls
    }

    /// The message carrying this choice's finish_reason.
    pub fn terminal(&self, choice: u32) -> &GeneratedText {
        self.messages
            .iter()
            .find(|m| m.choice_index == Some(choice) && m.finish_reason.is_some())
            .unwrap_or_else(|| panic!("choice {choice} never finished: {:#?}", self.messages))
    }

    pub fn finish_reason(&self, choice: u32) -> &str {
        self.terminal(choice).finish_reason.as_deref().unwrap()
    }

    /// The tool calls on this choice's terminal message, parsed.
    pub fn tool_calls(&self, choice: u32) -> Vec<serde_json::Value> {
        match &self.terminal(choice).tool_calls {
            Some(raw) => serde_json::from_str(raw).expect("tool_calls is not JSON"),
            None => Vec::new(),
        }
    }

    /// The error grpc_client would have sent, if the generation failed.
    pub fn error(&self) -> Option<&str> {
        self.messages.iter().find_map(|m| m.error.as_deref())
    }

    /// The `error_code` on the terminal error message, if any.
    pub fn error_code(&self) -> Option<&str> {
        self.messages.iter().find_map(|m| m.error_code.as_deref())
    }

    pub fn usage(&self) -> nodea_inference::proto::Usage {
        self.messages
            .iter()
            .find_map(|m| m.usage.clone())
            .unwrap_or_else(|| panic!("no usage: {:#?}", self.messages))
    }
}

pub fn run(model: &Model, req: &ChatCompletionRequest) -> Run {
    run_with(model, req, &CancellationToken::new(), |_| {})
}

/// `run`, with a hook called on every message as it arrives (before it is
/// recorded), which is how the cancellation test cancels mid-stream.
pub fn run_with(
    model: &Model,
    req: &ChatCompletionRequest,
    cancel: &CancellationToken,
    mut on_message: impl FnMut(&GeneratedText) + Send,
) -> Run {
    let _serialised = generation_lock();
    let turns = request::chat_turns(req);
    let options = request::generation_options(req);
    let mut messages = Vec::new();

    let start = Instant::now();
    let outcome = rt().block_on(
        model.generate_streaming(&turns, &options, cancel, |update| {
            let message = wire::generated_text("test", &update);
            on_message(&message);
            messages.push(message);
            Ok(())
        }),
    );
    let elapsed = start.elapsed();

    if let Err(error) = &outcome {
        messages.push(wire::generation_error("test", error));
    }
    Run {
        messages,
        outcome,
        elapsed,
    }
}

/// `reqs` on one model at once, each with its own cancel token and hook, as a
/// node with lanes serves them. The runs come back in `reqs`' order.
pub fn run_concurrently(
    model: &Model,
    reqs: &[ChatCompletionRequest],
    cancels: &[CancellationToken],
    on_message: impl Fn(usize, &GeneratedText) + Send + Sync,
) -> Vec<Run> {
    let _serialised = generation_lock();
    let on_message = &on_message;
    let one = |i: usize| {
        let req = &reqs[i];
        let cancel = cancels[i].clone();
        async move {
            let turns = request::chat_turns(req);
            let options = request::generation_options(req);
            let mut messages = Vec::new();
            let start = Instant::now();
            let outcome = model
                .generate_streaming(&turns, &options, &cancel, |update| {
                    let message = wire::generated_text("test", &update);
                    on_message(i, &message);
                    messages.push(message);
                    Ok(())
                })
                .await;
            if let Err(error) = &outcome {
                messages.push(wire::generation_error("test", error));
            }
            Run {
                messages,
                outcome,
                elapsed: start.elapsed(),
            }
        }
    };
    rt().block_on(futures::future::join_all((0..reqs.len()).map(one)))
}

/// `run` on two models at once, as a node holding both does (multi_model_v1).
/// At its first token each generation waits for the other's first token, so
/// two generations that could only run one after the other fail here. Returns
/// both runs and whether each saw the other start before it went on.
pub fn run_side_by_side(
    a: Arc<Model>,
    b: Arc<Model>,
    req: &ChatCompletionRequest,
) -> ((Run, bool), (Run, bool)) {
    let _serialised = generation_lock();
    let (a_started, a_seen) = std::sync::mpsc::channel();
    let (b_started, b_seen) = std::sync::mpsc::channel();
    let a = rt().spawn(run_meeting(a, req.clone(), a_started, b_seen));
    let b = rt().spawn(run_meeting(b, req.clone(), b_started, a_seen));
    rt().block_on(async { (a.await.unwrap(), b.await.unwrap()) })
}

async fn run_meeting(
    model: Arc<Model>,
    req: ChatCompletionRequest,
    started: std::sync::mpsc::Sender<()>,
    other: std::sync::mpsc::Receiver<()>,
) -> (Run, bool) {
    let turns = request::chat_turns(&req);
    let options = request::generation_options(&req);
    // The callback must be Send; a Receiver alone is not Sync.
    let other = Mutex::new(other);
    let mut met = None;
    let mut messages = Vec::new();
    let start = Instant::now();
    let outcome = model
        .generate_streaming(&turns, &options, &CancellationToken::new(), |update| {
            if met.is_none() {
                let _ = started.send(());
                met = Some(
                    other
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(60))
                        .is_ok(),
                );
            }
            messages.push(wire::generated_text("test", &update));
            Ok(())
        })
        .await;
    let elapsed = start.elapsed();
    if let Err(error) = &outcome {
        messages.push(wire::generation_error("test", error));
    }
    let run = Run {
        messages,
        outcome,
        elapsed,
    };
    (run, met == Some(true))
}

/// The prompt a request renders to.
pub fn render(model: &Model, req: &ChatCompletionRequest) -> RenderedPrompt {
    model
        .render_prompt(&request::chat_turns(req), &request::generation_options(req))
        .expect("render_prompt failed")
}

/// The whole model's layer count, read from a full-range slice load.
pub fn n_layer(name: &str) -> Option<u32> {
    let path = model_path(name)?;
    let slice = rt()
        .block_on(ModelSlice::load(&path, LayerRange::all(), FIXTURE_LOAD))
        .unwrap_or_else(|e| panic!("could not load {name} as a whole slice: {e}"));
    Some(slice.info().n_layer)
}

/// Cut `name` into `bounds.len() - 1` stages at the given layer bounds (which
/// must start at 0 and end at `n_layer`), load each as a `ModelSlice`, and run
/// `req` through them as a stage chain. The in-process pooled path (§8.2).
pub fn split_run(whole: &Model, name: &str, bounds: &[u32], req: &ChatCompletionRequest) -> Run {
    let _serialised = generation_lock();
    let path = model_path(name).expect("split_run on an unfetched model");

    let slices: Vec<ModelSlice> = bounds
        .windows(2)
        .map(|w| {
            let range = LayerRange {
                start: w[0],
                end: w[1],
            };
            rt().block_on(ModelSlice::load(&path, range, FIXTURE_LOAD))
                .unwrap_or_else(|e| panic!("could not load {name} range [{}, {}): {e}", w[0], w[1]))
        })
        .collect();

    let turns = request::chat_turns(req);
    let options = request::generation_options(req);
    let mut messages = Vec::new();
    let cancel = CancellationToken::new();

    let start = Instant::now();
    let outcome = rt().block_on(whole.generate_split_streaming(
        slices,
        &turns,
        &options,
        &cancel,
        |update| {
            messages.push(wire::generated_text("test", &update));
            Ok(())
        },
    ));
    let elapsed = start.elapsed();

    if let Err(error) = &outcome {
        messages.push(wire::generation_error("test", error));
    }
    Run {
        messages,
        outcome,
        elapsed,
    }
}

/// Cut `name` into stages at `bounds` and run `req` through the *distributed*
/// pooled path — `slice::generate_pooled_streaming`, driven purely through the
/// public per-stage entry points (the head's own slice tokenizes, the tail's
/// own slice samples), with no whole model involved in the run (§8.2). The
/// caller still loads the whole model separately to compare tokens against.
pub fn pooled_run(name: &str, bounds: &[u32], req: &ChatCompletionRequest) -> Run {
    let _serialised = generation_lock();
    let path = model_path(name).expect("pooled_run on an unfetched model");

    let slices: Vec<ModelSlice> = bounds
        .windows(2)
        .map(|w| {
            let range = LayerRange {
                start: w[0],
                end: w[1],
            };
            rt().block_on(ModelSlice::load(&path, range, FIXTURE_LOAD))
                .unwrap_or_else(|e| panic!("could not load {name} range [{}, {}): {e}", w[0], w[1]))
        })
        .collect();

    let turns = request::chat_turns(req);
    let options = request::generation_options(req);
    let mut messages = Vec::new();
    let cancel = CancellationToken::new();

    let start = Instant::now();
    let outcome = rt().block_on(nodea_inference::slice::generate_pooled_streaming(
        slices,
        &turns,
        &options,
        FIXTURE_CTX,
        &cancel,
        |update| {
            messages.push(wire::generated_text("test", &update));
            Ok(())
        },
    ));
    let elapsed = start.elapsed();

    if let Err(error) = &outcome {
        messages.push(wire::generation_error("test", error));
    }
    Run {
        messages,
        outcome,
        elapsed,
    }
}

/// One member's end of `relayed_run`'s in-test relay.
struct ChanLink {
    position: usize,
    inbox: std::sync::mpsc::Receiver<StageInput>,
    outbox: std::sync::mpsc::Sender<(usize, StageEmit)>,
    /// The link's message limit; None keeps the trait's default.
    max_bytes: Option<usize>,
    /// The dtype hidden states travel as.
    dtype: HiddenDtype,
}

impl StageLink for ChanLink {
    fn recv(&mut self) -> Result<Option<StageInput>, String> {
        // The relay dropping the inbox is the request ending (EndStage).
        Ok(self.inbox.recv().ok())
    }
    fn send(&mut self, out: StageEmit) -> Result<(), String> {
        self.outbox
            .send((self.position, out))
            .map_err(|_| "the relay is gone".to_string())
    }
    fn max_message_bytes(&self) -> usize {
        self.max_bytes
            .unwrap_or(nodea_inference::slice::MAX_STAGE_MESSAGE_BYTES)
    }
    fn hidden_value_bytes(&self) -> usize {
        match self.dtype {
            HiddenDtype::Bf16 => 2,
            HiddenDtype::F32 | HiddenDtype::F16 => 4,
        }
    }
}

/// Cut `name` into stages at `bounds` and run `req` as a *distributed* pool:
/// each member drives only its own slice through its own driver
/// (`run_head`/`run_middle`/`generate_tail_streaming`) and talks to the others
/// only through messages, via an in-test relay that does what the backend's
/// does (§12.4): member i's hidden states → member i+1 at the next position,
/// the tail's token after step k → the head for step k+1. No whole model and
/// no shared memory between the stages.
pub fn relayed_run(name: &str, bounds: &[u32], req: &ChatCompletionRequest) -> Run {
    relayed_run_limited(name, bounds, req, None)
}

/// `relayed_run` over links that carry at most `max_bytes` of hidden states
/// per message, as a direct link's larger limit does (P2P project 1 §4.5).
/// The relay panics on any message over it.
pub fn relayed_run_limited(
    name: &str,
    bounds: &[u32],
    req: &ChatCompletionRequest,
    max_bytes: Option<usize>,
) -> Run {
    let _serialised = generation_lock();
    let slices = load_slices(name, bounds, FIXTURE_LOAD);
    relayed_run_on(&slices, req, max_bytes)
}

/// Load `name` cut at `bounds` as pool parts, each with `options`.
pub fn load_slices(name: &str, bounds: &[u32], options: LoadOptions) -> Vec<Arc<ModelSlice>> {
    let path = model_path(name).expect("load_slices on an unfetched model");
    bounds
        .windows(2)
        .map(|w| {
            let range = LayerRange {
                start: w[0],
                end: w[1],
            };
            Arc::new(
                rt().block_on(ModelSlice::load(&path, range, options))
                    .unwrap_or_else(|e| panic!("could not load {name} [{}, {}): {e}", w[0], w[1])),
            )
        })
        .collect()
}

/// `relayed_run` on parts already loaded, so several requests can run on the
/// same parts one after another, each on the part's own context. The caller
/// serialises (`generation_lock`).
pub fn relayed_run_on(
    slices: &[Arc<ModelSlice>],
    req: &ChatCompletionRequest,
    max_bytes: Option<usize>,
) -> Run {
    relayed_run_as(slices, req, max_bytes, HiddenDtype::F32)
}

/// `relayed_run_on` with every hidden state encoded as `dtype` and decoded
/// again on its way through the relay, as the backend's relay carries the
/// bytes a member sends.
pub fn relayed_run_as(
    slices: &[Arc<ModelSlice>],
    req: &ChatCompletionRequest,
    max_bytes: Option<usize>,
    dtype: HiddenDtype,
) -> Run {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;

    let n = slices.len();
    // The parts' own context, which every member shares.
    let n_ctx = slices[0].n_ctx();
    assert!(n >= 2, "a relayed run needs at least a head and a tail");

    let turns = request::chat_turns(req);
    let options = request::generation_options(req);
    let (emit_tx, emit_rx) = mpsc::channel::<(usize, StageEmit)>();
    let mut inboxes = Vec::new();
    let mut links = Vec::new();
    for position in 0..n {
        let (tx, rx) = mpsc::channel();
        inboxes.push(tx);
        links.push(ChanLink {
            position,
            inbox: rx,
            outbox: emit_tx.clone(),
            max_bytes,
            dtype,
        });
    }
    drop(emit_tx);
    let tail_link = links.pop().unwrap();

    let done = Arc::new(AtomicBool::new(false));
    let relay = std::thread::spawn({
        let done = done.clone();
        move || {
            // Rows already forwarded into each member: the next `pos`.
            let mut pos = vec![0u32; n];
            while !done.load(Ordering::SeqCst) {
                let Ok((from, emit)) = emit_rx.recv_timeout(Duration::from_millis(20)) else {
                    continue;
                };
                match emit {
                    StageEmit::Hidden {
                        step,
                        chunk,
                        last_chunk,
                        hidden,
                        ..
                    } => {
                        let states = wire::hidden_states(&hidden, dtype);
                        if let Some(limit) = max_bytes {
                            let bytes = states.data.len();
                            assert!(bytes <= limit, "a {bytes}-byte message over {limit}");
                        }
                        let hidden = wire::hidden_from_states(&states).unwrap();
                        let to = from + 1;
                        let at = pos[to];
                        pos[to] += hidden.n_tokens;
                        if from == 0 {
                            pos[0] += hidden.n_tokens;
                        }
                        let _ = inboxes[to].send(StageInput::Hidden {
                            step,
                            chunk,
                            last_chunk,
                            pos: at,
                            hidden,
                        });
                    }
                    StageEmit::Token { step, token } => {
                        let _ = inboxes[0].send(StageInput::Token {
                            step: step + 1,
                            pos: pos[0],
                            token,
                        });
                    }
                }
            }
            // Dropping the inboxes is EndStage for every member still running.
        }
    });

    let mut stages = Vec::new();
    for (position, mut link) in links.into_iter().enumerate() {
        let slice = slices[position].clone();
        let (turns, options) = (turns.clone(), options.clone());
        stages.push(std::thread::spawn(move || {
            if position == 0 {
                run_head(&slice, &turns, &options, n_ctx, &mut link)
            } else {
                run_middle(&slice, n_ctx, &mut link).map_err(GenerationError::from)
            }
        }));
    }

    let mut messages = Vec::new();
    let cancel = CancellationToken::new();
    let start = Instant::now();
    let outcome = rt().block_on(generate_tail_streaming(
        slices[n - 1].clone(),
        &turns,
        &options,
        n_ctx,
        &cancel,
        tail_link,
        |update| {
            messages.push(wire::generated_text("test", &update));
            Ok(())
        },
    ));
    let elapsed = start.elapsed();

    done.store(true, Ordering::SeqCst);
    relay.join().unwrap();
    for stage in stages {
        stage
            .join()
            .unwrap()
            .unwrap_or_else(|e| panic!("a stage failed: {e}"));
    }

    if let Err(error) = &outcome {
        messages.push(wire::generation_error("test", error));
    }
    Run {
        messages,
        outcome,
        elapsed,
    }
}

/// Layer bounds that cut `n_layer` into `parts` stages at even fractions.
pub fn even_cuts(n_layer: u32, parts: u32) -> Vec<u32> {
    (0..=parts).map(|i| n_layer * i / parts).collect()
}

/// Template and control markers that must never reach a client as text.
pub const MARKERS: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<tool_call>",
    "</tool_call>",
    "<think>",
    "</think>",
    "[TOOL_CALLS]",
    "<|channel|>",
    "<|endoftext|>",
    "<end_of_turn>",
    "<start_of_turn>",
    "<|eot_id|>",
];

const FINISH_REASONS: &[&str] = &["stop", "length", "tool_calls"];

/// The wire invariants. Every contract test calls this.
pub fn assert_invariants(req: &ChatCompletionRequest, run: &Run) {
    let messages = &run.messages;
    let dump = || format!("{messages:#?}");

    match &run.outcome {
        // 9. An error run is exactly one message: last, empty text, error set.
        Err(_) => {
            assert_eq!(messages.len(), 1, "an error run is one message: {}", dump());
            let only = &messages[0];
            assert!(
                only.last && only.text.is_empty() && only.error.is_some(),
                "{}",
                dump()
            );
            return;
        }
        // A cancelled run sends nothing terminal: the backend already gave up.
        Ok(GenerationOutcome::Cancelled) => {
            assert!(
                messages
                    .iter()
                    .all(|m| !m.last && m.finish_reason.is_none()),
                "a cancelled run must not send a terminal message: {}",
                dump()
            );
            return;
        }
        Ok(GenerationOutcome::Completed) => {}
    }

    let n = req.n.unwrap_or(1).max(1);

    // 1. Exactly one `last`, and it is the final message.
    assert_eq!(
        messages.iter().filter(|m| m.last).count(),
        1,
        "exactly one message has last = true: {}",
        dump()
    );
    assert!(
        messages.last().unwrap().last,
        "last must be the final message: {}",
        dump()
    );

    for message in messages {
        // choice_index is always set, in 0..n.
        let choice = message.choice_index.expect("choice_index is always set");
        assert!(
            choice < n,
            "choice_index {choice} outside 0..{n}: {}",
            dump()
        );
        assert!(message.error.is_none(), "{}", dump());

        // 3. usage only on the last message. Cached tokens are part of the
        // prompt, and never all of it: its last token is always read again.
        if let Some(usage) = &message.usage {
            assert!(message.last, "usage only on last = true: {}", dump());
            if let Some(cached) = usage.cached_tokens {
                assert!(
                    cached < usage.prompt_tokens.max(1),
                    "cached_tokens {cached} of a {}-token prompt: {}",
                    usage.prompt_tokens,
                    dump()
                );
            }
            // Timings come together, or not at all.
            assert_eq!(
                usage.prompt_ms.is_some(),
                usage.decode_ms.is_some(),
                "prompt_ms and decode_ms are set together: {}",
                dump()
            );
        }

        // 4. finish_reason vocabulary, and tool_calls iff "tool_calls".
        if let Some(reason) = &message.finish_reason {
            assert!(
                FINISH_REASONS.contains(&reason.as_str()),
                "finish_reason {reason:?}"
            );
            assert_eq!(
                reason == "tool_calls",
                message.tool_calls.is_some(),
                "finish_reason tool_calls iff tool_calls is set: {}",
                dump()
            );
        } else {
            assert!(
                message.tool_calls.is_none(),
                "tool_calls only on a terminal: {}",
                dump()
            );
        }

        // 5. tool_calls shape.
        if let Some(raw) = &message.tool_calls {
            assert_tool_calls_shape(raw);
        }

        // 6. logprobs only when asked for, then on every chunk with text.
        if req.logprobs == Some(true) {
            if !message.text.is_empty() {
                let raw = message
                    .logprobs
                    .as_deref()
                    .unwrap_or_else(|| panic!("a text chunk without logprobs: {}", dump()));
                serde_json::from_str::<serde_json::Value>(raw).expect("logprobs is not JSON");
            }
        } else {
            assert!(
                message.logprobs.is_none(),
                "logprobs nobody asked for: {}",
                dump()
            );
        }

        // 7. No template or control markers, in the answer or the reasoning.
        for marker in MARKERS {
            assert!(
                !message.text.contains(marker),
                "{marker} reached the client: {}",
                dump()
            );
            assert!(
                !message.reasoning.as_deref().unwrap_or("").contains(marker),
                "{marker} reached the client as reasoning: {}",
                dump()
            );
        }

        // 11. Tool call deltas only when asked for.
        if message.tool_call_deltas.is_some() {
            assert!(
                req.tool_call_deltas == Some(true),
                "tool call deltas nobody asked for: {}",
                dump()
            );
        }

        // 10. Reasoning only when asked for, and never an empty field.
        if let Some(reasoning) = &message.reasoning {
            assert!(
                req.include_reasoning == Some(true),
                "reasoning nobody asked for: {}",
                dump()
            );
            assert!(
                !reasoning.is_empty(),
                "an empty reasoning field: {}",
                dump()
            );
        }
    }

    // 2. Each choice finishes exactly once, and nothing follows its finish.
    for choice in 0..n {
        let of_choice: Vec<_> = messages
            .iter()
            .filter(|m| m.choice_index == Some(choice))
            .collect();
        let finishes: Vec<_> = of_choice
            .iter()
            .enumerate()
            .filter(|(_, m)| m.finish_reason.is_some())
            .collect();
        assert_eq!(
            finishes.len(),
            1,
            "choice {choice} finishes exactly once: {}",
            dump()
        );
        assert_eq!(
            finishes[0].0,
            of_choice.len() - 1,
            "choice {choice} sent something after it finished: {}",
            dump()
        );

        // 11. Streamed tool calls join up to the whole ones.
        if req.tool_call_deltas == Some(true) && run.finish_reason(choice) == "tool_calls" {
            assert_eq!(
                run.joined_tool_call_deltas(choice),
                run.tool_calls(choice),
                "the deltas do not join up to tool_calls: {}",
                dump()
            );
        }

        // 8. No stop string reaches the client.
        let text = run.text(choice);
        for stop in &req.stop {
            assert!(
                !text.contains(stop.as_str()),
                "stop {stop:?} was emitted: {text:?}"
            );
        }
    }

    // 3. usage on the final message, counted honestly.
    let usage = messages
        .last()
        .unwrap()
        .usage
        .clone()
        .unwrap_or_else(|| panic!("the final message carries usage: {}", dump()));
    assert!(usage.prompt_tokens > 0, "{}", dump());
    let text_chunks = messages.iter().filter(|m| !m.text.is_empty()).count() as u32;
    assert!(
        usage.completion_tokens >= text_chunks,
        "completion_tokens {} < {text_chunks} text chunks",
        usage.completion_tokens
    );
}

fn assert_tool_calls_shape(raw: &str) {
    let calls: Vec<serde_json::Value> =
        serde_json::from_str(raw).unwrap_or_else(|e| panic!("tool_calls {raw:?}: {e}"));
    assert!(!calls.is_empty(), "an empty tool_calls array: {raw}");
    for call in calls {
        assert!(
            call["id"].as_str().is_some_and(|id| !id.is_empty()),
            "tool call without an id: {call}"
        );
        assert_eq!(call["type"], "function", "{call}");
        assert!(call["function"]["name"].as_str().is_some(), "{call}");
        let arguments = call["function"]["arguments"]
            .as_str()
            .unwrap_or_else(|| panic!("arguments must be a JSON string: {call}"));
        serde_json::from_str::<serde_json::Value>(arguments)
            .unwrap_or_else(|e| panic!("arguments {arguments:?} is not JSON: {e}"));
    }
}

/// The capability -> tests table behind `capabilities_match_the_suite`. A
/// capability with no row here fails that test.
pub const CAPABILITY_TESTS: &[(&str, &[&str])] = &[
    (
        "lanes_v1",
        &[
            "contract_lanes::requests_on_several_lanes_run_together",
            "contract_lanes::a_full_queue_is_answered_overloaded_with_when_to_retry",
            "contract_lanes::each_lane_keeps_its_own_conversation",
            "contract_lanes::a_request_whose_cells_are_not_free_waits_and_then_runs",
            "contract_lanes::a_prefix_held_by_a_running_request_is_shared",
            "contract_lanes::shared_cells_are_counted_once",
        ],
    ),
    (
        "structured_messages",
        &[
            "contract_chat::whole_conversation_reaches_the_template",
            "contract_chat::default_system_prompt_only_when_none_sent",
            "contract_tools::tool_reply_is_replayed_and_answered",
        ],
    ),
    (
        "terminal_metadata",
        &[
            "contract_chat::plain_chat_streams_and_stops",
            "contract_chat::max_tokens_yields_length",
            "contract_chat::unset_max_tokens_runs_until_the_context_is_full",
            "contract_chat::stop_sequence_is_honoured_and_not_emitted",
        ],
    ),
    (
        "response_format",
        &[
            "contract_tools::json_object_produces_an_object",
            "contract_tools::json_schema_is_enforced",
        ],
    ),
    (
        "tools",
        &[
            "contract_tools::tool_call_is_parsed_into_openai_shape",
            "contract_tools::named_tool_choice_forces_that_tool",
            "contract_tools::tool_choice_none_answers_in_prose",
            "contract_tools::unparseable_tools_fail_loudly",
        ],
    ),
    (
        "logprobs",
        &["contract_logprobs::logprobs_have_openai_shape"],
    ),
    (
        "n_choices",
        &["contract_chat::n_choices_are_indexed_and_terminated"],
    ),
    (
        "logit_bias",
        &[
            "contract_chat::logit_bias_bans_a_token",
            "contract_chat::out_of_vocab_logit_bias_is_an_error",
        ],
    ),
    (
        "reasoning_effort",
        &[
            "contract_tools::reasoning_effort_reaches_the_template",
            "contract_chat::unsupported_reasoning_effort_is_an_error",
        ],
    ),
    (
        "cancel",
        &["contract_lifecycle::cancel_stops_within_one_step"],
    ),
    (
        "sampling_topk_minp_v1",
        &[
            "contract_chat::top_k_one_and_min_p_one_sample_the_greedy_answer",
            "contract_chat::a_min_p_outside_zero_to_one_is_an_error",
        ],
    ),
    (
        "reasoning_v1",
        &[
            "contract_tools::reasoning_is_sent_apart_when_asked",
            "contract_tools::reasoning_is_not_forwarded",
            "contract_tools::asking_for_reasoning_leaves_a_plain_model_alone",
            "contract_tools::a_reasoning_budget_ends_the_reasoning_and_the_model_answers",
        ],
    ),
    (
        "tool_call_deltas_v1",
        &[
            "contract_tools::tool_calls_stream_in_pieces_that_join_up",
            "contract_tools::tool_call_deltas_leave_the_answer_alone",
        ],
    ),
    (
        "timings_v1",
        &[
            "contract_timings::the_last_message_reports_prompt_and_decode_times",
            "contract_timings::a_cached_prompt_reports_less_prompt_time",
            "contract_timings::requests_on_several_lanes_report_their_times",
        ],
    ),
    (
        "prefix_cache_v1",
        &[
            "contract_prefix_cache::a_longer_prompt_reuses_the_shared_start",
            "contract_prefix_cache::a_shorter_prompt_reuses_what_it_shares",
            "contract_prefix_cache::a_prompt_diverging_midway_reuses_up_to_there",
            "contract_prefix_cache::the_same_prompt_rereads_only_its_last_batch",
            "contract_prefix_cache::a_tool_conversation_reuses_its_history",
            "contract_prefix_cache::nothing_is_reused_after_a_cancel",
            "contract_prefix_cache::nothing_is_reused_after_a_failed_request",
            "contract_prefix_cache::nothing_is_reused_after_a_resize",
            "contract_prefix_cache::n_choices_read_the_prompt_once",
            "contract_prefix_cache::a_hybrid_model_continues_a_conversation_from_its_history",
            "contract_prefix_cache::a_hybrid_model_rereads_only_an_edited_last_message",
            "contract_prefix_cache::a_hybrid_model_shares_a_system_prompt_with_a_new_chat",
            "contract_prefix_cache::a_hybrid_model_reads_a_prompt_once_for_n_choices",
            "contract_prefix_cache::a_hybrid_model_drops_its_checkpoints_after_a_cancel",
            "contract_prefix_cache::a_hybrid_model_drops_its_checkpoints_on_a_resize",
        ],
    ),
    // App-level: the reload path is driven with a fake model slot.
    ("scheduler_v1", &["src-tauri/src/reload.rs tests"]),
    // Two whole models generate at the same time (the engine's part); the
    // node's resident set, routing by model_key, per-model grants and
    // DeviceIdentity.loaded_models are nodea-node's.
    (
        "multi_model_v1",
        &[
            "contract_lifecycle::two_models_generate_side_by_side",
            "crates/nodea-node/tests/model_manager_tests.rs (multi_model)",
            "crates/nodea-node/tests/node_tests.rs (multi_model)",
            "crates/nodea-node/tests/infer_tests.rs (multi_model)",
        ],
    ),
    // Embedding models load next to chat models and answer EmbeddingRequest
    // with vectors that match the reference; the node serves them on gRPC,
    // embed/1 and its local API.
    (
        "embeddings_v1",
        &[
            "contract_embeddings::embedding_vectors_match_the_reference",
            "contract_embeddings::embedding_alone_or_in_a_batch_is_the_same",
            "contract_embeddings::embedding_an_overlong_input_is_refused_with_its_index",
            "crates/nodea-node/tests/model_manager_tests.rs (embed)",
            "crates/nodea-node/tests/node_tests.rs (embed)",
        ],
    ),
    // The backend routes architectures beyond the previous engine's list only
    // to nodes that report this.
    (
        "llama_cpp_engine",
        &[
            "contract_chat::new_arch_lfm2_chats",
            "contract_chat::new_arch_gemma3_chats",
        ],
    ),
    // Loads a layer range and runs it as a pipeline stage, token-exact with the
    // whole model and through the same sampler chain — in process, and as
    // members exchanging only relay messages (the drivers grpc_client runs).
    (
        "layer_split_v1",
        &[
            "contract_slice::two_way_splits_match_the_whole_model",
            "contract_slice::three_way_splits_match_the_whole_model_on_a_long_prompt",
            "contract_slice::the_tail_runs_the_same_sampler_chain",
            "contract_slice::the_pooled_path_matches_the_whole_model",
            "contract_slice::the_pooled_path_matches_on_a_long_prompt_with_a_middle",
            "contract_slice::the_pooled_tail_runs_the_same_sampler_chain",
            "contract_slice::the_relayed_pool_matches_the_whole_model",
            "contract_slice::the_relayed_pool_matches_on_a_long_prompt_with_a_middle",
            "contract_slice::the_relayed_tail_runs_the_same_sampler_chain",
        ],
    ),
    // The wider list. Every architecture on it is checked by hand, by the
    // ignored test of the same file.
    (
        "layer_split_v2",
        &[
            "contract_split_archs::a_model_with_multi_axis_positions_splits",
            "contract_split_archs::a_model_with_learned_positions_splits",
        ],
    ),
    // Parts that hand on several streams per token, and a table read with the
    // text tokens that only the first part holds.
    (
        "layer_split_v3",
        &[
            "contract_split_archs::a_model_with_streams_and_a_token_table_splits_at_every_allowed_layer",
            "contract_split_archs::a_cut_in_front_of_the_layer_that_reads_the_token_table_is_refused",
        ],
    ),
    // A part holds one context of the size it was asked for and reuses it,
    // request after request; the node loads it with the placement's context
    // and reports it.
    (
        "pool_context_v1",
        &[
            "contract_slice::a_pool_reuses_its_parts_contexts_at_a_requested_size",
            "contract_slice::a_pool_part_serves_one_request_at_a_time",
            "crates/nodea-node/tests/model_manager_tests.rs (context)",
            "crates/nodea-node/tests/pool_context_tests.rs",
        ],
    ),
    // Not an engine capability: the P2P link lives in crates/nodea-p2p and
    // its node glue in crates/nodea-node, tested there.
    (
        "p2p_link_v1",
        &[
            "crates/nodea-p2p tests (keystore, link, probe)",
            "crates/nodea-node/tests/p2p_glue_tests.rs",
            "crates/nodea-node/tests/p2p_runtime_tests.rs",
        ],
    ),
    // Not an engine capability: B3 lives in crates/nodea-p2p (pki, grant,
    // links) and its node glue in crates/nodea-node, tested there.
    (
        "p2p_cert_v1",
        &[
            "crates/nodea-p2p tests (pki, grant, tls, tests/b3.rs)",
            "crates/nodea-node/tests/b3_tests.rs",
        ],
    ),
    // Not an engine capability either: the engine's part is the link's
    // message limit (contract_slice::the_head_chunks_by_its_links_message_limit);
    // the direct transport is nodea-node's.
    (
        "hidden_bf16_v1",
        &[
            "contract_slice::a_bf16_pool_runs_end_to_end",
            "crates/nodea-inference/src/wire.rs hidden_tests",
            "crates/nodea-node/src/stage.rs unit tests (wire dtype)",
        ],
    ),
    (
        "pool_direct_v1",
        &[
            "contract_slice::the_head_chunks_by_its_links_message_limit",
            "crates/nodea-node/src/direct.rs unit tests (golden against the relay)",
            "crates/nodea-node/tests/pool_links_tests.rs",
            "crates/nodea-node/tests/direct_stage_tests.rs",
        ],
    ),
    // Not an engine capability: the provider runs the same generate_streaming
    // as a dispatched request (covered by contract_chat); infer/1, leases and
    // receipts are nodea-node's and nodea-p2p's.
    (
        "infer_direct_v1",
        &[
            "contract_chat::plain_chat_streams_and_stops",
            "crates/nodea-p2p/src/receipt.rs unit tests (golden against the backend)",
            "crates/nodea-node/src/leases.rs unit tests",
            "crates/nodea-node/tests/infer_tests.rs",
        ],
    ),
    // Not an engine capability: the link's socket (STUN, punches, the blind
    // relay) is nodea-p2p's, the messages nodea-node's.
    (
        "p2p_traversal_v1",
        &[
            "crates/nodea-p2p/tests/traversal.rs",
            "crates/nodea-node/tests/p2p_runtime_tests.rs (reflector, punch, relay)",
            "crates/nodea-node/tests/infer_tests.rs (BLIND_RELAY receipt)",
        ],
    ),
];
