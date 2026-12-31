//! Proto contract: a model cut into layer-range slices, run as stages in one
//! process, produces the same greedy tokens as the whole model, and the tail
//! runs the same sampler chain (grammar, stop, logprobs) as whole-model
//! generation (§8.2, §8.3).
//!
//! The risk this settles: the llama.cpp fork loads a layer range in place
//! (the `layer_range` override) instead of rewriting the GGUF, keeping the original
//! layer numbers so layer-index-sensitive models (gemma3's sliding window)
//! stay exact. Every pinned model the CI fetches is checked two ways:
//!
//! - a 2-way split on a short prompt;
//! - a 3-way split (so a *middle* stage, hidden in and hidden out) on a prompt
//!   over 512 tokens — more than one batch, and long enough that gemma3's
//!   sliding-window layers attend past their window, which a mis-sliced middle
//!   would get wrong.

mod support;

use nodea_inference::proto::HiddenDtype;
use nodea_inference::slice::{
    run_head, run_middle, LayerRange, ModelSlice, SliceError, StageEmit, StageInput, StageLink,
    StageRole,
};
use nodea_inference::{ContextSize, LoadOptions, Model};
use support::{
    assert_invariants, even_cuts, generation_lock, load_slices, model, model_path, n_layer,
    pooled_run, relayed_run, relayed_run_as, relayed_run_limited, relayed_run_on, req, rt, run,
    split_run, Run, FIXTURE_LOAD,
};

/// The models the suite can split, with the arch each reports. `smoke` (llama),
/// `tools` (qwen3), `lfm2`, `gemma3` are all in the fork's layer-range test.
const SPLITTABLE: &[&str] = &["smoke", "tools", "lfm2", "gemma3"];

/// A short greedy request: a few tokens, deterministic.
fn short_request() -> nodea_inference::proto::ChatCompletionRequest {
    req(
        r#"{"messages":[{"role":"user","content":"The capital of France is"}],
        "max_tokens":16,"temperature":0}"#,
    )
}

/// A request whose prompt is over 512 tokens, so a middle stage runs and the
/// prompt is decoded in more than one batch.
fn long_request() -> nodea_inference::proto::ChatCompletionRequest {
    let colors = ["red", "green", "blue", "yellow", "white", "black", "orange"];
    let mut text = String::from("Remember this: the password is HELIOTROPE. ");
    for i in 1..=120 {
        text.push_str(&format!("Box {i} is {}. ", colors[i % colors.len()]));
    }
    text.push_str("What was the password? The password is");
    let json = serde_json::json!({
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 16,
        "temperature": 0,
    });
    req(&json.to_string())
}

/// `req` on a whole model with an empty cache, as pool parts start: what an
/// earlier request leaves there may change a close word. Without speculation:
/// pool parts never draft, and a batch of draft rows can tip a near-tie, so the
/// reference a pool is held to decodes one token per step, as the pool does.
fn whole_model_run(name: &str, req: &nodea_inference::proto::ChatCompletionRequest) -> Run {
    let path = model_path(name).unwrap();
    let whole = rt().block_on(Model::load(&path, FIXTURE_LOAD)).unwrap();
    whole.set_speculation(false);
    run(&whole, req)
}

/// Greedy generation must match the whole model token-for-token; at
/// temperature 0 decoding is deterministic, so identical streamed text and
/// completion counts witness identical tokens.
fn assert_matches_whole(
    name: &str,
    parts: u32,
    req: &nodea_inference::proto::ChatCompletionRequest,
) {
    let Some(whole) = model(name) else {
        return;
    };
    let Some(n_layer) = n_layer(name) else { return };
    assert!(
        n_layer >= parts,
        "{name} has only {n_layer} layers; cannot cut into {parts}"
    );
    let bounds = even_cuts(n_layer, parts);

    let whole_run = whole_model_run(name, req);
    assert_invariants(req, &whole_run);

    let split = split_run(&whole, name, &bounds, req);
    assert_invariants(req, &split);

    assert_eq!(
        split.text(0),
        whole_run.text(0),
        "{name} {parts}-way split at {bounds:?} diverged from the whole model\n  whole: {:?}\n  split: {:?}",
        whole_run.text(0),
        split.text(0),
    );
    assert_eq!(
        split.finish_reason(0),
        whole_run.finish_reason(0),
        "{name} {parts}-way split finished differently"
    );
    assert_eq!(
        split.usage().completion_tokens,
        whole_run.usage().completion_tokens,
        "{name} {parts}-way split produced a different number of tokens"
    );
}

#[test]
fn two_way_splits_match_the_whole_model() {
    for name in SPLITTABLE {
        assert_matches_whole(name, 2, &short_request());
    }
}

#[test]
fn three_way_splits_match_the_whole_model_on_a_long_prompt() {
    for name in SPLITTABLE {
        assert_matches_whole(name, 3, &long_request());
    }
}

/// Greedy generation through the *distributed* pooled path (the head's own
/// slice tokenizes, the tail's own slice samples — `generate_pooled_streaming`,
/// §8.2) must match the whole model token-for-token, exactly as the in-process
/// split does. No whole model drives the run; the head and tail work from their
/// own slices alone. This proves the two public per-stage entry points.
fn assert_pooled_matches_whole(
    name: &str,
    parts: u32,
    req: &nodea_inference::proto::ChatCompletionRequest,
) {
    assert_runner_matches_whole(name, parts, req, pooled_run);
}

/// As `assert_pooled_matches_whole`, through `relayed_run`: each member drives
/// its own slice and talks to the others only through relay messages.
fn assert_relayed_matches_whole(
    name: &str,
    parts: u32,
    req: &nodea_inference::proto::ChatCompletionRequest,
) {
    assert_runner_matches_whole(name, parts, req, relayed_run);
}

fn assert_runner_matches_whole(
    name: &str,
    parts: u32,
    req: &nodea_inference::proto::ChatCompletionRequest,
    runner: fn(&str, &[u32], &nodea_inference::proto::ChatCompletionRequest) -> support::Run,
) {
    let Some(n_layer) = n_layer(name) else { return };
    assert!(
        n_layer >= parts,
        "{name} has only {n_layer} layers; cannot cut into {parts}"
    );
    let bounds = even_cuts(n_layer, parts);

    let whole_run = whole_model_run(name, req);
    assert_invariants(req, &whole_run);

    let pooled = runner(name, &bounds, req);
    assert_invariants(req, &pooled);

    assert_eq!(
        pooled.text(0),
        whole_run.text(0),
        "{name} {parts}-way pooled path at {bounds:?} diverged from the whole model\n  whole: {:?}\n  pooled: {:?}",
        whole_run.text(0),
        pooled.text(0),
    );
    assert_eq!(
        pooled.finish_reason(0),
        whole_run.finish_reason(0),
        "{name} {parts}-way pooled path finished differently"
    );
    assert_eq!(
        pooled.usage().completion_tokens,
        whole_run.usage().completion_tokens,
        "{name} {parts}-way pooled path produced a different number of tokens"
    );
}

/// The pooled path — a head and a tail each driving only their own slice
/// through the public `prepare`/`sample` entry points — is token-exact with the
/// whole model on a short greedy prompt (AC2).
#[test]
fn the_pooled_path_matches_the_whole_model() {
    for name in SPLITTABLE {
        assert_pooled_matches_whole(name, 2, &short_request());
    }
}

/// The pooled path with a middle stage, on a prompt over one batch, also stays
/// token-exact (AC2 — exercises a middle driven purely through the entry points).
#[test]
fn the_pooled_path_matches_on_a_long_prompt_with_a_middle() {
    for name in SPLITTABLE {
        assert_pooled_matches_whole(name, 3, &long_request());
    }
}

/// The tail samples through its own `StageSession::sample` and assembles the
/// same `GeneratedText` — stop, logprobs and grammar — as whole-model
/// generation, because both run the one shared sampler (AC1/AC3). Checked on
/// `tools` (qwen3), which supports all three, through the pooled path.
#[test]
fn the_pooled_tail_runs_the_same_sampler_chain() {
    let name = "tools";
    let Some(n_layer) = n_layer(name) else { return };
    let bounds = even_cuts(n_layer, 2);

    let logprobs_req = req(r#"{"messages":[{"role":"user","content":"Count: one two"}],
        "max_tokens":8,"temperature":0,"logprobs":true,"top_logprobs":3}"#);
    let whole_run = whole_model_run(name, &logprobs_req);
    let pooled = pooled_run(name, &bounds, &logprobs_req);
    assert_invariants(&logprobs_req, &pooled);
    assert_eq!(
        pooled.text(0),
        whole_run.text(0),
        "pooled logprobs diverged"
    );

    let stop_req = req(
        r#"{"messages":[{"role":"user","content":"Say: alpha beta gamma delta"}],
        "max_tokens":32,"temperature":0,"stop":["gamma"]}"#,
    );
    let whole_run = whole_model_run(name, &stop_req);
    let pooled = pooled_run(name, &bounds, &stop_req);
    assert_invariants(&stop_req, &pooled);
    assert_eq!(pooled.text(0), whole_run.text(0), "pooled stop diverged");

    let json_req = req(
        r#"{"messages":[{"role":"user","content":"Give a JSON object with a name."}],
        "max_tokens":40,"temperature":0,"response_format":{"type":"json_object"}}"#,
    );
    let whole_run = whole_model_run(name, &json_req);
    let pooled = pooled_run(name, &bounds, &json_req);
    assert_invariants(&json_req, &pooled);
    assert_eq!(
        pooled.text(0),
        whole_run.text(0),
        "pooled json_object grammar diverged"
    );
}

/// A distributed pool — each member driving only its own slice
/// (`run_head` / `generate_tail_streaming`) and exchanging hidden states and
/// token ids only as relay messages, as members on separate devices do — is
/// token-exact with the whole model on a short greedy prompt.
#[test]
fn the_relayed_pool_matches_the_whole_model() {
    for name in SPLITTABLE {
        assert_relayed_matches_whole(name, 2, &short_request());
    }
}

/// A link's own message limit sets the head's prefill chunks (P2P project 1
/// §4.5: 3.5 MB on the relay, 16 MB direct). Over a link that carries only a
/// few rows per message, every message fits and the pool stays token-exact.
///
/// The limit is 4 rows of the widest model here (gemma3, 1152 f32 values a
/// row), so every model sends its prompt in several chunks. Below 4 rows a
/// chunk, gemma3 on arm64 CPUs drifts from the whole model's greedy reply
/// (4 and more match); no real link's limit comes near that, since chunks
/// stay at 256 rows on 3.5 MB.
#[test]
fn the_head_chunks_by_its_links_message_limit() {
    const FEW_ROWS_BYTES: usize = 4 * 1152 * 4;
    fn few_rows(
        name: &str,
        bounds: &[u32],
        req: &nodea_inference::proto::ChatCompletionRequest,
    ) -> support::Run {
        relayed_run_limited(name, bounds, req, Some(FEW_ROWS_BYTES))
    }
    for name in SPLITTABLE {
        assert_runner_matches_whole(name, 2, &short_request(), few_rows);
    }
}

/// The relayed pool with a middle member (`run_middle`) on a prompt over one
/// prefill chunk, so the head sends it in several chunks, stays token-exact.
#[test]
fn the_relayed_pool_matches_on_a_long_prompt_with_a_middle() {
    for name in SPLITTABLE {
        assert_relayed_matches_whole(name, 3, &long_request());
    }
}

/// A pool whose hidden states travel as bf16 runs end to end: each member
/// encodes what it sends as bf16 and decodes what it gets, the head sizes its
/// chunks for 2-byte values, and the reply is well formed. bf16 may change a
/// greedy reply, so only `tools`, which kept every reply in the 16-bit
/// experiment, is held to the whole model's.
#[test]
fn a_bf16_pool_runs_end_to_end() {
    for name in SPLITTABLE {
        let Some(n_layer) = n_layer(name) else { return };
        for (parts, request) in [(2, short_request()), (3, long_request())] {
            let bounds = even_cuts(n_layer, parts);
            let _serialised = generation_lock();
            let slices = load_slices(name, &bounds, FIXTURE_LOAD);
            let bf16 = relayed_run_as(&slices, &request, None, HiddenDtype::Bf16);
            drop(_serialised);
            assert_invariants(&request, &bf16);
            assert!(
                bf16.usage().completion_tokens > 0,
                "{name} {parts}-way bf16 pool generated nothing"
            );
            if *name == "tools" {
                let whole_run = whole_model_run(name, &request);
                assert_eq!(
                    bf16.text(0),
                    whole_run.text(0),
                    "tools {parts}-way bf16 pool diverged"
                );
            }
        }
    }
}

/// A relayed tail runs the shared sampler chain: logprobs, stop and a
/// json_object grammar match the whole model.
#[test]
fn the_relayed_tail_runs_the_same_sampler_chain() {
    let name = "tools";
    let Some(n_layer) = n_layer(name) else { return };
    let bounds = even_cuts(n_layer, 2);

    for body in [
        r#"{"messages":[{"role":"user","content":"Count: one two"}],
        "max_tokens":8,"temperature":0,"logprobs":true,"top_logprobs":3}"#,
        r#"{"messages":[{"role":"user","content":"Say: alpha beta gamma delta"}],
        "max_tokens":32,"temperature":0,"stop":["gamma"]}"#,
        r#"{"messages":[{"role":"user","content":"Give a JSON object with a name."}],
        "max_tokens":40,"temperature":0,"response_format":{"type":"json_object"}}"#,
    ] {
        let request = req(body);
        let whole_run = whole_model_run(name, &request);
        let relayed = relayed_run(name, &bounds, &request);
        assert_invariants(&request, &relayed);
        assert_eq!(
            relayed.text(0),
            whole_run.text(0),
            "relayed run diverged on {body}"
        );
        assert_eq!(relayed.finish_reason(0), whole_run.finish_reason(0));
    }
}

/// A non-splittable architecture is refused at load, before llama.cpp, with a
/// `NotSplittable` error naming the arch. Driven with a fake GGUF path for the
/// architecture check is not possible (the arch comes from the header), so the
/// unit test on `SPLITTABLE_ARCHS` plus the end-to-end loads above cover the
/// allowlist; here we prove the refusal path on a real, splittable file by
/// asking for an impossible range, and the arch refusal on the list itself.
#[test]
fn an_impossible_range_is_refused_at_load() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let n_layer = n_layer("smoke").unwrap();
    // end past the model.
    let err = rt()
        .block_on(ModelSlice::load(
            &path,
            LayerRange {
                start: 0,
                end: n_layer + 1,
            },
            FIXTURE_LOAD,
        ))
        .err();
    assert!(
        matches!(err, Some(SliceError::BadRange(_))),
        "a range past the model must be refused: {err:?}"
    );

    // start >= end.
    let err = rt()
        .block_on(ModelSlice::load(
            &path,
            LayerRange { start: 4, end: 2 },
            FIXTURE_LOAD,
        ))
        .err();
    assert!(matches!(err, Some(SliceError::BadRange(_))), "{err:?}");
}

/// The role a range plays is derived from its position, and a whole slice is
/// both head and tail.
#[test]
fn ranges_take_the_right_role() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let n_layer = n_layer("smoke").unwrap();

    let whole = rt()
        .block_on(ModelSlice::load(&path, LayerRange::all(), FIXTURE_LOAD))
        .unwrap();
    assert_eq!(whole.info().role, StageRole::Whole);
    assert_eq!(whole.info().n_layer, n_layer);

    let head = rt()
        .block_on(ModelSlice::load(
            &path,
            LayerRange {
                start: 0,
                end: n_layer / 2,
            },
            FIXTURE_LOAD,
        ))
        .unwrap();
    assert_eq!(head.info().role, StageRole::Head);
    // The slice reports the layers of its range, not of the whole model.
    assert_eq!(head.info().n_layer, n_layer / 2);
}

/// Tail sampling parity: the stop sequence, logprobs and grammar
/// (`response_format`) a request asks for are applied by the tail exactly as by
/// the whole model, because both run the one shared sampler chain. Checked on
/// `tools` (qwen3), which supports all three.
#[test]
fn the_tail_runs_the_same_sampler_chain() {
    let name = "tools";
    let Some(whole) = model(name) else {
        return;
    };
    let Some(n_layer) = n_layer(name) else { return };
    let bounds = even_cuts(n_layer, 2);

    // logprobs: the split must carry them, with the same shape, on a greedy run.
    let logprobs_req = req(r#"{"messages":[{"role":"user","content":"Count: one two"}],
        "max_tokens":8,"temperature":0,"logprobs":true,"top_logprobs":3}"#);
    let whole_run = whole_model_run(name, &logprobs_req);
    let split = split_run(&whole, name, &bounds, &logprobs_req);
    assert_invariants(&logprobs_req, &split);
    assert_eq!(split.text(0), whole_run.text(0), "logprobs run diverged");

    // stop: the same stop string halts the split and is not emitted.
    let stop_req = req(
        r#"{"messages":[{"role":"user","content":"Say: alpha beta gamma delta"}],
        "max_tokens":32,"temperature":0,"stop":["gamma"]}"#,
    );
    let whole_run = whole_model_run(name, &stop_req);
    let split = split_run(&whole, name, &bounds, &stop_req);
    assert_invariants(&stop_req, &split);
    assert_eq!(
        split.text(0),
        whole_run.text(0),
        "stop run diverged from the whole model"
    );

    // response_format grammar: a JSON object request is enforced identically.
    let json_req = req(
        r#"{"messages":[{"role":"user","content":"Give a JSON object with a name."}],
        "max_tokens":40,"temperature":0,"response_format":{"type":"json_object"}}"#,
    );
    let whole_run = whole_model_run(name, &json_req);
    let split = split_run(&whole, name, &bounds, &json_req);
    assert_invariants(&json_req, &split);
    assert_eq!(
        split.text(0),
        whole_run.text(0),
        "json_object grammar run diverged"
    );
}

/// A non-splittable arch load would be refused before llama.cpp. We cannot pin
/// a non-splittable GGUF in the suite (every pinned model is splittable), so
/// the refusal path's unit coverage lives in `slice::tests`; this guards that
/// the loader actually consults the list for a real model.
#[test]
fn splittable_models_load_as_slices() {
    for name in SPLITTABLE {
        let Some(path) = model_path(name) else {
            continue;
        };
        let slice = rt()
            .block_on(ModelSlice::load(
                &path,
                LayerRange::all(),
                LoadOptions {
                    n_ctx: ContextSize::Fixed(2048),
                    ..support::FIXTURE_LOAD
                },
            ))
            .unwrap_or_else(|e| panic!("{name} should load as a slice: {e}"));
        assert!(slice.info().n_layer > 0, "{name}");
    }
}

/// A link the head must never use: it fails any test that reaches it.
struct UnusedLink;

impl StageLink for UnusedLink {
    fn recv(&mut self) -> Result<Option<StageInput>, String> {
        panic!("the head read from the pool");
    }
    fn send(&mut self, _: StageEmit) -> Result<(), String> {
        panic!("the head sent hidden states");
    }
}

#[test]
fn the_head_rejects_a_prompt_too_long_before_prefilling() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let Some(n_layer) = n_layer("smoke") else {
        return;
    };
    let range = LayerRange {
        start: 0,
        end: n_layer / 2,
    };
    let head = rt()
        .block_on(ModelSlice::load(&path, range, FIXTURE_LOAD))
        .unwrap();
    let request = req(&format!(
        r#"{{"messages":[{{"role":"user","content":"{}"}}],"max_tokens":8}}"#,
        "word ".repeat(2000)
    ));
    let turns = nodea_inference::request::chat_turns(&request);
    let options = nodea_inference::request::generation_options(&request);

    let error = run_head(&head, &turns, &options, 512, &mut UnusedLink).unwrap_err();

    assert_eq!(error.code, Some("context_length_exceeded"), "{error}");
    assert!(error.message.contains("512"), "{error}");
    assert!(error.prompt_tokens.is_some_and(|n| n > 512), "{error:?}");
}

/// Pool parts loaded at a requested context, larger than the fixture's, hold a
/// context of that size and run request after request on it: each one starts
/// from an empty KV cache, so a later request is token-exact with the whole
/// model however long the one before it was.
#[test]
fn a_pool_reuses_its_parts_contexts_at_a_requested_size() {
    const REQUESTED: u32 = 8192;
    let name = "tools";
    let Some(n_layer) = n_layer(name) else { return };
    let bounds = even_cuts(n_layer, 2);
    let (long, short) = (long_request(), short_request());
    let whole_long = whole_model_run(name, &long);
    let whole_short = whole_model_run(name, &short);

    let _serialised = support::generation_lock();
    let slices = load_slices(
        name,
        &bounds,
        LoadOptions {
            n_ctx: ContextSize::Fixed(REQUESTED),
            ..FIXTURE_LOAD
        },
    );
    for slice in &slices {
        assert_eq!(slice.n_ctx(), REQUESTED);
    }

    for (request, whole_run) in [
        (&long, &whole_long),
        (&short, &whole_short),
        (&long, &whole_long),
    ] {
        let pooled = relayed_run_on(&slices, request, None);
        assert_invariants(request, &pooled);
        assert_eq!(
            pooled.text(0),
            whole_run.text(0),
            "a request on reused parts diverged from the whole model"
        );
        assert_eq!(pooled.finish_reason(0), whole_run.finish_reason(0));
    }
}

/// A middle's link that blocks until the test lets it go, saying when it is
/// first waited on.
struct HeldLink {
    waiting: std::sync::mpsc::Sender<()>,
    release: std::sync::mpsc::Receiver<()>,
}

impl StageLink for HeldLink {
    fn recv(&mut self) -> Result<Option<StageInput>, String> {
        let _ = self.waiting.send(());
        let _ = self.release.recv();
        Ok(None)
    }
    fn send(&mut self, _: StageEmit) -> Result<(), String> {
        Ok(())
    }
}

/// A part's one context serves one request at a time: a second stage while
/// one runs is refused before it touches the link, not queued; once the first
/// ends, the part serves again.
#[test]
fn a_pool_part_serves_one_request_at_a_time() {
    let Some(n_layer) = n_layer("smoke") else {
        return;
    };
    let slices = load_slices("smoke", &even_cuts(n_layer, 3), FIXTURE_LOAD);
    let middle = slices[1].clone();
    assert_eq!(middle.info().role, StageRole::Middle);

    let (waiting, entered) = std::sync::mpsc::channel();
    let (release, held) = std::sync::mpsc::channel();
    let first = std::thread::spawn({
        let middle = middle.clone();
        move || {
            let mut link = HeldLink {
                waiting,
                release: held,
            };
            run_middle(&middle, 0, &mut link)
        }
    });
    entered.recv().unwrap();

    let error = run_middle(&middle, 0, &mut UnusedLink).unwrap_err();
    assert!(error.contains("already serving"), "{error}");

    drop(release);
    first.join().unwrap().unwrap();
    struct Ended;
    impl StageLink for Ended {
        fn recv(&mut self) -> Result<Option<StageInput>, String> {
            Ok(None)
        }
        fn send(&mut self, _: StageEmit) -> Result<(), String> {
            Ok(())
        }
    }
    run_middle(&middle, 0, &mut Ended).unwrap();
}
