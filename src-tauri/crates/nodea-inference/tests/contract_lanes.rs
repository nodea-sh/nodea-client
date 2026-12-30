//! Several requests on one model at once (lanes_v1).

mod support;

use nodea_inference::proto::ChatCompletionRequest;
use nodea_inference::{GenerationOutcome, LoadOptions, Model};
use std::sync::Mutex;
use support::*;
use tokio_util::sync::CancellationToken;

/// `name` loaded with `lanes` lanes over the fixture context.
fn load(name: &str, lanes: u32) -> Option<Model> {
    let path = model_path(name)?;
    Some(
        rt().block_on(Model::load(
            &path,
            LoadOptions {
                lanes: Some(lanes),
                ..FIXTURE_LOAD
            },
        ))
        .unwrap(),
    )
}

fn question(topic: &str, max_tokens: u32) -> ChatCompletionRequest {
    req(&format!(
        r#"{{"messages":[{{"role":"user","content":"Write two sentences about {topic}."}}],"max_tokens":{max_tokens},"temperature":0}}"#
    ))
}

fn questions() -> Vec<ChatCompletionRequest> {
    ["the sea", "mountains", "bread", "rain"]
        .iter()
        .map(|topic| question(topic, 24))
        .collect()
}

fn fresh(n: usize) -> Vec<CancellationToken> {
    (0..n).map(|_| CancellationToken::new()).collect()
}

/// Whether some request streamed a message while another had already
/// started and not yet finished: the requests ran at the same time.
fn overlapped(events: &[(usize, bool)]) -> bool {
    let mut open = std::collections::HashSet::new();
    for &(i, last) in events {
        if open.iter().any(|&j| j != i) {
            return true;
        }
        if last {
            open.remove(&i);
        } else {
            open.insert(i);
        }
    }
    false
}

fn run_recording(model: &Model, reqs: &[ChatCompletionRequest]) -> (Vec<Run>, bool) {
    let events = Mutex::new(Vec::new());
    let runs = run_concurrently(model, reqs, &fresh(reqs.len()), |i, message| {
        events.lock().unwrap().push((i, message.last));
    });
    let overlapped = overlapped(&events.lock().unwrap());
    (runs, overlapped)
}

#[test]
fn requests_on_several_lanes_run_together() {
    let Some(model) = load("smoke", 4) else {
        return;
    };
    let reqs = questions();

    let (runs, overlapped) = run_recording(&model, &reqs);

    for (req, run) in reqs.iter().zip(&runs) {
        assert_invariants(req, run);
        assert_eq!(run.outcome, Ok(GenerationOutcome::Completed));
        assert!(!run.text(0).is_empty());
    }
    assert!(overlapped, "the requests ran one after another");
}

#[test]
fn a_model_reports_its_lanes() {
    let Some(model) = load("smoke", 4) else {
        return;
    };
    assert_eq!(model.lanes(), 4);
    assert_eq!(model.info().lanes, Some(4));

    // The fixture context is under 16,384 tokens: one lane.
    let Some(model) = support::model("smoke") else {
        return;
    };
    assert_eq!(model.lanes(), 1);
}

/// Empty every lane's cache: a cancelled request leaves nothing behind, and
/// these hold all the lanes at once.
fn empty_caches(model: &Model) {
    let n = model.lanes() as usize;
    let reqs: Vec<_> = (0..n)
        .map(|i| {
            req(&format!(
                r#"{{"messages":[{{"role":"user","content":"Count from {i}."}}],"max_tokens":400,"temperature":0,"include_reasoning":true,"logit_bias":{{"0":-100,"2":-100}}}}"#
            ))
        })
        .collect();
    let cancels = fresh(n);
    let started = Mutex::new(std::collections::HashSet::new());
    let runs = run_concurrently(model, &reqs, &cancels, |i, _| {
        let mut started = started.lock().unwrap();
        started.insert(i);
        if started.len() == n {
            cancels.iter().for_each(CancellationToken::cancel);
        }
    });
    for run in runs {
        assert_eq!(run.outcome, Ok(GenerationOutcome::Cancelled));
    }
}

/// `req` alone on `model`, with nothing cached.
fn answer_alone(model: &Model, req: &ChatCompletionRequest) -> String {
    empty_caches(model);
    let answer = run(model, req);
    assert_eq!(cached(&answer), 0);
    answer.text(0)
}

/// Task 4.8 (Q2): requests that run together share each decode batch, which
/// groups the arithmetic differently, so a greedy answer may take another
/// close word partway through (accepted). Each is still a whole answer; a
/// request alone, with nothing cached, answers exactly as before.
#[test]
fn concurrent_greedy_answers_are_whole_and_alone_ones_unchanged() {
    for name in ["smoke", "tools"] {
        let Some(model) = load(name, 4) else {
            continue;
        };
        let reqs = questions();
        let alone: Vec<String> = reqs.iter().map(|r| answer_alone(&model, r)).collect();

        let (together, _) = run_recording(&model, &reqs);

        let mut differ = 0;
        for (i, (alone, together)) in alone.iter().zip(&together).enumerate() {
            assert_invariants(&reqs[i], together);
            assert_eq!(together.outcome, Ok(GenerationOutcome::Completed));
            assert!(together.usage().completion_tokens > 0, "{name} request {i}");
            if *alone != together.text(0) {
                differ += 1;
            }
        }
        eprintln!("{name}: {differ} of {} answers differ together", reqs.len());

        let again: Vec<String> = reqs.iter().map(|r| answer_alone(&model, r)).collect();
        assert_eq!(again, alone, "{name}: a request alone changed");
    }
}

fn words(n: usize, max_tokens: u32) -> ChatCompletionRequest {
    req(&format!(
        r#"{{"messages":[{{"role":"user","content":"{}"}}],"max_tokens":{max_tokens},"temperature":0}}"#,
        "word ".repeat(n)
    ))
}

/// Lanes share one pool of KV cells: one request may use the whole context.
#[test]
fn one_request_may_use_the_whole_context() {
    let Some(model) = load("smoke", 4) else {
        return;
    };
    // Some 1,500 tokens: over a quarter of the fixture context.
    let long = words(1500, 4);

    let answer = run(&model, &long);

    assert_invariants(&long, &answer);
    assert!(answer.error().is_none(), "{:?}", answer.error());
}

/// Requests that set no `max_tokens` reserve a fair share of the pool, so
/// they still run together.
#[test]
fn requests_without_max_tokens_run_together() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let model = rt()
        .block_on(Model::load(
            &path,
            LoadOptions {
                n_ctx: nodea_inference::ContextSize::Fixed(8192),
                lanes: Some(2),
                ..FIXTURE_LOAD
            },
        ))
        .unwrap();
    let ask = |topic: &str| {
        req(&format!(
            r#"{{"messages":[{{"role":"user","content":"Write one sentence about {topic}."}}],"temperature":0}}"#
        ))
    };
    let reqs = vec![ask("the sea"), ask("bread")];

    let (runs, overlapped) = run_recording(&model, &reqs);

    for (req, run) in reqs.iter().zip(&runs) {
        assert_invariants(req, run);
        assert!(run.error().is_none(), "{:?}", run.error());
    }
    assert!(overlapped, "the requests ran one after another");
}

/// A request starts only when the cells it reserves (its prompt and
/// `max_tokens`) are free; until then it waits, and then runs.
#[test]
fn a_request_whose_cells_are_not_free_waits_and_then_runs() {
    let Some(model) = load("smoke", 2) else {
        return;
    };
    // The first reserves its short prompt and 3,500 tokens, so a second of
    // 1,500 + 4 does not fit 4,096 cells beside it. Its prompt is short and
    // it ends on its own after a few dozen tokens: the wait is short even on
    // a slow machine, yet without it the second would stream meanwhile.
    let first = question("the sea", 3500);
    let reqs = vec![first, words(1500, 4)];

    let (runs, overlapped) = run_recording(&model, &reqs);

    for (req, run) in reqs.iter().zip(&runs) {
        assert_invariants(req, run);
        assert!(run.error().is_none(), "{:?}", run.error());
    }
    assert!(!overlapped, "the second started before its cells were free");
}

#[test]
fn cancelling_one_request_leaves_the_others_alone() {
    let Some(model) = load("smoke", 4) else {
        return;
    };
    let reqs: Vec<_> = questions().into_iter().take(3).collect();

    let cancels = fresh(3);
    let runs = run_concurrently(&model, &reqs, &cancels, |i, _| {
        if i == 1 {
            cancels[1].cancel();
        }
    });

    assert_eq!(runs[1].outcome, Ok(GenerationOutcome::Cancelled));
    for i in [0, 2] {
        assert_invariants(&reqs[i], &runs[i]);
        assert_eq!(runs[i].outcome, Ok(GenerationOutcome::Completed));
        assert!(!runs[i].text(0).is_empty(), "request {i}");
    }
}

#[test]
fn a_full_queue_is_answered_overloaded_with_when_to_retry() {
    let Some(model) = load("smoke", 1) else {
        return;
    };
    // One long request holds the only lane; the queue holds eight more.
    let mut reqs = vec![question("the history of every ocean", 400)];
    reqs.extend((0..10).map(|i| question(&format!("the number {i}"), 4)));

    let runs = run_concurrently(&model, &reqs, &fresh(reqs.len()), |_, _| {});

    let overloaded: Vec<_> = runs
        .iter()
        .zip(&reqs)
        .filter(|(run, _)| {
            run.outcome
                .as_ref()
                .is_err_and(|e| e.code == Some("overloaded"))
        })
        .collect();
    assert!(!overloaded.is_empty(), "no request was refused");
    for (run, req) in overloaded {
        assert_invariants(req, run);
        let last = run.messages.last().unwrap();
        assert_eq!(last.error_code.as_deref(), Some("overloaded"));
        assert!(last.retry_after_ms.is_some_and(|ms| ms >= 1000));
    }
    assert_eq!(runs[0].outcome, Ok(GenerationOutcome::Completed));
}

/// A conversation's second turn, after its first turn's reply.
fn second_turn(first: &ChatCompletionRequest, reply: &str) -> ChatCompletionRequest {
    let mut next = first.clone();
    let assistant = req(&format!(
        r#"{{"messages":[{{"role":"assistant","content":{}}},{{"role":"user","content":"And one more."}}]}}"#,
        serde_json::Value::from(reply)
    ));
    next.messages.extend(assistant.messages);
    next
}

#[test]
fn each_lane_keeps_its_own_conversation() {
    let Some(model) = load("smoke", 2) else {
        return;
    };
    // Two conversations, each with a system prompt of over one 512-token
    // batch. The second turns come in the other order, so taking the lane
    // used least recently would put each on the other's cache.
    let conversation = |topic: &str| {
        let system = format!("You are an expert on {topic}. ").repeat(80);
        req(&format!(
            r#"{{"messages":[{{"role":"system","content":"{system}"}},{{"role":"user","content":"Say something about {topic}."}}],"max_tokens":8,"temperature":0}}"#
        ))
    };
    let (a, b) = (conversation("ships"), conversation("trees"));

    let a1 = run(&model, &a);
    let b1 = run(&model, &b);
    let b2 = run(&model, &second_turn(&b, &b1.text(0)));
    let a2 = run(&model, &second_turn(&a, &a1.text(0)));

    for run in [&a2, &b2] {
        assert!(
            run.usage().cached_tokens.unwrap_or(0) >= 512,
            "a second turn reused {:?} tokens",
            run.usage().cached_tokens
        );
    }
}

/// Every prompt starts with the same few template tokens. That much in
/// common must not give a new conversation another one's lane.
#[test]
fn a_new_conversation_leaves_the_others_their_caches() {
    let Some(model) = load("smoke", 2) else {
        return;
    };
    let a = req(&format!(
        r#"{{"messages":[{{"role":"user","content":"{}"}}],"max_tokens":8,"temperature":0}}"#,
        "Ships cross the sea. ".repeat(20)
    ));

    let a1 = run(&model, &a);
    let b = words(200, 4);
    assert_invariants(&b, &run(&model, &b));
    let a2 = run(&model, &second_turn(&a, &a1.text(0)));

    assert!(
        cached(&a2) >= a1.usage().prompt_tokens,
        "the second turn reused {} of {} tokens",
        cached(&a2),
        a1.usage().prompt_tokens
    );
    // Nor does one that takes a used lane keep those tokens: their cells may
    // be far into the pool, which every step reads up to.
    assert_eq!(cached(&run(&model, &question("the moon", 4))), 0);
}

/// Nor when the conversations are so short that those tokens are most of
/// their prompts.
#[test]
fn a_new_short_conversation_leaves_a_short_one_its_cache() {
    let Some(model) = load("smoke", 2) else {
        return;
    };
    let a = question("the sea", 60);

    let a1 = run(&model, &a);
    let b = run(&model, &question("the moon", 4));
    let a2 = run(&model, &second_turn(&a, &a1.text(0)));

    assert_eq!(cached(&b), 0);
    assert!(
        cached(&a2) >= a1.usage().prompt_tokens,
        "the second turn reused {} of {} tokens",
        cached(&a2),
        a1.usage().prompt_tokens
    );
}

/// Nor may it make a request wait for, or share, another one's prompt.
#[test]
fn unrelated_requests_sent_together_share_nothing() {
    let Some(model) = load("smoke", 2) else {
        return;
    };
    let reqs = vec![words(1200, 24), question("the sea", 8)];

    let (runs, _) = run_recording(&model, &reqs);

    for (req, run) in reqs.iter().zip(&runs) {
        assert_invariants(req, run);
        assert_eq!(cached(run), 0);
    }
}

#[test]
fn a_hybrid_model_serves_several_requests() {
    let Some(model) = load("lfm2", 2) else {
        return;
    };
    let reqs: Vec<_> = questions().into_iter().take(2).collect();

    let (runs, overlapped) = run_recording(&model, &reqs);

    for (req, run) in reqs.iter().zip(&runs) {
        assert_invariants(req, run);
        assert_eq!(run.outcome, Ok(GenerationOutcome::Completed));
    }
    assert!(overlapped, "the requests ran one after another");
}

/// A system prompt of some 2,300 tokens, then `question`. With `endless`
/// the end tokens are banned, so the request runs to `max_tokens`.
fn agent(question: &str, max_tokens: u32, endless: bool) -> ChatCompletionRequest {
    agent_of(190, question, max_tokens, endless)
}

/// `agent` with the system prompt's sentence `repeats` times, some 12
/// tokens each.
fn agent_of(
    repeats: usize,
    question: &str,
    max_tokens: u32,
    endless: bool,
) -> ChatCompletionRequest {
    let system = "You are a careful assistant on a ship. Answer briefly. ".repeat(repeats);
    let bias = if endless {
        r#","logit_bias":{"0":-100,"1":-100,"2":-100}"#
    } else {
        ""
    };
    req(&format!(
        r#"{{"messages":[{{"role":"system","content":"{system}"}},{{"role":"user","content":"{question}"}}],"max_tokens":{max_tokens},"temperature":0{bias}}}"#
    ))
}

fn cached(run: &Run) -> u32 {
    run.usage().cached_tokens.unwrap_or(0)
}

/// Phase 5: a request sent with another that has the same long start
/// waits for its prefill, then shares its cells while it runs; the answer
/// is the one it gives alone.
#[test]
fn a_prefix_held_by_a_running_request_is_shared() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let model = rt()
        .block_on(Model::load(
            &path,
            LoadOptions {
                n_ctx: nodea_inference::ContextSize::Fixed(16_384),
                lanes: Some(2),
                ..FIXTURE_LOAD
            },
        ))
        .unwrap();
    // One token: sampled from the prompt alone, never from a decode batch
    // shared with the other request.
    let second = agent("Name one sea.", 1, false);
    let reqs = vec![agent("Describe the ship.", 200, true), second.clone()];

    let (runs, overlapped) = run_recording(&model, &reqs);

    for (req, run) in reqs.iter().zip(&runs) {
        assert_invariants(req, run);
        assert!(run.error().is_none(), "{:?}", run.error());
    }
    assert!(overlapped, "the requests ran one after another");
    assert!(
        cached(&runs[1]) >= 1536,
        "the second reused {} tokens",
        cached(&runs[1])
    );
    assert_eq!(runs[1].text(0), run(&model, &second).text(0));
}

/// Phase 5: a cell two lanes share counts once, so two requests with the
/// same long start run together in a pool that cannot hold two copies.
#[test]
fn shared_cells_are_counted_once() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let model = rt()
        .block_on(Model::load(
            &path,
            LoadOptions {
                n_ctx: nodea_inference::ContextSize::Fixed(2048),
                lanes: Some(2),
                ..FIXTURE_LOAD
            },
        ))
        .unwrap();
    // Some 610 + 900 and 610 + 4 tokens: over the 2,048 cells twice, within
    // them once the 512-token start is shared. Short prompts, so the second
    // waits only briefly for the first's, even on a slow machine.
    let reqs = vec![
        agent_of(50, "Describe the ship.", 900, true),
        agent_of(50, "Name one sea.", 4, false),
    ];

    let (runs, overlapped) = run_recording(&model, &reqs);

    for (req, run) in reqs.iter().zip(&runs) {
        assert_invariants(req, run);
        assert!(run.error().is_none(), "{:?}", run.error());
    }
    assert!(cached(&runs[1]) >= 512, "reused {}", cached(&runs[1]));
    assert!(overlapped, "the second waited for cells it shares");
}

/// Phase 5 (Q3): a hybrid model's state cannot be cut back, so it never
/// shares a prefix.
#[test]
fn a_hybrid_model_never_shares_a_prefix() {
    let Some(path) = model_path("lfm2") else {
        return;
    };
    let model = rt()
        .block_on(Model::load(
            &path,
            LoadOptions {
                n_ctx: nodea_inference::ContextSize::Fixed(16_384),
                lanes: Some(2),
                ..FIXTURE_LOAD
            },
        ))
        .unwrap();
    let reqs = vec![
        agent("Describe the ship.", 8, false),
        agent("Name one sea.", 4, false),
    ];

    let (runs, _) = run_recording(&model, &reqs);

    for (req, run) in reqs.iter().zip(&runs) {
        assert_invariants(req, run);
        assert!(run.error().is_none(), "{:?}", run.error());
        assert_eq!(cached(run), 0);
    }
}
