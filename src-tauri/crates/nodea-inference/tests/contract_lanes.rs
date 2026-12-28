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

/// Task 4.8 (Q2): requests that run together share each decode batch, which
/// groups the arithmetic differently, so a greedy answer may take another
/// close word partway through (accepted). Each is still a whole answer; a
/// request alone answers exactly as before.
#[test]
fn concurrent_greedy_answers_are_whole_and_alone_ones_unchanged() {
    for name in ["smoke", "tools"] {
        let Some(model) = load(name, 4) else {
            continue;
        };
        let reqs = questions();
        let alone: Vec<String> = reqs.iter().map(|r| run(&model, r).text(0)).collect();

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

        let again: Vec<String> = reqs.iter().map(|r| run(&model, r).text(0)).collect();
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
    // 2,600 + 300 and 1,500 + 4 do not fit 4,096 cells together. The first
    // cannot stop early (its end tokens are banned), so the second would
    // stream while it runs if it did not wait.
    let first = req(&format!(
        r#"{{"messages":[{{"role":"user","content":"{}"}}],"max_tokens":300,"temperature":0,
        "logit_bias":{{"0":-100,"1":-100,"2":-100}}}}"#,
        "word ".repeat(2600)
    ));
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
