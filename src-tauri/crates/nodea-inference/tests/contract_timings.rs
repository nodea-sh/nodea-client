//! Timings on the terminal message (timings_v1): how long the node took to
//! read the prompt and to generate the reply, so the backend can learn each
//! node's speed.

mod support;

use nodea_inference::proto::ChatCompletionRequest;
use nodea_inference::{LoadOptions, Model};
use support::*;
use tokio_util::sync::CancellationToken;

fn own(lanes: u32) -> Option<Model> {
    let path = model_path("smoke")?;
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

fn document(max_tokens: u32) -> ChatCompletionRequest {
    let text = "The harbour is quiet in the morning. ".repeat(150);
    req(&format!(
        r#"{{"messages":[{{"role":"user","content":"{text} Summarise this."}}],"max_tokens":{max_tokens},"temperature":0}}"#
    ))
}

/// (prompt_ms, decode_ms) of a finished request.
fn timings(run: &Run) -> (u32, u32) {
    let usage = run.usage();
    (
        usage.prompt_ms.expect("prompt_ms is set"),
        usage.decode_ms.expect("decode_ms is set"),
    )
}

#[test]
fn the_last_message_reports_prompt_and_decode_times() {
    let Some(model) = own(1) else {
        return;
    };
    let request = document(16);

    let answer = run(&model, &request);

    assert_invariants(&request, &answer);
    let (prompt_ms, decode_ms) = timings(&answer);
    assert!(prompt_ms > 0, "a 1,000-token prompt took 0 ms");
    assert!(answer.usage().completion_tokens > 1);
    assert!(
        u128::from(prompt_ms + decode_ms) <= answer.elapsed.as_millis() + 1,
        "{prompt_ms} + {decode_ms} ms over the {:?} the request took",
        answer.elapsed
    );
}

/// A prompt read from the prefix cache takes less time to read: the time is
/// what this request cost, not a fixed rate.
#[test]
fn a_cached_prompt_reports_less_prompt_time() {
    let Some(model) = own(1) else {
        return;
    };
    let request = document(4);

    let first = run(&model, &request);
    let again = run(&model, &request);

    assert_invariants(&request, &again);
    assert!(again.usage().cached_tokens.unwrap_or(0) > 0);
    assert!(
        timings(&again).0 < timings(&first).0,
        "cached {} ms, uncached {} ms",
        timings(&again).0,
        timings(&first).0
    );
}

#[test]
fn requests_on_several_lanes_report_their_times() {
    let Some(model) = own(2) else {
        return;
    };
    let reqs = vec![document(8), document(12)];
    let cancels: Vec<_> = reqs.iter().map(|_| CancellationToken::new()).collect();

    let runs = run_concurrently(&model, &reqs, &cancels, |_, _| {});

    for (request, answer) in reqs.iter().zip(&runs) {
        assert_invariants(request, answer);
        let (_, decode_ms) = timings(answer);
        assert!(decode_ms > 0);
    }
}
