//! Speculation: a reply that repeats text from its conversation drafts the
//! next tokens from it and checks them in one step. A draft token is kept
//! only while it is the token the model samples itself, so a greedy reply is
//! the reply it is without drafts (on the models and devices where a batch of
//! a few rows computes as one row does: Qwen3-0.6B on CPU and GPU).

mod support;

use nodea_inference::proto::ChatCompletionRequest;
use nodea_inference::{ContextSize, GenerationOutcome, LoadOptions, Model};
use support::*;
use tokio_util::sync::CancellationToken;

/// `name` with its own counters, on CPU, or on the GPU with `gpu`.
fn load(name: &str, lanes: u32, gpu: bool) -> Option<Model> {
    let path = model_path(name)?;
    Some(
        rt().block_on(Model::load(
            &path,
            LoadOptions {
                lanes: Some(lanes),
                n_gpu_layers: if gpu { u32::MAX } else { 0 },
                ..FIXTURE_LOAD
            },
        ))
        .unwrap(),
    )
}

const SOURCE: &str = r#"def total(items):
    result = 0
    for item in items:
        result = result + item.price * item.quantity
    return result


def cheapest(items):
    best = None
    for item in items:
        if best is None or item.price < best.price:
            best = item
    return best


def dearest(items):
    best = None
    for item in items:
        if best is None or item.price > best.price:
            best = item
    return best
"#;

/// Rewrite `SOURCE` with one change: a reply that is mostly its input.
fn copy_request(extra: &str) -> ChatCompletionRequest {
    let content = format!(
        "Rewrite this Python file, renaming the function `total` to `grand_total`. Reply with the whole file only.\n\n```python\n{SOURCE}```\n/no_think"
    );
    req(&format!(
        r#"{{"messages":[{{"role":"user","content":{}}}],"temperature":0{extra}}}"#,
        serde_json::Value::from(content)
    ))
}

/// What `req` drafted and kept on `model`, with the run.
fn counted(model: &Model, req: &ChatCompletionRequest) -> (Run, u64, u64) {
    let (drafted, accepted) = model.draft_tokens();
    let run = run(model, req);
    let (drafted_after, accepted_after) = model.draft_tokens();
    (run, drafted_after - drafted, accepted_after - accepted)
}

fn without_drafts(model: &Model, req: &ChatCompletionRequest) -> Run {
    model.set_speculation(false);
    let run = run(model, req);
    model.set_speculation(true);
    run
}

#[test]
fn a_reply_that_copies_its_input_keeps_drafted_tokens() {
    let Some(model) = load("tools", 1, false) else {
        return;
    };
    let request = copy_request(r#","max_tokens":400"#);

    let (answer, drafted, accepted) = counted(&model, &request);

    assert_invariants(&request, &answer);
    assert_eq!(answer.outcome, Ok(GenerationOutcome::Completed));
    assert!(answer.text(0).contains("grand_total"), "{}", answer.text(0));
    assert!(
        accepted * 2 >= drafted && accepted > 50,
        "{accepted} of {drafted} draft tokens kept"
    );
}

/// Each side has its own model: a prompt read again from the cache may take
/// another close word (accepted), whatever is drafted.
fn same_with_and_without_drafts(gpu: bool) {
    let (Some(model), Some(plain)) = (load("tools", 1, gpu), load("tools", 1, gpu)) else {
        return;
    };
    let request = copy_request(r#","max_tokens":400"#);

    let alone = without_drafts(&plain, &request);
    let (drafting, _, accepted) = counted(&model, &request);

    assert_invariants(&request, &drafting);
    assert!(accepted > 0, "nothing was drafted");
    assert_eq!(drafting.text(0), alone.text(0));
    assert_eq!(
        drafting.usage().completion_tokens,
        alone.usage().completion_tokens
    );
}

#[test]
fn greedy_replies_are_the_same_with_and_without_drafts_on_cpu() {
    same_with_and_without_drafts(false);
}

#[test]
fn greedy_replies_are_the_same_with_and_without_drafts_on_gpu() {
    same_with_and_without_drafts(true);
}

/// A list whose items start alike: drafts from the earlier items are often
/// wrong about the later ones.
fn list_request() -> ChatCompletionRequest {
    req(
        r#"{"messages":[{"role":"user","content":"List twelve fruits, one per line, each as: Fruit: <name> - colour: <colour> - taste: <taste>. /no_think"}],"max_tokens":300,"temperature":0}"#,
    )
}

/// The copy request's reply drafts wrong around the renamed function and at
/// its end. After each rejection the reply goes on as it does without drafts
/// (left-over cells would garble it), and so does the next request on the
/// same cache.
#[test]
fn a_rejected_draft_leaves_the_cache_as_if_never_drafted() {
    let Some(model) = load("tools", 1, false) else {
        return;
    };
    let Some(fresh) = load("tools", 1, false) else {
        return;
    };
    let request = copy_request(r#","max_tokens":400"#);
    let next = list_request();

    let (drafting, drafted, accepted) = counted(&model, &request);
    let after = without_drafts(&model, &next);

    assert_invariants(&request, &drafting);
    assert!(
        drafted > accepted,
        "no draft was rejected: {accepted} of {drafted}"
    );
    assert_eq!(drafting.text(0), without_drafts(&fresh, &request).text(0));
    assert_eq!(after.text(0), without_drafts(&fresh, &next).text(0));
}

#[test]
fn a_stop_or_max_tokens_inside_a_draft_ends_the_reply_at_the_same_token() {
    // Both serve the same requests in the same order, so each reply starts
    // from the same cache on both.
    let (Some(model), Some(plain)) = (load("tools", 1, false), load("tools", 1, false)) else {
        return;
    };
    for extra in [
        r#","max_tokens":77"#,
        r#","max_tokens":400,"stop":["cheapest(items)"]"#,
        r#","max_tokens":400"#,
    ] {
        let request = copy_request(extra);

        let alone = without_drafts(&plain, &request);
        let (drafting, _, accepted) = counted(&model, &request);

        assert_invariants(&request, &drafting);
        assert!(accepted > 0, "{extra}: nothing was drafted");
        assert_eq!(drafting.text(0), alone.text(0), "{extra}");
        assert_eq!(drafting.finish_reason(0), alone.finish_reason(0), "{extra}");
        assert_eq!(
            drafting.usage().completion_tokens,
            alone.usage().completion_tokens,
            "{extra}"
        );
    }
}

#[test]
fn structured_output_with_drafts_is_valid() {
    let Some(model) = load("tools", 1, false) else {
        return;
    };
    let request = req(
        r#"{"messages":[{"role":"user","content":"Give five people as JSON, each with a name, an age and a city. /no_think"}],
        "response_format":{"type":"json_schema","json_schema":{"name":"people","schema":{"type":"object","properties":{"people":{"type":"array","items":{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},"city":{"type":"string"}},"required":["name","age","city"]}}},"required":["people"]}}},
        "max_tokens":300,"temperature":0}"#,
    );

    let (answer, drafted, _) = counted(&model, &request);

    assert_invariants(&request, &answer);
    assert!(drafted > 0, "nothing was drafted");
    let value: serde_json::Value =
        serde_json::from_str(&answer.text(0)).unwrap_or_else(|e| panic!("{e}: {}", answer.text(0)));
    assert!(value["people"].is_array(), "{value}");
}

#[test]
fn a_tool_call_with_drafts_is_valid() {
    let Some(model) = load("tools", 1, false) else {
        return;
    };
    let content = format!(
        "Save this file as shop.py with the write_file tool, unchanged.\n\n```python\n{SOURCE}```\n/no_think"
    );
    let request = req(&format!(
        r#"{{"messages":[{{"role":"user","content":{}}}],
        "tools":[{{"type":"function","function":{{"name":"write_file","description":"Write a file","parameters":{{"type":"object","properties":{{"path":{{"type":"string"}},"content":{{"type":"string"}}}},"required":["path","content"]}}}}}}],
        "max_tokens":500,"temperature":0}}"#,
        serde_json::Value::from(content)
    ));

    let (answer, _, accepted) = counted(&model, &request);

    assert_invariants(&request, &answer);
    assert!(accepted > 0, "nothing was drafted");
    let calls = answer.tool_calls(0);
    assert_eq!(calls.len(), 1, "{:#?}", answer.messages);
    let arguments: serde_json::Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert!(
        arguments["content"]
            .as_str()
            .unwrap_or("")
            .contains("def cheapest"),
        "{arguments}"
    );
}

#[test]
fn two_replies_draft_together() {
    let Some(model) = load("tools", 2, false) else {
        return;
    };
    let reqs = vec![copy_request(r#","max_tokens":200"#), list_request()];

    let (drafted, _) = model.draft_tokens();
    let runs = run_concurrently(
        &model,
        &reqs,
        &[CancellationToken::new(), CancellationToken::new()],
        |_, _| {},
    );

    for (req, run) in reqs.iter().zip(&runs) {
        assert_invariants(req, run);
        assert_eq!(run.outcome, Ok(GenerationOutcome::Completed));
    }
    assert!(model.draft_tokens().0 > drafted, "nothing was drafted");
}

/// A context that ends 100 tokens into the copy: the last steps have no
/// cell for a draft, and a draft past the last cell would fail the step.
#[test]
fn a_reply_that_fills_the_context_drafts_only_into_free_cells() {
    let (Some(path), Some(fixture)) = (model_path("tools"), model("tools")) else {
        return;
    };
    let request = copy_request("");
    let prompt = fixture
        .tokenize(&render(&fixture, &request).prompt)
        .unwrap();
    let model = rt()
        .block_on(Model::load(
            &path,
            LoadOptions {
                n_ctx: ContextSize::Fixed(prompt.len() as u32 + 100),
                lanes: Some(1),
                ..FIXTURE_LOAD
            },
        ))
        .unwrap();

    let (answer, _, accepted) = counted(&model, &request);

    assert_invariants(&request, &answer);
    assert_eq!(answer.outcome, Ok(GenerationOutcome::Completed));
    assert_eq!(answer.finish_reason(0), "length");
    assert!(accepted > 0, "nothing was drafted");
}

#[test]
fn a_hybrid_model_never_drafts() {
    let Some(model) = load("lfm2", 1, false) else {
        return;
    };
    let request = copy_request(r#","max_tokens":200"#);

    let (answer, drafted, _) = counted(&model, &request);

    assert_invariants(&request, &answer);
    assert_eq!(drafted, 0);
}
