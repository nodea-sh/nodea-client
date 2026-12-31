//! The prefix cache: a whole model keeps its KV cache between requests and
//! reads only what a prompt adds to the start it shares with the one before.
//! Reused cells were computed in other batches than a fresh model's, so a greedy
//! answer may now and then take another close word (accepted). The prompts here
//! are ones whose answer stays the same, so a wrong cache shows.

mod support;

use nodea_inference::proto::ChatCompletionRequest;
use nodea_inference::{request, ContextSize, GenerationOutcome, LoadOptions, Model};
use support::{assert_invariants, model_path, req, rt, run, run_with, Run, FIXTURE_LOAD};
use tokio_util::sync::CancellationToken;

/// A model of the test's own, so no other test's request lands in its cache
/// between two of this test's.
fn own(name: &str) -> Option<Model> {
    let path = model_path(name)?;
    Some(rt().block_on(Model::load(&path, FIXTURE_LOAD)).unwrap())
}

/// `request` on a model that has served nothing before it.
fn fresh(name: &str, request: &ChatCompletionRequest) -> Run {
    let answer = run(&own(name).unwrap(), request);
    assert_invariants(request, &answer);
    assert_eq!(cached(&answer), 0, "a fresh model has nothing cached");
    answer
}

fn cached(run: &Run) -> u32 {
    run.usage()
        .cached_tokens
        .expect("a whole model reports cached_tokens")
}

/// `request` on `model`, checked, with the prompt tokens it ran.
fn served(model: &Model, request: &ChatCompletionRequest) -> (Run, u64) {
    let before = model.prefilled_tokens();
    let answer = run(model, request);
    assert_invariants(request, &answer);
    (answer, model.prefilled_tokens() - before)
}

fn assert_same_answer(reused: &Run, fresh: &Run) {
    assert!(reused.error().is_none(), "{:?}", reused.error());
    assert_eq!(
        reused.text(0),
        fresh.text(0),
        "the cache changed the answer"
    );
    assert_eq!(reused.finish_reason(0), fresh.finish_reason(0));
    assert_eq!(reused.tool_calls(0), fresh.tool_calls(0));
    assert_eq!(reused.usage().prompt_tokens, fresh.usage().prompt_tokens);
    assert_eq!(
        reused.usage().completion_tokens,
        fresh.usage().completion_tokens
    );
}

/// A system prompt of about two prefill batches (512 tokens each), so a
/// shared start ends inside a batch.
fn notes() -> String {
    (1..=40)
        .map(|i| {
            format!(
                "Note {i}: row {i} of the harbour panels was inspected on day {i} and \
                 cleaned on day {}.\n",
                i + 3
            )
        })
        .collect()
}

fn chat(messages: serde_json::Value) -> ChatCompletionRequest {
    // Long enough an answer for a numerical difference in the cache to show.
    req(&serde_json::json!({"messages": messages, "max_tokens": 48, "temperature": 0}).to_string())
}

fn first_question() -> serde_json::Value {
    serde_json::json!([
        {"role": "system", "content": notes()},
        {"role": "user", "content": "When was row 3 cleaned?"},
    ])
}

fn follow_up() -> serde_json::Value {
    let mut messages = first_question();
    messages.as_array_mut().unwrap().extend([
        serde_json::json!({"role": "assistant", "content": "Row 3 was cleaned on day 6."}),
        serde_json::json!({"role": "user", "content": "And row 17?"}),
    ]);
    messages
}

#[test]
fn a_longer_prompt_reuses_the_shared_start() {
    let Some(model) = own("smoke") else { return };
    let (a, b) = (chat(first_question()), chat(follow_up()));

    let (first, _) = served(&model, &a);
    let (reused, ran) = served(&model, &b);

    // The first prompt is the start of the second: all of it is reused.
    assert!(cached(&reused) >= first.usage().prompt_tokens);
    assert_eq!(
        ran,
        u64::from(reused.usage().prompt_tokens - cached(&reused))
    );
    assert_same_answer(&reused, &fresh("smoke", &b));
}

/// Most chats are shorter than one prefill batch.
#[test]
fn a_short_conversation_reuses_its_history() {
    let Some(model) = own("smoke") else { return };
    let ask = serde_json::json!([{"role": "user", "content": "Name a colour."}]);
    let mut next = ask.clone();
    next.as_array_mut().unwrap().extend([
        serde_json::json!({"role": "assistant", "content": "Blue."}),
        serde_json::json!({"role": "user", "content": "Name another one."}),
    ]);
    let (a, b) = (chat(ask), chat(next));

    let (first, _) = served(&model, &a);
    let (reused, _) = served(&model, &b);

    assert!(reused.usage().prompt_tokens < 512);
    assert!(cached(&reused) >= first.usage().prompt_tokens);
    assert_same_answer(&reused, &fresh("smoke", &b));
}

#[test]
fn a_shorter_prompt_reuses_what_it_shares() {
    let Some(model) = own("smoke") else { return };
    let (long, short) = (chat(follow_up()), chat(first_question()));

    served(&model, &long);
    let (reused, ran) = served(&model, &short);

    // Its last token runs again, for the logits.
    assert_eq!(cached(&reused), reused.usage().prompt_tokens - 1);
    assert_eq!(ran, 1);
    assert_same_answer(&reused, &fresh("smoke", &short));
}

#[test]
fn a_prompt_diverging_midway_reuses_up_to_there() {
    let Some(model) = own("smoke") else { return };
    let a = chat(first_question());
    let b = chat(serde_json::json!([
        {"role": "system", "content": notes()},
        {"role": "user", "content": "Which row was inspected on day 12?"},
    ]));

    served(&model, &a);
    let (reused, _) = served(&model, &b);

    // The system prompt is shared, the question is not.
    let read = reused.usage().prompt_tokens - cached(&reused);
    assert!((6..40).contains(&read), "read {read} tokens");
    assert_same_answer(&reused, &fresh("smoke", &b));
}

#[test]
fn the_same_prompt_rereads_only_its_last_token() {
    let Some(model) = own("smoke") else { return };
    let a = chat(first_question());

    let (first, _) = served(&model, &a);
    let (again, ran) = served(&model, &a);

    // Its last token runs again, for the logits.
    assert_eq!(cached(&again), again.usage().prompt_tokens - 1);
    assert_eq!(ran, 1);
    assert_same_answer(&again, &first);
    assert_same_answer(&again, &fresh("smoke", &a));
}

#[test]
fn a_tool_conversation_reuses_its_history() {
    let Some(model) = own("tools") else { return };
    let tools = serde_json::json!([{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}]);
    let request = |messages: serde_json::Value| {
        req(
            &serde_json::json!({"messages": messages, "tools": tools, "tool_choice": "auto",
                                "max_tokens": 48, "temperature": 0})
            .to_string(),
        )
    };
    let ask = serde_json::json!([
        {"role": "system", "content": notes()},
        {"role": "user", "content": "What is the weather in Oslo?"},
    ]);
    let mut answered = ask.clone();
    answered.as_array_mut().unwrap().extend([
        serde_json::json!({"role": "assistant", "content": "", "tool_calls": [{"id": "call_0",
            "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}}]}),
        serde_json::json!({"role": "tool", "tool_call_id": "call_0",
            "content": "{\"temperature_c\": 4, \"sky\": \"snow\"}"}),
    ]);
    let (a, b) = (request(ask), request(answered));

    let (first, _) = served(&model, &a);
    let (reused, _) = served(&model, &b);

    // All but the end of the first prompt, where the template opens a reply.
    assert!(cached(&reused) + 16 >= first.usage().prompt_tokens);
    assert_same_answer(&reused, &fresh("tools", &b));
}

#[test]
fn nothing_is_reused_after_a_cancel() {
    let Some(model) = own("smoke") else { return };
    let a = req(
        &serde_json::json!({"messages": first_question(), "max_tokens": 200,
                                    "temperature": 0})
        .to_string(),
    );
    let cancel = CancellationToken::new();
    let stopped = run_with(&model, &a, &cancel, {
        let cancel = cancel.clone();
        move |_| cancel.cancel()
    });
    assert_eq!(stopped.outcome, Ok(GenerationOutcome::Cancelled));

    let b = chat(follow_up());
    let (after, ran) = served(&model, &b);

    assert_eq!(cached(&after), 0);
    assert_eq!(ran, u64::from(after.usage().prompt_tokens));
    assert_same_answer(&after, &fresh("smoke", &b));
}

#[test]
fn nothing_is_reused_after_a_failed_request() {
    let Some(model) = own("smoke") else { return };
    let a = req(
        &serde_json::json!({"messages": first_question(), "max_tokens": 200,
                                    "temperature": 0})
        .to_string(),
    );
    // The consumer fails on the first update, as a broken stream to the
    // backend does.
    let failed = rt().block_on(model.generate_streaming(
        &request::chat_turns(&a),
        &request::generation_options(&a),
        &CancellationToken::new(),
        |_| Err("the stream broke".to_string()),
    ));
    assert!(failed.is_err());

    let b = chat(follow_up());
    let (after, ran) = served(&model, &b);

    assert_eq!(cached(&after), 0);
    assert_eq!(ran, u64::from(after.usage().prompt_tokens));
    assert_same_answer(&after, &fresh("smoke", &b));
}

#[test]
fn nothing_is_reused_after_a_resize() {
    // A floor below the loaded size, so the context can shrink.
    let Some(path) = model_path("smoke") else {
        return;
    };
    let load = LoadOptions {
        n_ctx: ContextSize::Fit {
            min: 512,
            budget_mb: None,
        },
        ..FIXTURE_LOAD
    };
    let model = rt().block_on(Model::load(&path, load)).unwrap();
    let loaded = model.n_ctx();
    let long = chat(first_question());
    let short = req(
        r#"{"messages":[{"role":"system","content":"You answer briefly."},
        {"role":"user","content":"Name a colour."}],"max_tokens":8,"temperature":0}"#,
    );
    let expected = fresh("smoke", &long);

    served(&model, &long);
    assert!(rt().block_on(model.resize_context(1)).unwrap() < loaded);
    let (shrunk, _) = served(&model, &short);
    assert_eq!(cached(&shrunk), 0, "the shrunk context starts empty");

    assert_eq!(
        rt().block_on(model.resize_context(u32::MAX)).unwrap(),
        loaded
    );
    served(&model, &long);
    assert_eq!(rt().block_on(model.resize_context(1)).unwrap(), 512);
    assert_eq!(
        rt().block_on(model.resize_context(u32::MAX)).unwrap(),
        loaded
    );
    // The long prompt was cached before the resizes: none of it is left.
    let (grown, ran) = served(&model, &long);
    assert_eq!(cached(&grown), 0, "the grown context starts empty");
    assert_eq!(ran, u64::from(grown.usage().prompt_tokens));
    assert_same_answer(&grown, &expected);
}

#[test]
fn n_choices_read_the_prompt_once() {
    let Some(model) = own("smoke") else { return };
    let three = req(
        &serde_json::json!({"messages": first_question(), "max_tokens": 8,
                                        "temperature": 0, "n": 3})
        .to_string(),
    );

    let (answer, ran) = served(&model, &three);

    // The first choice reads the prompt; each later one only its last token.
    assert_eq!(ran, u64::from(answer.usage().prompt_tokens + 2));
    assert_eq!(
        cached(&answer),
        0,
        "the request's prompt was read once, in full"
    );
    let one = req(
        &serde_json::json!({"messages": first_question(), "max_tokens": 8,
                                      "temperature": 0})
        .to_string(),
    );
    let expected = fresh("smoke", &one);
    for choice in 0..3 {
        assert_eq!(answer.text(choice), expected.text(0), "choice {choice}");
    }
}

/// `b` on a hybrid model that has served `before`: what it did not take from a
/// checkpoint, it read. That a checkpoint leaves the reply as it was is checked
/// in `lanes`, against a full read in the same chunks: a fresh model reads in
/// others, which on some machines changes a close word.
fn after_on_hybrid(before: &[ChatCompletionRequest], b: &ChatCompletionRequest) -> Option<Run> {
    let model = own("lfm2")?;
    for request in before {
        served(&model, request);
    }
    let (reused, ran) = served(&model, b);
    assert_eq!(
        ran,
        u64::from(reused.usage().prompt_tokens - cached(&reused))
    );
    assert_eq!(reused.outcome, Ok(GenerationOutcome::Completed));
    Some(reused)
}

/// A hybrid model's running state cannot be cut back to any shared start, only
/// to a checkpoint: here, the end of the last turn's history.
#[test]
fn a_hybrid_model_continues_a_conversation_from_its_history() {
    let (a, b) = (chat(first_question()), chat(follow_up()));
    let Some(reused) = after_on_hybrid(std::slice::from_ref(&a), &b) else {
        return;
    };

    let first = fresh("lfm2", &a).usage().prompt_tokens;
    // All but the marker that opened the first reply.
    assert!(
        (first - 8..first).contains(&cached(&reused)),
        "reused {} of {first}",
        cached(&reused)
    );
}

#[test]
fn a_hybrid_model_rereads_only_an_edited_last_message() {
    let mut edited = follow_up();
    edited[3]["content"] = "And row 21, was it cleaned later than row 3?".into();
    let (a, b) = (chat(first_question()), chat(follow_up()));
    let Some(reused) = after_on_hybrid(&[a.clone(), b], &chat(edited)) else {
        return;
    };

    // The second turn kept the first turn's checkpoint.
    let first = fresh("lfm2", &a).usage().prompt_tokens;
    assert!(cached(&reused) >= first - 8, "reused {}", cached(&reused));
}

#[test]
fn a_hybrid_model_shares_a_system_prompt_with_a_new_chat() {
    let a = chat(first_question());
    let b = chat(serde_json::json!([
        {"role": "system", "content": notes()},
        {"role": "user", "content": "Which row was inspected on day 12?"},
    ]));
    let Some(reused) = after_on_hybrid(&[a], &b) else {
        return;
    };

    // The system prompt is shared, the question is not.
    let read = reused.usage().prompt_tokens - cached(&reused);
    assert!((6..40).contains(&read), "read {read} tokens");
}

#[test]
fn a_hybrid_model_reads_a_prompt_once_for_n_choices() {
    let Some(model) = own("lfm2") else { return };
    let request = |n: u32| {
        req(
            &serde_json::json!({"messages": first_question(), "max_tokens": 8,
                                "temperature": 0, "n": n})
            .to_string(),
        )
    };

    let (answer, ran) = served(&model, &request(3));

    // Each later choice reads only the marker that opens the reply.
    let prompt = u64::from(answer.usage().prompt_tokens);
    assert!((prompt + 2..prompt + 16).contains(&ran), "ran {ran}");
    let expected = fresh("lfm2", &request(1));
    for choice in 0..3 {
        assert_eq!(answer.text(choice), expected.text(0), "choice {choice}");
    }
}

#[test]
fn a_hybrid_model_drops_its_checkpoints_after_a_cancel() {
    let Some(model) = own("lfm2") else { return };
    served(&model, &chat(first_question()));
    let cancel = CancellationToken::new();
    let stopped = run_with(&model, &chat(follow_up()), &cancel, {
        let cancel = cancel.clone();
        move |_| cancel.cancel()
    });
    assert_eq!(stopped.outcome, Ok(GenerationOutcome::Cancelled));

    let (after, ran) = served(&model, &chat(follow_up()));

    assert_eq!(cached(&after), 0);
    assert_eq!(ran, u64::from(after.usage().prompt_tokens));
}

#[test]
fn a_hybrid_model_drops_its_checkpoints_on_a_resize() {
    let Some(path) = model_path("lfm2") else {
        return;
    };
    let load = LoadOptions {
        n_ctx: ContextSize::Fit {
            min: 2048,
            budget_mb: None,
        },
        ..FIXTURE_LOAD
    };
    let model = rt().block_on(Model::load(&path, load)).unwrap();
    let loaded = model.n_ctx();
    served(&model, &chat(first_question()));
    assert!(rt().block_on(model.resize_context(1)).unwrap() < loaded);

    let (after, _) = served(&model, &chat(follow_up()));

    assert_eq!(cached(&after), 0, "the resized context starts empty");
}
