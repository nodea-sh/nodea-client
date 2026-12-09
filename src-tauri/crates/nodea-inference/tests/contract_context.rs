//! Context sizing and the one live context a whole model keeps (nodea #359).

mod support;

use nodea_inference::partial::gguf::read_header;
use nodea_inference::{ContextSize, LoadOptions, Model};
use std::path::Path;
use support::{assert_invariants, model_path, req, rt, run, run_with, FIXTURE_LOAD};
use tokio_util::sync::CancellationToken;

fn n_ctx_train(path: &Path) -> u32 {
    let header = read_header(path).unwrap();
    let arch = header.arch().unwrap().to_string();
    header.get_u32(&format!("{arch}.context_length")).unwrap()
}

fn load(path: &Path, n_ctx: ContextSize) -> Model {
    rt().block_on(Model::load(
        path,
        LoadOptions {
            n_ctx,
            ..FIXTURE_LOAD
        },
    ))
    .unwrap()
}

#[test]
fn a_fitted_context_stays_between_the_floor_and_the_trained_context() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let trained = n_ctx_train(&path);
    let model = load(
        &path,
        ContextSize::Fit {
            min: 1024,
            budget_mb: None,
        },
    );

    let n_ctx = model.info().n_ctx.unwrap();
    assert!((1024..=trained).contains(&n_ctx), "{n_ctx} of {trained}");
    assert!(n_ctx == trained || n_ctx.is_multiple_of(256), "{n_ctx}");
}

#[test]
fn a_budget_too_small_for_more_keeps_the_floor() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let model = load(
        &path,
        ContextSize::Fit {
            min: 1024,
            budget_mb: Some(1),
        },
    );

    assert_eq!(model.info().n_ctx, Some(1024));
}

#[test]
fn a_budget_limits_the_context() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let roomy = load(
        &path,
        ContextSize::Fit {
            min: 512,
            budget_mb: None,
        },
    );
    let roomy_ctx = roomy.info().n_ctx.unwrap();
    drop(roomy);
    // The smoke model's weights are ~100 MB; a budget a little over them
    // leaves room for some KV cache, not for the whole trained context.
    let tight = load(
        &path,
        ContextSize::Fit {
            min: 512,
            budget_mb: Some(160),
        },
    );
    let tight_ctx = tight.info().n_ctx.unwrap();

    assert!(tight_ctx < roomy_ctx, "{tight_ctx} vs {roomy_ctx}");
}

#[test]
fn a_fixed_context_is_kept() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let model = load(&path, ContextSize::Fixed(1536));
    assert_eq!(model.info().n_ctx, Some(1536));
}

#[test]
fn a_fixed_context_never_exceeds_the_trained_one() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let trained = n_ctx_train(&path);
    let model = load(&path, ContextSize::Fixed(trained * 2));
    assert_eq!(model.info().n_ctx, Some(trained));
}

/// Requests share one context, one after another: none sees what the one
/// before it left in the cache.
#[test]
fn requests_on_the_one_context_answer_as_on_a_fresh_model() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let story = req(
        r#"{"messages":[{"role":"user","content":"Tell me about the sea."}],
        "max_tokens":24,"temperature":0}"#,
    );
    let short =
        req(r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":12,"temperature":0}"#);

    let fresh_short = run(&load(&path, FIXTURE_LOAD.n_ctx), &short).text(0);

    let model = load(&path, FIXTURE_LOAD.n_ctx);
    let first = run(&model, &story);
    let second = run(&model, &short);
    let third = run(&model, &story);

    assert_invariants(&story, &first);
    assert_invariants(&short, &second);
    assert_eq!(
        second.text(0),
        fresh_short,
        "the shorter request saw the longer one's cache"
    );
    assert_eq!(third.text(0), first.text(0));
}

#[test]
fn a_cancelled_or_failed_request_leaves_the_context_usable() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let model = load(&path, ContextSize::Fixed(512));
    let short =
        req(r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":8,"temperature":0}"#);
    let expected = run(&model, &short).text(0);

    let cancel = CancellationToken::new();
    let long = req(
        r#"{"messages":[{"role":"user","content":"Write a long story."}],"max_tokens":200,"temperature":0}"#,
    );
    run_with(&model, &long, &cancel, {
        let cancel = cancel.clone();
        move |_| cancel.cancel()
    });
    assert_eq!(run(&model, &short).text(0), expected, "after a cancel");

    let too_long = req(&format!(
        r#"{{"messages":[{{"role":"user","content":"{}"}}],"max_tokens":4}}"#,
        "word ".repeat(1000)
    ));
    assert_eq!(
        run(&model, &too_long).error_code(),
        Some("context_length_exceeded")
    );
    assert_eq!(run(&model, &short).text(0), expected, "after a failure");
}

/// n > 1 runs its choices on the one context, the later ones reusing the
/// prompt the first left in the cache: a greedy request still gives every
/// choice the same text.
#[test]
fn every_choice_starts_from_an_empty_cache() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let model = load(&path, FIXTURE_LOAD.n_ctx);
    let request = req(
        r#"{"messages":[{"role":"user","content":"Name a colour."}],"max_tokens":8,"temperature":0,"n":3}"#,
    );

    let run = run(&model, &request);

    assert_invariants(&request, &run);
    assert_eq!(run.text(1), run.text(0));
    assert_eq!(run.text(2), run.text(0));
}

fn turn(messages: &str, max_tokens: u32) -> nodea_inference::proto::ChatCompletionRequest {
    req(&format!(
        r#"{{"messages":{messages},"max_tokens":{max_tokens},"temperature":0}}"#
    ))
}

fn json(text: &str) -> String {
    serde_json::to_string(text).unwrap()
}

/// The first visible token's logprob entry: token and log probability.
fn first_logprob(run: &support::Run) -> (String, f64) {
    let entry: serde_json::Value = run
        .messages
        .iter()
        .find_map(|m| m.logprobs.as_deref())
        .map(|l| serde_json::from_str(l).unwrap())
        .expect("a logprob");
    (
        entry["token"].as_str().unwrap().to_string(),
        entry["logprob"].as_f64().unwrap(),
    )
}

/// The next turn of a conversation starts with everything the previous one
/// left in the cache: only the new part is computed. `reuses` is whether this
/// architecture can trim its cache at all (a hybrid recurrent model, LFM2,
/// cannot).
///
/// The reused K/V of the first reply were computed a token at a time, a fresh
/// model computes them in one batch, and llama.cpp's batched kernels round
/// differently: the logits agree to rounding, not to the bit, so a long greedy
/// reply may part ways at a near-tie (as with llama-server's prompt cache).
/// What is checked is the next token and its probability. Prompts end in
/// `/no_think`, Qwen3's switch, so its first tokens are not hidden reasoning.
fn the_next_turn_reuses_the_cache(name: &str, reuses: bool) {
    let Some(path) = model_path(name) else {
        return;
    };
    let first = turn(
        r#"[{"role":"user","content":"Tell me about the sea. /no_think"}]"#,
        16,
    );
    let model = load(&path, FIXTURE_LOAD.n_ctx);
    let one = run(&model, &first);
    let second = req(&format!(
        r#"{{"messages":[{{"role":"user","content":"Tell me about the sea. /no_think"}},
               {{"role":"assistant","content":{}}},
               {{"role":"user","content":"And the sky? /no_think"}}],
            "max_tokens":8,"temperature":0,"logprobs":true}}"#,
        json(&one.text(0))
    ));

    let two = run(&model, &second);
    let fresh = run(&load(&path, FIXTURE_LOAD.n_ctx), &second);

    assert_invariants(&second, &two);
    let (token, logprob) = first_logprob(&two);
    let (fresh_token, fresh_logprob) = first_logprob(&fresh);
    assert_eq!(token, fresh_token, "{name}: reuse changed the next token");
    // How far batching alone moves a logprob, measured on these fixtures:
    // ~0.02 for SmolLM2 and Qwen3; for Gemma 3 0.07 between CPU and Metal on
    // the same fresh prompt, and up to 0.23 between one batch and another.
    assert!(
        (logprob - fresh_logprob).abs() < 0.35,
        "{name}: logprob {logprob} vs {fresh_logprob} fresh"
    );
    let usage = two.usage();
    assert_eq!(usage.prompt_tokens, fresh.usage().prompt_tokens);
    let cached = usage
        .cached_prompt_tokens
        .expect("a whole model reports reuse");
    if reuses {
        // At least the first turn's prompt was still there.
        assert!(
            cached >= one.usage().prompt_tokens - 1,
            "{name}: reused {cached} of {}",
            usage.prompt_tokens
        );
        assert!(cached < usage.prompt_tokens);
    } else {
        assert_eq!(cached, 0, "{name}");
    }
    // A fresh model has nothing to reuse.
    assert_eq!(fresh.usage().cached_prompt_tokens, Some(0));
}

#[test]
fn the_next_turn_reuses_the_cache_smollm2() {
    the_next_turn_reuses_the_cache("smoke", true);
}

#[test]
fn the_next_turn_reuses_the_cache_qwen3() {
    the_next_turn_reuses_the_cache("tools", true);
}

#[test]
fn the_next_turn_reuses_the_cache_gemma3_sliding_window() {
    the_next_turn_reuses_the_cache("gemma3", true);
}

#[test]
fn a_hybrid_recurrent_model_starts_afresh_lfm2() {
    the_next_turn_reuses_the_cache("lfm2", false);
}

#[test]
fn the_same_request_again_recomputes_only_its_last_token() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let model = load(&path, FIXTURE_LOAD.n_ctx);
    let request = turn(r#"[{"role":"user","content":"Hi"}]"#, 8);

    let one = run(&model, &request);
    let two = run(&model, &request);

    assert_eq!(two.text(0), one.text(0));
    let prompt = two.usage().prompt_tokens;
    assert_eq!(two.usage().cached_prompt_tokens, Some(prompt - 1));
}

#[test]
fn a_shorter_unrelated_prompt_answers_as_on_a_fresh_model() {
    let Some(path) = model_path("tools") else {
        return;
    };
    let long = turn(
        r#"[{"role":"user","content":"Write a long poem about mountains and rivers."}]"#,
        32,
    );
    let short = turn(r#"[{"role":"user","content":"2+2?"}]"#, 8);
    let expected = run(&load(&path, FIXTURE_LOAD.n_ctx), &short).text(0);

    let model = load(&path, FIXTURE_LOAD.n_ctx);
    run(&model, &long);
    let after = run(&model, &short);

    assert_eq!(after.text(0), expected);
    assert!(after.usage().cached_prompt_tokens.unwrap() < after.usage().prompt_tokens);
}
