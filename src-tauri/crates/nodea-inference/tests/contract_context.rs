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

/// n > 1 runs its choices on the one context, each from an empty cache: a
/// greedy request gives every choice the same text.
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
