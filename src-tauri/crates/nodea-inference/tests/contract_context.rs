//! Context sizing and the one live context a whole model keeps.

mod support;

use nodea_inference::partial::gguf::read_header;
use nodea_inference::{estimate_memory_mb, ContextSize, KvCacheType, LoadOptions, Model};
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

/// A resize rebuilds only the context: it shrinks to what a budget holds,
/// never below the floor, keeps serving, refuses what no longer fits, and
/// grows back to no more than the context the model loaded with.
#[test]
fn a_resized_context_shrinks_serves_and_grows_back() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let model = load(
        &path,
        ContextSize::Fit {
            min: 512,
            budget_mb: None,
        },
    );
    let loaded = model.n_ctx();
    let loaded_mb = model.memory_mb().unwrap();
    let short =
        req(r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":8,"temperature":0}"#);
    let long = req(&format!(
        r#"{{"messages":[{{"role":"user","content":"{}"}}],"max_tokens":4}}"#,
        "word ".repeat(1000)
    ));
    assert!(run(&model, &long).error().is_none());

    let started = std::time::Instant::now();
    let shrunk = rt().block_on(model.resize_context(1)).unwrap();
    eprintln!("shrink {loaded} -> {shrunk} took {:?}", started.elapsed());
    assert_eq!(shrunk, 512);
    assert_eq!(model.info().n_ctx, Some(512));
    assert!(model.memory_mb().unwrap() < loaded_mb);
    let answer = run(&model, &short);
    assert_invariants(&short, &answer);
    assert!(answer.error().is_none(), "{:?}", answer.error());
    assert_eq!(
        run(&model, &long).error_code(),
        Some("context_length_exceeded")
    );

    let grown = rt().block_on(model.resize_context(u32::MAX)).unwrap();
    assert_eq!(grown, loaded);
    assert_eq!(model.memory_mb(), Some(loaded_mb));
    assert!(run(&model, &long).error().is_none());
}

/// Requests share one context, one after another: none sees what the one
/// before it left in the cache, past the start their prompts share. Reusing
/// that start may change a close word (accepted), so these prompts are ones
/// whose answer it leaves alone.
#[test]
fn requests_on_the_one_context_answer_as_on_a_fresh_model() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let story = req(
        r#"{"messages":[{"role":"user","content":"What is the capital of France? Explain in one sentence."}],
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

/// n > 1 runs its choices on the one context, each from the prompt alone: a
/// greedy request gives every choice the same text.
#[test]
fn every_choice_starts_from_the_prompt_alone() {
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

/// The exact edge of a context: a prompt of P tokens needs room for one more.
/// A P-token context refuses it, as the request's fault and with its size; a
/// (P+1)-token context serves it, and the answer stops at that one token.
#[test]
fn a_prompt_needs_room_for_exactly_one_more_token() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    // SmolLM2's end-of-generation tokens are banned, so only the context can
    // end the reply.
    let request = req(&format!(
        r#"{{"messages":[{{"role":"user","content":"{}"}}],"max_tokens":32,"temperature":0,
        "logit_bias":{{"0":-100,"1":-100,"2":-100}}}}"#,
        "word ".repeat(300)
    ));

    // Measured with a context too small for it.
    let measured = run(&load(&path, ContextSize::Fixed(256)), &request);
    assert_invariants(&request, &measured);
    assert_eq!(measured.error_code(), Some("context_length_exceeded"));
    let prompt_tokens = measured.usage().prompt_tokens;
    assert!(prompt_tokens > 256, "{prompt_tokens}");

    let exact = run(&load(&path, ContextSize::Fixed(prompt_tokens)), &request);
    assert_invariants(&request, &exact);
    assert_eq!(exact.error_code(), Some("context_length_exceeded"));
    assert_eq!(exact.usage().prompt_tokens, prompt_tokens);
    let error = exact.error().unwrap();
    assert!(error.contains(&prompt_tokens.to_string()), "{error}");

    let room = run(
        &load(&path, ContextSize::Fixed(prompt_tokens + 1)),
        &request,
    );
    assert_invariants(&request, &room);
    assert!(room.error().is_none(), "{:?}", room.error());
    assert_eq!(room.finish_reason(0), "length");
    let usage = room.usage();
    assert_eq!(usage.prompt_tokens, prompt_tokens);
    assert_eq!(usage.completion_tokens, 1);
}

/// At full size: a model trained for more than 32,768 tokens
/// loads with more than 32,768 on a machine with the memory, and serves a
/// prompt longer than 32,768. Minutes on a CPU, so CI does not run it:
///
///   NODEA_REQUIRE_TEST_MODELS=1 cargo test -p nodea-inference --features metal \
///     --test contract_context -- --ignored
#[test]
#[ignore = "long context: tens of seconds on a GPU, minutes on a CPU"]
fn a_long_context_model_serves_a_prompt_beyond_32k_tokens() {
    let Some(path) = model_path("tools") else {
        return;
    };
    let trained = n_ctx_train(&path);
    assert!(trained > 32_768, "{trained}");
    let model = rt()
        .block_on(Model::load(
            &path,
            LoadOptions {
                n_ctx: ContextSize::Fit {
                    min: 8192,
                    budget_mb: None,
                },
                ..LoadOptions::default()
            },
        ))
        .unwrap();
    let n_ctx = model.info().n_ctx.unwrap();
    assert!(n_ctx <= trained, "{n_ctx} of {trained}");
    assert!(
        n_ctx > 35_000,
        "this machine fits only {n_ctx} tokens; the test needs about 35,000"
    );
    // About 34,700 tokens of ordinary text. A single word repeated this long
    // makes the 0.6B model emit a bare </think>, which tests the model, not
    // the context.
    let log: String = (1..=2400)
        .map(|i| format!("Line {i}: the warehouse holds {} boxes. ", i * 7 % 97))
        .collect();
    let request = req(&format!(
        r#"{{"messages":[{{"role":"user","content":"Here is an inventory log. {log}How many lines are there? Answer briefly."}}],"max_tokens":4,"temperature":0}}"#
    ));

    let run = run(&model, &request);

    assert_invariants(&request, &run);
    assert!(run.error().is_none(), "{:?}", run.error());
    let usage = run.usage();
    assert!(usage.prompt_tokens > 32_768, "{usage:?}");
    assert!(usage.completion_tokens > 0, "{usage:?}");
}

#[test]
fn a_q8_0_cache_fits_more_context_in_the_same_budget() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let trained = n_ctx_train(&path);
    let at = |n_ctx: u32, kv_cache| {
        estimate_memory_mb(
            &path,
            LoadOptions {
                n_ctx: ContextSize::Fixed(n_ctx),
                kv_cache,
                ..FIXTURE_LOAD
            },
        )
        .unwrap()
    };
    assert!(at(trained, KvCacheType::Q8_0) < at(trained, KvCacheType::F16));

    // What an F16 cache needs at half the trained context.
    let budget_mb = at(trained / 2, KvCacheType::F16);
    let fit = |kv_cache| {
        rt().block_on(Model::load(
            &path,
            LoadOptions {
                n_ctx: ContextSize::Fit {
                    min: 1024,
                    budget_mb: Some(budget_mb),
                },
                kv_cache,
                ..FIXTURE_LOAD
            },
        ))
        .unwrap()
        .n_ctx()
    };
    let (f16, q8_0) = (fit(KvCacheType::F16), fit(KvCacheType::Q8_0));

    assert!(f16 <= trained / 2, "f16 fitted {f16} of {trained}");
    assert!(
        q8_0 >= f16 + f16 / 4,
        "q8_0 fitted {q8_0}, f16 {f16}, in {budget_mb} MB"
    );
}

#[test]
fn auto_keeps_the_faster_f16_cache_when_it_holds_the_trained_context() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let trained = n_ctx_train(&path);
    let model = rt()
        .block_on(Model::load(
            &path,
            LoadOptions {
                n_ctx: ContextSize::Fit {
                    min: 1024,
                    budget_mb: None,
                },
                kv_cache: KvCacheType::Auto,
                ..FIXTURE_LOAD
            },
        ))
        .unwrap();

    assert_eq!(model.n_ctx(), trained);
    assert_eq!(model.info().kv_cache, Some("f16"));
}

#[test]
fn auto_takes_q8_0_when_f16_cannot_hold_the_trained_context() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let trained = n_ctx_train(&path);
    let budget_mb = estimate_memory_mb(
        &path,
        LoadOptions {
            n_ctx: ContextSize::Fixed(trained / 2),
            kv_cache: KvCacheType::F16,
            ..FIXTURE_LOAD
        },
    )
    .unwrap();
    let load = |kv_cache| {
        rt().block_on(Model::load(
            &path,
            LoadOptions {
                n_ctx: ContextSize::Fit {
                    min: 1024,
                    budget_mb: Some(budget_mb),
                },
                kv_cache,
                ..FIXTURE_LOAD
            },
        ))
        .unwrap()
    };
    let (auto, q8_0) = (load(KvCacheType::Auto), load(KvCacheType::Q8_0));

    assert_eq!(auto.info().kv_cache, Some("q8_0"));
    assert_eq!(auto.n_ctx(), q8_0.n_ctx());
}

#[test]
fn auto_takes_q8_0_when_only_q8_0_holds_the_floor() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let floor = n_ctx_train(&path) / 2;
    let at_floor = |kv_cache| {
        estimate_memory_mb(
            &path,
            LoadOptions {
                n_ctx: ContextSize::Fixed(floor),
                kv_cache,
                ..FIXTURE_LOAD
            },
        )
        .unwrap()
    };
    let (f16_mb, q8_0_mb) = (at_floor(KvCacheType::F16), at_floor(KvCacheType::Q8_0));
    assert!(q8_0_mb < f16_mb);
    let model = rt()
        .block_on(Model::load(
            &path,
            LoadOptions {
                n_ctx: ContextSize::Fit {
                    min: floor,
                    // Q8_0 holds the floor and not a token more.
                    budget_mb: Some(q8_0_mb + 1),
                },
                kv_cache: KvCacheType::Auto,
                ..FIXTURE_LOAD
            },
        ))
        .unwrap();

    assert_eq!(model.info().kv_cache, Some("q8_0"));
    assert_eq!(model.n_ctx(), floor);
}

#[test]
fn auto_with_a_fixed_context_is_f16() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let model = rt()
        .block_on(Model::load(
            &path,
            LoadOptions {
                n_ctx: ContextSize::Fixed(1024),
                kv_cache: KvCacheType::Auto,
                ..FIXTURE_LOAD
            },
        ))
        .unwrap();

    assert_eq!(model.info().kv_cache, Some("f16"));
}
