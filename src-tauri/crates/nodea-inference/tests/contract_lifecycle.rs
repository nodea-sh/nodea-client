//! Proto contract: load, unload, cancel and context limits.

mod support;

use nodea_inference::{ContextSize, GenerationOutcome, KvCacheType, LoadOptions, Model};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use support::{
    assert_invariants, model, model_path, req, rt, run, run_side_by_side, run_with, FIXTURE_LOAD,
};
use tokio_util::sync::CancellationToken;

#[test]
fn cancel_stops_within_one_step() {
    let Some(model) = model("smoke") else { return };
    let request = req(
        r#"{"messages":[{"role":"user","content":"Write a very long story."}],
        "max_tokens":500,"temperature":0}"#,
    );
    let cancel = CancellationToken::new();
    let started = Instant::now();
    // When the first token arrived (= how long one step took, at least) and
    // when we cancelled.
    let first_token: Arc<Mutex<Option<(Duration, Instant)>>> = Arc::default();

    let run = run_with(&model, &request, &cancel, {
        let cancel = cancel.clone();
        let first_token = first_token.clone();
        move |_| {
            first_token
                .lock()
                .unwrap()
                .get_or_insert_with(|| (started.elapsed(), Instant::now()));
            cancel.cancel();
        }
    });

    assert_eq!(
        run.outcome,
        Ok(GenerationOutcome::Cancelled),
        "{:#?}",
        run.messages
    );
    assert_invariants(&request, &run);
    // "Within one step", measured against this run rather than a fixed
    // number: a slow CI CPU takes longer per token, and a cancel may take as
    // long as producing the first token did, but no longer.
    let (time_to_first_token, cancelled_at) = first_token.lock().unwrap().unwrap();
    let since_cancel = cancelled_at.elapsed();
    let bound = time_to_first_token.max(Duration::from_millis(500));
    assert!(
        since_cancel <= bound,
        "took {since_cancel:?} to stop after the cancel; one step took {time_to_first_token:?}"
    );
    assert_eq!(run.messages.len(), 1, "nothing is sent after the cancel");
}

#[test]
fn two_models_generate_side_by_side() {
    let (Some(smoke), Some(tools)) = (model("smoke"), model("tools")) else {
        return;
    };
    let request = req(
        r#"{"messages":[{"role":"user","content":"Count from one to twenty."}],
        "max_tokens":16,"temperature":0}"#,
    );

    let ((a, a_met), (b, b_met)) = run_side_by_side(smoke, tools, &request);

    for (name, run, met) in [("smoke", &a, a_met), ("tools", &b, b_met)] {
        assert_eq!(
            run.outcome,
            Ok(GenerationOutcome::Completed),
            "{name}: {:#?}",
            run.messages
        );
        assert_invariants(&request, run);
        assert!(met, "{name} went on without the other model generating");
    }
}

#[test]
fn prompt_longer_than_context_fails_cleanly() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let model = rt()
        .block_on(Model::load(
            &path,
            LoadOptions {
                n_ctx: ContextSize::Fixed(512),
                ..FIXTURE_LOAD
            },
        ))
        .unwrap();
    let long = "word ".repeat(2000);
    let request = req(&format!(
        r#"{{"messages":[{{"role":"user","content":"{long}"}}],"max_tokens":8}}"#
    ));

    let run = run(&model, &request);

    assert_invariants(&request, &run);
    let error = run.error().expect("an error, not a generation");
    // Both numbers, so the caller can tell how far over it was.
    assert!(error.contains("512"), "{error}");
    assert!(
        error.chars().filter(char::is_ascii_digit).count() > 3,
        "{error}"
    );
    // The request's fault, so the backend answers 400, not 502.
    assert_eq!(run.error_code(), Some("context_length_exceeded"));
    // Its size, so the backend can retry on a node whose context holds it.
    let prompt_tokens = run.usage().prompt_tokens;
    assert!(prompt_tokens > 512, "{prompt_tokens}");
    assert!(error.contains(&prompt_tokens.to_string()), "{error}");
}

#[test]
fn unload_then_load_again() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let request =
        req(r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"temperature":0}"#);

    let first = rt().block_on(Model::load(&path, FIXTURE_LOAD)).unwrap();
    let run_one = run(&first, &request);
    assert_invariants(&request, &run_one);
    drop(first);

    let second = rt().block_on(Model::load(&path, FIXTURE_LOAD)).unwrap();
    let run_two = run(&second, &request);
    assert_invariants(&request, &run_two);
}

#[test]
fn a_q8_0_kv_cache_generates() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let model = rt()
        .block_on(Model::load(
            &path,
            LoadOptions {
                kv_cache: KvCacheType::Q8_0,
                ..FIXTURE_LOAD
            },
        ))
        .unwrap();
    let request = req(
        r#"{"messages":[{"role":"user","content":"Name three colours."}],"max_tokens":16,"temperature":0}"#,
    );

    let run = run(&model, &request);

    assert_invariants(&request, &run);
    assert_eq!(run.outcome, Ok(GenerationOutcome::Completed));
    assert!(
        run.messages.iter().any(|m| !m.text.is_empty()),
        "{:#?}",
        run.messages
    );
    assert_eq!(model.info().kv_cache, Some("q8_0"));
}

#[test]
fn a_q8_0_cache_serves_a_prompt_that_nearly_fills_the_context() {
    let Some(path) = model_path("smoke") else {
        return;
    };
    let model = rt()
        .block_on(Model::load(
            &path,
            LoadOptions {
                n_ctx: nodea_inference::ContextSize::Fixed(2048),
                kv_cache: KvCacheType::Q8_0,
                ..FIXTURE_LOAD
            },
        ))
        .unwrap();
    let filler = "The quick brown fox jumps over the lazy dog. ".repeat(185);
    let request = req(&format!(
        r#"{{"messages":[{{"role":"user","content":"{filler}How many foxes?"}}],"max_tokens":16,"temperature":0}}"#
    ));

    let run = run(&model, &request);

    assert_invariants(&request, &run);
    let prompt = run.usage().prompt_tokens;
    assert!(
        prompt > 1800 && prompt + 16 <= 2048,
        "{prompt}-token prompt"
    );
    assert_eq!(run.outcome, Ok(GenerationOutcome::Completed));
}

#[test]
fn an_f16_cache_is_reported_as_f16() {
    let Some(model) = support::model("smoke") else {
        return;
    };
    assert_eq!(model.info().kv_cache, Some("f16"));
}

#[test]
fn missing_and_corrupt_files_fail_to_load() {
    let dir = tempfile::tempdir().unwrap();

    let missing = rt().block_on(Model::load(&dir.path().join("missing.gguf"), FIXTURE_LOAD));
    assert!(missing.is_err());

    let corrupt = dir.path().join("corrupt.gguf");
    std::fs::write(&corrupt, vec![0x5a; 1024]).unwrap();
    let loaded = rt().block_on(Model::load(&corrupt, FIXTURE_LOAD));
    assert!(loaded.is_err());
}
