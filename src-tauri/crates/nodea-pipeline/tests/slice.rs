//! The llama.cpp risk, settled without networking: a model cut into slices,
//! run as stages in one process, must produce the same greedy tokens as the
//! full model. Every pinned model the CI fetches, each two ways:
//!
//! - two stages, cut in the middle, on a short prompt;
//! - three stages (so a middle stage, which takes and gives hidden states),
//!   cut at a third and two thirds, on a prompt longer than 512 tokens.

use nodea_pipeline::stage::{generate, Stage};
use nodea_pipeline::{gguf, load_model, pinned_model};

const PROMPT: &str = "The capital of France is";
const N_TOKENS: usize = 16;

/// Over 512 tokens, so the answer depends on layers that attend to the whole
/// context: Gemma 3's sliding-window layers see only the last 512, and on a
/// shorter prompt they compute the same as the others, which hides a slice
/// that picks the wrong ones. Also more than one batch, so the prompt goes
/// through in chunks.
fn long_prompt() -> String {
    let colors = ["red", "green", "blue", "yellow", "white", "black", "orange"];
    let mut text = String::from("Remember this: the password is HELIOTROPE.\n");
    for i in 1..=120 {
        text.push_str(&format!("Box {i} is {}. ", colors[i % colors.len()]));
    }
    text.push_str("\nWhat was the password? The password is");
    text
}

fn first_difference(a: &[i32], b: &[i32]) -> Option<usize> {
    (0..a.len().max(b.len())).find(|&i| a.get(i) != b.get(i))
}

/// Cut `name` at `n_layer * f` for each fraction `f` of `cuts`, run the
/// slices as stages on `prompt`, and compare with the full model.
fn stages_match_the_full_model(name: &str, cuts: &[(u64, u64)], prompt: &str) {
    let Some(path) = pinned_model(name) else {
        return;
    };
    let n_layer = gguf::read_header(&path).unwrap().block_count().unwrap();
    let mut bounds = vec![0];
    bounds.extend(cuts.iter().map(|(num, den)| n_layer * num / den));
    bounds.push(n_layer);

    let full = load_model(&path).unwrap();
    let expected = generate(
        &mut [Stage::new(&full, true, true).unwrap()],
        prompt,
        N_TOKENS,
    )
    .unwrap();
    drop(full);

    let dir = tempfile::tempdir().unwrap();
    let models: Vec<_> = bounds
        .windows(2)
        .map(|w| {
            let slice = dir.path().join(format!("{name}.L{}-{}.gguf", w[0], w[1]));
            gguf::write_slice(&path, &slice, w[0], w[1]).unwrap();
            load_model(&slice).unwrap()
        })
        .collect();
    let last = models.len() - 1;
    let mut stages: Vec<_> = models
        .iter()
        .enumerate()
        .map(|(i, m)| Stage::new(m, i == 0, i == last).unwrap())
        .collect();
    let actual = generate(&mut stages, prompt, N_TOKENS).unwrap();

    if let Some(i) = first_difference(&expected, &actual) {
        panic!(
            "{name} cut at {bounds:?}: pipelined tokens differ from the full model at index {i}\n  full:      {expected:?}\n  pipelined: {actual:?}"
        );
    }
    assert!(!expected.is_empty());
}

fn two_stages_match_the_full_model(name: &str) {
    stages_match_the_full_model(name, &[(1, 2)], PROMPT);
}

fn three_stages_match_the_full_model_on_a_long_prompt(name: &str) {
    stages_match_the_full_model(name, &[(1, 3), (2, 3)], &long_prompt());
}

#[test]
fn smoke_two_stages_match_the_full_model() {
    two_stages_match_the_full_model("smoke");
}

#[test]
fn smoke_three_stages_match_the_full_model_on_a_long_prompt() {
    three_stages_match_the_full_model_on_a_long_prompt("smoke");
}

#[test]
fn tools_two_stages_match_the_full_model() {
    two_stages_match_the_full_model("tools");
}

#[test]
fn tools_three_stages_match_the_full_model_on_a_long_prompt() {
    three_stages_match_the_full_model_on_a_long_prompt("tools");
}

#[test]
fn lfm2_two_stages_match_the_full_model() {
    two_stages_match_the_full_model("lfm2");
}

#[test]
fn lfm2_three_stages_match_the_full_model_on_a_long_prompt() {
    three_stages_match_the_full_model_on_a_long_prompt("lfm2");
}

#[test]
fn gemma3_two_stages_match_the_full_model() {
    two_stages_match_the_full_model("gemma3");
}

#[test]
fn gemma3_three_stages_match_the_full_model_on_a_long_prompt() {
    three_stages_match_the_full_model_on_a_long_prompt("gemma3");
}

/// The case the sliding-window fix in `gguf::plan_slice` is for: cut in the
/// middle, Gemma 3's second slice would count its window pattern from layer
/// 13 as if it were layer 0, which only shows past 512 tokens.
#[test]
fn gemma3_two_stages_match_the_full_model_past_its_sliding_window() {
    stages_match_the_full_model("gemma3", &[(1, 2)], &long_prompt());
}
