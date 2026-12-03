//! The llama.cpp risk, settled without networking: a model split in two
//! slices, run as two stages in one process, must produce the same greedy
//! tokens as the full model.

use nodea_pipeline::stage::{generate, Stage};
use nodea_pipeline::{gguf, load_model, pinned_model};

const PROMPT: &str = "The capital of France is";
const N_TOKENS: usize = 16;

fn first_difference(a: &[i32], b: &[i32]) -> Option<usize> {
    (0..a.len().max(b.len())).find(|&i| a.get(i) != b.get(i))
}

fn two_stages_match_the_full_model(name: &str) {
    let Some(path) = pinned_model(name) else {
        return;
    };
    let n_layer = gguf::read_header(&path).unwrap().block_count().unwrap();
    let split = n_layer / 2;

    let full = load_model(&path).unwrap();
    let expected = generate(
        &mut [Stage::new(&full, true, true).unwrap()],
        PROMPT,
        N_TOKENS,
    )
    .unwrap();
    drop(full);

    let dir = tempfile::tempdir().unwrap();
    let mut models = Vec::new();
    for (a, b) in [(0, split), (split, n_layer)] {
        let slice = dir.path().join(format!("{name}.L{a}-{b}.gguf"));
        gguf::write_slice(&path, &slice, a, b).unwrap();
        models.push(load_model(&slice).unwrap());
    }
    let mut stages = [
        Stage::new(&models[0], true, false).unwrap(),
        Stage::new(&models[1], false, true).unwrap(),
    ];
    let actual = generate(&mut stages, PROMPT, N_TOKENS).unwrap();

    if let Some(i) = first_difference(&expected, &actual) {
        panic!(
            "{name}: pipelined tokens differ from the full model at index {i}\n  full:      {expected:?}\n  pipelined: {actual:?}"
        );
    }
    assert!(!expected.is_empty());
}

#[test]
fn smoke_split_in_two_matches_the_full_model() {
    two_stages_match_the_full_model("smoke");
}

#[test]
fn tools_split_in_two_matches_the_full_model() {
    two_stages_match_the_full_model("tools");
}
