//! Proto/behaviour contract: a *physical* partial GGUF — one holding only its
//! range's tensors on disk — loads via `ModelSlice::load` and produces the same
//! greedy tokens as the whole model, run as a pipeline (§9, D12 a/c).
//!
//! `contract_slice.rs` proves the in-place range load from a *whole* file. This
//! file proves the storage half: the writer cuts a compact partial (out-of-range
//! tensors physically absent), and loading that file for its range is token-exact
//! with the whole model. Checked on every splittable model the CI fetches.
//!
//! - D12(a): the partial has the out-of-range `blk.*` tensors physically absent,
//!   and `ModelSlice::load` loads it for its range (not the full file with a
//!   range) — asserted by reading the written header and by the token match.
//! - D12(c): the default load path memory-maps; a partial loaded that way loads
//!   clean and generates correctly, so mmap never faults on tensors that are not
//!   in the file.

mod support;

use nodea_inference::partial::gguf::{self, read_header};
use nodea_inference::partial::naming::{partial_file_name, NameRange};
use nodea_inference::partial::writer::cut_from_file;
use nodea_inference::partial::NodeaKeys;
use nodea_inference::proto::GeneratedText;
use nodea_inference::slice::{LayerRange, ModelSlice};
use nodea_inference::{request, wire, Model};
use std::path::{Path, PathBuf};
use support::{even_cuts, model, model_path, n_layer, req, rt, run_fresh, FIXTURE_LOAD};
use tokio_util::sync::CancellationToken;

const SPLITTABLE: &[&str] = &["smoke", "tools", "lfm2", "gemma3"];

fn short_request() -> nodea_inference::proto::ChatCompletionRequest {
    req(
        r#"{"messages":[{"role":"user","content":"The capital of France is"}],
        "max_tokens":16,"temperature":0}"#,
    )
}

fn nodea_keys(start: u32, end: u32, stem: &str) -> NodeaKeys {
    NodeaKeys {
        layer_start: start,
        layer_end: end,
        source_repo: "test/local".into(),
        source_revision: "0".repeat(40),
        source_filename: format!("{stem}.gguf"),
        source_header_sha256: "test".into(),
        source_file_sha256: String::new(),
    }
}

/// Cut a physical partial `[start, end)` out of the whole file into `dir`, and
/// return its path.
fn cut(whole_path: &Path, dir: &Path, stem: &str, start: u32, end: u32, n: u32) -> PathBuf {
    let name = partial_file_name(stem, NameRange::from_half_open(start, end, n));
    let dest = dir.join(name);
    cut_from_file(whole_path, &dest, start, end, &nodea_keys(start, end, stem))
        .unwrap_or_else(|e| panic!("cut [{start}, {end}): {e}"));
    dest
}

/// Run `req` through a chain of physical partial files loaded as slices, using
/// the whole model only for the template/tokenizer the shared loop needs.
fn split_run_physical(
    whole: &Model,
    partial_paths: &[(PathBuf, u32, u32)],
    req: &nodea_inference::proto::ChatCompletionRequest,
) -> Vec<GeneratedText> {
    let slices: Vec<ModelSlice> = partial_paths
        .iter()
        .map(|(path, start, end)| {
            rt().block_on(ModelSlice::load(
                path,
                LayerRange {
                    start: *start,
                    end: *end,
                },
                FIXTURE_LOAD,
            ))
            .unwrap_or_else(|e| panic!("loading partial {path:?} [{start}, {end}): {e}"))
        })
        .collect();

    let turns = request::chat_turns(req);
    let options = request::generation_options(req);
    let mut messages = Vec::new();
    let cancel = CancellationToken::new();
    let outcome = rt().block_on(whole.generate_split_streaming(
        slices,
        &turns,
        &options,
        &cancel,
        |update| {
            messages.push(wire::generated_text("test", &update));
            Ok(())
        },
    ));
    if let Err(error) = &outcome {
        messages.push(wire::generation_error("test", error));
    }
    messages
}

fn text(messages: &[GeneratedText], choice: u32) -> String {
    messages
        .iter()
        .filter(|m| m.choice_index == Some(choice))
        .map(|m| m.text.as_str())
        .collect()
}

/// D12(a): a two-stage split over *physical* partials (head + tail), each file
/// holding only its range, matches the whole model token-for-token.
#[test]
fn physical_partials_match_the_whole_model() {
    for name in SPLITTABLE {
        let Some(whole) = model(name) else { continue };
        let Some(whole_path) = model_path(name) else {
            continue;
        };
        let Some(n) = n_layer(name) else { continue };
        let stem = whole_path.file_stem().unwrap().to_str().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let mid = n / 2;

        let head = cut(&whole_path, dir.path(), stem, 0, mid, n);
        let tail = cut(&whole_path, dir.path(), stem, mid, n, n);

        // D12(a): the out-of-range layer tensors are physically absent.
        assert_out_of_range_absent(&head, 0, mid, n);
        assert_out_of_range_absent(&tail, mid, n, n);

        let req = short_request();
        let whole_run = run_fresh(name, &req).unwrap();
        let split = split_run_physical(&whole, &[(head, 0, mid), (tail, mid, n)], &req);

        assert_eq!(
            text(&split, 0),
            whole_run.text(0),
            "{name}: physical head+tail partials diverged from the whole model\n  whole: {:?}\n  split: {:?}",
            whole_run.text(0),
            text(&split, 0),
        );
        // Same token count too (catches a split that silently stops early; some
        // reasoning models emit only filtered thinking at 16 tokens, so the
        // visible text can be empty while the token count is not).
        assert_eq!(
            completion_tokens(&split),
            whole_run.usage().completion_tokens,
            "{name}: physical split produced a different number of tokens"
        );
    }
}

/// The `completion_tokens` from the terminal message's usage.
fn completion_tokens(messages: &[GeneratedText]) -> u32 {
    messages
        .iter()
        .find_map(|m| m.usage.as_ref())
        .map(|u| u.completion_tokens)
        .unwrap_or(0)
}

/// D12(a), with a middle stage: a 3-way split over physical partials — so a
/// middle file holds neither embeddings nor output — still matches.
#[test]
fn physical_three_way_split_with_a_middle_matches() {
    for name in SPLITTABLE {
        let Some(whole) = model(name) else { continue };
        let Some(whole_path) = model_path(name) else {
            continue;
        };
        let Some(n) = n_layer(name) else { continue };
        if n < 3 {
            continue;
        }
        let stem = whole_path.file_stem().unwrap().to_str().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let bounds = even_cuts(n, 3);

        let mut paths = Vec::new();
        for w in bounds.windows(2) {
            let (start, end) = (w[0], w[1]);
            let path = cut(&whole_path, dir.path(), stem, start, end, n);
            assert_out_of_range_absent(&path, start, end, n);
            paths.push((path, start, end));
        }

        let req = short_request();
        let whole_run = run_fresh(name, &req).unwrap();
        let split = split_run_physical(&whole, &paths, &req);
        assert_eq!(
            text(&split, 0),
            whole_run.text(0),
            "{name}: 3-way physical split diverged from the whole model"
        );
    }
}

/// D12(c): the default load path memory-maps (Auto mode), and a physical partial
/// loaded that way loads clean and generates — proving mmap never touches the
/// out-of-range tensors, because they are not in the file at all.
#[test]
fn partials_load_clean_under_mmap() {
    use llama_cpp_4::model::params::LlamaModelParams;
    // The load path uses default params, whose load mode memory-maps.
    assert!(
        LlamaModelParams::default().use_mmap(),
        "the slice load path must memory-map (D12 c)"
    );

    // And a real partial loads clean under that path (covered more fully by the
    // token-equality tests; here we assert the load itself succeeds).
    let name = "smoke";
    let Some(whole_path) = model_path(name) else {
        return;
    };
    let Some(n) = n_layer(name) else { return };
    let stem = whole_path.file_stem().unwrap().to_str().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let mid = n / 2;
    let tail = cut(&whole_path, dir.path(), stem, mid, n, n);

    let slice = rt()
        .block_on(ModelSlice::load(
            &tail,
            LayerRange { start: mid, end: n },
            FIXTURE_LOAD,
        ))
        .unwrap_or_else(|e| panic!("partial did not load clean under mmap: {e}"));
    assert_eq!(slice.info().n_layer, n - mid);
}

/// Assert a partial file holds exactly its range's layer tensors: every
/// `blk.{i}` for `i in [start, end)` is present, and none outside is.
fn assert_out_of_range_absent(partial: &Path, start: u32, end: u32, n: u32) {
    let header = read_header(partial).unwrap();
    assert_eq!(
        gguf::nodea_layer_range(&header),
        Some((start, end)),
        "{partial:?} header range"
    );
    // block_count stays the whole model's count (nothing renumbered, §9.1).
    assert_eq!(header.block_count(), Some(n), "{partial:?} block_count");

    let present: std::collections::BTreeSet<u32> = header
        .tensors
        .iter()
        .filter_map(|t| nodea_inference::partial::roles::blk_index(&t.name))
        .collect();
    for i in 0..n {
        let in_range = start <= i && i < end;
        assert_eq!(
            present.contains(&i),
            in_range,
            "{partial:?}: layer {i} present={} but in_range={in_range} (D12 a: out-of-range tensors must be physically absent)",
            present.contains(&i),
        );
    }
}
