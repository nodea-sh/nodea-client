//! Which tensors a layer-range slice keeps (§9.1).
//!
//! The fork's loader gates the non-`blk` globals by role via
//! `is_head`/`is_tail`:
//!
//! - Every member keeps the repeating layer tensors `blk.{start}.*` …
//!   `blk.{end-1}.*`. The loader adds `bid_offset = start` only to *repeating*
//!   layer tensor names, so it looks for the original indices — the partial
//!   keeps them under their original names, unrenumbered.
//! - A head (`start == 0`) also keeps the input tensors: `token_embd.*` (and any
//!   per-arch input such as a `token_embd_norm`). The loader creates these only
//!   under `is_head`. It also keeps `per_layer_token_embd.*`, a table read with
//!   the text tokens, which only the head has.
//! - A tail (`end == n_layer`) also keeps the output tensors `output_norm.*` and
//!   `output.*`. When the model ties its output to its input embeddings (no
//!   `output.weight`), the tail also keeps `token_embd.weight`, which the loader
//!   duplicates for the output projection. Created only under `is_tail`.
//! - A middle keeps nothing but its layers — the physical disk win (G3).
//! - Every member keeps the small `rope_*` tensors: each layer reads them for
//!   its positions.
//!
//! §9.1 is explicit that *"which non-`blk` tensors belong to the head or the
//! tail is decided per architecture, following the fork's loader."* Almost every
//! name is unambiguous (`token_embd*` is input-side, `output*` is output-side),
//! but one is not: llama.cpp maps lfm2's **final** norm to the string
//! `token_embd_norm` (`LLM_TENSOR_OUTPUT_NORM_LFM2`, created under `is_tail`),
//! while other architectures use that same string for an **input** norm
//! (`LLM_TENSOR_TOKEN_EMBD_NORM`, created under `is_head`). So that one name is
//! classified by `arch`; everything else is by prefix. Validated against the
//! fetched models (`llama`, `qwen3`, `lfm2`, `gemma3`).

use super::gguf::{Header, TensorInfo};
use crate::slice::StageRole;

/// The whole-model layer count a `blk.N.*` name refers to, if any.
pub fn blk_index(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse().ok()
}

/// Which end of the model a non-`blk` global belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    /// Input-side: created by the loader only on the head (`token_embd*`).
    Input,
    /// Output-side: created by the loader only on the tail
    /// (`output*`, and lfm2's final norm `token_embd_norm`).
    Output,
    /// Read by every layer, so kept by every part (`rope_*`).
    Every,
}

/// Classify a non-`blk` tensor as input-side (head) or output-side (tail),
/// following the fork's per-arch loader.
///
/// The only name that differs by architecture is `token_embd_norm`: lfm2 uses it
/// for the final norm (tail), every other arch for an input norm (head).
fn side_of(name: &str, arch: Option<&str>) -> Side {
    let base = name.strip_suffix(".weight").unwrap_or(name);
    if base.starts_with("rope_") {
        return Side::Every;
    }
    if base == "token_embd_norm" {
        // lfm2's `token_embd_norm` is the final norm (LLM_TENSOR_OUTPUT_NORM_LFM2).
        return if matches!(arch, Some("lfm2" | "lfm2moe")) {
            Side::Output
        } else {
            Side::Input
        };
    }
    if base == "position_embd"
        || base == "token_embd"
        || base.starts_with("token_embd.")
        || base.starts_with("token_embd_")
        || base.starts_with("per_layer_token_embd")
    {
        Side::Input
    } else {
        // output, output_norm, and any other final-stage global.
        Side::Output
    }
}

/// The names of the tensors a slice of `[start, end)` keeps, in the original
/// file's order (§9.1).
///
/// - `blk.{i}.*` is kept iff `start <= i < end`.
/// - An input-side global is kept by the head (and a whole slice).
/// - An output-side global is kept by the tail (and a whole slice).
/// - A tied-output tail (no `output.weight`) also keeps `token_embd.weight`,
///   which the loader duplicates for the output projection.
/// - A middle keeps neither global set.
/// - Every part keeps the `rope_*` tensors.
pub fn role_tensors(
    tensors: &[TensorInfo],
    start: u32,
    end: u32,
    role: StageRole,
    has_output_weight: bool,
    arch: Option<&str>,
) -> Vec<String> {
    let keeps_input = matches!(role, StageRole::Head | StageRole::Whole);
    let keeps_output = matches!(role, StageRole::Tail | StageRole::Whole);
    // A tail (or whole) with a tied output reuses the input embeddings as the
    // output matrix, so it must also carry `token_embd.weight`.
    let tied_tail_needs_embd = keeps_output && !has_output_weight;

    let mut kept = Vec::new();
    for t in tensors {
        let keep = match blk_index(&t.name) {
            // Repeating layer tensor: kept iff its original index is in range.
            Some(i) => start <= i && i < end,
            // Non-`blk` global: kept per the slice's role.
            None => match side_of(&t.name, arch) {
                Side::Input => {
                    keeps_input || (tied_tail_needs_embd && t.name == "token_embd.weight")
                }
                Side::Output => keeps_output,
                Side::Every => true,
            },
        };
        if keep {
            kept.push(t.name.clone());
        }
    }
    kept
}

/// The role a half-open `[start, end)` plays in a model with `n_layer` layers.
pub fn role_of(start: u32, end: u32, n_layer: u32) -> StageRole {
    match (start == 0, end == n_layer) {
        (true, true) => StageRole::Whole,
        (true, false) => StageRole::Head,
        (false, true) => StageRole::Tail,
        (false, false) => StageRole::Middle,
    }
}

/// Whether a header has an explicit `output.weight` tensor (so the output is
/// not tied to the input embeddings).
pub fn has_output_weight(header: &Header) -> bool {
    header.tensor("output.weight").is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partial::gguf::TensorInfo;

    fn t(name: &str) -> TensorInfo {
        TensorInfo {
            name: name.to_string(),
            dims: vec![1],
            ggml_type: 0,
            offset: 0,
            n_bytes: 32,
        }
    }

    fn names(infos: &[TensorInfo]) -> Vec<String> {
        infos.iter().map(|t| t.name.clone()).collect()
    }

    /// A tied-output model (no `output.weight`), like the fetched llama/qwen3/
    /// gemma3 fixtures: token_embd + N layers + output_norm.
    fn tied_model(n: u32) -> Vec<TensorInfo> {
        let mut v = vec![t("token_embd.weight")];
        for i in 0..n {
            v.push(t(&format!("blk.{i}.attn_norm.weight")));
            v.push(t(&format!("blk.{i}.ffn_down.weight")));
        }
        v.push(t("output_norm.weight"));
        v
    }

    /// An untied model: also has output.weight.
    fn untied_model(n: u32) -> Vec<TensorInfo> {
        let mut v = vec![t("token_embd.weight")];
        for i in 0..n {
            v.push(t(&format!("blk.{i}.attn_norm.weight")));
        }
        v.push(t("output_norm.weight"));
        v.push(t("output.weight"));
        v
    }

    /// The lfm2 fixture: `token_embd_norm` is the FINAL norm (tail), not input.
    fn lfm2_model(n: u32) -> Vec<TensorInfo> {
        let mut v = vec![t("token_embd.weight")];
        for i in 0..n {
            v.push(t(&format!("blk.{i}.attn_norm.weight")));
        }
        v.push(t("token_embd_norm.weight"));
        v
    }

    /// The expected kept set per §9.1, computed independently of `role_tensors`
    /// from the SPEC role table — not from the implementation. `input`/`output`
    /// are the model's non-`blk` global names classified by hand.
    fn spec_expected(
        tensors: &[TensorInfo],
        start: u32,
        end: u32,
        n: u32,
        input: &[&str],
        output: &[&str],
        has_output_weight: bool,
    ) -> Vec<String> {
        let is_head = start == 0;
        let is_tail = end == n;
        let mut want = Vec::new();
        for ti in tensors {
            let name = ti.name.as_str();
            let keep = if let Some(i) = blk_index(name) {
                // every member: its range's layers
                start <= i && i < end
            } else if input.contains(&name) {
                // head keeps input-side globals; a tied tail also keeps token_embd
                is_head || (is_tail && !has_output_weight && name == "token_embd.weight")
            } else if output.contains(&name) {
                // tail keeps output-side globals
                is_tail
            } else {
                panic!("unclassified global {name:?} in the spec reference");
            };
            if keep {
                want.push(name.to_string());
            }
        }
        want
    }

    #[test]
    fn blk_index_parses_only_layer_tensors() {
        assert_eq!(blk_index("blk.12.attn_norm.weight"), Some(12));
        assert_eq!(blk_index("blk.0.x"), Some(0));
        assert_eq!(blk_index("token_embd.weight"), None);
        assert_eq!(blk_index("blk.x.y"), None);
        assert_eq!(blk_index("output.weight"), None);
    }

    /// The head keeps `token_embd` (§9.1 head row) and its layers, and DROPS the
    /// tail's `output_norm` — the range-aware win over the old stopgap.
    #[test]
    fn head_keeps_token_embd_not_output_norm() {
        let m = tied_model(8);
        let kept = role_tensors(&m, 0, 4, StageRole::Head, false, Some("llama"));
        assert!(kept.contains(&"token_embd.weight".to_string()));
        assert!(
            !kept.contains(&"output_norm.weight".to_string()),
            "a head must NOT keep output_norm (§9.1)"
        );
        assert!(kept.contains(&"blk.0.attn_norm.weight".to_string()));
        assert!(kept.contains(&"blk.3.ffn_down.weight".to_string()));
        assert!(!kept.contains(&"blk.4.attn_norm.weight".to_string()));
    }

    /// A tied tail keeps `output_norm` and `token_embd` (as the output matrix,
    /// §9.1 tail row) but DROPS no-longer-its layers.
    #[test]
    fn tied_tail_keeps_output_norm_and_token_embd() {
        let m = tied_model(8);
        let kept = role_tensors(&m, 4, 8, StageRole::Tail, false, Some("llama"));
        assert!(kept.contains(&"output_norm.weight".to_string()));
        assert!(
            kept.contains(&"token_embd.weight".to_string()),
            "a tied tail keeps token_embd for the output projection (§9.1)"
        );
        assert!(kept.contains(&"blk.7.ffn_down.weight".to_string()));
        assert!(!kept.contains(&"blk.3.attn_norm.weight".to_string()));
    }

    /// An untied tail keeps `output`/`output_norm` and does NOT need `token_embd`.
    #[test]
    fn untied_tail_keeps_output_not_token_embd() {
        let m = untied_model(8);
        let kept = role_tensors(&m, 4, 8, StageRole::Tail, true, Some("llama"));
        assert!(kept.contains(&"output.weight".to_string()));
        assert!(kept.contains(&"output_norm.weight".to_string()));
        assert!(
            !kept.contains(&"token_embd.weight".to_string()),
            "an untied tail does NOT keep token_embd (§9.1)"
        );
    }

    /// A middle keeps NEITHER global set — the whole point of G3.
    #[test]
    fn middle_keeps_only_its_layers() {
        let m = tied_model(8);
        let kept = role_tensors(&m, 2, 6, StageRole::Middle, false, Some("llama"));
        assert!(
            !kept.contains(&"token_embd.weight".to_string()),
            "a middle drops token_embd (§9.1, G3)"
        );
        assert!(
            !kept.contains(&"output_norm.weight".to_string()),
            "a middle drops output_norm (§9.1, G3)"
        );
        assert!(kept.contains(&"blk.2.attn_norm.weight".to_string()));
        assert!(kept.contains(&"blk.5.ffn_down.weight".to_string()));
        assert!(!kept.contains(&"blk.1.attn_norm.weight".to_string()));
        assert!(!kept.contains(&"blk.6.attn_norm.weight".to_string()));
    }

    /// lfm2's `token_embd_norm` is the FINAL norm: it goes to the tail, not the
    /// head — the per-arch classification §9.1 calls for.
    #[test]
    fn lfm2_token_embd_norm_is_a_tail_tensor() {
        let m = lfm2_model(8);
        // head: token_embd only; NOT token_embd_norm.
        let head = role_tensors(&m, 0, 4, StageRole::Head, false, Some("lfm2"));
        assert!(head.contains(&"token_embd.weight".to_string()));
        assert!(
            !head.contains(&"token_embd_norm.weight".to_string()),
            "lfm2's token_embd_norm is the final norm, not a head tensor"
        );
        // tail: token_embd_norm (final norm) + token_embd (tied output matrix).
        let tail = role_tensors(&m, 4, 8, StageRole::Tail, false, Some("lfm2"));
        assert!(
            tail.contains(&"token_embd_norm.weight".to_string()),
            "lfm2's final norm belongs to the tail"
        );
        assert!(tail.contains(&"token_embd.weight".to_string()));
        // middle: neither.
        let mid = role_tensors(&m, 2, 6, StageRole::Middle, false, Some("lfm2"));
        assert!(!mid.contains(&"token_embd_norm.weight".to_string()));
        assert!(!mid.contains(&"token_embd.weight".to_string()));
    }

    /// For a non-lfm2 arch, `token_embd_norm` is an INPUT norm → head.
    #[test]
    fn non_lfm2_token_embd_norm_is_a_head_tensor() {
        assert_eq!(
            side_of("token_embd_norm.weight", Some("nomic-bert")),
            Side::Input
        );
        assert_eq!(
            side_of("token_embd_norm.weight", Some("lfm2")),
            Side::Output
        );
        assert_eq!(
            side_of("token_embd_norm.weight", Some("lfm2moe")),
            Side::Output
        );
        assert_eq!(side_of("position_embd.weight", Some("gpt2")), Side::Input);
        assert_eq!(side_of("token_embd.weight", Some("lfm2")), Side::Input);
        assert_eq!(side_of("output_norm.weight", Some("llama")), Side::Output);
        assert_eq!(side_of("output.weight", Some("llama")), Side::Output);
    }

    #[test]
    fn only_the_head_keeps_the_table_read_with_the_tokens() {
        let table = ["per_layer_token_embd.weight", "per_layer_token_embd.scale"];
        let mut m = untied_model(8);
        m.extend(table.map(t));
        for (start, end, role) in [
            (0, 4, StageRole::Head),
            (2, 6, StageRole::Middle),
            (4, 8, StageRole::Tail),
        ] {
            let kept = role_tensors(&m, start, end, role, true, Some("qwen4exp"));
            for name in table {
                assert_eq!(
                    kept.contains(&name.to_string()),
                    role == StageRole::Head,
                    "{name} in a {role:?}"
                );
            }
        }
    }

    /// Every layer reads the scaled rope frequencies, and the engine computes
    /// positions without them, and says nothing, when they are missing.
    #[test]
    fn every_part_keeps_the_rope_tensors() {
        for name in [
            "rope_freqs.weight",
            "rope_factors_long.weight",
            "rope_factors_short.weight",
        ] {
            let mut m = tied_model(8);
            m.insert(1, t(name));
            for (start, end) in [(0, 8), (0, 4), (2, 6), (4, 8)] {
                let role = role_of(start, end, 8);
                let kept = role_tensors(&m, start, end, role, false, Some("llama"));
                assert!(kept.contains(&name.to_string()), "{role:?} lost {name}");
            }
        }
    }

    #[test]
    fn whole_keeps_everything() {
        let m = untied_model(8);
        let kept = role_tensors(&m, 0, 8, StageRole::Whole, true, Some("llama"));
        assert_eq!(kept.len(), m.len(), "a whole slice keeps every tensor");
    }

    /// Cross-check `role_tensors` against an independent spec reference, for
    /// every role, on all fixture shapes — this is the §9.1 role table asserted
    /// as a table, not against the implementation.
    #[test]
    fn matches_the_spec_role_table_for_every_role() {
        struct Case {
            arch: &'static str,
            n: u32,
            tensors: Vec<TensorInfo>,
            input: Vec<&'static str>,
            output: Vec<&'static str>,
            has_output_weight: bool,
        }
        let cases = vec![
            Case {
                arch: "llama",
                n: 8,
                tensors: tied_model(8),
                input: vec!["token_embd.weight"],
                output: vec!["output_norm.weight"],
                has_output_weight: false,
            },
            Case {
                arch: "llama",
                n: 8,
                tensors: untied_model(8),
                input: vec!["token_embd.weight"],
                output: vec!["output_norm.weight", "output.weight"],
                has_output_weight: true,
            },
            Case {
                arch: "lfm2",
                n: 8,
                tensors: lfm2_model(8),
                input: vec!["token_embd.weight"],
                output: vec!["token_embd_norm.weight"],
                has_output_weight: false,
            },
        ];

        for c in &cases {
            for (start, end) in [(0, 8), (0, 4), (4, 8), (2, 6)] {
                let role = role_of(start, end, c.n);
                let got = role_tensors(
                    &c.tensors,
                    start,
                    end,
                    role,
                    c.has_output_weight,
                    Some(c.arch),
                );
                let want = spec_expected(
                    &c.tensors,
                    start,
                    end,
                    c.n,
                    &c.input,
                    &c.output,
                    c.has_output_weight,
                );
                assert_eq!(
                    got, want,
                    "{} [{start}, {end}) ({role:?}): role_tensors diverged from the §9.1 spec table\n  all: {:?}",
                    c.arch,
                    names(&c.tensors),
                );
            }
        }
    }

    #[test]
    fn role_of_classifies_each_position() {
        assert_eq!(role_of(0, 8, 8), StageRole::Whole);
        assert_eq!(role_of(0, 4, 8), StageRole::Head);
        assert_eq!(role_of(4, 8, 8), StageRole::Tail);
        assert_eq!(role_of(2, 6, 8), StageRole::Middle);
    }
}
