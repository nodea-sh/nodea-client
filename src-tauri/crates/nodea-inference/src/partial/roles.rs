//! Which tensors a layer-range slice keeps (§9.1).
//!
//! The fork's loader asks for exactly these tensors when it loads `[start, end)`
//! with `with_layer_range` (verified in `slice.rs` / the task-002 spike):
//!
//! - Every member keeps the repeating layer tensors `blk.{start}.*` …
//!   `blk.{end-1}.*`. The loader adds `bid_offset = start` only to *repeating*
//!   layer tensor names, so it looks for the original indices — the partial
//!   keeps them under their original names, unrenumbered.
//! - A head (`start == 0`) also keeps the input tensors: `token_embd.*`
//!   (and any per-arch input such as lfm2's `token_embd_norm`).
//! - A tail (`end == n_layer`) also keeps the output tensors `output_norm.*`
//!   and `output.*`. When the model ties its output to its input embeddings
//!   (no `output.weight`), the tail also keeps `token_embd.weight`.
//! - A middle keeps nothing but its layers.
//!
//! The classification is by tensor-name prefix rather than a per-arch list, so
//! it tracks the loader for every splittable arch without enumerating each
//! arch's optional tensors. It is validated against the fetched models, which
//! cover `llama`, `qwen3`, `lfm2` and `gemma3`.

use super::gguf::{Header, TensorInfo};
use crate::slice::StageRole;

/// The whole-model layer count a `blk.N.*` name refers to, if any.
pub fn blk_index(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse().ok()
}

/// The names of the tensors a slice of `[start, end)` keeps, in the original
/// file's order.
///
/// §9.1 describes the conceptual minimum (head keeps `token_embd`, tail keeps
/// `output_norm`/`output`, middle keeps nothing). The verified fork's loader is
/// stricter: `load_arch_tensors` creates `token_embd.weight` and
/// `output_norm.weight` as *required* for every range it loads (they are not
/// gated on the range), so a partial that omits either cannot load at all —
/// `check_tensor_dims: tensor 'output_norm.weight' not found`. A partial
/// therefore keeps **both non-`blk` globals on every stage**; the disk saving
/// (G3) comes from dropping the out-of-range `blk.*` layers, which dominate the
/// file. `output.weight` is kept when the model is untied; when tied the loader
/// duplicates it from `token_embd.weight`, which is already kept. See the
/// task-005 learning / Q-partial-globals.
///
/// `role` is accepted for symmetry with the rest of the subsystem but every
/// role keeps the same non-`blk` set; only the layer range differs.
pub fn role_tensors(
    tensors: &[TensorInfo],
    start: u32,
    end: u32,
    _role: StageRole,
    _has_output_weight: bool,
) -> Vec<String> {
    let mut kept = Vec::new();
    for t in tensors {
        let keep = match blk_index(&t.name) {
            // Repeating layer tensor: kept iff its original index is in range.
            Some(i) => start <= i && i < end,
            // Every non-`blk` global is required by the loader for any range:
            // token_embd(+norm) inputs, output_norm, and output when present.
            None => true,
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

    /// An untied model: also has output.weight, and an extra input norm (lfm2).
    fn untied_model(n: u32) -> Vec<TensorInfo> {
        let mut v = vec![t("token_embd.weight"), t("token_embd_norm.weight")];
        for i in 0..n {
            v.push(t(&format!("blk.{i}.attn_norm.weight")));
        }
        v.push(t("output_norm.weight"));
        v.push(t("output.weight"));
        v
    }

    #[test]
    fn blk_index_parses_only_layer_tensors() {
        assert_eq!(blk_index("blk.12.attn_norm.weight"), Some(12));
        assert_eq!(blk_index("blk.0.x"), Some(0));
        assert_eq!(blk_index("token_embd.weight"), None);
        assert_eq!(blk_index("blk.x.y"), None);
        assert_eq!(blk_index("output.weight"), None);
    }

    #[test]
    fn head_keeps_both_globals_and_its_layers() {
        let m = tied_model(8);
        let kept = role_tensors(&m, 0, 4, StageRole::Head, false);
        assert!(kept.contains(&"token_embd.weight".to_string()));
        // The loader requires output_norm for any range, so a head keeps it too.
        assert!(kept.contains(&"output_norm.weight".to_string()));
        assert!(kept.contains(&"blk.0.attn_norm.weight".to_string()));
        assert!(kept.contains(&"blk.3.ffn_down.weight".to_string()));
        assert!(!kept.contains(&"blk.4.attn_norm.weight".to_string()));
    }

    #[test]
    fn tail_keeps_both_globals_and_its_layers() {
        let m = tied_model(8);
        let kept = role_tensors(&m, 4, 8, StageRole::Tail, false);
        assert!(kept.contains(&"output_norm.weight".to_string()));
        // The loader requires token_embd for any range (and for a tied model it
        // is also the output matrix), so a tail keeps it.
        assert!(kept.contains(&"token_embd.weight".to_string()));
        assert!(kept.contains(&"blk.7.ffn_down.weight".to_string()));
        assert!(!kept.contains(&"blk.3.attn_norm.weight".to_string()));
    }

    #[test]
    fn untied_tail_keeps_output_weight() {
        let m = untied_model(8);
        let kept = role_tensors(&m, 4, 8, StageRole::Tail, true);
        assert!(kept.contains(&"output.weight".to_string()));
        assert!(kept.contains(&"output_norm.weight".to_string()));
        // All non-blk globals are kept on every stage.
        assert!(kept.contains(&"token_embd.weight".to_string()));
        assert!(kept.contains(&"token_embd_norm.weight".to_string()));
    }

    #[test]
    fn a_middle_keeps_its_layers_plus_the_required_globals() {
        let m = tied_model(8);
        let kept = role_tensors(&m, 2, 6, StageRole::Middle, false);
        // The loader builds token_embd + output_norm for a middle range too, so
        // the partial must keep them; the saving is the dropped out-of-range
        // layers.
        assert!(kept.contains(&"token_embd.weight".to_string()));
        assert!(kept.contains(&"output_norm.weight".to_string()));
        assert!(kept.contains(&"blk.2.attn_norm.weight".to_string()));
        assert!(kept.contains(&"blk.5.ffn_down.weight".to_string()));
        assert!(!kept.contains(&"blk.1.attn_norm.weight".to_string()));
        assert!(!kept.contains(&"blk.6.attn_norm.weight".to_string()));
    }

    #[test]
    fn whole_keeps_everything() {
        let m = untied_model(8);
        let kept = role_tensors(&m, 0, 8, StageRole::Whole, true);
        assert_eq!(kept.len(), m.len(), "a whole slice keeps every tensor");
    }

    #[test]
    fn role_of_classifies_each_position() {
        assert_eq!(role_of(0, 8, 8), StageRole::Whole);
        assert_eq!(role_of(0, 4, 8), StageRole::Head);
        assert_eq!(role_of(4, 8, 8), StageRole::Tail);
        assert_eq!(role_of(2, 6, 8), StageRole::Middle);
    }
}
