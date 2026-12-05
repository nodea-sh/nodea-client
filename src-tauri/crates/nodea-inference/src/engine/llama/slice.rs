//! A layer-range slice of a model and the per-request stage that runs it.
//!
//! Ported from `nodea-pipeline/src/stage.rs` (PR #42), with its GGUF rewrite
//! replaced by the fork's range load: a `ModelSlice` loads only `[start, end)`
//! of a whole or partial GGUF through `LlamaModelParams::with_layer_range`,
//! instead of writing a sliced file to disk and loading that.
//!
//! The fork renumbers a loaded range to `0..(end-start)` (so `model.n_layer()`
//! on a slice is the *range size*, and the last layer's captured output tensor
//! is `l_out-{n_layer()-1}`), while keeping each layer's original behaviour —
//! which is why layer-index-sensitive models such as gemma3 stay token-exact.
//!
//! - The head takes tokens; every other stage takes the previous stage's
//!   hidden states as input embeddings.
//! - Every stage but the tail hands on its last layer's output, captured from
//!   the graph. All tokens in a chunk are marked as output, or the capture
//!   would keep only the last row.
//! - The tail produces logits for the last row; the shared generation loop
//!   samples them with the same sampler chain whole-model generation uses.

use llama_cpp_4::context::params::LlamaContextParams;
use llama_cpp_4::context::tensor_capture::TensorCapture;
use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::llama_batch::LlamaBatch;
use llama_cpp_4::llama_batch_ext::{EmbeddingRows, LlamaBatchExt, LlamaProcessType};
use llama_cpp_4::model::params::LlamaModelParams;
use llama_cpp_4::model::LlamaModel;
use llama_cpp_4::token::LlamaToken;
use std::mem::ManuallyDrop;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;

use super::backend;
use crate::types::LoadOptions;

/// Largest batch one forward takes. The capture keeps one tensor per name, so
/// a batch split into several ubatches would lose all but the last; a single
/// ubatch of this size avoids that. Matches the engine's prompt batch size.
pub const N_BATCH: u32 = 512;

/// Architectures the fork can split by layer range. The backend never sends a
/// `LoadShard` for an arch outside this set, and `ModelSlice::load` refuses one
/// before it touches llama.cpp, so the error is ours and specific.
///
/// Kept in step with the fork's `llm_arch_supports_layer_range` allowlist; a
/// checked-in fixture shared with the backend guards against drift (§8.1).
pub const SPLITTABLE_ARCHS: &[&str] = &[
    "llama", "qwen2", "qwen2moe", "qwen3", "qwen3moe", "gemma3", "lfm2", "phi3",
];

/// Half-open layer range `[start, end)`. `end == 0` means "to the last layer".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerRange {
    pub start: u32,
    pub end: u32,
}

impl LayerRange {
    /// The whole model: every layer.
    pub fn all() -> Self {
        Self { start: 0, end: 0 }
    }
}

/// Where a range sits in the model, and so what the stage must do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageRole {
    /// Owns layer 0: tokenizes and takes tokens.
    Head,
    /// Neither first nor last: hidden states in, hidden states out.
    Middle,
    /// Owns the last layer: hidden states in, logits out.
    Tail,
    /// One slice that is the whole model: both head and tail.
    Whole,
}

/// What a loaded slice can tell us about itself.
#[derive(Clone, Debug, PartialEq)]
pub struct SliceInfo {
    pub arch: String,
    /// Layers in this slice (`range.end - range.start`), not the whole model.
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_vocab: u32,
    pub range: LayerRange,
    pub role: StageRole,
}

/// Row-major hidden states handed between stages: `n_tokens` rows of `n_embd`.
#[derive(Clone, Debug, PartialEq)]
pub struct Hidden {
    pub n_tokens: u32,
    pub n_embd: u32,
    pub dtype: HiddenDtype,
    pub data: Vec<f32>,
}

/// The element type of a `Hidden`'s data. v1 is always `F32` (Q3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HiddenDtype {
    F32,
    F16,
}

/// What a stage forward produced.
#[derive(Debug, PartialEq)]
pub enum StageOutput {
    /// A middle/head stage: this stage's last-layer hidden states.
    Hidden(Hidden),
    /// A tail stage: logits for one row, ready for the sampler chain.
    Logits(Vec<f32>),
}

/// Why a slice could not be loaded or run.
#[derive(Debug)]
pub enum SliceError {
    /// The architecture is not on `SPLITTABLE_ARCHS`.
    NotSplittable(String),
    /// A range that cannot be loaded, e.g. `start >= end` or past the model.
    BadRange(String),
    /// llama.cpp refused the load; carries its logged reason when there is one.
    Load(String),
    /// A forward failed, or was called on the wrong stage role.
    Forward(String),
}

impl std::fmt::Display for SliceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SliceError::NotSplittable(arch) => {
                write!(f, "architecture {arch:?} cannot be split by layer range")
            }
            SliceError::BadRange(m) => write!(f, "invalid layer range: {m}"),
            SliceError::Load(m) => write!(f, "could not load the slice: {m}"),
            SliceError::Forward(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for SliceError {}

/// A loaded range of a model. Cheap to open a `StageSession` from; holds no
/// per-request state itself.
pub struct ModelSlice {
    model: Arc<LlamaModel>,
    info: SliceInfo,
    n_ctx: u32,
}

impl ModelSlice {
    /// Load `range` from the GGUF at `path`. Refuses an architecture that is
    /// not splittable before touching llama.cpp.
    pub async fn load(
        path: &Path,
        range: LayerRange,
        opts: LoadOptions,
    ) -> Result<Self, SliceError> {
        if !path.exists() {
            return Err(SliceError::Load(format!("model file not found: {path:?}")));
        }
        let path = path.to_path_buf();
        tokio::task::spawn_blocking(move || load_blocking(&path, range, opts))
            .await
            .map_err(|e| SliceError::Load(format!("slice load panicked: {e}")))?
    }

    pub fn info(&self) -> &SliceInfo {
        &self.info
    }

    /// Open a per-request stage: one llama context with its own KV cache.
    /// `n_ctx` is clamped to the context this slice was loaded with.
    pub fn open(&self, n_ctx: u32) -> Result<StageSession<'_>, SliceError> {
        StageSession::new(self, n_ctx.min(self.n_ctx))
    }
}

fn load_blocking(
    path: &Path,
    range: LayerRange,
    opts: LoadOptions,
) -> Result<ModelSlice, SliceError> {
    let backend = backend();

    // Read the architecture and the whole-model layer count straight from the
    // GGUF header KVs, without loading any tensors. A tensor-mapping probe (a
    // whole-range load) would fail on a *partial* file, which physically holds
    // only its range's tensors — so reading `{arch}.block_count` from the header
    // is both cheaper and the only thing that works for both whole and partial
    // files. The refusal for a non-splittable arch stays ours and specific.
    let header = crate::partial::gguf::read_header(path)
        .map_err(|e| SliceError::Load(format!("reading GGUF header: {e}")))?;
    let arch = header.arch().unwrap_or_default().to_string();
    if !SPLITTABLE_ARCHS.contains(&arch.as_str()) {
        return Err(SliceError::NotSplittable(arch));
    }
    let n_layer_all = header
        .block_count()
        .ok_or_else(|| SliceError::Load("header has no block_count".into()))?;

    let end = if range.end == 0 {
        n_layer_all
    } else {
        range.end
    };
    if range.start >= end || end > n_layer_all {
        return Err(SliceError::BadRange(format!(
            "[{}, {}) for a model with {n_layer_all} layers",
            range.start, range.end
        )));
    }

    super::take_last_error();
    let params = LlamaModelParams::default()
        .with_n_gpu_layers(opts.n_gpu_layers)
        .with_layer_range(range.start as i32, range.end as i32);
    let model = LlamaModel::load_from_file(backend, path, &params)
        .map_err(|e| load_error(e.to_string()))?;

    let n_ctx_train = model.n_ctx_train();
    let n_ctx = if n_ctx_train > 0 {
        opts.n_ctx.min(n_ctx_train)
    } else {
        opts.n_ctx
    };

    let role = role_of(range.start, end, n_layer_all);
    let info = SliceInfo {
        arch,
        n_layer: model.n_layer() as u32,
        n_embd: model.n_embd() as u32,
        n_vocab: model.n_vocab() as u32,
        range,
        role,
    };
    Ok(ModelSlice {
        model: Arc::new(model),
        info,
        n_ctx,
    })
}

fn load_error(fallback: String) -> SliceError {
    let reason = super::take_last_error();
    SliceError::Load(if reason.is_empty() { fallback } else { reason })
}

/// The role a range plays in the model.
fn role_of(start: u32, end: u32, n_layer_all: u32) -> StageRole {
    let is_first = start == 0;
    let is_last = end == n_layer_all;
    match (is_first, is_last) {
        (true, true) => StageRole::Whole,
        (true, false) => StageRole::Head,
        (false, true) => StageRole::Tail,
        (false, false) => StageRole::Middle,
    }
}

/// One request's stage: a llama context over the slice's layers, holding this
/// stage's KV cache. The head forwards tokens, a middle forwards hidden states
/// to hidden states, the tail forwards hidden states to logits.
pub struct StageSession<'s> {
    slice: &'s ModelSlice,
    /// Freed in `Drop`, after the context, so llama.cpp cannot call back into
    /// it. `None` on a tail stage, which captures nothing.
    capture: Option<*mut TensorCapture>,
    ctx: ManuallyDrop<LlamaContext<'s>>,
    /// Batch index of the row whose logits the last tail forward left in the
    /// context, for `get_logits_ith`.
    last_output_row: i32,
}

impl Drop for StageSession<'_> {
    fn drop(&mut self) {
        // SAFETY: the context goes first, so nothing can call back into the
        // capture; `capture` came from `Box::into_raw` and is freed once.
        unsafe {
            ManuallyDrop::drop(&mut self.ctx);
            if let Some(capture) = self.capture {
                drop(Box::from_raw(capture));
            }
        }
    }
}

impl<'s> StageSession<'s> {
    fn new(slice: &'s ModelSlice, n_ctx: u32) -> Result<Self, SliceError> {
        let is_tail = matches!(slice.info.role, StageRole::Tail | StageRole::Whole);
        // The tensor to capture is this slice's last layer, which the fork
        // renumbers to `n_layer() - 1`.
        let last_layer = slice.info.n_layer as usize - 1;
        let capture = if is_tail {
            None
        } else {
            Some(Box::into_raw(Box::new(TensorCapture::for_layers(&[
                last_layer,
            ]))))
        };

        let threads = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(4);
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx))
            .with_n_batch(N_BATCH)
            .with_n_ubatch(N_BATCH)
            .with_n_threads(threads)
            .with_n_threads_batch(threads);
        let params = match capture {
            // SAFETY: `capture` is a heap allocation that stays put and
            // outlives the context (see `Drop`), read only between forwards.
            Some(capture) => unsafe { params.with_tensor_capture(&mut *capture) },
            None => params,
        };

        let ctx = match slice.model.new_context(backend(), params) {
            Ok(ctx) => ctx,
            Err(e) => {
                // SAFETY: no context holds it.
                if let Some(capture) = capture {
                    drop(unsafe { Box::from_raw(capture) });
                }
                return Err(SliceError::Load(format!(
                    "could not create a llama.cpp context: {e}"
                )));
            }
        };
        Ok(Self {
            slice,
            capture,
            ctx: ManuallyDrop::new(ctx),
            last_output_row: 0,
        })
    }

    pub fn info(&self) -> &SliceInfo {
        &self.slice.info
    }

    /// A tail stage's context, so the shared generation loop can sample and
    /// read logprobs from it exactly as it does from a whole model.
    pub(super) fn ctx(&self) -> &LlamaContext<'s> {
        &self.ctx
    }

    /// Batch index of the row whose logits the last tail forward produced.
    pub(super) fn last_output_row(&self) -> i32 {
        self.last_output_row
    }

    fn is_head(&self) -> bool {
        matches!(self.slice.info.role, StageRole::Head | StageRole::Whole)
    }

    fn is_tail(&self) -> bool {
        matches!(self.slice.info.role, StageRole::Tail | StageRole::Whole)
    }

    fn n_embd(&self) -> usize {
        self.slice.info.n_embd as usize
    }

    fn check_len(n: usize) -> Result<(), SliceError> {
        if n == 0 || n > N_BATCH as usize {
            return Err(SliceError::Forward(format!(
                "a forward takes 1..={N_BATCH} tokens, got {n}"
            )));
        }
        Ok(())
    }

    /// Head only: `tokens` at positions `pos..`. Returns this stage's hidden
    /// states, or (for a whole-model slice) logits for the last token.
    pub fn forward_tokens(
        &mut self,
        tokens: &[LlamaToken],
        pos: u32,
    ) -> Result<StageOutput, SliceError> {
        if !self.is_head() {
            return Err(SliceError::Forward("only a head stage takes tokens".into()));
        }
        Self::check_len(tokens.len())?;
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        for (i, &token) in tokens.iter().enumerate() {
            let output = !self.is_tail() || i + 1 == tokens.len();
            batch
                .add(token, pos as i32 + i as i32, &[0], output)
                .map_err(|e| SliceError::Forward(format!("could not batch a token: {e}")))?;
        }
        self.clear_capture();
        self.ctx
            .decode(&mut batch)
            .map_err(|e| SliceError::Forward(format!("decode failed: {e}")))?;
        self.output(tokens.len(), tokens.len() as i32 - 1)
    }

    /// Middle/tail: the previous stage's hidden states at positions `pos..`.
    /// A middle returns its hidden states; the tail returns logits.
    pub fn forward_hidden(&mut self, hidden: &Hidden, pos: u32) -> Result<StageOutput, SliceError> {
        if self.is_head() {
            return Err(SliceError::Forward(
                "a head stage takes tokens, not hidden states".into(),
            ));
        }
        let n_tokens = hidden.n_tokens as usize;
        Self::check_len(n_tokens)?;
        let n_embd = self.n_embd();
        if hidden.data.len() != n_tokens * n_embd {
            return Err(SliceError::Forward(format!(
                "hidden state has {} values, expected {n_tokens} × {n_embd}",
                hidden.data.len()
            )));
        }
        let mut batch =
            LlamaBatchExt::new(&self.ctx).map_err(|e| SliceError::Forward(e.to_string()))?;
        let mut last = None;
        for (i, row) in hidden.data.chunks_exact(n_embd).enumerate() {
            let entry = batch
                .add_embedding(EmbeddingRows::row(row), 0)
                .map_err(|e| SliceError::Forward(format!("could not batch a hidden state: {e}")))?;
            batch
                .set_pos(entry, pos as i32 + i as i32)
                .map_err(|e| SliceError::Forward(e.to_string()))?;
            if !self.is_tail() || i + 1 == n_tokens {
                batch
                    .set_output(entry, true)
                    .map_err(|e| SliceError::Forward(e.to_string()))?;
            }
            last = Some(entry);
        }
        self.clear_capture();
        self.ctx
            .process(&mut batch, LlamaProcessType::Decode)
            .map_err(|e| SliceError::Forward(format!("process failed: {e}")))?;
        self.output(n_tokens, last.map_or(0, |e| e.index()))
    }

    fn clear_capture(&mut self) {
        if let Some(capture) = self.capture {
            // SAFETY: no forward is running, so llama.cpp is not writing to it.
            unsafe { (*capture).clear() }
        }
    }

    /// The tail's logits for `last_row`, or this stage's last-layer hidden
    /// states. Records `last_row` for `last_output_row` so the shared loop can
    /// read the same logits straight from the context.
    fn output(&mut self, n_tokens: usize, last_row: i32) -> Result<StageOutput, SliceError> {
        if self.is_tail() {
            self.last_output_row = last_row;
            return Ok(StageOutput::Logits(
                self.ctx.get_logits_ith(last_row).to_vec(),
            ));
        }

        let layer = self.slice.info.n_layer as usize - 1;
        // SAFETY: the forward has finished, so llama.cpp is not writing to it.
        let capture = unsafe { &*self.capture.unwrap() };
        let t = capture
            .get_layer(layer)
            .ok_or_else(|| SliceError::Forward(format!("l_out-{layer} was not captured")))?;
        if t.n_tokens() != n_tokens || t.n_embd() != self.n_embd() {
            return Err(SliceError::Forward(format!(
                "l_out-{layer} is {} × {}, expected {n_tokens} × {}",
                t.n_tokens(),
                t.n_embd(),
                self.n_embd()
            )));
        }
        Ok(StageOutput::Hidden(Hidden {
            n_tokens: n_tokens as u32,
            n_embd: self.n_embd() as u32,
            dtype: HiddenDtype::F32,
            data: t.data.clone(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_of_classifies_each_position() {
        assert_eq!(role_of(0, 8, 8), StageRole::Whole);
        assert_eq!(role_of(0, 4, 8), StageRole::Head);
        assert_eq!(role_of(4, 8, 8), StageRole::Tail);
        assert_eq!(role_of(2, 6, 8), StageRole::Middle);
    }

    #[test]
    fn the_splittable_list_holds_the_suite_archs() {
        for arch in ["llama", "qwen3", "gemma3", "lfm2"] {
            assert!(SPLITTABLE_ARCHS.contains(&arch), "{arch} is not splittable");
        }
    }

    /// The allowlist must not drift from the shared fixture, which is committed
    /// byte-identical into the backend too (`backend/fixtures/splittable_archs.json`,
    /// read by `services.model_pooling`). The backend's own drift test guards its
    /// copy against the same fixture, so together they pin both sides (§8.1).
    #[test]
    fn splittable_archs_match_the_shared_fixture() {
        let fixture = include_str!("../../../fixtures/splittable_archs.json");
        let parsed: serde_json::Value = serde_json::from_str(fixture).unwrap();
        let fixture_archs: std::collections::BTreeSet<String> = parsed["archs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let ours: std::collections::BTreeSet<String> =
            SPLITTABLE_ARCHS.iter().map(|s| s.to_string()).collect();
        assert_eq!(
            ours, fixture_archs,
            "SPLITTABLE_ARCHS has drifted from fixtures/splittable_archs.json; \
             edit the fixture and both repos' copies together"
        );
    }
}
