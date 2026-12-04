//! One pipeline stage: a model slice and one llama.cpp context, whose KV cache
//! holds this stage's layers for one session.
//!
//! - The first stage takes tokens; every other stage takes the previous
//!   stage's hidden states as input embeddings.
//! - Every stage but the last hands on its last layer's output, `l_out-{n-1}`,
//!   captured from the graph. All tokens are marked as output, or the last
//!   layer would keep only the last row.
//! - The last stage samples greedily.

use llama_cpp_4::context::params::LlamaContextParams;
use llama_cpp_4::context::tensor_capture::TensorCapture;
use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::llama_batch::LlamaBatch;
use llama_cpp_4::llama_batch_ext::{EmbeddingRows, LlamaBatchExt, LlamaProcessType};
use llama_cpp_4::model::{AddBos, LlamaModel, Special};
use llama_cpp_4::token::LlamaToken;
use std::mem::ManuallyDrop;
use std::num::NonZeroU32;

/// Largest batch one forward takes. The capture keeps one tensor per name, so
/// a batch split into several ubatches would lose all but the last; a single
/// ubatch of this size avoids that.
pub const N_BATCH: u32 = 512;
pub const N_CTX: u32 = 2048;

#[derive(Debug, PartialEq)]
pub enum Output {
    /// Row-major `n_tokens × n_embd`.
    Hidden { data: Vec<f32>, n_tokens: usize },
    Token {
        id: i32,
        piece: String,
        is_eog: bool,
    },
}

pub struct Stage<'m> {
    model: &'m LlamaModel,
    is_first: bool,
    is_last: bool,
    ctx: ManuallyDrop<LlamaContext<'m>>,
    /// Written by llama.cpp through the context's eval callback; freed in
    /// `Drop`, after the context.
    capture: *mut TensorCapture,
}

impl Drop for Stage<'_> {
    fn drop(&mut self) {
        // SAFETY: the context goes first, so nothing can call back into the
        // capture; `capture` came from `Box::into_raw` and is freed once.
        unsafe {
            ManuallyDrop::drop(&mut self.ctx);
            drop(Box::from_raw(self.capture));
        }
    }
}

impl<'m> Stage<'m> {
    pub fn new(model: &'m LlamaModel, is_first: bool, is_last: bool) -> Result<Self, String> {
        let last_layer = model.n_layer() as usize - 1;
        let capture = Box::into_raw(Box::new(TensorCapture::for_layers(&[last_layer])));
        let threads = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(4);
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(N_CTX))
            .with_n_batch(N_BATCH)
            .with_n_ubatch(N_BATCH)
            .with_n_threads(threads)
            .with_n_threads_batch(threads);
        // SAFETY: `capture` is a heap allocation that stays put and outlives
        // the context (see `Drop`), and is only read between forwards.
        let params = if is_last {
            params
        } else {
            unsafe { params.with_tensor_capture(&mut *capture) }
        };
        let ctx = match model.new_context(crate::backend(), params) {
            Ok(ctx) => ctx,
            Err(e) => {
                // SAFETY: no context holds it.
                drop(unsafe { Box::from_raw(capture) });
                return Err(format!("could not create a llama.cpp context: {e}"));
            }
        };
        Ok(Self {
            model,
            is_first,
            is_last,
            ctx: ManuallyDrop::new(ctx),
            capture,
        })
    }

    pub fn n_embd(&self) -> usize {
        self.model.n_embd() as usize
    }

    /// The prompt's tokens, with BOS when the model asks for one.
    pub fn tokenize(&self, text: &str) -> Result<Vec<LlamaToken>, String> {
        let bos = if self.model.add_bos_token() {
            AddBos::Always
        } else {
            AddBos::Never
        };
        self.model
            .str_to_token(text, bos)
            .map_err(|e| format!("could not tokenize: {e}"))
    }

    fn check_len(n: usize) -> Result<(), String> {
        if n == 0 || n > N_BATCH as usize {
            return Err(format!("a forward takes 1..={N_BATCH} tokens, got {n}"));
        }
        Ok(())
    }

    /// Run `tokens` at positions `pos_start..`. First stage only.
    pub fn forward_tokens(
        &mut self,
        tokens: &[LlamaToken],
        pos_start: i32,
    ) -> Result<Output, String> {
        if !self.is_first {
            return Err("only the first stage takes tokens".into());
        }
        Self::check_len(tokens.len())?;
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        for (i, &token) in tokens.iter().enumerate() {
            let output = !self.is_last || i + 1 == tokens.len();
            batch
                .add(token, pos_start + i as i32, &[0], output)
                .map_err(|e| format!("could not batch a token: {e}"))?;
        }
        self.clear_capture();
        self.ctx
            .decode(&mut batch)
            .map_err(|e| format!("decode failed: {e}"))?;
        self.output(tokens.len(), tokens.len() as i32 - 1)
    }

    /// Run the previous stage's hidden states, `n_tokens` rows of `n_embd`,
    /// at positions `pos_start..`. Every stage but the first.
    pub fn forward_hidden(
        &mut self,
        data: &[f32],
        n_tokens: usize,
        pos_start: i32,
    ) -> Result<Output, String> {
        if self.is_first {
            return Err("the first stage takes tokens, not hidden states".into());
        }
        Self::check_len(n_tokens)?;
        let n_embd = self.n_embd();
        if data.len() != n_tokens * n_embd {
            return Err(format!(
                "hidden state has {} values, expected {n_tokens} × {n_embd}",
                data.len()
            ));
        }
        let mut batch = LlamaBatchExt::new(&self.ctx).map_err(|e| e.to_string())?;
        let mut last = None;
        for (i, row) in data.chunks_exact(n_embd).enumerate() {
            let entry = batch
                .add_embedding(EmbeddingRows::row(row), 0)
                .map_err(|e| format!("could not batch a hidden state: {e}"))?;
            batch
                .set_pos(entry, pos_start + i as i32)
                .map_err(|e| e.to_string())?;
            if !self.is_last || i + 1 == n_tokens {
                batch.set_output(entry, true).map_err(|e| e.to_string())?;
            }
            last = Some(entry);
        }
        self.clear_capture();
        self.ctx
            .process(&mut batch, LlamaProcessType::Decode)
            .map_err(|e| format!("process failed: {e}"))?;
        self.output(n_tokens, last.map_or(0, |e| e.index()))
    }

    fn clear_capture(&mut self) {
        // SAFETY: no forward is running, so llama.cpp is not writing to it.
        unsafe { (*self.capture).clear() }
    }

    /// The last stage's greedy token from row `last_row`'s logits, or this
    /// stage's last-layer hidden states.
    fn output(&self, n_tokens: usize, last_row: i32) -> Result<Output, String> {
        if self.is_last {
            let logits = self.ctx.get_logits_ith(last_row);
            let id = argmax(logits) as i32;
            let token = LlamaToken(id);
            let piece = self
                .model
                .token_to_bytes(token, Special::Tokenize)
                .map(|b| String::from_utf8_lossy(&b).into_owned())
                .map_err(|e| format!("could not render token {id}: {e}"))?;
            return Ok(Output::Token {
                id,
                piece,
                is_eog: self.model.is_eog_token(token),
            });
        }

        let layer = self.model.n_layer() as usize - 1;
        // SAFETY: the forward has finished, so llama.cpp is not writing to it.
        let capture = unsafe { &*self.capture };
        let t = capture
            .get_layer(layer)
            .ok_or_else(|| format!("l_out-{layer} was not captured"))?;
        if t.n_tokens() != n_tokens || t.n_embd() != self.n_embd() {
            return Err(format!(
                "l_out-{layer} is {} × {}, expected {n_tokens} × {}",
                t.n_tokens(),
                t.n_embd(),
                self.n_embd()
            ));
        }
        Ok(Output::Hidden {
            data: t.data.clone(),
            n_tokens,
        })
    }
}

/// Index of the largest logit; the first on a tie.
fn argmax(logits: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best
}

/// Greedy generation through `stages` in process: the prompt, then one token
/// at a time, until an end-of-generation token (included) or `max_tokens`.
/// A prompt longer than [`N_BATCH`] goes through in chunks of that size.
/// With one stage over the full model this is the single-process reference.
pub fn generate(stages: &mut [Stage], prompt: &str, max_tokens: usize) -> Result<Vec<i32>, String> {
    let mut input = stages[0].tokenize(prompt)?;
    let mut pos = 0;
    while input.len() > N_BATCH as usize {
        let rest = input.split_off(N_BATCH as usize);
        forward_all(stages, &input, pos)?;
        pos += input.len() as i32;
        input = rest;
    }
    let mut tokens = Vec::new();
    while tokens.len() < max_tokens {
        let (id, is_eog) = forward_all(stages, &input, pos)?;
        pos += input.len() as i32;
        tokens.push(id);
        if is_eog {
            break;
        }
        input = vec![LlamaToken(id)];
    }
    Ok(tokens)
}

/// `tokens` at `pos..` through every stage: the last stage's greedy token
/// and whether it ends generation.
fn forward_all(
    stages: &mut [Stage],
    tokens: &[LlamaToken],
    pos: i32,
) -> Result<(i32, bool), String> {
    let mut out = stages[0].forward_tokens(tokens, pos)?;
    for stage in &mut stages[1..] {
        out = match out {
            Output::Hidden { data, n_tokens } => stage.forward_hidden(&data, n_tokens, pos)?,
            Output::Token { .. } => return Err("a middle stage returned a token".into()),
        };
    }
    match out {
        Output::Token { id, is_eog, .. } => Ok((id, is_eog)),
        Output::Hidden { .. } => Err("the last stage returned a hidden state".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_takes_the_first_of_equal_maxima() {
        assert_eq!(argmax(&[0.0, 2.0, 1.0, 2.0]), 1);
    }
}
