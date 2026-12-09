//! Where the generation loop's "next logits" come from.
//!
//! The decode loop in `generate` samples and reads logprobs from a
//! `LlamaContext` at a row index. That is all it needs from the thing
//! producing logits, so both a whole model and a pool's tail stage can feed it
//! through the one shared sampler chain (§8.2, §8.3): the tail runs the same
//! `sampling::build`, grammar, stop matching, logprobs and `GeneratedText`
//! assembly as whole-model generation, never a copy.

use super::slice::{ModelSlice, StageOutput, StageRole, StageSession, N_BATCH};
use super::{backend, Inner};
use llama_cpp_4::context::params::LlamaContextParams;
use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::llama_batch::LlamaBatch;
use llama_cpp_4::sampling::LlamaSampler;
use llama_cpp_4::token::LlamaToken;
use std::num::NonZeroU32;

/// A source of logits for the decode loop: a whole model, or a chain of
/// stages whose tail ends in logits. `prefill` consumes the prompt; `advance`
/// feeds one sampled token back for the next step; `logits_ctx`/`logits_at`
/// expose where the most recent logits live.
pub(super) trait LogitsSource {
    fn prefill(&mut self, prompt: &[LlamaToken]) -> Result<(), String>;
    fn advance(&mut self, token: LlamaToken) -> Result<(), String>;
    fn logits_ctx(&self) -> &LlamaContext<'_>;
    fn logits_at(&self) -> i32;

    /// How many tokens of the last prefill's prompt were already in the KV
    /// cache and not computed again; None for a source that never reuses one.
    fn reused(&self) -> Option<u32> {
        None
    }

    /// Sample the next token from the most recent logits. The default samples
    /// the context directly; a stage-chain tail routes it through the public
    /// `StageSession::sample` so the in-process and distributed paths share the
    /// one sampling primitive (§8.2).
    fn sample(&mut self, sampler: &LlamaSampler) -> Result<LlamaToken, String> {
        sampler
            .try_sample(self.logits_ctx(), self.logits_at())
            .map_err(|e| format!("Sampling failed: {e}"))
    }
}

/// The parameters of a whole-model context of `n_ctx` tokens (None: let
/// llama.cpp choose, as a fit does). Shared with the memory estimate, so it
/// projects the context the decoder really allocates.
pub(super) fn context_params(n_ctx: Option<u32>) -> LlamaContextParams {
    let threads = threads();
    LlamaContextParams::default()
        .with_n_ctx(n_ctx.and_then(NonZeroU32::new))
        .with_n_batch(N_BATCH)
        .with_n_threads(threads)
        .with_n_threads_batch(threads)
}

/// One llama context over the whole model. The decoder allocates it once, at
/// load, and every request runs on it in turn.
///
/// The KV cache outlives the request (nodea #359): a prompt that starts with
/// what the cache holds - the same conversation one turn later, or the next
/// choice of the same request - computes only the rest. Output is the same as
/// from an empty cache.
pub(super) struct WholeModel<'m> {
    ctx: LlamaContext<'m>,
    /// The model's sliding attention window; 0 when it has none.
    n_swa: i32,
    pos: i32,
    logits_at: i32,
    /// The tokens whose K and V are in the cache, at positions 0..len.
    cached: Vec<LlamaToken>,
    reused: u32,
}

impl<'m> WholeModel<'m> {
    pub(super) fn new(inner: &'m Inner) -> Result<Self, String> {
        let ctx = inner
            .model
            .new_context(backend(), context_params(Some(inner.n_ctx)))
            .map_err(|e| format!("Could not create a llama.cpp context: {e}"))?;
        Ok(Self {
            ctx,
            n_swa: inner.model.n_swa(),
            pos: 0,
            logits_at: 0,
            cached: Vec::new(),
            reused: 0,
        })
    }

    /// Keep the longest prefix of `prompt` the cache already holds, and drop
    /// the rest of the cache. Returns how many tokens were kept: 0 when the
    /// cache cannot be trimmed (a recurrent or hybrid model, such as LFM2,
    /// whose state cannot be rolled back) or no longer holds what a sliding
    /// window needs, in which case it is cleared.
    fn keep_prefix(&mut self, prompt: &[LlamaToken]) -> usize {
        // At least the last prompt token is decoded again: its logits are the
        // first ones sampled.
        let keep = common_prefix(&self.cached, prompt).min(prompt.len().saturating_sub(1));
        let trimmed = keep > 0
            && matches!(
                self.ctx
                    .clear_kv_cache_seq(Some(0), Some(keep as u32), None),
                Ok(true)
            )
            && window_intact(self.ctx.memory_seq_pos_min(0), keep as i32, self.n_swa);
        let keep = if trimmed { keep } else { 0 };
        if keep == 0 {
            self.ctx.clear_kv_cache();
        }
        self.cached.truncate(keep);
        keep
    }
}

/// How many leading tokens `a` and `b` share.
pub(super) fn common_prefix(a: &[LlamaToken], b: &[LlamaToken]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Whether a cache trimmed to `keep` tokens, whose oldest position still held
/// is `pos_min`, has what decoding from `keep` needs. A sliding-window layer
/// drops positions older than its window; the next token attends to the
/// `n_swa` before it, so those must still be there (llama-server's check).
pub(super) fn window_intact(pos_min: i32, keep: i32, n_swa: i32) -> bool {
    if n_swa <= 0 {
        return pos_min <= 0;
    }
    pos_min <= (keep - n_swa).max(0)
}

impl LogitsSource for WholeModel<'_> {
    fn prefill(&mut self, prompt: &[LlamaToken]) -> Result<(), String> {
        let keep = self.keep_prefix(prompt);
        self.reused = keep as u32;
        self.pos = keep as i32;
        let result = self.decode_prompt(&prompt[keep..], prompt.len());
        if result.is_err() {
            // What reached the cache is unknown: start the next request clean.
            self.ctx.clear_kv_cache();
            self.cached.clear();
        } else {
            self.cached.extend_from_slice(&prompt[keep..]);
        }
        result
    }

    fn advance(&mut self, token: LlamaToken) -> Result<(), String> {
        let mut batch = LlamaBatch::new(1, 1);
        batch
            .add(token, self.pos, &[0], true)
            .map_err(|e| format!("Could not batch a token: {e}"))?;
        if let Err(e) = self.ctx.decode(&mut batch) {
            self.ctx.clear_kv_cache();
            self.cached.clear();
            return Err(format!("Decode failed: {e}"));
        }
        self.cached.push(token);
        self.pos += 1;
        self.logits_at = 0;
        Ok(())
    }

    fn logits_ctx(&self) -> &LlamaContext<'_> {
        &self.ctx
    }

    fn logits_at(&self) -> i32 {
        self.logits_at
    }

    fn reused(&self) -> Option<u32> {
        Some(self.reused)
    }
}

impl WholeModel<'_> {
    /// Decode `rest`, the end of a prompt of `prompt_len` tokens, from
    /// `self.pos` on; only the very last token's logits are kept.
    fn decode_prompt(&mut self, rest: &[LlamaToken], prompt_len: usize) -> Result<(), String> {
        let mut batch = LlamaBatch::new(N_BATCH as usize, 1);
        for chunk in rest.chunks(N_BATCH as usize) {
            batch.clear();
            for (i, token) in chunk.iter().enumerate() {
                let last = self.pos as usize + i + 1 == prompt_len;
                batch
                    .add(*token, self.pos + i as i32, &[0], last)
                    .map_err(|e| format!("Could not batch the prompt: {e}"))?;
            }
            self.ctx
                .decode(&mut batch)
                .map_err(|e| format!("Could not decode the prompt: {e}"))?;
            self.pos += chunk.len() as i32;
        }
        self.logits_at = batch.n_tokens() - 1;
        Ok(())
    }
}

/// A head, zero or more middles, and a tail: the stage chain behind a pooled
/// request. The head takes tokens; each stage forwards hidden states on; the
/// tail ends in logits and samples through its own `StageSession::sample`, the
/// one sampling primitive the in-process and distributed paths share (§8.2).
///
/// Built either from a slice list it opens itself (`new`, the in-process
/// reference the split-equality test drives) or from sessions the caller opened
/// independently (`from_stages`, the distributed pooled path).
pub(super) struct SplitModel<'s> {
    stages: Vec<StageSession<'s>>,
    pos: i32,
}

impl<'s> SplitModel<'s> {
    /// Open sessions over `slices` in order and chain them.
    pub(super) fn new(slices: &'s [ModelSlice], n_ctx: u32) -> Result<Self, String> {
        if slices.is_empty() {
            return Err("a split needs at least one slice".into());
        }
        let stages = slices
            .iter()
            .map(|slice| slice.open(n_ctx).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_stages(stages)
    }

    /// Chain `stages` the caller opened: the first must be a head (or a whole
    /// slice if there is only one), the last a tail.
    pub(super) fn from_stages(stages: Vec<StageSession<'s>>) -> Result<Self, String> {
        if stages.is_empty() {
            return Err("a split needs at least one stage".into());
        }
        let last = stages.len() - 1;
        if stages.len() > 1 {
            if stages[0].info().role != StageRole::Head {
                return Err("the first stage must be a head".into());
            }
            if stages[last].info().role != StageRole::Tail {
                return Err("the last stage must be a tail".into());
            }
        }
        Ok(Self { stages, pos: 0 })
    }

    /// Run `tokens` at `self.pos` through every stage, leaving the tail's
    /// logits in place. A prompt longer than one batch is chunked by `prefill`.
    fn forward(&mut self, tokens: &[LlamaToken]) -> Result<(), String> {
        let pos = self.pos as u32;
        let mut out = self.stages[0]
            .forward_tokens(tokens, pos)
            .map_err(|e| e.to_string())?;
        for stage in &mut self.stages[1..] {
            let hidden = match out {
                StageOutput::Hidden(h) => h,
                StageOutput::Logits(_) => return Err("a non-tail stage produced logits".into()),
            };
            out = stage
                .forward_hidden(&hidden, pos)
                .map_err(|e| e.to_string())?;
        }
        match out {
            StageOutput::Logits(_) => {}
            StageOutput::Hidden(_) => return Err("the tail stage produced no logits".into()),
        }
        self.pos += tokens.len() as i32;
        Ok(())
    }
}

impl LogitsSource for SplitModel<'_> {
    fn prefill(&mut self, prompt: &[LlamaToken]) -> Result<(), String> {
        for chunk in prompt.chunks(N_BATCH as usize) {
            self.forward(chunk)?;
        }
        Ok(())
    }

    fn advance(&mut self, token: LlamaToken) -> Result<(), String> {
        self.forward(&[token])
    }

    fn logits_ctx(&self) -> &LlamaContext<'_> {
        self.stages.last().unwrap().ctx()
    }

    fn logits_at(&self) -> i32 {
        self.stages.last().unwrap().last_output_row()
    }

    /// Route sampling through the tail's public `StageSession::sample` — the
    /// same primitive a distributed tail calls — so there is one sampler path.
    fn sample(&mut self, sampler: &LlamaSampler) -> Result<LlamaToken, String> {
        self.stages
            .last_mut()
            .unwrap()
            .sample(sampler)
            .map(|s| LlamaToken(s.token as i32))
            .map_err(|e| e.to_string())
    }
}

fn threads() -> i32 {
    std::thread::available_parallelism()
        .map(|n| n.get() as i32)
        .unwrap_or(4)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(ids: &[i32]) -> Vec<LlamaToken> {
        ids.iter().map(|&id| LlamaToken(id)).collect()
    }

    #[test]
    fn the_common_prefix_stops_at_the_first_difference() {
        assert_eq!(
            common_prefix(&tokens(&[1, 2, 3, 4]), &tokens(&[1, 2, 9, 4])),
            2
        );
        assert_eq!(common_prefix(&tokens(&[1, 2]), &tokens(&[1, 2, 3])), 2);
        assert_eq!(common_prefix(&tokens(&[]), &tokens(&[1])), 0);
        assert_eq!(common_prefix(&tokens(&[5]), &tokens(&[1])), 0);
    }

    #[test]
    fn without_a_window_the_cache_must_start_at_zero() {
        assert!(window_intact(0, 100, 0));
        assert!(window_intact(-1, 100, 0), "an empty sequence");
        assert!(!window_intact(10, 100, 0));
    }

    #[test]
    fn a_sliding_window_needs_the_tokens_it_attends_to() {
        // Window 512: decoding from 1000 needs positions 488 onwards.
        assert!(window_intact(488, 1000, 512));
        assert!(window_intact(0, 1000, 512));
        assert!(!window_intact(489, 1000, 512));
        // Inside the first window, nothing may have been dropped.
        assert!(window_intact(0, 300, 512));
        assert!(!window_intact(1, 300, 512));
    }
}
