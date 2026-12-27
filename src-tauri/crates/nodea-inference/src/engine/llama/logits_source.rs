//! Where the generation loop's "next logits" come from.
//!
//! The decode loop in `generate` samples and reads logprobs from a
//! `LlamaContext` at a row index. That is all it needs from the thing
//! producing logits, so both a whole model and a pool's tail stage can feed it
//! through the one shared sampler chain (§8.2, §8.3): the tail runs the same
//! `sampling::build`, grammar, stop matching, logprobs and `GeneratedText`
//! assembly as whole-model generation, never a copy.

use super::context::ContextSettings;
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
/// llama.cpp choose, as a fit does), with this load's threads and KV cache
/// type. Shared with the memory estimate, so it projects the context the
/// decoder really allocates.
pub(super) fn context_params(n_ctx: Option<u32>, settings: &ContextSettings) -> LlamaContextParams {
    settings.apply(
        LlamaContextParams::default()
            .with_n_ctx(n_ctx.and_then(NonZeroU32::new))
            .with_n_batch(N_BATCH),
    )
}

/// One llama context over the whole model. The decoder allocates it at load,
/// and again only when the context is resized; every request runs on it in
/// turn.
pub(super) struct WholeModel<'m> {
    ctx: LlamaContext<'m>,
    pos: i32,
    logits_at: i32,
    /// The one-token batch `advance` refills every step.
    step: LlamaBatch,
}

impl<'m> WholeModel<'m> {
    pub(super) fn new(inner: &'m Inner, n_ctx: u32) -> Result<Self, String> {
        let ctx = inner
            .model
            .new_context(backend(), context_params(Some(n_ctx), &inner.context))
            .map_err(|e| format!("Could not create a llama.cpp context: {e}"))?;
        Ok(Self {
            ctx,
            pos: 0,
            logits_at: 0,
            step: LlamaBatch::new(1, 1),
        })
    }
}

impl LogitsSource for WholeModel<'_> {
    fn prefill(&mut self, prompt: &[LlamaToken]) -> Result<(), String> {
        // The context outlives the request: start from an empty cache.
        self.ctx.clear_kv_cache();
        self.pos = 0;
        let mut batch = LlamaBatch::new(N_BATCH as usize, 1);
        for chunk in prompt.chunks(N_BATCH as usize) {
            batch.clear();
            for (i, token) in chunk.iter().enumerate() {
                let last = self.pos as usize + i + 1 == prompt.len();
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

    fn advance(&mut self, token: LlamaToken) -> Result<(), String> {
        self.step.clear();
        self.step
            .add(token, self.pos, &[0], true)
            .map_err(|e| format!("Could not batch a token: {e}"))?;
        self.ctx
            .decode(&mut self.step)
            .map_err(|e| format!("Decode failed: {e}"))?;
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
