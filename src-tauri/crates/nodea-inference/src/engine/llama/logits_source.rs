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
use std::sync::atomic::{AtomicU64, Ordering};

/// A source of logits for the decode loop: a whole model, or a chain of
/// stages whose tail ends in logits. `prefill` consumes the prompt; `advance`
/// feeds one sampled token back for the next step; `logits_ctx`/`logits_at`
/// expose where the most recent logits live.
pub(super) trait LogitsSource {
    fn prefill(&mut self, prompt: &[LlamaToken]) -> Result<(), String>;
    fn advance(&mut self, token: LlamaToken) -> Result<(), String>;
    fn logits_ctx(&self) -> &LlamaContext<'_>;
    fn logits_at(&self) -> i32;

    /// Prompt tokens the last `prefill` took from what the cache already
    /// held, instead of running them. Only a whole model keeps its cache
    /// between requests.
    fn reused(&self) -> usize {
        0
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
///
/// The cache outlives a request: the next prompt keeps the longest start it
/// shares with the tokens already in it (a prefix cache with one entry, the
/// last conversation), and only the rest is prefilled.
///
/// Only whole prefill batches are kept, counted from position 0. A token's
/// keys and values come out slightly different depending on the shape of the
/// batch that computed it, so a start kept at any other point, or computed one
/// token at a time while decoding, can change what greedy decoding picks. A
/// kept start of whole batches leaves every batch the rest of the prompt runs
/// as a fresh prefill would run it: the same tokens at the same positions, in
/// the same shapes, over the same cache.
pub(super) struct WholeModel<'m> {
    ctx: LlamaContext<'m>,
    pos: i32,
    logits_at: i32,
    /// The one-token batch `advance` refills every step.
    step: LlamaBatch,
    /// The tokens whose keys and values the cache holds, from position 0.
    /// Empty when the cache holds nothing that can be trusted.
    cached: Vec<LlamaToken>,
    /// How many of `cached` a prefill computed in whole batches from
    /// position 0: the most a later prompt may keep.
    whole_batches: usize,
    /// Whether the cache can be cut back to any position. A recurrent or
    /// hybrid model's state can't, so it starts every prompt afresh.
    reusable: bool,
    /// Prompt tokens the last prefill kept from the cache.
    reused: usize,
    /// The model's count of prompt tokens run (`Model::prefilled_tokens`).
    prefilled: &'m AtomicU64,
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
            cached: Vec::new(),
            whole_batches: 0,
            reusable: prefix_reusable(&inner.model),
            reused: 0,
            prefilled: &inner.prefilled,
        })
    }

    /// Empty the cache, so the next prompt starts afresh: after a failed,
    /// cancelled or panicked request, whatever the cache holds is not trusted.
    pub(super) fn forget(&mut self) {
        self.ctx.clear_kv_cache();
        self.cached.clear();
        self.whole_batches = 0;
        self.pos = 0;
    }

    /// Cut the cache back to the start `prompt` can reuse, and return its
    /// length: whole batches only, and at least the prompt's last token is
    /// always run again, since its logits are what the first sample needs.
    fn keep_prefix(&mut self, prompt: &[LlamaToken]) -> usize {
        let keep = if self.reusable {
            reusable_prefix(&self.cached, self.whole_batches, prompt)
        } else {
            0
        };
        // A partial removal can fail (a model whose state can't be cut);
        // then nothing is kept.
        let cut = keep > 0
            && (keep == self.cached.len()
                || self
                    .ctx
                    .clear_kv_cache_seq(Some(0), Some(keep as u32), None)
                    .unwrap_or(false));
        if !cut {
            self.forget();
            return 0;
        }
        self.cached.truncate(keep);
        self.whole_batches = keep;
        keep
    }
}

/// Whether a model's cache can be cut back to an arbitrary position. A
/// recurrent or hybrid model keeps a running state instead of one entry per
/// token, so it can't.
fn prefix_reusable(model: &llama_cpp_4::model::LlamaModel) -> bool {
    !model.is_recurrent() && !model.is_hybrid()
}

/// How much of `cached` `prompt` can reuse: their common start, short of the
/// prompt's last token and within the first `whole_batches` tokens, cut down
/// to whole batches.
pub(super) fn reusable_prefix(
    cached: &[LlamaToken],
    whole_batches: usize,
    prompt: &[LlamaToken],
) -> usize {
    let common = cached
        .iter()
        .zip(prompt)
        .take_while(|(a, b)| a == b)
        .count();
    let batch = N_BATCH as usize;
    common
        .min(prompt.len().saturating_sub(1))
        .min(whole_batches)
        / batch
        * batch
}

impl LogitsSource for WholeModel<'_> {
    fn prefill(&mut self, prompt: &[LlamaToken]) -> Result<(), String> {
        let keep = self.keep_prefix(prompt);
        self.reused = keep;
        self.pos = keep as i32;
        let result = self.decode_prompt(&prompt[keep..], prompt.len());
        if result.is_err() {
            self.forget();
        }
        result
    }

    fn advance(&mut self, token: LlamaToken) -> Result<(), String> {
        self.step.clear();
        self.step
            .add(token, self.pos, &[0], true)
            .map_err(|e| format!("Could not batch a token: {e}"))?;
        if let Err(e) = self.ctx.decode(&mut self.step) {
            self.forget();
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

    fn reused(&self) -> usize {
        self.reused
    }
}

impl WholeModel<'_> {
    /// Run `tokens`, the part of a `prompt_len`-token prompt the cache does
    /// not hold, from `self.pos`, in batches.
    fn decode_prompt(&mut self, tokens: &[LlamaToken], prompt_len: usize) -> Result<(), String> {
        let mut batch = LlamaBatch::new(N_BATCH as usize, 1);
        for chunk in tokens.chunks(N_BATCH as usize) {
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
            self.cached.extend_from_slice(chunk);
            if chunk.len() == N_BATCH as usize {
                self.whole_batches = self.cached.len();
            }
            self.prefilled
                .fetch_add(chunk.len() as u64, Ordering::Relaxed);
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

#[cfg(test)]
mod tests {
    use super::{prefix_reusable, reusable_prefix, N_BATCH};
    use llama_cpp_4::model::params::LlamaModelParams;
    use llama_cpp_4::model::LlamaModel;
    use llama_cpp_4::token::LlamaToken;

    fn tokens(ids: &[i32]) -> Vec<LlamaToken> {
        ids.iter().copied().map(LlamaToken).collect()
    }

    #[test]
    fn only_whole_batches_of_the_shared_start_are_kept() {
        let b = N_BATCH as i32;
        let cached: Vec<i32> = (0..3 * b + 100).collect();
        let whole = 3 * b as usize;
        let prompt = |ids: std::ops::Range<i32>, then: &[i32]| {
            let mut ids: Vec<i32> = ids.collect();
            ids.extend_from_slice(then);
            tokens(&ids)
        };
        let cached = tokens(&cached);
        // Diverging after 2.5 batches keeps 2.
        assert_eq!(
            reusable_prefix(&cached, whole, &prompt(0..5 * b / 2, &[-1])),
            2 * b as usize
        );
        // Longer than the cache: as much as was prefilled in whole batches.
        assert_eq!(
            reusable_prefix(&cached, whole, &prompt(0..4 * b, &[])),
            whole
        );
        // Not past what a prefill computed in whole batches.
        assert_eq!(
            reusable_prefix(&cached, b as usize, &prompt(0..4 * b, &[])),
            b as usize
        );
        // The same prompt, ending on a batch boundary: its last token runs
        // again, so the last batch does too.
        assert_eq!(
            reusable_prefix(&cached, whole, &prompt(0..3 * b, &[])),
            2 * b as usize
        );
        // Less than one batch in common keeps nothing.
        assert_eq!(reusable_prefix(&cached, whole, &prompt(0..b - 1, &[-1])), 0);
        assert_eq!(reusable_prefix(&[], 0, &tokens(&[1])), 0);
    }

    // The detection itself, apart from the fallback when a partial removal
    // fails: a hybrid model must not even try to reuse.
    #[test]
    fn only_a_model_whose_cache_can_be_cut_reuses_prefixes() {
        let require = std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1");
        for (name, reusable) in [("smoke", true), ("tools", true), ("lfm2", false)] {
            let path = crate::test_models::get(name).unwrap().path();
            if !path.exists() {
                assert!(
                    !require,
                    "test model {name} is missing at {}",
                    path.display()
                );
                eprintln!("SKIP {name}: not fetched");
                continue;
            }
            let params = LlamaModelParams::default().with_vocab_only(true);
            let model = LlamaModel::load_from_file(super::backend(), &path, &params).unwrap();
            assert_eq!(prefix_reusable(&model), reusable, "{name}");
        }
    }
}
