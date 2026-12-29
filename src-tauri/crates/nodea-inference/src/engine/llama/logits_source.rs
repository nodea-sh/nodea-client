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
use llama_cpp_4::context::params::LlamaContextParams;
use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::sampling::LlamaSampler;
use llama_cpp_4::token::LlamaToken;
use std::num::NonZeroU32;

/// Where one choice's next logits are: `logits_ctx`/`logits_at` expose the
/// row, and `sample` draws the next token from it.
pub(super) trait Logits {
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

/// A source of logits for the decode loop: a whole model, or a chain of
/// stages whose tail ends in logits. `prefill` consumes the prompt; `advance`
/// feeds one sampled token back for the next step.
pub(super) trait LogitsSource: Logits {
    fn prefill(&mut self, prompt: &[LlamaToken]) -> Result<(), String>;
    fn advance(&mut self, token: LlamaToken) -> Result<(), String>;

    /// Prompt tokens the last `prefill` took from what the cache already
    /// held, instead of running them. Only a whole model keeps its cache
    /// between requests.
    fn reused(&self) -> usize {
        0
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

/// Whether a model's cache can be cut back to an arbitrary position. A
/// recurrent or hybrid model keeps a running state instead of one entry per
/// token, so it can't.
pub(super) fn prefix_reusable(model: &llama_cpp_4::model::LlamaModel) -> bool {
    !model.is_recurrent() && !model.is_hybrid()
}

/// How many of `cached`'s tokens `prompt` can reuse: their common start,
/// short of the prompt's last token, which runs again for its logits.
pub(super) fn reusable_prefix(cached: &[LlamaToken], prompt: &[LlamaToken]) -> usize {
    let common = cached
        .iter()
        .zip(prompt)
        .take_while(|(a, b)| a == b)
        .count();
    common.min(prompt.len().saturating_sub(1))
}

/// `reusable_prefix` in whole prefill batches: what is worth sharing with a
/// running request, or waiting for. Any two prompts of a model share the few
/// tokens its template starts with.
pub(super) fn shareable_prefix(held: &[LlamaToken], prompt: &[LlamaToken]) -> usize {
    let batch = N_BATCH as usize;
    reusable_prefix(held, prompt) / batch * batch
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
}

impl Logits for SplitModel<'_> {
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
    use super::{prefix_reusable, reusable_prefix, shareable_prefix, N_BATCH};
    use llama_cpp_4::model::params::LlamaModelParams;
    use llama_cpp_4::model::LlamaModel;
    use llama_cpp_4::token::LlamaToken;

    fn tokens(ids: &[i32]) -> Vec<LlamaToken> {
        ids.iter().copied().map(LlamaToken).collect()
    }

    #[test]
    fn the_shared_start_is_kept_short_of_the_last_token() {
        let cached = tokens(&[1, 2, 3, 4]);
        // Diverging after two tokens keeps those two.
        assert_eq!(reusable_prefix(&cached, &tokens(&[1, 2, 9, 4])), 2);
        // Longer than the cache: all of the cache.
        assert_eq!(reusable_prefix(&cached, &tokens(&[1, 2, 3, 4, 5])), 4);
        // The same prompt, or a shorter one: all but its last token.
        assert_eq!(reusable_prefix(&cached, &cached), 3);
        assert_eq!(reusable_prefix(&cached, &tokens(&[1, 2])), 1);
        assert_eq!(reusable_prefix(&cached, &tokens(&[9, 2])), 0);
        assert_eq!(reusable_prefix(&[], &tokens(&[1])), 0);
    }

    #[test]
    fn only_whole_batches_are_shared_with_a_running_request() {
        let b = N_BATCH as i32;
        let held = tokens(&(0..3 * b).collect::<Vec<_>>());
        let prompt = |shared: i32| {
            let mut ids: Vec<i32> = (0..shared).collect();
            ids.push(-1);
            tokens(&ids)
        };
        assert_eq!(shareable_prefix(&held, &prompt(5 * b / 2)), 2 * b as usize);
        assert_eq!(shareable_prefix(&held, &prompt(b)), b as usize);
        assert_eq!(shareable_prefix(&held, &prompt(b - 1)), 0);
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
            let model =
                LlamaModel::load_from_file(super::super::backend(), &path, &params).unwrap();
            assert_eq!(prefix_reusable(&model), reusable, "{name}");
        }
    }
}
