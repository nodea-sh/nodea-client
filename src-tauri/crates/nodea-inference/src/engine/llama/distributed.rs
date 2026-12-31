//! A pool member running its own stage on its own device (§7.2, §8.4).
//!
//! `generate_pooled_streaming` runs every stage of a pool in one process. On a
//! real pool each member holds one slice, and the stages talk through the
//! backend relay: the head sends hidden states, the tail samples and sends the
//! token id back. These drivers run one stage against a `StageLink` — the
//! member's end of the relay — so the app only has to move messages:
//!
//! - `run_head`: render + tokenize (`StageSession::prepare`), send the prompt's
//!   hidden states in chunks (step 1), then one row per token id it receives;
//! - `run_middle`: hidden states in, hidden states out, step for step;
//! - `generate_tail_streaming`: hidden states in, the shared decode loop
//!   (sampler, grammar, stop, logprobs, `GeneratedText`) out, each sampled
//!   token sent back for the next step.
//!
//! Every stage checks that each input is at the position it expects, so a relay
//! that drops or repeats a message fails the request instead of corrupting it.
//!
//! Each driver runs on the slice's own context (`ModelSlice::run`): one
//! request at a time, its KV cache cleared when the request ends.

use super::chat::ChatInputs;
use super::generate::{check_fits, run_pooled, Plan};
use super::logits_source::{Logits, LogitsSource};
use super::slice::{Hidden, ModelSlice, StageOutput, StageRole, StageSession};
use crate::types::{ChatTurn, GenerationError, GenerationOptions, GenerationOutcome, TokenUpdate};
use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::model::AddBos;
use llama_cpp_4::sampling::LlamaSampler;
use llama_cpp_4::token::LlamaToken;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// Most prompt rows one prefill chunk carries (§11.2 `PREFILL_CHUNK_TOKENS`).
/// Half the batch size: each part starts on a chunk as soon as it arrives, so
/// on a slow link a 512-row chunk makes every later part wait twice as long
/// before its first rows, and the first token comes later.
pub const PREFILL_CHUNK_TOKENS: u32 = 256;

/// Largest hidden-state payload one stage message carries, under gRPC's 4 MiB
/// default (§11.2 `GRPC_MAX_STAGE_MESSAGE_BYTES`, 3.5 MB).
pub const MAX_STAGE_MESSAGE_BYTES: usize = 3_500_000;

/// The same limit on a direct `pool_stage/1` link (P2P project 1 §4.5): under
/// its 16 MiB frame limit, so a 70B f32 chunk reaches the full 256 rows.
pub const DIRECT_MAX_STAGE_MESSAGE_BYTES: usize = 16_000_000;

/// Rows per prefill chunk for hidden states of `row_width` values of
/// `value_bytes` each on the wire: `min(256, floor(limit / (row_width ·
/// value_bytes)))`, and at least one (§11.2).
pub fn prefill_chunk_tokens(row_width: u32, limit_bytes: usize, value_bytes: usize) -> u32 {
    let per_row = (row_width as usize).max(1) * value_bytes.max(1);
    ((limit_bytes / per_row) as u32).clamp(1, PREFILL_CHUNK_TOKENS)
}

/// One input the relay delivers to a stage (a `StageForward`).
#[derive(Clone, Debug, PartialEq)]
pub enum StageInput {
    /// Hidden states for a middle or tail, rows at positions `pos..`.
    Hidden {
        step: u32,
        chunk: u32,
        last_chunk: bool,
        pos: u32,
        hidden: Hidden,
    },
    /// The token the tail sampled, for the head's decode step `step`.
    Token { step: u32, pos: u32, token: u32 },
}

/// One output a stage hands to the relay (a `StageResult`).
#[derive(Clone, Debug, PartialEq)]
pub enum StageEmit {
    /// A head or middle's hidden states for `step`/`chunk`. The head sets
    /// `prompt_tokens` on step 1 chunk 0 (§8.3).
    Hidden {
        step: u32,
        chunk: u32,
        last_chunk: bool,
        hidden: Hidden,
        prompt_tokens: Option<u32>,
    },
    /// The tail sampled `token` after step `step`; it feeds the head's step+1.
    Token { step: u32, token: u32 },
}

/// A member's end of the relay. Called from a blocking thread.
pub trait StageLink {
    /// Block for the next input. `Ok(None)` when the request ended (EndStage,
    /// cancel): the stage stops.
    fn recv(&mut self) -> Result<Option<StageInput>, String>;
    fn send(&mut self, out: StageEmit) -> Result<(), String>;
    /// Largest hidden-state payload one message may carry on this link.
    fn max_message_bytes(&self) -> usize {
        MAX_STAGE_MESSAGE_BYTES
    }
    /// Bytes each hidden-state value takes on this link: 4 for f32, 2 for bf16.
    fn hidden_value_bytes(&self) -> usize {
        4
    }
}

impl<T: StageLink + ?Sized> StageLink for Box<T> {
    fn recv(&mut self) -> Result<Option<StageInput>, String> {
        (**self).recv()
    }
    fn send(&mut self, out: StageEmit) -> Result<(), String> {
        (**self).send(out)
    }
    fn max_message_bytes(&self) -> usize {
        (**self).max_message_bytes()
    }
    fn hidden_value_bytes(&self) -> usize {
        (**self).hidden_value_bytes()
    }
}

fn check_role(slice: &ModelSlice, role: StageRole) -> Result<(), String> {
    if slice.info().role != role {
        return Err(format!(
            "this device holds a {:?} slice, not a {role:?}",
            slice.info().role
        ));
    }
    Ok(())
}

fn hidden_of(out: StageOutput) -> Result<Hidden, String> {
    match out {
        StageOutput::Hidden(hidden) => Ok(hidden),
        StageOutput::Logits => Err("a non-tail stage produced logits".into()),
    }
}

fn expect_at(what: &str, got: (u32, u32), want: (u32, u32)) -> Result<(), String> {
    if got != want {
        return Err(format!(
            "{what} arrived for step {} at position {}, expected step {} at position {}",
            got.0, got.1, want.0, want.1
        ));
    }
    Ok(())
}

/// Run the head stage of one request until the link ends it. Blocking.
pub fn run_head(
    slice: &ModelSlice,
    turns: &[ChatTurn],
    options: &GenerationOptions,
    n_ctx: u32,
    link: &mut (dyn StageLink + Send),
) -> Result<(), GenerationError> {
    check_role(slice, StageRole::Head)?;
    slice.run(|stage| head(stage, slice, turns, options, n_ctx, link))?
}

fn head(
    stage: &mut StageSession<'_>,
    slice: &ModelSlice,
    turns: &[ChatTurn],
    options: &GenerationOptions,
    n_ctx: u32,
    link: &mut (dyn StageLink + Send),
) -> Result<(), GenerationError> {
    let prompt = stage
        .prepare(turns, options)
        .map_err(|e| e.to_string())?
        .as_tokens();
    if prompt.is_empty() {
        return Err("the prompt rendered to no tokens".into());
    }
    // Fail before any hidden state moves: the tail would reject it too, but
    // only after the head had prefilled the whole prompt through the pool.
    check_fits(prompt.len(), n_ctx.min(slice.n_ctx()))?;

    let chunk_rows = prefill_chunk_tokens(
        slice.info().row_width,
        link.max_message_bytes(),
        link.hidden_value_bytes(),
    ) as usize;
    let n_chunks = prompt.len().div_ceil(chunk_rows);
    let mut pos = 0u32;
    for (i, chunk) in prompt.chunks(chunk_rows).enumerate() {
        let hidden = hidden_of(
            stage
                .forward_tokens(chunk, pos)
                .map_err(|e| e.to_string())?,
        )?;
        link.send(StageEmit::Hidden {
            step: 1,
            chunk: i as u32,
            last_chunk: i + 1 == n_chunks,
            hidden,
            prompt_tokens: (i == 0).then_some(prompt.len() as u32),
        })?;
        pos += chunk.len() as u32;
    }

    let mut step = 2;
    loop {
        match link.recv()? {
            None => return Ok(()),
            Some(StageInput::Token {
                step: got_step,
                pos: got_pos,
                token,
            }) => {
                expect_at("a token", (got_step, got_pos), (step, pos))?;
                let hidden = hidden_of(
                    stage
                        .forward_tokens(&[LlamaToken(token as i32)], pos)
                        .map_err(|e| e.to_string())?,
                )?;
                link.send(StageEmit::Hidden {
                    step,
                    chunk: 0,
                    last_chunk: true,
                    hidden,
                    prompt_tokens: None,
                })?;
                pos += 1;
                step += 1;
            }
            Some(StageInput::Hidden { .. }) => {
                return Err("a head stage takes token ids, not hidden states".into())
            }
        }
    }
}

/// Run a middle stage of one request until the link ends it. Blocking.
/// `n_ctx` is unused: a middle checks no prompt length, and its context is
/// the slice's own.
pub fn run_middle(
    slice: &ModelSlice,
    _n_ctx: u32,
    link: &mut (dyn StageLink + Send),
) -> Result<(), String> {
    check_role(slice, StageRole::Middle)?;
    slice.run(|stage| middle(stage, link))?
}

fn middle(stage: &mut StageSession<'_>, link: &mut (dyn StageLink + Send)) -> Result<(), String> {
    let mut pos = 0u32;
    loop {
        match link.recv()? {
            None => return Ok(()),
            Some(StageInput::Hidden {
                step,
                chunk,
                last_chunk,
                pos: got_pos,
                hidden,
            }) => {
                if got_pos != pos {
                    return Err(format!(
                        "hidden states arrived at position {got_pos}, expected {pos}"
                    ));
                }
                let rows = hidden.n_tokens;
                let out = hidden_of(
                    stage
                        .forward_hidden(&hidden, pos)
                        .map_err(|e| e.to_string())?,
                )?;
                link.send(StageEmit::Hidden {
                    step,
                    chunk,
                    last_chunk,
                    hidden: out,
                    prompt_tokens: None,
                })?;
                pos += rows;
            }
            Some(StageInput::Token { .. }) => {
                return Err("a middle stage takes hidden states, not token ids".into())
            }
        }
    }
}

/// The tail as the decode loop's logits source: each forward's input comes
/// from the relay, and each sampled token goes back to the head.
struct RemoteTail<'a, 's, 'l> {
    stage: &'a mut StageSession<'s>,
    link: &'l mut (dyn StageLink + Send),
    step: u32,
    pos: u32,
}

impl RemoteTail<'_, '_, '_> {
    /// Forward the next input, which must be hidden states for `self.step` at
    /// `self.pos`. Returns whether it was the step's last chunk.
    fn pull(&mut self) -> Result<bool, String> {
        match self.link.recv()? {
            None => Err("the request ended before the tail finished".into()),
            Some(StageInput::Hidden {
                step,
                last_chunk,
                pos,
                hidden,
                ..
            }) => {
                expect_at("hidden states", (step, pos), (self.step, self.pos))?;
                match self
                    .stage
                    .forward_hidden(&hidden, pos)
                    .map_err(|e| e.to_string())?
                {
                    StageOutput::Logits => {}
                    StageOutput::Hidden(_) => {
                        return Err("the tail stage produced no logits".into())
                    }
                }
                self.pos += hidden.n_tokens;
                Ok(last_chunk)
            }
            Some(StageInput::Token { .. }) => {
                Err("a tail stage takes hidden states, not token ids".into())
            }
        }
    }
}

impl LogitsSource for RemoteTail<'_, '_, '_> {
    fn prefill(&mut self, prompt: &[LlamaToken]) -> Result<(), String> {
        self.step = 1;
        while !self.pull()? {}
        // The head is authoritative for the prompt; the tail renders the same
        // request and must agree on its length (§7.1).
        if self.pos as usize != prompt.len() {
            return Err(format!(
                "the head sent {} prompt rows but this tail renders the request to {} tokens",
                self.pos,
                prompt.len()
            ));
        }
        Ok(())
    }

    fn advance(&mut self, token: LlamaToken) -> Result<(), String> {
        self.link.send(StageEmit::Token {
            step: self.step,
            token: token.0 as u32,
        })?;
        self.step += 1;
        if !self.pull()? {
            return Err("a decode step arrived in more than one chunk".into());
        }
        Ok(())
    }
}

impl Logits for RemoteTail<'_, '_, '_> {
    fn logits_ctx(&self) -> &LlamaContext<'_> {
        self.stage.ctx()
    }

    fn logits_at(&self) -> i32 {
        self.stage.last_output_row()
    }

    fn sample(&mut self, sampler: &LlamaSampler) -> Result<LlamaToken, String> {
        self.stage
            .sample(sampler)
            .map(|s| LlamaToken(s.token as i32))
            .map_err(|e| e.to_string())
    }
}

fn run_tail(
    slice: &ModelSlice,
    turns: &[ChatTurn],
    options: &GenerationOptions,
    n_ctx: u32,
    cancel: &CancellationToken,
    link: &mut (dyn StageLink + Send),
    tx: &tokio::sync::mpsc::Sender<TokenUpdate>,
) -> Result<GenerationOutcome, GenerationError> {
    if options.n.unwrap_or(1) > 1 {
        return Err(GenerationError::invalid_request(
            "n > 1 is not supported for a pooled model",
        ));
    }
    check_role(slice, StageRole::Tail)?;
    slice.run(|stage| tail(stage, slice, turns, options, n_ctx, cancel, link, tx))?
}

#[allow(clippy::too_many_arguments)]
fn tail(
    stage: &mut StageSession<'_>,
    slice: &ModelSlice,
    turns: &[ChatTurn],
    options: &GenerationOptions,
    n_ctx: u32,
    cancel: &CancellationToken,
    link: &mut (dyn StageLink + Send),
    tx: &tokio::sync::mpsc::Sender<TokenUpdate>,
) -> Result<GenerationOutcome, GenerationError> {
    let n_ctx = n_ctx.min(slice.n_ctx());

    // The tail renders the request itself, for its grammar/stop/parse state and
    // to check the head's prompt length (§8.3).
    let model = slice.model();
    let inputs =
        ChatInputs::from_request(turns, options).map_err(GenerationError::invalid_request)?;
    let params = inputs.apply_params(model.add_bos_token(), model.add_eos_token());
    let applied = slice
        .templates()
        .ok_or_else(|| "the tail slice has no usable chat template".to_string())?
        .apply(&params)
        .map_err(|e| format!("the chat template could not render this request: {e}"))?;
    let add_bos = if model.add_bos_token() {
        AddBos::Always
    } else {
        AddBos::Never
    };
    let prompt = applied
        .tokenize_prompt(model, add_bos)
        .map_err(|e| format!("Could not tokenize the prompt: {e}"))?;
    let plan = Plan::with_prompt(model, n_ctx, &inputs, applied, options, prompt)?;

    let mut source = RemoteTail {
        stage,
        link,
        step: 1,
        pos: 0,
    };
    let outcome = run_pooled(model, &mut source, &plan, cancel, tx);
    // A cancel ends the link, which surfaces as an error mid-step; it is still
    // a cancellation, not a failure.
    match outcome {
        Err(_) if cancel.is_cancelled() => Ok(GenerationOutcome::Cancelled),
        other => Ok(other?),
    }
}

/// Run the tail stage of one request: hidden states in from `link`, the shared
/// decode loop's `TokenUpdate`s out through `callback`, each sampled token back
/// through `link` (after its text, §7.2). Decoding runs on a blocking thread,
/// which owns the slice for the request.
pub async fn generate_tail_streaming<L, F>(
    slice: Arc<ModelSlice>,
    turns: &[ChatTurn],
    options: &GenerationOptions,
    n_ctx: u32,
    cancel: &CancellationToken,
    mut link: L,
    mut callback: F,
) -> Result<GenerationOutcome, GenerationError>
where
    L: StageLink + Send + 'static,
    F: FnMut(TokenUpdate) -> Result<(), String>,
{
    if turns.is_empty() {
        return Err(GenerationError::invalid_request(
            "No messages in chat request",
        ));
    }
    let turns = turns.to_vec();
    let options = options.clone();
    let cancel = cancel.clone();

    let (tx, mut rx) = tokio::sync::mpsc::channel(64);
    let task = tokio::task::spawn_blocking(move || {
        run_tail(&slice, &turns, &options, n_ctx, &cancel, &mut link, &tx)
    });

    while let Some(update) = rx.recv().await {
        if let Err(error) = callback(update) {
            drop(rx);
            let _ = task.await;
            return Err(error.into());
        }
    }
    task.await
        .map_err(|e| format!("Pooled tail panicked: {e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_chunks_fit_the_message_limit() {
        // Small models: the 256-row cap binds.
        assert_eq!(prefill_chunk_tokens(1024, MAX_STAGE_MESSAGE_BYTES, 4), 256);
        // 70B class (n_embd 8192, f32 = 32 KB/row): the byte limit binds.
        let rows = prefill_chunk_tokens(8192, MAX_STAGE_MESSAGE_BYTES, 4);
        assert_eq!(rows, 106);
        assert!(rows as usize * 8192 * 4 <= MAX_STAGE_MESSAGE_BYTES);
        // bf16 rows are half as large, so twice as many fit.
        assert_eq!(prefill_chunk_tokens(8192, MAX_STAGE_MESSAGE_BYTES, 2), 213);
        // Never zero, however wide the rows.
        assert_eq!(prefill_chunk_tokens(u32::MAX, 16, 4), 1);
    }

    #[test]
    fn a_direct_link_carries_full_chunks_of_a_70b_model() {
        assert_eq!(
            prefill_chunk_tokens(8192, DIRECT_MAX_STAGE_MESSAGE_BYTES, 4),
            256
        );
        assert_eq!(
            prefill_chunk_tokens(8192, DIRECT_MAX_STAGE_MESSAGE_BYTES, 2),
            256
        );
        const {
            assert!(
                DIRECT_MAX_STAGE_MESSAGE_BYTES < 16 << 20,
                "under the frame limit"
            )
        };
    }

    struct Fixed(Option<usize>);

    impl StageLink for Fixed {
        fn recv(&mut self) -> Result<Option<StageInput>, String> {
            Ok(None)
        }
        fn send(&mut self, _out: StageEmit) -> Result<(), String> {
            Ok(())
        }
        fn max_message_bytes(&self) -> usize {
            self.0.unwrap_or(MAX_STAGE_MESSAGE_BYTES)
        }
    }

    struct Plain;

    impl StageLink for Plain {
        fn recv(&mut self) -> Result<Option<StageInput>, String> {
            Ok(None)
        }
        fn send(&mut self, _out: StageEmit) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn a_link_keeps_the_relay_limit_unless_it_says_otherwise() {
        assert_eq!(Plain.max_message_bytes(), MAX_STAGE_MESSAGE_BYTES);
        let boxed: Box<dyn StageLink + Send> =
            Box::new(Fixed(Some(DIRECT_MAX_STAGE_MESSAGE_BYTES)));
        assert_eq!(boxed.max_message_bytes(), DIRECT_MAX_STAGE_MESSAGE_BYTES);
    }
}
