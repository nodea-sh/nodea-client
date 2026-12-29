//! Checkpoints of a hybrid or recurrent model's running state.
//!
//! Such a model keeps one running state per sequence, which cannot be cut
//! back to an earlier token. Reading a prompt therefore saves copies of it
//! in ordinary memory at a few positions, and a later prompt that starts
//! with the same tokens continues from the longest one.

use super::chat::ChatInputs;
use super::logits_source::reusable_prefix;
use super::slice::N_BATCH;
use super::Inner;
use llama_cpp_4::chat::ChatParams;
use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::model::AddBos;
use llama_cpp_4::token::LlamaToken;
use sysinfo::System;

/// Copy only the running state, not the attention cells, which stay in place
/// (the engine's `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`).
const PARTIAL_ONLY: u32 = llama_cpp_sys_4::LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

/// The most memory one model's checkpoints take.
const MAX_BYTES: usize = 1 << 30;

/// The part of the machine's memory a copy must leave free.
const FREE_SHARE: u64 = 16;

/// The shortest start worth a checkpoint: stopping to save one splits a
/// batch, which a short prompt feels.
const MIN_TOKENS: usize = 64;

/// How far from the prompt's end the batch boundary is looked for.
const STRIDE: usize = 128;

/// Where reading `prompt` saves checkpoints, in order: at the end of the
/// chat history, which the next turn shares; at the end of the leading system
/// messages, which other conversations share; and at a batch boundary near
/// the end, for prompts that share a start in some other way.
pub(super) fn plan(inner: &Inner, inputs: &ChatInputs, prompt: &[LlamaToken]) -> Vec<usize> {
    if prompt.len() <= MIN_TOKENS {
        return Vec::new();
    }
    // Up to where another rendering of the request reads the same. A template
    // that cannot render it has no such position.
    let shared = |applied: Result<ChatParams, String>| {
        let add_bos = if inner.model.add_bos_token() {
            AddBos::Always
        } else {
            AddBos::Never
        };
        let tokens = applied.ok()?.tokenize_prompt(&inner.model, add_bos).ok()?;
        Some(reusable_prefix(&tokens, prompt))
    };
    let history = shared(inner.apply_history(inputs));
    let system = inputs
        .system_only()
        .and_then(|system| shared(inner.apply(&system)));
    positions(prompt.len(), history, system)
}

fn positions(prompt: usize, history: Option<usize>, system: Option<usize>) -> Vec<usize> {
    let boundary = (prompt >= 2 * MIN_TOKENS).then(|| {
        let near_end = (prompt / STRIDE * STRIDE).saturating_sub(STRIDE);
        let batch = N_BATCH as usize;
        match near_end / batch * batch {
            whole if whole >= MIN_TOKENS => whole,
            _ => near_end,
        }
    });
    let mut positions: Vec<usize> = [history, system, boundary]
        .into_iter()
        .flatten()
        .filter(|&at| at >= MIN_TOKENS && at < prompt)
        .collect();
    positions.sort_unstable();
    positions.dedup();
    positions
}

/// One saved state: `lane`'s, after the first `pos` tokens it holds.
struct Checkpoint {
    lane: usize,
    pos: usize,
    state: Vec<u8>,
    /// When it was last saved or restored, for least-recently-used choices.
    used_at: u64,
}

/// The checkpoints of one context's lanes.
#[derive(Default)]
pub(super) struct Checkpoints {
    saved: Vec<Checkpoint>,
    clock: u64,
}

impl Checkpoints {
    /// The longest position `lane` can continue from within its first
    /// `shared` tokens, or 0.
    pub(super) fn longest(&self, lane: usize, shared: usize) -> usize {
        self.saved
            .iter()
            .filter(|c| c.lane == lane && c.pos <= shared)
            .map(|c| c.pos)
            .max()
            .unwrap_or(0)
    }

    /// Drop `lane`'s checkpoints past its first `keep` tokens.
    pub(super) fn truncate(&mut self, lane: usize, keep: usize) {
        self.saved.retain(|c| c.lane != lane || c.pos <= keep);
    }

    pub(super) fn clear(&mut self) {
        self.saved.clear();
    }

    /// Save the state of `lane`, whose sequence `seq` holds `pos` tokens. One
    /// that does not fit in memory is not saved.
    pub(super) fn save(&mut self, ctx: &mut LlamaContext<'_>, lane: usize, seq: i32, pos: usize) {
        if self.touch(lane, pos).is_some() {
            return;
        }
        let size = ctx.state_seq_get_size_ext(seq, PARTIAL_ONLY);
        let mut memory = System::new();
        memory.refresh_memory();
        // Not `available_memory()`: on macOS it leaves out as many pages again
        // as the memory compressor holds, down to nothing on a Mac in use.
        let total = memory.total_memory();
        let free = total.saturating_sub(memory.used_memory());
        if size == 0 || !fits(size, free, total) {
            return;
        }
        self.make_room(size);
        let mut state = vec![0; size];
        if ctx.state_seq_get_data_ext(&mut state, seq, PARTIAL_ONLY) == size {
            self.insert(lane, pos, state);
        }
    }

    /// Take `lane`, whose sequence is `seq`, back to its checkpoint at `pos`,
    /// attention cells included. When false, what the sequence holds is not to
    /// be trusted.
    pub(super) fn restore(
        &mut self,
        ctx: &mut LlamaContext<'_>,
        lane: usize,
        seq: i32,
        pos: usize,
    ) -> bool {
        let Some(at) = self.touch(lane, pos) else {
            return false;
        };
        let state = &self.saved[at].state;
        ctx.state_seq_set_data_ext(state, seq, PARTIAL_ONLY) == state.len()
            && ctx
                .clear_kv_cache_seq(Some(seq as u32), Some(pos as u32), None)
                .unwrap_or(false)
    }

    #[cfg(test)]
    pub(super) fn damage(&mut self) {
        for checkpoint in &mut self.saved {
            checkpoint.state.truncate(16);
        }
    }

    /// Mark `lane`'s checkpoint at `pos`, if there is one, as just used.
    fn touch(&mut self, lane: usize, pos: usize) -> Option<usize> {
        let at = self
            .saved
            .iter()
            .position(|c| c.lane == lane && c.pos == pos)?;
        self.clock += 1;
        self.saved[at].used_at = self.clock;
        Some(at)
    }

    fn insert(&mut self, lane: usize, pos: usize, state: Vec<u8>) {
        self.clock += 1;
        self.saved.push(Checkpoint {
            lane,
            pos,
            state,
            used_at: self.clock,
        });
    }

    /// Drop the least recently used checkpoints until `size` more bytes stay
    /// within `MAX_BYTES`.
    fn make_room(&mut self, size: usize) {
        self.saved.sort_by_key(|c| c.used_at);
        let mut held: usize = self.saved.iter().map(|c| c.state.len()).sum();
        self.saved.retain(|c| {
            let keep = held + size <= MAX_BYTES;
            if !keep {
                held -= c.state.len();
            }
            keep
        });
    }
}

/// Whether a copy of `size` bytes may be made, with `free` of the machine's
/// `total` memory free.
fn fits(size: usize, free: u64, total: u64) -> bool {
    size <= MAX_BYTES && free.saturating_sub(size as u64) >= total / FREE_SHARE
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::llama::backend;
    use llama_cpp_4::context::params::LlamaContextParams;
    use llama_cpp_4::llama_batch::LlamaBatch;
    use llama_cpp_4::model::params::LlamaModelParams;
    use llama_cpp_4::model::LlamaModel;
    use std::num::NonZeroU32;

    /// Read `tokens` on `seq` from `pos`, and return the last one's logits.
    fn read(ctx: &mut LlamaContext<'_>, seq: i32, pos: usize, tokens: &[LlamaToken]) -> Vec<f32> {
        let mut batch = LlamaBatch::new(512, 1);
        for (i, &token) in tokens.iter().enumerate() {
            let last = i + 1 == tokens.len();
            batch.add(token, (pos + i) as i32, &[seq], last).unwrap();
        }
        ctx.decode(&mut batch).unwrap();
        ctx.get_logits_ith(batch.n_tokens() - 1).to_vec()
    }

    /// A state saved at one point, after other tokens ran over it, gives the
    /// logits it gave the first time. `NODEA_TEST_HYBRID` names another GGUF.
    #[test]
    fn a_restored_state_continues_as_it_did() {
        let path = std::env::var_os("NODEA_TEST_HYBRID").map_or_else(
            || crate::test_models::get("lfm2").unwrap().path(),
            Into::into,
        );
        if !path.exists() {
            let require = std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1");
            assert!(!require, "no test model at {}", path.display());
            eprintln!("SKIP: not fetched");
            return;
        }
        let model =
            LlamaModel::load_from_file(backend(), &path, &LlamaModelParams::default()).unwrap();
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(2048))
            .with_n_seq_max(2)
            .with_kv_unified(true);
        let mut ctx = model.new_context(backend(), params).unwrap();
        let tokens = |text: &str| model.str_to_token(text, AddBos::Never).unwrap();
        let start = tokens(&"The harbour panels were cleaned on day six. ".repeat(12));
        let (a, b) = (tokens("Which row came first?"), tokens("Name one sea."));
        let seq = 1;

        read(&mut ctx, seq, 0, &start);
        let mut checkpoints = Checkpoints::default();
        checkpoints.save(&mut ctx, 0, seq, start.len());
        let first = read(&mut ctx, seq, start.len(), &a);
        assert!(checkpoints.restore(&mut ctx, 0, seq, start.len()));
        let other = read(&mut ctx, seq, start.len(), &b);
        assert!(checkpoints.restore(&mut ctx, 0, seq, start.len()));
        let again = read(&mut ctx, seq, start.len(), &a);

        assert_ne!(first, other);
        let apart = |x: &[f32], y: &[f32]| {
            x.iter()
                .zip(y)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f32::max)
        };
        assert!(apart(&first, &again) < 1e-3, "{}", apart(&first, &again));
        // Without the state the sequence cannot go back.
        let cut = ctx.clear_kv_cache_seq(Some(seq as u32), Some(start.len() as u32), None);
        assert_eq!(cut, Ok(false));
    }
    #[test]
    fn a_prompt_is_saved_at_its_history_its_system_messages_and_near_its_end() {
        // 5,350 tokens: the boundary is the whole batch below 5,120.
        assert_eq!(
            positions(5350, Some(5340), Some(700)),
            vec![700, 5120, 5340]
        );
        // With no whole batch to go down to, one to two strides from the end.
        assert_eq!(positions(500, Some(490), Some(100)), vec![100, 256, 490]);
        // No system message, or a template that cannot render one.
        assert_eq!(positions(5350, Some(5340), None), vec![5120, 5340]);
        assert_eq!(positions(5350, None, None), vec![5120]);
    }

    #[test]
    fn a_short_start_is_not_saved() {
        let (min, twice) = (MIN_TOKENS, 2 * MIN_TOKENS);
        assert_eq!(positions(min, Some(min - 1), None), Vec::<usize>::new());
        assert_eq!(positions(twice - 1, Some(min), Some(min - 1)), vec![min]);
    }

    #[test]
    fn positions_that_coincide_are_saved_once() {
        assert_eq!(positions(1500, Some(1024), Some(1024)), vec![1024]);
    }

    /// Never the whole prompt: its last token has to be read.
    #[test]
    fn a_checkpoint_leaves_a_token_to_read() {
        assert_eq!(positions(1500, Some(1500), None), vec![1024]);
    }

    fn holding(sizes: &[(usize, usize, usize)]) -> Checkpoints {
        let mut checkpoints = Checkpoints::default();
        for &(lane, pos, size) in sizes {
            checkpoints.insert(lane, pos, vec![0; size]);
        }
        checkpoints
    }

    #[test]
    fn the_longest_checkpoint_inside_the_shared_start_is_used() {
        let checkpoints = holding(&[(0, 100, 1), (0, 200, 1), (1, 150, 1)]);
        assert_eq!(checkpoints.longest(0, 199), 100);
        assert_eq!(checkpoints.longest(0, 200), 200);
        assert_eq!(checkpoints.longest(0, 99), 0);
        assert_eq!(checkpoints.longest(1, 500), 150);
        assert_eq!(checkpoints.longest(2, 500), 0);
    }

    #[test]
    fn a_shorter_lane_drops_its_later_checkpoints_only() {
        let mut checkpoints = holding(&[(0, 100, 1), (0, 200, 1), (1, 300, 1)]);
        checkpoints.truncate(0, 100);
        assert_eq!(checkpoints.longest(0, 500), 100);
        assert_eq!(checkpoints.longest(1, 500), 300);
        checkpoints.truncate(0, 0);
        assert_eq!(checkpoints.longest(0, 500), 0);
    }

    #[test]
    fn the_least_recently_used_make_room_for_a_new_one() {
        // Zeroed pages nothing writes to take no real memory.
        let third = MAX_BYTES / 3;
        let mut checkpoints = holding(&[(0, 100, third), (0, 200, third), (1, 100, third)]);
        checkpoints.make_room(MAX_BYTES - 3 * third);
        assert_eq!(checkpoints.saved.len(), 3, "it fits as it is");

        checkpoints.touch(0, 100);
        checkpoints.make_room(third);
        let left = |c: &Checkpoints| c.saved.iter().map(|c| (c.lane, c.pos)).collect::<Vec<_>>();
        assert_eq!(left(&checkpoints), vec![(1, 100), (0, 100)]);

        checkpoints.make_room(MAX_BYTES);
        assert_eq!(left(&checkpoints), vec![]);
    }

    #[test]
    fn a_copy_stays_within_the_limit_and_leaves_memory_free() {
        const GB: u64 = 1 << 30;
        assert!(fits(MAX_BYTES, 16 * GB, 16 * GB));
        assert!(!fits(MAX_BYTES + 1, 16 * GB, 16 * GB));
        // A sixteenth of 16 GB stays free.
        assert!(fits(MAX_BYTES, 2 * GB, 16 * GB));
        assert!(!fits(MAX_BYTES, 2 * GB - 1, 16 * GB));
        assert!(!fits(1, 0, 16 * GB));
    }
}
