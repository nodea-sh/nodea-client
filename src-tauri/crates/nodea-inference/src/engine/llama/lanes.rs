//! Several requests on one whole-model context ("lanes").
//!
//! The context holds one sequence per lane over one pool of KV cells
//! (unified KV), so a single request can still use the whole context, and
//! lanes can share cells. The
//! decoder thread runs a scheduler that, each step, either prefills one
//! 512-token chunk of one lane's prompt, or decodes one token for every lane
//! that is generating, in one batch. Prompt chunks never share a batch with
//! decode tokens: a chunk then runs exactly as it would with the model to
//! itself, and a recurrent or hybrid model never mixes the two.
//!
//! Each lane keeps its last conversation's KV cache, as one lane did before:
//! a request that continues one goes to its lane and reads only what is new;
//! any other starts on an emptied lane. While other requests run, a cache
//! unused for `IDLE_CACHE` is emptied: decoding reads past every cached
//! conversation's cells.
//! When a running lane holds a longer whole-batch start, the new lane
//! shares those cells instead (its sequence is added to them, no data
//! moves), and a request whose start a running lane is still prefilling
//! waits for it at the front of the queue. A shared cell counts once
//! towards the pool.
//!
//! A hybrid or recurrent model's cache cannot be cut back, so it continues
//! from a checkpoint saved while an earlier prompt was read (`checkpoints`),
//! and shares nothing with a running lane.
//!
//! A request reserves the cells it may need before it starts: its prompt and
//! its `max_tokens`. One that sets no `max_tokens` reserves a fair share and
//! grows while cells are free; when the pool is full it ends with `length`,
//! as at the end of the context. Requests wait in a bounded queue for a lane
//! and cells; a full queue, or a wait longer than `QUEUE_WAIT`, is answered
//! with `overloaded` and when to retry.

use super::checkpoints::Checkpoints;
use super::generate::{ChoiceRun, Plan, Step, Tally};
use super::logits_source::{
    context_params, prefix_reusable, reusable_prefix, shareable_prefix, Logits,
};
use super::slice::N_BATCH;
use super::speculate::{Drafter, MAX_DRAFT};
use super::{backend, Inner};
use crate::types::{GenerationError, GenerationOutcome, TokenUpdate};
use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::llama_batch::LlamaBatch;
use llama_cpp_4::token::LlamaToken;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::Sender;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

/// Context per lane: a model gets one lane for each this many tokens of
/// context it fits, up to `MAX_LANES` (D7).
pub(super) const LANE_CONTEXT: u32 = 8192;
pub(super) const MAX_LANES: u32 = 4;

/// The longest a request waits for a lane before it is answered with
/// `overloaded` (Q3).
pub(super) const QUEUE_WAIT: Duration = Duration::from_secs(10);

/// How long a lane keeps a conversation nobody is using while other
/// requests run. Every decode step reads past the cells of every cached
/// conversation, so a kept one slows the others.
pub(super) const IDLE_CACHE: Duration = Duration::from_secs(120);

/// The most `retry_after_ms` asks a client to wait.
const MAX_RETRY_AFTER: Duration = Duration::from_secs(30);

/// How many requests a context of `n_ctx` tokens runs at once.
pub(super) fn lane_count(n_ctx: u32) -> u32 {
    (n_ctx / LANE_CONTEXT).clamp(1, MAX_LANES)
}

/// How many requests may wait for a lane.
pub(super) fn queue_cap(lanes: u32) -> usize {
    (8 * lanes as usize).clamp(8, 32)
}

/// The cells a request reserves before it starts: its prompt and what it
/// may generate. With no `max_tokens` and more than one lane, a fair share
/// of the context, prompt included, but room for at least 2,048 tokens
/// after the prompt; it grows while cells are free.
pub(super) fn reservation(plan: &Plan, n_ctx: usize, lanes: usize) -> usize {
    reserve(
        plan.prompt().len(),
        plan.max_tokens(),
        plan.max_tokens_set() || lanes <= 1,
        n_ctx,
        lanes,
    )
}

fn reserve(prompt: usize, max_tokens: usize, set: bool, n_ctx: usize, lanes: usize) -> usize {
    let whole = prompt.saturating_add(max_tokens);
    let cells = if set {
        whole
    } else {
        whole.min((n_ctx / lanes).max(prompt + MIN_FAIR_GENERATE))
    };
    cells.min(n_ctx)
}

/// `shared`, the tokens a prompt shares with a lane's cache, or 0 when that
/// is too little to be the lane's conversation: under a prefill batch, and
/// not up to `last_message_end`, where its last prompt's last message ends.
/// Every prompt shares the template's first tokens. Taking a lane for them
/// drops the rest of its cache, and keeping them pins cells that may be far
/// into the pool, which every step then reads up to.
fn same_conversation(shared: usize, last_message_end: usize) -> usize {
    if shared >= N_BATCH as usize || shared >= last_message_end {
        shared
    } else {
        0
    }
}

/// Whether a conversation unused for `idle` is no longer kept.
fn stale(idle: Duration) -> bool {
    idle >= IDLE_CACHE
}

/// The fewest tokens a fair-share reservation leaves for the reply.
const MIN_FAIR_GENERATE: usize = 2048;

/// One generation request, as the decoder receives it.
pub(super) struct Request {
    pub(super) plan: Plan,
    pub(super) cancel: CancellationToken,
    pub(super) tx: Sender<TokenUpdate>,
    pub(super) reply: oneshot::Sender<Result<GenerationOutcome, GenerationError>>,
    pub(super) queued: Instant,
    /// The `cache_epoch` when the request was made: one made before
    /// `Model::forget_cached_prompts` reuses nothing, and nothing it leaves
    /// is reused.
    pub(super) epoch: u64,
}

/// Where a request starts: on `lane`, keeping `keep` tokens of its cache,
/// or sharing the first tokens of another lane's (`borrow`).
struct Start {
    lane: usize,
    keep: usize,
    borrow: Option<(usize, usize)>,
}

impl Start {
    fn reused(&self) -> usize {
        self.borrow.map_or(self.keep, |(_, len)| len)
    }
}

/// One sequence of the context.
struct Lane {
    seq: i32,
    /// The tokens this sequence's cells hold, from position 0.
    cached: Vec<LlamaToken>,
    /// Where its last prompt's last message ends.
    last_message_end: usize,
    /// When it last finished a request, for least-recently-used choices.
    used_at: u64,
    /// When it last finished a request, for `IDLE_CACHE`.
    idle_since: Instant,
    /// The lane whose cells this one shares, and for how many tokens from
    /// position 0: those cells are counted under that lane.
    borrow: Option<(usize, usize)>,
    active: Option<Active>,
    /// The `cache_epoch` its cache was filled under.
    epoch: u64,
}

struct Active {
    req: Request,
    choice: usize,
    run: ChoiceRun,
    tally: Tally,
    started: Instant,
    /// Cells this request may hold.
    reserved: usize,
    state: State,
    drafter: Drafter,
}

enum State {
    /// Prefilling the prompt from this position.
    Prefill(usize),
    /// The token to decode next.
    Pending(LlamaToken),
}

impl Lane {
    /// Cells it holds, or may grow to hold.
    fn held(&self) -> usize {
        match &self.active {
            Some(active) => active.reserved.max(self.cached.len()),
            None => self.cached.len(),
        }
    }
}

/// One row of a decoded batch: one lane's logits.
struct Row<'a, 'm> {
    ctx: &'a LlamaContext<'m>,
    row: i32,
}

impl Logits for Row<'_, '_> {
    fn logits_ctx(&self) -> &LlamaContext<'_> {
        self.ctx
    }

    fn logits_at(&self) -> i32 {
        self.row
    }
}

pub(super) struct Scheduler<'m> {
    inner: &'m Inner,
    ctx: LlamaContext<'m>,
    n_ctx: usize,
    lanes: Vec<Lane>,
    queue: VecDeque<Request>,
    /// Whether a sequence's cache can be cut back to any position. If not,
    /// it goes back to one of its `checkpoints`.
    reusable: bool,
    checkpoints: Checkpoints,
    clock: u64,
    last_was_prefill: bool,
    /// Decode steps per second, as last measured, for `retry_after_ms`.
    steps_per_s: f64,
}

impl<'m> Scheduler<'m> {
    pub(super) fn new(inner: &'m Inner, n_ctx: u32) -> Result<Self, String> {
        let lanes = inner.lanes_for(n_ctx);
        let mut params = context_params(Some(n_ctx), &inner.context);
        if lanes > 1 {
            params = params.with_n_seq_max(lanes).with_kv_unified(true);
        }
        let ctx = inner
            .model
            .new_context(backend(), params)
            .map_err(|e| format!("Could not create a context: {e}"))?;
        Ok(Self {
            inner,
            ctx,
            n_ctx: n_ctx as usize,
            lanes: (0..lanes)
                .map(|seq| Lane {
                    seq: seq as i32,
                    cached: Vec::new(),
                    last_message_end: 0,
                    used_at: 0,
                    idle_since: Instant::now(),
                    borrow: None,
                    active: None,
                    epoch: inner.cache_epoch.load(Ordering::SeqCst),
                })
                .collect(),
            queue: VecDeque::new(),
            reusable: prefix_reusable(&inner.model),
            checkpoints: Checkpoints::default(),
            clock: 0,
            last_was_prefill: false,
            steps_per_s: 0.0,
        })
    }

    /// Whether no request is running or waiting.
    pub(super) fn idle(&self) -> bool {
        self.queue.is_empty() && self.lanes.iter().all(|l| l.active.is_none())
    }

    /// Whether a request is running.
    pub(super) fn running(&self) -> bool {
        self.lanes.iter().any(|l| l.active.is_some())
    }

    /// Queue `req`, or answer it with `overloaded` when the queue is full.
    pub(super) fn enqueue(&mut self, req: Request) {
        if self.queue.len() >= queue_cap(self.lanes.len() as u32) {
            let retry = self.retry_after();
            let _ = req.reply.send(Err(GenerationError::overloaded(
                "Every lane of this model is busy and its queue is full",
                retry,
            )));
            return;
        }
        self.queue.push_back(req);
        self.publish();
    }

    /// The queued requests, for a rebuilt context to take over.
    pub(super) fn take_queue(&mut self) -> Vec<Request> {
        let queued = self.queue.drain(..).collect();
        self.publish();
        queued
    }

    /// Answer every queued request: the decoder is going away.
    pub(super) fn drain_queue(&mut self, why: &str) {
        for req in self.queue.drain(..) {
            let _ = req.reply.send(Err(why.to_string().into()));
        }
        self.publish();
    }

    /// One round: drop what waited too long or was cancelled, start what
    /// fits (unless `admit` is false), then run one step.
    pub(super) fn tick(&mut self, admit: bool) {
        self.expire();
        if admit {
            self.admit();
        }
        self.drop_stale();
        if catch_unwind(AssertUnwindSafe(|| self.step())).is_err() {
            // What a panicking step leaves in the cache is not trusted.
            eprintln!("A decode step panicked; ending the requests it served");
            for i in 0..self.lanes.len() {
                if self.lanes[i].active.is_some() {
                    self.end(i, Err("Generation panicked".to_string().into()));
                }
            }
            self.ctx.clear_kv_cache();
            self.checkpoints.clear();
            for lane in &mut self.lanes {
                lane.cached.clear();
                lane.borrow = None;
            }
        }
        self.publish();
    }

    /// While requests run, empty idle lanes' caches unused for
    /// `IDLE_CACHE`. A request starting on one has taken it already.
    fn drop_stale(&mut self) {
        if !self.running() {
            return;
        }
        for i in 0..self.lanes.len() {
            let lane = &self.lanes[i];
            if lane.active.is_none() && !lane.cached.is_empty() && stale(lane.idle_since.elapsed())
            {
                self.forget(i);
            }
        }
    }

    fn publish(&self) {
        let running = self.lanes.iter().filter(|l| l.active.is_some()).count();
        self.inner.running.store(running as u32, Ordering::Relaxed);
        self.inner
            .queued
            .store(self.queue.len() as u32, Ordering::Relaxed);
    }

    fn expire(&mut self) {
        let retry = self.retry_after();
        let mut kept = VecDeque::with_capacity(self.queue.len());
        for req in self.queue.drain(..) {
            if req.cancel.is_cancelled() || req.tx.is_closed() {
                let _ = req.reply.send(Ok(GenerationOutcome::Cancelled));
            } else if req.queued.elapsed() >= QUEUE_WAIT {
                let _ = req.reply.send(Err(GenerationError::overloaded(
                    "Every lane of this model stayed busy",
                    retry,
                )));
            } else {
                kept.push_back(req);
            }
        }
        self.queue = kept;
    }

    /// When a lane is likely to be free: the soonest any running request
    /// reaches its reservation at the measured decode rate.
    fn retry_after(&self) -> Duration {
        let soonest = self
            .lanes
            .iter()
            .filter_map(|l| {
                l.active
                    .as_ref()
                    .map(|a| a.reserved.saturating_sub(l.cached.len()))
            })
            .min();
        let seconds = match soonest {
            Some(tokens) if self.steps_per_s > 0.0 => tokens as f64 / self.steps_per_s,
            _ => 1.0,
        };
        Duration::from_secs(seconds.ceil().max(1.0) as u64).min(MAX_RETRY_AFTER)
    }

    /// Start queued requests, oldest first, while a lane and the cells they
    /// reserve are free.
    fn admit(&mut self) {
        self.forget_earlier_epochs();
        while let Some(front) = self.queue.front() {
            // A request made before the cache was forgotten matches nothing:
            // it starts on an empty lane, its room counted in full.
            let stale = front.epoch != self.epoch();
            let prompt = if stale { &[] } else { front.plan.prompt() };
            let Some(start) = self.pick_lane(prompt) else {
                return;
            };
            if self.prefilling_more_of(prompt, start.reused()) {
                return;
            }
            let need = reservation(&front.plan, self.n_ctx, self.lanes.len());
            let shared = start.borrow.map_or(0, |(_, len)| len);
            let lender = start.borrow.map(|(lender, _)| lender);
            if !self.make_room(start.lane, start.keep, need.saturating_sub(shared), lender) {
                return;
            }
            let req = self.queue.pop_front().expect("front was Some");
            let lane = start.lane;
            self.lanes[lane].epoch = req.epoch;
            let keep = match start.borrow {
                _ if stale => {
                    self.forget(lane);
                    0
                }
                Some((lender, len)) => self.share(lender, lane, len),
                None => self.cut(lane, start.keep),
            };
            self.lanes[lane].last_message_end = req.plan.last_message_end(&self.inner.model);
            match ChoiceRun::new(&self.inner.model, &req.plan, 0) {
                Ok(run) => {
                    let tally = Tally::with_cached(keep);
                    self.lanes[lane].active = Some(Active {
                        req,
                        choice: 0,
                        run,
                        tally,
                        started: Instant::now(),
                        reserved: need,
                        state: State::Prefill(keep),
                        drafter: Drafter::default(),
                    });
                }
                Err(error) => {
                    eprintln!("{error}");
                    let _ = req.reply.send(Err(error.into()));
                }
            }
        }
    }

    fn epoch(&self) -> u64 {
        self.inner.cache_epoch.load(Ordering::SeqCst)
    }

    /// Empty idle lanes whose cache was filled before the last
    /// `Model::forget_cached_prompts`; a running one is emptied once it ends.
    fn forget_earlier_epochs(&mut self) {
        let now = self.epoch();
        for i in 0..self.lanes.len() {
            if self.lanes[i].active.is_none() && self.lanes[i].epoch != now {
                self.forget(i);
                self.lanes[i].epoch = now;
            }
        }
    }

    /// Where `prompt` starts: the idle lane whose cache shares the longest
    /// start with it, if long enough to be the same conversation; otherwise
    /// the one used least recently, emptied. Or, when a running lane shares a
    /// longer one, an idle lane to share it on (an empty one first, then the
    /// one used least recently).
    fn pick_lane(&self, prompt: &[LlamaToken]) -> Option<Start> {
        let idle = || (0..self.lanes.len()).filter(move |&i| self.lanes[i].active.is_none());
        let kept =
            |i: usize| same_conversation(self.keepable(i, prompt), self.lanes[i].last_message_end);
        let lane = idle().max_by_key(|&i| (kept(i), std::cmp::Reverse(self.lanes[i].used_at)))?;
        let keep = kept(lane);
        let running = (0..self.lanes.len())
            .filter(|&i| self.lanes[i].active.is_some())
            .map(|i| (i, self.shareable(i, prompt)))
            .max_by_key(|&(_, len)| len)
            .filter(|&(_, len)| len > keep);
        Some(match running {
            Some(borrow) => Start {
                lane: idle()
                    .min_by_key(|&i| (!self.lanes[i].cached.is_empty(), self.lanes[i].used_at))
                    .expect("an idle lane"),
                keep: 0,
                borrow: Some(borrow),
            },
            None => Start {
                lane,
                keep,
                borrow: None,
            },
        })
    }

    /// Whether a running lane still prefilling its prompt will compute more
    /// whole batches of `prompt`'s start than `reused`: the request then
    /// waits to share them.
    fn prefilling_more_of(&self, prompt: &[LlamaToken], reused: usize) -> bool {
        self.reusable
            && self.lanes.iter().any(|lane| {
                let Some(active) = &lane.active else {
                    return false;
                };
                lane.epoch == self.epoch()
                    && matches!(active.state, State::Prefill(_))
                    && shareable_prefix(active.req.plan.prompt(), prompt) > reused
            })
    }

    /// Give `lane` the cells `lender` holds for its first `len` tokens.
    /// Returns how many it now holds: nothing when they cannot be shared.
    fn share(&mut self, lender: usize, lane: usize, len: usize) -> usize {
        self.forget(lane);
        let (from, to) = (self.lanes[lender].seq, self.lanes[lane].seq);
        if self
            .ctx
            .copy_kv_cache_seq(from, to, Some(0), Some(len as u32))
            .is_err()
        {
            return 0;
        }
        eprintln!("Lane {lane} shares {len} prompt tokens from lane {lender}");
        let cached = self.lanes[lender].cached[..len].to_vec();
        let state = &mut self.lanes[lane];
        state.cached = cached;
        state.borrow = Some((lender, len));
        len
    }

    /// Tokens of `prompt` that running `lane` can share with it.
    fn shareable(&self, lane: usize, prompt: &[LlamaToken]) -> usize {
        if !self.reusable || self.lanes[lane].epoch != self.epoch() {
            return 0;
        }
        shareable_prefix(&self.lanes[lane].cached, prompt)
    }

    /// Tokens of `prompt` that idle `lane` can keep.
    fn keepable(&self, lane: usize, prompt: &[LlamaToken]) -> usize {
        let shared = reusable_prefix(&self.lanes[lane].cached, prompt);
        if self.reusable {
            shared
        } else {
            self.checkpoints.longest(lane, shared)
        }
    }

    /// Free cells for `need` on `lane`, which keeps its first `kept` tokens,
    /// by emptying other idle lanes' caches (never `lender`'s), least
    /// recently used first. False when running
    /// requests hold too much.
    fn make_room(&mut self, lane: usize, kept: usize, need: usize, lender: Option<usize>) -> bool {
        loop {
            if self.used(Some((lane, kept))) + need <= self.n_ctx {
                return true;
            }
            let victim = (0..self.lanes.len())
                .filter(|&i| {
                    i != lane
                        && Some(i) != lender
                        && self.lanes[i].active.is_none()
                        && !self.lanes[i].cached.is_empty()
                })
                .min_by_key(|&i| self.lanes[i].used_at);
            match victim {
                Some(i) => self.forget(i),
                None => return false,
            }
        }
    }

    /// Cells the lanes hold or may grow to hold, a cell several share
    /// counted once. With `skip` as (lane, kept), that lane is left out and
    /// will keep only its first `kept` tokens' cells.
    fn used(&self, skip: Option<(usize, usize)>) -> usize {
        (0..self.lanes.len())
            .filter(|&i| skip.is_none_or(|(lane, _)| lane != i))
            .map(|i| {
                let lane = &self.lanes[i];
                let shared = match (lane.borrow, skip) {
                    (Some((lender, len)), Some((skipped, kept))) if lender == skipped => {
                        len.min(kept)
                    }
                    (Some((_, len)), _) => len,
                    (None, _) => 0,
                };
                lane.held().saturating_sub(shared)
            })
            .sum()
    }

    /// `lane` now holds only its first `len` tokens: what it and the lanes
    /// sharing its cells share shrinks to that.
    fn shrink_borrows(&mut self, lane: usize, len: usize) {
        for (i, state) in self.lanes.iter_mut().enumerate() {
            if let Some((lender, shared)) = state.borrow {
                if i == lane || lender == lane {
                    let shared = shared.min(len);
                    state.borrow = (shared > 0).then_some((lender, shared));
                }
            }
        }
    }

    /// Cut `lane`'s cache back to its first `keep` tokens. Returns what was
    /// kept: nothing when the cut cannot be made.
    fn cut(&mut self, lane: usize, keep: usize) -> usize {
        let seq = self.lanes[lane].seq;
        let len = self.lanes[lane].cached.len();
        let cut = keep > 0
            && if self.reusable {
                keep == len
                    || self
                        .ctx
                        .clear_kv_cache_seq(Some(seq as u32), Some(keep as u32), None)
                        .unwrap_or(false)
            } else {
                self.checkpoints.restore(&mut self.ctx, lane, seq, keep)
            };
        if !cut {
            self.forget(lane);
            return 0;
        }
        self.checkpoints.truncate(lane, keep);
        self.shrink_borrows(lane, keep);
        let lane = &mut self.lanes[lane];
        lane.cached.truncate(keep);
        keep
    }

    /// Empty `lane`'s cache: after a failed, cancelled or panicked request,
    /// whatever it holds is not trusted.
    fn forget(&mut self, lane: usize) {
        let seq = self.lanes[lane].seq as u32;
        let _ = self.ctx.clear_kv_cache_seq(Some(seq), None, None);
        self.checkpoints.truncate(lane, 0);
        self.shrink_borrows(lane, 0);
        let lane = &mut self.lanes[lane];
        lane.cached.clear();
    }

    /// One prompt chunk of the request that started first, or one decode
    /// token for every generating lane. With both waiting they take turns,
    /// so prompts do not stall replies, nor replies new prompts.
    fn step(&mut self) {
        let prefilling = (0..self.lanes.len())
            .filter(|&i| {
                matches!(
                    self.lanes[i].active.as_ref().map(|a| &a.state),
                    Some(State::Prefill(_))
                )
            })
            .min_by_key(|&i| self.lanes[i].active.as_ref().map(|a| a.started));
        let decoding: Vec<usize> = (0..self.lanes.len())
            .filter(|&i| {
                matches!(
                    self.lanes[i].active.as_ref().map(|a| &a.state),
                    Some(State::Pending(_))
                )
            })
            .collect();
        match prefilling {
            Some(lane) if decoding.is_empty() || !self.last_was_prefill => {
                self.last_was_prefill = true;
                self.prefill(lane);
            }
            _ if !decoding.is_empty() => {
                self.last_was_prefill = false;
                self.decode(&decoding);
            }
            _ => {}
        }
    }

    /// Run the next chunk of `lane`'s prompt, in a batch of its own. A chunk
    /// ends where a checkpoint is to be saved.
    fn prefill(&mut self, lane: usize) {
        let active = self.lanes[lane].active.as_ref().expect("prefilling");
        if active.req.cancel.is_cancelled() {
            eprintln!("Generation cancelled by the backend");
            self.end(lane, Ok(GenerationOutcome::Cancelled));
            return;
        }
        let State::Prefill(from) = active.state else {
            return;
        };
        let prompt = active.req.plan.prompt();
        let checkpoint = active.req.plan.checkpoints().iter().find(|&&at| at > from);
        let to = (from + N_BATCH as usize)
            .min(prompt.len())
            .min(checkpoint.copied().unwrap_or(usize::MAX));
        let checkpoint = checkpoint == Some(&to);
        let seq = self.lanes[lane].seq;
        let mut batch = LlamaBatch::new(N_BATCH as usize, 1);
        for (pos, &token) in prompt.iter().enumerate().take(to).skip(from) {
            if let Err(e) = batch.add(token, pos as i32, &[seq], pos + 1 == prompt.len()) {
                self.end(lane, Err(format!("Could not batch the prompt: {e}").into()));
                return;
            }
        }
        if let Err(e) = self.ctx.decode(&mut batch) {
            self.end(
                lane,
                Err(format!("Could not decode the prompt: {e}").into()),
            );
            return;
        }
        let len = prompt.len();
        let chunk = prompt[from..to].to_vec();
        self.lanes[lane].cached.extend_from_slice(&chunk);
        self.inner
            .prefilled
            .fetch_add(chunk.len() as u64, Ordering::Relaxed);
        if checkpoint {
            self.checkpoints.save(&mut self.ctx, lane, seq, to);
        }
        if to < len {
            self.lanes[lane].active.as_mut().expect("prefilling").state = State::Prefill(to);
        } else {
            self.sample(lane, batch.n_tokens() - 1);
        }
    }

    /// Decode the next token of each of `lanes` in one batch, each followed
    /// by its draft, if any.
    fn decode(&mut self, lanes: &[usize]) {
        let started = Instant::now();
        let mut batch = LlamaBatch::new(lanes.len() * (1 + MAX_DRAFT), self.lanes.len() as i32);
        // (lane, its first row, the tokens it feeds: its pending token, then
        // its draft)
        let mut rows = Vec::with_capacity(lanes.len());
        for &lane in lanes {
            if !self.room_for_one(lane) {
                // The pool is full: this reply ends here, as at the end of
                // the context.
                self.finish_choice(lane);
                continue;
            }
            let State::Pending(token) = self.lanes[lane].active.as_ref().expect("decoding").state
            else {
                continue;
            };
            let mut fed = vec![token];
            fed.extend(self.draft(lane, token));
            let state = &self.lanes[lane];
            let first = batch.n_tokens();
            let added = fed.iter().enumerate().try_for_each(|(i, &token)| {
                batch.add(token, (state.cached.len() + i) as i32, &[state.seq], true)
            });
            if let Err(e) = added {
                self.end(lane, Err(format!("Could not batch a token: {e}").into()));
                continue;
            }
            rows.push((lane, first, fed));
        }
        if rows.is_empty() {
            return;
        }
        if let Err(e) = self.ctx.decode(&mut batch) {
            for &(lane, _, _) in &rows {
                self.end(lane, Err(format!("Decode failed: {e}").into()));
            }
            return;
        }
        let seconds = started.elapsed().as_secs_f64();
        if seconds > 0.0 {
            self.steps_per_s = 1.0 / seconds;
        }
        for (lane, first, fed) in rows {
            self.check(lane, first, &fed);
        }
    }

    /// A draft for `lane` to check after `pending`: none for a model whose
    /// cache cannot be cut back, and never past the cells its reservation
    /// holds.
    fn draft(&mut self, lane: usize, pending: LlamaToken) -> Vec<LlamaToken> {
        if !self.reusable || !self.inner.speculate.load(Ordering::Relaxed) {
            return Vec::new();
        }
        let Lane { cached, active, .. } = &mut self.lanes[lane];
        let active = active.as_mut().expect("decoding");
        let room = active
            .reserved
            .min(self.n_ctx)
            .saturating_sub(cached.len() + 1);
        active.drafter.draft(cached, pending, room)
    }

    /// Read `lane`'s rows from `first`: the logits after each of `fed`, its
    /// pending token and then its draft. A draft token is kept while it is
    /// the token the lane samples; the cells of the rest are dropped.
    fn check(&mut self, lane: usize, first: i32, fed: &[LlamaToken]) {
        let from = self.lanes[lane].cached.len();
        let mut kept = 0;
        for (i, &token) in fed.iter().enumerate() {
            self.lanes[lane].cached.push(token);
            kept += 1;
            self.sample(lane, first + i as i32);
            let sampled = match self.lanes[lane].active.as_ref().map(|a| &a.state) {
                Some(State::Pending(sampled)) => Some(*sampled),
                _ => None,
            };
            if sampled.is_none() || sampled != fed.get(i + 1).copied() {
                break;
            }
        }
        let drafted = fed.len() - 1;
        if drafted == 0 {
            return;
        }
        let accepted = kept - 1;
        self.inner
            .drafted
            .fetch_add(drafted as u64, Ordering::Relaxed);
        self.inner
            .accepted
            .fetch_add(accepted as u64, Ordering::Relaxed);
        if let Some(active) = self.lanes[lane].active.as_mut() {
            active.drafter.record(drafted, accepted);
        }
        // The rejected tokens' cells, if the choice that fed them still
        // holds them.
        if kept < fed.len() && self.lanes[lane].cached.len() == from + kept {
            let seq = self.lanes[lane].seq as u32;
            let cut = self
                .ctx
                .clear_kv_cache_seq(Some(seq), Some((from + kept) as u32), None)
                .unwrap_or(false);
            if !cut {
                self.end(
                    lane,
                    Err("Could not drop a rejected draft".to_string().into()),
                );
                self.forget(lane);
            }
        }
    }

    /// Whether `lane` may take one more cell: within its reservation, or the
    /// reservation can grow into free cells.
    fn room_for_one(&mut self, lane: usize) -> bool {
        let len = self.lanes[lane].cached.len();
        let reserved = self.lanes[lane].active.as_ref().expect("running").reserved;
        if len < reserved {
            return true;
        }
        if self.used(None) < self.n_ctx {
            self.lanes[lane].active.as_mut().expect("running").reserved = reserved + 1;
            return true;
        }
        // Idle lanes' caches give way to a running reply.
        let victim = (0..self.lanes.len())
            .filter(|&i| self.lanes[i].active.is_none() && !self.lanes[i].cached.is_empty())
            .min_by_key(|&i| self.lanes[i].used_at);
        match victim {
            Some(i) => {
                self.forget(i);
                self.room_for_one(lane)
            }
            None => false,
        }
    }

    /// Read `lane`'s logits at `row` of the batch just decoded.
    fn sample(&mut self, lane: usize, row: i32) {
        let model = &self.inner.model;
        let ctx = &self.ctx;
        let active = self.lanes[lane].active.as_mut().expect("running");
        let step = catch_unwind(AssertUnwindSafe(|| {
            active.run.step(
                model,
                &active.req.plan,
                &active.req.tx,
                &mut Row { ctx, row },
                &active.req.cancel,
            )
        }));
        match step {
            Ok(Ok(Step::Feed(token))) => active.state = State::Pending(token),
            Ok(Ok(Step::Finished)) => self.finish_choice(lane),
            Ok(Ok(Step::Cancelled)) => self.end(lane, Ok(GenerationOutcome::Cancelled)),
            Ok(Err(error)) => self.end(lane, Err(error.into())),
            Err(_) => self.end(lane, Err("Generation panicked".to_string().into())),
        }
    }

    /// Send the end of `lane`'s current choice, then start the next one or
    /// end the request.
    fn finish_choice(&mut self, lane: usize) {
        let active = self.lanes[lane].active.as_mut().expect("running");
        let model = &self.inner.model;
        let next = active.choice + 1;
        let run = match ChoiceRun::new(model, &active.req.plan, next.min(active.req.plan.n() - 1)) {
            Ok(run) => std::mem::replace(&mut active.run, run),
            Err(error) => {
                self.end(lane, Err(error.into()));
                return;
            }
        };
        match run.finish(&active.req.plan, &active.req.tx, &mut active.tally) {
            Ok(Some(())) if next < active.req.plan.n() => {
                active.choice = next;
                let prompt = active.req.plan.prompt().to_vec();
                let keep = self.keepable(lane, &prompt);
                let keep = self.cut(lane, keep);
                self.lanes[lane].active.as_mut().expect("running").state = State::Prefill(keep);
            }
            Ok(Some(())) => self.end(lane, Ok(GenerationOutcome::Completed)),
            Ok(None) => self.end(lane, Ok(GenerationOutcome::Cancelled)),
            Err(error) => self.end(lane, Err(error.into())),
        }
    }

    /// End `lane`'s request with `outcome`.
    fn end(&mut self, lane: usize, outcome: Result<GenerationOutcome, GenerationError>) {
        let Some(active) = self.lanes[lane].active.take() else {
            return;
        };
        match &outcome {
            Ok(GenerationOutcome::Completed) => {
                active
                    .tally
                    .log(active.req.plan.prompt().len(), active.started);
                if active.drafter.drafted > 0 {
                    eprintln!(
                        "Speculation: kept {} of {} drafted tokens",
                        active.drafter.accepted, active.drafter.drafted
                    );
                }
            }
            Ok(_) => self.forget(lane),
            Err(error) => {
                eprintln!("{}", error.message);
                self.forget(lane);
            }
        }
        self.clock += 1;
        self.lanes[lane].used_at = self.clock;
        self.lanes[lane].idle_since = Instant::now();
        let _ = active.req.reply.send(outcome);
    }
}

#[cfg(test)]
mod tests {
    use super::super::chat::ChatInputs;
    use super::*;
    use crate::types::{ChatTurn, ContextSize, GenerationOptions, LoadOptions};

    #[test]
    fn one_lane_per_8192_tokens_of_context_up_to_four() {
        assert_eq!(lane_count(4096), 1);
        assert_eq!(lane_count(16_383), 1);
        assert_eq!(lane_count(16_384), 2);
        assert_eq!(lane_count(24_576), 3);
        assert_eq!(lane_count(32_768), 4);
        assert_eq!(lane_count(262_144), 4);
    }

    #[test]
    fn a_reservation_is_the_prompt_and_max_tokens_or_a_fair_share() {
        // max_tokens set: exactly what the request may use.
        assert_eq!(reserve(100, 500, true, 32_768, 4), 600);
        // Unset with four lanes: a quarter of the pool, prompt included...
        assert_eq!(reserve(100, 32_668, false, 32_768, 4), 8192);
        // ...four of which fit the pool together...
        assert!(4 * reserve(1000, 31_768, false, 32_768, 4) <= 32_768);
        // ...but at least 2,048 tokens after a long prompt.
        assert_eq!(reserve(7000, 25_768, false, 32_768, 4), 9048);
        // Never more than the context.
        assert_eq!(reserve(30_000, 5000, true, 32_768, 4), 32_768);
    }

    #[test]
    fn a_few_shared_tokens_are_not_the_same_conversation() {
        // The template's first tokens, or most of a short prompt.
        assert_eq!(same_conversation(4, 60), 0);
        assert_eq!(same_conversation(59, 60), 0);
        // All its messages, or a whole batch of a long one.
        assert_eq!(same_conversation(60, 60), 60);
        assert_eq!(same_conversation(511, 6000), 0);
        assert_eq!(same_conversation(512, 6000), 512);
        // An empty lane.
        assert_eq!(same_conversation(0, 0), 0);
    }

    #[test]
    fn an_unused_conversation_is_kept_for_two_minutes() {
        assert!(!stale(Duration::from_secs(119)));
        assert!(stale(Duration::from_secs(120)));
    }

    #[test]
    fn the_queue_holds_eight_per_lane_between_eight_and_thirty_two() {
        assert_eq!(queue_cap(1), 8);
        assert_eq!(queue_cap(2), 16);
        assert_eq!(queue_cap(4), 32);
    }

    /// Answer `question` on `scheduler` after a system prompt of some 700
    /// tokens about `topic`, and return the prompt's tokens and the ones taken
    /// from the cache.
    fn ask(scheduler: &mut Scheduler<'_>, topic: &str, question: &str) -> (u32, u32) {
        let system = ChatTurn {
            role: "system".to_string(),
            content: format!("Every {topic} was cleaned on day six. ").repeat(70),
            tool_calls: None,
            tool_call_id: None,
        };
        let plan = plan(scheduler.inner, &[system, ChatTurn::user(question)], 2);
        let (_, prompt, cached) = serve(scheduler, plan);
        (prompt, cached)
    }

    fn plan(inner: &Inner, turns: &[ChatTurn], max_tokens: usize) -> Plan {
        let options = GenerationOptions {
            max_tokens: Some(max_tokens),
            temperature: Some(0.0),
            ..GenerationOptions::default()
        };
        let inputs = ChatInputs::from_request(turns, &options).unwrap();
        let applied = inner.apply(&inputs).unwrap();
        Plan::new(inner, &inputs, applied, &options).unwrap()
    }

    /// The reply to `plan`, its prompt's tokens and the ones taken from the
    /// cache.
    fn serve(scheduler: &mut Scheduler<'_>, plan: Plan) -> (String, u32, u32) {
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let (reply, mut outcome) = oneshot::channel();
        scheduler.enqueue(Request {
            plan,
            cancel: CancellationToken::new(),
            tx,
            reply,
            queued: Instant::now(),
            epoch: scheduler.epoch(),
        });
        while !scheduler.idle() {
            scheduler.tick(true);
        }
        let ended = outcome.try_recv().unwrap().map_err(|e| e.message);
        assert_eq!(ended, Ok(GenerationOutcome::Completed));
        let (mut text, mut usage) = (String::new(), None);
        while let Ok(update) = rx.try_recv() {
            text += &update.text;
            usage = update.usage.or(usage);
        }
        let usage = usage.unwrap();
        (text, usage.prompt_tokens, usage.cached_tokens.unwrap())
    }

    /// A hybrid model of the test's own, or None when it is not fetched.
    fn hybrid() -> Option<super::super::Model> {
        two_lanes("lfm2")
    }

    /// Test model `name` with two lanes, or None when it is not fetched.
    fn two_lanes(name: &str) -> Option<super::super::Model> {
        let path = crate::test_models::get(name).unwrap().path();
        if !path.exists() {
            let require = std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1");
            assert!(!require, "no test model at {}", path.display());
            eprintln!("SKIP {name}: not fetched");
            return None;
        }
        let options = LoadOptions {
            n_ctx: ContextSize::Fixed(2048),
            n_gpu_layers: 0,
            lanes: Some(2),
            ..LoadOptions::default()
        };
        Some(super::super::load_blocking(&path, options).unwrap())
    }

    /// Where a prompt is cut into chunks moves its scores a little, so a
    /// restored reply is compared with one read in full in the same chunks:
    /// only a wrong checkpoint can tell them apart. The question's answer has
    /// close words, which a small error changes.
    #[test]
    fn a_reply_from_a_checkpoint_is_the_reply_without_it() {
        let Some(model) = hybrid() else { return };
        let turn = |role: &str, content: &str| ChatTurn {
            role: role.to_string(),
            content: content.to_string(),
            tool_calls: None,
            tool_call_id: None,
        };
        let notes: String = (1..=40)
            .map(|i| {
                format!(
                    "Note {i}: row {i} of the harbour panels was inspected on day {i} and \
                     cleaned on day {}.\n",
                    i + 3
                )
            })
            .collect();
        let system = turn("system", &notes);
        let asked = turn("user", "When was row 3 cleaned?");
        let next_turn = [
            system.clone(),
            asked.clone(),
            turn("assistant", "Row 3 was cleaned on day 6."),
            turn("user", "And row 17?"),
        ];
        let new_chat = [
            system.clone(),
            turn("user", "Which row was inspected on day 12?"),
        ];

        for turns in [&next_turn[..], &new_chat[..]] {
            let first = plan(&model.inner, &[system.clone(), asked.clone()], 48);
            let mut stops = first.checkpoints().to_vec();
            let mut scheduler = Scheduler::new(&model.inner, 2048).unwrap();
            serve(&mut scheduler, first);
            let (restored, _, cached) = serve(&mut scheduler, plan(&model.inner, turns, 48));
            assert!(stops.contains(&(cached as usize)), "{cached} of {stops:?}");

            stops.retain(|&at| at <= cached as usize);
            let mut whole = plan(&model.inner, turns, 48);
            whole.also_stop_at(&stops);
            let mut fresh = Scheduler::new(&model.inner, 2048).unwrap();
            let (read, _, cached) = serve(&mut fresh, whole);
            assert_eq!(cached, 0);
            assert_eq!(restored, read);
        }
    }

    #[test]
    fn a_checkpoint_that_cannot_be_restored_means_reading_it_all() {
        let Some(model) = hybrid() else { return };
        let mut scheduler = Scheduler::new(&model.inner, 2048).unwrap();
        ask(&mut scheduler, "harbour panel", "Which panel came first?");
        let (_, cached) = ask(&mut scheduler, "harbour panel", "Who cleaned them?");
        assert!(cached > 512, "reused {cached}");

        scheduler.checkpoints.damage();
        let before = model.prefilled_tokens();
        let (prompt, cached) = ask(&mut scheduler, "harbour panel", "Is any panel left?");

        assert_eq!(cached, 0);
        assert_eq!(model.prefilled_tokens() - before, u64::from(prompt));
        // What that prompt saved works again.
        assert!(ask(&mut scheduler, "harbour panel", "Who cleaned them?").1 > 512);
    }

    #[test]
    fn an_expired_conversation_takes_its_checkpoints_with_it() {
        let Some(model) = hybrid() else { return };
        let mut scheduler = Scheduler::new(&model.inner, 2048).unwrap();
        ask(&mut scheduler, "harbour panel", "Which came first?");
        let kept = |s: &Scheduler<'_>, lane| s.checkpoints.longest(lane, usize::MAX) > 0;
        let old = (0..2).find(|&lane| kept(&scheduler, lane)).unwrap();

        // Still fresh: another conversation, on the other lane, leaves it.
        ask(&mut scheduler, "wooden boat", "Which came first?");
        assert!(kept(&scheduler, old) && kept(&scheduler, 1 - old));

        scheduler.lanes[old].idle_since = Instant::now().checked_sub(IDLE_CACHE).unwrap();
        ask(&mut scheduler, "wooden boat", "Which came last?");
        assert!(!kept(&scheduler, old) && kept(&scheduler, 1 - old));
    }
    #[test]
    fn a_forgotten_cache_is_read_again_in_full() {
        for name in ["smoke", "lfm2"] {
            let Some(model) = two_lanes(name) else {
                continue;
            };
            let mut scheduler = Scheduler::new(&model.inner, 2048).unwrap();
            ask(&mut scheduler, "harbour panel", "Which panel came first?");
            assert!(ask(&mut scheduler, "harbour panel", "Who cleaned them?").1 > 0);

            let old = (0..2)
                .find(|&i| !scheduler.lanes[i].cached.is_empty())
                .unwrap();
            model.forget_cached_prompts();
            let (_, cached) = ask(&mut scheduler, "harbour panel", "Who cleaned them?");
            assert_eq!(cached, 0, "{name}");
            // The new request ran on the other lane; the old one kept nothing.
            assert!(scheduler.lanes[old].cached.is_empty(), "{name}");
            assert_eq!(scheduler.checkpoints.longest(old, usize::MAX), 0, "{name}");
            // What that prompt saved is reused again.
            assert!(ask(&mut scheduler, "harbour panel", "Who cleaned them?").1 > 0);
        }
    }

    #[test]
    fn a_request_running_when_the_cache_is_forgotten_leaves_nothing_to_reuse() {
        let Some(model) = two_lanes("smoke") else {
            return;
        };
        let mut scheduler = Scheduler::new(&model.inner, 2048).unwrap();
        let system = ChatTurn {
            role: "system".to_string(),
            content: "Every harbour panel was cleaned on day six. ".repeat(70),
            tool_calls: None,
            tool_call_id: None,
        };
        let turns = [system, ChatTurn::user("Who cleaned them?")];
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let (reply, mut outcome) = oneshot::channel();
        scheduler.enqueue(Request {
            plan: plan(scheduler.inner, &turns, 8),
            cancel: CancellationToken::new(),
            tx,
            reply,
            queued: Instant::now(),
            epoch: scheduler.epoch(),
        });
        scheduler.tick(true);
        assert!(scheduler.running());
        model.forget_cached_prompts();
        while !scheduler.idle() {
            scheduler.tick(true);
        }
        assert_eq!(
            outcome.try_recv().unwrap().map_err(|e| e.message),
            Ok(GenerationOutcome::Completed)
        );
        while rx.try_recv().is_ok() {}

        let again = plan(scheduler.inner, &turns, 8);
        let (_, _, cached) = serve(&mut scheduler, again);
        assert_eq!(cached, 0);
    }

    /// The prompt every lane test below asks about, long enough to take two
    /// chunks.
    fn harbour_turns() -> [ChatTurn; 2] {
        let system = ChatTurn {
            role: "system".to_string(),
            content: "Every harbour panel was cleaned on day six. ".repeat(70),
            tool_calls: None,
            tool_call_id: None,
        };
        [system, ChatTurn::user("Who cleaned them?")]
    }

    #[test]
    fn a_request_queued_when_the_cache_is_forgotten_leaves_nothing_to_reuse() {
        let Some(model) = two_lanes("smoke") else {
            return;
        };
        let mut scheduler = Scheduler::new(&model.inner, 2048).unwrap();
        let turns = harbour_turns();
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let (reply, mut outcome) = oneshot::channel();
        scheduler.enqueue(Request {
            plan: plan(scheduler.inner, &turns, 8),
            cancel: CancellationToken::new(),
            tx,
            reply,
            queued: Instant::now(),
            epoch: scheduler.epoch(),
        });
        // Still queued: it has not started.
        model.forget_cached_prompts();
        while !scheduler.idle() {
            scheduler.tick(true);
        }
        assert_eq!(
            outcome.try_recv().unwrap().map_err(|e| e.message),
            Ok(GenerationOutcome::Completed)
        );
        while rx.try_recv().is_ok() {}

        let again = plan(scheduler.inner, &turns, 8);
        let (_, _, cached) = serve(&mut scheduler, again);
        assert_eq!(cached, 0);
    }

    #[test]
    fn a_new_request_never_shares_a_prompt_read_before_the_cache_was_forgotten() {
        let Some(model) = two_lanes("smoke") else {
            return;
        };
        let mut scheduler = Scheduler::new(&model.inner, 2048).unwrap();
        let turns = harbour_turns();
        let (tx, _rx) = tokio::sync::mpsc::channel(64);
        let (reply, _outcome) = oneshot::channel();
        scheduler.enqueue(Request {
            plan: plan(scheduler.inner, &turns, 8),
            cancel: CancellationToken::new(),
            tx,
            reply,
            queued: Instant::now(),
            epoch: scheduler.epoch(),
        });
        scheduler.tick(true);
        assert!(scheduler.running());
        model.forget_cached_prompts();

        // The same prompt while the first is still reading it.
        let same = plan(scheduler.inner, &turns, 8);
        let (_, _, cached) = serve(&mut scheduler, same);
        assert_eq!(cached, 0);
    }

    #[test]
    fn a_request_made_before_the_cache_was_forgotten_reuses_nothing() {
        let Some(model) = two_lanes("smoke") else {
            return;
        };
        let mut scheduler = Scheduler::new(&model.inner, 2048).unwrap();
        let turns = harbour_turns();
        model.forget_cached_prompts();
        // What the new scope's request leaves...
        let first = plan(scheduler.inner, &turns, 8);
        assert_eq!(serve(&mut scheduler, first).2, 0);

        // ...is not reused by one made before the change.
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let (reply, mut outcome) = oneshot::channel();
        scheduler.enqueue(Request {
            plan: plan(scheduler.inner, &turns, 8),
            cancel: CancellationToken::new(),
            tx,
            reply,
            queued: Instant::now(),
            epoch: scheduler.epoch() - 1,
        });
        while !scheduler.idle() {
            scheduler.tick(true);
        }
        assert_eq!(
            outcome.try_recv().unwrap().map_err(|e| e.message),
            Ok(GenerationOutcome::Completed)
        );
        let mut cached = None;
        while let Ok(update) = rx.try_recv() {
            cached = update.usage.and_then(|u| u.cached_tokens).or(cached);
        }
        assert_eq!(cached, Some(0));
    }
}
