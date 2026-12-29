//! N-gram speculation: guess the next tokens of a reply from text that
//! already repeats in the conversation, so one decode step can check several.
//!
//! After a lane samples a token, the last `KEY` tokens are looked up earlier
//! in the prompt and the reply; the tokens that followed there become the
//! draft. The scheduler decodes the pending token and the draft in one batch
//! and keeps each draft token only while it is the token the lane samples
//! itself, so a reply is the same reply, a near-tie apart (a batch of several
//! rows groups the arithmetic differently).

use llama_cpp_4::ngram::ngram_simple_draft;
use llama_cpp_4::token::LlamaToken;
use std::collections::VecDeque;

/// Tokens the lookup matches on.
const KEY: u16 = 3;
/// The most tokens one draft proposes.
pub(super) const MAX_DRAFT: usize = 4;
/// Drafts the back-off looks back over.
const WINDOW: usize = 16;
/// Under one draft token in this many accepted over `WINDOW` drafts, drafting
/// pauses.
const LOSING: usize = 4;
/// Steps the first pause lasts; each pause in a row lasts twice the one
/// before, up to `MAX_PAUSE`.
const PAUSE: usize = 64;
const MAX_PAUSE: usize = 1024;

/// One request's drafting, with its back-off.
#[derive(Default)]
pub(super) struct Drafter {
    /// (drafted, accepted) of the last non-empty drafts.
    recent: VecDeque<(usize, usize)>,
    /// Steps left without drafting.
    paused: usize,
    /// How long the next pause lasts.
    next_pause: usize,
    /// Draft tokens proposed and kept over the request.
    pub(super) drafted: usize,
    pub(super) accepted: usize,
}

impl Drafter {
    /// At most `room` tokens to follow `pending`, where `history` is what
    /// comes before it.
    pub(super) fn draft(
        &mut self,
        history: &[LlamaToken],
        pending: LlamaToken,
        room: usize,
    ) -> Vec<LlamaToken> {
        if self.paused > 0 {
            self.paused -= 1;
            return Vec::new();
        }
        if room == 0 {
            return Vec::new();
        }
        let mut draft =
            ngram_simple_draft(KEY, MAX_DRAFT as u16, history, pending).unwrap_or_default();
        draft.truncate(room.min(MAX_DRAFT));
        draft
    }

    /// How a draft of `drafted` tokens landed: `accepted` were kept.
    pub(super) fn record(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        self.drafted += drafted;
        self.accepted += accepted;
        self.recent.push_back((drafted, accepted));
        if self.recent.len() > WINDOW {
            self.recent.pop_front();
        }
        let (drafted, accepted) = self
            .recent
            .iter()
            .fold((0, 0), |(d, a), &(dn, an)| (d + dn, a + an));
        if self.recent.len() < WINDOW {
            return;
        }
        if accepted * LOSING < drafted {
            self.paused = self.next_pause.max(PAUSE);
            self.next_pause = (self.paused * 2).min(MAX_PAUSE);
            self.recent.clear();
        } else {
            self.next_pause = PAUSE;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(ids: &[i32]) -> Vec<LlamaToken> {
        ids.iter().copied().map(LlamaToken).collect()
    }

    /// "0 1 2 3 4 5 6 7 8 9 | 1 2", then 3: the history continued 4 5 6 7.
    fn repeating() -> (Vec<LlamaToken>, LlamaToken) {
        (
            tokens(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 20, 1, 2]),
            LlamaToken(3),
        )
    }

    #[test]
    fn text_that_repeats_is_drafted() {
        let (history, pending) = repeating();
        let draft = Drafter::default().draft(&history, pending, 8);
        assert_eq!(draft, tokens(&[4, 5, 6, 7]));
    }

    #[test]
    fn a_draft_fits_the_room_left() {
        let (history, pending) = repeating();
        assert_eq!(
            Drafter::default().draft(&history, pending, 2),
            tokens(&[4, 5])
        );
        assert!(Drafter::default().draft(&history, pending, 0).is_empty());
    }

    #[test]
    fn text_that_does_not_repeat_drafts_nothing() {
        let history = tokens(&(1..40).collect::<Vec<_>>());
        assert!(Drafter::default()
            .draft(&history, LlamaToken(40), 8)
            .is_empty());
    }

    #[test]
    fn drafts_that_keep_losing_pause_drafting_for_a_while() {
        let (history, pending) = repeating();
        let mut drafter = Drafter::default();
        for _ in 0..WINDOW {
            assert!(!drafter.draft(&history, pending, 8).is_empty());
            drafter.record(4, 0);
        }
        for _ in 0..PAUSE {
            assert!(drafter.draft(&history, pending, 8).is_empty());
        }
        assert!(!drafter.draft(&history, pending, 8).is_empty());
    }

    /// Steps without a draft before the next one.
    fn pause(drafter: &mut Drafter) -> usize {
        let (history, pending) = repeating();
        (0..)
            .take_while(|_| drafter.draft(&history, pending, 8).is_empty())
            .count()
    }

    #[test]
    fn each_pause_in_a_row_lasts_twice_as_long_up_to_a_limit() {
        let mut drafter = Drafter::default();
        let mut pauses = Vec::new();
        for _ in 0..6 {
            for _ in 0..WINDOW {
                drafter.record(4, 0);
            }
            pauses.push(pause(&mut drafter));
        }
        assert_eq!(pauses, [64, 128, 256, 512, 1024, 1024]);

        // A window that wins: the next pause is short again.
        for _ in 0..WINDOW {
            drafter.record(4, 4);
        }
        for _ in 0..WINDOW {
            drafter.record(4, 0);
        }
        assert_eq!(pause(&mut drafter), PAUSE);
    }

    #[test]
    fn drafts_that_win_one_token_in_four_keep_drafting() {
        let (history, pending) = repeating();
        let mut drafter = Drafter::default();
        for _ in 0..3 * WINDOW {
            assert!(!drafter.draft(&history, pending, 8).is_empty());
            drafter.record(4, 1);
        }
    }
}
