//! The telemetry sanitizer (P2P project 2 §5.3): applied to every message a
//! node sends nodea, so no error, reason or report carries prompt or output
//! text, tool arguments or file contents.
//!
//! - Fields that are codes by contract (`error_code`, `down_reason`, lease
//!   and fallback reasons) leave only as codes: anything else becomes `other`.
//! - Free-text error fields are capped at `MAX_ERROR_CHARS`.
//! - In private mode they carry nothing but a code: the message's own error
//!   code when it has one, else a fixed code for the kind of message.
//!
//! The text of a request nodea dispatched (`GeneratedText.text`, tool calls,
//! logprobs) is the answer itself and is left alone: in private mode nodea
//! dispatches only public API traffic, which is outside the guarantee.

use crate::proto::{stream_events_request::Msg, StreamEventsRequest};

/// The most characters of a free-text error that leave the node.
pub const MAX_ERROR_CHARS: usize = 256;
const MAX_CODE_CHARS: usize = 64;
const OTHER: &str = "other";

/// Whether `s` is a short code (`[a-z0-9_]`, at most 64 characters).
pub fn is_code(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= MAX_CODE_CHARS
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn code(s: &mut String) {
    if !s.is_empty() && !is_code(s) {
        *s = OTHER.into();
    }
}

fn opt_code(s: &mut Option<String>) {
    if let Some(s) = s {
        code(s);
    }
}

fn cap(s: &mut String) {
    if let Some((i, _)) = s.char_indices().nth(MAX_ERROR_CHARS) {
        s.truncate(i);
    }
}

/// A free-text error: capped, or in private mode replaced by `fallback`'s
/// code (the message's own error code when it is one).
fn error_text(s: &mut String, private: bool, fallback: &str) {
    if s.is_empty() {
        return;
    }
    if private {
        *s = if is_code(fallback) { fallback } else { OTHER }.into();
    } else {
        cap(s);
    }
}

pub fn sanitize(mut msg: StreamEventsRequest, private: bool) -> StreamEventsRequest {
    match msg.msg.as_mut() {
        Some(Msg::GeneratedText(t)) => {
            opt_code(&mut t.error_code);
            let fallback = t.error_code.clone().unwrap_or_else(|| "node_error".into());
            if let Some(e) = t.error.as_mut() {
                error_text(e, private, &fallback);
            }
        }
        Some(Msg::StageResult(r)) => {
            opt_code(&mut r.error_code);
            let fallback = r.error_code.clone().unwrap_or_else(|| "stage_error".into());
            if let Some(e) = r.error.as_mut() {
                error_text(e, private, &fallback);
            }
        }
        Some(Msg::ModelLoadStatus(s)) => {
            if let Some(e) = s.error.as_mut() {
                let fallback = if is_code(e) {
                    e.clone()
                } else {
                    "load_failed".into()
                };
                error_text(e, private, &fallback);
            }
        }
        Some(Msg::PeerLinkReport(r)) => {
            for link in &mut r.links {
                opt_code(&mut link.down_reason);
            }
        }
        Some(Msg::PoolLinkStatus(s)) => opt_code(&mut s.down_reason),
        Some(Msg::LeaseRequest(r)) => code(&mut r.reason),
        Some(Msg::LocalChatRequest(r)) => code(&mut r.fallback_reason),
        Some(Msg::P2pTestReport(r)) => {
            let fallback = "test_error".to_string();
            error_text(&mut r.message, private, &fallback);
        }
        _ => {}
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::{GeneratedText, LeaseRequest, ModelLoadStatus, StageResult};

    const CANARY: &str = "CANARY-7f3a the patient's name is Ada";

    fn wrap(msg: Msg) -> StreamEventsRequest {
        StreamEventsRequest {
            msg: Some(msg),
            ..Default::default()
        }
    }

    fn generated(error: &str, code: Option<&str>) -> GeneratedText {
        GeneratedText {
            error: Some(error.into()),
            error_code: code.map(Into::into),
            ..Default::default()
        }
    }

    fn text_error(msg: StreamEventsRequest) -> (Option<String>, Option<String>) {
        match msg.msg {
            Some(Msg::GeneratedText(t)) => (t.error, t.error_code),
            _ => unreachable!(),
        }
    }

    #[test]
    fn private_mode_sends_only_the_error_code() {
        let out = sanitize(
            wrap(Msg::GeneratedText(generated(
                &format!("bad tool arguments: {CANARY}"),
                Some("invalid_request"),
            ))),
            true,
        );
        assert_eq!(
            text_error(out),
            (
                Some("invalid_request".into()),
                Some("invalid_request".into())
            )
        );
    }

    #[test]
    fn private_mode_without_a_code_sends_a_fixed_one() {
        let out = sanitize(wrap(Msg::GeneratedText(generated(CANARY, None))), true);
        assert_eq!(text_error(out).0.as_deref(), Some("node_error"));
        let out = sanitize(
            wrap(Msg::StageResult(StageResult {
                error: Some(CANARY.into()),
                ..Default::default()
            })),
            true,
        );
        let Some(Msg::StageResult(r)) = out.msg else {
            unreachable!()
        };
        assert_eq!(r.error.as_deref(), Some("stage_error"));
        let out = sanitize(
            wrap(Msg::ModelLoadStatus(ModelLoadStatus {
                error: Some(format!("failed to open {CANARY}.gguf")),
                ..Default::default()
            })),
            true,
        );
        let Some(Msg::ModelLoadStatus(s)) = out.msg else {
            unreachable!()
        };
        assert_eq!(s.error.as_deref(), Some("load_failed"));
    }

    #[test]
    fn a_code_that_is_not_a_code_never_leaves() {
        let out = sanitize(
            wrap(Msg::GeneratedText(generated("x", Some(CANARY)))),
            false,
        );
        assert_eq!(text_error(out).1.as_deref(), Some("other"));
        let out = sanitize(
            wrap(Msg::LeaseRequest(LeaseRequest {
                model_ref: "m".into(),
                reason: CANARY.into(),
            })),
            false,
        );
        let Some(Msg::LeaseRequest(r)) = out.msg else {
            unreachable!()
        };
        assert_eq!(r.reason, "other");
    }

    #[test]
    fn standard_tier_caps_free_text() {
        let long = "é".repeat(MAX_ERROR_CHARS * 2);
        let out = sanitize(wrap(Msg::GeneratedText(generated(&long, None))), false);
        assert_eq!(text_error(out).0.unwrap().chars().count(), MAX_ERROR_CHARS);
    }

    #[test]
    fn the_answer_itself_is_left_alone() {
        let t = GeneratedText {
            text: "hello".into(),
            ..Default::default()
        };
        let out = sanitize(wrap(Msg::GeneratedText(t.clone())), true);
        assert_eq!(out.msg, Some(Msg::GeneratedText(t)));
    }

    #[test]
    fn codes() {
        assert!(is_code("primary_busy") && is_code("p2p_off"));
        assert!(!is_code("") && !is_code("Busy") && !is_code("a b") && !is_code(&"a".repeat(65)));
    }
}
