//! QUIC application error codes of the link (§5.2), used in
//! `StreamAccept.error`, stream resets and connection closes. Purposes may
//! define codes from 256 up for their own resets.

pub const NONE: u32 = 0;
pub const NOT_ALLOWED: u32 = 1;
pub const GRANT_INVALID: u32 = 2;
pub const UNKNOWN_PURPOSE: u32 = 3;
pub const SCOPE_REFUSED: u32 = 4;
pub const OVERLOADED: u32 = 5;
pub const FRAME_TOO_LARGE: u32 = 6;
pub const CANCELLED: u32 = 7;
pub const TIMEOUT: u32 = 8;
pub const WITHDRAWN: u32 = 16;
pub const DUPLICATE: u32 = 17;
pub const SHUTTING_DOWN: u32 = 18;
pub const REVOKED: u32 = 19;

/// The code's name, for logs, metrics and `PeerLink.down_reason`.
pub fn name(code: u32) -> &'static str {
    match code {
        NONE => "none",
        NOT_ALLOWED => "not_allowed",
        GRANT_INVALID => "grant_invalid",
        UNKNOWN_PURPOSE => "unknown_purpose",
        SCOPE_REFUSED => "scope_refused",
        OVERLOADED => "overloaded",
        FRAME_TOO_LARGE => "frame_too_large",
        CANCELLED => "cancelled",
        TIMEOUT => "timeout",
        WITHDRAWN => "withdrawn",
        DUPLICATE => "duplicate",
        SHUTTING_DOWN => "shutting_down",
        REVOKED => "revoked",
        _ => "purpose_defined",
    }
}

pub(crate) fn varint(code: u32) -> quinn::VarInt {
    quinn::VarInt::from_u32(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_match_the_spec_table() {
        assert_eq!(name(1), "not_allowed");
        assert_eq!(name(6), "frame_too_large");
        assert_eq!(name(16), "withdrawn");
        assert_eq!(name(17), "duplicate");
        assert_eq!(name(300), "purpose_defined");
    }
}
