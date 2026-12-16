//! The org proof for `probe/1` (§6.5): HMAC(hour_key, exporter || device_id),
//! bound to the TLS exporter of the connection it is sent on, so it cannot be
//! replayed on another connection.

use crate::seal::{hours_around, DiscoveryKey};
use ring::hmac;

pub const EXPORTER_LABEL: &[u8] = b"nodea-probe-v1";

/// The connection's TLS exporter (RFC 5705) for the probe label.
pub fn exporter(conn: &quinn::Connection) -> Option<[u8; 32]> {
    let mut out = [0u8; 32];
    conn.export_keying_material(&mut out, EXPORTER_LABEL, b"")
        .ok()?;
    Some(out)
}

fn message(exporter: &[u8; 32], device_id: &str) -> Vec<u8> {
    let mut msg = exporter.to_vec();
    msg.extend_from_slice(device_id.as_bytes());
    msg
}

pub fn make(key: &DiscoveryKey, hour: u64, exporter: &[u8; 32], device_id: &str) -> Vec<u8> {
    let k = hmac::Key::new(hmac::HMAC_SHA256, &key.hour_key(hour));
    hmac::sign(&k, &message(exporter, device_id))
        .as_ref()
        .to_vec()
}

/// Whether `proof` was made by a holder of `key` for this connection and
/// `device_id`, in the hour around `hour` (constant-time compare).
pub fn check(
    key: &DiscoveryKey,
    hour: u64,
    exporter: &[u8; 32],
    device_id: &str,
    proof: &[u8],
) -> bool {
    let msg = message(exporter, device_id);
    hours_around(hour).iter().any(|h| {
        let k = hmac::Key::new(hmac::HMAC_SHA256, &key.hour_key(*h));
        hmac::verify(&k, &msg, proof).is_ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(byte: u8) -> DiscoveryKey {
        DiscoveryKey::new(1, &[byte; 32]).unwrap()
    }

    #[test]
    fn valid_proof() {
        let p = make(&key(1), 500, &[3; 32], "dev-b");
        assert!(check(&key(1), 500, &[3; 32], "dev-b", &p));
        assert!(
            check(&key(1), 501, &[3; 32], "dev-b", &p),
            "an hour of skew"
        );
    }

    #[test]
    fn replayed_on_another_connection() {
        let p = make(&key(1), 500, &[3; 32], "dev-b");
        assert!(!check(&key(1), 500, &[4; 32], "dev-b", &p));
    }

    #[test]
    fn wrong_key_or_claimed_device() {
        let p = make(&key(1), 500, &[3; 32], "dev-b");
        assert!(!check(&key(2), 500, &[3; 32], "dev-b", &p));
        assert!(!check(&key(1), 500, &[3; 32], "dev-c", &p));
        assert!(
            !check(&key(1), 502, &[3; 32], "dev-b", &p),
            "two hours later"
        );
        assert!(!check(&key(1), 500, &[3; 32], "dev-b", &[]));
    }
}
