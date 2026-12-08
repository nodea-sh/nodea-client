//! Sealed mDNS announcements (§6.3, §6.4). The org discovery key never leaves
//! memory; each hour derives its own key, and every announcement uses a fresh
//! nonce, so strangers see random bytes and cannot link two announcements.

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use rand::RngCore;
use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM};
use ring::hkdf;
use std::time::{SystemTime, UNIX_EPOCH};

const INFO: &[u8] = b"nodea-mdns-v1";
pub const TXT_VERSION: &str = "1";

/// The org discovery key from `DiscoveryKey` (§9).
#[derive(Clone, PartialEq, Eq)]
pub struct DiscoveryKey {
    pub key_id: u32,
    key: [u8; 32],
}

impl std::fmt::Debug for DiscoveryKey {
    // Never prints the key (§13).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscoveryKey")
            .field("key_id", &self.key_id)
            .finish()
    }
}

impl DiscoveryKey {
    /// None unless `key` is exactly 32 bytes.
    pub fn new(key_id: u32, key: &[u8]) -> Option<Self> {
        Some(Self {
            key_id,
            key: key.try_into().ok()?,
        })
    }

    /// The key for `hour` (hours since the Unix epoch).
    pub fn hour_key(&self, hour: u64) -> [u8; 32] {
        let key_id = self.key_id.to_be_bytes();
        let hour = hour.to_be_bytes();
        let info = [INFO, &key_id[..], &hour[..]];
        let mut out = [0u8; 32];
        hkdf::Salt::new(hkdf::HKDF_SHA256, &[])
            .extract(&self.key)
            .expand(&info, Len32)
            .expect("32 bytes is a valid HKDF-SHA256 length")
            .fill(&mut out)
            .expect("32 bytes is a valid HKDF-SHA256 length");
        out
    }
}

struct Len32;

impl hkdf::KeyType for Len32 {
    fn len(&self) -> usize {
        32
    }
}

pub fn hour_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() / 3600)
        .unwrap_or(0)
}

/// The hours a listener or a proof checker tries: now, the hour before and
/// the hour after, for clock skew and announcements made near the boundary.
pub fn hours_around(hour: u64) -> [u64; 3] {
    [hour, hour.saturating_sub(1), hour + 1]
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Announcement {
    pub key_id: u32,
    pub nonce: [u8; 12],
    pub sealed: Vec<u8>,
}

fn aead(hour_key: &[u8; 32]) -> LessSafeKey {
    LessSafeKey::new(UnboundKey::new(&AES_256_GCM, hour_key).expect("32-byte AES-256 key"))
}

fn plaintext(device_id: &str, spki_sha256: &[u8; 32]) -> Vec<u8> {
    let id = device_id.as_bytes();
    let mut out = Vec::with_capacity(1 + id.len() + 32);
    out.push(id.len().min(255) as u8);
    out.extend_from_slice(&id[..id.len().min(255)]);
    out.extend_from_slice(spki_sha256);
    out
}

/// Seal `device_id || spki_sha256` for `hour`, with a fresh random nonce.
pub fn seal(
    key: &DiscoveryKey,
    hour: u64,
    device_id: &str,
    spki_sha256: &[u8; 32],
) -> Announcement {
    let mut nonce = [0u8; 12];
    rand::thread_rng().fill_bytes(&mut nonce);
    let mut sealed = plaintext(device_id, spki_sha256);
    aead(&key.hour_key(hour))
        .seal_in_place_append_tag(
            Nonce::assume_unique_for_key(nonce),
            Aad::from(key.key_id.to_be_bytes()),
            &mut sealed,
        )
        .expect("AES-GCM sealing a short message");
    Announcement {
        key_id: key.key_id,
        nonce,
        sealed,
    }
}

/// Open an announcement heard at `hour` (§6.4): at most three AES-GCM opens.
/// None for strangers, other orgs and old keys: nothing is kept about them.
pub fn open(key: &DiscoveryKey, hour: u64, ann: &Announcement) -> Option<(String, [u8; 32])> {
    if ann.key_id != key.key_id {
        return None;
    }
    for h in hours_around(hour) {
        let mut buf = ann.sealed.clone();
        if let Ok(plain) = aead(&key.hour_key(h)).open_in_place(
            Nonce::assume_unique_for_key(ann.nonce),
            Aad::from(key.key_id.to_be_bytes()),
            &mut buf,
        ) {
            let len = *plain.first()? as usize;
            if plain.len() != 1 + len + 32 {
                return None;
            }
            let device_id = String::from_utf8(plain[1..1 + len].to_vec()).ok()?;
            let spki: [u8; 32] = plain[1 + len..].try_into().ok()?;
            return Some((device_id, spki));
        }
    }
    None
}

impl Announcement {
    /// TXT record: v, k, n, c (§6.4).
    pub fn to_txt(&self) -> Vec<(String, String)> {
        vec![
            ("v".into(), TXT_VERSION.into()),
            ("k".into(), self.key_id.to_string()),
            ("n".into(), URL_SAFE_NO_PAD.encode(self.nonce)),
            ("c".into(), URL_SAFE_NO_PAD.encode(&self.sealed)),
        ]
    }

    pub fn from_txt<'a>(get: impl Fn(&str) -> Option<&'a str>) -> Option<Self> {
        if get("v")? != TXT_VERSION {
            return None;
        }
        let key_id = get("k")?.parse().ok()?;
        let nonce = URL_SAFE_NO_PAD.decode(get("n")?).ok()?.try_into().ok()?;
        let sealed = URL_SAFE_NO_PAD.decode(get("c")?).ok()?;
        if sealed.len() > 512 {
            return None;
        }
        Some(Self {
            key_id,
            nonce,
            sealed,
        })
    }
}

/// 16 random bytes in lowercase base32: the mDNS instance name (§6.4).
pub fn random_instance_name() -> String {
    const ALPHABET: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";
    let mut bytes = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut bytes);
    let mut out = String::with_capacity(26);
    let (mut buffer, mut bits) = (0u32, 0u32);
    for b in bytes {
        buffer = (buffer << 8) | b as u32;
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(ALPHABET[((buffer >> bits) & 31) as usize] as char);
        }
    }
    if bits > 0 {
        out.push(ALPHABET[((buffer << (5 - bits)) & 31) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEVICE: &str = "6f1c1f9e-1111-4222-8333-944455556666";

    fn key(id: u32, byte: u8) -> DiscoveryKey {
        DiscoveryKey::new(id, &[byte; 32]).unwrap()
    }

    #[test]
    fn opens_within_an_hour_either_side() {
        let k = key(1, 7);
        let spki = [9u8; 32];
        let ann = seal(&k, 1000, DEVICE, &spki);
        for heard_at in [999, 1000, 1001] {
            assert_eq!(open(&k, heard_at, &ann), Some((DEVICE.to_string(), spki)));
        }
        assert_eq!(open(&k, 1002, &ann), None);
        assert_eq!(open(&k, 998, &ann), None);
    }

    #[test]
    fn another_org_or_a_rotated_key_cannot_open_it() {
        let ann = seal(&key(1, 7), 1000, DEVICE, &[9; 32]);
        assert_eq!(open(&key(1, 8), 1000, &ann), None, "other org, same key id");
        assert_eq!(open(&key(2, 7), 1000, &ann), None, "rotated key id");
    }

    #[test]
    fn tampering_is_detected() {
        let k = key(1, 7);
        let mut ann = seal(&k, 1000, DEVICE, &[9; 32]);
        ann.sealed[3] ^= 1;
        assert_eq!(open(&k, 1000, &ann), None);
    }

    #[test]
    fn announcements_are_unlinkable() {
        let k = key(1, 7);
        let a = seal(&k, 1000, DEVICE, &[9; 32]);
        let b = seal(&k, 1000, DEVICE, &[9; 32]);
        assert_ne!(a.nonce, b.nonce);
        assert_ne!(a.sealed, b.sealed);
        assert_ne!(random_instance_name(), random_instance_name());
        assert_eq!(random_instance_name().len(), 26);
    }

    #[test]
    fn the_txt_record_round_trips_and_hides_the_identity() {
        let ann = seal(&key(1, 7), 1000, DEVICE, &[9; 32]);
        let txt = ann.to_txt();
        let joined: String = txt.iter().map(|(k, v)| format!("{k}={v} ")).collect();
        assert!(!joined.contains(DEVICE));
        assert!(joined.len() < 200, "{}", joined.len());
        let back = Announcement::from_txt(|k| {
            txt.iter()
                .find(|(name, _)| name == k)
                .map(|(_, v)| v.as_str())
        });
        assert_eq!(back, Some(ann));
    }

    #[test]
    fn hour_keys_differ_by_hour_and_key_id() {
        let k = key(1, 7);
        assert_ne!(k.hour_key(1), k.hour_key(2));
        assert_ne!(k.hour_key(1), key(2, 7).hour_key(1));
    }

    #[test]
    fn debug_hides_the_key() {
        assert!(!format!("{:?}", key(1, 0xab)).contains("171"));
    }
}
