//! Allow entries (§5.3): who may open which streams to this device. Projects
//! add and withdraw them from their own backend messages; the purpose handler
//! checks `context_match` against live state.

use crate::keystore::hex;
use std::collections::BTreeMap;

#[derive(Clone, PartialEq, Eq)]
pub struct AllowEntry {
    /// Key hash of the peer, from the backend (the peer's live session).
    pub peer_spki_sha256: [u8; 32],
    pub peer_device_id: String,
    pub purpose: String,
    /// Opaque to the base; the purpose handler interprets it (§5.3).
    pub context_match: Vec<u8>,
    /// Who added it, e.g. "pool:<pool_id>", for logs.
    pub holder: String,
}

impl std::fmt::Debug for AllowEntry {
    // Key hashes and ids only (§13).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AllowEntry")
            .field("peer_device_id", &self.peer_device_id)
            .field("peer_spki_sha256", &hex(&self.peer_spki_sha256))
            .field("purpose", &self.purpose)
            .field("holder", &self.holder)
            .finish()
    }
}

#[derive(Default)]
pub(crate) struct AllowTable {
    next: u64,
    entries: BTreeMap<u64, AllowEntry>,
}

impl AllowTable {
    pub fn insert(&mut self, entry: AllowEntry) -> u64 {
        self.next += 1;
        self.entries.insert(self.next, entry);
        self.next
    }

    pub fn remove(&mut self, id: u64) -> Option<AllowEntry> {
        self.entries.remove(&id)
    }

    /// Entries for this peer key, device and purpose, oldest first. The
    /// handler then checks each one's context.
    pub fn matching(
        &self,
        spki: &[u8; 32],
        device_id: &str,
        purpose: &str,
    ) -> Vec<(u64, AllowEntry)> {
        self.entries
            .iter()
            .filter(|(_, e)| {
                &e.peer_spki_sha256 == spki && e.peer_device_id == device_id && e.purpose == purpose
            })
            .map(|(id, e)| (*id, e.clone()))
            .collect()
    }

    pub fn any_for_peer(&self, device_id: &str) -> bool {
        self.entries.values().any(|e| e.peer_device_id == device_id)
    }

    pub fn ids(&self) -> Vec<u64> {
        self.entries.keys().copied().collect()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(device: &str, spki: u8, purpose: &str) -> AllowEntry {
        AllowEntry {
            peer_spki_sha256: [spki; 32],
            peer_device_id: device.into(),
            purpose: purpose.into(),
            context_match: vec![],
            holder: "test".into(),
        }
    }

    #[test]
    fn matches_key_device_and_purpose() {
        let mut t = AllowTable::default();
        let id = t.insert(entry("b", 1, "echo/1"));
        assert_eq!(t.matching(&[1; 32], "b", "echo/1").len(), 1);
        assert_eq!(t.matching(&[1; 32], "b", "echo/1")[0].0, id);
        assert!(t.matching(&[2; 32], "b", "echo/1").is_empty(), "wrong key");
        assert!(
            t.matching(&[1; 32], "c", "echo/1").is_empty(),
            "wrong device"
        );
        assert!(
            t.matching(&[1; 32], "b", "pool_stage/1").is_empty(),
            "wrong purpose"
        );
    }

    #[test]
    fn withdrawal_removes_and_reports_whether_the_peer_has_more() {
        let mut t = AllowTable::default();
        let a = t.insert(entry("b", 1, "echo/1"));
        let b = t.insert(entry("b", 1, "pool_stage/1"));
        assert!(t.remove(a).is_some());
        assert!(t.any_for_peer("b"));
        assert!(t.remove(b).is_some());
        assert!(!t.any_for_peer("b"));
        assert!(t.remove(b).is_none());
    }

    #[test]
    fn debug_shows_hashes_not_context() {
        let mut e = entry("b", 0xab, "echo/1");
        e.context_match = b"secret-context".to_vec();
        let s = format!("{e:?}");
        assert!(s.contains("abab"));
        assert!(!s.contains("secret-context"));
    }
}
