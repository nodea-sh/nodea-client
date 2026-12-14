//! The local token (P2P project 2 §4.7): the secret an app on this machine
//! sends to the local endpoint. 32 random bytes, URL-safe, with the prefix
//! `nodea_local_` so it can't be mistaken for an org API key and secret
//! scanners can find it. Stored only here (Keychain, DPAPI file or an
//! owner-only file); never sent to nodea and never logged.

use nodea_p2p::secret::SecretStore;
use std::io;

pub const PREFIX: &str = "nodea_local_";
/// The file (or Keychain account) it is kept under.
pub const SECRET_NAME: &str = "local_token";

pub struct LocalToken {
    store: SecretStore,
}

impl LocalToken {
    pub fn new(store: SecretStore) -> Self {
        Self { store }
    }

    /// The token, if one was created.
    pub fn current(&self) -> io::Result<Option<String>> {
        let Some(bytes) = self.store.load()? else {
            return Ok(None);
        };
        let token = String::from_utf8(bytes)
            .ok()
            .filter(|t| t.starts_with(PREFIX))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "the local token is corrupt")
            })?;
        Ok(Some(token))
    }

    /// The token, created on first use.
    pub fn get_or_create(&self) -> io::Result<String> {
        match self.current()? {
            Some(t) => Ok(t),
            None => self.regenerate(),
        }
    }

    /// A new token; the old one stops working at once.
    pub fn regenerate(&self) -> io::Result<String> {
        let token = generate()?;
        self.store.save(token.as_bytes())?;
        Ok(token)
    }

    /// On sign-out.
    pub fn delete(&self) -> io::Result<()> {
        self.store.delete()
    }
}

fn generate() -> io::Result<String> {
    use ring::rand::SecureRandom;
    let mut bytes = [0u8; 32];
    ring::rand::SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| io::Error::other("no system randomness"))?;
    Ok(format!("{PREFIX}{}", base64url(&bytes)))
}

/// Base64 with the URL-safe alphabet and no padding.
fn base64url(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |n, (i, b)| n | (*b as u32) << (16 - 8 * i));
        for i in 0..=chunk.len() {
            out.push(ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char);
        }
    }
    out
}

/// Whether `presented` is `expected`, in time that does not depend on where
/// they differ.
pub fn matches(expected: &str, presented: &str) -> bool {
    let (a, b) = (expected.as_bytes(), presented.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Whether a bearer looks like an org API key (the backend's
/// `secrets.token_urlsafe(32)`: 43 URL-safe characters, no prefix), so the
/// refusal can say where to send it.
pub fn looks_like_org_api_key(bearer: &str) -> bool {
    !bearer.starts_with(PREFIX)
        && bearer.len() == 43
        && bearer
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(dir: &std::path::Path) -> LocalToken {
        LocalToken::new(SecretStore::File(dir.join(SECRET_NAME)))
    }

    #[test]
    fn base64url_matches_the_reference_vectors() {
        assert_eq!(base64url(b""), "");
        assert_eq!(base64url(b"f"), "Zg");
        assert_eq!(base64url(b"fo"), "Zm8");
        assert_eq!(base64url(b"foo"), "Zm9v");
        assert_eq!(base64url(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64url(&[0xfb, 0xff]), "-_8");
    }

    #[test]
    fn a_token_is_prefixed_url_safe_and_kept() {
        let dir = tempfile::tempdir().unwrap();
        let t = store(dir.path());
        assert_eq!(t.current().unwrap(), None);
        let token = t.get_or_create().unwrap();
        assert!(token.starts_with(PREFIX));
        assert_eq!(token.len(), PREFIX.len() + 43);
        assert!(!looks_like_org_api_key(&token));
        assert_eq!(t.get_or_create().unwrap(), token);
        assert_eq!(store(dir.path()).current().unwrap(), Some(token));
    }

    #[test]
    fn regenerate_replaces_and_delete_forgets() {
        let dir = tempfile::tempdir().unwrap();
        let t = store(dir.path());
        let first = t.get_or_create().unwrap();
        let second = t.regenerate().unwrap();
        assert_ne!(first, second);
        assert_eq!(t.current().unwrap(), Some(second));
        t.delete().unwrap();
        assert_eq!(t.current().unwrap(), None);
    }

    #[cfg(unix)]
    #[test]
    fn the_token_file_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        store(dir.path()).get_or_create().unwrap();
        let mode = std::fs::metadata(dir.path().join(SECRET_NAME))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    #[test]
    fn matching_is_exact() {
        assert!(matches("nodea_local_abc", "nodea_local_abc"));
        assert!(!matches("nodea_local_abc", "nodea_local_abd"));
        assert!(!matches("nodea_local_abc", "nodea_local_ab"));
        assert!(!matches("nodea_local_abc", ""));
    }

    #[test]
    fn org_api_keys_are_recognised() {
        assert!(looks_like_org_api_key(
            "aB3_-aB3_-aB3_-aB3_-aB3_-aB3_-aB3_-aB3_-aB3"
        ));
        assert!(!looks_like_org_api_key("short"));
        assert!(!looks_like_org_api_key(
            "aB3_-aB3_-aB3_-aB3_-aB3_-aB3_-aB3_-aB3_-aB!"
        ));
    }
}
