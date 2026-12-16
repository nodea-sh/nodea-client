// The desktop's auth tokens at rest (p2p shared base §4.2): the user token is
// the real enrolment credential, so it is kept as safely as the device key
// next to it - in the Keychain on macOS, DPAPI-protected on Windows, an
// owner-only file elsewhere. Tokens left in the old plaintext
// `.auth_tokens.json` are moved on first read and that file is removed.

use nodea_p2p::secret::SecretStore;
use std::path::{Path, PathBuf};

/// The app's Keychain service (macOS) for its secrets.
pub const KEYCHAIN_SERVICE: &str = "com.getnodea.app";
const SECRET_NAME: &str = "auth_tokens";
const LEGACY_FILE: &str = ".auth_tokens.json";

#[derive(serde::Serialize, serde::Deserialize, Debug, PartialEq, Eq)]
pub struct StoredTokens {
    pub access_token: String,
    pub refresh_token: String,
}

pub struct TokenStore {
    store: SecretStore,
    legacy: PathBuf,
}

impl TokenStore {
    /// The platform store, for the app data directory `dir`.
    pub fn for_desktop(dir: &Path) -> Self {
        Self::new(
            SecretStore::for_desktop(dir, KEYCHAIN_SERVICE, SECRET_NAME),
            dir,
        )
    }

    pub fn new(store: SecretStore, dir: &Path) -> Self {
        Self {
            store,
            legacy: dir.join(LEGACY_FILE),
        }
    }

    pub fn save(&self, tokens: &StoredTokens) -> Result<(), String> {
        let json =
            serde_json::to_vec(tokens).map_err(|e| format!("Failed to serialize tokens: {}", e))?;
        self.store
            .save(&json)
            .map_err(|e| format!("Failed to store tokens: {}", e))
    }

    /// The stored tokens, moving any left in the legacy file first.
    pub fn load(&self) -> Result<Option<StoredTokens>, String> {
        self.migrate_legacy()?;
        let Some(json) = self
            .store
            .load()
            .map_err(|e| format!("Failed to read tokens: {}", e))?
        else {
            return Ok(None);
        };
        serde_json::from_slice(&json)
            .map(Some)
            .map_err(|e| format!("Failed to parse tokens: {}", e))
    }

    pub fn clear(&self) -> Result<(), String> {
        let _ = std::fs::remove_file(&self.legacy);
        self.store
            .delete()
            .map_err(|e| format!("Failed to remove tokens: {}", e))
    }

    fn migrate_legacy(&self) -> Result<(), String> {
        let json = match std::fs::read(&self.legacy) {
            Ok(json) => json,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(format!("Failed to read legacy tokens: {}", e)),
        };
        let already_stored = self
            .store
            .load()
            .map_err(|e| format!("Failed to read tokens: {}", e))?
            .is_some();
        if !already_stored && serde_json::from_slice::<StoredTokens>(&json).is_ok() {
            self.store
                .save(&json)
                .map_err(|e| format!("Failed to store tokens: {}", e))?;
        }
        std::fs::remove_file(&self.legacy)
            .map_err(|e| format!("Failed to remove legacy tokens: {}", e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(access: &str) -> StoredTokens {
        StoredTokens {
            access_token: access.into(),
            refresh_token: "refresh".into(),
        }
    }

    fn store(dir: &Path) -> TokenStore {
        TokenStore::new(SecretStore::File(dir.join("secret")), dir)
    }

    #[test]
    fn round_trip_and_clear() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(dir.path());
        assert_eq!(store.load().unwrap(), None);
        store.save(&tokens("a")).unwrap();
        assert_eq!(store.load().unwrap(), Some(tokens("a")));
        store.clear().unwrap();
        assert_eq!(store.load().unwrap(), None);
    }

    #[test]
    fn legacy_file_is_migrated_and_removed() {
        let dir = tempfile::tempdir().unwrap();
        let legacy = dir.path().join(LEGACY_FILE);
        std::fs::write(&legacy, serde_json::to_vec(&tokens("old")).unwrap()).unwrap();

        let store = store(dir.path());
        assert_eq!(store.load().unwrap(), Some(tokens("old")));
        assert!(!legacy.exists(), "no plaintext token file after migration");
        assert_eq!(store.load().unwrap(), Some(tokens("old")));
    }

    #[test]
    fn a_newer_stored_token_wins_over_a_stale_legacy_file() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(dir.path());
        store.save(&tokens("new")).unwrap();
        std::fs::write(
            dir.path().join(LEGACY_FILE),
            serde_json::to_vec(&tokens("old")).unwrap(),
        )
        .unwrap();

        assert_eq!(store.load().unwrap(), Some(tokens("new")));
        assert!(!dir.path().join(LEGACY_FILE).exists());
    }

    #[test]
    fn clear_also_removes_a_legacy_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(LEGACY_FILE), b"{}").unwrap();
        store(dir.path()).clear().unwrap();
        assert!(!dir.path().join(LEGACY_FILE).exists());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_desktop_store_is_the_keychain() {
        let dir = tempfile::tempdir().unwrap();
        let store = TokenStore::for_desktop(dir.path());
        assert_eq!(store.store.storage_class(), "keychain");
    }
}
