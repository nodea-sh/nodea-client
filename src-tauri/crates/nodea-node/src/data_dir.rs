//! The headless node's data directory (`--data-dir`, default `~/.nodea`):
//! its device id and device key (p2p shared base §4.1, §4.2). Both share a
//! lifetime: a new directory is a new device.

use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::secret::{write_private, SecretStore};
use std::io;
use std::path::{Path, PathBuf};

pub const DEVICE_ID_FILE: &str = "device_id";
const DEVICE_KEY_FILE: &str = "device_key";

/// `~/.nodea`, or None when there is no home directory.
pub fn default_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(|home| PathBuf::from(home).join(".nodea"))
}

/// The device id stored in `dir`, or a new random one written there owner-only.
pub fn device_id(dir: &Path) -> io::Result<String> {
    let path = dir.join(DEVICE_ID_FILE);
    match std::fs::read_to_string(&path) {
        Ok(id) if !id.trim().is_empty() => return Ok(id.trim().to_string()),
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let id = new_device_id();
    write_private(&path, id.as_bytes())?;
    Ok(id)
}

/// The device key kept in `dir` (mode 0600), made on first use.
pub fn device_key(dir: &Path) -> io::Result<DeviceKey> {
    DeviceKey::load_or_create(&SecretStore::File(dir.join(DEVICE_KEY_FILE)))
}

/// Delete the device key kept in `dir` (a missing one is not an error).
pub fn remove_device_key(dir: &Path) -> io::Result<()> {
    SecretStore::File(dir.join(DEVICE_KEY_FILE)).delete()
}

/// A random UUID v4 string, from the OS RNG.
fn new_device_id() -> String {
    use ring::rand::SecureRandom;
    let mut b = [0u8; 16];
    ring::rand::SystemRandom::new()
        .fill(&mut b)
        .expect("the OS random number generator");
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &h[0..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..32]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_id_is_created_then_reused() {
        let dir = tempfile::tempdir().unwrap();
        let first = device_id(dir.path()).unwrap();
        assert_eq!(device_id(dir.path()).unwrap(), first);
        assert_eq!(first.len(), 36);
        assert_eq!(&first[14..15], "4");
    }

    #[cfg(unix)]
    #[test]
    fn device_id_and_key_files_are_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        device_id(dir.path()).unwrap();
        device_key(dir.path()).unwrap();
        for name in [DEVICE_ID_FILE, DEVICE_KEY_FILE] {
            let mode = std::fs::metadata(dir.path().join(name))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600, "{name}");
        }
    }

    #[test]
    fn the_key_shares_the_directory_lifetime() {
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let key_a = device_key(a.path()).unwrap().spki_sha256();
        assert_eq!(device_key(a.path()).unwrap().spki_sha256(), key_a);
        assert_ne!(device_key(b.path()).unwrap().spki_sha256(), key_a);
    }

    #[test]
    fn removing_the_key_makes_a_new_one_next_time() {
        let dir = tempfile::tempdir().unwrap();
        let key = device_key(dir.path()).unwrap().spki_sha256();
        remove_device_key(dir.path()).unwrap();
        assert!(!dir.path().join(DEVICE_KEY_FILE).exists());
        remove_device_key(dir.path()).unwrap();
        assert_ne!(device_key(dir.path()).unwrap().spki_sha256(), key);
    }
}
