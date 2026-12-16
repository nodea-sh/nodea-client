// The desktop's device id: a random UUID kept in `<app_data>/.device_id`.
//
// Not public (p2p shared base §4.1): a peer's live session is what P2P links
// and pool traffic are granted to, so the file is owner-only like the tokens.

use crate::private_file;
use std::path::Path;

const FILE_NAME: &str = ".device_id";

/// The id stored in `dir`, or a new one written there owner-only. An existing
/// file is rewritten owner-only too, so ids saved by older versions with a
/// plain write are narrowed on the next start.
pub fn load_or_create(dir: &Path) -> Result<String, String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("Failed to create app data directory: {}", e))?;
    let path = dir.join(FILE_NAME);
    let existing = match std::fs::read_to_string(&path) {
        Ok(contents) => Some(contents.trim().to_string()).filter(|id| !id.is_empty()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(format!("Failed to read device ID: {}", e)),
    };
    let device_id = existing.unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    private_file::write_private(&path, device_id.as_bytes())
        .map_err(|e| format!("Failed to write device ID: {}", e))?;
    Ok(device_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_id_is_created_once_then_reused() {
        let dir = tempfile::tempdir().unwrap();
        let first = load_or_create(dir.path()).unwrap();
        let second = load_or_create(dir.path()).unwrap();

        assert_eq!(first, second);
        assert!(uuid::Uuid::parse_str(&first).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn device_id_file_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        load_or_create(dir.path()).unwrap();

        let mode = std::fs::metadata(dir.path().join(FILE_NAME))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    #[cfg(unix)]
    #[test]
    fn a_world_readable_id_from_an_older_version_is_kept_and_narrowed() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE_NAME);
        std::fs::write(&path, "kept-id\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();

        assert_eq!(load_or_create(dir.path()).unwrap(), "kept-id");
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
}
