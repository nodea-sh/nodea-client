//! Small secrets at rest: the device key (p2p shared base §4.2) and, in the
//! desktop app, the auth tokens next to it.
//!
//! | Where                  | Store                                         |
//! |------------------------|-----------------------------------------------|
//! | macOS desktop          | Keychain generic password, ACL'd to the app   |
//! | Windows desktop        | File encrypted with DPAPI for the current user |
//! | Linux desktop, headless | File with mode 0600                          |

use std::io;
use std::path::{Path, PathBuf};

/// Where one secret lives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SecretStore {
    /// A plain file, owner-only on Unix.
    File(PathBuf),
    /// A Keychain generic password.
    #[cfg(target_os = "macos")]
    Keychain { service: String, account: String },
    /// A file whose contents are DPAPI-protected for the current user.
    #[cfg(windows)]
    Dpapi(PathBuf),
}

impl SecretStore {
    /// The desktop app's store for secret `name`: the Keychain on macOS
    /// (service `service`), DPAPI on Windows, an owner-only file elsewhere.
    #[allow(unused_variables)]
    pub fn for_desktop(dir: &Path, service: &str, name: &str) -> Self {
        #[cfg(target_os = "macos")]
        {
            SecretStore::Keychain {
                service: service.to_string(),
                account: name.to_string(),
            }
        }
        #[cfg(windows)]
        {
            SecretStore::Dpapi(dir.join(format!("{name}.dpapi")))
        }
        #[cfg(not(any(target_os = "macos", windows)))]
        {
            SecretStore::File(dir.join(name))
        }
    }

    /// The `key_storage` value reported in `DeviceKey` (§9).
    pub fn storage_class(&self) -> &'static str {
        match self {
            SecretStore::File(_) => "file",
            #[cfg(target_os = "macos")]
            SecretStore::Keychain { .. } => "keychain",
            #[cfg(windows)]
            SecretStore::Dpapi(_) => "dpapi_file",
        }
    }

    /// The secret, or None when none is stored.
    pub fn load(&self) -> io::Result<Option<Vec<u8>>> {
        match self {
            SecretStore::File(path) => read_if_exists(path),
            #[cfg(target_os = "macos")]
            SecretStore::Keychain { service, account } => keychain::load(service, account),
            #[cfg(windows)]
            SecretStore::Dpapi(path) => match read_if_exists(path)? {
                Some(sealed) => dpapi::unprotect(&sealed).map(Some),
                None => Ok(None),
            },
        }
    }

    pub fn save(&self, secret: &[u8]) -> io::Result<()> {
        match self {
            SecretStore::File(path) => write_private(path, secret),
            #[cfg(target_os = "macos")]
            SecretStore::Keychain { service, account } => keychain::save(service, account, secret),
            #[cfg(windows)]
            SecretStore::Dpapi(path) => write_private(path, &dpapi::protect(secret)?),
        }
    }

    /// Remove the secret. Removing one that is not there is not an error.
    pub fn delete(&self) -> io::Result<()> {
        match self {
            SecretStore::File(path) => remove_if_exists(path),
            #[cfg(target_os = "macos")]
            SecretStore::Keychain { service, account } => keychain::delete(service, account),
            #[cfg(windows)]
            SecretStore::Dpapi(path) => remove_if_exists(path),
        }
    }
}

fn read_if_exists(path: &Path) -> io::Result<Option<Vec<u8>>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

fn remove_if_exists(path: &Path) -> io::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Write `contents` owner-only (0600 on Unix; an existing file is narrowed).
pub fn write_private(path: &Path, contents: &[u8]) -> io::Result<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        options.mode(0o600);
        let mut file = options.open(path)?;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        file.write_all(contents)?;
        file.sync_all()
    }
    #[cfg(not(unix))]
    {
        let mut file = options.open(path)?;
        file.write_all(contents)?;
        file.sync_all()
    }
}

#[cfg(target_os = "macos")]
mod keychain {
    use security_framework::passwords;
    use std::io;

    // errSecItemNotFound
    const NOT_FOUND: i32 = -25300;

    fn to_io(e: security_framework::base::Error) -> io::Error {
        io::Error::other(format!("keychain: {e}"))
    }

    pub fn load(service: &str, account: &str) -> io::Result<Option<Vec<u8>>> {
        match passwords::get_generic_password(service, account) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(e) if e.code() == NOT_FOUND => Ok(None),
            Err(e) => Err(to_io(e)),
        }
    }

    pub fn save(service: &str, account: &str, secret: &[u8]) -> io::Result<()> {
        passwords::set_generic_password(service, account, secret).map_err(to_io)
    }

    pub fn delete(service: &str, account: &str) -> io::Result<()> {
        match passwords::delete_generic_password(service, account) {
            Err(e) if e.code() != NOT_FOUND => Err(to_io(e)),
            _ => Ok(()),
        }
    }
}

#[cfg(windows)]
mod dpapi {
    use std::io;
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    fn run(
        input: &[u8],
        call: impl FnOnce(*const CRYPT_INTEGER_BLOB, *mut CRYPT_INTEGER_BLOB) -> i32,
    ) -> io::Result<Vec<u8>> {
        let blob_in = CRYPT_INTEGER_BLOB {
            cbData: input.len() as u32,
            pbData: input.as_ptr() as *mut u8,
        };
        let mut blob_out = CRYPT_INTEGER_BLOB {
            cbData: 0,
            pbData: std::ptr::null_mut(),
        };
        if call(&blob_in, &mut blob_out) == 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: on success the API returns a LocalAlloc'd buffer of cbData bytes.
        let out = unsafe {
            std::slice::from_raw_parts(blob_out.pbData, blob_out.cbData as usize).to_vec()
        };
        unsafe { LocalFree(blob_out.pbData as _) };
        Ok(out)
    }

    pub fn protect(secret: &[u8]) -> io::Result<Vec<u8>> {
        run(secret, |input, output| unsafe {
            CryptProtectData(
                input,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                output,
            )
        })
    }

    pub fn unprotect(sealed: &[u8]) -> io::Result<Vec<u8>> {
        run(sealed, |input, output| unsafe {
            CryptUnprotectData(
                input,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                output,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_store_round_trip_and_delete() {
        let dir = tempfile::tempdir().unwrap();
        let store = SecretStore::File(dir.path().join("s"));
        assert_eq!(store.load().unwrap(), None);
        store.save(b"secret").unwrap();
        assert_eq!(store.load().unwrap().as_deref(), Some(&b"secret"[..]));
        store.delete().unwrap();
        store.delete().unwrap();
        assert_eq!(store.load().unwrap(), None);
        assert_eq!(store.storage_class(), "file");
    }

    #[cfg(unix)]
    #[test]
    fn file_store_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s");
        SecretStore::File(path.clone()).save(b"x").unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    /// Needs an unlocked login keychain, which CI runners and `cargo test`
    /// over SSH do not have: run with `cargo test -- --ignored` on a Mac.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore]
    fn keychain_round_trip() {
        let store = SecretStore::Keychain {
            service: "sh.nodea.test".into(),
            account: format!("roundtrip-{}", std::process::id()),
        };
        store.save(b"secret").unwrap();
        assert_eq!(store.load().unwrap().as_deref(), Some(&b"secret"[..]));
        store.delete().unwrap();
        assert_eq!(store.load().unwrap(), None);
        assert_eq!(store.storage_class(), "keychain");
    }

    #[cfg(windows)]
    #[test]
    fn dpapi_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.dpapi");
        let store = SecretStore::Dpapi(path.clone());
        store.save(b"secret").unwrap();
        assert_ne!(std::fs::read(&path).unwrap(), b"secret");
        assert_eq!(store.load().unwrap().as_deref(), Some(&b"secret"[..]));
        assert_eq!(store.storage_class(), "dpapi_file");
    }
}
