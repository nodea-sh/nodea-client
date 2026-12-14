//! The device key (p2p shared base §4.2): ECDSA P-256, made on the device on
//! the first start with `p2p_link_v1`, never leaving it. Peers pin the SHA-256
//! of its SubjectPublicKeyInfo, which the backend took from this device's
//! live session (`DeviceKey`).

use crate::secret::SecretStore;
use ring::rand::SystemRandom;
use ring::signature::{EcdsaKeyPair, KeyPair, ECDSA_P256_SHA256_ASN1_SIGNING};
use std::io;

/// SubjectPublicKeyInfo for an uncompressed P-256 point, up to the point:
/// SEQUENCE { SEQUENCE { id-ecPublicKey, prime256v1 }, BIT STRING (66 bytes) }.
pub(crate) const P256_SPKI_PREFIX: [u8; 26] = [
    0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01, 0x06, 0x08, 0x2a,
    0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00,
];

/// The device's key pair and what is said about it on the wire.
pub struct DeviceKey {
    pkcs8: Vec<u8>,
    spki_der: Vec<u8>,
    spki_sha256: [u8; 32],
    storage: &'static str,
}

impl std::fmt::Debug for DeviceKey {
    // Never prints the private key (§13).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceKey")
            .field("spki_sha256", &hex(&self.spki_sha256))
            .field("storage", &self.storage)
            .finish()
    }
}

impl DeviceKey {
    /// The key in `store`, or a new one saved there.
    pub fn load_or_create(store: &SecretStore) -> io::Result<Self> {
        let pkcs8 = match store.load()? {
            Some(pkcs8) => pkcs8,
            None => {
                let pkcs8 = generate_pkcs8()?;
                store.save(&pkcs8)?;
                pkcs8
            }
        };
        Self::from_pkcs8(pkcs8, store.storage_class())
    }

    /// A key that is never stored, for tests and tools.
    pub fn ephemeral() -> Self {
        Self::from_pkcs8(generate_pkcs8().expect("P-256 key generation"), "ephemeral")
            .expect("a key just generated parses")
    }

    pub(crate) fn from_pkcs8(pkcs8: Vec<u8>, storage: &'static str) -> io::Result<Self> {
        let pair = EcdsaKeyPair::from_pkcs8(
            &ECDSA_P256_SHA256_ASN1_SIGNING,
            &pkcs8,
            &SystemRandom::new(),
        )
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("device key: {e}")))?;
        let mut spki_der = P256_SPKI_PREFIX.to_vec();
        spki_der.extend_from_slice(pair.public_key().as_ref());
        let spki_sha256 = sha256(&spki_der);
        Ok(Self {
            pkcs8,
            spki_der,
            spki_sha256,
            storage,
        })
    }

    /// PKCS#8 DER of the private key, for the TLS certificate (§5.1).
    pub fn pkcs8_der(&self) -> &[u8] {
        &self.pkcs8
    }

    pub fn spki_der(&self) -> &[u8] {
        &self.spki_der
    }

    pub fn spki_sha256(&self) -> [u8; 32] {
        self.spki_sha256
    }

    /// `keychain`, `dpapi_file` or `file` (§9 `DeviceKey.key_storage`).
    pub fn key_storage(&self) -> &'static str {
        self.storage
    }

    /// ES256 over `message`, ASN.1 DER (P2P project 2 §8: usage receipts).
    pub fn sign(&self, message: &[u8]) -> io::Result<Vec<u8>> {
        let rng = SystemRandom::new();
        let pair = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &self.pkcs8, &rng)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("device key: {e}")))?;
        pair.sign(&rng, message)
            .map(|sig| sig.as_ref().to_vec())
            .map_err(|e| io::Error::other(format!("signing: {e}")))
    }
}

/// Whether `signature` (ES256, ASN.1 DER) over `message` is by the P-256
/// key whose SubjectPublicKeyInfo is `spki_der`.
pub fn verify(spki_der: &[u8], message: &[u8], signature: &[u8]) -> bool {
    let Some(point) = spki_der.strip_prefix(P256_SPKI_PREFIX.as_slice()) else {
        return false;
    };
    ring::signature::UnparsedPublicKey::new(&ring::signature::ECDSA_P256_SHA256_ASN1, point)
        .verify(message, signature)
        .is_ok()
}

fn generate_pkcs8() -> io::Result<Vec<u8>> {
    EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &SystemRandom::new())
        .map(|doc| doc.as_ref().to_vec())
        .map_err(|e| io::Error::other(format!("device key generation: {e}")))
}

pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    let digest = ring::digest::digest(&ring::digest::SHA256, bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(digest.as_ref());
    out
}

/// Lower-case hex, for logs of key hashes (never keys).
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_store_creates_then_reloads() {
        let dir = tempfile::tempdir().unwrap();
        let store = SecretStore::File(dir.path().join("device_key"));

        let first = DeviceKey::load_or_create(&store).unwrap();
        let second = DeviceKey::load_or_create(&store).unwrap();

        assert_eq!(first.spki_sha256(), second.spki_sha256());
        assert_eq!(first.key_storage(), "file");
    }

    #[cfg(unix)]
    #[test]
    fn file_store_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("device_key");
        DeviceKey::load_or_create(&SecretStore::File(path.clone())).unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    #[test]
    fn spki_is_a_p256_subject_public_key_info() {
        let key = DeviceKey::ephemeral();
        assert_eq!(key.spki_der().len(), 91);
        assert_eq!(&key.spki_der()[..26], &P256_SPKI_PREFIX);
        assert_eq!(key.spki_der()[26], 0x04, "uncompressed point");
        assert_eq!(key.spki_sha256(), sha256(key.spki_der()));
    }

    #[test]
    fn two_devices_get_different_keys() {
        assert_ne!(
            DeviceKey::ephemeral().spki_sha256(),
            DeviceKey::ephemeral().spki_sha256()
        );
    }

    #[test]
    fn a_corrupt_store_is_an_error_not_a_new_key() {
        let dir = tempfile::tempdir().unwrap();
        let store = SecretStore::File(dir.path().join("device_key"));
        store.save(b"not a key").unwrap();
        assert!(DeviceKey::load_or_create(&store).is_err());
    }

    #[test]
    fn debug_never_shows_the_private_key() {
        let key = DeviceKey::ephemeral();
        let shown = format!("{key:?}");
        assert!(shown.contains(&hex(&key.spki_sha256())));
        assert!(!shown.contains(&hex(key.pkcs8_der())));
    }
}
