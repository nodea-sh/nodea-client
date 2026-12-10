//! Base B3 (nodea docs/p2p-shared-base.md appendix A, revision 3.2): what a
//! device needs to verify its peers without the backend.
//!
//! - **Trust:** the CA roots (two during a rotation), the grant keys by `kid`,
//!   this device's own certificate and its organization, and the clock.
//! - **Verifier path 2:** a peer's certificate passes when it chains to a
//!   trusted root, is valid on the corrected clock and names the same
//!   organization; the caller also checks revocation.
//! - **Clock:** `DeviceCert.server_time_ms` anchors a monotonic clock, so a
//!   device whose wall clock is wrong (or is rolled back) still checks
//!   certificates and grants against the backend's time.
//! - **Org Lock hook** (project 3): a list of required extra signers per
//!   organization, always empty in this project.

use crate::keystore::{sha256, DeviceKey};
use rustls::pki_types::{CertificateDer, UnixTime};
use std::collections::HashMap;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use webpki::KeyUsage;

/// SubjectPublicKeyInfo prefix of an uncompressed P-256 key (keystore.rs).
const P256_SPKI_PREFIX_LEN: usize = 26;
const P256_SPKI_LEN: usize = 91;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PkiError {
    /// Not DER, or not the certificate profile the CA issues.
    BadCertificate(&'static str),
    /// No chain to a trusted root, or not valid at the corrected time.
    Untrusted(String),
    /// Chains to our CA but names another organization.
    OtherOrganization,
    /// Our own certificate is not for our device id or our key.
    NotOurs(&'static str),
    BadKey,
}

impl std::fmt::Display for PkiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for PkiError {}

/// The time checks run against: the backend's clock when an offset is known
/// (appendix A), else the system clock.
#[derive(Clone, Debug)]
pub enum Clock {
    /// `server_ms` was the backend's time at `at`; now is that plus the
    /// monotonic time since, which a wall-clock rollback can't change.
    Corrected { server_ms: i64, at: Instant },
    /// The system clock: before any `DeviceCert`, and only for the test-only
    /// switch that disables the offset (`--p2p-test-no-clock-offset`).
    System,
}

impl Clock {
    pub fn from_server_time(server_ms: i64) -> Self {
        Clock::Corrected {
            server_ms,
            at: Instant::now(),
        }
    }

    pub fn now_ms(&self) -> i64 {
        match self {
            Clock::Corrected { server_ms, at } => *server_ms + at.elapsed().as_millis() as i64,
            Clock::System => SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0),
        }
    }

    pub fn now_unix(&self) -> UnixTime {
        UnixTime::since_unix_epoch(Duration::from_millis(self.now_ms().max(0) as u64))
    }

    /// How far this clock is from the system clock (positive: the system
    /// clock is behind), for logs.
    pub fn offset_ms(&self) -> i64 {
        self.now_ms() - Clock::System.now_ms()
    }
}

/// What a verified certificate says (path 2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerCert {
    pub device_id: String,
    pub organization_id: i64,
    pub user_id: String,
    /// Big-endian, no leading zero bytes: as the backend lists revocations.
    pub serial: Vec<u8>,
    pub not_before_ms: i64,
    pub not_after_ms: i64,
    pub spki_sha256: [u8; 32],
    pub cert_sha256: [u8; 32],
}

/// Everything a device needs to verify peers without the backend.
#[derive(Clone)]
pub struct Trust {
    roots: Vec<CertificateDer<'static>>,
    /// kid -> uncompressed P-256 point.
    grant_keys: HashMap<Vec<u8>, Vec<u8>>,
    own_cert: CertificateDer<'static>,
    own: PeerCert,
    clock: Clock,
    /// Org Lock (project 3): signers whose signature a certificate must also
    /// carry. Always empty here; kept so the verifier's shape is fixed.
    required_signers: Vec<Vec<u8>>,
}

impl std::fmt::Debug for Trust {
    // Ids and hashes only (§13).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Trust")
            .field("device_id", &self.own.device_id)
            .field("organization_id", &self.own.organization_id)
            .field("roots", &self.roots.len())
            .field("grant_keys", &self.grant_keys.len())
            .field("not_after_ms", &self.own.not_after_ms)
            .finish()
    }
}

impl Trust {
    /// Trust from a `DeviceCert`. Our own certificate must chain to one of
    /// the roots, carry our key and name our device id.
    pub fn new(
        device_id: &str,
        key: &DeviceKey,
        cert_der: Vec<u8>,
        roots_der: Vec<Vec<u8>>,
        grant_keys: Vec<(Vec<u8>, Vec<u8>)>,
        clock: Clock,
    ) -> Result<Self, PkiError> {
        let roots: Vec<CertificateDer<'static>> =
            roots_der.into_iter().map(CertificateDer::from).collect();
        if roots.is_empty() {
            return Err(PkiError::Untrusted("no roots".into()));
        }
        let mut keys = HashMap::new();
        for (kid, spki) in grant_keys {
            keys.insert(kid, p256_point(&spki)?);
        }
        let own_cert = CertificateDer::from(cert_der);
        let mut trust = Self {
            roots,
            grant_keys: keys,
            own_cert: own_cert.clone(),
            own: PeerCert {
                device_id: String::new(),
                organization_id: 0,
                user_id: String::new(),
                serial: vec![],
                not_before_ms: 0,
                not_after_ms: 0,
                spki_sha256: [0; 32],
                cert_sha256: [0; 32],
            },
            clock,
            required_signers: Vec::new(),
        };
        let own = trust.verify_chain(&own_cert)?;
        if own.device_id != device_id {
            return Err(PkiError::NotOurs("device id"));
        }
        if own.spki_sha256 != key.spki_sha256() {
            return Err(PkiError::NotOurs("key"));
        }
        trust.own = own;
        Ok(trust)
    }

    pub fn organization_id(&self) -> i64 {
        self.own.organization_id
    }

    pub fn own(&self) -> &PeerCert {
        &self.own
    }

    pub fn own_cert(&self) -> &CertificateDer<'static> {
        &self.own_cert
    }

    pub fn clock(&self) -> &Clock {
        &self.clock
    }

    pub fn now_ms(&self) -> i64 {
        self.clock.now_ms()
    }

    pub fn grant_key(&self, kid: &[u8]) -> Option<&[u8]> {
        self.grant_keys.get(kid).map(Vec::as_slice)
    }

    pub fn required_signers(&self) -> &[Vec<u8>] {
        &self.required_signers
    }

    /// When our certificate should be renewed: at half its life (appendix
    /// A), on the corrected clock.
    pub fn renew_at_ms(&self) -> i64 {
        self.own.not_before_ms + (self.own.not_after_ms - self.own.not_before_ms) / 2
    }

    /// Verifier path 2: chains to a trusted root, valid now, same org.
    pub fn verify_peer(&self, cert: &CertificateDer<'_>) -> Result<PeerCert, PkiError> {
        let peer = self.verify_chain(cert)?;
        if peer.organization_id != self.own.organization_id {
            return Err(PkiError::OtherOrganization);
        }
        Ok(peer)
    }

    fn verify_chain(&self, cert: &CertificateDer<'_>) -> Result<PeerCert, PkiError> {
        let anchors: Vec<_> = self
            .roots
            .iter()
            .filter_map(|r| webpki::anchor_from_trusted_cert(r).ok())
            .collect();
        let ee = webpki::EndEntityCert::try_from(cert)
            .map_err(|_| PkiError::BadCertificate("not a certificate"))?;
        let algs = rustls::crypto::ring::default_provider()
            .signature_verification_algorithms
            .all;
        let now = self.clock.now_unix();
        // Both ends present the same certificate, as client and as server.
        for usage in [KeyUsage::client_auth(), KeyUsage::server_auth()] {
            ee.verify_for_usage(algs, &anchors, &[], now, usage, None, None)
                .map_err(|e| PkiError::Untrusted(format!("{e:?}")))?;
        }
        parse(cert)
    }
}

/// The names and validity the CA writes (appendix A): CN `device_id`; SANs
/// `nodea://org/{org}/device/{device}` and `nodea://user/{user}`.
pub fn parse(cert: &CertificateDer<'_>) -> Result<PeerCert, PkiError> {
    use x509_parser::prelude::*;
    let (_, x) = X509Certificate::from_der(cert.as_ref())
        .map_err(|_| PkiError::BadCertificate("not DER"))?;
    let cn = x
        .subject()
        .iter_common_name()
        .next()
        .and_then(|c| c.as_str().ok())
        .ok_or(PkiError::BadCertificate("no CN"))?
        .to_string();
    let mut org_device: Option<(i64, String)> = None;
    let mut user: Option<String> = None;
    if let Ok(Some(san)) = x.subject_alternative_name() {
        for name in &san.value.general_names {
            if let GeneralName::URI(uri) = name {
                if let Some(rest) = uri.strip_prefix("nodea://org/") {
                    if let Some((org, device)) = rest.split_once("/device/") {
                        if let Ok(org) = org.parse::<i64>() {
                            org_device = Some((org, device.to_string()));
                        }
                    }
                } else if let Some(u) = uri.strip_prefix("nodea://user/") {
                    user = Some(u.to_string());
                }
            }
        }
    }
    let (organization_id, san_device) = org_device.ok_or(PkiError::BadCertificate("no org SAN"))?;
    if san_device != cn {
        return Err(PkiError::BadCertificate("CN and SAN device differ"));
    }
    let serial: Vec<u8> = x
        .raw_serial()
        .iter()
        .copied()
        .skip_while(|b| *b == 0)
        .collect();
    let spki = x.public_key().raw;
    Ok(PeerCert {
        device_id: cn,
        organization_id,
        user_id: user.ok_or(PkiError::BadCertificate("no user SAN"))?,
        serial,
        not_before_ms: x.validity().not_before.timestamp() * 1000,
        not_after_ms: x.validity().not_after.timestamp() * 1000,
        spki_sha256: sha256(spki),
        cert_sha256: sha256(cert.as_ref()),
    })
}

/// The uncompressed point of a P-256 SubjectPublicKeyInfo.
pub fn p256_point(spki_der: &[u8]) -> Result<Vec<u8>, PkiError> {
    if spki_der.len() != P256_SPKI_LEN
        || spki_der[..P256_SPKI_PREFIX_LEN] != crate::keystore::P256_SPKI_PREFIX
    {
        return Err(PkiError::BadKey);
    }
    Ok(spki_der[P256_SPKI_PREFIX_LEN..].to_vec())
}

#[cfg(test)]
pub(crate) mod testca {
    //! A CA with the backend's certificate profile, for tests on this side
    //! (the golden vector in tests/fixtures checks the backend's own).
    use super::*;
    use rcgen::{
        BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, KeyPair,
        KeyUsagePurpose, SanType,
    };

    pub struct TestCa {
        pub root_der: Vec<u8>,
        issuer: rcgen::Issuer<'static, KeyPair>,
    }

    impl TestCa {
        pub fn new() -> Self {
            let key = KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
            let mut params = CertificateParams::new(vec![]).unwrap();
            params
                .distinguished_name
                .push(DnType::CommonName, "test device CA");
            params.is_ca = IsCa::Ca(BasicConstraints::Constrained(0));
            params.key_usages = vec![KeyUsagePurpose::KeyCertSign];
            let root = params.self_signed(&key).unwrap();
            Self {
                root_der: root.der().to_vec(),
                issuer: rcgen::Issuer::new(params, key),
            }
        }

        /// A device certificate as the backend writes it, valid from
        /// `not_before` for `hours`.
        pub fn issue(
            &self,
            key: &DeviceKey,
            device: &str,
            org: i64,
            not_before: SystemTime,
            hours: u64,
        ) -> Vec<u8> {
            let pkcs8 = rustls::pki_types::PrivatePkcs8KeyDer::from(key.pkcs8_der().to_vec());
            let pair =
                KeyPair::from_pkcs8_der_and_sign_algo(&pkcs8, &rcgen::PKCS_ECDSA_P256_SHA256)
                    .unwrap();
            let mut params = CertificateParams::new(vec![]).unwrap();
            params.distinguished_name.push(DnType::CommonName, device);
            params.subject_alt_names = vec![
                SanType::URI(
                    format!("nodea://org/{org}/device/{device}")
                        .try_into()
                        .unwrap(),
                ),
                SanType::URI("nodea://user/u-1".try_into().unwrap()),
            ];
            params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
            params.extended_key_usages = vec![
                ExtendedKeyUsagePurpose::ServerAuth,
                ExtendedKeyUsagePurpose::ClientAuth,
            ];
            params.not_before = not_before.into();
            params.not_after = (not_before + Duration::from_secs(hours * 3600)).into();
            params.serial_number = Some(rcgen::SerialNumber::from_slice(
                &crate::keystore::sha256(device.as_bytes())[..16],
            ));
            params
                .signed_by(&pair, &self.issuer)
                .unwrap()
                .der()
                .to_vec()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testca::TestCa;
    use super::*;

    fn hours_ago(h: u64) -> SystemTime {
        SystemTime::now() - Duration::from_secs(h * 3600)
    }

    fn trust_for(ca: &TestCa, key: &DeviceKey, device: &str, org: i64, clock: Clock) -> Trust {
        let cert = ca.issue(key, device, org, hours_ago(1), 24);
        Trust::new(device, key, cert, vec![ca.root_der.clone()], vec![], clock).unwrap()
    }

    #[test]
    fn the_peer_certificate_names_its_device_org_and_user() {
        let ca = TestCa::new();
        let me = DeviceKey::ephemeral();
        let trust = trust_for(&ca, &me, "dev-a", 7, Clock::System);
        let peer_key = DeviceKey::ephemeral();
        let der = ca.issue(&peer_key, "dev-b", 7, hours_ago(1), 24);
        let peer = trust.verify_peer(&CertificateDer::from(der)).unwrap();
        assert_eq!(peer.device_id, "dev-b");
        assert_eq!(peer.organization_id, 7);
        assert_eq!(peer.user_id, "u-1");
        assert_eq!(peer.spki_sha256, peer_key.spki_sha256());
        assert_eq!(trust.organization_id(), 7);
    }

    #[test]
    fn a_certificate_of_another_org_is_refused() {
        let ca = TestCa::new();
        let me = DeviceKey::ephemeral();
        let trust = trust_for(&ca, &me, "dev-a", 7, Clock::System);
        let der = ca.issue(&DeviceKey::ephemeral(), "dev-x", 8, hours_ago(1), 24);
        assert_eq!(
            trust.verify_peer(&CertificateDer::from(der)),
            Err(PkiError::OtherOrganization)
        );
    }

    #[test]
    fn a_self_signed_certificate_is_not_path_2() {
        let ca = TestCa::new();
        let me = DeviceKey::ephemeral();
        let trust = trust_for(&ca, &me, "dev-a", 7, Clock::System);
        let (own, _) = crate::tls::certificate(&DeviceKey::ephemeral()).unwrap();
        assert!(trust.verify_peer(&own).is_err());
    }

    #[test]
    fn a_certificate_from_another_ca_is_refused() {
        let ca = TestCa::new();
        let rogue = TestCa::new();
        let me = DeviceKey::ephemeral();
        let trust = trust_for(&ca, &me, "dev-a", 7, Clock::System);
        let der = rogue.issue(&DeviceKey::ephemeral(), "dev-b", 7, hours_ago(1), 24);
        assert!(matches!(
            trust.verify_peer(&CertificateDer::from(der)),
            Err(PkiError::Untrusted(_))
        ));
    }

    #[test]
    fn a_certificate_from_either_trusted_root_verifies() {
        let old = TestCa::new();
        let new = TestCa::new();
        let me = DeviceKey::ephemeral();
        let cert = new.issue(&me, "dev-a", 7, hours_ago(1), 24);
        let trust = Trust::new(
            "dev-a",
            &me,
            cert,
            vec![new.root_der.clone(), old.root_der.clone()],
            vec![],
            Clock::System,
        )
        .unwrap();
        let from_old = old.issue(&DeviceKey::ephemeral(), "dev-b", 7, hours_ago(1), 24);
        assert!(trust.verify_peer(&CertificateDer::from(from_old)).is_ok());
    }

    #[test]
    fn an_expired_certificate_is_refused() {
        let ca = TestCa::new();
        let me = DeviceKey::ephemeral();
        let trust = trust_for(&ca, &me, "dev-a", 7, Clock::System);
        let der = ca.issue(&DeviceKey::ephemeral(), "dev-b", 7, hours_ago(30), 24);
        assert!(matches!(
            trust.verify_peer(&CertificateDer::from(der)),
            Err(PkiError::Untrusted(_))
        ));
    }

    #[test]
    fn validity_uses_the_corrected_clock() {
        let ca = TestCa::new();
        let me = DeviceKey::ephemeral();
        // The backend says it is 10 minutes later than this machine thinks,
        // and a peer's certificate starts in 5 minutes (system time): valid
        // on the corrected clock, not on the system one.
        let ahead = Clock::from_server_time(Clock::System.now_ms() + 10 * 60 * 1000);
        let trust = trust_for(&ca, &me, "dev-a", 7, ahead);
        let soon = SystemTime::now() + Duration::from_secs(5 * 60);
        let der = CertificateDer::from(ca.issue(&DeviceKey::ephemeral(), "dev-b", 7, soon, 24));
        assert!(trust.verify_peer(&der).is_ok());
        let system = trust_for(&ca, &me, "dev-a", 7, Clock::System);
        assert!(system.verify_peer(&der).is_err());
    }

    #[test]
    fn our_own_certificate_must_carry_our_key_and_id() {
        let ca = TestCa::new();
        let me = DeviceKey::ephemeral();
        let cert = ca.issue(&me, "dev-a", 7, hours_ago(1), 24);
        let other = DeviceKey::ephemeral();
        assert_eq!(
            Trust::new(
                "dev-a",
                &other,
                cert.clone(),
                vec![ca.root_der.clone()],
                vec![],
                Clock::System
            )
            .err(),
            Some(PkiError::NotOurs("key"))
        );
        assert_eq!(
            Trust::new(
                "dev-z",
                &me,
                cert,
                vec![ca.root_der.clone()],
                vec![],
                Clock::System
            )
            .err(),
            Some(PkiError::NotOurs("device id"))
        );
    }

    #[test]
    fn renewal_is_due_at_half_life() {
        let ca = TestCa::new();
        let me = DeviceKey::ephemeral();
        let trust = trust_for(&ca, &me, "dev-a", 7, Clock::System);
        let own = trust.own();
        assert_eq!(
            trust.renew_at_ms(),
            own.not_before_ms + 12 * 3600 * 1000,
            "24 h certificate, renewed after 12 h"
        );
    }

    #[test]
    fn required_signers_are_empty_and_unused() {
        let ca = TestCa::new();
        let me = DeviceKey::ephemeral();
        assert!(trust_for(&ca, &me, "dev-a", 7, Clock::System)
            .required_signers()
            .is_empty());
    }

    #[test]
    fn a_rolled_back_wall_clock_does_not_move_the_corrected_clock() {
        // The corrected clock is anchored to a monotonic Instant: only the
        // server time and elapsed time matter.
        let clock = Clock::from_server_time(1_000_000);
        let a = clock.now_ms();
        std::thread::sleep(Duration::from_millis(5));
        let b = clock.now_ms();
        assert!(a >= 1_000_000 && b > a && b < 1_000_000 + 5_000);
    }

    /// The backend's own output (nodea backend/tests/fixtures/make_b3_golden.py):
    /// what the CA and the grant signer emit, verified here.
    mod golden {
        use super::*;
        use crate::grant::{self, GrantError};

        struct Golden {
            now_ms: i64,
            trust: Trust,
            serial: Vec<u8>,
            grant: Vec<u8>,
        }

        fn h(v: &serde_json::Value, k: &str) -> Vec<u8> {
            hex::decode(v[k].as_str().unwrap()).unwrap()
        }

        fn golden() -> Golden {
            let v: serde_json::Value =
                serde_json::from_str(include_str!("../tests/fixtures/b3_golden.json")).unwrap();
            let now_ms = v["now"].as_i64().unwrap() * 1000;
            let key = DeviceKey::from_pkcs8(h(&v, "device_pkcs8"), "golden").unwrap();
            let trust = Trust::new(
                "dev-a",
                &key,
                h(&v, "device_cert_der"),
                vec![h(&v, "root_der")],
                vec![(h(&v, "grant_kid"), h(&v, "grant_spki_der"))],
                Clock::from_server_time(now_ms + 1000),
            )
            .unwrap();
            Golden {
                now_ms,
                trust,
                serial: h(&v, "device_serial"),
                grant: h(&v, "grant"),
            }
        }

        #[test]
        fn the_backend_certificate_verifies_and_parses() {
            let g = golden();
            let own = g.trust.own();
            assert_eq!(own.device_id, "dev-a");
            assert_eq!(own.organization_id, 42);
            assert_eq!(own.user_id, "user-a");
            assert_eq!(own.serial, g.serial);
            // Valid for 24 h from issue, backdated 5 minutes.
            assert_eq!(own.not_before_ms, g.now_ms - 5 * 60 * 1000);
            assert_eq!(own.not_after_ms, g.now_ms + 24 * 3600 * 1000);
            assert!(g.trust.verify_peer(g.trust.own_cert()).is_ok());
        }

        #[test]
        fn the_backend_grant_verifies_with_its_scope() {
            let g = golden();
            let grant = grant::check(&g.grant, &g.trust, "dev-b", "infer/1").unwrap();
            assert_eq!(grant.org, 42);
            assert_eq!(grant.scope_text("model"), Some("m-1"));
            assert_eq!(grant.scope_int("budget"), Some(4096));
            assert_eq!(grant.exp - grant.nbf, 60);
        }

        #[test]
        fn the_backend_grant_kid_is_the_spki_hash_prefix() {
            let v: serde_json::Value =
                serde_json::from_str(include_str!("../tests/fixtures/b3_golden.json")).unwrap();
            assert_eq!(grant::kid_of(&h(&v, "grant_spki_der")), h(&v, "grant_kid"));
        }

        #[test]
        fn the_backend_grant_is_refused_for_another_peer() {
            let g = golden();
            assert_eq!(
                grant::check(&g.grant, &g.trust, "dev-c", "infer/1"),
                Err(GrantError::Mismatch("from"))
            );
        }
    }
}
