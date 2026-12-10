//! Test support for B3 (feature `testing`, never in a release build): a CA
//! with the backend's certificate profile and a grant signer that signs the
//! way the backend does. The golden vector in tests/fixtures checks the
//! backend's own output; these let tests make any case on this side.

use crate::grant::kid_of;
use crate::keystore::DeviceKey;
use ciborium::Value;
use coset::{iana, CoseSign1Builder, HeaderBuilder, TaggedCborSerializable};
use rcgen::{
    BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, KeyPair,
    KeyUsagePurpose, SanType,
};
use ring::rand::SystemRandom;
use ring::signature::{EcdsaKeyPair, KeyPair as _, ECDSA_P256_SHA256_FIXED_SIGNING};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

pub struct TestCa {
    pub root_der: Vec<u8>,
    issuer: rcgen::Issuer<'static, KeyPair>,
    serials: AtomicU64,
}

impl Default for TestCa {
    fn default() -> Self {
        Self::new()
    }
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
            serials: AtomicU64::new(1),
        }
    }

    /// A device certificate as the backend writes it (user `u-1`), valid
    /// from `not_before` for `hours`.
    pub fn issue(
        &self,
        key: &DeviceKey,
        device: &str,
        org: i64,
        not_before: SystemTime,
        hours: u64,
    ) -> Vec<u8> {
        self.issue_for(
            key,
            device,
            org,
            not_before,
            not_before + Duration::from_secs(hours * 3600),
        )
    }

    /// A certificate valid now, 24 h, backdated 5 minutes like the backend's.
    pub fn issue_now(&self, key: &DeviceKey, device: &str, org: i64) -> Vec<u8> {
        self.issue(
            key,
            device,
            org,
            SystemTime::now() - Duration::from_secs(300),
            24,
        )
    }

    pub fn issue_for(
        &self,
        key: &DeviceKey,
        device: &str,
        org: i64,
        not_before: SystemTime,
        not_after: SystemTime,
    ) -> Vec<u8> {
        let pkcs8 = rustls::pki_types::PrivatePkcs8KeyDer::from(key.pkcs8_der().to_vec());
        let pair =
            KeyPair::from_pkcs8_der_and_sign_algo(&pkcs8, &rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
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
        params.not_after = not_after.into();
        // Unique, positive, no leading zero byte.
        let n = self.serials.fetch_add(1, Ordering::SeqCst);
        let mut serial = vec![0x42];
        serial.extend_from_slice(&n.to_be_bytes());
        params.serial_number = Some(rcgen::SerialNumber::from_slice(&serial));
        params
            .signed_by(&pair, &self.issuer)
            .unwrap()
            .der()
            .to_vec()
    }
}

pub struct GrantKey {
    pair: EcdsaKeyPair,
    pub spki_der: Vec<u8>,
    pub kid: Vec<u8>,
}

impl Default for GrantKey {
    fn default() -> Self {
        Self::new()
    }
}

impl GrantKey {
    pub fn new() -> Self {
        let rng = SystemRandom::new();
        let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, &rng).unwrap();
        let pair = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, pkcs8.as_ref(), &rng)
            .unwrap();
        let mut spki_der = crate::keystore::P256_SPKI_PREFIX.to_vec();
        spki_der.extend_from_slice(pair.public_key().as_ref());
        let kid = kid_of(&spki_der);
        Self {
            pair,
            spki_der,
            kid,
        }
    }

    /// `(kid, spki_der)`, as `DeviceCert.grant_keys` carries it.
    pub fn entry(&self) -> (Vec<u8>, Vec<u8>) {
        (self.kid.clone(), self.spki_der.clone())
    }

    pub fn sign_payload(&self, payload: Vec<u8>) -> Vec<u8> {
        self.sign_with(
            HeaderBuilder::new()
                .algorithm(iana::Algorithm::ES256)
                .key_id(self.kid.clone())
                .build(),
            payload,
        )
    }

    pub fn sign_with(&self, protected: coset::Header, payload: Vec<u8>) -> Vec<u8> {
        let rng = SystemRandom::new();
        CoseSign1Builder::new()
            .protected(protected)
            .payload(payload)
            .create_signature(b"", |data| {
                self.pair.sign(&rng, data).unwrap().as_ref().to_vec()
            })
            .build()
            .to_tagged_vec()
            .unwrap()
    }

    pub fn grant(
        &self,
        org: i64,
        from: &str,
        to: &str,
        purpose: &str,
        nbf: i64,
        exp: i64,
    ) -> Vec<u8> {
        self.sign_payload(payload(org, from, to, purpose, nbf, exp))
    }
}

/// A grant payload with scope `{model: "m-1"}`.
pub fn payload(org: i64, from: &str, to: &str, purpose: &str, nbf: i64, exp: i64) -> Vec<u8> {
    payload_scoped(org, from, to, purpose, nbf, exp, &[("model", "m-1")])
}

/// A grant payload with these text scope entries (project 2: model, lease).
pub fn payload_scoped(
    org: i64,
    from: &str,
    to: &str,
    purpose: &str,
    nbf: i64,
    exp: i64,
    scope: &[(&str, &str)],
) -> Vec<u8> {
    let scope = scope
        .iter()
        .map(|(k, v)| (Value::Text((*k).into()), Value::Text((*v).into())))
        .collect();
    let map = Value::Map(vec![
        (Value::Text("org".into()), Value::Integer(org.into())),
        (Value::Text("from".into()), Value::Text(from.into())),
        (Value::Text("to".into()), Value::Text(to.into())),
        (Value::Text("purpose".into()), Value::Text(purpose.into())),
        (Value::Text("scope".into()), Value::Map(scope)),
        (Value::Text("nbf".into()), Value::Integer(nbf.into())),
        (Value::Text("exp".into()), Value::Integer(exp.into())),
    ]);
    let mut out = Vec::new();
    ciborium::into_writer(&map, &mut out).unwrap();
    out
}

/// Unix seconds on the system clock.
pub fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64
}
