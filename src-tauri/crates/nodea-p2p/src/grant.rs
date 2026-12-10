//! Grants (base B3, appendix A): the backend's signed permission for one
//! device to open one purpose on another, checked by the accepting device
//! without asking the backend.
//!
//! A grant is a tagged COSE_Sign1 (tag 18), ES256, protected header
//! `{1: -7, 4: kid}`, `kid` the first 8 bytes of SHA-256 of the grant key's
//! SubjectPublicKeyInfo. The payload is a CBOR map
//! `{org, from, to, purpose, scope, nbf, exp}`, times in unix seconds, and
//! no grant lives longer than 600 s.

use crate::pki::Trust;
use ciborium::Value;
use coset::{iana, CoseSign1, RegisteredLabelWithPrivate, TaggedCborSerializable};
use ring::signature::{UnparsedPublicKey, ECDSA_P256_SHA256_FIXED};
use std::collections::BTreeMap;

/// The longest a grant may live (appendix A; spec Q3: `max_lease_s` ≤ 600).
pub const MAX_LIFETIME_S: i64 = 600;
/// How early a grant may be used, for the residual error of the corrected
/// clock (one backend round trip).
pub const NBF_SKEW_S: i64 = 5;
/// Bigger is not a grant; bounds what an unauthenticated peer makes us parse.
pub const MAX_GRANT_BYTES: usize = 2048;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrantError {
    Malformed(&'static str),
    UnknownKey,
    BadSignature,
    NotYetValid,
    Expired,
    TooLong,
    /// The grant is valid but not for this organization, device pair or
    /// purpose.
    Mismatch(&'static str),
}

impl std::fmt::Display for GrantError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for GrantError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScopeValue {
    Text(String),
    Int(i64),
}

/// A verified grant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grant {
    pub org: i64,
    pub from: String,
    pub to: String,
    pub purpose: String,
    pub scope: BTreeMap<String, ScopeValue>,
    pub nbf: i64,
    pub exp: i64,
}

impl Grant {
    pub fn scope_text(&self, key: &str) -> Option<&str> {
        match self.scope.get(key) {
            Some(ScopeValue::Text(t)) => Some(t),
            _ => None,
        }
    }

    pub fn scope_int(&self, key: &str) -> Option<i64> {
        match self.scope.get(key) {
            Some(ScopeValue::Int(i)) => Some(*i),
            _ => None,
        }
    }
}

/// The signature and the payload's shape, against the grant keys in
/// `trust`. Says nothing yet about who may use it: see [`check`].
pub fn verify(bytes: &[u8], trust: &Trust) -> Result<Grant, GrantError> {
    if bytes.len() > MAX_GRANT_BYTES {
        return Err(GrantError::Malformed("too big"));
    }
    let sign1 = CoseSign1::from_tagged_slice(bytes).map_err(|_| GrantError::Malformed("COSE"))?;
    let header = &sign1.protected.header;
    if header.alg != Some(RegisteredLabelWithPrivate::Assigned(iana::Algorithm::ES256)) {
        return Err(GrantError::Malformed("alg"));
    }
    if !header.crit.is_empty() {
        return Err(GrantError::Malformed("crit"));
    }
    let point = trust
        .grant_key(&header.key_id)
        .ok_or(GrantError::UnknownKey)?;
    let key = UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, point);
    sign1
        .verify_signature(b"", |sig, data| key.verify(data, sig))
        .map_err(|_| GrantError::BadSignature)?;
    let payload = sign1
        .payload
        .as_deref()
        .ok_or(GrantError::Malformed("payload"))?;
    parse_payload(payload)
}

/// [`verify`], then: for our organization, from `from` (the peer's device
/// id, from its certificate) to us, for `purpose`, valid now on the
/// corrected clock and no longer than [`MAX_LIFETIME_S`].
pub fn check(bytes: &[u8], trust: &Trust, from: &str, purpose: &str) -> Result<Grant, GrantError> {
    let grant = verify(bytes, trust)?;
    if grant.exp - grant.nbf > MAX_LIFETIME_S || grant.exp <= grant.nbf {
        return Err(GrantError::TooLong);
    }
    let now_s = trust.now_ms().div_euclid(1000);
    if now_s + NBF_SKEW_S < grant.nbf {
        return Err(GrantError::NotYetValid);
    }
    if now_s >= grant.exp {
        return Err(GrantError::Expired);
    }
    if grant.org != trust.organization_id() {
        return Err(GrantError::Mismatch("org"));
    }
    if grant.to != trust.own().device_id {
        return Err(GrantError::Mismatch("to"));
    }
    if grant.from != from {
        return Err(GrantError::Mismatch("from"));
    }
    if grant.purpose != purpose {
        return Err(GrantError::Mismatch("purpose"));
    }
    Ok(grant)
}

fn parse_payload(payload: &[u8]) -> Result<Grant, GrantError> {
    let value: Value = ciborium::from_reader(payload).map_err(|_| GrantError::Malformed("CBOR"))?;
    let Value::Map(entries) = value else {
        return Err(GrantError::Malformed("not a map"));
    };
    let mut fields: BTreeMap<String, Value> = BTreeMap::new();
    for (k, v) in entries {
        let Value::Text(k) = k else {
            return Err(GrantError::Malformed("key"));
        };
        if !matches!(
            k.as_str(),
            "org" | "from" | "to" | "purpose" | "scope" | "nbf" | "exp"
        ) {
            return Err(GrantError::Malformed("unknown field"));
        }
        if fields.insert(k, v).is_some() {
            return Err(GrantError::Malformed("duplicate field"));
        }
    }
    let mut take = |name: &'static str| fields.remove(name).ok_or(GrantError::Malformed(name));
    let org = int(take("org")?)?;
    let from = text(take("from")?)?;
    let to = text(take("to")?)?;
    let purpose = text(take("purpose")?)?;
    let nbf = int(take("nbf")?)?;
    let exp = int(take("exp")?)?;
    let Value::Map(scope_entries) = take("scope")? else {
        return Err(GrantError::Malformed("scope"));
    };
    let mut scope = BTreeMap::new();
    for (k, v) in scope_entries {
        let Value::Text(k) = k else {
            return Err(GrantError::Malformed("scope key"));
        };
        let v = match v {
            Value::Text(t) => ScopeValue::Text(t),
            Value::Integer(_) => ScopeValue::Int(int(v)?),
            _ => return Err(GrantError::Malformed("scope value")),
        };
        scope.insert(k, v);
    }
    Ok(Grant {
        org,
        from,
        to,
        purpose,
        scope,
        nbf,
        exp,
    })
}

fn int(v: Value) -> Result<i64, GrantError> {
    match v {
        Value::Integer(i) => i64::try_from(i).map_err(|_| GrantError::Malformed("int")),
        _ => Err(GrantError::Malformed("int")),
    }
}

fn text(v: Value) -> Result<String, GrantError> {
    match v {
        Value::Text(t) => Ok(t),
        _ => Err(GrantError::Malformed("text")),
    }
}

/// The `kid` of a grant key (appendix A).
pub fn kid_of(spki_der: &[u8]) -> Vec<u8> {
    crate::keystore::sha256(spki_der)[..8].to_vec()
}

#[cfg(test)]
pub(crate) mod testsign {
    //! Grants made the way the backend makes them, for tests on this side.
    use super::*;
    use coset::{CoseSign1Builder, HeaderBuilder};
    use ring::rand::SystemRandom;
    use ring::signature::{EcdsaKeyPair, KeyPair, ECDSA_P256_SHA256_FIXED_SIGNING};

    pub struct GrantKey {
        pair: EcdsaKeyPair,
        pub spki_der: Vec<u8>,
        pub kid: Vec<u8>,
    }

    impl GrantKey {
        pub fn new() -> Self {
            let rng = SystemRandom::new();
            let pkcs8 =
                EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, &rng).unwrap();
            let pair =
                EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, pkcs8.as_ref(), &rng)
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

    pub fn payload(org: i64, from: &str, to: &str, purpose: &str, nbf: i64, exp: i64) -> Vec<u8> {
        let map = Value::Map(vec![
            (Value::Text("org".into()), Value::Integer(org.into())),
            (Value::Text("from".into()), Value::Text(from.into())),
            (Value::Text("to".into()), Value::Text(to.into())),
            (Value::Text("purpose".into()), Value::Text(purpose.into())),
            (
                Value::Text("scope".into()),
                Value::Map(vec![(
                    Value::Text("model".into()),
                    Value::Text("m-1".into()),
                )]),
            ),
            (Value::Text("nbf".into()), Value::Integer(nbf.into())),
            (Value::Text("exp".into()), Value::Integer(exp.into())),
        ]);
        let mut out = Vec::new();
        ciborium::into_writer(&map, &mut out).unwrap();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::testsign::{payload, GrantKey};
    use super::*;
    use crate::keystore::DeviceKey;
    use crate::pki::testca::TestCa;
    use crate::pki::{Clock, Trust};
    use std::time::{Duration, SystemTime};

    struct World {
        trust: Trust,
        key: GrantKey,
        now: i64,
    }

    fn world() -> World {
        let ca = TestCa::new();
        let me = DeviceKey::ephemeral();
        let cert = ca.issue(
            &me,
            "dev-a",
            42,
            SystemTime::now() - Duration::from_secs(3600),
            24,
        );
        let key = GrantKey::new();
        let trust = Trust::new(
            "dev-a",
            &me,
            cert,
            vec![ca.root_der.clone()],
            vec![key.entry()],
            Clock::System,
        )
        .unwrap();
        let now = trust.now_ms() / 1000;
        World { trust, key, now }
    }

    #[test]
    fn a_grant_for_us_verifies_and_carries_its_scope() {
        let w = world();
        let g = w
            .key
            .grant(42, "dev-b", "dev-a", "infer/1", w.now, w.now + 60);
        let grant = check(&g, &w.trust, "dev-b", "infer/1").unwrap();
        assert_eq!(grant.scope_text("model"), Some("m-1"));
        assert_eq!(grant.exp - grant.nbf, 60);
    }

    #[test]
    fn a_grant_signed_by_an_unknown_key_is_refused() {
        let w = world();
        let g = GrantKey::new().grant(42, "dev-b", "dev-a", "infer/1", w.now, w.now + 60);
        assert_eq!(
            check(&g, &w.trust, "dev-b", "infer/1"),
            Err(GrantError::UnknownKey)
        );
    }

    #[test]
    fn a_forged_kid_does_not_pass_the_signature() {
        let w = world();
        let other = GrantKey::new();
        let forged = other.sign_with(
            coset::HeaderBuilder::new()
                .algorithm(iana::Algorithm::ES256)
                .key_id(w.key.kid.clone())
                .build(),
            payload(42, "dev-b", "dev-a", "infer/1", w.now, w.now + 60),
        );
        assert_eq!(
            check(&forged, &w.trust, "dev-b", "infer/1"),
            Err(GrantError::BadSignature)
        );
    }

    #[test]
    fn a_tampered_grant_is_refused() {
        let w = world();
        let mut g = w
            .key
            .grant(42, "dev-b", "dev-a", "infer/1", w.now, w.now + 60);
        let at = g.len() - 70; // inside the payload, before the signature
        g[at] ^= 1;
        assert!(check(&g, &w.trust, "dev-b", "infer/1").is_err());
    }

    #[test]
    fn a_grant_with_another_algorithm_is_refused() {
        let w = world();
        let g = w.key.sign_with(
            coset::HeaderBuilder::new()
                .algorithm(iana::Algorithm::EdDSA)
                .key_id(w.key.kid.clone())
                .build(),
            payload(42, "dev-b", "dev-a", "infer/1", w.now, w.now + 60),
        );
        assert_eq!(
            check(&g, &w.trust, "dev-b", "infer/1"),
            Err(GrantError::Malformed("alg"))
        );
    }

    #[test]
    fn an_expired_or_future_grant_is_refused() {
        let w = world();
        let old = w
            .key
            .grant(42, "dev-b", "dev-a", "infer/1", w.now - 120, w.now - 60);
        assert_eq!(
            check(&old, &w.trust, "dev-b", "infer/1"),
            Err(GrantError::Expired)
        );
        let soon = w
            .key
            .grant(42, "dev-b", "dev-a", "infer/1", w.now + 60, w.now + 120);
        assert_eq!(
            check(&soon, &w.trust, "dev-b", "infer/1"),
            Err(GrantError::NotYetValid)
        );
    }

    #[test]
    fn a_grant_longer_than_600_s_is_refused() {
        let w = world();
        let g = w
            .key
            .grant(42, "dev-b", "dev-a", "infer/1", w.now, w.now + 601);
        assert_eq!(
            check(&g, &w.trust, "dev-b", "infer/1"),
            Err(GrantError::TooLong)
        );
    }

    #[test]
    fn a_grant_for_another_org_pair_or_purpose_is_refused() {
        let w = world();
        let cases = [
            (43, "dev-b", "dev-a", "infer/1", "org"),
            (42, "dev-b", "dev-c", "infer/1", "to"),
            (42, "dev-c", "dev-a", "infer/1", "from"),
            (42, "dev-b", "dev-a", "echo/1", "purpose"),
        ];
        for (org, from, to, purpose, what) in cases {
            let g = w.key.grant(org, from, to, purpose, w.now, w.now + 60);
            assert_eq!(
                check(&g, &w.trust, "dev-b", "infer/1"),
                Err(GrantError::Mismatch(what))
            );
        }
    }

    #[test]
    fn garbage_and_oversized_input_is_malformed() {
        let w = world();
        assert!(matches!(
            check(b"not cbor", &w.trust, "dev-b", "infer/1"),
            Err(GrantError::Malformed(_))
        ));
        assert_eq!(
            check(
                &vec![0u8; MAX_GRANT_BYTES + 1],
                &w.trust,
                "dev-b",
                "infer/1"
            ),
            Err(GrantError::Malformed("too big"))
        );
    }

    #[test]
    fn a_payload_with_an_unknown_field_is_refused() {
        let w = world();
        let map = Value::Map(vec![(Value::Text("admin".into()), Value::Bool(true))]);
        let mut p = Vec::new();
        ciborium::into_writer(&map, &mut p).unwrap();
        assert_eq!(
            check(&w.key.sign_payload(p), &w.trust, "dev-b", "infer/1"),
            Err(GrantError::Malformed("unknown field"))
        );
    }
}
