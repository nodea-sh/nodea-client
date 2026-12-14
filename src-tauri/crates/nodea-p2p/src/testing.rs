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

// --------------------------------------------------------------------------
// A blind relay (P2P project 2 §7) for tests here and in nodea-node.
// --------------------------------------------------------------------------

use crate::traversal::{SessionId, DATA, REGISTER, REGISTERED, RELAY_MARK};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, UdpSocket};
use tokio::sync::mpsc;

/// How [`TestRelay`] treats what it forwards.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RelayMode {
    Forward,
    /// Flips a byte of every packet it forwards (T15).
    Tamper,
}

enum To {
    Udp(SocketAddr),
    Tcp(mpsc::UnboundedSender<Vec<u8>>),
}

/// A session's registered addresses, by transport and address.
type Registered = Vec<(String, To)>;

/// A blind relay with the backend's frames (services/traversal.py); its
/// "token" is the session id, and it records every payload it forwards.
#[derive(Clone)]
pub struct TestRelay {
    mode: RelayMode,
    sessions: Arc<Mutex<HashMap<SessionId, Registered>>>,
    /// Every payload it forwarded, end to end.
    pub seen: Arc<Mutex<Vec<u8>>>,
    /// Every token it was sent in a REGISTER.
    pub registers: Arc<Mutex<Vec<Vec<u8>>>>,
}

impl TestRelay {
    pub fn new(mode: RelayMode) -> Self {
        Self {
            mode,
            sessions: Arc::default(),
            seen: Arc::default(),
            registers: Arc::default(),
        }
    }

    /// Handle a frame from `key`; returns the reply, if any.
    fn handle(
        &self,
        frame: &[u8],
        key: String,
        to: To,
        udp: Option<&UdpSocket>,
    ) -> Option<Vec<u8>> {
        if frame.len() < 18 || frame[0] != RELAY_MARK {
            return None;
        }
        let session: SessionId = frame[2..18].try_into().unwrap();
        let mut sessions = self.sessions.lock().unwrap();
        match frame[1] {
            REGISTER => {
                self.registers.lock().unwrap().push(frame[2..].to_vec());
                let peers = sessions.entry(session).or_default();
                peers.retain(|(k, _)| *k != key);
                peers.push((key, to));
                let mut reply = vec![RELAY_MARK, REGISTERED];
                reply.extend_from_slice(&session);
                Some(reply)
            }
            DATA => {
                let mut out = frame.to_vec();
                self.seen.lock().unwrap().extend_from_slice(&out[18..]);
                if self.mode == RelayMode::Tamper && out.len() > 40 {
                    let at = out.len() - 20;
                    out[at] ^= 0xFF;
                }
                for (k, dest) in sessions.get(&session).into_iter().flatten() {
                    if *k == key {
                        continue;
                    }
                    match dest {
                        To::Udp(addr) => {
                            let _ = udp.map(|s| s.try_send_to(&out, *addr));
                        }
                        To::Tcp(tx) => {
                            let _ = tx.send(out.clone());
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Serve on a new UDP port.
    pub async fn udp(&self) -> SocketAddr {
        let socket = Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap());
        let addr = socket.local_addr().unwrap();
        let me = self.clone();
        tokio::spawn(async move {
            let mut buf = vec![0u8; 2048];
            while let Ok((n, from)) = socket.recv_from(&mut buf).await {
                if let Some(reply) = me.handle(
                    &buf[..n],
                    format!("udp {from}"),
                    To::Udp(from),
                    Some(&socket),
                ) {
                    let _ = socket.send_to(&reply, from).await;
                }
            }
        });
        addr
    }

    /// Serve on a new TCP port, frames length-prefixed.
    pub async fn tcp(&self) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let me = self.clone();
        tokio::spawn(async move {
            while let Ok((stream, from)) = listener.accept().await {
                let me = me.clone();
                tokio::spawn(async move {
                    let (mut r, mut w) = stream.into_split();
                    let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
                    tokio::spawn(async move {
                        while let Some(f) = rx.recv().await {
                            let mut out = (f.len() as u16).to_be_bytes().to_vec();
                            out.extend_from_slice(&f);
                            if w.write_all(&out).await.is_err() {
                                return;
                            }
                        }
                    });
                    loop {
                        let mut len = [0u8; 2];
                        if r.read_exact(&mut len).await.is_err() {
                            return;
                        }
                        let mut frame = vec![0u8; u16::from_be_bytes(len) as usize];
                        if r.read_exact(&mut frame).await.is_err() {
                            return;
                        }
                        if let Some(reply) =
                            me.handle(&frame, format!("tcp {from}"), To::Tcp(tx.clone()), None)
                        {
                            let _ = tx.send(reply);
                        }
                    }
                });
            }
        });
        addr
    }
}

/// A STUN reflector (RFC 8489 Binding only, IPv4) on a new UDP port: it
/// answers each Binding Request with the address it came from.
pub async fn test_reflector() -> SocketAddr {
    let reflector = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let at = reflector.local_addr().unwrap();
    tokio::spawn(async move {
        let mut buf = [0u8; 512];
        while let Ok((n, from)) = reflector.recv_from(&mut buf).await {
            let SocketAddr::V4(v4) = from else { continue };
            if n < 20 {
                continue;
            }
            let mut out = vec![0x01, 0x01, 0x00, 0x0C, 0x21, 0x12, 0xA4, 0x42];
            out.extend_from_slice(&buf[8..20]);
            out.extend_from_slice(&[0x00, 0x20, 0x00, 0x08, 0x00, 0x01]);
            out.extend_from_slice(&(v4.port() ^ 0x2112).to_be_bytes());
            let cookie = [0x21, 0x12, 0xA4, 0x42];
            for (i, o) in v4.ip().octets().iter().enumerate() {
                out.push(o ^ cookie[i]);
            }
            let _ = reflector.send_to(&out, from).await;
        }
    });
    at
}

/// How a `test_natpmp_router` answers (P2P project 2 §7, N26).
#[derive(Debug, Clone, Copy)]
pub enum NatPmpRouter {
    /// Gives its public address and maps every request to `public_port`.
    Grants {
        public: std::net::Ipv4Addr,
        public_port: u16,
    },
    /// Gives its address, refuses the mapping (result 2, not authorized).
    Refuses { public: std::net::Ipv4Addr },
    /// Never answers, as a router without NAT-PMP.
    Silent,
}

/// A NAT-PMP server (RFC 6886) on a new loopback UDP port.
pub async fn test_natpmp_router(behaviour: NatPmpRouter) -> SocketAddr {
    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let at = socket.local_addr().unwrap();
    tokio::spawn(async move {
        let mut buf = [0u8; 64];
        while let Ok((n, from)) = socket.recv_from(&mut buf).await {
            let public = match behaviour {
                NatPmpRouter::Silent => continue,
                NatPmpRouter::Grants { public, .. } | NatPmpRouter::Refuses { public } => public,
            };
            let reply = match &buf[..n] {
                [0, 0] => {
                    let mut r = vec![0, 128, 0, 0, 0, 0, 0, 9];
                    r.extend_from_slice(&public.octets());
                    r
                }
                [0, 1, _, _, internal_hi, internal_lo, _, _, lifetime @ ..]
                    if lifetime.len() == 4 =>
                {
                    let (result, port, lifetime) = match behaviour {
                        NatPmpRouter::Grants { public_port, .. } => (0u16, public_port, lifetime),
                        _ => (2, 0, &[0u8; 4][..]),
                    };
                    let mut r = vec![0, 129];
                    r.extend_from_slice(&result.to_be_bytes());
                    r.extend_from_slice(&[0, 0, 0, 9, *internal_hi, *internal_lo]);
                    r.extend_from_slice(&port.to_be_bytes());
                    r.extend_from_slice(lifetime);
                    r
                }
                _ => continue,
            };
            let _ = socket.send_to(&reply, from).await;
        }
    });
    at
}
