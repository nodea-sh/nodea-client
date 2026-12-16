//! TLS for the link (§5.1): a self-signed certificate made from the device key,
//! a dialer that accepts only the pinned key, and an acceptor that accepts any
//! certificate (TLS proves possession) and records its key. Both still check
//! the TLS 1.3 handshake signature as normal. No webpki chain in B1.
//!
//! B3 (appendix A): once the device holds a CA certificate it presents that
//! instead (same key, so pins still match), and a dialer whose pin does not
//! match still accepts the peer on verifier path 2: a certificate that
//! chains to a trusted root, names the same org and the device dialed.
//! Revocation is checked by `PeerLinks` on the established connection.

use crate::keystore::{sha256, DeviceKey};
use crate::pki::Trust;
use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{CryptoProvider, WebPkiSupportedAlgorithms};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::{CertificateError, DigitallySignedStruct, DistinguishedName, Error, SignatureScheme};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const ALPN: &[u8] = b"nodea-p2p/1";
/// Every certificate names this; only its key matters.
pub const SERVER_NAME: &str = "nodea-p2p";

pub fn provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// A certificate for `key`, regenerated on every start (§5.1).
pub fn certificate(
    key: &DeviceKey,
) -> Result<(CertificateDer<'static>, PrivateKeyDer<'static>), rcgen::Error> {
    let pkcs8 = PrivatePkcs8KeyDer::from(key.pkcs8_der().to_vec());
    let pair =
        rcgen::KeyPair::from_pkcs8_der_and_sign_algo(&pkcs8, &rcgen::PKCS_ECDSA_P256_SHA256)?;
    let cert = rcgen::CertificateParams::new(vec![SERVER_NAME.to_string()])?.self_signed(&pair)?;
    Ok((cert.der().clone(), PrivateKeyDer::Pkcs8(pkcs8)))
}

/// SHA-256 of the certificate's SubjectPublicKeyInfo: what peers pin.
pub fn spki_sha256(cert: &CertificateDer<'_>) -> Result<[u8; 32], Error> {
    let ee = webpki::EndEntityCert::try_from(cert)
        .map_err(|_| Error::InvalidCertificate(CertificateError::BadEncoding))?;
    Ok(sha256(ee.subject_public_key_info().as_ref()))
}

fn algorithms() -> WebPkiSupportedAlgorithms {
    rustls::crypto::ring::default_provider().signature_verification_algorithms
}

/// Dialer side: the peer's key must be the pin for this dial. Records a
/// mismatch so the dial can report `pin_mismatch` rather than a generic
/// handshake failure.
#[derive(Debug)]
pub struct PinVerifier {
    pin: [u8; 32],
    fallback: Option<Fallback>,
    mismatch: Arc<AtomicBool>,
    algorithms: WebPkiSupportedAlgorithms,
}

/// Verifier path 2 for a dial (B3): the device dialed, checked against the
/// trust store when its key is not the pin.
#[derive(Clone, Debug)]
pub struct Fallback {
    pub trust: Arc<Trust>,
    pub device_id: String,
}

impl Fallback {
    fn accepts(&self, cert: &CertificateDer<'_>) -> bool {
        self.trust
            .verify_peer(cert)
            .is_ok_and(|peer| peer.device_id == self.device_id)
    }
}

impl PinVerifier {
    pub fn new(pin: [u8; 32]) -> (Arc<Self>, Arc<AtomicBool>) {
        Self::with_fallback(pin, None)
    }

    pub fn with_fallback(
        pin: [u8; 32],
        fallback: Option<Fallback>,
    ) -> (Arc<Self>, Arc<AtomicBool>) {
        let mismatch = Arc::new(AtomicBool::new(false));
        let verifier = Arc::new(Self {
            pin,
            fallback,
            mismatch: mismatch.clone(),
            algorithms: algorithms(),
        });
        (verifier, mismatch)
    }
}

impl ServerCertVerifier for PinVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, Error> {
        if spki_sha256(end_entity)? == self.pin
            || self
                .fallback
                .as_ref()
                .is_some_and(|f| f.accepts(end_entity))
        {
            Ok(ServerCertVerified::assertion())
        } else {
            self.mismatch.store(true, Ordering::SeqCst);
            Err(Error::InvalidCertificate(
                CertificateError::ApplicationVerificationFailure,
            ))
        }
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        // QUIC is TLS 1.3 only.
        Err(Error::PeerIncompatible(
            rustls::PeerIncompatible::Tls12NotOffered,
        ))
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algorithms.supported_schemes()
    }
}

/// Acceptor side: any certificate passes; its key is read from the
/// connection afterwards and every stream is authorised against it (§5.3).
#[derive(Debug)]
pub struct RecordVerifier {
    algorithms: WebPkiSupportedAlgorithms,
}

impl RecordVerifier {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            algorithms: algorithms(),
        })
    }
}

impl ClientCertVerifier for RecordVerifier {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _now: UnixTime,
    ) -> Result<ClientCertVerified, Error> {
        // Only that it parses: the key is what is authorised, later.
        spki_sha256(end_entity)?;
        Ok(ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        Err(Error::PeerIncompatible(
            rustls::PeerIncompatible::Tls12NotOffered,
        ))
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algorithms.supported_schemes()
    }
}

/// The acceptor's rustls config: client certificates required and recorded,
/// no early data (§5.1).
pub fn server_config(key: &DeviceKey) -> Result<QuicServerConfig, Box<dyn std::error::Error>> {
    Ok(QuicServerConfig::try_from(server_tls(key)?)?)
}

/// [`server_config`], presenting `presented` (our CA certificate, B3)
/// instead of a self-signed one when given.
pub fn server_config_with(
    key: &DeviceKey,
    presented: Option<&CertificateDer<'static>>,
) -> Result<QuicServerConfig, Box<dyn std::error::Error>> {
    Ok(QuicServerConfig::try_from(server_tls_with(
        key, presented,
    )?)?)
}

/// The certificate to present for `key`: `presented` when given, else a
/// fresh self-signed one.
fn identity(
    key: &DeviceKey,
    presented: Option<&CertificateDer<'static>>,
) -> Result<(CertificateDer<'static>, PrivateKeyDer<'static>), rcgen::Error> {
    match presented {
        Some(cert) => Ok((
            cert.clone(),
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key.pkcs8_der().to_vec())),
        )),
        None => certificate(key),
    }
}

fn server_tls(key: &DeviceKey) -> Result<rustls::ServerConfig, Box<dyn std::error::Error>> {
    server_tls_with(key, None)
}

fn server_tls_with(
    key: &DeviceKey,
    presented: Option<&CertificateDer<'static>>,
) -> Result<rustls::ServerConfig, Box<dyn std::error::Error>> {
    let (cert, private) = identity(key, presented)?;
    let mut config = rustls::ServerConfig::builder_with_provider(provider())
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_client_cert_verifier(RecordVerifier::new())
        .with_single_cert(vec![cert], private)?;
    config.alpn_protocols = vec![ALPN.to_vec()];
    config.max_early_data_size = 0;
    Ok(config)
}

/// A dialer's rustls config for one dial: accepts only `pin`, presents our
/// certificate, no early data (§5.1).
pub fn client_config(
    key: &DeviceKey,
    pin: [u8; 32],
) -> Result<(QuicClientConfig, Arc<AtomicBool>), Box<dyn std::error::Error>> {
    let (config, mismatch) = client_tls(key, pin)?;
    Ok((QuicClientConfig::try_from(config)?, mismatch))
}

/// [`client_config`] for B3: presents `presented` when given and accepts a
/// peer on path 2 through `fallback` when its key is not `pin`.
pub fn client_config_with(
    key: &DeviceKey,
    pin: [u8; 32],
    presented: Option<&CertificateDer<'static>>,
    fallback: Option<Fallback>,
) -> Result<(QuicClientConfig, Arc<AtomicBool>), Box<dyn std::error::Error>> {
    let (config, mismatch) = client_tls_with(key, pin, presented, fallback)?;
    Ok((QuicClientConfig::try_from(config)?, mismatch))
}

type ClientTls = (rustls::ClientConfig, Arc<AtomicBool>);

fn client_tls(key: &DeviceKey, pin: [u8; 32]) -> Result<ClientTls, Box<dyn std::error::Error>> {
    client_tls_with(key, pin, None, None)
}

fn client_tls_with(
    key: &DeviceKey,
    pin: [u8; 32],
    presented: Option<&CertificateDer<'static>>,
    fallback: Option<Fallback>,
) -> Result<ClientTls, Box<dyn std::error::Error>> {
    let (cert, private) = identity(key, presented)?;
    let (verifier, mismatch) = PinVerifier::with_fallback(pin, fallback);
    let mut config = rustls::ClientConfig::builder_with_provider(provider())
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_client_auth_cert(vec![cert], private)?;
    config.alpn_protocols = vec![ALPN.to_vec()];
    config.enable_early_data = false;
    Ok((config, mismatch))
}

/// The peer's certificate on an established connection.
pub fn peer_certificate(conn: &quinn::Connection) -> Option<CertificateDer<'static>> {
    let identity = conn.peer_identity()?;
    let certs = identity.downcast::<Vec<CertificateDer<'static>>>().ok()?;
    certs.first().cloned()
}

/// The peer's key hash on an established connection.
pub fn peer_spki_sha256(conn: &quinn::Connection) -> Option<[u8; 32]> {
    let identity = conn.peer_identity()?;
    let certs = identity.downcast::<Vec<CertificateDer<'static>>>().ok()?;
    spki_sha256(certs.first()?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_certificate_carries_the_device_key() {
        let key = DeviceKey::ephemeral();
        let (cert, _) = certificate(&key).unwrap();
        assert_eq!(spki_sha256(&cert).unwrap(), key.spki_sha256());
    }

    #[test]
    fn pin_verifier_accepts_the_pinned_key_only() {
        let right = DeviceKey::ephemeral();
        let wrong = DeviceKey::ephemeral();
        let name = ServerName::try_from(SERVER_NAME).unwrap();
        let (verifier, mismatch) = PinVerifier::new(right.spki_sha256());

        let (cert, _) = certificate(&right).unwrap();
        assert!(verifier
            .verify_server_cert(&cert, &[], &name, &[], UnixTime::now())
            .is_ok());
        assert!(!mismatch.load(Ordering::SeqCst));

        let (cert, _) = certificate(&wrong).unwrap();
        assert!(verifier
            .verify_server_cert(&cert, &[], &name, &[], UnixTime::now())
            .is_err());
        assert!(mismatch.load(Ordering::SeqCst));
    }

    #[test]
    fn record_verifier_accepts_any_well_formed_certificate() {
        let (cert, _) = certificate(&DeviceKey::ephemeral()).unwrap();
        let verifier = RecordVerifier::new();
        assert!(verifier
            .verify_client_cert(&cert, &[], UnixTime::now())
            .is_ok());
        assert!(verifier
            .verify_client_cert(
                &CertificateDer::from(vec![0x30, 0x00]),
                &[],
                UnixTime::now()
            )
            .is_err());
        assert!(verifier.client_auth_mandatory());
    }

    /// A TLS handshake in memory (no QUIC): the negotiated ALPN and version,
    /// or the first error.
    fn handshake(
        client: rustls::ClientConfig,
        server: rustls::ServerConfig,
    ) -> Result<(Option<Vec<u8>>, rustls::ProtocolVersion), rustls::Error> {
        let name = ServerName::try_from(SERVER_NAME).unwrap();
        let mut c = rustls::ClientConnection::new(Arc::new(client), name)?;
        let mut s = rustls::ServerConnection::new(Arc::new(server))?;
        for _ in 0..20 {
            let mut buf = Vec::new();
            while c.wants_write() {
                c.write_tls(&mut buf).unwrap();
            }
            s.read_tls(&mut buf.as_slice()).unwrap();
            let server_result = s.process_new_packets();
            let mut back = Vec::new();
            while s.wants_write() {
                s.write_tls(&mut back).unwrap();
            }
            server_result?;
            c.read_tls(&mut back.as_slice()).unwrap();
            c.process_new_packets()?;
            if !c.is_handshaking() && !s.is_handshaking() {
                return Ok((
                    s.alpn_protocol().map(<[u8]>::to_vec),
                    s.protocol_version().unwrap(),
                ));
            }
        }
        panic!("handshake did not finish");
    }

    #[test]
    fn the_link_negotiates_tls13_and_its_alpn() {
        let server = DeviceKey::ephemeral();
        let (client, _) = client_tls(&DeviceKey::ephemeral(), server.spki_sha256()).unwrap();
        let (alpn, version) = handshake(client, server_tls(&server).unwrap()).unwrap();
        assert_eq!(alpn.as_deref(), Some(&b"nodea-p2p/1"[..]));
        assert_eq!(version, rustls::ProtocolVersion::TLSv1_3);
    }

    #[test]
    fn another_alpn_is_refused() {
        let server = DeviceKey::ephemeral();
        let (mut client, _) = client_tls(&DeviceKey::ephemeral(), server.spki_sha256()).unwrap();
        client.alpn_protocols = vec![b"h3".to_vec()];
        let err = handshake(client, server_tls(&server).unwrap()).unwrap_err();
        assert_eq!(err, rustls::Error::NoApplicationProtocol);
    }

    #[test]
    fn a_tls12_client_is_refused() {
        let server = DeviceKey::ephemeral();
        let (cert, private) = certificate(&DeviceKey::ephemeral()).unwrap();
        let (verifier, _) = PinVerifier::new(server.spki_sha256());
        let mut client = rustls::ClientConfig::builder_with_provider(provider())
            .with_protocol_versions(&[&rustls::version::TLS12])
            .unwrap()
            .dangerous()
            .with_custom_certificate_verifier(verifier)
            .with_client_auth_cert(vec![cert], private)
            .unwrap();
        client.alpn_protocols = vec![ALPN.to_vec()];
        let err = handshake(client, server_tls(&server).unwrap()).unwrap_err();
        assert!(matches!(err, rustls::Error::PeerIncompatible(_)), "{err:?}");
    }

    #[test]
    fn neither_side_offers_early_data() {
        let key = DeviceKey::ephemeral();
        assert_eq!(server_tls(&key).unwrap().max_early_data_size, 0);
        assert!(!client_tls(&key, [0; 32]).unwrap().0.enable_early_data);
    }

    mod b3 {
        use super::*;
        use crate::pki::{Clock, Trust};
        use crate::testing::TestCa;
        use std::time::{Duration, SystemTime};

        fn trust(ca: &TestCa, key: &DeviceKey) -> Arc<Trust> {
            let cert = ca.issue(
                key,
                "dev-a",
                7,
                SystemTime::now() - Duration::from_secs(60),
                24,
            );
            Arc::new(
                Trust::new(
                    "dev-a",
                    key,
                    cert,
                    vec![ca.root_der.clone()],
                    vec![],
                    Clock::System,
                )
                .unwrap(),
            )
        }

        fn issued(ca: &TestCa, key: &DeviceKey, device: &str, org: i64) -> CertificateDer<'static> {
            CertificateDer::from(ca.issue(
                key,
                device,
                org,
                SystemTime::now() - Duration::from_secs(60),
                24,
            ))
        }

        #[test]
        fn a_stale_pin_still_accepts_the_certified_device_dialed() {
            let ca = TestCa::new();
            let me = DeviceKey::ephemeral();
            let peer = DeviceKey::ephemeral();
            let name = ServerName::try_from(SERVER_NAME).unwrap();
            let fallback = Fallback {
                trust: trust(&ca, &me),
                device_id: "dev-b".into(),
            };
            let (verifier, mismatch) = PinVerifier::with_fallback([9; 32], Some(fallback));
            let cert = issued(&ca, &peer, "dev-b", 7);
            assert!(verifier
                .verify_server_cert(&cert, &[], &name, &[], UnixTime::now())
                .is_ok());
            assert!(!mismatch.load(Ordering::SeqCst));
        }

        #[test]
        fn the_fallback_refuses_another_device_org_or_ca() {
            let ca = TestCa::new();
            let rogue = TestCa::new();
            let me = DeviceKey::ephemeral();
            let peer = DeviceKey::ephemeral();
            let name = ServerName::try_from(SERVER_NAME).unwrap();
            let fallback = Fallback {
                trust: trust(&ca, &me),
                device_id: "dev-b".into(),
            };
            for cert in [
                issued(&ca, &peer, "dev-c", 7),
                issued(&ca, &peer, "dev-b", 8),
                issued(&rogue, &peer, "dev-b", 7),
                certificate(&peer).unwrap().0,
            ] {
                let (verifier, mismatch) =
                    PinVerifier::with_fallback([9; 32], Some(fallback.clone()));
                assert!(verifier
                    .verify_server_cert(&cert, &[], &name, &[], UnixTime::now())
                    .is_err());
                assert!(mismatch.load(Ordering::SeqCst));
            }
        }

        #[test]
        fn a_certified_server_still_matches_its_pin() {
            let ca = TestCa::new();
            let server = DeviceKey::ephemeral();
            let cert = issued(&ca, &server, "dev-b", 7);
            let (client, _) = client_tls(&DeviceKey::ephemeral(), server.spki_sha256()).unwrap();
            assert!(handshake(client, server_tls_with(&server, Some(&cert)).unwrap()).is_ok());
        }
    }

    #[test]
    fn configs_build() {
        let key = DeviceKey::ephemeral();
        assert!(server_config(&key).is_ok());
        assert!(client_config(&key, [0; 32]).is_ok());
    }
}
