//! TLS for the link (§5.1): a self-signed certificate made from the device key,
//! a dialer that accepts only the pinned key, and an acceptor that accepts any
//! certificate (TLS proves possession) and records its key. Both still check
//! the TLS 1.3 handshake signature as normal. No webpki chain in B1.

use crate::keystore::{sha256, DeviceKey};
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
    mismatch: Arc<AtomicBool>,
    algorithms: WebPkiSupportedAlgorithms,
}

impl PinVerifier {
    pub fn new(pin: [u8; 32]) -> (Arc<Self>, Arc<AtomicBool>) {
        let mismatch = Arc::new(AtomicBool::new(false));
        let verifier = Arc::new(Self {
            pin,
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
        if spki_sha256(end_entity)? == self.pin {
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
    let (cert, private) = certificate(key)?;
    let mut config = rustls::ServerConfig::builder_with_provider(provider())
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_client_cert_verifier(RecordVerifier::new())
        .with_single_cert(vec![cert], private)?;
    config.alpn_protocols = vec![ALPN.to_vec()];
    config.max_early_data_size = 0;
    Ok(QuicServerConfig::try_from(config)?)
}

/// A dialer's rustls config for one dial: accepts only `pin`, presents our
/// certificate, no early data (§5.1).
pub fn client_config(
    key: &DeviceKey,
    pin: [u8; 32],
) -> Result<(QuicClientConfig, Arc<AtomicBool>), Box<dyn std::error::Error>> {
    let (cert, private) = certificate(key)?;
    let (verifier, mismatch) = PinVerifier::new(pin);
    let mut config = rustls::ClientConfig::builder_with_provider(provider())
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_client_auth_cert(vec![cert], private)?;
    config.alpn_protocols = vec![ALPN.to_vec()];
    config.enable_early_data = false;
    Ok((QuicClientConfig::try_from(config)?, mismatch))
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

    #[test]
    fn configs_build() {
        let key = DeviceKey::ephemeral();
        assert!(server_config(&key).is_ok());
        assert!(client_config(&key, [0; 32]).is_ok());
    }
}
