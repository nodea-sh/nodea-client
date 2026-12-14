//! Usage receipts (P2P project 2 §8): the provider signs a `UsageReceipt` with
//! its device key and sends it as the last `infer/1` frame; the requester
//! countersigns it. Both report it to the backend, which reconciles them.
//!
//! What is signed: `DOMAIN` then the receipt's protobuf encoding with
//! `provider_sig` and `requester_sig` empty. The requester's signature also
//! covers `provider_sig`, so a countersignature can't be moved to another
//! provider signature. The backend builds the same bytes (golden fixture
//! `tests/fixtures/receipt_golden.json`).

use crate::keystore::{self, DeviceKey};
use nodea_proto::UsageReceipt;
use prost::Message;
use std::io;

pub const DOMAIN: &[u8] = b"nodea/usage-receipt/1\0";

/// The bytes the provider signs.
pub fn provider_payload(receipt: &UsageReceipt) -> Vec<u8> {
    let mut body = receipt.clone();
    body.provider_sig.clear();
    body.requester_sig.clear();
    let mut out = DOMAIN.to_vec();
    out.extend_from_slice(&body.encode_to_vec());
    out
}

/// The bytes the requester signs: the provider's payload and its signature.
pub fn requester_payload(receipt: &UsageReceipt) -> Vec<u8> {
    let mut out = provider_payload(receipt);
    out.extend_from_slice(&receipt.provider_sig);
    out
}

/// Sign as the provider (sets `provider_sig`).
pub fn sign_as_provider(receipt: &mut UsageReceipt, key: &DeviceKey) -> io::Result<()> {
    receipt.requester_sig.clear();
    receipt.provider_sig = key.sign(&provider_payload(receipt))?;
    Ok(())
}

/// Countersign as the requester (sets `requester_sig`).
pub fn countersign(receipt: &mut UsageReceipt, key: &DeviceKey) -> io::Result<()> {
    receipt.requester_sig = key.sign(&requester_payload(receipt))?;
    Ok(())
}

/// Whether the provider whose key is `spki_der` signed this receipt.
pub fn provider_signed(receipt: &UsageReceipt, spki_der: &[u8]) -> bool {
    keystore::verify(spki_der, &provider_payload(receipt), &receipt.provider_sig)
}

/// Whether the requester whose key is `spki_der` countersigned it.
pub fn requester_signed(receipt: &UsageReceipt, spki_der: &[u8]) -> bool {
    keystore::verify(
        spki_der,
        &requester_payload(receipt),
        &receipt.requester_sig,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodea_proto::Path;

    fn receipt() -> UsageReceipt {
        UsageReceipt {
            request_id: "req-1".into(),
            lease_id: "lease-1".into(),
            prompt_tokens: 12,
            completion_tokens: 34,
            duration_ms: 560,
            path: Path::DirectLan as i32,
            provider_device_id: "dev-p".into(),
            model_ref: "m-1".into(),
            ..Default::default()
        }
    }

    #[test]
    fn a_signed_and_countersigned_receipt_verifies_for_both_keys() {
        let (provider, requester) = (DeviceKey::ephemeral(), DeviceKey::ephemeral());
        let mut r = receipt();
        sign_as_provider(&mut r, &provider).unwrap();
        countersign(&mut r, &requester).unwrap();
        assert!(provider_signed(&r, provider.spki_der()));
        assert!(requester_signed(&r, requester.spki_der()));
        assert!(!provider_signed(&r, requester.spki_der()));
        assert!(!requester_signed(&r, provider.spki_der()));
    }

    #[test]
    fn changing_any_signed_field_breaks_both_signatures() {
        let (provider, requester) = (DeviceKey::ephemeral(), DeviceKey::ephemeral());
        let mut signed = receipt();
        sign_as_provider(&mut signed, &provider).unwrap();
        countersign(&mut signed, &requester).unwrap();
        let tampered: Vec<fn(&mut UsageReceipt)> = vec![
            |r| r.completion_tokens += 1,
            |r| r.prompt_tokens -= 1,
            |r| r.request_id.push('x'),
            |r| r.lease_id.push('x'),
            |r| r.provider_device_id.push('x'),
            |r| r.model_ref.push('x'),
            |r| r.path = Path::BlindRelay as i32,
            |r| r.api_key_id = Some(1),
        ];
        for change in tampered {
            let mut r = signed.clone();
            change(&mut r);
            assert!(!provider_signed(&r, provider.spki_der()));
            assert!(!requester_signed(&r, requester.spki_der()));
        }
    }

    #[test]
    fn a_countersignature_does_not_carry_over_to_another_provider_signature() {
        let (provider, requester) = (DeviceKey::ephemeral(), DeviceKey::ephemeral());
        let mut r = receipt();
        sign_as_provider(&mut r, &provider).unwrap();
        countersign(&mut r, &requester).unwrap();
        let mut resigned = r.clone();
        resigned.provider_sig = provider.sign(&provider_payload(&r)).unwrap(); // ECDSA: new bytes
        assert!(provider_signed(&resigned, provider.spki_der()));
        assert!(!requester_signed(&resigned, requester.spki_der()));
    }

    /// What the backend signs and expects (tests/fixtures/receipt_golden.json,
    /// made by nodea's backend/tests/fixtures/make_receipt_golden.py).
    mod golden {
        use super::*;

        fn field(name: &str) -> Vec<u8> {
            let v: serde_json::Value =
                serde_json::from_str(include_str!("../tests/fixtures/receipt_golden.json"))
                    .unwrap();
            hex::decode(v[name].as_str().unwrap()).unwrap()
        }

        #[test]
        fn the_backend_receipt_payloads_are_built_byte_for_byte() {
            let r = UsageReceipt::decode(field("receipt").as_slice()).unwrap();
            assert_eq!(provider_payload(&r), field("provider_payload"));
            assert_eq!(requester_payload(&r), field("requester_payload"));
        }

        #[test]
        fn the_backend_signatures_verify_here() {
            let r = UsageReceipt::decode(field("receipt").as_slice()).unwrap();
            assert!(provider_signed(&r, &field("provider_spki_der")));
            assert!(requester_signed(&r, &field("requester_spki_der")));
            assert!(!provider_signed(&r, &field("requester_spki_der")));
        }
    }

    #[test]
    fn garbage_keys_and_signatures_never_verify() {
        let r = receipt();
        assert!(!provider_signed(&r, b"not a key"));
        assert!(!keystore::verify(
            DeviceKey::ephemeral().spki_der(),
            b"m",
            b"not a signature"
        ));
    }
}
