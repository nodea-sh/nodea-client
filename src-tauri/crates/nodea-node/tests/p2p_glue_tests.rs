//! The node's P2P glue on the backend stream (p2p shared base §4.2, §11).

use nodea_node::p2p::{hello, CERT_CAPABILITY, P2P_CAPABILITY};
use nodea_node::proto::{stream_events_request::Msg, DeviceIdentity};
use nodea_p2p::keystore::{sha256, DeviceKey};

fn identity(capabilities: &[&str]) -> DeviceIdentity {
    DeviceIdentity {
        device_id: "dev-1".into(),
        capabilities: capabilities.iter().map(|c| c.to_string()).collect(),
        ..Default::default()
    }
}

#[test]
fn device_key_follows_identity() {
    let key = DeviceKey::ephemeral();
    let messages = hello("dev-1", identity(&[P2P_CAPABILITY]), Some(&key));

    assert_eq!(messages.len(), 2);
    assert!(matches!(messages[0].msg, Some(Msg::DeviceIdentity(_))));
    let Some(Msg::DeviceKey(sent)) = &messages[1].msg else {
        panic!("second message is not DeviceKey: {:?}", messages[1].msg);
    };
    assert_eq!(sha256(&sent.spki_der), key.spki_sha256());
    assert_eq!(sent.key_storage, "ephemeral");
    assert!(messages.iter().all(|m| m.device_id == "dev-1"));
}

#[test]
fn no_device_key_without_the_capability() {
    let key = DeviceKey::ephemeral();
    let messages = hello("dev-1", identity(&["layer_split_v1"]), Some(&key));
    assert_eq!(messages.len(), 1);
}

#[test]
fn no_device_key_without_a_key() {
    let messages = hello("dev-1", identity(&[P2P_CAPABILITY]), None);
    assert_eq!(messages.len(), 1);
}

#[test]
fn this_build_advertises_p2p_cert_v1() {
    assert!(nodea_node::node_capabilities()
        .iter()
        .any(|c| c == CERT_CAPABILITY));
}

#[test]
fn this_build_advertises_p2p_link_v1() {
    assert!(nodea_node::node_capabilities()
        .iter()
        .any(|c| c == P2P_CAPABILITY));
}
