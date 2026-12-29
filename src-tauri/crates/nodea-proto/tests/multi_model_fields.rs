//! The multi-model protocol fields (R1) are in the bindings, and a message from
//! an old peer, which never sets them, decodes to today's meaning.

use nodea_proto::{ChatCompletionRequest, ChatMessage, DeviceIdentity, LoadedModel, UnloadModel};
use prost::Message;

#[test]
fn an_old_unload_model_names_no_model() {
    let unload = UnloadModel::decode(&[][..]).unwrap();
    assert_eq!(unload.model_key, None);

    let keyed = UnloadModel {
        model_key: Some("smoke".into()),
    };
    let decoded = UnloadModel::decode(keyed.encode_to_vec().as_slice()).unwrap();
    assert_eq!(decoded.model_key.as_deref(), Some("smoke"));
}

#[test]
fn an_old_chat_request_names_no_model() {
    let old = ChatCompletionRequest {
        messages: vec![ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            ..Default::default()
        }],
        max_tokens: Some(8),
        ..Default::default()
    };
    let decoded = ChatCompletionRequest::decode(old.encode_to_vec().as_slice()).unwrap();
    assert_eq!(decoded.model_key, None);
    assert_eq!(decoded.messages[0].content, "hi");
}

#[test]
fn device_identity_carries_its_residents() {
    let old = DeviceIdentity {
        device_id: "d1".into(),
        loaded_model_ref: Some("smoke".into()),
        ..Default::default()
    };
    let decoded = DeviceIdentity::decode(old.encode_to_vec().as_slice()).unwrap();
    assert!(decoded.loaded_models.is_empty());

    let new = DeviceIdentity {
        loaded_models: vec![LoadedModel {
            model_key: "smoke".into(),
            model_ref: "org/smoke".into(),
            n_ctx: 8192,
            kind: "chat".into(),
            memory_mb: 700,
            kv_cache: Some("q8_0".into()),
            lanes: Some(4),
        }],
        ..old
    };
    let decoded = DeviceIdentity::decode(new.encode_to_vec().as_slice()).unwrap();
    assert_eq!(decoded.loaded_models.len(), 1);
    assert_eq!(decoded.loaded_models[0].memory_mb, 700);
}
