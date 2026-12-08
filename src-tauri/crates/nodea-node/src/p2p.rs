//! The node side of the P2P shared base on the backend stream (base §11,
//! "stream glue"): what the node says about its key, shared by the app's and
//! the headless node's connection loops.

use crate::proto::{stream_events_request, DeviceKey as DeviceKeyMsg, StreamEventsRequest};
use nodea_p2p::keystore::DeviceKey;

/// The capability that says this build has the P2P link (base §9).
pub const P2P_CAPABILITY: &str = "p2p_link_v1";

/// What a node sends first on every stream: its `DeviceIdentity` and, right
/// after it, its `DeviceKey` when it has one (base §4.2).
pub fn hello(
    device_id: &str,
    identity: crate::proto::DeviceIdentity,
    key: Option<&DeviceKey>,
) -> Vec<StreamEventsRequest> {
    let envelope = |msg| StreamEventsRequest {
        msg: Some(msg),
        user_id: String::new(),
        device_id: device_id.to_string(),
    };
    let advertises_p2p = identity.capabilities.iter().any(|c| c == P2P_CAPABILITY);
    let mut messages = vec![envelope(stream_events_request::Msg::DeviceIdentity(
        identity,
    ))];
    if let (true, Some(key)) = (advertises_p2p, key) {
        messages.push(envelope(stream_events_request::Msg::DeviceKey(
            DeviceKeyMsg {
                spki_der: key.spki_der().to_vec(),
                key_storage: key.key_storage().to_string(),
            },
        )));
    }
    messages
}
