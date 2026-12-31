//! What the backend just asked this node to do.
//!
//! `grpc_client::handle_server_message` used to decide this inline, tangled up
//! with spawning tasks, taking the model-manager lock and emitting Tauri
//! events, so the decision itself could not be tested without a running desktop
//! app. Pulling it out leaves a pure function over the wire types, which
//! `tests/grpc_roundtrip_tests.rs` drives across a real tonic connection.
//!
//! Keeping this honest matters more than it looks: every field the backend
//! adds arrives here first, and a `StreamEventsResponse` variant this does not
//! recognise is silently ignored by the node.

use crate::model_manager::{ChatTurn, GenerationOptions};
use crate::openai_request::{chat_turns, generation_options};
use crate::proto::{
    stream_events_response, DeviceCert, DiscoveryKey, EmbeddingRequest, LeaseWithdraw, LoadShard,
    LocalChatEvent, LocalEmbeddingEvent, LocalModels, OrgPolicy, P2pTestCommand, PeerCandidates,
    PeerRevocations, PoolLinks, PoolPlacement, PoolRole, ProbeRequest, PunchRequest, RelaySession,
    RouteLease, StageForward, StageTransport, StreamEventsResponse,
};

/// A backend instruction, with the request id it applies to.
#[derive(Clone, Debug, PartialEq)]
pub enum ServerAction {
    /// Generate a completion. The OpenAI fields are already mapped.
    Generate {
        request_id: String,
        turns: Vec<ChatTurn>,
        options: Box<GenerationOptions>,
        /// The resident model to serve it with (R1.4); None from a backend
        /// that names none: the node's only chat model.
        model_key: Option<String>,
    },
    /// Load (or confirm already loaded) a model.
    LoadModel {
        model_name: String,
        model_ref: String,
        /// The registry key to report back. Sent by the backend because it
        /// cannot be derived from the filename; see LoadModel in the proto.
        model_key: String,
        /// Add the model next to the residents. False (or unset, from an old
        /// backend): replace everything the node holds.
        keep_others: bool,
        /// The commit to download from and the file's sha256, when the
        /// backend knows them. None: the main branch, checked against the
        /// sha256 the server reports.
        revision: Option<String>,
        file_sha256: Option<String>,
    },
    /// Run this node's stage of a pooled request (spec §8.4): the same
    /// request a whole-model node gets, plus where this node sits in the pool.
    Stage {
        request_id: String,
        placement: PoolPlacement,
        turns: Vec<ChatTurn>,
        options: Box<GenerationOptions>,
        /// `stage_transport = DIRECT` (P2P project 1 §4.3): stage traffic goes
        /// member to member on `pool_stage/1`, not through the backend.
        direct: bool,
    },
    /// Download (or cut locally) and load a layer range of a model.
    LoadShard(Box<LoadShard>),
    /// One input for a running stage, for its inbox.
    StageForward(Box<StageForward>),
    /// The pooled request is over; drop its stage session.
    EndStage { request_id: String },
    /// Embed the inputs with the resident embedding model `model_key`, and
    /// answer one EmbeddingResult with this request id.
    Embed {
        request_id: String,
        request: EmbeddingRequest,
    },
    /// Stop generating for this request; its client went away.
    Cancel { request_id: String },
    /// Free the model under `model_key`, or with None every model, and stay
    /// connected (R1.3).
    Unload { model_key: Option<String> },
    /// A message for the P2P shared base (base §9), for `p2p::P2pRuntime`.
    P2p(P2pMessage),
    /// A message with no `msg` set. Logged, never fatal: a node that dropped
    /// its connection over an unrecognised message would be trivially
    /// bricked by a backend deploy.
    Malformed { request_id: String },
}

/// Classify one message from the backend.
pub fn classify(message: StreamEventsResponse) -> ServerAction {
    let request_id = message.request_id.clone();

    match message.msg {
        Some(stream_events_response::Msg::ChatCompletionRequest(chat_request))
            if pool_role(&chat_request.placement).is_some() =>
        {
            ServerAction::Stage {
                request_id,
                turns: chat_turns(&chat_request),
                options: Box::new(generation_options(&chat_request)),
                direct: chat_request.stage_transport == Some(StageTransport::Direct as i32),
                placement: chat_request.placement.unwrap(),
            }
        }
        Some(stream_events_response::Msg::ChatCompletionRequest(chat_request)) => {
            ServerAction::Generate {
                request_id,
                turns: chat_turns(&chat_request),
                options: Box::new(generation_options(&chat_request)),
                model_key: chat_request.model_key,
            }
        }
        Some(stream_events_response::Msg::LoadModel(load_model)) => ServerAction::LoadModel {
            model_name: load_model.model_name,
            model_ref: load_model.model_ref,
            model_key: load_model.model_key,
            keep_others: load_model.keep_others.unwrap_or(false),
            revision: load_model.revision.filter(|r| !r.is_empty()),
            file_sha256: load_model.file_sha256.filter(|s| !s.is_empty()),
        },
        Some(stream_events_response::Msg::EmbeddingRequest(request)) => ServerAction::Embed {
            request_id,
            request,
        },
        Some(stream_events_response::Msg::CancelGeneration(_)) => {
            ServerAction::Cancel { request_id }
        }
        Some(stream_events_response::Msg::UnloadModel(unload)) => ServerAction::Unload {
            model_key: unload.model_key,
        },
        Some(stream_events_response::Msg::LoadShard(load_shard)) => {
            ServerAction::LoadShard(Box::new(load_shard))
        }
        Some(stream_events_response::Msg::StageForward(mut forward)) => {
            if forward.request_id.is_empty() {
                forward.request_id = request_id;
            }
            ServerAction::StageForward(Box::new(forward))
        }
        Some(stream_events_response::Msg::EndStage(end_stage)) => ServerAction::EndStage {
            request_id: if end_stage.request_id.is_empty() {
                request_id
            } else {
                end_stage.request_id
            },
        },
        Some(stream_events_response::Msg::DiscoveryKey(key)) => {
            ServerAction::P2p(P2pMessage::DiscoveryKey(key))
        }
        Some(stream_events_response::Msg::PeerCandidates(candidates)) => {
            ServerAction::P2p(P2pMessage::PeerCandidates(candidates))
        }
        Some(stream_events_response::Msg::ProbeRequest(probe)) => {
            ServerAction::P2p(P2pMessage::ProbeRequest(probe))
        }
        Some(stream_events_response::Msg::PoolLinks(links)) => {
            ServerAction::P2p(P2pMessage::PoolLinks(links))
        }
        Some(stream_events_response::Msg::DeviceCert(cert)) => {
            ServerAction::P2p(P2pMessage::DeviceCert(cert))
        }
        Some(stream_events_response::Msg::PeerRevocations(revocations)) => {
            ServerAction::P2p(P2pMessage::PeerRevocations(revocations))
        }
        Some(stream_events_response::Msg::RouteLease(lease)) => {
            ServerAction::P2p(P2pMessage::RouteLease(lease))
        }
        Some(stream_events_response::Msg::LeaseWithdraw(withdraw)) => {
            ServerAction::P2p(P2pMessage::LeaseWithdraw(withdraw))
        }
        Some(stream_events_response::Msg::LocalChatEvent(event)) => {
            ServerAction::P2p(P2pMessage::LocalChatEvent(event))
        }
        Some(stream_events_response::Msg::LocalEmbeddingEvent(event)) => {
            ServerAction::P2p(P2pMessage::LocalEmbeddingEvent(event))
        }
        Some(stream_events_response::Msg::LocalModels(models)) => {
            ServerAction::P2p(P2pMessage::LocalModels(models))
        }
        Some(stream_events_response::Msg::OrgPolicy(policy)) => {
            ServerAction::P2p(P2pMessage::OrgPolicy(policy))
        }
        Some(stream_events_response::Msg::PunchRequest(punch)) => {
            ServerAction::P2p(P2pMessage::PunchRequest(punch))
        }
        Some(stream_events_response::Msg::RelaySession(relay)) => {
            ServerAction::P2p(P2pMessage::RelaySession(relay))
        }
        Some(stream_events_response::Msg::P2pTestCommand(command)) => {
            ServerAction::P2p(P2pMessage::TestCommand(command))
        }
        None => ServerAction::Malformed { request_id },
    }
}

/// The backend's P2P messages (base §9), plus the test-only command
/// (Revision 3.1), which a node ignores unless started with `--p2p-test`.
#[derive(Clone, Debug, PartialEq)]
pub enum P2pMessage {
    DiscoveryKey(DiscoveryKey),
    PeerCandidates(PeerCandidates),
    ProbeRequest(ProbeRequest),
    /// P2P project 1: this member's hops in a pool (its spec §4.2).
    PoolLinks(PoolLinks),
    /// Base B3 (appendix A): this device's certificate and the trust to
    /// verify peers with, and the org's revoked serials.
    DeviceCert(DeviceCert),
    PeerRevocations(PeerRevocations),
    /// P2P project 2 (its spec §4.1): where to send requests for a model,
    /// and the end of such a lease.
    RouteLease(RouteLease),
    LeaseWithdraw(LeaseWithdraw),
    /// P2P project 2 §4.5: nodea's answer to a local endpoint request it
    /// serves.
    LocalChatEvent(LocalChatEvent),
    /// Nodea's answer to a local endpoint embeddings request it serves.
    LocalEmbeddingEvent(LocalEmbeddingEvent),
    /// Nodea's answer to the local endpoint's GET /openai/v1/models.
    LocalModels(LocalModels),
    /// P2P project 2 §5.2: the org's private-mode policy.
    OrgPolicy(OrgPolicy),
    /// P2P project 2 §7 (P2.7): dial a peer beyond the LAN, or reach it
    /// through the blind relay.
    PunchRequest(PunchRequest),
    RelaySession(RelaySession),
    TestCommand(P2pTestCommand),
}

/// The pool role a placement gives this node; None for a whole-model request
/// (no placement, or `POOL_ROLE_UNSPECIFIED`).
pub fn pool_role(placement: &Option<PoolPlacement>) -> Option<PoolRole> {
    placement
        .as_ref()
        .and_then(|p| PoolRole::try_from(p.role).ok())
        .filter(|role| *role != PoolRole::Unspecified)
}
