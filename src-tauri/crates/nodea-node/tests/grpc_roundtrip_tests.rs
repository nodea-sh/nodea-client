//! The node and the backend, talking over a real gRPC connection.
//!
//! A real `tonic` server implementing `Ai4AllService` stands in for the
//! backend, a real `tonic` client for the node, and every assertion is made on
//! messages that actually crossed the wire. This replaces
//! `tests/grpc_integration_test.rs`, where every meaningful test was
//! `#[ignore]`d with a `println!("TODO: …")` body.
//!
//! Why this is worth having on top of the unit tests: protobuf encoding is
//! where `optional` scalars, `map` fields and `oneof` members are genuinely
//! easy to get wrong, and a field that fails to survive the trip looks
//! identical to one the node chose to ignore. Everything asserted here is
//! checked *after* a serialize/deserialize round trip, not on a struct built
//! in-process.
//!
//! What it deliberately cannot assert: that generation honours the fields it
//! receives. That needs a loaded model, and macOS cannot create a Metal device
//! from `cargo test` - see `examples/real_repro_tauri.rs`.

use nodea_node::proto::ai4_all_service_client::Ai4AllServiceClient;
use nodea_node::proto::ai4_all_service_server::{Ai4AllService, Ai4AllServiceServer};
use nodea_node::proto::{
    stream_events_request, stream_events_response, CancelGeneration, ChatCompletionRequest,
    ChatMessage, DeviceIdentity, GeneratedText, Heartbeat, LayerRange, LoadModel, ModelHolding,
    PoolPlacement, PoolRole, StreamEventsRequest, StreamEventsResponse, UnloadModel, Usage,
};
use nodea_node::protocol::{classify, ServerAction};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;
use tonic::transport::Server;
use tonic::{Request, Response, Status, Streaming};

/// A backend that records everything the node sent it, and replies with
/// whatever the test queued up.
#[derive(Clone, Default)]
struct MockBackend {
    received: Arc<Mutex<Vec<StreamEventsRequest>>>,
    to_send: Arc<Mutex<Vec<StreamEventsResponse>>>,
}

#[tonic::async_trait]
impl Ai4AllService for MockBackend {
    type StreamEventsStream = ReceiverStream<Result<StreamEventsResponse, Status>>;

    async fn stream_events(
        &self,
        request: Request<Streaming<StreamEventsRequest>>,
    ) -> Result<Response<Self::StreamEventsStream>, Status> {
        let mut inbound = request.into_inner();
        let received = self.received.clone();
        let queued = self.to_send.lock().await.clone();

        let (tx, rx) = tokio::sync::mpsc::channel(16);

        tokio::spawn(async move {
            for message in queued {
                if tx.send(Ok(message)).await.is_err() {
                    return;
                }
            }
            while let Some(Ok(message)) = inbound.next().await {
                received.lock().await.push(message);
            }
        });

        Ok(Response::new(ReceiverStream::new(rx)))
    }
}

/// Start the mock backend on an ephemeral port and connect a client to it.
async fn connect(
    backend: MockBackend,
) -> (
    Ai4AllServiceClient<tonic::transport::Channel>,
    tokio::task::JoinHandle<()>,
) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let handle = tokio::spawn(async move {
        Server::builder()
            .add_service(Ai4AllServiceServer::new(backend))
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener))
            .await
            .ok();
    });

    // The server needs a moment to start accepting.
    let client = loop {
        match Ai4AllServiceClient::connect(format!("http://{addr}")).await {
            Ok(client) => break client,
            Err(_) => tokio::time::sleep(Duration::from_millis(20)).await,
        }
    };

    (client, handle)
}

const TOOLS: &str = r#"[{"type":"function","function":{"name":"get_weather"}}]"#;
const SCHEMA: &str = r#"{"type":"json_schema","json_schema":{"name":"a",
    "schema":{"type":"object"}}}"#;

fn fully_populated_request() -> ChatCompletionRequest {
    ChatCompletionRequest {
        messages: vec![
            ChatMessage {
                role: "system".to_string(),
                content: "Be terse.".to_string(),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "tool".to_string(),
                content: "sunny".to_string(),
                name: Some("weather".to_string()),
                tool_calls: None,
                tool_call_id: Some("call_1".to_string()),
            },
        ],
        temperature: Some(0.7),
        top_p: Some(0.9),
        max_tokens: Some(64),
        seed: Some(42),
        stop: vec!["END".to_string()],
        frequency_penalty: Some(0.5),
        presence_penalty: Some(-0.5),
        response_format: Some(SCHEMA.to_string()),
        tools: Some(TOOLS.to_string()),
        tool_choice: Some(r#""auto""#.to_string()),
        logprobs: Some(true),
        top_logprobs: Some(5),
        n: Some(3),
        logit_bias: HashMap::from([(1234u32, 5.0f32)]),
        web_search_options: Some(r#"{"search_context_size":"low"}"#.to_string()),
        reasoning_effort: Some("high".to_string()),
        placement: Some(PoolPlacement {
            pool_id: "pool-1".to_string(),
            role: PoolRole::Head as i32,
            layers: Some(LayerRange { start: 0, end: 8 }),
            position: 0,
            pool_size: 2,
            n_layer: 16,
            n_ctx: None,
        }),
        stage_transport: Some(nodea_node::proto::StageTransport::Direct as i32),
        top_k: Some(40),
        min_p: Some(0.05),
        include_reasoning: Some(true),
        reasoning_budget: Some(1024),
        tool_call_deltas: Some(true),
        model_key: Some("owner/whole-GGUF:Q4_K_M".to_string()),
    }
}

#[tokio::test]
async fn a_chat_completion_request_survives_the_wire_with_every_field_intact() {
    let backend = MockBackend::default();
    backend.to_send.lock().await.push(StreamEventsResponse {
        request_id: "req-1".to_string(),
        msg: Some(stream_events_response::Msg::ChatCompletionRequest(
            fully_populated_request(),
        )),
    });

    let (mut client, _server) = connect(backend).await;
    let (_tx, rx) = tokio::sync::mpsc::channel::<StreamEventsRequest>(1);
    let mut inbound = client
        .stream_events(ReceiverStream::new(rx))
        .await
        .unwrap()
        .into_inner();

    let message = inbound.next().await.unwrap().unwrap();

    // Classified exactly as the node's own handle_server_message does. The
    // request carries a pool placement, so it is a stage of a pooled request
    // (spec §8.4), with the same turns and options a whole-model one gets.
    match classify(message) {
        ServerAction::Stage {
            request_id,
            placement,
            turns,
            options,
            direct,
        } => {
            assert_eq!(request_id, "req-1");
            assert!(direct, "stage_transport DIRECT survives the wire");
            assert_eq!(placement.pool_id, "pool-1");
            assert_eq!(placement.role, PoolRole::Head as i32);
            assert_eq!(placement.layers, Some(LayerRange { start: 0, end: 8 }));
            assert_eq!((placement.pool_size, placement.n_layer), (2, 16));

            // Messages, including the fields that only exist for tool calls.
            assert_eq!(turns.len(), 2);
            assert_eq!(turns[0].role, "system");
            assert_eq!(turns[1].tool_call_id.as_deref(), Some("call_1"));

            // Every optional scalar. proto3 `optional` is a presence wrapper,
            // so "unset" and "set to the zero value" are different on the wire -
            // this is where that goes wrong silently.
            assert!((options.temperature.unwrap() - 0.7).abs() < 1e-6);
            assert!((options.top_p.unwrap() - 0.9).abs() < 1e-6);
            assert_eq!(options.max_tokens, Some(64));
            assert_eq!(options.stop, vec!["END".to_string()]);
            assert_eq!(options.frequency_penalty, Some(0.5));
            assert_eq!(options.presence_penalty, Some(-0.5));
            assert_eq!(options.top_logprobs, Some(5));
            assert_eq!(options.n, Some(3));
            assert!(options.logprobs);
            assert_eq!(options.reasoning_effort.as_deref(), Some("high"));

            // The JSON-carrying fields.
            assert!(options.response_format.is_some());
            assert!(options.tools.is_some());
            assert!(options.tool_choice.is_some());
            assert!(options.web_search_options.is_some());

            // A protobuf `map`, which encodes quite differently from the rest.
            assert_eq!(options.logit_bias, HashMap::from([(1234u32, 5.0f32)]));
        }
        other => panic!("expected a Stage action, got {other:?}"),
    }
}

#[tokio::test]
async fn an_empty_request_arrives_with_everything_still_unset() {
    // The inverse, and the one proto3 `optional` actually protects: an unset
    // field must not arrive as its zero value, or every caller silently gets
    // temperature 0 (greedy) and max_tokens 0.
    let backend = MockBackend::default();
    backend.to_send.lock().await.push(StreamEventsResponse {
        request_id: "req-2".to_string(),
        msg: Some(stream_events_response::Msg::ChatCompletionRequest(
            ChatCompletionRequest {
                messages: vec![ChatMessage {
                    role: "user".to_string(),
                    content: "Hi".to_string(),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                }],
                ..Default::default()
            },
        )),
    });

    let (mut client, _server) = connect(backend).await;
    let (_tx, rx) = tokio::sync::mpsc::channel::<StreamEventsRequest>(1);
    let mut inbound = client
        .stream_events(ReceiverStream::new(rx))
        .await
        .unwrap()
        .into_inner();

    match classify(inbound.next().await.unwrap().unwrap()) {
        ServerAction::Generate { options, .. } => {
            assert_eq!(options.temperature, None, "not 0.0, which would be greedy");
            assert_eq!(
                options.max_tokens, None,
                "not 0, which would generate nothing"
            );
            assert_eq!(options.n, None);
            assert_eq!(options.top_logprobs, None);
            assert!(!options.logprobs);
            assert!(options.logit_bias.is_empty());
            assert!(options.response_format.is_none());
        }
        other => panic!("expected a Generate action, got {other:?}"),
    }
}

#[tokio::test]
async fn load_model_unload_and_cancel_are_recognised_over_the_wire() {
    let backend = MockBackend::default();
    backend.to_send.lock().await.extend([
        StreamEventsResponse {
            request_id: String::new(),
            msg: Some(stream_events_response::Msg::LoadModel(LoadModel {
                model_name: "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf".to_string(),
                model_ref: "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF".to_string(),
                model_key: "qwen-2.5-coder-7b".to_string(),
                keep_others: None,
                revision: Some("0123abcd".to_string()),
                file_sha256: Some(String::new()),
            })),
        },
        StreamEventsResponse {
            request_id: "req-3".to_string(),
            msg: Some(stream_events_response::Msg::CancelGeneration(
                CancelGeneration {},
            )),
        },
        StreamEventsResponse {
            request_id: String::new(),
            msg: Some(stream_events_response::Msg::UnloadModel(UnloadModel {
                model_key: None,
            })),
        },
        // A message with no `msg` at all: a node that dropped its connection
        // over this would be trivially bricked by a backend deploy.
        StreamEventsResponse {
            request_id: "req-4".to_string(),
            msg: None,
        },
    ]);

    let (mut client, _server) = connect(backend).await;
    let (_tx, rx) = tokio::sync::mpsc::channel::<StreamEventsRequest>(1);
    let mut inbound = client
        .stream_events(ReceiverStream::new(rx))
        .await
        .unwrap()
        .into_inner();

    let mut actions = Vec::new();
    for _ in 0..4 {
        actions.push(classify(inbound.next().await.unwrap().unwrap()));
    }

    assert_eq!(
        actions,
        vec![
            // model_ref is the Hugging Face repo to download from; model_key
            // is what every report back names. They are different strings and
            // neither can be derived from the other.
            ServerAction::LoadModel {
                model_name: "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf".to_string(),
                model_ref: "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF".to_string(),
                model_key: "qwen-2.5-coder-7b".to_string(),
                keep_others: false,
                // The commit comes through; an empty sha256 is no sha256.
                revision: Some("0123abcd".to_string()),
                file_sha256: None,
            },
            ServerAction::Cancel {
                request_id: "req-3".to_string()
            },
            ServerAction::Unload { model_key: None },
            ServerAction::Malformed {
                request_id: "req-4".to_string()
            },
        ]
    );
}

#[tokio::test]
async fn pool_stage_messages_are_recognised_over_the_wire() {
    use nodea_node::proto::{
        stage_forward, EndStage, HiddenDtype, HiddenStates, LoadShard, StageForward,
    };
    let placement = PoolPlacement {
        pool_id: "pool-1".to_string(),
        role: PoolRole::Tail as i32,
        layers: Some(LayerRange { start: 14, end: 28 }),
        position: 1,
        pool_size: 2,
        n_layer: 28,
        n_ctx: None,
    };
    let shard = LoadShard {
        model_key: "qwen3-8b".to_string(),
        model_ref: "Qwen/Qwen3-8B-GGUF".to_string(),
        model_name: "Qwen3-8B-Q4_K_M.gguf".to_string(),
        revision: "0123456789abcdef0123456789abcdef01234567".to_string(),
        placement: Some(placement.clone()),
        file_sha256: Some("ab".repeat(32)),
    };
    let forward = StageForward {
        request_id: "req-1".to_string(),
        step: 1,
        chunk: 2,
        last_chunk: true,
        pos: 512,
        payload: Some(stage_forward::Payload::Hidden(HiddenStates {
            n_tokens: 1,
            n_embd: 2,
            dtype: HiddenDtype::F32 as i32,
            data: [1.0f32, -2.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        })),
    };
    let backend = MockBackend::default();
    backend.to_send.lock().await.extend([
        StreamEventsResponse {
            request_id: "req-1".to_string(),
            msg: Some(stream_events_response::Msg::ChatCompletionRequest(
                ChatCompletionRequest {
                    messages: vec![ChatMessage {
                        role: "user".to_string(),
                        content: "hi".to_string(),
                        ..Default::default()
                    }],
                    placement: Some(placement.clone()),
                    ..Default::default()
                },
            )),
        },
        StreamEventsResponse {
            request_id: String::new(),
            msg: Some(stream_events_response::Msg::LoadShard(shard.clone())),
        },
        StreamEventsResponse {
            request_id: "req-1".to_string(),
            msg: Some(stream_events_response::Msg::StageForward(forward.clone())),
        },
        StreamEventsResponse {
            request_id: "req-1".to_string(),
            msg: Some(stream_events_response::Msg::EndStage(EndStage {
                request_id: "req-1".to_string(),
            })),
        },
    ]);

    let (mut client, _server) = connect(backend).await;
    let (_tx, rx) = tokio::sync::mpsc::channel::<StreamEventsRequest>(1);
    let mut inbound = client
        .stream_events(ReceiverStream::new(rx))
        .await
        .unwrap()
        .into_inner();

    match classify(inbound.next().await.unwrap().unwrap()) {
        ServerAction::Stage {
            request_id,
            placement: got,
            turns,
            direct,
            ..
        } => {
            assert_eq!(request_id, "req-1");
            assert!(!direct, "no stage_transport is the relay");
            assert_eq!(got, placement);
            assert_eq!(turns.len(), 1);
        }
        other => panic!("expected a Stage action, got {other:?}"),
    }
    assert_eq!(
        classify(inbound.next().await.unwrap().unwrap()),
        ServerAction::LoadShard(Box::new(shard))
    );
    assert_eq!(
        classify(inbound.next().await.unwrap().unwrap()),
        ServerAction::StageForward(Box::new(forward))
    );
    assert_eq!(
        classify(inbound.next().await.unwrap().unwrap()),
        ServerAction::EndStage {
            request_id: "req-1".to_string()
        }
    );
}

#[tokio::test]
async fn pool_links_are_recognised_over_the_wire() {
    use nodea_node::proto::{pool_hop, Candidate, PoolHop, PoolLinks};
    use nodea_node::protocol::P2pMessage;
    let links = PoolLinks {
        pool_id: "pool-1".to_string(),
        write_timeout_ms: 5000,
        hops: vec![
            PoolHop {
                to_position: 1,
                peer_device_id: "tail".to_string(),
                candidates: vec![Candidate {
                    ip: "192.168.1.20".to_string(),
                    port: 4433,
                    prefix_len: 24,
                    kind: 0,
                }],
                peer_spki_sha256: vec![7; 32],
                kind: pool_hop::Kind::Forward as i32,
                direction: pool_hop::Direction::Outgoing as i32,
            },
            PoolHop {
                to_position: 0,
                peer_device_id: "tail".to_string(),
                candidates: vec![],
                peer_spki_sha256: vec![7; 32],
                kind: pool_hop::Kind::Token as i32,
                direction: pool_hop::Direction::Incoming as i32,
            },
        ],
    };
    let backend = MockBackend::default();
    backend.to_send.lock().await.push(StreamEventsResponse {
        request_id: String::new(),
        msg: Some(stream_events_response::Msg::PoolLinks(links.clone())),
    });
    let (mut client, _server) = connect(backend).await;
    let (_tx, rx) = tokio::sync::mpsc::channel::<StreamEventsRequest>(1);
    let mut inbound = client
        .stream_events(ReceiverStream::new(rx))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        classify(inbound.next().await.unwrap().unwrap()),
        ServerAction::P2p(P2pMessage::PoolLinks(links))
    );
}

#[tokio::test]
async fn route_leases_and_withdrawals_are_recognised_over_the_wire() {
    // P2P project 2 §9: responses 14 and 15.
    use nodea_node::proto::{Candidate, LeaseTarget, LeaseWithdraw, RouteLease, ServingUnit};
    use nodea_node::protocol::P2pMessage;
    let lease = RouteLease {
        lease_id: "lease-1".to_string(),
        model_ref: "m-1".to_string(),
        expires_at_ms: 1_765_000_000_000,
        units: vec![ServingUnit {
            token_budget: 4096,
            targets: vec![LeaseTarget {
                device_id: "provider".to_string(),
                placement: None,
                candidates: vec![Candidate {
                    ip: "192.168.1.20".to_string(),
                    port: 4433,
                    prefix_len: 24,
                    kind: 0,
                }],
                spki_sha256: vec![7; 32],
                grant: vec![1, 2, 3],
            }],
        }],
        model_kind: "embedding".to_string(),
        matryoshka_dims: vec![256, 768],
    };
    let withdraw = LeaseWithdraw {
        lease_id: "lease-1".to_string(),
        reason: "no_unit".to_string(),
        model_ref: "m-1".to_string(),
    };
    let backend = MockBackend::default();
    for msg in [
        stream_events_response::Msg::RouteLease(lease.clone()),
        stream_events_response::Msg::LeaseWithdraw(withdraw.clone()),
    ] {
        backend.to_send.lock().await.push(StreamEventsResponse {
            request_id: String::new(),
            msg: Some(msg),
        });
    }
    let (mut client, _server) = connect(backend).await;
    let (_tx, rx) = tokio::sync::mpsc::channel::<StreamEventsRequest>(1);
    let mut inbound = client
        .stream_events(ReceiverStream::new(rx))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        classify(inbound.next().await.unwrap().unwrap()),
        ServerAction::P2p(P2pMessage::RouteLease(lease))
    );
    assert_eq!(
        classify(inbound.next().await.unwrap().unwrap()),
        ServerAction::P2p(P2pMessage::LeaseWithdraw(withdraw))
    );
}

#[tokio::test]
async fn embedding_requests_and_local_embedding_events_are_recognised_over_the_wire() {
    use nodea_node::proto::{
        local_embedding_event, Embedding, EmbeddingRequest, EmbeddingResult, LocalEmbeddingEvent,
    };
    use nodea_node::protocol::P2pMessage;
    let request = EmbeddingRequest {
        model_key: "embed-mean".to_string(),
        inputs: vec!["one".to_string(), "two".to_string()],
        dimensions: Some(128),
    };
    let event = LocalEmbeddingEvent {
        request_id: "local-1".to_string(),
        event: Some(local_embedding_event::Event::Result(EmbeddingResult {
            request_id: "local-1".to_string(),
            data: vec![Embedding {
                index: 0,
                values: vec![1.0, 0.0],
            }],
            ..Default::default()
        })),
    };
    let backend = MockBackend::default();
    backend.to_send.lock().await.push(StreamEventsResponse {
        request_id: "emb-1".to_string(),
        msg: Some(stream_events_response::Msg::EmbeddingRequest(
            request.clone(),
        )),
    });
    backend.to_send.lock().await.push(StreamEventsResponse {
        request_id: String::new(),
        msg: Some(stream_events_response::Msg::LocalEmbeddingEvent(
            event.clone(),
        )),
    });
    let (mut client, _server) = connect(backend).await;
    let (_tx, rx) = tokio::sync::mpsc::channel::<StreamEventsRequest>(1);
    let mut inbound = client
        .stream_events(ReceiverStream::new(rx))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        classify(inbound.next().await.unwrap().unwrap()),
        ServerAction::Embed {
            request_id: "emb-1".to_string(),
            request,
        }
    );
    assert_eq!(
        classify(inbound.next().await.unwrap().unwrap()),
        ServerAction::P2p(P2pMessage::LocalEmbeddingEvent(event))
    );
}

#[tokio::test]
async fn the_device_identity_handshake_carries_capabilities_version_and_memory() {
    // B1: capability strings are the feature-gating mechanism, because every
    // build reports app_version 0.1.0 and a version compare is a no-op. If
    // these do not reach the backend, every capability-gated field is rejected
    // for every request.
    let backend = MockBackend::default();
    let (mut client, _server) = connect(backend.clone()).await;

    let (tx, rx) = tokio::sync::mpsc::channel::<StreamEventsRequest>(4);
    tx.send(StreamEventsRequest {
        msg: Some(stream_events_request::Msg::DeviceIdentity(DeviceIdentity {
            device_id: "device-1".to_string(),
            device_type: "macos-aarch64".to_string(),
            device_name: "Test".to_string(),
            device_model: "macos Desktop".to_string(),
            free_memory_mb: 16384,
            app_version: env!("CARGO_PKG_VERSION").to_string(),
            capabilities: nodea_node::node_capabilities(),
            total_memory_mb: 16384,
            available_memory_mb: 9000,
            accelerator_memory_mb: Some(10922),
            loaded_model_ref: None,
            loaded_model_n_ctx: Some(32_768),
            cached_model_refs: Vec::new(),
            holdings: vec![
                ModelHolding {
                    model_ref: "owner/whole-GGUF:Q4_K_M".to_string(),
                    revision: "sha-whole".to_string(),
                    layers: None,
                    size_bytes: 1000,
                },
                ModelHolding {
                    model_ref: "owner/part-GGUF:Q4_K_M".to_string(),
                    revision: "sha-part".to_string(),
                    layers: Some(LayerRange { start: 0, end: 8 }),
                    size_bytes: 500,
                },
            ],
            loaded_models: Vec::new(),
        })),
        user_id: String::new(),
        device_id: "device-1".to_string(),
    })
    .await
    .unwrap();
    tx.send(StreamEventsRequest {
        msg: Some(stream_events_request::Msg::Heartbeat(Heartbeat {})),
        user_id: String::new(),
        device_id: "device-1".to_string(),
    })
    .await
    .unwrap();

    let _inbound = client.stream_events(ReceiverStream::new(rx)).await.unwrap();
    wait_for(&backend, 2).await;

    let received = backend.received.lock().await;
    let identity = match &received[0].msg {
        Some(stream_events_request::Msg::DeviceIdentity(identity)) => identity,
        other => panic!("expected DeviceIdentity first, got {other:?}"),
    };

    assert_eq!(identity.app_version, env!("CARGO_PKG_VERSION"));
    assert_eq!(identity.total_memory_mb, 16384);
    assert_eq!(identity.available_memory_mb, 9000);
    assert_eq!(identity.accelerator_memory_mb, Some(10922));
    assert_eq!(identity.loaded_model_n_ctx, Some(32_768));
    for capability in nodea_node::node_capabilities() {
        assert!(
            identity.capabilities.contains(&capability),
            "{capability} did not survive the wire",
        );
    }
    assert_eq!(identity.holdings.len(), 2);
    let whole = &identity.holdings[0];
    assert_eq!(whole.model_ref, "owner/whole-GGUF:Q4_K_M");
    assert_eq!(whole.revision, "sha-whole");
    assert_eq!(whole.layers, None);
    assert_eq!(whole.size_bytes, 1000);
    let part = &identity.holdings[1];
    assert_eq!(part.layers, Some(LayerRange { start: 0, end: 8 }));
    assert!(matches!(
        received[1].msg,
        Some(stream_events_request::Msg::Heartbeat(_))
    ));
}

#[tokio::test]
async fn a_terminal_generated_text_carries_all_its_metadata_back() {
    // B3/C2/C3/C4: usage, finish_reason, tool_calls, logprobs and choice_index
    // all ride the terminal token rather than a separate message, so the
    // backend never has to correlate two. If any of them fails to survive, the
    // response silently loses its token counts or its tool call.
    let backend = MockBackend::default();
    let (mut client, _server) = connect(backend.clone()).await;

    let (tx, rx) = tokio::sync::mpsc::channel::<StreamEventsRequest>(4);
    tx.send(StreamEventsRequest {
        msg: Some(stream_events_request::Msg::GeneratedText(GeneratedText {
            request_id: "req-5".to_string(),
            text: "Hello".to_string(),
            last: true,
            usage: Some(Usage {
                prompt_tokens: 11,
                completion_tokens: 7,
                cached_tokens: None,
                prompt_ms: None,
                decode_ms: None,
            }),
            finish_reason: Some("length".to_string()),
            error: None,
            error_code: None,
            tool_calls: Some(r#"[{"id":"call_1"}]"#.to_string()),
            logprobs: Some(r#"{"token":"Hello"}"#.to_string()),
            choice_index: Some(2),
            reasoning: Some("hm".to_string()),
            tool_call_deltas: Some("[]".to_string()),
            retry_after_ms: Some(3000),
        })),
        user_id: String::new(),
        device_id: "device-1".to_string(),
    })
    .await
    .unwrap();

    let _inbound = client.stream_events(ReceiverStream::new(rx)).await.unwrap();
    wait_for(&backend, 1).await;

    let received = backend.received.lock().await;
    let generated = match &received[0].msg {
        Some(stream_events_request::Msg::GeneratedText(generated)) => generated,
        other => panic!("expected GeneratedText, got {other:?}"),
    };

    assert_eq!(
        generated.usage,
        Some(Usage {
            prompt_tokens: 11,
            completion_tokens: 7,
            cached_tokens: None,
            prompt_ms: None,
            decode_ms: None,
        })
    );
    assert_eq!(generated.finish_reason.as_deref(), Some("length"));
    assert_eq!(
        generated.tool_calls.as_deref(),
        Some(r#"[{"id":"call_1"}]"#)
    );
    assert_eq!(generated.logprobs.as_deref(), Some(r#"{"token":"Hello"}"#));
    assert_eq!(generated.choice_index, Some(2));
    assert!(generated.error.is_none());
}

#[tokio::test]
async fn a_generation_failure_reaches_the_backend_as_a_terminal_error() {
    // Before B3 this was logged on the node and dropped, so the backend waited
    // out its whole first-token budget and the caller got an empty HTTP 200.
    let backend = MockBackend::default();
    let (mut client, _server) = connect(backend.clone()).await;

    let (tx, rx) = tokio::sync::mpsc::channel::<StreamEventsRequest>(2);
    tx.send(StreamEventsRequest {
        msg: Some(stream_events_request::Msg::GeneratedText(GeneratedText {
            request_id: "req-6".to_string(),
            text: String::new(),
            last: true,
            error: Some("Model not loaded".to_string()),
            ..Default::default()
        })),
        user_id: String::new(),
        device_id: "device-1".to_string(),
    })
    .await
    .unwrap();

    let _inbound = client.stream_events(ReceiverStream::new(rx)).await.unwrap();
    wait_for(&backend, 1).await;

    let received = backend.received.lock().await;
    match &received[0].msg {
        Some(stream_events_request::Msg::GeneratedText(generated)) => {
            assert_eq!(generated.error.as_deref(), Some("Model not loaded"));
            assert!(generated.last, "a failure is terminal");
            assert!(generated.text.is_empty());
            assert!(generated.usage.is_none());
        }
        other => panic!("expected GeneratedText, got {other:?}"),
    }
}

#[tokio::test]
async fn a_request_caused_failure_reaches_the_backend_with_its_code() {
    // The backend answers 400 for these codes instead of 502.
    let backend = MockBackend::default();
    let (mut client, _server) = connect(backend.clone()).await;

    let error = nodea_node::model_manager::GenerationError::context_length_exceeded(
        9000,
        "The prompt is 9000 tokens, which does not fit this node's 8192-token context",
    );
    let (tx, rx) = tokio::sync::mpsc::channel::<StreamEventsRequest>(2);
    tx.send(StreamEventsRequest {
        msg: Some(stream_events_request::Msg::GeneratedText(
            nodea_inference::wire::generation_error("req-7", &error),
        )),
        user_id: String::new(),
        device_id: "device-1".to_string(),
    })
    .await
    .unwrap();

    let _inbound = client.stream_events(ReceiverStream::new(rx)).await.unwrap();
    wait_for(&backend, 1).await;

    let received = backend.received.lock().await;
    match &received[0].msg {
        Some(stream_events_request::Msg::GeneratedText(generated)) => {
            assert_eq!(
                generated.error_code.as_deref(),
                Some("context_length_exceeded")
            );
            assert!(generated.error.as_deref().unwrap().contains("9000"));
            assert_eq!(
                generated.usage.as_ref().map(|u| u.prompt_tokens),
                Some(9000)
            );
            assert!(generated.last, "a failure is terminal");
        }
        other => panic!("expected GeneratedText, got {other:?}"),
    }
}

/// Wait until the backend has recorded `count` messages.
async fn wait_for(backend: &MockBackend, count: usize) {
    for _ in 0..100 {
        if backend.received.lock().await.len() >= count {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!(
        "backend only ever received {} of {count} messages",
        backend.received.lock().await.len()
    );
}
