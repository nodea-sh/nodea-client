//! `node::handle_message` - what both the app and the headless `nodea-node`
//! run for every backend message - serving a whole model: LoadModel, then a
//! plain request streamed back as GeneratedText. No Tauri.
//!
//! The happy path needs the pinned smoke model; without it the test prints
//! SKIP and passes, unless NODEA_REQUIRE_TEST_MODELS=1.

use nodea_node::model_manager::DownloadProgress;
use nodea_node::node::{self, NodeCore, NodeEvents, PoolPart};
use nodea_node::proto::{
    stream_events_request, stream_events_response, ChatCompletionRequest, ChatMessage,
    GeneratedText, LoadModel, ModelLoadStatus, StreamEventsRequest, StreamEventsResponse,
};
use nodea_node::status::ModelStatus;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

const DEVICE: &str = "device-1";

/// Records the model statuses the node shows.
#[derive(Clone, Default)]
struct Recorder {
    statuses: Arc<Mutex<Vec<ModelStatus>>>,
}

impl NodeEvents for Recorder {
    async fn model_status(&self, status: ModelStatus) {
        self.statuses.lock().unwrap().push(status);
    }
    async fn pool_part(&self, _part: Option<PoolPart>) {}
    async fn log(&self, _message_type: &str, _content: &str) {}
    fn download_progress(&self, _progress: &DownloadProgress) {}
}

fn load_model(model_name: &str, model_ref: &str, model_key: &str) -> StreamEventsResponse {
    StreamEventsResponse {
        request_id: String::new(),
        msg: Some(stream_events_response::Msg::LoadModel(LoadModel {
            model_name: model_name.to_string(),
            model_ref: model_ref.to_string(),
            model_key: model_key.to_string(),
        })),
    }
}

fn chat(request_id: &str, content: &str) -> StreamEventsResponse {
    StreamEventsResponse {
        request_id: request_id.to_string(),
        msg: Some(stream_events_response::Msg::ChatCompletionRequest(
            ChatCompletionRequest {
                messages: vec![ChatMessage {
                    role: "user".to_string(),
                    content: content.to_string(),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                }],
                temperature: Some(0.0),
                max_tokens: Some(8),
                ..Default::default()
            },
        )),
    }
}

async fn next(rx: &mut mpsc::Receiver<StreamEventsRequest>) -> stream_events_request::Msg {
    tokio::time::timeout(Duration::from_secs(120), rx.recv())
        .await
        .expect("the node sent nothing within 120s")
        .expect("the outbox closed")
        .msg
        .expect("an empty message")
}

/// Load statuses until a terminal one ("ready" or "failed").
async fn load_statuses(rx: &mut mpsc::Receiver<StreamEventsRequest>) -> Vec<ModelLoadStatus> {
    let mut statuses = Vec::new();
    loop {
        match next(rx).await {
            stream_events_request::Msg::ModelLoadStatus(status) => {
                let terminal = status.status == "ready" || status.status == "failed";
                statuses.push(status);
                if terminal {
                    return statuses;
                }
            }
            other => panic!("expected a ModelLoadStatus, got {other:?}"),
        }
    }
}

/// GeneratedText messages up to and including the last one.
async fn generated(rx: &mut mpsc::Receiver<StreamEventsRequest>) -> Vec<GeneratedText> {
    let mut texts = Vec::new();
    loop {
        match next(rx).await {
            stream_events_request::Msg::GeneratedText(text) => {
                let last = text.last;
                texts.push(text);
                if last {
                    return texts;
                }
            }
            other => panic!("expected GeneratedText, got {other:?}"),
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_whole_model_loads_and_serves_a_plain_request() {
    let Some(model) = nodea_inference::test_models::get("smoke") else {
        panic!("no smoke model in models.toml");
    };
    let model_path = model.path();
    if !model_path.exists() {
        if std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1") {
            panic!("smoke model missing at {}", model_path.display());
        }
        eprintln!("SKIP a_whole_model_loads_and_serves_a_plain_request: smoke model not fetched");
        return;
    }
    let file_name = model_path
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    // Already in the cache, so LoadModel loads it without a download.
    let cache = tempfile::tempdir().unwrap();
    std::fs::copy(&model_path, cache.path().join(&file_name)).unwrap();

    let core = NodeCore::new(cache.path().to_path_buf());
    let events = Recorder::default();
    let (tx, mut rx) = mpsc::channel(256);

    node::handle_message(
        &core,
        &events,
        &tx,
        DEVICE,
        load_model(&file_name, "bartowski/SmolLM2-135M-Instruct-GGUF", "smoke"),
    )
    .await;
    let statuses = load_statuses(&mut rx).await;
    let last = statuses.last().unwrap();
    assert_eq!(last.status, "ready", "{statuses:?}");
    assert_eq!(last.model_ref, "smoke");
    assert!(statuses.iter().all(|s| s.placement.is_none()));
    assert!(matches!(
        events.statuses.lock().unwrap().last(),
        Some(ModelStatus::Ready { .. })
    ));

    node::handle_message(&core, &events, &tx, DEVICE, chat("req-1", "Say hi")).await;
    let texts = generated(&mut rx).await;
    let last = texts.last().unwrap();
    assert!(last.error.is_none(), "{last:?}");
    assert!(last.finish_reason.is_some(), "{last:?}");
    assert!(texts.iter().all(|t| t.request_id == "req-1"));
    assert!(!texts
        .iter()
        .map(|t| t.text.as_str())
        .collect::<String>()
        .is_empty());

    // A reconnect re-sends LoadModel; the warm model is kept, not reloaded.
    node::handle_message(
        &core,
        &events,
        &tx,
        DEVICE,
        load_model(&file_name, "bartowski/SmolLM2-135M-Instruct-GGUF", "smoke"),
    )
    .await;
    let statuses = load_statuses(&mut rx).await;
    assert_eq!(statuses.len(), 1, "{statuses:?}");
    assert_eq!(statuses[0].status, "ready");

    core.model_manager.lock().await.unload();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_load_model_with_an_unsafe_file_name_fails_without_touching_disk() {
    let cache = tempfile::tempdir().unwrap();
    let core = NodeCore::new(cache.path().to_path_buf());
    let events = Recorder::default();
    let (tx, mut rx) = mpsc::channel(16);

    node::handle_message(
        &core,
        &events,
        &tx,
        DEVICE,
        load_model("../escape.gguf", "owner/repo", "evil"),
    )
    .await;
    let statuses = load_statuses(&mut rx).await;
    assert_eq!(statuses.len(), 1, "{statuses:?}");
    assert_eq!(statuses[0].status, "failed");
    assert!(statuses[0].error.is_some());
    assert!(matches!(
        events.statuses.lock().unwrap().last(),
        Some(ModelStatus::Error { .. })
    ));
    assert_eq!(std::fs::read_dir(cache.path()).unwrap().count(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_plain_request_with_no_model_loaded_fails_back_to_the_backend() {
    let cache = tempfile::tempdir().unwrap();
    let core = NodeCore::new(cache.path().to_path_buf());
    let (tx, mut rx) = mpsc::channel(16);

    node::handle_message(
        &core,
        &Recorder::default(),
        &tx,
        DEVICE,
        chat("req-9", "Hi"),
    )
    .await;
    let texts = generated(&mut rx).await;
    assert_eq!(texts.len(), 1, "{texts:?}");
    assert_eq!(texts[0].request_id, "req-9");
    assert!(texts[0].error.is_some());
}

/// P2P project 2 §5.2: with `public_api_disabled` the node serves nothing
/// nodea dispatches, even if nodea sent it, and says why with a code.
#[tokio::test]
async fn public_api_disabled_refuses_what_nodea_dispatches() {
    let dir = tempfile::tempdir().unwrap();
    let core = NodeCore::new(dir.path().to_path_buf());
    core.p2p
        .handle(nodea_node::protocol::P2pMessage::OrgPolicy(
            nodea_node::proto::OrgPolicy {
                private_data_plane: true,
                public_api_disabled: true,
                ..Default::default()
            },
        ))
        .await;
    let (tx, mut rx) = mpsc::channel(16);
    node::handle_message(
        &core,
        &Recorder::default(),
        &tx,
        DEVICE,
        chat("req-9", "hi"),
    )
    .await;
    let sent = rx.recv().await.unwrap();
    let Some(stream_events_request::Msg::GeneratedText(t)) = sent.msg else {
        panic!("{sent:?}")
    };
    assert_eq!(t.request_id, "req-9");
    assert_eq!(t.error_code.as_deref(), Some("public_api_disabled"));
    assert!(rx.try_recv().is_err(), "nothing else was sent");
}
