//! `node::handle_message` - what both the app and the headless `nodea-node`
//! run for every backend message - serving a whole model: LoadModel, then a
//! plain request streamed back as GeneratedText. No Tauri.
//!
//! The happy path needs the pinned smoke model; without it the test prints
//! SKIP and passes, unless NODEA_REQUIRE_TEST_MODELS=1.

use nodea_node::model_manager::DownloadProgress;
use nodea_node::node::{self, NodeCore, NodeEvents, PoolPart};
use nodea_node::proto::{
    stream_events_request, stream_events_response, CacheScope, ChatCompletionRequest, ChatMessage,
    DeviceIdentity, GeneratedText, LoadModel, ModelLoadStatus, StreamEventsRequest,
    StreamEventsResponse, UnloadModel,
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
    /// Send a DeviceIdentity after each change to the resident set, as the
    /// app and nodea-node do. Off by default, so the outbox holds only the
    /// load statuses and generated text the other tests read.
    identity: bool,
}

impl NodeEvents for Recorder {
    async fn model_status(&self, status: ModelStatus) {
        self.statuses.lock().unwrap().push(status);
    }
    async fn pool_part(&self, _part: Option<PoolPart>) {}
    async fn log(&self, _message_type: &str, _content: &str) {}
    fn download_progress(&self, _progress: &DownloadProgress) {}

    async fn residents_changed(&self, core: &NodeCore) -> Option<DeviceIdentity> {
        if !self.identity {
            return None;
        }
        let resident = nodea_node::catalogue::resident(
            &*core.model_manager.lock().await,
            &core.model_cache_dir,
        );
        Some(DeviceIdentity {
            device_id: DEVICE.to_string(),
            loaded_model_ref: resident.model_ref,
            loaded_model_n_ctx: resident.n_ctx,
            loaded_models: resident.models,
            ..Default::default()
        })
    }
}

/// A LoadModel as an old backend sends it: no keep_others, so it replaces.
fn load_model(model_name: &str, model_ref: &str, model_key: &str) -> StreamEventsResponse {
    load_model_with(model_name, model_ref, model_key, None)
}

/// A LoadModel that adds the model next to the residents.
fn add_model(model_name: &str, model_ref: &str, model_key: &str) -> StreamEventsResponse {
    load_model_with(model_name, model_ref, model_key, Some(true))
}

fn load_model_with(
    model_name: &str,
    model_ref: &str,
    model_key: &str,
    keep_others: Option<bool>,
) -> StreamEventsResponse {
    StreamEventsResponse {
        request_id: String::new(),
        msg: Some(stream_events_response::Msg::LoadModel(LoadModel {
            model_name: model_name.to_string(),
            model_ref: model_ref.to_string(),
            model_key: model_key.to_string(),
            keep_others,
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

/// The pinned smoke model copied into a fresh cache, as (cache, file name), or
/// None (after printing SKIP) when it has not been fetched and CI does not
/// require it.
fn smoke_in_cache(test: &str) -> Option<(tempfile::TempDir, String)> {
    let model = nodea_inference::test_models::get("smoke").expect("no smoke model in models.toml");
    let path = model.path();
    if !path.exists() {
        if std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1") {
            panic!("smoke model missing at {}", path.display());
        }
        eprintln!("SKIP {test}: smoke model not fetched");
        return None;
    }
    let file_name = path.file_name().unwrap().to_str().unwrap().to_string();
    let cache = tempfile::tempdir().unwrap();
    std::fs::copy(&path, cache.path().join(&file_name)).unwrap();
    Some((cache, file_name))
}

/// The context the smoke model was trained for, from its GGUF header.
fn smoke_n_ctx_train() -> u32 {
    let path = nodea_inference::test_models::get("smoke").unwrap().path();
    let header = nodea_inference::partial::gguf::read_header(&path).unwrap();
    let arch = header.arch().unwrap().to_string();
    header.get_u32(&format!("{arch}.context_length")).unwrap()
}

/// LoadModel fits the context to the node and reports it on
/// ready; a prompt longer than it is refused as the request's fault (400 on
/// the backend), with its size for a retry elsewhere; and the node goes on
/// serving.
#[tokio::test(flavor = "multi_thread")]
async fn a_whole_model_reports_its_context_and_refuses_a_longer_prompt() {
    let Some((cache, file_name)) =
        smoke_in_cache("a_whole_model_reports_its_context_and_refuses_a_longer_prompt")
    else {
        return;
    };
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
    let ready = statuses.last().unwrap();
    assert_eq!(ready.status, "ready", "{statuses:?}");
    let n_ctx = ready.n_ctx.expect("ready carries the context");
    let trained = smoke_n_ctx_train();
    let floor = nodea_inference::MIN_CONTEXT.min(trained);
    assert!(
        (floor..=trained).contains(&n_ctx),
        "{n_ctx}, floor {floor}, trained {trained}"
    );
    assert_eq!(core.model_manager.lock().await.loaded_n_ctx(), Some(n_ctx));
    // Only the final status says how big the context is.
    assert!(statuses[..statuses.len() - 1]
        .iter()
        .all(|s| s.n_ctx.is_none()));

    let words = (n_ctx + 500) as usize;
    node::handle_message(
        &core,
        &events,
        &tx,
        DEVICE,
        chat("too-long", &"word ".repeat(words)),
    )
    .await;
    let texts = generated(&mut rx).await;
    assert_eq!(texts.len(), 1, "one terminal message: {texts:?}");
    let refusal = &texts[0];
    assert!(refusal.last);
    assert!(refusal.text.is_empty());
    assert_eq!(
        refusal.error_code.as_deref(),
        Some("context_length_exceeded")
    );
    let prompt_tokens = refusal
        .usage
        .as_ref()
        .expect("the prompt's size")
        .prompt_tokens;
    assert!(prompt_tokens > n_ctx, "{prompt_tokens} vs {n_ctx}");
    let error = refusal.error.as_deref().unwrap();
    assert!(error.contains(&prompt_tokens.to_string()), "{error}");
    assert!(error.contains(&n_ctx.to_string()), "{error}");

    node::handle_message(&core, &events, &tx, DEVICE, chat("after", "Say hi")).await;
    let texts = generated(&mut rx).await;
    let last = texts.last().unwrap();
    assert!(
        last.error.is_none() && last.error_code.is_none(),
        "{last:?}"
    );
    assert!(last.finish_reason.is_some(), "{last:?}");

    core.model_manager.lock().await.unload();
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

/// Both pinned chat models (smoke, tools) linked into a fresh cache, with
/// their file names, or None (after printing SKIP) when they have not been
/// fetched and CI does not require them.
fn smoke_and_tools_in_cache(test: &str) -> Option<(tempfile::TempDir, String, String)> {
    let cache = tempfile::tempdir().unwrap();
    let mut names = Vec::new();
    for name in ["smoke", "tools"] {
        let path = nodea_inference::test_models::get(name).unwrap().path();
        if !path.exists() {
            if std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1") {
                panic!("{name} model missing at {}", path.display());
            }
            eprintln!("SKIP {test}: {name} model not fetched");
            return None;
        }
        let file_name = path.file_name().unwrap().to_str().unwrap().to_string();
        let dest = cache.path().join(&file_name);
        if std::fs::hard_link(&path, &dest).is_err() {
            std::fs::copy(&path, &dest).unwrap();
        }
        names.push(file_name);
    }
    let tools = names.pop().unwrap();
    Some((cache, names.pop().unwrap(), tools))
}

fn chat_with(request_id: &str, model_key: Option<&str>) -> StreamEventsResponse {
    let mut message = chat(request_id, "Say hi");
    if let Some(stream_events_response::Msg::ChatCompletionRequest(request)) = &mut message.msg {
        request.model_key = model_key.map(str::to_string);
    }
    message
}

fn unload(model_key: Option<&str>) -> StreamEventsResponse {
    StreamEventsResponse {
        request_id: String::new(),
        msg: Some(stream_events_response::Msg::UnloadModel(UnloadModel {
            model_key: model_key.map(str::to_string),
        })),
    }
}

/// The DeviceIdentity sent after a change to the resident set, as the keys
/// of its loaded_models.
async fn identity_keys(
    rx: &mut mpsc::Receiver<StreamEventsRequest>,
) -> (Vec<String>, DeviceIdentity) {
    match next(rx).await {
        stream_events_request::Msg::DeviceIdentity(identity) => (
            identity
                .loaded_models
                .iter()
                .map(|m| m.model_key.clone())
                .collect(),
            identity,
        ),
        other => panic!("expected a DeviceIdentity, got {other:?}"),
    }
}

/// The terminal message of a request: served, or refused with its code.
async fn outcome(rx: &mut mpsc::Receiver<StreamEventsRequest>) -> Result<String, Option<String>> {
    let texts = generated(rx).await;
    let last = texts.last().unwrap();
    match &last.error {
        None => Ok(texts.iter().map(|t| t.text.as_str()).collect()),
        Some(_) => Err(last.error_code.clone()),
    }
}

/// R1.2-R1.5, R2.7: LoadModel{keep_others} adds a model next to the resident one; a
/// request goes to the model its key names, and with no key or an unknown
/// one is refused with model_not_loaded while several are resident;
/// UnloadModel{model_key} drops only that model, after which a request with
/// no key is served by the one left, as an old backend expects; UnloadModel{}
/// drops everything. Every change is followed by a DeviceIdentity that lists
/// what is resident.
#[tokio::test(flavor = "multi_thread")]
async fn multi_model_requests_and_unloads_are_routed_by_model_key() {
    let Some((cache, smoke, tools)) =
        smoke_and_tools_in_cache("multi_model_requests_and_unloads_are_routed_by_model_key")
    else {
        return;
    };
    let core = NodeCore::new(cache.path().to_path_buf());
    let events = Recorder {
        identity: true,
        ..Default::default()
    };
    let (tx, mut rx) = mpsc::channel(256);

    for (file, repo, key, resident) in [
        (
            &smoke,
            "bartowski/SmolLM2-135M-Instruct-GGUF",
            "smoke",
            vec!["smoke"],
        ),
        (
            &tools,
            "unsloth/Qwen3-0.6B-GGUF",
            "tools",
            vec!["smoke", "tools"],
        ),
    ] {
        node::handle_message(&core, &events, &tx, DEVICE, add_model(file, repo, key)).await;
        let statuses = load_statuses(&mut rx).await;
        let ready = statuses.last().unwrap();
        assert_eq!(
            (ready.status.as_str(), ready.model_ref.as_str()),
            ("ready", key),
            "{statuses:?}"
        );
        let (keys, identity) = identity_keys(&mut rx).await;
        assert_eq!(keys, resident);
        // The scalars old backends read: the model loaded last.
        assert_eq!(identity.loaded_model_ref.as_deref(), Some(key));
        assert_eq!(identity.loaded_model_n_ctx, ready.n_ctx);
        let entry = identity.loaded_models.last().unwrap();
        assert_eq!(
            (
                entry.model_ref.as_str(),
                entry.kind.as_str(),
                Some(entry.n_ctx)
            ),
            (repo, "chat", ready.n_ctx)
        );
        assert!(entry.memory_mb > 0, "{entry:?}");
    }

    for key in ["smoke", "tools"] {
        node::handle_message(&core, &events, &tx, DEVICE, chat_with(key, Some(key))).await;
        assert!(outcome(&mut rx).await.is_ok(), "{key} did not serve");
    }
    for (request, key) in [("no-key", None), ("unknown", Some("nope"))] {
        node::handle_message(&core, &events, &tx, DEVICE, chat_with(request, key)).await;
        assert_eq!(
            outcome(&mut rx).await,
            Err(Some("model_not_loaded".to_string())),
            "{request}"
        );
    }

    node::handle_message(&core, &events, &tx, DEVICE, unload(Some("tools"))).await;
    let (keys, identity) = identity_keys(&mut rx).await;
    assert_eq!(keys, ["smoke"]);
    assert_eq!(identity.loaded_model_ref.as_deref(), Some("smoke"));
    node::handle_message(
        &core,
        &events,
        &tx,
        DEVICE,
        chat_with("tools-gone", Some("tools")),
    )
    .await;
    assert_eq!(
        outcome(&mut rx).await,
        Err(Some("model_not_loaded".to_string()))
    );
    // One chat model left: a request that names none is served by it.
    node::handle_message(&core, &events, &tx, DEVICE, chat_with("old-backend", None)).await;
    assert!(outcome(&mut rx).await.is_ok());

    node::handle_message(&core, &events, &tx, DEVICE, unload(None)).await;
    let (keys, identity) = identity_keys(&mut rx).await;
    assert!(keys.is_empty());
    assert_eq!(identity.loaded_model_ref, None);
    assert!(!core.model_manager.lock().await.is_loaded());
}

/// Without keep_others (an old backend) LoadModel replaces what the node
/// holds, so unkeyed chat goes to the new model; with keep_others it adds;
/// and re-sending a resident model without keep_others leaves only it.
#[tokio::test(flavor = "multi_thread")]
async fn multi_model_load_model_replaces_unless_keep_others_is_set() {
    let Some((cache, smoke, tools)) =
        smoke_and_tools_in_cache("multi_model_load_model_replaces_unless_keep_others_is_set")
    else {
        return;
    };
    let core = NodeCore::new(cache.path().to_path_buf());
    let events = Recorder {
        identity: true,
        ..Default::default()
    };
    let (tx, mut rx) = mpsc::channel(256);
    const SMOKE_REPO: &str = "bartowski/SmolLM2-135M-Instruct-GGUF";
    const TOOLS_REPO: &str = "unsloth/Qwen3-0.6B-GGUF";

    let steps = [
        (load_model(&smoke, SMOKE_REPO, "smoke"), vec!["smoke"]),
        // Replace: smoke goes, tools takes its place.
        (load_model(&tools, TOOLS_REPO, "tools"), vec!["tools"]),
        // Add: smoke joins tools.
        (
            add_model(&smoke, SMOKE_REPO, "smoke"),
            vec!["tools", "smoke"],
        ),
    ];
    for (message, resident) in steps {
        node::handle_message(&core, &events, &tx, DEVICE, message).await;
        let statuses = load_statuses(&mut rx).await;
        assert_eq!(statuses.last().unwrap().status, "ready", "{statuses:?}");
        let (keys, _) = identity_keys(&mut rx).await;
        assert_eq!(keys, resident);
        if resident.len() == 1 {
            // The one chat model left serves a request that names none.
            node::handle_message(&core, &events, &tx, DEVICE, chat_with("unkeyed", None)).await;
            assert!(outcome(&mut rx).await.is_ok(), "{resident:?}");
            let served_by = core.model_manager.lock().await.resident(None).unwrap();
            assert_eq!(served_by.key(), resident[0]);
        }
    }

    // tools is resident already: replacing with it only drops smoke.
    node::handle_message(
        &core,
        &events,
        &tx,
        DEVICE,
        load_model(&tools, TOOLS_REPO, "tools"),
    )
    .await;
    let (keys, _) = identity_keys(&mut rx).await;
    assert_eq!(keys, ["tools"]);
    let statuses = load_statuses(&mut rx).await;
    assert_eq!(statuses.len(), 1, "no reload: {statuses:?}");
    assert_eq!(statuses[0].status, "ready");

    core.model_manager.lock().await.unload_all();
}

/// The pinned test models `names`, linked into a fresh cache; their file
/// names in that order.
fn models_in_cache(test: &str, names: &[&str]) -> Option<(tempfile::TempDir, Vec<String>)> {
    let cache = tempfile::tempdir().unwrap();
    let mut files = Vec::new();
    for name in names {
        let path = nodea_inference::test_models::get(name).unwrap().path();
        if !path.exists() {
            if std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1") {
                panic!("{name} model missing at {}", path.display());
            }
            eprintln!("SKIP {test}: {name} model not fetched");
            return None;
        }
        let file_name = path.file_name().unwrap().to_str().unwrap().to_string();
        let dest = cache.path().join(&file_name);
        if std::fs::hard_link(&path, &dest).is_err() {
            std::fs::copy(&path, &dest).unwrap();
        }
        files.push(file_name);
    }
    Some((cache, files))
}

fn embedding_request(request_id: &str, model_key: &str, inputs: &[&str]) -> StreamEventsResponse {
    StreamEventsResponse {
        request_id: request_id.to_string(),
        msg: Some(stream_events_response::Msg::EmbeddingRequest(
            nodea_node::proto::EmbeddingRequest {
                model_key: model_key.to_string(),
                inputs: inputs.iter().map(|s| s.to_string()).collect(),
                dimensions: None,
            },
        )),
    }
}

async fn embedding_result(
    rx: &mut mpsc::Receiver<StreamEventsRequest>,
) -> nodea_node::proto::EmbeddingResult {
    match next(rx).await {
        stream_events_request::Msg::EmbeddingResult(result) => result,
        other => panic!("expected an EmbeddingResult, got {other:?}"),
    }
}

/// R9.1: an embedding model loads next to a chat model and is listed as
/// kind "embedding"; an EmbeddingRequest for it is answered with one
/// EmbeddingResult under the same request id; one for a chat model or an
/// unknown key is refused; a chat request that names no model still goes to
/// the one chat model.
#[tokio::test(flavor = "multi_thread")]
async fn embed_requests_are_answered_by_the_embedding_resident() {
    let Some((cache, files)) = models_in_cache(
        "embed_requests_are_answered_by_the_embedding_resident",
        &["smoke", "embed_mean"],
    ) else {
        return;
    };
    let core = NodeCore::new(cache.path().to_path_buf());
    let events = Recorder {
        identity: true,
        ..Default::default()
    };
    let (tx, mut rx) = mpsc::channel(256);
    const EMBED_REPO: &str = "second-state/All-MiniLM-L6-v2-Embedding-GGUF";

    let loads = [
        (&files[0], "bartowski/SmolLM2-135M-Instruct-GGUF", "smoke"),
        (&files[1], EMBED_REPO, "embed"),
    ];
    let mut identity = None;
    for (file, repo, key) in loads {
        node::handle_message(&core, &events, &tx, DEVICE, add_model(file, repo, key)).await;
        let statuses = load_statuses(&mut rx).await;
        assert_eq!(statuses.last().unwrap().status, "ready", "{statuses:?}");
        identity = Some(identity_keys(&mut rx).await);
    }
    let (keys, identity) = identity.unwrap();
    assert_eq!(keys, ["smoke", "embed"]);
    let embed = &identity.loaded_models[1];
    assert_eq!(
        (embed.kind.as_str(), embed.model_ref.as_str(), embed.n_ctx),
        ("embedding", EMBED_REPO, 512)
    );
    assert!(embed.memory_mb > 0, "{embed:?}");
    // What old backends read describes the chat model only.
    assert_eq!(identity.loaded_model_ref.as_deref(), Some("smoke"));

    node::handle_message(
        &core,
        &events,
        &tx,
        DEVICE,
        embedding_request("emb-1", "embed", &["hello", "world"]),
    )
    .await;
    let result = embedding_result(&mut rx).await;
    assert_eq!(result.request_id, "emb-1");
    assert_eq!(result.error, None, "{result:?}");
    assert_eq!(result.data.len(), 2);
    assert!(result
        .data
        .iter()
        .enumerate()
        .all(|(i, e)| e.index == i as u32 && e.values.len() == 384));
    let usage = result.usage.unwrap();
    assert!(usage.prompt_tokens > 0 && usage.completion_tokens == 0);

    for (key, code) in [("smoke", "wrong_model_kind"), ("nope", "model_not_loaded")] {
        node::handle_message(
            &core,
            &events,
            &tx,
            DEVICE,
            embedding_request("emb-2", key, &["x"]),
        )
        .await;
        let refused = embedding_result(&mut rx).await;
        assert_eq!(refused.error_code.as_deref(), Some(code), "{key}");
        assert!(refused.data.is_empty());
    }

    // A chat request naming no model: the embedding model is not a candidate.
    node::handle_message(&core, &events, &tx, DEVICE, chat_with("unkeyed", None)).await;
    assert!(outcome(&mut rx).await.is_ok());

    core.model_manager.lock().await.unload();
}

/// A LoadShard for the tools model's first 14 of 28 layers (a head), asking
/// for `n_ctx`, with the file it names already in the cache: the whole GGUF,
/// which a part loads its range from as it would a partial file.
fn tools_shard_in_cache(
    test: &str,
    n_ctx: Option<u32>,
) -> Option<(tempfile::TempDir, nodea_node::proto::LoadShard)> {
    use nodea_node::proto::{LayerRange, LoadShard, PoolPlacement, PoolRole};
    let model = nodea_inference::test_models::get("tools").expect("no tools model in models.toml");
    let path = model.path();
    if !path.exists() {
        if std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1") {
            panic!("tools model missing at {}", path.display());
        }
        eprintln!("SKIP {test}: tools model not fetched");
        return None;
    }
    let shard = LoadShard {
        model_key: "tools".to_string(),
        model_ref: model.repo.clone(),
        model_name: model.file.clone(),
        revision: model.revision.clone(),
        placement: Some(PoolPlacement {
            pool_id: "pool-1".to_string(),
            role: PoolRole::Head as i32,
            layers: Some(LayerRange { start: 0, end: 14 }),
            position: 0,
            pool_size: 2,
            n_layer: 28,
            n_ctx,
        }),
        file_sha256: None,
    };
    let cache = tempfile::tempdir().unwrap();
    let dest = cache
        .path()
        .join(nodea_node::stage::plan_shard(&shard).unwrap().file_name);
    if std::fs::hard_link(&path, &dest).is_err() {
        std::fs::copy(&path, &dest).unwrap();
    }
    Some((cache, shard))
}

fn load_shard(shard: &nodea_node::proto::LoadShard) -> StreamEventsResponse {
    StreamEventsResponse {
        request_id: String::new(),
        msg: Some(stream_events_response::Msg::LoadShard(shard.clone())),
    }
}

/// A LoadShard whose placement carries a context loads the part with it and
/// reports it on ready, with the placement. The same LoadShard again is served
/// by the part already loaded; one asking for no context reloads the part at
/// the 8,192 of backends that plan none.
#[tokio::test(flavor = "multi_thread")]
async fn a_load_shard_loads_and_reports_its_placements_context() {
    let Some((cache, shard)) = tools_shard_in_cache(
        "a_load_shard_loads_and_reports_its_placements_context",
        Some(16_384),
    ) else {
        return;
    };
    let core = NodeCore::new(cache.path().to_path_buf());
    let events = Recorder::default();
    let (tx, mut rx) = mpsc::channel(256);

    node::handle_message(&core, &events, &tx, DEVICE, load_shard(&shard)).await;
    let statuses = load_statuses(&mut rx).await;
    let ready = statuses.last().unwrap();
    assert_eq!(ready.status, "ready", "{statuses:?}");
    assert_eq!(ready.n_ctx, Some(16_384));
    assert_eq!(ready.placement, shard.placement);
    let part = core.model_manager.lock().await.loaded_part().unwrap();
    assert_eq!(part.n_ctx(), 16_384);
    // DeviceIdentity lists the part, marked as one, with its context and
    // what it measured it takes.
    let resident =
        nodea_node::catalogue::resident(&*core.model_manager.lock().await, &core.model_cache_dir);
    assert_eq!(resident.models.len(), 1, "{:?}", resident.models);
    let listed = &resident.models[0];
    assert_eq!(
        (
            listed.model_key.as_str(),
            listed.kind.as_str(),
            listed.n_ctx
        ),
        ("tools", "part", 16_384)
    );
    assert!(listed.memory_mb > 0, "{listed:?}");

    node::handle_message(&core, &events, &tx, DEVICE, load_shard(&shard)).await;
    let statuses = load_statuses(&mut rx).await;
    assert_eq!(statuses.len(), 1, "no reload: {statuses:?}");
    assert_eq!(statuses[0].n_ctx, Some(16_384));
    let same = core.model_manager.lock().await.loaded_part().unwrap();
    assert!(Arc::ptr_eq(&part, &same), "the loaded part was kept");
    drop((part, same));

    let mut legacy = shard.clone();
    legacy.placement.as_mut().unwrap().n_ctx = None;
    node::handle_message(&core, &events, &tx, DEVICE, load_shard(&legacy)).await;
    let statuses = load_statuses(&mut rx).await;
    let ready = statuses.last().unwrap();
    assert_eq!(ready.status, "ready", "{statuses:?}");
    assert_eq!(ready.n_ctx, Some(nodea_inference::POOL_CONTEXT));
    // A backend that plans no context predates kind "part": the part is not
    // listed, so it is never read as a whole model.
    let resident =
        nodea_node::catalogue::resident(&*core.model_manager.lock().await, &core.model_cache_dir);
    assert!(resident.models.is_empty(), "{:?}", resident.models);

    core.model_manager.lock().await.unload();
}

fn cache_scope(scope: &str) -> StreamEventsResponse {
    StreamEventsResponse {
        request_id: String::new(),
        msg: Some(stream_events_response::Msg::CacheScope(CacheScope {
            scope: scope.to_string(),
        })),
    }
}

/// The prompt tokens the last reply to `request_id` reused from the cache.
async fn cached_tokens(
    core: &NodeCore,
    events: &Recorder,
    tx: &mpsc::Sender<StreamEventsRequest>,
    rx: &mut mpsc::Receiver<StreamEventsRequest>,
    request_id: &str,
) -> u32 {
    let prompt = "Every harbour panel was cleaned on day six. ".repeat(60);
    node::handle_message(core, events, tx, DEVICE, chat(request_id, &prompt)).await;
    let texts = generated(rx).await;
    let last = texts.last().unwrap();
    assert!(last.error.is_none(), "{last:?}");
    last.usage.as_ref().unwrap().cached_tokens.unwrap_or(0)
}

/// A device that reconnects under another organization keeps its model
/// loaded, and must not reuse the old organization's cached prompt.
#[tokio::test(flavor = "multi_thread")]
async fn a_new_cache_scope_drops_the_cached_prompt_and_the_same_one_keeps_it() {
    let Some((cache, file_name)) =
        smoke_in_cache("a_new_cache_scope_drops_the_cached_prompt_and_the_same_one_keeps_it")
    else {
        return;
    };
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
    load_statuses(&mut rx).await;

    node::handle_message(&core, &events, &tx, DEVICE, cache_scope("org-a")).await;
    cached_tokens(&core, &events, &tx, &mut rx, "a-1").await;
    assert!(cached_tokens(&core, &events, &tx, &mut rx, "a-2").await > 0);

    // A reconnect under the same organization keeps the cache.
    node::handle_message(&core, &events, &tx, DEVICE, cache_scope("org-a")).await;
    assert!(cached_tokens(&core, &events, &tx, &mut rx, "a-3").await > 0);

    // Under another, the first request reads its whole prompt.
    node::handle_message(&core, &events, &tx, DEVICE, cache_scope("org-b")).await;
    assert_eq!(cached_tokens(&core, &events, &tx, &mut rx, "b-1").await, 0);
    assert!(cached_tokens(&core, &events, &tx, &mut rx, "b-2").await > 0);
}
