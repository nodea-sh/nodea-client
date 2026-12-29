//! The local endpoint over real HTTP on loopback (P2P project 2 §4.4, §4.7):
//! the token first, then Host and Origin, then the public API's checks; a
//! request with no direct route goes through nodea on the node's stream, whose
//! side the test plays through the runtime's outbox. The model list is
//! nodea's too, asked on the same stream.

use nodea_node::local_endpoint::{self, LocalApi};
use nodea_node::p2p::{P2pOptions, P2pRuntime, SessionGuard};
use nodea_node::proto::{
    local_chat_event::Event, stream_events_request::Msg, GeneratedText, LocalChatAccepted,
    LocalChatEnd, LocalChatEvent, LocalChatRefused, LocalModels, StreamEventsRequest, Usage,
};
use nodea_node::protocol::P2pMessage;
use nodea_p2p::keystore::DeviceKey;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

const TOKEN: &str = "nodea_local_test-token-0000000000000000000000000000000";

struct Local {
    /// The chat completions route; `base` is the OpenAI base URL.
    url: String,
    base: String,
    rt: P2pRuntime,
    rx: mpsc::Receiver<StreamEventsRequest>,
    _session: Option<SessionGuard>,
    _stop: tokio::sync::oneshot::Sender<()>,
}

async fn local(with_backend: bool) -> Local {
    let rt = P2pRuntime::new(
        "dev-a",
        Some(Arc::new(DeviceKey::ephemeral())),
        P2pOptions {
            mdns: false,
            ..P2pOptions::default()
        },
    );
    let (tx, rx) = mpsc::channel(256);
    let session = if with_backend {
        Some(rt.session(tx).await)
    } else {
        None
    };
    let listener = local_endpoint::bind(0).unwrap();
    let port = listener.local_addr().unwrap().port();
    let api = LocalApi::new(rt.clone(), TOKEN.into(), port);
    let (stop, stopped) = tokio::sync::oneshot::channel();
    tokio::spawn(local_endpoint::serve(listener, api, async {
        let _ = stopped.await;
    }));
    Local {
        url: format!("http://127.0.0.1:{port}/openai/v1/chat/completions"),
        base: format!("http://127.0.0.1:{port}/openai/v1"),
        rt,
        rx,
        _session: session,
        _stop: stop,
    }
}

fn body(extra: Value) -> Value {
    let mut b = json!({"model": "llama-3.2-1b", "messages": [{"role": "user", "content": "hi"}]});
    b.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    b
}

fn post(url: &str, token: Option<&str>) -> reqwest::RequestBuilder {
    let r = reqwest::Client::new().post(url);
    match token {
        Some(t) => r.bearer_auth(t),
        None => r,
    }
}

async fn error_of(r: reqwest::Response) -> (u16, Value) {
    (
        r.status().as_u16(),
        r.json::<Value>().await.unwrap()["error"].clone(),
    )
}

/// Play nodea: take the next LocalChatRequest and answer it with `events`.
async fn nodea_answers(l: &mut Local, events: Vec<Event>) -> nodea_node::proto::LocalChatRequest {
    let req = loop {
        let m = tokio::time::timeout(Duration::from_secs(5), l.rx.recv())
            .await
            .expect("a LocalChatRequest")
            .unwrap();
        if let Some(Msg::LocalChatRequest(r)) = m.msg {
            break r;
        }
    };
    for event in events {
        l.rt.handle(P2pMessage::LocalChatEvent(LocalChatEvent {
            request_id: req.request_id.clone(),
            event: Some(event),
        }))
        .await;
    }
    req
}

/// Play nodea: take the next LocalModelsRequest and answer it.
async fn nodea_lists(l: &mut Local, refs: &[&str], refused: Option<LocalChatRefused>) {
    let req = loop {
        let m = tokio::time::timeout(Duration::from_secs(5), l.rx.recv())
            .await
            .expect("a LocalModelsRequest")
            .unwrap();
        if let Some(Msg::LocalModelsRequest(r)) = m.msg {
            break r;
        }
    };
    l.rt.handle(P2pMessage::LocalModels(LocalModels {
        request_id: req.request_id,
        model_refs: refs.iter().map(|r| r.to_string()).collect(),
        refused,
    }))
    .await;
}

fn get(url: &str) -> tokio::task::JoinHandle<reqwest::Response> {
    let url = url.to_string();
    tokio::spawn(async move {
        reqwest::Client::new()
            .get(&url)
            .bearer_auth(TOKEN)
            .send()
            .await
            .unwrap()
    })
}

fn served(text: &[&str]) -> Vec<Event> {
    let mut events = vec![Event::Accepted(LocalChatAccepted {
        completion_id: "chatcmpl-fromnodea".into(),
        created: 1234,
        ignored_params: vec!["user".into()],
    })];
    for t in text {
        events.push(Event::Token(GeneratedText {
            text: t.to_string(),
            ..Default::default()
        }));
    }
    events.push(Event::Token(GeneratedText {
        last: true,
        finish_reason: Some("stop".into()),
        ..Default::default()
    }));
    events.push(Event::End(LocalChatEnd {
        usage: Some(Usage {
            prompt_tokens: 5,
            completion_tokens: text.len() as u32,
            cached_tokens: None,
            prompt_ms: None,
            decode_ms: None,
        }),
    }));
    events
}

#[tokio::test]
async fn the_token_is_checked_first() {
    let l = local(true).await;
    let (status, e) = error_of(
        post(&l.url, None)
            .json(&body(json!({})))
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(
        (status, e["code"].as_str()),
        (401, Some("invalid_local_token"))
    );
    assert_eq!(
        e["message"],
        "Use the token from nodea › Settings › Local API."
    );
    let wrong = "nodea_local_wrong-token-00000000000000000000000000000000";
    let (status, e) = error_of(
        post(&l.url, Some(wrong))
            .json(&body(json!({})))
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(
        (status, e["code"].as_str()),
        (401, Some("invalid_local_token"))
    );
    let org_key = "aB3_-aB3_-aB3_-aB3_-aB3_-aB3_-aB3_-aB3_-aB3";
    let (status, e) = error_of(
        post(&l.url, Some(org_key))
            .json(&body(json!({})))
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(
        (status, e["code"].as_str()),
        (401, Some("org_api_key_not_accepted"))
    );
    // Even a malformed body is refused for the token, not the body.
    let (status, _) = error_of(post(&l.url, None).body("{not json").send().await.unwrap()).await;
    assert_eq!(status, 401);
}

#[tokio::test]
async fn a_foreign_host_or_origin_is_refused() {
    let l = local(true).await;
    let r = post(&l.url, Some(TOKEN))
        .header("Host", "evil.example:80")
        .json(&body(json!({})))
        .send()
        .await
        .unwrap();
    let (status, e) = error_of(r).await;
    assert_eq!(
        (status, e["code"].as_str()),
        (403, Some("forbidden_origin"))
    );
    for origin in [
        "http://evil.example",
        "null",
        "http://127.0.0.1.evil.example",
    ] {
        let r = post(&l.url, Some(TOKEN))
            .header("Origin", origin)
            .json(&body(json!({})))
            .send()
            .await
            .unwrap();
        assert_eq!(error_of(r).await.0, 403, "{origin}");
    }
    // A loopback origin goes on to the body check.
    let r = post(&l.url, Some(TOKEN))
        .header("Origin", "http://localhost:3000")
        .json(&body(json!({"temperature": 5})))
        .send()
        .await
        .unwrap();
    assert_eq!(error_of(r).await.0, 400);
}

#[tokio::test]
async fn a_body_the_public_api_refuses_is_refused_here_the_same_way() {
    let l = local(true).await;
    let r = post(&l.url, Some(TOKEN))
        .json(&body(json!({"temperature": 5})))
        .send()
        .await
        .unwrap();
    let (status, e) = error_of(r).await;
    assert_eq!(status, 400);
    assert_eq!(
        e["message"],
        "'temperature' must be a number between 0 and 2"
    );
    assert_eq!(e["type"], "invalid_request_error");
    assert_eq!(e["code"], "invalid_value");
}

#[tokio::test]
async fn without_a_route_a_request_goes_through_nodea() {
    let mut l = local(true).await;
    let url = l.url.clone();
    let call = tokio::spawn(async move {
        post(&url, Some(TOKEN))
            .json(&body(json!({"user": "u"})))
            .send()
            .await
            .unwrap()
    });
    let req = nodea_answers(&mut l, served(&["Hel", "lo"])).await;
    assert_eq!(req.fallback_reason, "p2p_off");
    let sent: Value = serde_json::from_slice(&req.body).unwrap();
    assert_eq!(sent["messages"][0]["content"], "hi");

    let r = call.await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["x-nodea-ignored-params"], "user");
    let answer: Value = r.json().await.unwrap();
    assert_eq!(answer["id"], "chatcmpl-fromnodea");
    assert_eq!(answer["created"], 1234);
    assert_eq!(answer["model"], "llama-3.2-1b");
    assert_eq!(answer["choices"][0]["message"]["content"], "Hello");
    assert_eq!(answer["choices"][0]["finish_reason"], "stop");
    assert_eq!(answer["usage"]["total_tokens"], 7);
}

#[tokio::test]
async fn a_streamed_answer_through_nodea_ends_with_usage_and_done() {
    let mut l = local(true).await;
    let url = l.url.clone();
    let call = tokio::spawn(async move {
        let b = body(json!({"stream": true, "stream_options": {"include_usage": true}}));
        let r = post(&url, Some(TOKEN)).json(&b).send().await.unwrap();
        (
            r.status().as_u16(),
            r.headers()["content-type"].clone(),
            r.text().await.unwrap(),
        )
    });
    nodea_answers(&mut l, served(&["a", "b"])).await;
    let (status, content_type, text) = call.await.unwrap();
    assert_eq!(status, 200);
    assert_eq!(content_type, "text/event-stream");
    let chunks: Vec<&str> = text.split("\n\n").filter(|c| !c.is_empty()).collect();
    assert_eq!(*chunks.last().unwrap(), "data: [DONE]");
    let data: Vec<Value> = chunks[..chunks.len() - 1]
        .iter()
        .map(|c| serde_json::from_str(c.strip_prefix("data: ").unwrap()).unwrap())
        .collect();
    assert_eq!(data[0]["choices"][0]["delta"]["role"], "assistant");
    let content: String = data
        .iter()
        .filter_map(|d| d["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "ab");
    assert_eq!(data.last().unwrap()["usage"]["total_tokens"], 7);
    assert!(data.iter().all(|d| d["id"] == "chatcmpl-fromnodea"));
}

#[tokio::test]
async fn a_refusal_from_nodea_keeps_its_status() {
    let mut l = local(true).await;
    let url = l.url.clone();
    let call = tokio::spawn(async move {
        post(&url, Some(TOKEN))
            .json(&body(json!({})))
            .send()
            .await
            .unwrap()
    });
    nodea_answers(
        &mut l,
        vec![Event::Refused(LocalChatRefused {
            status: 404,
            message: "The model 'x' does not exist or you do not have access to it.".into(),
            param: Some("model".into()),
            code: Some("model_not_found".into()),
            error_type: "invalid_request_error".into(),
            retry_after: String::new(),
        })],
    )
    .await;
    let (status, e) = error_of(call.await.unwrap()).await;
    assert_eq!(
        (status, e["code"].as_str(), e["param"].as_str()),
        (404, Some("model_not_found"), Some("model"))
    );
}

#[tokio::test]
async fn a_failure_mid_stream_truncates_the_stream() {
    let mut l = local(true).await;
    let url = l.url.clone();
    let call = tokio::spawn(async move {
        let r = post(&url, Some(TOKEN))
            .json(&body(json!({"stream": true})))
            .send()
            .await
            .unwrap();
        r.text().await.unwrap()
    });
    nodea_answers(
        &mut l,
        vec![
            Event::Accepted(LocalChatAccepted::default()),
            Event::Token(GeneratedText {
                text: "par".into(),
                ..Default::default()
            }),
            Event::Token(GeneratedText {
                error: Some("the node went away".into()),
                ..Default::default()
            }),
        ],
    )
    .await;
    let text = call.await.unwrap();
    assert!(text.contains("\"node_error\""));
    assert!(!text.contains("[DONE]"));
}

#[tokio::test]
async fn without_nodea_and_without_a_route_the_answer_is_503() {
    let l = local(false).await;
    let r = post(&l.url, Some(TOKEN))
        .json(&body(json!({})))
        .send()
        .await
        .unwrap();
    let (status, e) = error_of(r).await;
    assert_eq!((status, e["code"].as_str()), (503, Some("no_route")));
}

#[tokio::test]
async fn other_paths_answer_404_behind_the_token() {
    let l = local(true).await;
    let completions = format!("{}/completions", l.base);
    let r = reqwest::Client::new()
        .get(&completions)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 401);
    let r = reqwest::Client::new()
        .get(&completions)
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 404);
}

#[tokio::test]
async fn the_routes_without_the_openai_prefix_are_gone() {
    let l = local(true).await;
    let old = l.url.replace("/openai/v1/", "/v1/");
    let (status, e) = error_of(
        post(&old, Some(TOKEN))
            .json(&body(json!({})))
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!((status, e["code"].as_str()), (404, Some("not_found")));
    assert!(e["message"]
        .as_str()
        .unwrap()
        .contains("/openai/v1/chat/completions"));
}

#[tokio::test]
async fn the_models_route_checks_the_token_first() {
    let l = local(true).await;
    let r = reqwest::Client::new()
        .get(format!("{}/models", l.base))
        .send()
        .await
        .unwrap();
    let (status, e) = error_of(r).await;
    assert_eq!(
        (status, e["code"].as_str()),
        (401, Some("invalid_local_token"))
    );
}

#[tokio::test]
async fn the_models_are_the_organizations_as_nodea_lists_them() {
    let mut l = local(true).await;
    let call = get(&format!("{}/models", l.base));
    nodea_lists(&mut l, &["llama-3.2-1b", "org/repo-GGUF:Q4_K_M"], None).await;
    let r = call.await.unwrap();
    assert_eq!(r.status(), 200);
    let list: Value = r.json().await.unwrap();
    assert_eq!(list["object"], "list");
    let data = list["data"].as_array().unwrap();
    let ids: Vec<_> = data.iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["llama-3.2-1b", "org/repo-GGUF:Q4_K_M"]);
    assert_eq!(data[0]["object"], "model");
    assert_eq!(data[0]["owned_by"], "ai4all");
    assert!(data[0]["created"].as_i64().unwrap() > 0);
}

#[tokio::test]
async fn one_model_is_found_by_its_ref_raw_or_percent_encoded() {
    let mut l = local(true).await;
    for path in ["org/repo-GGUF:Q4_K_M", "org%2Frepo-GGUF:Q4_K_M"] {
        let call = get(&format!("{}/models/{path}", l.base));
        nodea_lists(&mut l, &["llama-3.2-1b", "org/repo-GGUF:Q4_K_M"], None).await;
        let r = call.await.unwrap();
        assert_eq!(r.status(), 200, "{path}");
        let model: Value = r.json().await.unwrap();
        assert_eq!(
            (model["id"].as_str(), model["object"].as_str()),
            (Some("org/repo-GGUF:Q4_K_M"), Some("model"))
        );
    }
}

#[tokio::test]
async fn a_model_the_organization_has_not_enabled_is_404() {
    let mut l = local(true).await;
    let call = get(&format!("{}/models/qwen-2.5", l.base));
    nodea_lists(&mut l, &["llama-3.2-1b"], None).await;
    let (status, e) = error_of(call.await.unwrap()).await;
    assert_eq!(
        (status, e["code"].as_str(), e["param"].as_str()),
        (404, Some("model_not_found"), Some("model"))
    );
}

#[tokio::test]
async fn a_models_refusal_from_nodea_keeps_its_status() {
    let mut l = local(true).await;
    let call = get(&format!("{}/models", l.base));
    let refused = LocalChatRefused {
        status: 403,
        message: "The local API is turned off.".into(),
        code: Some("local_api_off".into()),
        error_type: "permission_error".into(),
        ..Default::default()
    };
    nodea_lists(&mut l, &[], Some(refused)).await;
    let (status, e) = error_of(call.await.unwrap()).await;
    assert_eq!(
        (status, e["code"].as_str(), e["type"].as_str()),
        (403, Some("local_api_off"), Some("permission_error"))
    );
}

#[tokio::test]
async fn without_nodea_the_models_answer_is_503() {
    let l = local(false).await;
    let (status, e) = error_of(get(&format!("{}/models", l.base)).await.unwrap()).await;
    assert_eq!(
        (status, e["code"].as_str()),
        (503, Some("nodea_unreachable"))
    );
}

/// P2P project 2 §4.5, T18: "Direct only" never sends a request through
/// nodea; with no direct route it tries for up to 2 s, then answers 503
/// private_route_unavailable.
#[tokio::test]
async fn in_private_mode_a_request_with_no_route_is_refused_and_never_sent_to_nodea() {
    let mut l = local(true).await;
    l.rt.handle(P2pMessage::OrgPolicy(nodea_node::proto::OrgPolicy {
        private_data_plane: true,
        ..Default::default()
    }))
    .await;
    assert!(l.rt.private());
    assert_eq!(l.rt.private_refusals_last_hour(), 0);
    let started = std::time::Instant::now();
    let r = post(&l.url, Some(TOKEN))
        .json(&body(json!({})))
        .send()
        .await
        .unwrap();
    let (status, error) = error_of(r).await;
    assert_eq!(status, 503);
    assert_eq!(error["code"], "private_route_unavailable");
    assert!(
        started.elapsed() >= Duration::from_millis(1500),
        "it kept trying"
    );
    assert_eq!(
        l.rt.private_refusals_last_hour(),
        1,
        "the node page says so"
    );
    while let Ok(m) = l.rx.try_recv() {
        assert!(
            !matches!(m.msg, Some(Msg::LocalChatRequest(_))),
            "a private-mode request went to nodea"
        );
    }
}

#[tokio::test]
async fn leaving_private_mode_sends_requests_through_nodea_again() {
    let mut l = local(true).await;
    for private in [true, false] {
        l.rt.handle(P2pMessage::OrgPolicy(nodea_node::proto::OrgPolicy {
            private_data_plane: private,
            ..Default::default()
        }))
        .await;
    }
    let url = l.url.clone();
    let call = tokio::spawn(async move {
        post(&url, Some(TOKEN))
            .json(&body(json!({})))
            .send()
            .await
            .unwrap()
    });
    nodea_answers(&mut l, served(&["ok"])).await;
    assert_eq!(call.await.unwrap().status(), 200);
}

// POST /v1/embeddings (embeddings R9): the same gates, then one answer.

fn embed_url(l: &Local) -> String {
    l.url.replace("/chat/completions", "/embeddings")
}

/// Play nodea for an embeddings request: take the next LocalEmbeddingRequest
/// and answer it with `event`.
async fn nodea_embeds(
    l: &mut Local,
    event: nodea_node::proto::local_embedding_event::Event,
) -> nodea_node::proto::LocalEmbeddingRequest {
    let req = loop {
        let m = tokio::time::timeout(Duration::from_secs(5), l.rx.recv())
            .await
            .expect("a LocalEmbeddingRequest")
            .unwrap();
        if let Some(Msg::LocalEmbeddingRequest(r)) = m.msg {
            break r;
        }
    };
    l.rt.handle(P2pMessage::LocalEmbeddingEvent(
        nodea_node::proto::LocalEmbeddingEvent {
            request_id: req.request_id.clone(),
            event: Some(event),
        },
    ))
    .await;
    req
}

fn embedded(vectors: &[&[f32]]) -> nodea_node::proto::local_embedding_event::Event {
    nodea_node::proto::local_embedding_event::Event::Result(nodea_node::proto::EmbeddingResult {
        data: vectors
            .iter()
            .enumerate()
            .map(|(i, v)| nodea_node::proto::Embedding {
                index: i as u32,
                values: v.to_vec(),
            })
            .collect(),
        usage: Some(Usage {
            prompt_tokens: 6,
            completion_tokens: 0,
            cached_tokens: None,
            prompt_ms: None,
            decode_ms: None,
        }),
        ..Default::default()
    })
}

#[tokio::test]
async fn embed_requests_check_the_token_and_the_body() {
    let l = local(true).await;
    let url = embed_url(&l);
    let r = post(&url, None)
        .json(&json!({"model": "e", "input": "hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 401);
    let r = post(&url, Some(TOKEN))
        .json(&json!({"model": "e"}))
        .send()
        .await
        .unwrap();
    let (status, e) = error_of(r).await;
    assert_eq!((status, e["param"].as_str()), (400, Some("input")));
    assert_eq!(e["code"], "missing_required_parameter");
}

#[tokio::test]
async fn embed_requests_without_a_route_go_through_nodea() {
    let mut l = local(true).await;
    let url = embed_url(&l);
    let call = tokio::spawn(async move {
        post(&url, Some(TOKEN))
            .json(&json!({"model": "minilm", "input": ["a", "b"]}))
            .send()
            .await
            .unwrap()
    });
    let req = nodea_embeds(&mut l, embedded(&[&[0.6, 0.8], &[1.0, 0.0]])).await;
    assert_eq!(req.fallback_reason, "p2p_off");
    let sent: Value = serde_json::from_slice(&req.body).unwrap();
    assert_eq!(sent["input"], json!(["a", "b"]));

    let r = call.await.unwrap();
    assert_eq!(r.status(), 200);
    let answer: Value = r.json().await.unwrap();
    assert_eq!(answer["object"], "list");
    assert_eq!(answer["model"], "minilm");
    assert_eq!(answer["data"][1]["index"], 1);
    let first: Vec<f64> = serde_json::from_value(answer["data"][0]["embedding"].clone()).unwrap();
    assert!((first[0] - 0.6).abs() < 1e-6 && (first[1] - 0.8).abs() < 1e-6);
    assert_eq!(answer["usage"]["prompt_tokens"], 6);
    assert_eq!(answer["usage"]["total_tokens"], 6);
}

#[tokio::test]
async fn embed_answers_in_base64_when_asked() {
    use base64::Engine;
    let mut l = local(true).await;
    let url = embed_url(&l);
    let call = tokio::spawn(async move {
        post(&url, Some(TOKEN))
            .json(&json!({"model": "minilm", "input": "a", "encoding_format": "base64"}))
            .send()
            .await
            .unwrap()
    });
    nodea_embeds(&mut l, embedded(&[&[0.5, -1.0]])).await;
    let answer: Value = call.await.unwrap().json().await.unwrap();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(answer["data"][0]["embedding"].as_str().unwrap())
        .unwrap();
    let floats: Vec<f32> = bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(floats, vec![0.5, -1.0]);
}

#[tokio::test]
async fn embed_refusals_and_failures_keep_the_public_api_shape() {
    let mut l = local(true).await;
    for (event, status, code, param) in [
        (
            nodea_node::proto::local_embedding_event::Event::Refused(LocalChatRefused {
                status: 404,
                message: "The model 'x' does not exist.".into(),
                code: Some("model_not_found".into()),
                param: Some("model".into()),
                ..Default::default()
            }),
            404,
            "model_not_found",
            Some("model"),
        ),
        (
            nodea_node::proto::local_embedding_event::Event::Result(
                nodea_node::proto::EmbeddingResult {
                    error: Some("input 1 is too long".into()),
                    error_code: Some("input_too_long".into()),
                    error_index: Some(1),
                    ..Default::default()
                },
            ),
            400,
            "input_too_long",
            Some("input[1]"),
        ),
    ] {
        let url = embed_url(&l);
        let call = tokio::spawn(async move {
            post(&url, Some(TOKEN))
                .json(&json!({"model": "x", "input": ["a", "b"]}))
                .send()
                .await
                .unwrap()
        });
        nodea_embeds(&mut l, event).await;
        let (s, e) = error_of(call.await.unwrap()).await;
        assert_eq!(s, status);
        assert_eq!(e["code"], code);
        assert_eq!(e["param"].as_str(), param);
    }
}

#[tokio::test]
async fn embed_without_nodea_and_without_a_route_is_503() {
    let l = local(false).await;
    let r = post(&embed_url(&l), Some(TOKEN))
        .json(&json!({"model": "e", "input": "hi"}))
        .send()
        .await
        .unwrap();
    let (status, e) = error_of(r).await;
    assert_eq!((status, e["code"].as_str()), (503, Some("no_route")));
}

#[tokio::test]
async fn embed_in_private_mode_is_refused_and_never_sent_to_nodea() {
    let mut l = local(true).await;
    l.rt.handle(P2pMessage::OrgPolicy(nodea_node::proto::OrgPolicy {
        private_data_plane: true,
        ..Default::default()
    }))
    .await;
    let r = post(&embed_url(&l), Some(TOKEN))
        .json(&json!({"model": "e", "input": "hi"}))
        .send()
        .await
        .unwrap();
    let (status, e) = error_of(r).await;
    assert_eq!(
        (status, e["code"].as_str()),
        (503, Some("private_route_unavailable"))
    );
    assert_eq!(l.rt.private_refusals_last_hour(), 1);
    while let Ok(m) = l.rx.try_recv() {
        assert!(!matches!(m.msg, Some(Msg::LocalEmbeddingRequest(_))));
    }
}
