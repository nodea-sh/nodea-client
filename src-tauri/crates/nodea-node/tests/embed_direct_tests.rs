//! `embed/1` over loopback: a granted embeddings request is answered with one
//! EmbeddingResult and a receipt both sides sign; a busy model is overloaded,
//! a chat model or another lease is refused, a replay is refused.

use nodea_inference::{EmbedError, Embeddings};
use nodea_node::embed_direct::{self, EmbedFuture, EmbedHandler, Embedder};
use nodea_node::generations::Generations;
use nodea_node::infer::{InferError, ReceiptBox};
use nodea_node::proto::{EmbeddingRequest, InferContext, Path};
use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::pki::{Clock, Trust};
use nodea_p2p::testing::{payload_scoped, unix_now, GrantKey, TestCa};
use nodea_p2p::{codes, receipt, CandidateSource, Config, PeerLinks, PurposeLimits};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const ORG: i64 = 7;
const P: &str = "dev-provider";
const R: &str = "dev-requester";
const MODEL: &str = "embed-1";
const LEASE: &str = "lease-1";

/// Embeds each input as [len, 1] (before normalising), 2 tokens an input.
#[derive(Default)]
struct FakeEmbedder {
    busy: AtomicBool,
}

impl Embedder for FakeEmbedder {
    fn busy(&self, _model_ref: &str) -> bool {
        self.busy.load(Ordering::SeqCst)
    }

    fn embedding_model_refs(&self) -> Vec<String> {
        vec![MODEL.to_string()]
    }

    fn embed<'a>(
        &'a self,
        _model_ref: &'a str,
        inputs: Vec<String>,
        _dimensions: Option<u32>,
    ) -> EmbedFuture<'a> {
        Box::pin(async move {
            if let Some(i) = inputs.iter().position(|s| s.len() > 10) {
                return Err(EmbedError {
                    code: "input_too_long",
                    message: "too long".into(),
                    index: Some(i as u32),
                });
            }
            Ok(Embeddings {
                prompt_tokens: 2 * inputs.len() as u32,
                vectors: inputs.iter().map(|s| vec![s.len() as f32, 1.0]).collect(),
            })
        })
    }
}

struct World {
    grants: GrantKey,
    requester: PeerLinks,
    requester_key: Arc<DeviceKey>,
    provider_key: Arc<DeviceKey>,
    _provider: PeerLinks,
    embedder: Arc<FakeEmbedder>,
}

fn start(id: &str, ca: &TestCa, grants: &GrantKey) -> (PeerLinks, Arc<DeviceKey>) {
    let mut cfg = Config::new(id);
    cfg.bind = "127.0.0.1:0".parse().unwrap();
    let key = Arc::new(DeviceKey::ephemeral());
    let links = PeerLinks::start(cfg, key.clone()).unwrap();
    let cert = ca.issue_now(&key, id, ORG);
    let trust = Trust::new(
        id,
        &key,
        cert,
        vec![ca.root_der.clone()],
        vec![grants.entry()],
        Clock::System,
    )
    .unwrap();
    links.set_trust(Some(trust)).unwrap();
    (links, key)
}

fn world() -> World {
    let (ca, grants) = (TestCa::new(), GrantKey::new());
    let (provider, provider_key) = start(P, &ca, &grants);
    let (requester, requester_key) = start(R, &ca, &grants);
    let embedder = Arc::new(FakeEmbedder::default());
    provider.on_stream(
        embed_direct::PURPOSE,
        PurposeLimits {
            max_frame: embed_direct::MAX_FRAME,
        },
        EmbedHandler::new(
            embedder.clone(),
            Arc::new(Generations::new()),
            provider_key.clone(),
            P,
            ReceiptBox::default(),
        ),
    );
    requester.add_candidates(
        P,
        CandidateSource::Lease,
        vec![provider.local_addr().unwrap()],
        provider.spki_sha256(),
    );
    World {
        grants,
        requester,
        requester_key,
        provider_key,
        _provider: provider,
        embedder,
    }
}

fn grant(w: &World, purpose: &str, model: &str, lease: &str) -> Vec<u8> {
    let now = unix_now();
    w.grants.sign_payload(payload_scoped(
        ORG,
        R,
        P,
        purpose,
        now - 1,
        now + 60,
        &[("model", model), ("lease", lease)],
    ))
}

fn ctx(model: &str, request_id: &str) -> InferContext {
    InferContext {
        request_id: request_id.into(),
        lease_id: LEASE.into(),
        model_ref: model.into(),
    }
}

fn request(inputs: &[&str]) -> EmbeddingRequest {
    EmbeddingRequest {
        model_key: MODEL.into(),
        inputs: inputs.iter().map(|s| s.to_string()).collect(),
        dimensions: None,
    }
}

async fn ask(
    w: &World,
    grant: Vec<u8>,
    ctx: InferContext,
    inputs: &[&str],
) -> Result<
    (
        nodea_node::proto::EmbeddingResult,
        Option<nodea_node::proto::UsageReceipt>,
    ),
    InferError,
> {
    embed_direct::request(
        &w.requester,
        &w.requester_key,
        P,
        grant,
        ctx,
        &request(inputs),
    )
    .await
}

#[tokio::test(flavor = "multi_thread")]
async fn embed_a_granted_request_is_answered_with_a_receipt_both_sign() {
    let w = world();
    let (result, receipt) = ask(
        &w,
        grant(&w, embed_direct::PURPOSE, MODEL, LEASE),
        ctx(MODEL, "req-1"),
        &["ab", "abcd"],
    )
    .await
    .unwrap();
    assert_eq!(result.request_id, "req-1");
    assert_eq!(result.error, None);
    let vectors: Vec<_> = result
        .data
        .iter()
        .map(|e| (e.index, e.values.clone()))
        .collect();
    assert_eq!(vectors, [(0, vec![2.0, 1.0]), (1, vec![4.0, 1.0])]);
    assert_eq!(result.usage.unwrap().prompt_tokens, 4);
    let r = receipt.expect("a receipt");
    assert_eq!((r.prompt_tokens, r.completion_tokens), (4, 0));
    assert_eq!(
        (
            r.request_id.as_str(),
            r.lease_id.as_str(),
            r.model_ref.as_str()
        ),
        ("req-1", LEASE, MODEL)
    );
    assert_eq!(r.path, Path::DirectLan as i32);
    assert!(receipt::provider_signed(&r, w.provider_key.spki_der()));
    assert!(receipt::requester_signed(&r, w.requester_key.spki_der()));
}

#[tokio::test(flavor = "multi_thread")]
async fn embed_a_refusal_comes_back_as_the_result_with_its_index() {
    let w = world();
    let (result, receipt) = ask(
        &w,
        grant(&w, embed_direct::PURPOSE, MODEL, LEASE),
        ctx(MODEL, "req-1"),
        &["short", "far longer than ten"],
    )
    .await
    .unwrap();
    assert_eq!(result.error_code.as_deref(), Some("input_too_long"));
    assert_eq!(result.error_index, Some(1));
    assert!(result.data.is_empty());
    // Nothing was embedded, so nothing is billed.
    assert_eq!(receipt.unwrap().prompt_tokens, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn embed_a_busy_model_is_overloaded() {
    let w = world();
    w.embedder.busy.store(true, Ordering::SeqCst);
    let out = ask(
        &w,
        grant(&w, embed_direct::PURPOSE, MODEL, LEASE),
        ctx(MODEL, "req-1"),
        &["a"],
    )
    .await;
    assert_eq!(out.unwrap_err(), InferError::Busy);
}

#[tokio::test(flavor = "multi_thread")]
async fn embed_a_grant_for_another_model_lease_or_purpose_is_refused() {
    let w = world();
    // A model that is not a resident embedding model (a chat model, say).
    let out = ask(
        &w,
        grant(&w, embed_direct::PURPOSE, "chat-1", LEASE),
        ctx("chat-1", "req-1"),
        &["a"],
    )
    .await;
    assert_eq!(out.unwrap_err(), InferError::Refused(codes::SCOPE_REFUSED));
    // The grant names another lease than the stream.
    let out = ask(
        &w,
        grant(&w, embed_direct::PURPOSE, MODEL, "other"),
        ctx(MODEL, "req-2"),
        &["a"],
    )
    .await;
    assert_eq!(out.unwrap_err(), InferError::Refused(codes::SCOPE_REFUSED));
    // An infer/1 grant does not open embed/1.
    let out = ask(
        &w,
        grant(&w, nodea_node::infer::PURPOSE, MODEL, LEASE),
        ctx(MODEL, "req-3"),
        &["a"],
    )
    .await;
    assert!(matches!(out, Err(InferError::Refused(_))), "{out:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn embed_a_replayed_request_id_is_refused() {
    let w = world();
    let g = grant(&w, embed_direct::PURPOSE, MODEL, LEASE);
    ask(&w, g.clone(), ctx(MODEL, "req-1"), &["a"])
        .await
        .unwrap();
    let again = ask(&w, g, ctx(MODEL, "req-1"), &["a"]).await;
    assert_eq!(
        again.unwrap_err(),
        InferError::Refused(codes::SCOPE_REFUSED)
    );
}
