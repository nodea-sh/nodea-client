//! `infer/1` over real QUIC on loopback (P2P project 2 §4.2, §8): a requester
//! with a lease grant gets the provider's text and a receipt both sign; the
//! provider refuses while busy, for another model or lease, and a replay; a
//! cancel stops the generation; an allow entry can't open `infer/1`.
//! Generation is a fake: `cargo test` on macOS can't create a Metal device.

use nodea_inference::types::{GenerationOutcome, GenerationUsage, TokenUpdate};
use nodea_node::generations::Generations;
use nodea_node::infer::{self, GenFuture, Generator, InferError, InferHandler, ReceiptBox};
use nodea_node::model_manager::{ChatTurn, GenerationOptions};
use nodea_node::proto::{ChatCompletionRequest, ChatMessage, InferContext, Path};
use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::pki::{Clock, Trust};
use nodea_p2p::testing::{payload_scoped, unix_now, GrantKey, TestCa};
use nodea_p2p::{codes, receipt, AllowEntry, CandidateSource, Config, PeerLinks, PurposeLimits};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

const ORG: i64 = 7;
const P: &str = "dev-provider";
const R: &str = "dev-requester";
const MODEL: &str = "m-1";
const LEASE: &str = "lease-1";

#[derive(Default)]
struct FakeGen {
    busy: AtomicBool,
    loaded: Mutex<Option<String>>,
    tokens: Vec<&'static str>,
    delay: Duration,
    saw_cancel: AtomicBool,
}

impl Generator for FakeGen {
    fn busy(&self) -> bool {
        self.busy.load(Ordering::SeqCst)
    }

    fn loaded_model_ref(&self) -> Option<String> {
        self.loaded.lock().unwrap().clone()
    }

    fn generate<'a>(
        &'a self,
        turns: Vec<ChatTurn>,
        _options: GenerationOptions,
        cancel: CancellationToken,
        mut on_update: Box<dyn FnMut(TokenUpdate) -> Result<(), String> + Send + 'a>,
    ) -> GenFuture<'a> {
        Box::pin(async move {
            for t in &self.tokens {
                if cancel.is_cancelled() {
                    self.saw_cancel.store(true, Ordering::SeqCst);
                    return Ok(GenerationOutcome::Cancelled);
                }
                on_update(TokenUpdate {
                    text: t.to_string(),
                    ..Default::default()
                })?;
                tokio::time::sleep(self.delay).await;
            }
            on_update(TokenUpdate {
                is_last: true,
                is_final: true,
                finish_reason: Some("stop".into()),
                usage: Some(GenerationUsage {
                    prompt_tokens: 3 * turns.len() as u32,
                    completion_tokens: self.tokens.len() as u32,
                }),
                ..Default::default()
            })?;
            Ok(GenerationOutcome::Completed)
        })
    }
}

struct World {
    grants: GrantKey,
    requester: PeerLinks,
    requester_key: Arc<DeviceKey>,
    provider_key: Arc<DeviceKey>,
    provider: PeerLinks,
    gen: Arc<FakeGen>,
    receipts: ReceiptBox,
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

fn world(gen: FakeGen) -> World {
    let (ca, grants) = (TestCa::new(), GrantKey::new());
    let (provider, provider_key) = start(P, &ca, &grants);
    let (requester, requester_key) = start(R, &ca, &grants);
    gen.loaded
        .lock()
        .unwrap()
        .get_or_insert_with(|| MODEL.into());
    let gen = Arc::new(gen);
    let receipts = ReceiptBox::default();
    provider.on_stream(
        infer::PURPOSE,
        PurposeLimits {
            max_frame: infer::MAX_FRAME,
        },
        InferHandler::new(
            gen.clone(),
            Arc::new(Generations::new()),
            provider_key.clone(),
            P,
            receipts.clone(),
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
        provider,
        gen,
        receipts,
    }
}

fn tokens(words: &[&'static str]) -> FakeGen {
    FakeGen {
        tokens: words.to_vec(),
        ..Default::default()
    }
}

fn grant(w: &World, model: &str, lease: &str) -> Vec<u8> {
    let now = unix_now();
    w.grants.sign_payload(payload_scoped(
        ORG,
        R,
        P,
        infer::PURPOSE,
        now - 1,
        now + 60,
        &[("model", model), ("lease", lease)],
    ))
}

fn ctx(request_id: &str) -> InferContext {
    InferContext {
        request_id: request_id.into(),
        lease_id: LEASE.into(),
        model_ref: MODEL.into(),
    }
}

fn chat() -> ChatCompletionRequest {
    ChatCompletionRequest {
        messages: vec![ChatMessage {
            role: "user".into(),
            content: "hello".into(),
            ..Default::default()
        }],
        ..Default::default()
    }
}

async fn ask(
    w: &World,
    grant: Vec<u8>,
    ctx: InferContext,
    chat: &ChatCompletionRequest,
    cancel: CancellationToken,
) -> (
    Result<Option<nodea_node::proto::UsageReceipt>, InferError>,
    Vec<String>,
    bool,
) {
    let mut texts = Vec::new();
    let mut last = false;
    let out = infer::request(
        &w.requester,
        &w.requester_key,
        P,
        grant,
        ctx,
        chat,
        |t| {
            texts.push(t.text.clone());
            last |= t.last;
        },
        cancel,
    )
    .await;
    (out, texts, last)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_granted_request_streams_and_ends_with_a_receipt_both_sign() {
    let w = world(tokens(&["Hel", "lo", "!"]));
    let (out, texts, last) = ask(
        &w,
        grant(&w, MODEL, LEASE),
        ctx("req-1"),
        &chat(),
        CancellationToken::new(),
    )
    .await;
    let r = out.unwrap().expect("a receipt");
    assert_eq!(texts.concat(), "Hello!");
    assert!(last);
    assert_eq!((r.prompt_tokens, r.completion_tokens), (3, 3));
    assert_eq!(
        (
            r.request_id.as_str(),
            r.lease_id.as_str(),
            r.model_ref.as_str()
        ),
        ("req-1", LEASE, MODEL)
    );
    assert_eq!(r.provider_device_id, P);
    assert_eq!(r.path, Path::DirectLan as i32);
    assert!(receipt::provider_signed(&r, w.provider_key.spki_der()));
    assert!(receipt::requester_signed(&r, w.requester_key.spki_der()));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_provider_keeps_its_signed_copy_for_the_report() {
    let w = world(tokens(&["a"]));
    let _ = ask(
        &w,
        grant(&w, MODEL, LEASE),
        ctx("req-1"),
        &chat(),
        CancellationToken::new(),
    )
    .await;
    let mut kept = Vec::new();
    for _ in 0..50 {
        kept = w.receipts.take();
        if !kept.is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(kept.len(), 1);
    assert!(receipt::provider_signed(
        &kept[0],
        w.provider_key.spki_der()
    ));
    assert!(kept[0].requester_sig.is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_busy_provider_refuses_with_overloaded() {
    let w = world(tokens(&["a"]));
    w.gen.busy.store(true, Ordering::SeqCst);
    let (out, _, _) = ask(
        &w,
        grant(&w, MODEL, LEASE),
        ctx("req-1"),
        &chat(),
        CancellationToken::new(),
    )
    .await;
    assert_eq!(out.unwrap_err(), InferError::Busy);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_provider_without_the_model_loaded_refuses_its_scope() {
    let w = world(tokens(&["a"]));
    *w.gen.loaded.lock().unwrap() = Some("another-model".into());
    let (out, _, _) = ask(
        &w,
        grant(&w, MODEL, LEASE),
        ctx("req-1"),
        &chat(),
        CancellationToken::new(),
    )
    .await;
    assert_eq!(out.unwrap_err(), InferError::Refused(codes::SCOPE_REFUSED));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_grant_for_another_model_or_lease_is_refused() {
    let w = world(tokens(&["a"]));
    for g in [grant(&w, "m-2", LEASE), grant(&w, MODEL, "lease-2")] {
        let (out, _, _) = ask(&w, g, ctx("req-1"), &chat(), CancellationToken::new()).await;
        assert_eq!(out.unwrap_err(), InferError::Refused(codes::SCOPE_REFUSED));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_replayed_request_id_is_refused() {
    let w = world(tokens(&["a"]));
    let g = grant(&w, MODEL, LEASE);
    let (first, _, _) = ask(
        &w,
        g.clone(),
        ctx("req-1"),
        &chat(),
        CancellationToken::new(),
    )
    .await;
    assert!(first.is_ok());
    let (again, _, _) = ask(&w, g, ctx("req-1"), &chat(), CancellationToken::new()).await;
    assert_eq!(
        again.unwrap_err(),
        InferError::Refused(codes::SCOPE_REFUSED)
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cancel_stops_the_generation_and_the_stream_still_ends_with_a_receipt() {
    let mut gen = tokens(&["a"; 200]);
    gen.delay = Duration::from_millis(10);
    let w = world(gen);
    let cancel = CancellationToken::new();
    let stop = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        stop.cancel();
    });
    let (out, texts, last) = ask(&w, grant(&w, MODEL, LEASE), ctx("req-1"), &chat(), cancel).await;
    assert!(last, "the provider ends with a last frame");
    assert!(texts.len() < 200);
    assert!(w.gen.saw_cancel.load(Ordering::SeqCst));
    assert!(out.unwrap().is_some());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_without_messages_gets_an_error_frame_then_a_receipt() {
    let w = world(tokens(&["a"]));
    let mut texts_err = None;
    let out = infer::request(
        &w.requester,
        &w.requester_key,
        P,
        grant(&w, MODEL, LEASE),
        ctx("req-1"),
        &ChatCompletionRequest::default(),
        |t| {
            if t.last {
                texts_err = t.error_code.clone();
            }
        },
        CancellationToken::new(),
    )
    .await;
    assert_eq!(texts_err.as_deref(), Some("invalid_request"));
    assert_eq!(out.unwrap().unwrap().completion_tokens, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_allow_entry_cannot_open_infer() {
    let w = world(tokens(&["a"]));
    let _entry = w.provider.allow_peer(AllowEntry {
        peer_spki_sha256: w.requester.spki_sha256(),
        peer_device_id: R.into(),
        purpose: infer::PURPOSE.into(),
        context_match: vec![],
        holder: "test".into(),
    });
    use prost::Message;
    let refused = w
        .requester
        .open_stream(P, infer::PURPOSE, ctx("req-1").encode_to_vec())
        .await;
    assert!(matches!(
        refused,
        Err(nodea_p2p::LinkError::Refused { code, .. }) if code == codes::NOT_ALLOWED
    ));
}
