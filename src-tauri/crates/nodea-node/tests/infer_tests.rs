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
    /// More resident models, next to `loaded`.
    also_loaded: Vec<&'static str>,
    tokens: Vec<&'static str>,
    delay: Duration,
    saw_cancel: AtomicBool,
    /// Requests the model runs at once; 0 means the default, one.
    lanes: usize,
}

impl Generator for FakeGen {
    fn busy(&self, _model_ref: &str) -> bool {
        self.busy.load(Ordering::SeqCst)
    }

    fn lanes(&self, _model_ref: &str) -> usize {
        self.lanes.max(1)
    }

    fn loaded_model_refs(&self) -> Vec<String> {
        let loaded = self.loaded.lock().unwrap().clone();
        loaded
            .into_iter()
            .chain(self.also_loaded.iter().map(|m| m.to_string()))
            .collect()
    }

    fn generate<'a>(
        &'a self,
        _model_ref: &'a str,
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
                    cached_tokens: Some(2),
                    prompt_ms: Some(30),
                    decode_ms: Some(70),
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
    ctx_for(MODEL, request_id)
}

fn ctx_for(model: &str, request_id: &str) -> InferContext {
    InferContext {
        request_id: request_id.into(),
        lease_id: LEASE.into(),
        model_ref: model.into(),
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
        (r.cached_tokens, r.prompt_ms, r.decode_ms),
        (Some(2), Some(30), Some(70)),
        "the engine's timings, signed with the rest"
    );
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
async fn multi_model_a_grant_for_any_resident_is_accepted_and_another_is_refused() {
    let w = world(FakeGen {
        also_loaded: vec!["m-2"],
        ..tokens(&["a"])
    });
    for (i, model) in [MODEL, "m-2"].into_iter().enumerate() {
        let (out, texts, last) = ask(
            &w,
            grant(&w, model, LEASE),
            ctx_for(model, &format!("req-{i}")),
            &chat(),
            CancellationToken::new(),
        )
        .await;
        let r = out
            .unwrap_or_else(|e| panic!("{model}: {e:?}"))
            .expect("a receipt");
        assert_eq!(r.model_ref, model);
        assert_eq!(texts.concat(), "a");
        assert!(last);
    }
    let (out, _, _) = ask(
        &w,
        grant(&w, "m-3", LEASE),
        ctx_for("m-3", "req-3"),
        &chat(),
        CancellationToken::new(),
    )
    .await;
    assert_eq!(out.unwrap_err(), InferError::Refused(codes::SCOPE_REFUSED));
}

#[tokio::test(flavor = "multi_thread")]
async fn multi_model_the_busy_model_is_overloaded_while_the_other_serves() {
    let mut gen = FakeGen {
        also_loaded: vec!["m-2"],
        ..tokens(&["a"; 100])
    };
    gen.delay = Duration::from_millis(20);
    let w = Arc::new(world(gen));
    // A long generation on MODEL, still running for the two below.
    let long = tokio::spawn({
        let w = w.clone();
        async move {
            let g = grant(&w, MODEL, LEASE);
            ask(&w, g, ctx("long"), &chat(), CancellationToken::new()).await
        }
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!long.is_finished());

    let (busy, _, _) = ask(
        &w,
        grant(&w, MODEL, LEASE),
        ctx("again"),
        &chat(),
        CancellationToken::new(),
    )
    .await;
    assert_eq!(busy.unwrap_err(), InferError::Busy);

    let (other, texts, last) = ask(
        &w,
        grant(&w, "m-2", LEASE),
        ctx_for("m-2", "other"),
        &chat(),
        CancellationToken::new(),
    )
    .await;
    assert!(other.unwrap().is_some(), "the other model served");
    assert_eq!(texts.concat(), "a".repeat(100));
    assert!(last);

    let (out, _, last) = long.await.unwrap();
    assert!(out.is_ok());
    assert!(last);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_with_lanes_serves_that_many_direct_requests_at_once() {
    let gen = FakeGen {
        lanes: 2,
        delay: Duration::from_millis(20),
        ..tokens(&["a"; 50])
    };
    let w = Arc::new(world(gen));
    let long = |id: &'static str| {
        let w = w.clone();
        tokio::spawn(async move {
            let g = grant(&w, MODEL, LEASE);
            ask(&w, g, ctx(id), &chat(), CancellationToken::new()).await
        })
    };
    let (first, second) = (long("first"), long("second"));
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!first.is_finished() && !second.is_finished());

    let (third, _, _) = ask(
        &w,
        grant(&w, MODEL, LEASE),
        ctx("third"),
        &chat(),
        CancellationToken::new(),
    )
    .await;
    assert_eq!(third.unwrap_err(), InferError::Busy, "both lanes are taken");

    for served in [first, second] {
        let (out, texts, last) = served.await.unwrap();
        assert!(out.unwrap().is_some());
        assert_eq!(texts.concat(), "a".repeat(50));
        assert!(last);
    }
    let (again, _, _) = ask(
        &w,
        grant(&w, MODEL, LEASE),
        ctx("again"),
        &chat(),
        CancellationToken::new(),
    )
    .await;
    assert!(again.unwrap().is_some(), "a lane is free again");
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

// The runtime (`P2pRuntime`): a node that serves inference registers infer/1
// when its link starts and reports its receipts to the backend (§8).

mod runtime {
    use super::*;
    use nodea_node::p2p::{P2pOptions, P2pRuntime};
    use nodea_node::proto::{
        stream_events_request::Msg, DeviceCert, DiscoveryKey, GrantKey as GrantKeyMsg,
        StreamEventsRequest, UsageReceipt,
    };
    use nodea_node::protocol::P2pMessage;
    use tokio::sync::mpsc;

    fn options() -> P2pOptions {
        let mut opts = P2pOptions {
            mdns: false,
            ..P2pOptions::default()
        };
        opts.receipt_every = Duration::from_millis(100);
        opts
    }

    async fn receipts(rx: &mut mpsc::Receiver<StreamEventsRequest>) -> Vec<UsageReceipt> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let m = tokio::time::timeout_at(deadline, rx.recv())
                .await
                .expect("timed out waiting for UsageReceipts")
                .expect("outbox closed");
            if let Some(Msg::UsageReceipts(u)) = m.msg {
                return u.receipts;
            }
        }
    }

    async fn start_link(rt: &P2pRuntime) {
        rt.handle(P2pMessage::DiscoveryKey(DiscoveryKey {
            key: vec![3; 32],
            key_id: 1,
            ..Default::default()
        }))
        .await;
    }

    /// A runtime serving `gen` with its link up, a requester that can reach
    /// it, and a grant for the requester.
    struct Serving {
        _rt: P2pRuntime,
        key: Arc<DeviceKey>,
        requester: PeerLinks,
        requester_key: Arc<DeviceKey>,
        grant: Vec<u8>,
        _session: nodea_node::p2p::SessionGuard,
    }

    async fn serving(gen: FakeGen) -> (Serving, mpsc::Receiver<StreamEventsRequest>) {
        let (ca, grants) = (TestCa::new(), GrantKey::new());
        let key = Arc::new(DeviceKey::ephemeral());
        let rt = P2pRuntime::new(P, Some(key.clone()), options());
        gen.loaded
            .lock()
            .unwrap()
            .get_or_insert_with(|| MODEL.into());
        rt.serve_inference(Arc::new(gen), Arc::new(Generations::new()));
        let (tx, rx) = mpsc::channel(1024);
        let _session = rt.session(tx).await;
        start_link(&rt).await;
        let (kid, spki_der) = grants.entry();
        rt.handle(P2pMessage::DeviceCert(DeviceCert {
            cert_der: ca.issue_now(&key, P, ORG),
            ca_roots_der: vec![ca.root_der.clone()],
            grant_keys: vec![GrantKeyMsg { kid, spki_der }],
            server_time_ms: unix_now() * 1000,
            extra_signatures: vec![],
            error: String::new(),
        }))
        .await;

        let (requester, requester_key) = start(R, &ca, &grants);
        let port = rt.links().await.unwrap().local_addr().unwrap().port();
        requester.add_candidates(
            P,
            CandidateSource::Lease,
            vec![([127, 0, 0, 1], port).into()],
            key.spki_sha256(),
        );
        let now = unix_now();
        let grant = grants.sign_payload(payload_scoped(
            ORG,
            R,
            P,
            infer::PURPOSE,
            now - 1,
            now + 60,
            &[("model", MODEL), ("lease", LEASE)],
        ));
        let s = Serving {
            _rt: rt,
            key,
            requester,
            requester_key,
            grant,
            _session,
        };
        (s, rx)
    }

    async fn ask_runtime(s: &Serving, request_id: &str) -> (UsageReceipt, String) {
        let mut text = String::new();
        let got = infer::request(
            &s.requester,
            &s.requester_key,
            P,
            s.grant.clone(),
            ctx(request_id),
            &chat(),
            |t| text.push_str(&t.text),
            CancellationToken::new(),
        )
        .await
        .unwrap()
        .unwrap();
        (got, text)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_serving_runtime_answers_infer_and_reports_the_receipt() {
        let (s, mut rx) = serving(tokens(&["hi"])).await;
        let (got, text) = ask_runtime(&s, "req-1").await;
        assert_eq!(text, "hi");

        let reported = receipts(&mut rx).await;
        assert_eq!(reported.len(), 1);
        assert_eq!(reported[0].request_id, got.request_id);
        assert!(receipt::provider_signed(&reported[0], s.key.spki_der()));
    }

    async fn direct_load(rx: &mut mpsc::Receiver<StreamEventsRequest>) -> Vec<(String, u32)> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let m = tokio::time::timeout_at(deadline, rx.recv())
                .await
                .expect("timed out waiting for DirectLoad")
                .expect("outbox closed");
            if let Some(Msg::DirectLoad(d)) = m.msg {
                return d
                    .models
                    .into_iter()
                    .map(|m| (m.model_ref, m.running))
                    .collect();
            }
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_serving_runtime_reports_its_direct_requests_while_they_run_and_when_they_end() {
        let (s, mut rx) = serving(FakeGen {
            delay: Duration::from_millis(50),
            ..tokens(&["a"; 20])
        })
        .await;
        let s = Arc::new(s);
        let running = tokio::spawn({
            let s = s.clone();
            async move { ask_runtime(&s, "long").await }
        });
        assert_eq!(direct_load(&mut rx).await, vec![(MODEL.to_string(), 1)]);
        let (_, text) = running.await.unwrap();
        assert_eq!(text, "a".repeat(20));
        assert_eq!(direct_load(&mut rx).await, vec![], "none run now");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn receipts_kept_without_the_backend_go_out_with_the_next_session() {
        let rt = P2pRuntime::new(P, Some(Arc::new(DeviceKey::ephemeral())), options());
        let (tx, _rx) = mpsc::channel(1024);
        let session = rt.session(tx).await;
        start_link(&rt).await;
        drop(session);
        rt.receipts().push(UsageReceipt {
            request_id: "kept".into(),
            ..Default::default()
        });
        tokio::time::sleep(Duration::from_millis(300)).await;

        let (tx, mut rx) = mpsc::channel(1024);
        let _session = rt.session(tx).await;
        let reported = receipts(&mut rx).await;
        assert_eq!(reported.len(), 1);
        assert_eq!(reported[0].request_id, "kept");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn receipts_reported_on_a_stream_that_then_ends_go_out_again_on_the_next() {
        // A backend cut off silently: the report is written to a stream that
        // never delivers it, and only the keepalive notices.
        let rt = P2pRuntime::new(P, Some(Arc::new(DeviceKey::ephemeral())), options());
        let (tx, mut rx) = mpsc::channel(1024);
        let session = rt.session(tx).await;
        start_link(&rt).await;
        rt.receipts().push(UsageReceipt {
            request_id: "lost".into(),
            ..Default::default()
        });
        assert_eq!(receipts(&mut rx).await[0].request_id, "lost");
        drop(session);

        let (tx, mut rx) = mpsc::channel(1024);
        let _session = rt.session(tx).await;
        let reported = receipts(&mut rx).await;
        assert_eq!(reported.len(), 1);
        assert_eq!(reported[0].request_id, "lost");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn receipts_go_out_when_a_lease_ends_without_waiting_for_the_tick() {
        use nodea_node::proto::{LeaseTarget, LeaseWithdraw, RouteLease, ServingUnit};
        let mut opts = options();
        opts.receipt_every = Duration::from_secs(3600);
        let rt = P2pRuntime::new(R, Some(Arc::new(DeviceKey::ephemeral())), opts);
        let (tx, mut rx) = mpsc::channel(1024);
        let _session = rt.session(tx).await;
        start_link(&rt).await;
        let lease = |id: &str| {
            P2pMessage::RouteLease(RouteLease {
                lease_id: id.into(),
                model_ref: MODEL.into(),
                units: vec![ServingUnit {
                    targets: vec![LeaseTarget {
                        device_id: P.into(),
                        ..Default::default()
                    }],
                    ..Default::default()
                }],
                expires_at_ms: (unix_now() as i64 + 60) * 1000,
                ..Default::default()
            })
        };
        let keep = |id: &str| {
            rt.receipts().push(UsageReceipt {
                request_id: id.into(),
                ..Default::default()
            })
        };
        // The interval's first tick fires at once; let it pass.
        tokio::time::sleep(Duration::from_millis(200)).await;
        while rx.try_recv().is_ok() {}

        rt.handle(lease("L1")).await;
        keep("on-L1");
        rt.handle(lease("L2")).await; // L1 ended: replaced
        assert_eq!(receipts(&mut rx).await[0].request_id, "on-L1");

        keep("on-L2");
        rt.handle(P2pMessage::LeaseWithdraw(LeaseWithdraw {
            lease_id: "L2".into(),
            model_ref: MODEL.into(),
            reason: "no_unit".into(),
        }))
        .await;
        assert_eq!(receipts(&mut rx).await[0].request_id, "on-L2");
    }

    // The requester's route leases (§4.1): `route` asks for a lease on the
    // first request, uses the primary unit and fails over to the next.

    struct Rt {
        rt: P2pRuntime,
        key: Arc<DeviceKey>,
        rx: mpsc::Receiver<StreamEventsRequest>,
        _session: nodea_node::p2p::SessionGuard,
    }

    async fn certified(id: &str, ca: &TestCa, grants: &GrantKey, gen: Option<FakeGen>) -> Rt {
        let key = Arc::new(DeviceKey::ephemeral());
        let rt = P2pRuntime::new(id, Some(key.clone()), options());
        if let Some(gen) = gen {
            gen.loaded
                .lock()
                .unwrap()
                .get_or_insert_with(|| MODEL.into());
            rt.serve_inference(Arc::new(gen), Arc::new(Generations::new()));
        }
        let (tx, rx) = mpsc::channel(1024);
        let session = rt.session(tx).await;
        start_link(&rt).await;
        let (kid, spki_der) = grants.entry();
        rt.handle(P2pMessage::DeviceCert(DeviceCert {
            cert_der: ca.issue_now(&key, id, ORG),
            ca_roots_der: vec![ca.root_der.clone()],
            grant_keys: vec![GrantKeyMsg { kid, spki_der }],
            server_time_ms: unix_now() * 1000,
            extra_signatures: vec![],
            error: String::new(),
        }))
        .await;
        Rt {
            rt,
            key,
            rx,
            _session: session,
        }
    }

    /// The lease nodea would send `R` for these providers, in rank order.
    async fn route_lease(grants: &GrantKey, providers: &[&Rt], ids: &[&str]) -> P2pMessage {
        let now = unix_now();
        let mut units = Vec::new();
        for (p, id) in providers.iter().zip(ids) {
            let port = p.rt.links().await.unwrap().local_addr().unwrap().port();
            units.push(nodea_node::proto::ServingUnit {
                targets: vec![nodea_node::proto::LeaseTarget {
                    device_id: id.to_string(),
                    candidates: vec![nodea_node::proto::Candidate {
                        ip: "127.0.0.1".into(),
                        port: port as u32,
                        prefix_len: 8,
                        kind: 0,
                    }],
                    spki_sha256: p.key.spki_sha256().to_vec(),
                    grant: grants.sign_payload(payload_scoped(
                        ORG,
                        R,
                        id,
                        infer::PURPOSE,
                        now - 1,
                        now + 60,
                        &[("model", MODEL), ("lease", LEASE)],
                    )),
                    ..Default::default()
                }],
                ..Default::default()
            });
        }
        P2pMessage::RouteLease(nodea_node::proto::RouteLease {
            lease_id: LEASE.into(),
            model_ref: MODEL.into(),
            units,
            expires_at_ms: (now + 60) * 1000,
            ..Default::default()
        })
    }

    async fn next_msg<T>(
        rx: &mut mpsc::Receiver<StreamEventsRequest>,
        mut pick: impl FnMut(Msg) -> Option<T>,
    ) -> T {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let m = tokio::time::timeout_at(deadline, rx.recv())
                .await
                .expect("timed out waiting for a message")
                .expect("outbox closed");
            if let Some(found) = m.msg.and_then(&mut pick) {
                return found;
            }
        }
    }

    fn lease_request(m: Msg) -> Option<nodea_node::proto::LeaseRequest> {
        match m {
            Msg::LeaseRequest(r) => Some(r),
            _ => None,
        }
    }

    fn spawn_route(rt: &P2pRuntime) -> tokio::task::JoinHandle<(nodea_node::p2p::Routed, String)> {
        let rt = rt.clone();
        tokio::spawn(async move {
            let mut text = String::new();
            let routed = rt
                .route(
                    MODEL,
                    &chat(),
                    |t| text.push_str(&t.text),
                    CancellationToken::new(),
                )
                .await;
            (routed, text)
        })
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_first_request_asks_for_a_lease_and_is_served_by_its_primary() {
        let (ca, grants) = (TestCa::new(), GrantKey::new());
        let mut p = certified(P, &ca, &grants, Some(tokens(&["Hel", "lo"]))).await;
        let mut r = certified(R, &ca, &grants, None).await;

        let routing = spawn_route(&r.rt);
        let asked = next_msg(&mut r.rx, lease_request).await;
        assert_eq!(
            (asked.model_ref.as_str(), asked.reason.as_str()),
            (MODEL, "first_request")
        );
        r.rt.handle(route_lease(&grants, &[&p], &[P]).await).await;

        let (routed, text) = routing.await.unwrap();
        assert_eq!(text, "Hello");
        let nodea_node::p2p::Routed::Served { provider, receipt } = routed else {
            panic!("expected Served, got {routed:?}");
        };
        assert_eq!(provider, P);
        assert!(receipt::requester_signed(
            &receipt.unwrap(),
            r.key.spki_der()
        ));

        let interest = next_msg(&mut r.rx, |m| match m {
            Msg::LeaseInterest(i) => Some(i.model_refs),
            _ => None,
        })
        .await;
        assert_eq!(interest, [MODEL]);
        let theirs = receipts(&mut r.rx).await;
        assert!(receipt::requester_signed(&theirs[0], r.key.spki_der()));
        let ours = receipts(&mut p.rx).await;
        assert_eq!(ours[0].request_id, theirs[0].request_id);

        // The lease is held now: the next request does not ask again.
        let (again, _) = spawn_route(&r.rt).await.unwrap();
        assert!(matches!(again, nodea_node::p2p::Routed::Served { .. }));
        let asked_again = tokio::time::timeout(Duration::from_millis(300), async {
            next_msg(&mut r.rx, lease_request).await
        })
        .await;
        assert!(
            asked_again.is_err(),
            "no LeaseRequest while the lease holds"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_busy_primary_fails_over_to_the_next_unit_and_says_so() {
        const P2: &str = "dev-provider-2";
        let (ca, grants) = (TestCa::new(), GrantKey::new());
        let busy = tokens(&["no"]);
        busy.busy.store(true, Ordering::SeqCst);
        let p = certified(P, &ca, &grants, Some(busy)).await;
        let p2 = certified(P2, &ca, &grants, Some(tokens(&["yes"]))).await;
        let mut r = certified(R, &ca, &grants, None).await;

        let routing = spawn_route(&r.rt);
        next_msg(&mut r.rx, lease_request).await;
        r.rt.handle(route_lease(&grants, &[&p, &p2], &[P, P2]).await)
            .await;

        let (routed, text) = routing.await.unwrap();
        assert_eq!(text, "yes");
        assert!(
            matches!(routed, nodea_node::p2p::Routed::Served { ref provider, .. } if provider == P2)
        );
        let switch = next_msg(&mut r.rx, lease_request).await;
        assert_eq!(switch.reason, "primary_busy");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn every_unit_busy_falls_back_without_streaming() {
        let (ca, grants) = (TestCa::new(), GrantKey::new());
        let busy = tokens(&["no"]);
        busy.busy.store(true, Ordering::SeqCst);
        let p = certified(P, &ca, &grants, Some(busy)).await;
        let mut r = certified(R, &ca, &grants, None).await;

        let routing = spawn_route(&r.rt);
        next_msg(&mut r.rx, lease_request).await;
        r.rt.handle(route_lease(&grants, &[&p], &[P]).await).await;
        let (routed, text) = routing.await.unwrap();
        assert!(text.is_empty());
        assert!(
            matches!(routed, nodea_node::p2p::Routed::Fallback(ref why) if why == "primary_busy")
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_refused_lease_falls_back_at_once_with_its_reason() {
        let (ca, grants) = (TestCa::new(), GrantKey::new());
        let mut r = certified(R, &ca, &grants, None).await;
        let routing = spawn_route(&r.rt);
        next_msg(&mut r.rx, lease_request).await;
        let at = std::time::Instant::now();
        r.rt.handle(P2pMessage::LeaseWithdraw(
            nodea_node::proto::LeaseWithdraw {
                lease_id: String::new(),
                reason: "off".into(),
                model_ref: MODEL.into(),
            },
        ))
        .await;
        let (routed, _) = routing.await.unwrap();
        assert!(matches!(routed, nodea_node::p2p::Routed::Fallback(ref why) if why == "off"));
        assert!(at.elapsed() < Duration::from_millis(500));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_embedding_lease_refuses_chat_and_disallowed_dimensions_without_a_provider() {
        use nodea_node::p2p::{Routed, RoutedEmbedding};
        let (ca, grants) = (TestCa::new(), GrantKey::new());
        let p = certified(P, &ca, &grants, Some(tokens(&["no"]))).await;
        let mut r = certified(R, &ca, &grants, None).await;
        let routing = spawn_route(&r.rt);
        next_msg(&mut r.rx, lease_request).await;
        let P2pMessage::RouteLease(mut lease) = route_lease(&grants, &[&p], &[P]).await else {
            unreachable!()
        };
        lease.model_kind = "embedding".into();
        lease.matryoshka_dims = vec![256, 768];
        r.rt.handle(P2pMessage::RouteLease(lease)).await;

        let (routed, text) = routing.await.unwrap();
        assert!(text.is_empty());
        let Routed::Refused(refusal) = routed else {
            panic!("expected Refused, got {routed:?}");
        };
        assert_eq!(
            (refusal.message.as_str(), refusal.param, refusal.code),
            (
                &*format!(
                    "The model '{MODEL}' is an embedding model; it is served by /v1/embeddings."
                ),
                "model",
                "model_kind_mismatch"
            )
        );

        let embed = |dimensions| nodea_node::proto::EmbeddingRequest {
            model_key: MODEL.into(),
            inputs: vec!["hello".into()],
            dimensions,
        };
        let RoutedEmbedding::Refused(refusal) =
            r.rt.route_embedding(MODEL, &embed(Some(100))).await
        else {
            panic!("dimensions 100 should be refused from the lease");
        };
        assert_eq!(
            (refusal.message.as_str(), refusal.param, refusal.code),
            (
                &*format!("'dimensions' must be one of 256, 768 for the model '{MODEL}'"),
                "dimensions",
                "invalid_value"
            )
        );
        // An allowed size goes on to the provider.
        assert!(!matches!(
            r.rt.route_embedding(MODEL, &embed(Some(256))).await,
            RoutedEmbedding::Refused(_)
        ));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn no_lease_within_a_second_falls_back() {
        let (ca, grants) = (TestCa::new(), GrantKey::new());
        let r = certified(R, &ca, &grants, None).await;
        let at = std::time::Instant::now();
        let (routed, _) = spawn_route(&r.rt).await.unwrap();
        assert!(matches!(routed, nodea_node::p2p::Routed::Fallback(ref why) if why == "no_lease"));
        assert!(at.elapsed() >= Duration::from_millis(900));
        assert!(at.elapsed() < Duration::from_secs(3));
    }
}

/// P2P project 2 §7: with no direct path, the request goes through the
/// pair's blind relay session; the receipt says so, and both still sign it.
#[tokio::test(flavor = "multi_thread")]
async fn a_request_through_the_blind_relay_has_its_path_on_the_receipt() {
    use nodea_p2p::testing::{RelayMode, TestRelay};
    let w = world(tokens(&["over", " the", " relay"]));
    let silent = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    w.requester.add_candidates(
        P,
        CandidateSource::Lease,
        vec![silent.local_addr().unwrap()],
        w.provider.spki_sha256(),
    );
    let relay = TestRelay::new(RelayMode::Forward);
    let udp = relay.udp().await;
    let session = [3u8; 16];
    w.requester
        .join_relay(P, session, &session, Some(udp), None)
        .await
        .unwrap();
    w.provider
        .join_relay(R, session, &session, Some(udp), None)
        .await
        .unwrap();
    let (out, texts, _) = ask(
        &w,
        grant(&w, MODEL, LEASE),
        ctx("req-relay"),
        &chat(),
        CancellationToken::new(),
    )
    .await;
    let r = out.unwrap().expect("a receipt");
    assert_eq!(texts.concat(), "over the relay");
    assert_eq!(r.path, Path::BlindRelay as i32);
    assert!(receipt::provider_signed(&r, w.provider_key.spki_der()));
    assert!(receipt::requester_signed(&r, w.requester_key.spki_der()));
    let seen = relay.seen.lock().unwrap().clone();
    assert!(
        !seen.windows(5).any(|w| w == b"hello"),
        "the prompt crossed the relay in clear"
    );
}
