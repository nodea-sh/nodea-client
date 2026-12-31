//! DIRECT pooled requests over real QUIC on loopback (P2P project 1 §4.4–§4.7):
//! two members with `PoolLinks` applied run one request through their stage
//! routers, with scripted engines in place of llama.cpp. Stage traffic goes
//! member to member on `pool_stage/1`; the backend outbox only sees what it
//! should (the head's prompt size, failures, link stats).

use futures::future::BoxFuture;
use nodea_inference::slice::{self, Hidden, StageEmit, StageInput, StageLink};
use nodea_inference::GenerationError;
use nodea_node::direct::{POOL_BACKPRESSURE, POOL_LINK_FAILED};
use nodea_node::generations::Generations;
use nodea_node::p2p::{P2pOptions, P2pRuntime, SessionGuard};
use nodea_node::proto::{
    pool_hop, stage_result, stream_events_request::Msg, stream_events_response, Candidate,
    ChatCompletionRequest, ChatMessage, DiscoveryKey, EndStage, LayerRange, LinkState, PoolHop,
    PoolLinks, PoolPlacement, PoolRole, StageLinkStats, StageResult, StageTransport,
    StreamEventsRequest, StreamEventsResponse,
};
use nodea_node::protocol::{classify, P2pMessage};
use nodea_node::stage::{Outbox, StageEngine, StageJob, StageRouter, StageSessions};
use nodea_p2p::keystore::DeviceKey;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const POOL: &str = "pool-1";
/// Decode steps the scripted pool runs: prefill (step 1), then steps 2, 3.
const LAST_STEP: u32 = 3;

struct Node {
    id: &'static str,
    rt: P2pRuntime,
    key: Arc<DeviceKey>,
    sessions: Arc<StageSessions>,
    tx: mpsc::Sender<StreamEventsRequest>,
    rx: mpsc::Receiver<StreamEventsRequest>,
    _session: SessionGuard,
}

async fn node(id: &'static str) -> Node {
    let mut opts = P2pOptions {
        mdns: false,
        ..P2pOptions::default()
    };
    opts.prober.tick = Duration::from_millis(100);
    let key = Arc::new(DeviceKey::ephemeral());
    let rt = P2pRuntime::new(id, Some(key.clone()), opts);
    let sessions = Arc::new(StageSessions::new());
    rt.serve_stages(sessions.clone());
    let (tx, rx) = mpsc::channel(256);
    let session = rt.session(tx.clone()).await;
    rt.handle(P2pMessage::DiscoveryKey(DiscoveryKey {
        key: vec![3; 32],
        key_id: 1,
        ..Default::default()
    }))
    .await;
    Node {
        id,
        rt,
        key,
        sessions,
        tx,
        rx,
        _session: session,
    }
}

async fn port(n: &Node) -> u32 {
    n.rt.links().await.unwrap().local_addr().unwrap().port() as u32
}

/// What the backend sends member `my_position` of a two-member pool.
async fn links_for(my_position: u32, peer: &Node, write_timeout_ms: u32) -> PoolLinks {
    let (out_kind, in_kind) = if my_position == 0 {
        (pool_hop::Kind::Forward, pool_hop::Kind::Token)
    } else {
        (pool_hop::Kind::Token, pool_hop::Kind::Forward)
    };
    PoolLinks {
        pool_id: POOL.into(),
        write_timeout_ms,
        hops: vec![
            PoolHop {
                to_position: 1 - my_position,
                peer_device_id: peer.id.into(),
                candidates: vec![Candidate {
                    ip: "127.0.0.1".into(),
                    port: port(peer).await,
                    prefix_len: 8,
                    kind: 0,
                }],
                peer_spki_sha256: peer.key.spki_sha256().to_vec(),
                kind: out_kind as i32,
                direction: pool_hop::Direction::Outgoing as i32,
            },
            PoolHop {
                to_position: my_position,
                peer_device_id: peer.id.into(),
                candidates: vec![],
                peer_spki_sha256: peer.key.spki_sha256().to_vec(),
                kind: in_kind as i32,
                direction: pool_hop::Direction::Incoming as i32,
            },
        ],
    }
}

/// Two members with their pool links up, head at position 0.
async fn pool() -> (Node, Node) {
    let mut head = node("dev-head").await;
    let mut tail = node("dev-tail").await;
    let to_head = links_for(0, &tail, 2000).await;
    let to_tail = links_for(1, &head, 2000).await;
    head.rt.handle(P2pMessage::PoolLinks(to_head)).await;
    tail.rt.handle(P2pMessage::PoolLinks(to_tail)).await;
    for n in [&mut head, &mut tail] {
        let up = next(&mut n.rx, |m| match m {
            Msg::PoolLinkStatus(s) => Some(s),
            _ => None,
        })
        .await;
        assert_eq!(up.state, LinkState::Up as i32, "{} hop up", n.id);
    }
    (head, tail)
}

async fn next<T>(
    rx: &mut mpsc::Receiver<StreamEventsRequest>,
    mut pick: impl FnMut(Msg) -> Option<T>,
) -> T {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    loop {
        let m = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("timed out waiting for a message to the backend")
            .expect("outbox closed");
        if let Some(found) = m.msg.and_then(&mut pick) {
            return found;
        }
    }
}

/// Everything sent to the backend so far.
fn drain(rx: &mut mpsc::Receiver<StreamEventsRequest>) -> Vec<Msg> {
    let mut out = Vec::new();
    while let Ok(m) = rx.try_recv() {
        out.extend(m.msg);
    }
    out
}

// --- scripted stages ---

/// What a scripted stage saw: (step, chunk, pos, rows or token).
type Seen = Arc<Mutex<Vec<(u32, u32, u32, u32)>>>;

#[derive(Clone, Default)]
struct Script {
    seen: Seen,
    /// The tail stops answering: the head waits on its link.
    stall: bool,
    /// The head sends `flood` prefill chunks of 8 MB each instead.
    flood: u32,
    done: Arc<AtomicBool>,
}

fn rows(n: u32) -> Hidden {
    Hidden {
        n_tokens: n,
        n_embd: 4,
        dtype: slice::HiddenDtype::F32,
        data: vec![0.5; (n * 4) as usize],
    }
}

fn hidden(step: u32, chunk: u32, last_chunk: bool, n: u32, prompt: Option<u32>) -> StageEmit {
    StageEmit::Hidden {
        step,
        chunk,
        last_chunk,
        hidden: rows(n),
        prompt_tokens: prompt,
    }
}

impl Script {
    /// The head: a 3-row prompt in chunks of 2 and 1, then one row per
    /// token it is fed, through step LAST_STEP.
    fn head(&self, link: &mut dyn StageLink) -> Result<(), String> {
        for chunk in 0..self.flood {
            link.send(StageEmit::Hidden {
                step: 1,
                chunk,
                last_chunk: chunk + 1 == self.flood,
                hidden: Hidden {
                    n_tokens: 1,
                    n_embd: 2 << 20,
                    dtype: slice::HiddenDtype::F32,
                    data: vec![0.5; 2 << 20],
                },
                prompt_tokens: None,
            })?;
        }
        link.send(hidden(1, 0, false, 2, Some(3)))?;
        link.send(hidden(1, 1, true, 1, None))?;
        while let Some(input) = link.recv()? {
            if let StageInput::Token { step, pos, token } = input {
                self.seen.lock().unwrap().push((step, 0, pos, token));
                link.send(hidden(step, 0, true, 1, None))?;
            }
        }
        Ok(())
    }

    /// The tail: a token after each complete step, until the last.
    fn tail(&self, link: &mut dyn StageLink) -> Result<(), String> {
        while let Some(input) = link.recv()? {
            if let StageInput::Hidden {
                step,
                chunk,
                last_chunk,
                pos,
                hidden,
            } = input
            {
                self.seen
                    .lock()
                    .unwrap()
                    .push((step, chunk, pos, hidden.n_tokens));
                if !last_chunk || self.stall {
                    continue;
                }
                if step < LAST_STEP {
                    link.send(StageEmit::Token {
                        step,
                        token: 100 + step,
                    })?;
                } else {
                    self.done.store(true, Ordering::SeqCst);
                }
            }
        }
        Ok(())
    }
}

impl StageEngine for Script {
    fn run(
        &self,
        job: StageJob,
        mut link: Box<dyn StageLink + Send>,
        _outbox: Outbox,
        _cancel: CancellationToken,
    ) -> BoxFuture<'static, Result<(), GenerationError>> {
        let script = self.clone();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || match job.role {
                PoolRole::Head => script.head(&mut link),
                _ => script.tail(&mut link),
            })
            .await
            .unwrap()
            .map_err(GenerationError::from)
        })
    }
}

fn router(n: &Node, script: &Script) -> StageRouter {
    StageRouter {
        sessions: n.sessions.clone(),
        generations: Arc::new(Generations::new()),
        engine: Arc::new(script.clone()),
        outbox: n.tx.clone() as Outbox,
        device_id: n.id.into(),
        p2p: n.rt.clone(),
        recv_idle: nodea_node::stage::RECV_IDLE,
    }
}

fn chat(request_id: &str, role: PoolRole, transport: StageTransport) -> StreamEventsResponse {
    let position = if role == PoolRole::Head { 0 } else { 1 };
    StreamEventsResponse {
        request_id: request_id.into(),
        msg: Some(stream_events_response::Msg::ChatCompletionRequest(
            ChatCompletionRequest {
                messages: vec![ChatMessage {
                    role: "user".into(),
                    content: "hi".into(),
                    ..Default::default()
                }],
                placement: Some(PoolPlacement {
                    pool_id: POOL.into(),
                    role: role as i32,
                    layers: Some(LayerRange {
                        start: position * 14,
                        end: position * 14 + 14,
                    }),
                    position,
                    pool_size: 2,
                    n_layer: 28,
                    n_ctx: None,
                    hidden_bf16: None,
                }),
                stage_transport: Some(transport as i32),
                ..Default::default()
            },
        )),
    }
}

fn control(request_id: &str, msg: stream_events_response::Msg) -> StreamEventsResponse {
    StreamEventsResponse {
        request_id: request_id.into(),
        msg: Some(msg),
    }
}

fn end_stage(request_id: &str) -> StreamEventsResponse {
    control(
        request_id,
        stream_events_response::Msg::EndStage(EndStage {
            request_id: request_id.into(),
        }),
    )
}

fn cancel(request_id: &str) -> StreamEventsResponse {
    control(
        request_id,
        stream_events_response::Msg::CancelGeneration(Default::default()),
    )
}

async fn eventually(mut ok: impl FnMut() -> bool) -> bool {
    for _ in 0..200 {
        if ok() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    false
}

fn stage_results(messages: &[Msg]) -> Vec<StageResult> {
    messages
        .iter()
        .filter_map(|m| match m {
            Msg::StageResult(r) => Some(r.clone()),
            _ => None,
        })
        .collect()
}

/// Every message sent to the backend up to the first StageLinkStats, and it.
async fn until_stats(rx: &mut mpsc::Receiver<StreamEventsRequest>) -> (Vec<Msg>, StageLinkStats) {
    let mut before = Vec::new();
    let stats = next(rx, |m| match m {
        Msg::StageLinkStats(s) => Some(s),
        other => {
            before.push(other);
            None
        }
    })
    .await;
    (before, stats)
}

async fn stage_error(rx: &mut mpsc::Receiver<StreamEventsRequest>) -> StageResult {
    next(rx, |m| match m {
        Msg::StageResult(r) if r.error.is_some() => Some(r),
        _ => None,
    })
    .await
}

#[tokio::test]
async fn a_direct_request_runs_member_to_member() {
    let (mut head, mut tail) = pool().await;
    let (head_script, tail_script) = (Script::default(), Script::default());
    let (to_head, to_tail) = (router(&head, &head_script), router(&tail, &tail_script));

    // The backend sends the tail first; either order works.
    to_tail
        .route(classify(chat("r1", PoolRole::Tail, StageTransport::Direct)))
        .await;
    to_head
        .route(classify(chat("r1", PoolRole::Head, StageTransport::Direct)))
        .await;
    assert!(
        eventually(|| tail_script.done.load(Ordering::SeqCst)).await,
        "the tail never reached step {LAST_STEP}"
    );
    to_head.route(classify(end_stage("r1"))).await;
    to_tail.route(classify(end_stage("r1"))).await;

    // What the relay would have built: the prompt
    // in chunks at rows 0 and 2, then one row per step at rows 3, 4; each
    // token for step k + 1 at the rows the tail has.
    assert_eq!(
        *tail_script.seen.lock().unwrap(),
        vec![(1, 0, 0, 2), (1, 1, 2, 1), (2, 0, 3, 1), (3, 0, 4, 1)]
    );
    assert_eq!(
        *head_script.seen.lock().unwrap(),
        vec![(2, 0, 3, 101), (3, 0, 4, 102)]
    );

    // Each sender reports its hop's sizes once it is done.
    let (head_sent, head_stats) = until_stats(&mut head.rx).await;
    assert_eq!(
        (head_stats.request_id.as_str(), head_stats.to_position),
        ("r1", 1)
    );
    assert_eq!(head_stats.frames_sent, 4);
    assert!(head_stats.bytes_sent > 5 * 4 * 4, "{head_stats:?}");
    let (tail_sent, tail_stats) = until_stats(&mut tail.rx).await;
    assert_eq!((tail_stats.to_position, tail_stats.frames_sent), (0, 2));

    // Nothing but the head's prompt size went to the backend: no hidden
    // states, no tokens, no failure.
    let from_head = stage_results(&[head_sent, drain(&mut head.rx)].concat());
    let from_tail = stage_results(&[tail_sent, drain(&mut tail.rx)].concat());
    assert!(from_tail.is_empty(), "{from_tail:?}");
    assert_eq!(from_head.len(), 1, "{from_head:?}");
    let prompt = &from_head[0];
    assert_eq!(
        (prompt.step, prompt.chunk, prompt.prompt_tokens),
        (1, 0, Some(3))
    );
    assert!(prompt.payload.is_none() && prompt.error.is_none());
    assert!(head.sessions.is_empty() && tail.sessions.is_empty());
}

#[tokio::test]
async fn a_relayed_input_for_a_direct_request_fails_it() {
    let (head, mut tail) = pool().await;
    let script = Script::default();
    let to_tail = router(&tail, &script);
    to_tail
        .route(classify(chat("r1", PoolRole::Tail, StageTransport::Direct)))
        .await;
    let relayed = nodea_node::proto::StageForward {
        request_id: "r1".into(),
        step: 1,
        last_chunk: true,
        payload: Some(nodea_node::proto::stage_forward::Payload::TokenId(1)),
        ..Default::default()
    };
    to_tail
        .route(classify(control(
            "r1",
            stream_events_response::Msg::StageForward(relayed),
        )))
        .await;

    let failure = stage_error(&mut tail.rx).await;
    assert!(
        failure.error.as_deref().unwrap().contains("relayed"),
        "{failure:?}"
    );
    assert!(script.seen.lock().unwrap().is_empty());
    drop(head);
}

#[tokio::test]
async fn without_a_hop_in_the_pool_the_request_fails_as_a_link_failure() {
    let mut lone = node("dev-lone").await;
    let script = Script::default();
    router(&lone, &script)
        .route(classify(chat("r1", PoolRole::Head, StageTransport::Direct)))
        .await;

    let failure = stage_error(&mut lone.rx).await;
    assert_eq!(failure.error_code.as_deref(), Some(POOL_LINK_FAILED));
    assert!(eventually(|| lone.sessions.is_empty()).await);
}

#[tokio::test]
async fn without_p2p_a_direct_request_fails_as_a_link_failure() {
    let (tx, mut rx) = mpsc::channel(16);
    let router = StageRouter {
        sessions: Arc::new(StageSessions::new()),
        generations: Arc::new(Generations::new()),
        engine: Arc::new(Script::default()),
        outbox: tx,
        device_id: "dev-x".into(),
        p2p: P2pRuntime::disabled(),
        recv_idle: nodea_node::stage::RECV_IDLE,
    };
    router
        .route(classify(chat("r1", PoolRole::Tail, StageTransport::Direct)))
        .await;

    let failure = stage_error(&mut rx).await;
    assert_eq!(failure.error_code.as_deref(), Some(POOL_LINK_FAILED));
    assert!(router.sessions.is_empty());
}

#[tokio::test]
async fn losing_the_peer_mid_request_is_a_link_failure() {
    let (mut head, tail) = pool().await;
    let tail_script = Script {
        stall: true,
        ..Script::default()
    };
    let head_script = Script::default();
    router(&tail, &tail_script)
        .route(classify(chat("r1", PoolRole::Tail, StageTransport::Direct)))
        .await;
    router(&head, &head_script)
        .route(classify(chat("r1", PoolRole::Head, StageTransport::Direct)))
        .await;
    assert!(eventually(|| tail_script.seen.lock().unwrap().len() == 2).await);

    // The tail's device goes away while the head waits for its token.
    tail.rt.links().await.unwrap().shutdown().await;

    let failure = stage_error(&mut head.rx).await;
    assert_eq!(failure.request_id, "r1");
    assert_eq!(
        failure.error_code.as_deref(),
        Some(POOL_LINK_FAILED),
        "{failure:?}"
    );
    assert!(eventually(|| head.sessions.is_empty()).await);
}

#[tokio::test]
async fn a_cancel_stops_both_members_without_a_failure() {
    let (mut head, mut tail) = pool().await;
    let tail_script = Script {
        stall: true,
        ..Script::default()
    };
    let head_script = Script::default();
    let (to_head, to_tail) = (router(&head, &head_script), router(&tail, &tail_script));
    to_tail
        .route(classify(chat("r1", PoolRole::Tail, StageTransport::Direct)))
        .await;
    to_head
        .route(classify(chat("r1", PoolRole::Head, StageTransport::Direct)))
        .await;
    assert!(eventually(|| tail_script.seen.lock().unwrap().len() == 2).await);

    // CancelGeneration reaches the head first: its stream is reset, and the
    // tail stops quietly when its own cancel arrives.
    to_head.route(classify(cancel("r1"))).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        tail.sessions.is_open("r1"),
        "a peer's cancel alone does not end the tail"
    );
    to_tail.route(classify(cancel("r1"))).await;
    assert!(eventually(|| head.sessions.is_empty() && tail.sessions.is_empty()).await);
    tokio::time::sleep(Duration::from_millis(200)).await;

    let failures: Vec<_> = stage_results(&drain(&mut head.rx))
        .into_iter()
        .chain(stage_results(&drain(&mut tail.rx)))
        .filter(|r| r.error.is_some())
        .collect();
    assert!(
        failures.is_empty(),
        "a cancel is not a failure: {failures:?}"
    );
}

#[tokio::test]
async fn a_relay_request_on_a_linked_pool_still_goes_through_the_backend() {
    let (mut head, tail) = pool().await;
    let script = Script::default();
    router(&head, &script)
        .route(classify(chat("r1", PoolRole::Head, StageTransport::Relay)))
        .await;

    // The prefill goes out as StageResults for the relay, chunked as before.
    let first = next(&mut head.rx, |m| match m {
        Msg::StageResult(r) => Some(r),
        _ => None,
    })
    .await;
    assert!(matches!(
        first.payload,
        Some(stage_result::Payload::Hidden(_))
    ));
    assert_eq!(first.prompt_tokens, Some(3));
    drop(tail);
}

/// A `pool_stage/1` peer that accepts the stream and never reads it.
struct Sink;

impl nodea_p2p::StreamHandler for Sink {
    fn check(
        &self,
        _entry: Option<&nodea_p2p::AllowEntry>,
        _header: &nodea_node::proto::StreamHeader,
    ) -> Result<(), u32> {
        Ok(())
    }

    fn serve<'a>(
        &'a self,
        _stream: &'a mut nodea_p2p::PeerStream,
    ) -> nodea_p2p::links::BoxFuture<'a> {
        Box::pin(std::future::pending())
    }
}

#[tokio::test]
async fn a_peer_that_stops_reading_is_backpressure() {
    let mut head = node("dev-head").await;
    // The tail: a bare link that allows the head and never reads.
    let tail_key = Arc::new(DeviceKey::ephemeral());
    let mut cfg = nodea_p2p::Config::new("dev-tail");
    cfg.bind = "127.0.0.1:0".parse().unwrap();
    let tail_links = nodea_p2p::PeerLinks::start(cfg, tail_key.clone()).unwrap();
    tail_links.on_stream(
        nodea_node::pool_links::POOL_STAGE,
        nodea_p2p::PurposeLimits {
            max_frame: nodea_node::direct::MAX_FRAME,
        },
        Sink,
    );
    let _allowed = tail_links.allow_peer(nodea_p2p::AllowEntry {
        peer_spki_sha256: head.key.spki_sha256(),
        peer_device_id: head.id.into(),
        purpose: nodea_node::pool_links::POOL_STAGE.into(),
        context_match: nodea_node::pool_links::context_match(POOL, 1),
        holder: "test".into(),
    });
    let links = PoolLinks {
        pool_id: POOL.into(),
        write_timeout_ms: 300,
        hops: vec![PoolHop {
            to_position: 1,
            peer_device_id: "dev-tail".into(),
            candidates: vec![Candidate {
                ip: "127.0.0.1".into(),
                port: tail_links.local_addr().unwrap().port() as u32,
                prefix_len: 8,
                kind: 0,
            }],
            peer_spki_sha256: tail_key.spki_sha256().to_vec(),
            kind: pool_hop::Kind::Forward as i32,
            direction: pool_hop::Direction::Outgoing as i32,
        }],
    };
    head.rt.handle(P2pMessage::PoolLinks(links)).await;

    // Eight 8 MB chunks: more than the 32 MB stream window the peer never
    // frees, so a write waits past the pool's 300 ms.
    let script = Script {
        flood: 8,
        ..Script::default()
    };
    router(&head, &script)
        .route(classify(chat("r1", PoolRole::Head, StageTransport::Direct)))
        .await;

    // The writer reports its sizes as it gives up, and the stage fails; the
    // two race, so take them in either order.
    let (mut stats, mut failure) = (None, None);
    while stats.is_none() || failure.is_none() {
        next(&mut head.rx, |m| {
            match m {
                Msg::StageLinkStats(s) => stats = Some(s),
                Msg::StageResult(r) if r.error.is_some() => failure = Some(r),
                _ => return None,
            }
            Some(())
        })
        .await;
    }
    let (stats, failure) = (stats.unwrap(), failure.unwrap());
    assert!(stats.frames_sent < 8, "{stats:?}");
    assert_eq!(
        failure.error_code.as_deref(),
        Some(POOL_BACKPRESSURE),
        "{failure:?}"
    );
    assert!(eventually(|| head.sessions.is_empty()).await);
}

#[test]
fn the_codes_are_the_backends() {
    // The backend's pool relay codes.
    assert_eq!(POOL_LINK_FAILED, "pool_link_failed");
    assert_eq!(POOL_BACKPRESSURE, "pool_backpressure");
}

#[tokio::test]
async fn a_refused_stage_stream_reports_the_hop_down_with_why() {
    // The tail never got its incoming hop: it refuses the head's stream, and
    // the head tells the backend why, so the hop can be sent again (§4.7).
    let mut head = node("dev-head").await;
    let tail = node("dev-tail").await;
    let mut to_tail = links_for(1, &head, 2000).await;
    to_tail
        .hops
        .retain(|h| h.direction == pool_hop::Direction::Outgoing as i32);
    head.rt
        .handle(P2pMessage::PoolLinks(links_for(0, &tail, 2000).await))
        .await;
    tail.rt.handle(P2pMessage::PoolLinks(to_tail)).await;
    let up = next(&mut head.rx, |m| match m {
        Msg::PoolLinkStatus(s) => Some(s),
        _ => None,
    })
    .await;
    assert_eq!(up.state, LinkState::Up as i32);

    let script = Script::default();
    router(&head, &script)
        .route(classify(chat("r1", PoolRole::Head, StageTransport::Direct)))
        .await;

    let down = next(&mut head.rx, |m| match m {
        Msg::PoolLinkStatus(s) => Some(s),
        _ => None,
    })
    .await;
    assert_eq!(
        (down.pool_id.as_str(), down.to_position, down.state),
        (POOL, 1, LinkState::Down as i32)
    );
    assert_eq!(down.down_reason.as_deref(), Some("not_allowed"));
    let failure = stage_error(&mut head.rx).await;
    assert_eq!(failure.error_code.as_deref(), Some(POOL_LINK_FAILED));
    drop(tail);
}

/// A UDP hop between one client and `to` that a test can cut silently, as a
/// pulled cable or a dropped Wi-Fi does: no packet either way, no error.
async fn cuttable_path(to: std::net::SocketAddr) -> (u16, Arc<AtomicBool>) {
    let socket = Arc::new(tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap());
    let port = socket.local_addr().unwrap().port();
    let cut = Arc::new(AtomicBool::new(false));
    let is_cut = cut.clone();
    tokio::spawn(async move {
        let mut client = None;
        let mut buf = vec![0u8; 65536];
        while let Ok((n, from)) = socket.recv_from(&mut buf).await {
            if is_cut.load(Ordering::SeqCst) {
                continue;
            }
            let dest = if from == to {
                match client {
                    Some(c) => c,
                    None => continue,
                }
            } else {
                client = Some(from);
                to
            };
            let _ = socket.send_to(&buf[..n], dest).await;
        }
    });
    (port, cut)
}

#[tokio::test]
async fn a_stage_stream_timing_out_on_a_cut_link_drops_the_link_at_once() {
    // P2P project 1 §4.7: QUIC would call the link up until its idle timeout
    // (30 s), and the hop would be reported up again over a dead path.
    let mut head = node("dev-head").await;
    let tail_key = Arc::new(DeviceKey::ephemeral());
    let mut cfg = nodea_p2p::Config::new("dev-tail");
    cfg.bind = "127.0.0.1:0".parse().unwrap();
    let tail_links = nodea_p2p::PeerLinks::start(cfg, tail_key.clone()).unwrap();
    tail_links.on_stream(
        nodea_node::pool_links::POOL_STAGE,
        nodea_p2p::PurposeLimits {
            max_frame: nodea_node::direct::MAX_FRAME,
        },
        Sink,
    );
    let _allowed = tail_links.allow_peer(nodea_p2p::AllowEntry {
        peer_spki_sha256: head.key.spki_sha256(),
        peer_device_id: head.id.into(),
        purpose: nodea_node::pool_links::POOL_STAGE.into(),
        context_match: nodea_node::pool_links::context_match(POOL, 1),
        holder: "test".into(),
    });
    let (port, cut) = cuttable_path(tail_links.local_addr().unwrap()).await;
    let links = PoolLinks {
        pool_id: POOL.into(),
        write_timeout_ms: 5000,
        hops: vec![PoolHop {
            to_position: 1,
            peer_device_id: "dev-tail".into(),
            candidates: vec![Candidate {
                ip: "127.0.0.1".into(),
                port: port as u32,
                prefix_len: 8,
                kind: 0,
            }],
            peer_spki_sha256: tail_key.spki_sha256().to_vec(),
            kind: pool_hop::Kind::Forward as i32,
            direction: pool_hop::Direction::Outgoing as i32,
        }],
    };
    head.rt.handle(P2pMessage::PoolLinks(links)).await;
    let up = next(&mut head.rx, |m| match m {
        Msg::PoolLinkStatus(s) => Some(s),
        _ => None,
    })
    .await;
    assert_eq!(up.state, LinkState::Up as i32);

    cut.store(true, Ordering::SeqCst);
    let script = Script::default();
    router(&head, &script)
        .route(classify(chat("r1", PoolRole::Head, StageTransport::Direct)))
        .await;
    let failure = stage_error(&mut head.rx).await;
    assert_eq!(
        failure.error_code.as_deref(),
        Some(POOL_LINK_FAILED),
        "{failure:?}"
    );
    let links = head.rt.links().await.unwrap();
    assert!(
        eventually(|| !matches!(
            links.link_state("dev-tail"),
            nodea_p2p::links::LinkState::Up { .. }
        ))
        .await,
        "the dead link still reads up"
    );
}
