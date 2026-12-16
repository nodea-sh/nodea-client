//! The node's P2P runtime driven by backend messages (p2p shared base §5.1,
//! §6, §7, §11): two runtimes in one process, talking QUIC on loopback, with
//! the backend's side played by the test through each runtime's outbox.

use nodea_node::p2p::{P2pOptions, P2pRuntime};
use nodea_node::proto::{
    p2p_test_command::Op, stream_events_request::Msg, Candidate, DiscoveryKey, LinkState,
    P2pTestAllow, P2pTestCommand, P2pTestOpen, P2pTestReport, PeerCandidate, PeerCandidates,
    StreamEventsRequest,
};
use nodea_node::protocol::P2pMessage;
use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::testing::NatPmpRouter;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

struct Node {
    rt: P2pRuntime,
    key: Arc<DeviceKey>,
    rx: mpsc::Receiver<StreamEventsRequest>,
    _session: nodea_node::p2p::SessionGuard,
}

fn options(test_mode: bool) -> P2pOptions {
    let mut opts = P2pOptions {
        mdns: false,
        test_mode,
        // Never ask the machine's real router for a mapping.
        port_mapping: false,
        ..P2pOptions::default()
    };
    opts.prober.tick = Duration::from_millis(100);
    opts.prober.higher_id_wait = Duration::from_millis(200);
    opts.report_min_gap = Duration::from_millis(100);
    opts
}

async fn node(id: &str, opts: P2pOptions) -> Node {
    let key = Arc::new(DeviceKey::ephemeral());
    let rt = P2pRuntime::new(id, Some(key.clone()), opts);
    let (tx, rx) = mpsc::channel(256);
    let session = rt.session(tx).await;
    Node {
        rt,
        key,
        rx,
        _session: session,
    }
}

fn org_key() -> P2pMessage {
    P2pMessage::DiscoveryKey(DiscoveryKey {
        key: vec![3; 32],
        key_id: 1,
        ..Default::default()
    })
}

/// The next message matching `pick`, skipping the rest.
async fn next<T>(
    rx: &mut mpsc::Receiver<StreamEventsRequest>,
    mut pick: impl FnMut(Msg) -> Option<T>,
) -> T {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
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

async fn port(n: &Node) -> u32 {
    n.rt.links().await.unwrap().local_addr().unwrap().port() as u32
}

async fn candidates_for(n: &Node, peer: &Node, peer_id: &str) {
    let port = port(peer).await;
    n.rt.handle(P2pMessage::PeerCandidates(PeerCandidates {
        peers: vec![PeerCandidate {
            device_id: peer_id.into(),
            candidates: vec![Candidate {
                ip: "127.0.0.1".into(),
                port,
                prefix_len: 8,
                kind: 0,
            }],
            spki_sha256: peer.key.spki_sha256().to_vec(),
        }],
    }))
    .await;
}

#[tokio::test]
async fn a_discovery_key_starts_the_link_and_advertises_its_port() {
    let mut a = node("dev-a", options(false)).await;
    assert!(
        a.rt.links().await.is_none(),
        "nothing runs before the backend says so"
    );
    assert!(!a.rt.status().await.active);
    a.rt.handle(org_key()).await;
    assert!(a.rt.status().await.active);
    let advert = next(&mut a.rx, |m| match m {
        Msg::PeerAdvert(adv) => Some(adv),
        _ => None,
    })
    .await;
    let port = port(&a).await;
    assert!(advert.candidates.iter().all(|c| c.port == port));
}

#[tokio::test]
async fn candidates_from_the_backend_are_probed_and_reported_up() {
    let mut a = node("dev-a", options(false)).await;
    let mut b = node("dev-b", options(false)).await;
    a.rt.handle(org_key()).await;
    b.rt.handle(org_key()).await;
    candidates_for(&a, &b, "dev-b").await;
    candidates_for(&b, &a, "dev-a").await;

    let link = next(&mut a.rx, |m| match m {
        Msg::PeerLinkReport(r) => r
            .links
            .into_iter()
            .find(|l| l.peer_device_id == "dev-b" && l.state == LinkState::Up as i32),
        _ => None,
    })
    .await;
    assert_eq!(link.peer_spki_sha256, b.key.spki_sha256().to_vec());
    let _ = next(&mut b.rx, |m| match m {
        Msg::PeerLinkReport(r) => r
            .links
            .into_iter()
            .find(|l| l.state == LinkState::Up as i32),
        _ => None,
    })
    .await;
}

fn command(id: &str, op: Op) -> P2pMessage {
    P2pMessage::TestCommand(P2pTestCommand {
        command_id: id.into(),
        op: Some(op),
    })
}

async fn report(n: &mut Node, id: &str) -> P2pTestReport {
    let id = id.to_string();
    next(&mut n.rx, move |m| match m {
        Msg::P2pTestReport(r) if r.command_id == id => Some(r),
        _ => None,
    })
    .await
}

#[tokio::test]
async fn test_commands_drive_echo_between_test_nodes() {
    let mut a = node("dev-a", options(true)).await;
    let mut b = node("dev-b", options(true)).await;
    a.rt.handle(org_key()).await;
    b.rt.handle(org_key()).await;
    candidates_for(&a, &b, "dev-b").await;

    b.rt.handle(command(
        "c1",
        Op::Allow(P2pTestAllow {
            entry_id: "e1".into(),
            peer_device_id: "dev-a".into(),
            peer_spki_sha256: a.key.spki_sha256().to_vec(),
            context: b"ctx".to_vec(),
        }),
    ))
    .await;
    assert!(report(&mut b, "c1").await.ok);

    a.rt.handle(command(
        "c2",
        Op::Open(P2pTestOpen {
            peer_device_id: "dev-b".into(),
            context: b"ctx".to_vec(),
            frame_sizes: vec![10, 1 << 20],
            ..Default::default()
        }),
    ))
    .await;
    let r = report(&mut a, "c2").await;
    assert!(r.ok, "{r:?}");
    assert_eq!(r.frames_echoed, 2);

    a.rt.handle(command(
        "c3",
        Op::Open(P2pTestOpen {
            peer_device_id: "dev-b".into(),
            context: b"other".to_vec(),
            frame_sizes: vec![10],
            ..Default::default()
        }),
    ))
    .await;
    let r = report(&mut a, "c3").await;
    assert!(!r.ok);
    assert_eq!(r.error, nodea_p2p::codes::SCOPE_REFUSED);
}

#[tokio::test]
async fn test_commands_are_ignored_without_the_test_flag() {
    let mut b = node("dev-b", options(false)).await;
    b.rt.handle(org_key()).await;
    b.rt.handle(command(
        "c1",
        Op::Allow(P2pTestAllow {
            entry_id: "e1".into(),
            peer_device_id: "dev-a".into(),
            peer_spki_sha256: vec![1; 32],
            context: vec![],
        }),
    ))
    .await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    while let Ok(m) = b.rx.try_recv() {
        assert!(
            !matches!(m.msg, Some(Msg::P2pTestReport(_))),
            "a report was sent"
        );
    }
    assert_eq!(b.rt.links().await.unwrap().allow_entries(), 0);
}

#[tokio::test]
async fn losing_the_backend_for_the_grace_drops_every_entry_and_link() {
    let mut opts = options(true);
    opts.backend_grace = Duration::from_millis(500);
    let key = Arc::new(DeviceKey::ephemeral());
    let rt = P2pRuntime::new("dev-b", Some(key), opts);
    let (tx, mut rx) = mpsc::channel(256);
    let session = rt.session(tx).await;
    rt.handle(org_key()).await;
    rt.handle(command(
        "c1",
        Op::Allow(P2pTestAllow {
            entry_id: "e1".into(),
            peer_device_id: "dev-a".into(),
            peer_spki_sha256: vec![1; 32],
            context: vec![],
        }),
    ))
    .await;
    let _ = next(&mut rx, |m| {
        matches!(m, Msg::P2pTestReport(_)).then_some(())
    })
    .await;
    let links = rt.links().await.unwrap();
    assert_eq!(links.allow_entries(), 1);

    drop(session);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(links.allow_entries(), 1, "kept within the grace");
    tokio::time::sleep(Duration::from_millis(700)).await;
    assert_eq!(links.allow_entries(), 0);
    assert!(links.is_suspended());

    // Back: the backend sends the key again on session open.
    let (tx, _rx) = mpsc::channel(256);
    let _session = rt.session(tx).await;
    rt.handle(org_key()).await;
    assert!(!links.is_suspended());
}

#[tokio::test]
async fn an_empty_discovery_key_turns_p2p_off() {
    let mut a = node("dev-a", options(false)).await;
    a.rt.handle(org_key()).await;
    let _ = next(&mut a.rx, |m| matches!(m, Msg::PeerAdvert(_)).then_some(())).await;
    a.rt.handle(P2pMessage::DiscoveryKey(DiscoveryKey {
        key: vec![],
        key_id: 0,
        ..Default::default()
    }))
    .await;
    let links = a.rt.links().await.unwrap();
    assert!(links.is_suspended());
    assert!(links.discovery_key().is_none());
    assert!(!a.rt.status().await.active);
}

#[tokio::test]
async fn a_node_without_a_key_ignores_p2p() {
    let rt = P2pRuntime::disabled();
    rt.handle(org_key()).await;
    assert!(rt.links().await.is_none());
}

#[tokio::test]
async fn an_interface_change_re_advertises() {
    let mut a = node("dev-a", options(false)).await;
    a.rt.handle(org_key()).await;
    let advert = |m| match m {
        Msg::PeerAdvert(adv) => Some(adv),
        _ => None,
    };
    let first = next(&mut a.rx, advert).await;
    a.rt.interfaces_changed().await;
    let again = next(&mut a.rx, advert).await;
    assert_eq!(again, first, "same interfaces, advertised again");
}

/// When each PeerLinkReport arrived, from `start`, for `count` reports.
async fn report_times(
    rx: &mut mpsc::Receiver<StreamEventsRequest>,
    start: tokio::time::Instant,
    count: usize,
) -> Vec<(Duration, usize)> {
    let mut times = Vec::new();
    while times.len() < count {
        let links = next(rx, |m| match m {
            Msg::PeerLinkReport(r) => Some(r.links.len()),
            _ => None,
        })
        .await;
        times.push((start.elapsed(), links));
    }
    times
}

#[tokio::test]
async fn reports_go_on_open_and_then_periodically() {
    let mut opts = options(false);
    opts.report_every = Duration::from_millis(500);
    let mut a = node("dev-a", opts).await;
    let start = tokio::time::Instant::now();
    a.rt.handle(org_key()).await;
    let times = report_times(&mut a.rx, start, 4).await;
    assert!(times[0].0 < Duration::from_millis(300), "{times:?}");
    for pair in times.windows(2) {
        let gap = pair[1].0 - pair[0].0;
        assert!(
            gap >= Duration::from_millis(400) && gap < Duration::from_millis(900),
            "{times:?}"
        );
    }
}

#[tokio::test]
async fn reports_on_change_are_at_least_the_minimum_gap_apart() {
    let mut opts = options(false);
    opts.report_every = Duration::from_secs(60);
    opts.report_min_gap = Duration::from_secs(1);
    let mut a = node("dev-a", opts.clone()).await;
    let b = node("dev-b", options(false)).await;
    b.rt.handle(org_key()).await;
    let start = tokio::time::Instant::now();
    a.rt.handle(org_key()).await;
    let first = report_times(&mut a.rx, start, 1).await[0];
    assert_eq!(first.1, 0, "the report on open has no peers yet");

    // b comes up within a few hundred ms; the report waits out the gap.
    candidates_for(&a, &b, "dev-b").await;
    let up = report_times(&mut a.rx, start, 1).await[0];
    assert_eq!(up.1, 1);
    assert!(up.0 - first.0 >= Duration::from_secs(1), "{first:?} {up:?}");

    // b's candidate goes away at once; so does its entry, a gap later.
    a.rt.handle(P2pMessage::PeerCandidates(PeerCandidates { peers: vec![] }))
        .await;
    let gone = report_times(&mut a.rx, start, 1).await[0];
    assert_eq!(gone.1, 0);
    assert!(gone.0 - up.0 >= Duration::from_secs(1), "{up:?} {gone:?}");
}

#[test]
fn runtime_defaults_follow_the_spec() {
    let o = P2pOptions::default();
    assert_eq!(o.backend_grace, Duration::from_secs(60));
    assert_eq!(o.report_every, Duration::from_secs(30));
    assert_eq!(o.report_min_gap, Duration::from_secs(5));
    assert!(o.mdns && !o.test_mode && o.announce_as.is_none());
}

// P2P project 2 §4.5: local endpoint requests through nodea on this stream.

fn relayed_event(
    request_id: &str,
    event: nodea_node::proto::local_chat_event::Event,
) -> P2pMessage {
    P2pMessage::LocalChatEvent(nodea_node::proto::LocalChatEvent {
        request_id: request_id.into(),
        event: Some(event),
    })
}

#[tokio::test]
async fn a_request_through_nodea_goes_out_and_its_events_come_back() {
    use nodea_node::proto::local_chat_event::Event;
    let mut a = node("dev-a", options(false)).await;
    let mut relayed =
        a.rt.through_nodea(b"{\"model\":\"m\"}".to_vec(), "no_lease")
            .unwrap();
    let sent = next(&mut a.rx, |m| match m {
        Msg::LocalChatRequest(r) => Some(r),
        _ => None,
    })
    .await;
    assert_eq!(sent.body, b"{\"model\":\"m\"}");
    assert_eq!(sent.fallback_reason, "no_lease");

    let accepted = nodea_node::proto::LocalChatAccepted {
        completion_id: "chatcmpl-1".into(),
        ..Default::default()
    };
    a.rt.handle(relayed_event(
        &sent.request_id,
        Event::Accepted(accepted.clone()),
    ))
    .await;
    a.rt.handle(relayed_event(
        "someone-else",
        Event::End(Default::default()),
    ))
    .await;
    a.rt.handle(relayed_event(
        &sent.request_id,
        Event::End(Default::default()),
    ))
    .await;
    assert_eq!(relayed.next().await, Some(Event::Accepted(accepted)));
    assert_eq!(relayed.next().await, Some(Event::End(Default::default())));
    drop(relayed);
    let cancelled = tokio::time::timeout(Duration::from_millis(200), async {
        next(&mut a.rx, |m| {
            matches!(m, Msg::LocalChatCancel(_)).then_some(())
        })
        .await
    })
    .await;
    assert!(cancelled.is_err(), "an ended request is not cancelled");
}

#[tokio::test]
async fn dropping_a_request_through_nodea_before_it_ends_cancels_it() {
    let mut a = node("dev-a", options(false)).await;
    let relayed = a.rt.through_nodea(b"{}".to_vec(), "routing_off").unwrap();
    let sent = next(&mut a.rx, |m| match m {
        Msg::LocalChatRequest(r) => Some(r),
        _ => None,
    })
    .await;
    drop(relayed);
    let cancel = next(&mut a.rx, |m| match m {
        Msg::LocalChatCancel(c) => Some(c),
        _ => None,
    })
    .await;
    assert_eq!(cancel.request_id, sent.request_id);
}

#[tokio::test]
async fn a_request_through_nodea_ends_when_the_backend_stream_does() {
    // The stream it went out on died (a flap the keepalive caught): its
    // answer can never come, so the app gets an error, not a hang.
    let a = node("dev-a", options(false)).await;
    let mut relayed = a.rt.through_nodea(b"{}".to_vec(), "no_lease").unwrap();
    a.rt.disconnected();
    let next = tokio::time::timeout(Duration::from_secs(1), relayed.next()).await;
    assert!(
        matches!(next, Ok(None)),
        "the request still waits: {next:?}"
    );
}

#[tokio::test]
async fn without_a_backend_stream_nothing_goes_through_nodea() {
    let rt = P2pRuntime::new(
        "dev-a",
        Some(Arc::new(DeviceKey::ephemeral())),
        options(false),
    );
    assert!(rt.through_nodea(b"{}".to_vec(), "no_lease").is_none());
}

// P2P project 2 §7: the reflector, PunchRequest and RelaySession.

fn org_key_with_reflector(reflector: std::net::SocketAddr) -> P2pMessage {
    P2pMessage::DiscoveryKey(DiscoveryKey {
        key: vec![3; 32],
        key_id: 1,
        reflector: reflector.to_string(),
    })
}

async fn reflexive_in_next_advert(n: &mut Node) -> Option<Candidate> {
    let advert = next(&mut n.rx, |m| match m {
        Msg::PeerAdvert(adv) => Some(adv),
        _ => None,
    })
    .await;
    advert
        .candidates
        .into_iter()
        .find(|c| c.kind == nodea_node::proto::candidate::Kind::Reflexive as i32)
}

#[tokio::test]
async fn the_reflector_in_the_key_adds_a_reflexive_candidate_to_the_advert() {
    let reflector = nodea_p2p::testing::test_reflector().await;
    let mut a = node("dev-a", options(false)).await;
    a.rt.handle(org_key_with_reflector(reflector)).await;
    assert_eq!(reflexive_in_next_advert(&mut a).await, None);
    let found = reflexive_in_next_advert(&mut a)
        .await
        .expect("a second advert with the reflexive address");
    assert_eq!(
        (found.ip.as_str(), found.port),
        ("127.0.0.1", port(&a).await)
    );
}

#[tokio::test]
async fn with_traversal_off_the_reflector_is_ignored() {
    let reflector = nodea_p2p::testing::test_reflector().await;
    let mut opts = options(false);
    opts.traversal = false;
    let mut a = node("dev-a", opts).await;
    a.rt.handle(org_key_with_reflector(reflector)).await;
    assert_eq!(reflexive_in_next_advert(&mut a).await, None);
    tokio::time::sleep(Duration::from_millis(800)).await;
    while let Ok(m) = a.rx.try_recv() {
        assert!(
            !matches!(m.msg, Some(Msg::PeerAdvert(_))),
            "advertised again with traversal off"
        );
    }
}

/// The reflexive candidates of the adverts `n` sends within `wait`.
async fn reflexive_advertised_within(n: &mut Node, wait: Duration) -> Vec<(String, u32)> {
    let mut seen = Vec::new();
    let deadline = tokio::time::Instant::now() + wait;
    while let Ok(Some(m)) = tokio::time::timeout_at(deadline, n.rx.recv()).await {
        if let Some(Msg::PeerAdvert(adv)) = m.msg {
            seen.extend(
                adv.candidates
                    .into_iter()
                    .filter(|c| c.kind == nodea_node::proto::candidate::Kind::Reflexive as i32)
                    .map(|c| (c.ip, c.port)),
            );
        }
    }
    seen
}

#[tokio::test]
async fn a_port_mapping_the_router_grants_is_advertised_as_a_reflexive_candidate() {
    let reflector = nodea_p2p::testing::test_reflector().await;
    let router = nodea_p2p::testing::test_natpmp_router(NatPmpRouter::Grants {
        public: "198.51.100.7".parse().unwrap(),
        public_port: 61000,
    })
    .await;
    let mut opts = options(false);
    opts.port_mapping = true;
    opts.natpmp_server = Some(router);
    let mut a = node("dev-a", opts).await;
    a.rt.handle(org_key_with_reflector(reflector)).await;
    let seen = reflexive_advertised_within(&mut a, Duration::from_secs(3)).await;
    assert!(
        seen.contains(&("198.51.100.7".to_string(), 61000)),
        "{seen:?}"
    );
    assert!(
        seen.contains(&("127.0.0.1".to_string(), port(&a).await)),
        "the reflector's address went missing: {seen:?}"
    );
}

#[tokio::test]
async fn with_port_mapping_off_the_router_is_not_asked() {
    let reflector = nodea_p2p::testing::test_reflector().await;
    let router = nodea_p2p::testing::test_natpmp_router(NatPmpRouter::Grants {
        public: "198.51.100.7".parse().unwrap(),
        public_port: 61000,
    })
    .await;
    let mut opts = options(false);
    opts.natpmp_server = Some(router);
    let mut a = node("dev-a", opts).await;
    a.rt.handle(org_key_with_reflector(reflector)).await;
    let seen = reflexive_advertised_within(&mut a, Duration::from_secs(2)).await;
    assert!(!seen.is_empty(), "no reflexive candidate at all");
    assert!(seen.iter().all(|(ip, _)| ip == "127.0.0.1"), "{seen:?}");
}

#[tokio::test]
async fn a_router_without_nat_pmp_leaves_the_reflector_candidate_alone() {
    let reflector = nodea_p2p::testing::test_reflector().await;
    let router = nodea_p2p::testing::test_natpmp_router(NatPmpRouter::Silent).await;
    let mut opts = options(false);
    opts.port_mapping = true;
    opts.natpmp_server = Some(router);
    let mut a = node("dev-a", opts).await;
    a.rt.handle(org_key_with_reflector(reflector)).await;
    let seen = reflexive_advertised_within(&mut a, Duration::from_secs(3)).await;
    assert_eq!(seen, vec![("127.0.0.1".to_string(), port(&a).await)]);
}

#[tokio::test]
async fn a_punch_request_punches_at_the_moment_nodea_names() {
    let mut a = node("dev-a", options(false)).await;
    a.rt.handle(org_key()).await;
    let _ = reflexive_in_next_advert(&mut a).await;
    let peer = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let at_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64
        + 400;
    let sent = std::time::Instant::now();
    a.rt.handle(P2pMessage::PunchRequest(nodea_node::proto::PunchRequest {
        peer_device_id: "dev-b".into(),
        peer_spki_sha256: vec![1; 32],
        candidates: vec![Candidate {
            ip: "127.0.0.1".into(),
            port: peer.local_addr().unwrap().port() as u32,
            prefix_len: 0,
            kind: nodea_node::proto::candidate::Kind::Reflexive as i32,
        }],
        start_at_ms: at_ms,
    }))
    .await;
    let mut buf = [0u8; 64];
    let (n, from) = tokio::time::timeout(Duration::from_secs(3), peer.recv_from(&mut buf))
        .await
        .expect("no punch")
        .unwrap();
    assert!(
        sent.elapsed() >= Duration::from_millis(300),
        "punched early"
    );
    assert_eq!(&buf[..2], &[0xD7, 0x04]);
    assert_eq!(n, 18);
    assert_eq!(
        from.port() as u32,
        port(&a).await,
        "not from the link's port"
    );
}

#[tokio::test]
async fn the_reflexive_address_is_advertised_without_waiting_for_nat_pmp() {
    // A router without NAT-PMP never answers: a lease meanwhile would find no
    // reflexive candidate to punch.
    let reflector = nodea_p2p::testing::test_reflector().await;
    let router = nodea_p2p::testing::test_natpmp_router(NatPmpRouter::Silent).await;
    let mut opts = options(false);
    opts.port_mapping = true;
    opts.natpmp_server = Some(router);
    let mut a = node("dev-a", opts).await;
    a.rt.handle(org_key_with_reflector(reflector)).await;
    assert_eq!(reflexive_in_next_advert(&mut a).await, None);
    let seen = reflexive_advertised_within(&mut a, Duration::from_millis(400)).await;
    assert_eq!(seen, vec![("127.0.0.1".to_string(), port(&a).await)]);
}

#[tokio::test]
async fn with_a_port_mapping_a_punch_request_sends_nothing() {
    let reflector = nodea_p2p::testing::test_reflector().await;
    let router = nodea_p2p::testing::test_natpmp_router(NatPmpRouter::Grants {
        public: "198.51.100.7".parse().unwrap(),
        public_port: 61000,
    })
    .await;
    let mut opts = options(false);
    opts.port_mapping = true;
    opts.natpmp_server = Some(router);
    let mut a = node("dev-a", opts).await;
    a.rt.handle(org_key_with_reflector(reflector)).await;
    let seen = reflexive_advertised_within(&mut a, Duration::from_secs(3)).await;
    assert!(
        seen.contains(&("198.51.100.7".to_string(), 61000)),
        "{seen:?}"
    );
    let peer = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
    a.rt.handle(P2pMessage::PunchRequest(nodea_node::proto::PunchRequest {
        peer_device_id: "dev-b".into(),
        peer_spki_sha256: vec![1; 32],
        candidates: vec![Candidate {
            ip: "127.0.0.1".into(),
            port: peer.local_addr().unwrap().port() as u32,
            prefix_len: 0,
            kind: nodea_node::proto::candidate::Kind::Reflexive as i32,
        }],
        start_at_ms: 0,
    }))
    .await;
    let mut buf = [0u8; 64];
    assert!(
        tokio::time::timeout(Duration::from_secs(1), peer.recv_from(&mut buf))
            .await
            .is_err(),
        "punched through a mapped port"
    );
}

fn relay_session(udp: std::net::SocketAddr) -> P2pMessage {
    P2pMessage::RelaySession(nodea_node::proto::RelaySession {
        session_id: vec![5; 16],
        peer_device_id: "dev-b".into(),
        peer_spki_sha256: vec![1; 32],
        token: vec![5; 16],
        udp_endpoint: udp.to_string(),
        tcp_endpoint: String::new(),
        expires_at_ms: 0,
    })
}

fn policy(private: bool, allow_blind_relay: bool) -> P2pMessage {
    P2pMessage::OrgPolicy(nodea_node::proto::OrgPolicy {
        private_data_plane: private,
        allow_blind_relay,
        ..Default::default()
    })
}

async fn relayed(n: &Node) -> Vec<String> {
    let links = n.rt.links().await.unwrap();
    for _ in 0..40 {
        if !links.relayed_peers().is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    links.relayed_peers()
}

#[tokio::test]
async fn a_relay_session_is_joined_unless_private_mode_forbids_the_relay() {
    use nodea_p2p::testing::{RelayMode, TestRelay};
    let relay = TestRelay::new(RelayMode::Forward);
    let udp = relay.udp().await;

    let a = node("dev-a", options(false)).await;
    a.rt.handle(org_key()).await;
    a.rt.handle(relay_session(udp)).await;
    assert_eq!(relayed(&a).await, vec!["dev-b".to_string()]);
    // Private mode without the blind relay leaves it at once.
    a.rt.handle(policy(true, false)).await;
    assert!(a.rt.links().await.unwrap().relayed_peers().is_empty());

    let b = node("dev-b", options(false)).await;
    b.rt.handle(org_key()).await;
    b.rt.handle(policy(true, false)).await;
    b.rt.handle(relay_session(udp)).await;
    assert!(relayed(&b).await.is_empty(), "joined in private mode");
    b.rt.handle(policy(true, true)).await;
    b.rt.handle(relay_session(udp)).await;
    assert_eq!(relayed(&b).await, vec!["dev-b".to_string()]);
}
