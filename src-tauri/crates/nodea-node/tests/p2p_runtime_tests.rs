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
