//! The pool link manager (P2P project 1 §4.2): two runtimes on loopback get
//! `PoolLinks` as the backend would send them, keep the pair warm, allow the
//! peer's `pool_stage/1` streams and report each outgoing hop.

use nodea_node::p2p::{P2pOptions, P2pRuntime};
use nodea_node::pool_links::{context_match, POOL_STAGE};
use nodea_node::proto::{
    pool_hop, stream_events_request::Msg, Candidate, DiscoveryKey, LinkState, PoolHop,
    PoolLinkStatus, PoolLinks, StreamEventsRequest,
};
use nodea_node::protocol::P2pMessage;
use nodea_p2p::keystore::DeviceKey;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

struct Node {
    id: &'static str,
    rt: P2pRuntime,
    key: Arc<DeviceKey>,
    rx: mpsc::Receiver<StreamEventsRequest>,
    _session: nodea_node::p2p::SessionGuard,
}

async fn node(id: &'static str) -> Node {
    let mut opts = P2pOptions {
        mdns: false,
        ..P2pOptions::default()
    };
    opts.prober.tick = Duration::from_millis(100);
    let key = Arc::new(DeviceKey::ephemeral());
    let rt = P2pRuntime::new(id, Some(key.clone()), opts);
    let (tx, rx) = mpsc::channel(256);
    let session = rt.session(tx).await;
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
        rx,
        _session: session,
    }
}

async fn port(n: &Node) -> u32 {
    n.rt.links().await.unwrap().local_addr().unwrap().port() as u32
}

/// What the backend sends member `me` of a two-member pool with `peer`.
async fn links_for(me: &Node, my_position: u32, peer: &Node, pin: Vec<u8>) -> PoolLinks {
    let peer_position = 1 - my_position;
    let (out_kind, in_kind) = if my_position == 0 {
        (pool_hop::Kind::Forward, pool_hop::Kind::Token)
    } else {
        (pool_hop::Kind::Token, pool_hop::Kind::Forward)
    };
    let _ = me;
    PoolLinks {
        pool_id: "pool-1".into(),
        write_timeout_ms: 1500,
        hops: vec![
            PoolHop {
                to_position: peer_position,
                peer_device_id: peer.id.into(),
                candidates: vec![Candidate {
                    ip: "127.0.0.1".into(),
                    port: port(peer).await,
                    prefix_len: 8,
                    kind: 0,
                }],
                peer_spki_sha256: pin,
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

async fn next_status(rx: &mut mpsc::Receiver<StreamEventsRequest>) -> PoolLinkStatus {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    loop {
        let m = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .expect("timed out waiting for PoolLinkStatus")
            .expect("outbox closed");
        if let Some(Msg::PoolLinkStatus(s)) = m.msg {
            return s;
        }
    }
}

async fn eventually(mut ok: impl FnMut() -> bool) -> bool {
    for _ in 0..100 {
        if ok() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    false
}

#[tokio::test]
async fn both_members_report_their_outgoing_hop_up() {
    let mut a = node("dev-a").await;
    let mut b = node("dev-b").await;
    let to_a = links_for(&a, 0, &b, b.key.spki_sha256().to_vec()).await;
    let to_b = links_for(&b, 1, &a, a.key.spki_sha256().to_vec()).await;
    a.rt.handle(P2pMessage::PoolLinks(to_a)).await;
    b.rt.handle(P2pMessage::PoolLinks(to_b)).await;

    let from_a = next_status(&mut a.rx).await;
    assert_eq!(
        (from_a.pool_id.as_str(), from_a.to_position, from_a.state),
        ("pool-1", 1, LinkState::Up as i32)
    );
    assert!(from_a.down_reason.is_none());
    let from_b = next_status(&mut b.rx).await;
    assert_eq!(
        (from_b.to_position, from_b.state),
        (0, LinkState::Up as i32)
    );

    let links = a.rt.links().await.unwrap();
    // Both dialed: the duplicate rule (§5.1) closes the extra connection once
    // its streams finish, so the pair settles on one.
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while links.connections() > 1 && std::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(links.connections(), 1, "one connection per pair (Q5)");
    assert_eq!(links.allow_entries(), 1, "the incoming hop is allowed");
}

#[tokio::test]
async fn the_incoming_hop_allows_pool_stage_for_this_pool_and_position() {
    let a = node("dev-a").await;
    let b = node("dev-b").await;
    a.rt.handle(P2pMessage::PoolLinks(
        links_for(&a, 0, &b, b.key.spki_sha256().to_vec()).await,
    ))
    .await;
    let entries = a.rt.pool_links().incoming("pool-1");
    assert_eq!(entries.len(), 1);
    let (peer, spki, purpose, context) = &entries[0];
    assert_eq!(peer, "dev-b");
    assert_eq!(spki, &b.key.spki_sha256());
    assert_eq!(purpose, POOL_STAGE);
    assert_eq!(context, &context_match("pool-1", 0));
    assert_eq!(
        a.rt.pool_links().outgoing("pool-1"),
        Some(("dev-b".to_string(), 1))
    );
}

#[tokio::test]
async fn a_wrong_pin_reports_the_hop_down() {
    let mut a = node("dev-a").await;
    let b = node("dev-b").await;
    let wrong = DeviceKey::ephemeral().spki_sha256().to_vec();
    a.rt.handle(P2pMessage::PoolLinks(links_for(&a, 0, &b, wrong).await))
        .await;
    let status = next_status(&mut a.rx).await;
    assert_eq!(status.state, LinkState::Down as i32);
    assert_eq!(status.down_reason.as_deref(), Some("pin_mismatch"));
}

#[tokio::test]
async fn an_empty_list_withdraws_everything_for_the_pool() {
    let mut a = node("dev-a").await;
    let mut b = node("dev-b").await;
    a.rt.handle(P2pMessage::PoolLinks(
        links_for(&a, 0, &b, b.key.spki_sha256().to_vec()).await,
    ))
    .await;
    b.rt.handle(P2pMessage::PoolLinks(
        links_for(&b, 1, &a, a.key.spki_sha256().to_vec()).await,
    ))
    .await;
    next_status(&mut a.rx).await;
    next_status(&mut b.rx).await;

    for n in [&a, &b] {
        n.rt.handle(P2pMessage::PoolLinks(PoolLinks {
            pool_id: "pool-1".into(),
            hops: vec![],
            write_timeout_ms: 0,
        }))
        .await;
    }
    let links = a.rt.links().await.unwrap();
    assert_eq!(links.allow_entries(), 0);
    assert_eq!(a.rt.pool_links().outgoing("pool-1"), None);
    assert!(
        eventually(|| links.connections() == 0).await,
        "nothing holds the connection any more"
    );
}

#[tokio::test]
async fn a_resent_list_replaces_the_old_one() {
    let mut a = node("dev-a").await;
    let b = node("dev-b").await;
    let to_a = links_for(&a, 0, &b, b.key.spki_sha256().to_vec()).await;
    a.rt.handle(P2pMessage::PoolLinks(to_a.clone())).await;
    next_status(&mut a.rx).await;
    a.rt.handle(P2pMessage::PoolLinks(to_a)).await;
    let links = a.rt.links().await.unwrap();
    assert_eq!(links.allow_entries(), 1);
    assert_eq!(links.connections(), 1);
}

#[tokio::test]
async fn links_for_other_pools_are_kept_apart() {
    let a = node("dev-a").await;
    let b = node("dev-b").await;
    let mut other = links_for(&a, 0, &b, b.key.spki_sha256().to_vec()).await;
    other.pool_id = "pool-2".into();
    a.rt.handle(P2pMessage::PoolLinks(
        links_for(&a, 0, &b, b.key.spki_sha256().to_vec()).await,
    ))
    .await;
    a.rt.handle(P2pMessage::PoolLinks(other)).await;
    a.rt.handle(P2pMessage::PoolLinks(PoolLinks {
        pool_id: "pool-1".into(),
        hops: vec![],
        write_timeout_ms: 0,
    }))
    .await;
    assert_eq!(a.rt.pool_links().outgoing("pool-1"), None);
    assert_eq!(
        a.rt.pool_links().outgoing("pool-2"),
        Some(("dev-b".to_string(), 1))
    );
    assert_eq!(a.rt.links().await.unwrap().allow_entries(), 1);
}

#[tokio::test]
async fn each_pool_keeps_its_write_timeout_and_zero_means_the_default() {
    let a = node("dev-a").await;
    let b = node("dev-b").await;
    let mut links = links_for(&a, 0, &b, b.key.spki_sha256().to_vec()).await;
    a.rt.handle(P2pMessage::PoolLinks(links.clone())).await;
    assert_eq!(
        a.rt.pool_links().write_timeout("pool-1"),
        Duration::from_millis(1500)
    );
    links.write_timeout_ms = 0;
    a.rt.handle(P2pMessage::PoolLinks(links)).await;
    assert_eq!(
        a.rt.pool_links().write_timeout("pool-1"),
        nodea_node::pool_links::DEFAULT_WRITE_TIMEOUT
    );
}
