//! Beyond the LAN (P2P project 2 §7) on loopback: the reflexive address from
//! a reflector, hole punches on the QUIC port, and links through a blind
//! relay over UDP and TCP. T15: the relay sees no plaintext, and a relay that
//! alters packets gets no connection.

use nodea_p2p::echo::{Echo, PURPOSE as ECHO};
use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::netinfo::Medium;
use nodea_p2p::testing::{RelayMode as Mode, TestRelay};
use nodea_p2p::traversal::{self, SessionId};
use nodea_p2p::{AllowEntry, CandidateSource, Config, PeerLinks, PurposeLimits};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

const A: &str = "dev-a";
const B: &str = "dev-b";
const SESSION: SessionId = [7; 16];
const CANARY: &[u8] = b"canary-7f3a9c-never-on-the-relay";

fn start(id: &str, relay_after: Duration) -> PeerLinks {
    let mut c = Config::new(id);
    c.bind = "127.0.0.1:0".parse().unwrap();
    c.relay_after = relay_after;
    c.dial_timeout = Duration::from_secs(6);
    PeerLinks::start(c, Arc::new(DeviceKey::ephemeral())).unwrap()
}

/// `a` dials `b`, which echoes for it; `a` knows `b` at `addrs` only.
fn pair(relay_after: Duration, addrs: Vec<SocketAddr>) -> (PeerLinks, PeerLinks) {
    let a = start(A, relay_after);
    let b = start(B, relay_after);
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    a.add_candidates(B, CandidateSource::Lease, addrs, b.spki_sha256());
    let _ = Box::leak(Box::new(b.allow_peer(AllowEntry {
        peer_spki_sha256: a.spki_sha256(),
        peer_device_id: A.into(),
        purpose: ECHO.into(),
        context_match: Vec::new(),
        holder: "test".into(),
    })));
    (a, b)
}

/// An address nothing answers on (a bound socket that never reads).
async fn silent() -> (std::net::UdpSocket, SocketAddr) {
    let s = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let addr = s.local_addr().unwrap();
    (s, addr)
}

async fn echo(a: &PeerLinks, payload: &[u8]) -> Result<Vec<u8>, String> {
    let mut s = a
        .open_stream(B, ECHO, Vec::new())
        .await
        .map_err(|e| format!("{e:?}"))?;
    s.write_frame(payload).await.map_err(|e| e.to_string())?;
    Ok(s.read_frame()
        .await
        .map_err(|e| e.to_string())?
        .unwrap_or_default())
}

fn medium(a: &PeerLinks) -> Medium {
    a.connection_info(B).expect("a connection").2
}

#[tokio::test]
async fn a_link_goes_through_the_udp_relay_when_no_direct_path_answers() {
    let (_hole, nowhere) = silent().await;
    let (a, b) = pair(Duration::from_millis(100), vec![nowhere]);
    let relay = TestRelay::new(Mode::Forward);
    let udp = relay.udp().await;
    let at_a = a
        .join_relay(B, SESSION, &SESSION, Some(udp), None)
        .await
        .unwrap();
    b.join_relay(A, SESSION, &SESSION, Some(udp), None)
        .await
        .unwrap();
    assert!(traversal::is_synthetic(&at_a));
    assert_eq!(a.relayed_peers(), vec![B.to_string()]);

    assert_eq!(echo(&a, CANARY).await.unwrap(), CANARY);
    assert_eq!(medium(&a), Medium::Relay);
    // T15: TLS runs end to end; the relay carried the stream but never its content.
    let seen = relay.seen.lock().unwrap().clone();
    assert!(seen.len() > CANARY.len());
    assert!(!seen.windows(CANARY.len()).any(|w| w == CANARY));
}

#[tokio::test]
async fn a_dial_that_starts_while_the_relay_is_joining_waits_for_it() {
    let (_hole, nowhere) = silent().await;
    let (a, b) = pair(Duration::from_millis(100), vec![nowhere]);
    let relay = TestRelay::new(Mode::Forward);
    let udp = relay.udp().await;
    b.join_relay(A, SESSION, &SESSION, Some(udp), None)
        .await
        .unwrap();
    // The session is announced, then the dial starts, then the join ends.
    a.expect_relay(B, SESSION);
    let dial = tokio::spawn({
        let a = a.clone();
        async move { echo(&a, CANARY).await }
    });
    tokio::time::sleep(Duration::from_millis(400)).await;
    a.join_relay(B, SESSION, &SESSION, Some(udp), None)
        .await
        .unwrap();
    assert_eq!(dial.await.unwrap().unwrap(), CANARY);
    assert_eq!(medium(&a), Medium::Relay);
}

#[tokio::test]
async fn a_relay_that_cannot_be_joined_is_dropped_from_the_dial() {
    let (_hole, nowhere) = silent().await;
    let (a, _b) = pair(Duration::from_millis(100), vec![nowhere]);
    a.expect_relay(B, SESSION);
    assert!(a
        .join_relay(B, SESSION, &SESSION, None, None)
        .await
        .is_err());
    assert!(a.relayed_peers().is_empty());
    assert!(echo(&a, CANARY).await.is_err());
}

#[tokio::test]
async fn with_udp_blocked_the_relay_is_reached_over_tcp() {
    let (_hole, nowhere) = silent().await;
    let (_blocked, udp_blocked) = silent().await;
    let (a, b) = pair(Duration::from_millis(100), vec![nowhere]);
    let relay = TestRelay::new(Mode::Forward);
    let tcp = relay.tcp().await;
    let (ra, rb) = tokio::join!(
        a.join_relay(B, SESSION, &SESSION, Some(udp_blocked), Some(tcp)),
        b.join_relay(A, SESSION, &SESSION, Some(udp_blocked), Some(tcp)),
    );
    ra.unwrap();
    rb.unwrap();
    assert_eq!(echo(&a, CANARY).await.unwrap(), CANARY);
    assert_eq!(medium(&a), Medium::Relay);
    let seen = relay.seen.lock().unwrap().clone();
    assert!(!seen.windows(CANARY.len()).any(|w| w == CANARY));
}

#[tokio::test]
async fn t15_a_relay_that_alters_packets_gets_no_connection() {
    let (_hole, nowhere) = silent().await;
    let (a, b) = pair(Duration::from_millis(100), vec![nowhere]);
    let relay = TestRelay::new(Mode::Tamper);
    let udp = relay.udp().await;
    a.join_relay(B, SESSION, &SESSION, Some(udp), None)
        .await
        .unwrap();
    b.join_relay(A, SESSION, &SESSION, Some(udp), None)
        .await
        .unwrap();
    assert!(echo(&a, CANARY).await.is_err());
    assert!(a.connection_info(B).is_none());
}

#[tokio::test]
async fn a_working_direct_path_wins_over_the_relay() {
    let relay = TestRelay::new(Mode::Forward);
    let udp = relay.udp().await;
    let (a, b) = {
        let a = start(A, Duration::from_millis(1500));
        let b = start(B, Duration::from_millis(1500));
        b.on_stream(ECHO, PurposeLimits::default(), Echo);
        a.add_candidates(
            B,
            CandidateSource::Lease,
            vec![b.local_addr().unwrap()],
            b.spki_sha256(),
        );
        let _ = Box::leak(Box::new(b.allow_peer(AllowEntry {
            peer_spki_sha256: a.spki_sha256(),
            peer_device_id: A.into(),
            purpose: ECHO.into(),
            context_match: Vec::new(),
            holder: "test".into(),
        })));
        (a, b)
    };
    a.join_relay(B, SESSION, &SESSION, Some(udp), None)
        .await
        .unwrap();
    b.join_relay(A, SESSION, &SESSION, Some(udp), None)
        .await
        .unwrap();
    assert_eq!(echo(&a, b"hi").await.unwrap(), b"hi");
    assert_ne!(medium(&a), Medium::Relay);
    assert!(relay.seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn the_reflexive_address_is_where_the_reflector_saw_the_link_socket() {
    let at = nodea_p2p::testing::test_reflector().await;
    let a = start(A, Duration::from_secs(1));
    assert_eq!(
        a.reflexive_address(at).await.unwrap(),
        a.local_addr().unwrap()
    );
}

#[tokio::test]
async fn punches_reach_the_peer_without_disturbing_its_links_and_dials_wait_for_them() {
    let (a, b) = pair(Duration::from_secs(5), Vec::new());
    a.add_candidates(
        B,
        CandidateSource::Lease,
        vec![b.local_addr().unwrap()],
        b.spki_sha256(),
    );
    let at = Instant::now() + Duration::from_millis(400);
    // Both sides punch at the same moment, as nodea's PunchRequest says.
    a.punch(B, vec![b.local_addr().unwrap()], at);
    b.punch(A, vec![a.local_addr().unwrap()], at);
    let started = Instant::now();
    assert_eq!(echo(&a, b"hi").await.unwrap(), b"hi");
    assert!(
        started.elapsed() >= Duration::from_millis(400),
        "dialed before the punch"
    );
    // Punches after the link is up are dropped, not taken for QUIC.
    a.punch(B, vec![b.local_addr().unwrap()], Instant::now());
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(echo(&a, b"again").await.unwrap(), b"again");
}

#[tokio::test]
async fn a_renewed_token_keeps_the_session_and_its_connection() {
    let (_hole, nowhere) = silent().await;
    let (a, b) = pair(Duration::from_millis(100), vec![nowhere]);
    let relay = TestRelay::new(Mode::Forward);
    let udp = relay.udp().await;
    let first = a
        .join_relay(B, SESSION, &SESSION, Some(udp), None)
        .await
        .unwrap();
    b.join_relay(A, SESSION, &SESSION, Some(udp), None)
        .await
        .unwrap();
    assert_eq!(echo(&a, b"one").await.unwrap(), b"one");
    let connection = a.connection_id(B);

    let mut renewed_token = SESSION.to_vec();
    renewed_token.extend_from_slice(b"-renewed");
    let again = a
        .join_relay(B, SESSION, &renewed_token, Some(udp), None)
        .await
        .unwrap();
    assert_eq!(again, first);
    let mut registered = false;
    for _ in 0..50 {
        registered = relay.registers.lock().unwrap().contains(&renewed_token);
        if registered {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(registered, "the relay never got the renewed token");
    assert_eq!(echo(&a, b"two").await.unwrap(), b"two");
    assert_eq!(a.connection_id(B), connection);
}

/// A link on the dual-stack socket nodea-node binds (`[::]:port`, N28).
fn start_dual(id: &str) -> PeerLinks {
    let mut c = Config::new(id);
    c.bind = "[::]:0".parse().unwrap();
    c.relay_after = Duration::from_millis(100);
    c.dial_timeout = Duration::from_secs(6);
    PeerLinks::start(c, Arc::new(DeviceKey::ephemeral())).unwrap()
}

/// Dual-stack `a` and `b`; `a` may echo at `b`, which it knows at `addrs`.
fn dual_pair(addrs: impl Fn(u16) -> Vec<SocketAddr>) -> (PeerLinks, PeerLinks) {
    let a = start_dual(A);
    let b = start_dual(B);
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    let port = b.local_addr().unwrap().port();
    a.add_candidates(B, CandidateSource::Lease, addrs(port), b.spki_sha256());
    let _ = Box::leak(Box::new(b.allow_peer(AllowEntry {
        peer_spki_sha256: a.spki_sha256(),
        peer_device_id: A.into(),
        purpose: ECHO.into(),
        context_match: Vec::new(),
        holder: "test".into(),
    })));
    (a, b)
}

#[tokio::test]
async fn a_dual_stack_link_reaches_peers_over_ipv4_and_ipv6() {
    for ip in ["127.0.0.1", "::1"] {
        let ip: std::net::IpAddr = ip.parse().unwrap();
        let (a, _b) = dual_pair(|port| vec![SocketAddr::new(ip, port)]);
        assert_eq!(echo(&a, CANARY).await.unwrap(), CANARY, "over {ip}");
        assert_ne!(medium(&a), Medium::Relay);
    }
}

#[tokio::test]
async fn a_dual_stack_link_finds_its_reflexive_address_and_its_relay_over_ipv4() {
    let at = nodea_p2p::testing::test_reflector().await;
    let (_hole, nowhere) = silent().await;
    let (a, b) = dual_pair(|_| vec![nowhere]);
    // The reflector saw an IPv4 address: written as one, never IPv4-mapped.
    let port = a.local_addr().unwrap().port();
    assert_eq!(
        a.reflexive_address(at).await.unwrap(),
        SocketAddr::from(([127, 0, 0, 1], port))
    );

    let relay = TestRelay::new(Mode::Forward);
    let udp = relay.udp().await;
    let (ra, rb) = tokio::join!(
        a.join_relay(B, SESSION, &SESSION, Some(udp), None),
        b.join_relay(A, SESSION, &SESSION, Some(udp), None),
    );
    assert!(traversal::is_synthetic(&ra.unwrap()));
    rb.unwrap();
    assert_eq!(echo(&a, CANARY).await.unwrap(), CANARY);
    assert_eq!(medium(&a), Medium::Relay);
    let seen = relay.seen.lock().unwrap().clone();
    assert!(!seen.windows(CANARY.len()).any(|w| w == CANARY));
}
