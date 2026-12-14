//! PeerLinks over real QUIC on loopback (p2p shared base §5): pins, allow
//! entries, refusals by code, withdrawal, keep_warm, frame limits, memory cap,
//! duplicate connections, suspension, 0-RTT and handshake limits.

use nodea_p2p::echo::{Echo, PURPOSE as ECHO};
use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::links::{DownReason, LinkState};
use nodea_p2p::{
    codes, tls, AllowEntry, CandidateSource, Config, LinkError, PeerLinks, PurposeLimits,
};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

const A: &str = "dev-a";
const B: &str = "dev-b";

fn config(id: &str) -> Config {
    let mut c = Config::new(id);
    c.bind = "127.0.0.1:0".parse().unwrap();
    c
}

fn start(cfg: Config) -> PeerLinks {
    PeerLinks::start(cfg, Arc::new(DeviceKey::ephemeral())).unwrap()
}

fn addr(l: &PeerLinks) -> SocketAddr {
    l.local_addr().unwrap()
}

/// `from` learns `to`'s address and key from the backend.
fn introduce(from: &PeerLinks, to: &PeerLinks) {
    from.add_candidates(
        to.device_id(),
        CandidateSource::Backend,
        vec![addr(to)],
        to.spki_sha256(),
    );
}

fn entry(peer: &PeerLinks, context: &[u8]) -> AllowEntry {
    AllowEntry {
        peer_spki_sha256: peer.spki_sha256(),
        peer_device_id: peer.device_id().to_string(),
        purpose: ECHO.into(),
        context_match: context.to_vec(),
        holder: "test".into(),
    }
}

fn pair() -> (PeerLinks, PeerLinks) {
    let a = start(config(A));
    let b = start(config(B));
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    introduce(&a, &b);
    (a, b)
}

fn refused_code(r: Result<nodea_p2p::OpenedStream, LinkError>) -> u32 {
    match r {
        Err(LinkError::Refused { code, .. }) => code,
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(_) => panic!("expected a refusal, got a stream"),
    }
}

async fn eventually(mut check: impl FnMut() -> bool) -> bool {
    for _ in 0..100 {
        if check() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    false
}

/// The code a peer stopped or reset our stream with, from an io error.
fn stream_code(e: &std::io::Error) -> Option<u64> {
    let inner = e.get_ref()?;
    if let Some(quinn::WriteError::Stopped(code)) = inner.downcast_ref::<quinn::WriteError>() {
        return Some(code.into_inner());
    }
    if let Some(quinn::ReadError::Reset(code)) = inner.downcast_ref::<quinn::ReadError>() {
        return Some(code.into_inner());
    }
    None
}

#[tokio::test]
async fn an_allowed_stream_is_accepted_and_echoes() {
    let (a, b) = pair();
    let _allow = b.allow_peer(entry(&a, b"ctx"));

    let mut s = a.open_stream(B, ECHO, b"ctx".to_vec()).await.unwrap();
    s.write_frame(b"hello").await.unwrap();
    assert_eq!(s.read_frame().await.unwrap().unwrap(), b"hello");
    assert!(matches!(a.link_state(B), LinkState::Up { .. }));
}

#[tokio::test]
async fn no_entry_is_not_allowed() {
    let (a, _b) = pair();
    assert_eq!(
        refused_code(a.open_stream(B, ECHO, b"ctx".to_vec()).await),
        codes::NOT_ALLOWED
    );
}

#[tokio::test]
async fn an_entry_for_another_key_is_not_allowed() {
    let (a, b) = pair();
    let mut wrong = entry(&a, b"ctx");
    wrong.peer_spki_sha256 = DeviceKey::ephemeral().spki_sha256();
    let _allow = b.allow_peer(wrong);
    assert_eq!(
        refused_code(a.open_stream(B, ECHO, b"ctx".to_vec()).await),
        codes::NOT_ALLOWED
    );
}

#[tokio::test]
async fn an_entry_for_another_device_id_is_not_allowed() {
    let (a, b) = pair();
    let mut wrong = entry(&a, b"ctx");
    wrong.peer_device_id = "dev-z".into();
    let _allow = b.allow_peer(wrong);
    assert_eq!(
        refused_code(a.open_stream(B, ECHO, b"ctx".to_vec()).await),
        codes::NOT_ALLOWED
    );
}

#[tokio::test]
async fn another_context_is_scope_refused() {
    let (a, b) = pair();
    let _allow = b.allow_peer(entry(&a, b"pool-1:pos-0"));
    assert_eq!(
        refused_code(a.open_stream(B, ECHO, b"pool-1:pos-1".to_vec()).await),
        codes::SCOPE_REFUSED
    );
}

#[tokio::test]
async fn an_unregistered_purpose_is_refused() {
    let (a, b) = pair();
    let _allow = b.allow_peer(entry(&a, b"ctx"));
    assert_eq!(
        refused_code(a.open_stream(B, "pool_stage/1", b"ctx".to_vec()).await),
        codes::UNKNOWN_PURPOSE
    );
}

#[tokio::test]
async fn a_wrong_pin_fails_the_handshake() {
    let a = start(config(A));
    let b = start(config(B));
    a.add_candidates(
        B,
        CandidateSource::Backend,
        vec![addr(&b)],
        DeviceKey::ephemeral().spki_sha256(),
    );
    let err = a.open_stream(B, ECHO, vec![]).await.err().unwrap();
    assert_eq!(err, LinkError::PinMismatch);
    assert_eq!(
        a.link_state(B),
        LinkState::Down {
            reason: DownReason::PinMismatch
        }
    );
}

#[tokio::test]
async fn mdns_pins_are_not_used_for_purpose_streams() {
    let a = start(config(A));
    let b = start(config(B));
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    let _allow = b.allow_peer(entry(&a, b""));
    a.add_candidates(B, CandidateSource::Mdns, vec![addr(&b)], b.spki_sha256());
    assert_eq!(
        a.open_stream(B, ECHO, vec![]).await.err(),
        Some(LinkError::NoCandidates)
    );
}

#[tokio::test]
async fn lease_pins_open_purpose_streams() {
    // Base revision 3.3: route lease targets (project 2) are backend-issued.
    let a = start(config(A));
    let b = start(config(B));
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    let _allow = b.allow_peer(entry(&a, b""));
    a.add_candidates(B, CandidateSource::Lease, vec![addr(&b)], b.spki_sha256());
    assert!(a.open_stream(B, ECHO, vec![]).await.is_ok());
}

#[tokio::test]
async fn clearing_project_candidates_keeps_a_leases() {
    // Pool links clear their Project candidates when a pool ends; a lease
    // for the same peer must survive that.
    let a = start(config(A));
    let b = start(config(B));
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    let _allow = b.allow_peer(entry(&a, b""));
    a.add_candidates(B, CandidateSource::Lease, vec![addr(&b)], b.spki_sha256());
    a.add_candidates(B, CandidateSource::Project, vec![addr(&b)], b.spki_sha256());
    a.add_candidates(B, CandidateSource::Project, vec![], [0; 32]);
    a.retain_candidates(CandidateSource::Project, &[]);
    assert!(a.open_stream(B, ECHO, vec![]).await.is_ok());
}

#[tokio::test]
async fn no_candidates() {
    let a = start(config(A));
    assert_eq!(
        a.open_stream(B, ECHO, vec![]).await.err(),
        Some(LinkError::NoCandidates)
    );
    assert_eq!(
        a.link_state(B),
        LinkState::Down {
            reason: DownReason::NoCandidates
        }
    );
}

#[tokio::test]
async fn withdrawal_resets_open_streams_and_closes_the_connection() {
    let (a, b) = pair();
    let allow = b.allow_peer(entry(&a, b"ctx"));
    let mut s = a.open_stream(B, ECHO, b"ctx".to_vec()).await.unwrap();
    s.write_frame(b"one").await.unwrap();
    assert_eq!(s.read_frame().await.unwrap().unwrap(), b"one");
    let mut events = a.subscribe();
    drop(s);

    drop(allow);

    assert!(eventually(|| b.connections() == 0 && a.connections() == 0).await);
    let mut saw_withdrawn = false;
    while let Ok(e) = events.try_recv() {
        saw_withdrawn |= e.state
            == LinkState::Down {
                reason: DownReason::Withdrawn,
            };
    }
    assert!(saw_withdrawn, "link went down as withdrawn");
    assert_eq!(b.allow_entries(), 0);
}

#[tokio::test]
async fn withdrawal_mid_stream_resets_it_with_withdrawn() {
    let (a, b) = pair();
    let allow = b.allow_peer(entry(&a, b"ctx"));
    let mut s = a.open_stream(B, ECHO, b"ctx".to_vec()).await.unwrap();
    s.write_frame(b"one").await.unwrap();
    assert_eq!(s.read_frame().await.unwrap().unwrap(), b"one");

    drop(allow);

    let err = s
        .read_frame()
        .await
        .expect_err("the stream ends with an error");
    let code = match err {
        nodea_p2p::frame::FrameError::Io(e) => stream_code(&e),
        other => panic!("expected a reset, got {other:?}"),
    };
    assert_eq!(code, Some(codes::WITHDRAWN as u64));
}

#[tokio::test]
async fn another_entry_keeps_the_connection_up() {
    let (a, b) = pair();
    let first = b.allow_peer(entry(&a, b"one"));
    let _second = b.allow_peer(entry(&a, b"two"));
    let s = a.open_stream(B, ECHO, b"one".to_vec()).await.unwrap();
    drop(s);
    drop(first);
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(b.connections(), 1);
    assert!(a.open_stream(B, ECHO, b"two".to_vec()).await.is_ok());
}

#[tokio::test]
async fn keep_warm_reuses_one_connection() {
    let (a, b) = pair();
    let _allow = b.allow_peer(entry(&a, b"ctx"));
    let _warm = a.keep_warm(B, "pool:test");
    assert!(eventually(|| a.connection_id(B).is_some()).await);
    let first = a
        .open_stream(B, ECHO, b"ctx".to_vec())
        .await
        .unwrap()
        .connection_id;
    let second = a
        .open_stream(B, ECHO, b"ctx".to_vec())
        .await
        .unwrap()
        .connection_id;
    assert_eq!(first, second);
    assert_eq!(a.connections(), 1);
}

#[tokio::test]
async fn a_redial_drops_the_links_state_and_a_holder_dials_a_new_connection() {
    // Project 2 §4.7: a stage stream timed out on a link that still looked
    // up; its state is forgotten at once and established again from scratch.
    let (a, b) = pair();
    let _allow = b.allow_peer(entry(&a, b"ctx"));
    let _warm = a.keep_warm(B, "pool:test");
    assert!(eventually(|| matches!(a.link_state(B), LinkState::Up { .. })).await);
    let first = a.connection_id(B).unwrap();
    let mut events = a.subscribe();

    a.redial(B);
    assert_eq!(a.link_state(B), LinkState::Unknown);
    assert!(eventually(|| a.connection_id(B).is_some_and(|id| id != first)).await);
    assert!(matches!(a.link_state(B), LinkState::Up { .. }));
    let mut seen = Vec::new();
    while let Ok(e) = events.try_recv() {
        seen.push(e.state);
    }
    assert!(
        seen.iter().any(|s| matches!(s, LinkState::Up { .. })),
        "{seen:?}"
    );
    a.open_stream(B, ECHO, b"ctx".to_vec()).await.unwrap();
}

#[tokio::test]
async fn redialing_a_peer_without_a_connection_does_nothing() {
    let (a, _b) = pair();
    a.redial(B);
    assert_eq!(a.link_state(B), LinkState::Unknown);
}

#[tokio::test]
async fn an_unheld_idle_connection_is_closed_and_a_warm_one_is_not() {
    let mut ca = config(A);
    ca.idle_timeout = Duration::from_secs(2);
    ca.keep_alive = Duration::from_millis(500);
    let a = start(ca.clone());
    let mut cb = config(B);
    cb.idle_timeout = Duration::from_secs(2);
    cb.keep_alive = Duration::from_millis(500);
    let b = start(cb);
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    introduce(&a, &b);
    let _allow = b.allow_peer(entry(&a, b""));

    let warm = a.keep_warm(B, "pool:test");
    assert!(eventually(|| a.connections() == 1).await);
    tokio::time::sleep(Duration::from_secs(8)).await;
    assert_eq!(a.connections(), 1, "held by keep_warm");

    drop(warm);
    // b still holds its entry for a, so b keeps it: a's reaper closes its side.
    for _ in 0..200 {
        if a.connections() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(a.connections(), 0, "closed by the idle reaper");
}

#[tokio::test]
async fn a_connection_to_a_leased_device_stays_open_while_idle() {
    // Project 2 §7 (N27): its keep-alives hold the NAT mappings for the
    // lease's next request; once no lease names the device, it is reaped.
    let mut ca = config(A);
    ca.idle_timeout = Duration::from_secs(2);
    ca.keep_alive = Duration::from_millis(500);
    let a = start(ca);
    let mut cb = config(B);
    cb.idle_timeout = Duration::from_secs(2);
    cb.keep_alive = Duration::from_millis(500);
    let b = start(cb);
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    a.add_candidates(B, CandidateSource::Lease, vec![addr(&b)], b.spki_sha256());
    let _allow = b.allow_peer(entry(&a, b""));

    let mut s = a.open_stream(B, ECHO, Vec::new()).await.unwrap();
    s.write_frame(b"hello").await.unwrap();
    assert_eq!(s.read_frame().await.unwrap().unwrap(), b"hello");
    drop(s);
    tokio::time::sleep(Duration::from_secs(8)).await;
    assert_eq!(a.connections(), 1, "held by the lease");

    a.retain_candidates(CandidateSource::Lease, &[]);
    for _ in 0..100 {
        if a.connections() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(
        a.connections(),
        0,
        "closed by the idle reaper once no lease names the peer"
    );
}

#[tokio::test]
async fn a_16_mib_frame_passes_and_a_larger_one_is_frame_too_large() {
    let (a, b) = pair();
    let _allow = b.allow_peer(entry(&a, b"ctx"));

    let big = vec![7u8; 16 * 1024 * 1024];
    let mut s = a.open_stream(B, ECHO, b"ctx".to_vec()).await.unwrap();
    s.write_frame(&big).await.unwrap();
    assert_eq!(s.read_frame().await.unwrap().unwrap().len(), big.len());

    let mut s = a.open_stream(B, ECHO, b"ctx".to_vec()).await.unwrap();
    let too_big = vec![7u8; 16 * 1024 * 1024 + 1];
    let write = s.write_frame(&too_big).await;
    let code = match write {
        Err(e) => stream_code(&e),
        Ok(()) => match s.read_frame().await {
            Err(nodea_p2p::frame::FrameError::Io(e)) => stream_code(&e),
            other => panic!("expected a stopped stream, got {other:?}"),
        },
    };
    assert_eq!(code, Some(codes::FRAME_TOO_LARGE as u64));
}

#[tokio::test]
async fn the_receive_memory_cap_refuses_new_streams_as_overloaded() {
    let a = start(config(A));
    let mut cb = config(B);
    cb.receive_memory_cap = 2 * 16 * 1024 * 1024;
    let b = start(cb);
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    introduce(&a, &b);
    let _allow = b.allow_peer(entry(&a, b"ctx"));

    let _one = a.open_stream(B, ECHO, b"ctx".to_vec()).await.unwrap();
    let _two = a.open_stream(B, ECHO, b"ctx".to_vec()).await.unwrap();
    assert_eq!(
        refused_code(a.open_stream(B, ECHO, b"ctx".to_vec()).await),
        codes::OVERLOADED
    );
    drop(_one);
    assert!(eventually(|| b.reserved_memory() <= 16 * 1024 * 1024).await);
    assert!(a.open_stream(B, ECHO, b"ctx".to_vec()).await.is_ok());
}

#[tokio::test]
async fn both_dialing_leaves_one_connection_the_lower_id_dialed() {
    let a = start(config(A));
    let b = start(config(B));
    a.on_stream(ECHO, PurposeLimits::default(), Echo);
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    introduce(&a, &b);
    introduce(&b, &a);
    let _ab = b.allow_peer(entry(&a, b""));
    let _ba = a.allow_peer(entry(&b, b""));

    let (sa, sb) = tokio::join!(
        a.open_stream(B, ECHO, vec![]),
        b.open_stream(A, ECHO, vec![])
    );
    let (sa, sb) = (sa.unwrap(), sb.unwrap());
    drop((sa, sb));

    assert!(eventually(|| a.connections() == 1 && b.connections() == 1).await);
    // Both sides now use the same single connection, in both directions.
    let x = a.open_stream(B, ECHO, vec![]).await.unwrap();
    let y = b.open_stream(A, ECHO, vec![]).await.unwrap();
    assert_eq!(Some(x.connection_id), a.connection_id(B));
    assert_eq!(Some(y.connection_id), b.connection_id(A));
    assert_eq!(a.connections(), 1);
    assert_eq!(b.connections(), 1);
}

#[tokio::test]
async fn suspend_drops_entries_and_serves_nothing() {
    let (a, b) = pair();
    let _allow = b.allow_peer(entry(&a, b"ctx"));
    let _s = a.open_stream(B, ECHO, b"ctx".to_vec()).await.unwrap();

    b.suspend();

    assert_eq!(b.allow_entries(), 0);
    assert!(eventually(|| b.connections() == 0).await);
    let _again = b.allow_peer(entry(&a, b"ctx"));
    assert_eq!(
        refused_code(a.open_stream(B, ECHO, b"ctx".to_vec()).await),
        codes::NOT_ALLOWED
    );
    assert_eq!(
        b.open_stream(A, ECHO, vec![]).await.err(),
        Some(LinkError::Withdrawn)
    );

    b.resume();
    assert!(a.open_stream(B, ECHO, b"ctx".to_vec()).await.is_ok());
}

/// A raw client endpoint presenting `key` and pinning `pin`.
fn raw_client(key: &DeviceKey, pin: [u8; 32]) -> (quinn::Endpoint, quinn::ClientConfig) {
    let (crypto, _) = tls::client_config(key, pin).unwrap();
    let endpoint = quinn::Endpoint::client("127.0.0.1:0".parse().unwrap()).unwrap();
    (endpoint, quinn::ClientConfig::new(Arc::new(crypto)))
}

#[tokio::test]
async fn zero_rtt_is_refused() {
    let b = start(config(B));
    let key = DeviceKey::ephemeral();
    let (endpoint, client) = raw_client(&key, b.spki_sha256());
    let first = endpoint
        .connect_with(client.clone(), addr(&b), tls::SERVER_NAME)
        .unwrap()
        .await
        .unwrap();
    first.close(0u32.into(), b"");
    let second = endpoint
        .connect_with(client, addr(&b), tls::SERVER_NAME)
        .unwrap();
    assert!(
        second.into_0rtt().is_err(),
        "no early data on a second connection"
    );
}

#[tokio::test]
async fn handshakes_above_the_per_source_rate_are_refused() {
    let b = start(config(B));
    let key = DeviceKey::ephemeral();
    let (endpoint, client) = raw_client(&key, b.spki_sha256());
    let mut ok = 0;
    let mut refused = 0;
    for _ in 0..14 {
        match endpoint
            .connect_with(client.clone(), addr(&b), tls::SERVER_NAME)
            .unwrap()
            .await
        {
            Ok(c) => {
                ok += 1;
                c.close(0u32.into(), b"");
            }
            Err(_) => refused += 1,
        }
    }
    assert!(ok <= 10, "{ok} handshakes accepted in under a second");
    assert!(refused >= 4);
}

#[tokio::test]
async fn the_connection_cap_refuses_more_peers() {
    let mut cb = config(B);
    cb.max_connections = 2;
    let b = start(cb);
    let mut held = Vec::new();
    let mut refused = 0;
    for _ in 0..3 {
        let key = DeviceKey::ephemeral();
        let (endpoint, client) = raw_client(&key, b.spki_sha256());
        match endpoint
            .connect_with(client, addr(&b), tls::SERVER_NAME)
            .unwrap()
            .await
        {
            Ok(c) => held.push((endpoint, c)),
            Err(_) => refused += 1,
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(held.len(), 2);
    assert_eq!(refused, 1);
}

async fn raw_open(
    conn: &quinn::Connection,
    from: &str,
    context: &[u8],
) -> nodea_proto::StreamAccept {
    let (mut send, mut recv) = conn.open_bi().await.unwrap();
    let header = nodea_proto::StreamHeader {
        purpose: ECHO.into(),
        context: context.to_vec(),
        from_device_id: from.into(),
        org_proof: vec![],
        grant: vec![],
    };
    nodea_p2p::frame::write_msg(&mut send, &header)
        .await
        .unwrap();
    nodea_p2p::frame::read_msg(&mut recv, nodea_p2p::frame::HEADER_MAX)
        .await
        .unwrap()
}

#[tokio::test]
async fn a_connection_cannot_change_the_device_it_speaks_for() {
    let b = start(config(B));
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    let key = DeviceKey::ephemeral();
    for device in ["dev-a", "dev-c"] {
        let _ = Box::leak(Box::new(b.allow_peer(AllowEntry {
            peer_spki_sha256: key.spki_sha256(),
            peer_device_id: device.into(),
            purpose: ECHO.into(),
            context_match: vec![],
            holder: "test".into(),
        })));
    }
    let (endpoint, client) = raw_client(&key, b.spki_sha256());
    let conn = endpoint
        .connect_with(client, addr(&b), tls::SERVER_NAME)
        .unwrap()
        .await
        .unwrap();

    assert!(raw_open(&conn, "dev-a", b"").await.ok);
    let second = raw_open(&conn, "dev-c", b"").await;
    assert!(!second.ok);
    assert_eq!(second.error, codes::NOT_ALLOWED);
}

#[tokio::test]
async fn a_header_that_never_arrives_times_out() {
    let b = start(config(B));
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    let key = DeviceKey::ephemeral();
    let (endpoint, client) = raw_client(&key, b.spki_sha256());
    let conn = endpoint
        .connect_with(client, addr(&b), tls::SERVER_NAME)
        .unwrap()
        .await
        .unwrap();
    let (mut send, mut recv) = conn.open_bi().await.unwrap();
    send.write_all(&[0, 0]).await.unwrap(); // half a length prefix, then nothing
    let mut buf = [0u8; 1];
    let err = recv.read_exact(&mut buf).await.err().unwrap();
    match err {
        quinn::ReadExactError::ReadError(quinn::ReadError::Reset(code)) => {
            assert_eq!(code.into_inner(), codes::TIMEOUT as u64)
        }
        other => panic!("expected a timeout reset, got {other:?}"),
    }
}

#[tokio::test]
async fn a_candidate_nobody_answers_is_unreachable() {
    let mut ca = config(A);
    ca.dial_timeout = Duration::from_millis(800);
    let a = start(ca);
    let nobody = std::net::UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    a.add_candidates(
        B,
        CandidateSource::Backend,
        vec![nobody],
        DeviceKey::ephemeral().spki_sha256(),
    );
    let err = a.open_stream(B, ECHO, vec![]).await.err().unwrap();
    assert!(matches!(err, LinkError::Unreachable(_)), "{err:?}");
    assert_eq!(
        a.link_state(B),
        LinkState::Down {
            reason: DownReason::Unreachable
        }
    );
}

/// A peer that completes the handshake and reads the header, then never
/// answers it.
async fn silent_peer(key: DeviceKey) -> SocketAddr {
    let server = quinn::ServerConfig::with_crypto(Arc::new(tls::server_config(&key).unwrap()));
    let endpoint = quinn::Endpoint::server(server, "127.0.0.1:0".parse().unwrap()).unwrap();
    let at = endpoint.local_addr().unwrap();
    tokio::spawn(async move {
        let conn = endpoint.accept().await.unwrap().await.unwrap();
        let (_send, mut recv) = conn.accept_bi().await.unwrap();
        let _header: nodea_proto::StreamHeader =
            nodea_p2p::frame::read_msg(&mut recv, nodea_p2p::frame::HEADER_MAX)
                .await
                .unwrap();
        tokio::time::sleep(Duration::from_secs(30)).await;
        drop((endpoint, conn));
    });
    at
}

#[tokio::test]
async fn an_accept_that_never_comes_times_out() {
    let mut ca = config(A);
    ca.accept_timeout = Duration::from_millis(500);
    let a = start(ca);
    let key = DeviceKey::ephemeral();
    let pin = key.spki_sha256();
    let at = silent_peer(key).await;
    a.add_candidates(B, CandidateSource::Backend, vec![at], pin);
    let started = std::time::Instant::now();
    let err = a.open_stream(B, ECHO, vec![]).await.err().unwrap();
    assert_eq!(err, LinkError::TimedOut);
    assert!(started.elapsed() >= Duration::from_millis(500));
}

#[tokio::test]
async fn a_connection_carries_at_most_64_streams_at_once() {
    let a = start(config(A));
    let b = start(config(B));
    b.on_stream(ECHO, PurposeLimits { max_frame: 1024 }, Echo);
    introduce(&a, &b);
    let _allow = b.allow_peer(entry(&a, b""));

    let mut open = Vec::new();
    for _ in 0..64 {
        open.push(a.open_stream(B, ECHO, vec![]).await.unwrap());
    }
    let mut pending = Box::pin(a.open_stream(B, ECHO, vec![]));
    assert!(
        tokio::time::timeout(Duration::from_millis(500), &mut pending)
            .await
            .is_err(),
        "a 65th stream opened"
    );
    // quinn grants new stream credit once more than 1/8 of the window is
    // free, so finish 9 streams before the 65th can go.
    open.truncate(64 - 9);
    let s = tokio::time::timeout(Duration::from_secs(5), pending)
        .await
        .expect("freed slots were not reused")
        .unwrap();
    assert_eq!(s.connection_id, open[0].connection_id);
}

#[tokio::test]
async fn dials_are_staggered_and_the_first_to_connect_wins() {
    let b = start(config(B));
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    let nobody = std::net::UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();

    // The dead address first: the live one is tried 250 ms later and wins.
    let a = start(config(A));
    let _allow = b.allow_peer(entry(&a, b""));
    a.add_candidates(
        B,
        CandidateSource::Backend,
        vec![nobody, addr(&b)],
        b.spki_sha256(),
    );
    let started = std::time::Instant::now();
    a.open_stream(B, ECHO, vec![]).await.unwrap();
    let took = started.elapsed();
    assert!(took >= Duration::from_millis(250), "{took:?}");
    assert!(took < Duration::from_secs(2), "{took:?}");

    // The live address first: no wait for the stagger.
    let c = start(config("dev-c"));
    let _allow_c = b.allow_peer(entry(&c, b""));
    c.add_candidates(
        B,
        CandidateSource::Backend,
        vec![addr(&b), nobody],
        b.spki_sha256(),
    );
    let started = std::time::Instant::now();
    c.open_stream(B, ECHO, vec![]).await.unwrap();
    assert!(
        started.elapsed() < Duration::from_millis(250),
        "{:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn a_connection_outlives_many_finished_streams() {
    let a = start(config(A));
    let b = start(config(B));
    b.on_stream(ECHO, PurposeLimits { max_frame: 1024 }, Echo);
    introduce(&a, &b);
    let _allow = b.allow_peer(entry(&a, b""));
    let _warm = a.keep_warm(B, "test");
    for i in 0..100u32 {
        let mut s = tokio::time::timeout(Duration::from_secs(5), a.open_stream(B, ECHO, vec![]))
            .await
            .unwrap_or_else(|_| panic!("stream {i} never opened"))
            .unwrap();
        s.write_frame(&i.to_be_bytes()).await.unwrap();
        assert_eq!(s.read_frame().await.unwrap().unwrap(), i.to_be_bytes());
    }
}

#[tokio::test]
async fn a_second_connection_from_one_device_retires_the_first_with_duplicate() {
    let b = start(config(B));
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    let key = DeviceKey::ephemeral();
    let _allow = b.allow_peer(AllowEntry {
        peer_spki_sha256: key.spki_sha256(),
        peer_device_id: A.into(),
        purpose: ECHO.into(),
        context_match: vec![],
        holder: "test".into(),
    });
    let connect = || async {
        let (endpoint, client) = raw_client(&key, b.spki_sha256());
        let conn = endpoint
            .connect_with(client, addr(&b), tls::SERVER_NAME)
            .unwrap()
            .await
            .unwrap();
        assert!(raw_open(&conn, A, b"").await.ok);
        (endpoint, conn)
    };
    let (_e1, first) = connect().await;
    let (_e2, second) = connect().await;
    let closed = tokio::time::timeout(Duration::from_secs(5), first.closed())
        .await
        .expect("the first connection stayed open");
    match closed {
        quinn::ConnectionError::ApplicationClosed(close) => {
            assert_eq!(close.error_code.into_inner(), codes::DUPLICATE as u64)
        }
        other => panic!("expected a duplicate close, got {other:?}"),
    }
    assert!(second.close_reason().is_none());
    assert_eq!(b.connections(), 1);
}

/// Both devices dialed (a pool's two members on `PoolLinks`) and the peer
/// closes ours as the duplicate (§5.1) while our stream on it is opening:
/// the stream opens on the connection the peer kept. `A` is a raw peer
/// with the lower device id, so its dial is the one kept.
#[tokio::test]
async fn a_stream_caught_by_the_duplicate_rule_opens_on_the_kept_connection() {
    let key_a = DeviceKey::ephemeral();
    let b = start(config(B));
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    let _allow = b.allow_peer(AllowEntry {
        peer_spki_sha256: key_a.spki_sha256(),
        peer_device_id: A.into(),
        purpose: ECHO.into(),
        context_match: vec![],
        holder: "test".into(),
    });
    let server = quinn::ServerConfig::with_crypto(Arc::new(tls::server_config(&key_a).unwrap()));
    let endpoint = quinn::Endpoint::server(server, "127.0.0.1:0".parse().unwrap()).unwrap();
    b.add_candidates(
        A,
        CandidateSource::Backend,
        vec![endpoint.local_addr().unwrap()],
        key_a.spki_sha256(),
    );
    let (b_addr, b_pin) = (addr(&b), b.spki_sha256());
    let peer = tokio::spawn(async move {
        // B's dial: read its stream's header, then retire it as the duplicate.
        let ours = endpoint.accept().await.unwrap().await.unwrap();
        let (_send, mut recv) = ours.accept_bi().await.unwrap();
        let _: nodea_proto::StreamHeader =
            nodea_p2p::frame::read_msg(&mut recv, nodea_p2p::frame::HEADER_MAX)
                .await
                .unwrap();
        ours.close(quinn::VarInt::from_u32(codes::DUPLICATE), b"duplicate");
        // A's own dial, which B learns is A's on its first stream.
        let (client, config) = raw_client(&key_a, b_pin);
        let kept = client
            .connect_with(config, b_addr, tls::SERVER_NAME)
            .unwrap()
            .await
            .unwrap();
        assert!(raw_open(&kept, A, b"").await.ok);
        let (mut send, mut recv) = kept.accept_bi().await.unwrap();
        let header: nodea_proto::StreamHeader =
            nodea_p2p::frame::read_msg(&mut recv, nodea_p2p::frame::HEADER_MAX)
                .await
                .unwrap();
        let accept = nodea_proto::StreamAccept {
            ok: true,
            error: 0,
            message: String::new(),
        };
        nodea_p2p::frame::write_msg(&mut send, &accept)
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_secs(1)).await;
        (header.from_device_id, client, kept, endpoint)
    });

    let opened = tokio::time::timeout(Duration::from_secs(5), b.open_stream(A, ECHO, vec![]))
        .await
        .expect("the stream never opened");
    let opened = opened.unwrap_or_else(|e| panic!("the stream failed: {e}"));
    assert_eq!(Some(opened.connection_id), b.connection_id(A));
    let (from, ..) = peer.await.unwrap();
    assert_eq!(from, B);
}

/// The other side of the same race: a stream whose header is still arriving
/// keeps the connection the duplicate rule retires open until it ends, so it
/// is accepted rather than lost. `A` is a raw peer with the lower device id.
#[tokio::test]
async fn a_retired_connection_waits_for_a_stream_whose_header_is_arriving() {
    use prost::Message;

    let b = start(config(B));
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    let key_a = DeviceKey::ephemeral();
    let _allow = b.allow_peer(AllowEntry {
        peer_spki_sha256: key_a.spki_sha256(),
        peer_device_id: A.into(),
        purpose: ECHO.into(),
        context_match: vec![],
        holder: "test".into(),
    });
    let connect = || async {
        let (endpoint, client) = raw_client(&key_a, b.spki_sha256());
        let conn = endpoint
            .connect_with(client, addr(&b), tls::SERVER_NAME)
            .unwrap()
            .await
            .unwrap();
        assert!(raw_open(&conn, A, b"").await.ok);
        (endpoint, conn)
    };
    let (_e1, first) = connect().await;
    let header = nodea_proto::StreamHeader {
        purpose: ECHO.into(),
        context: vec![],
        from_device_id: A.into(),
        org_proof: vec![],
        grant: vec![],
    }
    .encode_to_vec();
    let mut framed = (header.len() as u32).to_be_bytes().to_vec();
    framed.extend(header);
    let (mut send, mut recv) = first.open_bi().await.unwrap();
    send.write_all(&framed[..1]).await.unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;

    // A dials again: `B` retires `first`, with the header still incomplete.
    let (_e2, _second) = connect().await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    send.write_all(&framed[1..]).await.unwrap();
    let accept: nodea_proto::StreamAccept =
        nodea_p2p::frame::read_msg(&mut recv, nodea_p2p::frame::HEADER_MAX)
            .await
            .expect("the retired connection closed under the stream");
    assert!(accept.ok, "{accept:?}");
    send.finish().unwrap();
    // Its stream done, the retired connection closes as the duplicate.
    let closed = tokio::time::timeout(Duration::from_secs(5), first.closed())
        .await
        .expect("the retired connection stayed open");
    match closed {
        quinn::ConnectionError::ApplicationClosed(close) => {
            assert_eq!(close.error_code.into_inner(), codes::DUPLICATE as u64)
        }
        other => panic!("expected a duplicate close, got {other:?}"),
    }
}
