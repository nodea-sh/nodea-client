//! probe/1 between real endpoints (p2p shared base §6.5, §7.1): org proofs,
//! RTT, bandwidth, refusals, and what the prober reports.

use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::prober::{Prober, ProberConfig};
use nodea_p2p::seal::{hour_now, DiscoveryKey};
use nodea_p2p::{codes, frame, proof, tls, CandidateSource, Config, PeerLinks};
use nodea_proto::{LinkState, PeerLink, StreamAccept, StreamHeader};
use std::sync::Arc;
use std::time::Duration;

fn fast() -> ProberConfig {
    ProberConfig {
        tick: Duration::from_millis(100),
        higher_id_wait: Duration::from_millis(300),
        remeasure: Duration::from_secs(60),
        ..ProberConfig::default()
    }
}

fn node(id: &str, key: &DiscoveryKey) -> (PeerLinks, Prober) {
    node_with(id, key, |_| {}, fast(), DeviceKey::ephemeral())
}

fn node_with(
    id: &str,
    key: &DiscoveryKey,
    tune: impl FnOnce(&mut Config),
    prober: ProberConfig,
    device_key: DeviceKey,
) -> (PeerLinks, Prober) {
    let mut cfg = Config::new(id);
    cfg.bind = "127.0.0.1:0".parse().unwrap();
    cfg.dial_timeout = Duration::from_secs(2);
    tune(&mut cfg);
    let links = PeerLinks::start(cfg, Arc::new(device_key)).unwrap();
    links.set_discovery_key(Some(key.clone()));
    let prober = Prober::start(links.clone(), prober);
    (links, prober)
}

fn introduce(from: &PeerLinks, to: &PeerLinks, source: CandidateSource) {
    from.add_candidates(
        to.device_id(),
        source,
        vec![to.local_addr().unwrap()],
        to.spki_sha256(),
    );
}

async fn report_for(prober: &Prober, peer: &str, want: LinkState) -> PeerLink {
    for _ in 0..100 {
        if let Some(l) = prober
            .report()
            .into_iter()
            .find(|l| l.peer_device_id == peer)
        {
            if l.state == want as i32 {
                return l;
            }
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("no {want:?} report for {peer}: {:?}", prober.report());
}

fn org_key(byte: u8) -> DiscoveryKey {
    DiscoveryKey::new(7, &[byte; 32]).unwrap()
}

#[tokio::test]
async fn two_devices_of_one_org_probe_each_other_and_report_up() {
    let key = org_key(1);
    let (a, pa) = node("dev-a", &key);
    let (b, pb) = node("dev-b", &key);
    introduce(&a, &b, CandidateSource::Backend);
    introduce(&b, &a, CandidateSource::Backend);

    let ab = report_for(&pa, "dev-b", LinkState::Up).await;
    let ba = report_for(&pb, "dev-a", LinkState::Up).await;
    assert_eq!(ab.peer_spki_sha256, b.spki_sha256().to_vec());
    assert_eq!(ba.peer_spki_sha256, a.spki_sha256().to_vec());
    assert!(ab.rtt_p50_us > 0 && ab.rtt_p90_us >= ab.rtt_p50_us);
    assert!(ab.measured_at_ms > 0);
    assert!(!ab.medium.is_empty());
}

#[tokio::test]
async fn an_mdns_candidate_is_probed_too() {
    let key = org_key(1);
    let (a, pa) = node("dev-a", &key);
    let (b, _pb) = node("dev-b", &key);
    introduce(&a, &b, CandidateSource::Mdns);
    report_for(&pa, "dev-b", LinkState::Up).await;
}

#[tokio::test]
async fn another_orgs_device_cannot_probe() {
    let (a, pa) = node("dev-a", &org_key(1));
    let (b, _pb) = node("dev-b", &org_key(2));
    introduce(&a, &b, CandidateSource::Backend);
    let l = report_for(&pa, "dev-b", LinkState::Down).await;
    assert_eq!(l.down_reason.as_deref(), Some("not_allowed"));
}

#[tokio::test]
async fn a_device_without_the_key_is_refused() {
    let (a, pa) = node("dev-a", &org_key(1));
    let (b, _pb) = node("dev-b", &org_key(1));
    b.set_discovery_key(None);
    introduce(&a, &b, CandidateSource::Backend);
    let l = report_for(&pa, "dev-b", LinkState::Down).await;
    assert_eq!(l.down_reason.as_deref(), Some("not_allowed"));
}

#[tokio::test]
async fn a_wrong_pin_is_reported_as_pin_mismatch() {
    let key = org_key(1);
    let (a, pa) = node("dev-a", &key);
    let (b, _pb) = node("dev-b", &key);
    a.add_candidates(
        "dev-b",
        CandidateSource::Mdns,
        vec![b.local_addr().unwrap()],
        DeviceKey::ephemeral().spki_sha256(),
    );
    let l = report_for(&pa, "dev-b", LinkState::Down).await;
    assert_eq!(l.down_reason.as_deref(), Some("pin_mismatch"));
}

#[tokio::test]
async fn an_unreachable_peer_is_reported_down() {
    let key = org_key(1);
    let (a, pa) = node("dev-a", &key);
    let (b, pb) = node("dev-b", &key);
    let gone = b.local_addr().unwrap();
    let spki = b.spki_sha256();
    b.shutdown().await;
    drop((b, pb));
    a.add_candidates("dev-b", CandidateSource::Backend, vec![gone], spki);
    let l = report_for(&pa, "dev-b", LinkState::Down).await;
    assert_eq!(l.down_reason.as_deref(), Some("unreachable"));
}

#[tokio::test]
async fn bandwidth_is_measured_on_request() {
    let key = org_key(1);
    let (a, pa) = node("dev-a", &key);
    let (b, _pb) = node("dev-b", &key);
    introduce(&a, &b, CandidateSource::Backend);
    report_for(&pa, "dev-b", LinkState::Up).await;

    pa.request_bandwidth("dev-b", 8 * 1024 * 1024);
    for _ in 0..100 {
        let l = report_for(&pa, "dev-b", LinkState::Up).await;
        if let Some(mbps) = l.mbps {
            assert!(mbps > 0);
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("no bandwidth figure: {:?}", pa.report());
}

#[tokio::test]
async fn a_dropped_candidate_leaves_the_report() {
    let key = org_key(1);
    let (a, pa) = node("dev-a", &key);
    let (b, _pb) = node("dev-b", &key);
    introduce(&a, &b, CandidateSource::Backend);
    report_for(&pa, "dev-b", LinkState::Up).await;
    a.retain_candidates(CandidateSource::Backend, &[]);
    for _ in 0..50 {
        if pa.report().is_empty() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("still reported: {:?}", pa.report());
}

/// A raw connection to `to` presenting a fresh key.
async fn raw(to: &PeerLinks) -> (quinn::Endpoint, quinn::Connection) {
    let (crypto, _) = tls::client_config(&DeviceKey::ephemeral(), to.spki_sha256()).unwrap();
    let endpoint = quinn::Endpoint::client("127.0.0.1:0".parse().unwrap()).unwrap();
    let conn = endpoint
        .connect_with(
            quinn::ClientConfig::new(Arc::new(crypto)),
            to.local_addr().unwrap(),
            tls::SERVER_NAME,
        )
        .unwrap()
        .await
        .unwrap();
    (endpoint, conn)
}

async fn probe_with(conn: &quinn::Connection, from: &str, org_proof: Vec<u8>) -> StreamAccept {
    open_probe(conn, from, org_proof, b"rtt").await.0
}

async fn open_probe(
    conn: &quinn::Connection,
    from: &str,
    org_proof: Vec<u8>,
    context: &[u8],
) -> (StreamAccept, quinn::SendStream, quinn::RecvStream) {
    let (mut send, mut recv) = conn.open_bi().await.unwrap();
    let header = StreamHeader {
        purpose: "probe/1".into(),
        context: context.to_vec(),
        from_device_id: from.into(),
        org_proof,
        grant: vec![],
    };
    frame::write_msg(&mut send, &header).await.unwrap();
    let accept = frame::read_msg(&mut recv, frame::HEADER_MAX).await.unwrap();
    (accept, send, recv)
}

#[tokio::test]
async fn a_valid_proof_is_accepted_and_a_replayed_one_is_not() {
    let key = org_key(1);
    let (b, _pb) = node("dev-b", &key);
    let (_e1, first) = raw(&b).await;
    let (_e2, second) = raw(&b).await;
    let exporter = proof::exporter(&first).unwrap();
    let p = proof::make(&key, hour_now(), &exporter, "dev-x");

    assert!(probe_with(&first, "dev-x", p.clone()).await.ok);
    let replayed = probe_with(&second, "dev-y", p.clone()).await;
    assert!(!replayed.ok);
    assert_eq!(replayed.error, codes::NOT_ALLOWED);
    let wrong_key = proof::make(
        &org_key(9),
        hour_now(),
        &proof::exporter(&second).unwrap(),
        "dev-y",
    );
    assert_eq!(
        probe_with(&second, "dev-y", wrong_key).await.error,
        codes::NOT_ALLOWED
    );
}

#[tokio::test]
async fn probes_from_one_peer_are_limited_to_one_per_ten_seconds() {
    let key = org_key(1);
    let (b, _pb) = node("dev-b", &key);
    let (_e, conn) = raw(&b).await;
    let p = proof::make(&key, hour_now(), &proof::exporter(&conn).unwrap(), "dev-x");
    assert!(probe_with(&conn, "dev-x", p.clone()).await.ok);
    let again = probe_with(&conn, "dev-x", p).await;
    assert!(!again.ok);
    assert_eq!(again.error, codes::OVERLOADED);
}

/// Wire bytes of probe/1's bandwidth frames (prober.rs).
const BW_DATA: u8 = 4;
const BW_END: u8 = 5;
const BW_RESULT: u8 = 6;

#[tokio::test]
async fn bandwidth_probes_from_one_peer_are_limited_to_one_per_ten_minutes() {
    let key = org_key(1);
    let (b, _pb) = node("dev-b", &key);
    let (_e, conn) = raw(&b).await;
    let p = proof::make(&key, hour_now(), &proof::exporter(&conn).unwrap(), "dev-x");
    assert!(open_probe(&conn, "dev-x", p.clone(), b"bw").await.0.ok);
    let again = open_probe(&conn, "dev-x", p.clone(), b"bw").await.0;
    assert!(!again.ok);
    assert_eq!(again.error, codes::OVERLOADED);
    // The RTT allowance is separate.
    assert!(probe_with(&conn, "dev-x", p).await.ok);
}

#[tokio::test]
async fn the_bandwidth_sink_times_only_what_follows_the_first_256_kb() {
    let key = org_key(1);
    let (b, _pb) = node("dev-b", &key);
    let (_e, conn) = raw(&b).await;
    let p = proof::make(&key, hour_now(), &proof::exporter(&conn).unwrap(), "dev-x");
    let (accept, mut send, mut recv) = open_probe(&conn, "dev-x", p, b"bw").await;
    assert!(accept.ok);
    let mut chunk = vec![0u8; 128 * 1024 + 1];
    chunk[0] = BW_DATA;
    for _ in 0..4 {
        frame::write_frame(&mut send, &chunk).await.unwrap();
    }
    frame::write_frame(&mut send, &[BW_END]).await.unwrap();
    let result = frame::read_link_frame(&mut recv, 64)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(result.len(), 17);
    assert_eq!(result[0], BW_RESULT);
    // 512 KiB sent: the first two chunks (256 KiB) are the warm-up.
    let counted = u64::from_be_bytes(result[1..9].try_into().unwrap());
    assert_eq!(counted, 2 * 128 * 1024);
}

#[tokio::test]
async fn a_bandwidth_probe_stops_after_about_a_second() {
    let key = org_key(1);
    let (a, pa) = node("dev-a", &key);
    let (b, _pb) = node("dev-b", &key);
    introduce(&a, &b, CandidateSource::Backend);
    report_for(&pa, "dev-b", LinkState::Up).await;

    let started = std::time::Instant::now();
    pa.request_bandwidth("dev-b", 1 << 40);
    loop {
        let l = report_for(&pa, "dev-b", LinkState::Up).await;
        if l.mbps.is_some() {
            break;
        }
        assert!(started.elapsed() < Duration::from_secs(5), "no figure yet");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        started.elapsed() < Duration::from_secs(4),
        "{:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn the_higher_device_id_waits_for_the_lower_one_to_dial() {
    let key = org_key(1);
    let slow = ProberConfig {
        higher_id_wait: Duration::from_millis(1500),
        ..fast()
    };
    // Only the higher id knows the other: it waits before dialing.
    let (a, _pa) = node_with("dev-a", &key, |_| {}, slow.clone(), DeviceKey::ephemeral());
    let (b, pb) = node_with("dev-b", &key, |_| {}, slow.clone(), DeviceKey::ephemeral());
    let started = std::time::Instant::now();
    introduce(&b, &a, CandidateSource::Backend);
    report_for(&pb, "dev-a", LinkState::Up).await;
    assert!(
        started.elapsed() >= Duration::from_millis(1500),
        "{:?}",
        started.elapsed()
    );

    // Only the lower id knows the other: it dials at once.
    let (c, pc) = node_with("dev-c", &key, |_| {}, slow.clone(), DeviceKey::ephemeral());
    let (d, _pd) = node_with("dev-d", &key, |_| {}, slow, DeviceKey::ephemeral());
    let started = std::time::Instant::now();
    introduce(&c, &d, CandidateSource::Backend);
    report_for(&pc, "dev-d", LinkState::Up).await;
    assert!(
        started.elapsed() < Duration::from_millis(1500),
        "{:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn the_budget_limits_probes_and_backend_candidates_come_first() {
    let key = org_key(1);
    let one = ProberConfig {
        budget: 1,
        ..fast()
    };
    let (a, pa) = node_with("dev-a", &key, |_| {}, one, DeviceKey::ephemeral());
    let (b, _pb) = node("dev-b", &key);
    let (c, _pc) = node("dev-c", &key);
    introduce(&a, &b, CandidateSource::Mdns);
    introduce(&a, &c, CandidateSource::Backend);
    report_for(&pa, "dev-c", LinkState::Up).await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    let peers: Vec<String> = pa.report().into_iter().map(|l| l.peer_device_id).collect();
    assert_eq!(peers, vec!["dev-c".to_string()]);
}

#[tokio::test]
async fn a_failed_probe_backs_off_until_an_interface_changes() {
    let key = org_key(1);
    let patient = ProberConfig {
        backoff: vec![Duration::from_secs(3600)],
        ..fast()
    };
    let (a, pa) = node_with("dev-a", &key, |_| {}, patient, DeviceKey::ephemeral());
    // b's address and key are known before b runs.
    let port = std::net::UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let b_key = DeviceKey::ephemeral();
    let b_addr: std::net::SocketAddr = ([127, 0, 0, 1], port).into();
    a.add_candidates(
        "dev-b",
        CandidateSource::Backend,
        vec![b_addr],
        b_key.spki_sha256(),
    );
    report_for(&pa, "dev-b", LinkState::Down).await;

    let (_b, _pb) = node_with("dev-b", &key, |c| c.bind = b_addr, fast(), b_key);
    tokio::time::sleep(Duration::from_secs(3)).await;
    let l = report_for(&pa, "dev-b", LinkState::Down).await;
    assert_eq!(
        l.down_reason.as_deref(),
        Some("unreachable"),
        "retried before the backoff"
    );

    pa.interfaces_changed();
    report_for(&pa, "dev-b", LinkState::Up).await;
}

async fn connections(links: &PeerLinks, want: usize) {
    for _ in 0..50 {
        if links.connected_peers().len() == want {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!(
        "{} connections, wanted {want}",
        links.connected_peers().len()
    );
}

#[tokio::test]
async fn a_probe_connection_is_closed_after_measuring_unless_held() {
    let key = org_key(1);
    // b takes one connection at a time: a finished probe must give it back.
    let (b, _pb) = node_with(
        "dev-b",
        &key,
        |c| c.max_connections = 1,
        fast(),
        DeviceKey::ephemeral(),
    );
    let (a, pa) = node("dev-a", &key);
    introduce(&a, &b, CandidateSource::Backend);
    report_for(&pa, "dev-b", LinkState::Up).await;
    connections(&a, 0).await;
    connections(&b, 0).await;

    let (c, pc) = node("dev-c", &key);
    introduce(&c, &b, CandidateSource::Backend);
    report_for(&pc, "dev-b", LinkState::Up).await;
    connections(&c, 0).await;

    // Held by a purpose, the connection outlives the probe.
    let _warm = c.keep_warm("dev-b", "test");
    connections(&c, 1).await;
    pc.interfaces_changed();
    tokio::time::sleep(Duration::from_secs(1)).await;
    report_for(&pc, "dev-b", LinkState::Up).await;
    connections(&c, 1).await;
}

#[tokio::test]
async fn a_rate_limited_reprobe_keeps_the_link_up() {
    let key = org_key(1);
    let (a, pa) = node("dev-a", &key);
    let (b, _pb) = node("dev-b", &key);
    introduce(&a, &b, CandidateSource::Backend);
    report_for(&pa, "dev-b", LinkState::Up).await;
    // An interface change re-probes at once; b refuses within its 10 s window.
    pa.interfaces_changed();
    for _ in 0..15 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        let l = pa
            .report()
            .into_iter()
            .find(|l| l.peer_device_id == "dev-b");
        assert_eq!(l.map(|l| l.state), Some(LinkState::Up as i32));
    }
}

/// Two certified devices of org 7 (B3), each with its own trust.
fn certified_pair(key: &DiscoveryKey) -> ((PeerLinks, Prober), (PeerLinks, Prober)) {
    use nodea_p2p::pki::{Clock, Trust};
    use nodea_p2p::testing::{GrantKey, TestCa};
    let ca = TestCa::new();
    let grants = GrantKey::new();
    let certified = |id: &str| {
        let device_key = DeviceKey::ephemeral();
        let cert = ca.issue_now(&device_key, id, 7);
        let trust = Trust::new(
            id,
            &device_key,
            cert,
            vec![ca.root_der.clone()],
            vec![grants.entry()],
            Clock::System,
        )
        .unwrap();
        let (links, prober) = node_with(id, key, |_| {}, fast(), device_key);
        links.set_trust(Some(trust)).unwrap();
        (links, prober)
    };
    (certified("dev-a"), certified("dev-b"))
}

#[tokio::test]
async fn a_certificate_does_not_stand_in_for_a_wrong_mdns_pin() {
    // An mDNS announcement names a key that is not dev-b's. Even with both
    // devices certified, a pair found only by mDNS must match its pin, in
    // either direction: dev-b dialing dev-a does not make dev-b usable to
    // dev-a under the wrong pin (base §6.4; e2e test_fake_mdns_key_not_direct).
    let key = org_key(1);
    let ((a, pa), (b, _pb)) = certified_pair(&key);
    a.add_candidates(
        "dev-b",
        CandidateSource::Mdns,
        vec![b.local_addr().unwrap()],
        DeviceKey::ephemeral().spki_sha256(),
    );
    introduce(&b, &a, CandidateSource::Mdns);
    let l = report_for(&pa, "dev-b", LinkState::Down).await;
    assert_eq!(l.down_reason.as_deref(), Some("pin_mismatch"));
    for _ in 0..30 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        let l = pa
            .report()
            .into_iter()
            .find(|l| l.peer_device_id == "dev-b");
        assert_ne!(l.map(|l| l.state), Some(LinkState::Up as i32));
    }
}

#[tokio::test]
async fn a_certificate_stands_in_for_a_stale_backend_pin() {
    let key = org_key(1);
    let ((a, pa), (b, _pb)) = certified_pair(&key);
    a.add_candidates(
        "dev-b",
        CandidateSource::Backend,
        vec![b.local_addr().unwrap()],
        DeviceKey::ephemeral().spki_sha256(),
    );
    report_for(&pa, "dev-b", LinkState::Up).await;
}
