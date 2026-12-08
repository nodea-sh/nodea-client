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
    let mut cfg = Config::new(id);
    cfg.bind = "127.0.0.1:0".parse().unwrap();
    cfg.dial_timeout = Duration::from_secs(2);
    let links = PeerLinks::start(cfg, Arc::new(DeviceKey::ephemeral())).unwrap();
    links.set_discovery_key(Some(key.clone()));
    let prober = Prober::start(links.clone(), fast());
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
    let (mut send, mut recv) = conn.open_bi().await.unwrap();
    let header = StreamHeader {
        purpose: "probe/1".into(),
        context: b"rtt".to_vec(),
        from_device_id: from.into(),
        org_proof,
        grant: vec![],
    };
    frame::write_msg(&mut send, &header).await.unwrap();
    frame::read_msg(&mut recv, frame::HEADER_MAX).await.unwrap()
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
