//! B3 in the node's P2P runtime (base appendix A, revision 3.2): asking for
//! a certificate, applying `DeviceCert` and `PeerRevocations`, renewal at
//! half life, offline mode at the backend grace, `CertificateReport`, grants
//! in `P2PTestOpen` and the test-only clock-offset switch. The backend is
//! played by the test through each runtime's outbox.

use nodea_node::p2p::{P2pOptions, P2pRuntime};
use nodea_node::proto::{
    p2p_test_command::Op, stream_events_request::Msg, Candidate, DeviceCert, DiscoveryKey,
    GrantKey as GrantKeyMsg, P2pTestCommand, P2pTestOpen, P2pTestReport, PeerCandidate,
    PeerCandidates, PeerRevocations, StreamEventsRequest,
};
use nodea_node::protocol::P2pMessage;
use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::pki;
use nodea_p2p::testing::{unix_now, GrantKey, TestCa};
use std::sync::Arc;
use std::time::{Duration, SystemTime};
use tokio::sync::mpsc;

const ORG: i64 = 7;

struct Node {
    id: &'static str,
    rt: P2pRuntime,
    key: Arc<DeviceKey>,
    rx: mpsc::Receiver<StreamEventsRequest>,
    session: Option<nodea_node::p2p::SessionGuard>,
}

fn options() -> P2pOptions {
    let mut opts = P2pOptions {
        mdns: false,
        test_mode: true,
        ..P2pOptions::default()
    };
    opts.prober.tick = Duration::from_millis(100);
    opts.report_every = Duration::from_millis(200);
    opts.report_min_gap = Duration::from_millis(100);
    opts
}

async fn node(id: &'static str, opts: P2pOptions) -> Node {
    let key = Arc::new(DeviceKey::ephemeral());
    let rt = P2pRuntime::new(id, Some(key.clone()), opts);
    let (tx, rx) = mpsc::channel(1024);
    let session = Some(rt.session(tx).await);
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
        session,
    }
}

async fn next<T>(
    rx: &mut mpsc::Receiver<StreamEventsRequest>,
    within: Duration,
    mut pick: impl FnMut(Msg) -> Option<T>,
) -> Option<T> {
    let deadline = tokio::time::Instant::now() + within;
    loop {
        let m = tokio::time::timeout_at(deadline, rx.recv()).await.ok()??;
        if let Some(found) = m.msg.and_then(&mut pick) {
            return Some(found);
        }
    }
}

fn cert_msg(ca: &TestCa, grants: &GrantKey, cert: Vec<u8>, server_time_ms: i64) -> P2pMessage {
    let (kid, spki_der) = grants.entry();
    P2pMessage::DeviceCert(DeviceCert {
        cert_der: cert,
        ca_roots_der: vec![ca.root_der.clone()],
        grant_keys: vec![GrantKeyMsg { kid, spki_der }],
        server_time_ms,
        extra_signatures: vec![],
        error: String::new(),
    })
}

fn now_ms() -> i64 {
    unix_now() * 1000
}

async fn certify(n: &Node, ca: &TestCa, grants: &GrantKey) -> Vec<u8> {
    let cert = ca.issue_now(&n.key, n.id, ORG);
    n.rt.handle(cert_msg(ca, grants, cert.clone(), now_ms()))
        .await;
    cert
}

async fn introduce(n: &Node, peer: &Node) {
    let port = peer.rt.links().await.unwrap().local_addr().unwrap().port() as u32;
    n.rt.handle(P2pMessage::PeerCandidates(PeerCandidates {
        peers: vec![PeerCandidate {
            device_id: peer.id.into(),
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

async fn open_with_grant(
    n: &mut Node,
    id: &str,
    to: &str,
    grant: Vec<u8>,
    hold_ms: u32,
) -> P2pTestReport {
    n.rt.handle(P2pMessage::TestCommand(P2pTestCommand {
        command_id: id.into(),
        op: Some(Op::Open(P2pTestOpen {
            peer_device_id: to.into(),
            frame_sizes: vec![10],
            hold_ms,
            grant,
            ..Default::default()
        })),
    }))
    .await;
    let id = id.to_string();
    next(&mut n.rx, Duration::from_secs(15), move |m| match m {
        Msg::P2pTestReport(r) if r.command_id == id => Some(r),
        _ => None,
    })
    .await
    .expect("a test report")
}

fn serial(cert: &[u8]) -> Vec<u8> {
    pki::parse(&cert.to_vec().into()).unwrap().serial
}

#[tokio::test]
async fn a_discovery_key_requests_a_certificate_for_our_key() {
    let mut a = node("dev-a", options()).await;
    let req = next(&mut a.rx, Duration::from_secs(5), |m| match m {
        Msg::DeviceCertRequest(r) => Some(r),
        _ => None,
    })
    .await
    .expect("a DeviceCertRequest");
    assert_eq!(req.spki_der, a.key.spki_der());
}

#[tokio::test]
async fn a_device_cert_is_applied() {
    let a = node("dev-a", options()).await;
    let (ca, grants) = (TestCa::new(), GrantKey::new());
    let cert = certify(&a, &ca, &grants).await;
    let trust = a.rt.links().await.unwrap().trust().expect("trust applied");
    assert_eq!(trust.own().serial, serial(&cert));
    assert_eq!(trust.organization_id(), ORG);
    assert!(trust.grant_key(&grants.kid).is_some());
}

#[tokio::test]
async fn a_device_cert_error_or_another_key_changes_nothing() {
    let a = node("dev-a", options()).await;
    let ca = TestCa::new();
    let grants = GrantKey::new();
    a.rt.handle(P2pMessage::DeviceCert(DeviceCert {
        error: "key_mismatch".into(),
        ..Default::default()
    }))
    .await;
    let other = DeviceKey::ephemeral();
    let wrong = ca.issue_now(&other, "dev-a", ORG);
    a.rt.handle(cert_msg(&ca, &grants, wrong, now_ms())).await;
    assert!(a.rt.links().await.unwrap().trust().is_none());
}

#[tokio::test]
async fn the_node_asks_for_a_new_certificate_at_half_life() {
    let mut a = node("dev-a", options()).await;
    let (ca, grants) = (TestCa::new(), GrantKey::new());
    // Issued 2 s ago for 6 s: half life is 1 s from now.
    let now = SystemTime::now();
    let cert = ca.issue_for(
        &a.key,
        "dev-a",
        ORG,
        now - Duration::from_secs(2),
        now + Duration::from_secs(4),
    );
    // The request sent on the discovery key.
    next(&mut a.rx, Duration::from_secs(5), |m| {
        matches!(m, Msg::DeviceCertRequest(_)).then_some(())
    })
    .await
    .unwrap();
    a.rt.handle(cert_msg(&ca, &grants, cert, now_ms())).await;
    let renewal = next(&mut a.rx, Duration::from_secs(4), |m| {
        matches!(m, Msg::DeviceCertRequest(_)).then_some(())
    })
    .await;
    assert!(renewal.is_some(), "renewal requested at half life");
}

#[tokio::test]
async fn a_test_open_carries_a_grant_over_a_certified_link() {
    let mut a = node("dev-a", options()).await;
    let b = node("dev-b", options()).await;
    let (ca, grants) = (TestCa::new(), GrantKey::new());
    let a_cert = certify(&a, &ca, &grants).await;
    certify(&b, &ca, &grants).await;
    introduce(&a, &b).await;
    let now = unix_now();
    let g = grants.grant(ORG, "dev-a", "dev-b", "echo/1", now, now + 60);
    let r = open_with_grant(&mut a, "c1", "dev-b", g, 0).await;
    assert!(r.ok, "{r:?}");
    assert_eq!(r.frames_echoed, 1);
    assert_eq!(r.certified_connections, 1);
    assert_eq!(r.cert_serial, serial(&a_cert));
}

#[tokio::test]
async fn revocations_drop_the_revoked_peer() {
    let mut a = node("dev-a", options()).await;
    let b = node("dev-b", options()).await;
    let (ca, grants) = (TestCa::new(), GrantKey::new());
    let a_cert = certify(&a, &ca, &grants).await;
    certify(&b, &ca, &grants).await;
    introduce(&a, &b).await;
    let now = unix_now();
    let g = grants.grant(ORG, "dev-a", "dev-b", "echo/1", now, now + 60);
    assert!(
        open_with_grant(&mut a, "c1", "dev-b", g.clone(), 0)
            .await
            .ok
    );

    b.rt.handle(P2pMessage::PeerRevocations(PeerRevocations {
        serials: vec![serial(&a_cert)],
    }))
    .await;
    let links = b.rt.links().await.unwrap();
    for _ in 0..50 {
        if links.connections() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(links.connections(), 0);
    assert!(!open_with_grant(&mut a, "c2", "dev-b", g, 0).await.ok);
}

#[tokio::test]
async fn revocations_before_the_certificate_are_kept_and_applied() {
    let mut a = node("dev-a", options()).await;
    let b = node("dev-b", options()).await;
    let (ca, grants) = (TestCa::new(), GrantKey::new());
    let a_cert = ca.issue_now(&a.key, "dev-a", ORG);
    // The list arrives first (session open), then the certificate.
    b.rt.handle(P2pMessage::PeerRevocations(PeerRevocations {
        serials: vec![serial(&a_cert)],
    }))
    .await;
    a.rt.handle(cert_msg(&ca, &grants, a_cert, now_ms())).await;
    certify(&b, &ca, &grants).await;
    introduce(&a, &b).await;
    let now = unix_now();
    let g = grants.grant(ORG, "dev-a", "dev-b", "echo/1", now, now + 60);
    assert!(!open_with_grant(&mut a, "c1", "dev-b", g, 0).await.ok);
}

#[tokio::test]
async fn the_grace_with_trust_keeps_certified_links() {
    let mut a = node("dev-a", options()).await;
    let mut opts = options();
    opts.backend_grace = Duration::from_millis(300);
    let mut b = node("dev-b", opts).await;
    let (ca, grants) = (TestCa::new(), GrantKey::new());
    certify(&a, &ca, &grants).await;
    certify(&b, &ca, &grants).await;
    introduce(&a, &b).await;

    drop(b.session.take());
    tokio::time::sleep(Duration::from_millis(600)).await;
    let links = b.rt.links().await.unwrap();
    assert!(links.is_offline() && !links.is_suspended());

    // Backend gone on dev-b's side: a grant stream still opens and holds.
    let now = unix_now();
    let g = grants.grant(ORG, "dev-a", "dev-b", "echo/1", now, now + 60);
    let r = open_with_grant(&mut a, "c1", "dev-b", g, 500).await;
    assert!(r.ok, "{r:?}");

    // Back: DiscoveryKey on the new session resumes everything.
    let (tx, rx) = mpsc::channel(64);
    b.rx = rx;
    b.session = Some(b.rt.session(tx).await);
    b.rt.handle(P2pMessage::DiscoveryKey(DiscoveryKey {
        key: vec![3; 32],
        key_id: 1,
        ..Default::default()
    }))
    .await;
    assert!(!links.is_offline());
}

#[tokio::test]
async fn seen_certificates_are_reported_once() {
    let mut a = node("dev-a", options()).await;
    let mut b = node("dev-b", options()).await;
    let (ca, grants) = (TestCa::new(), GrantKey::new());
    let a_cert = certify(&a, &ca, &grants).await;
    certify(&b, &ca, &grants).await;
    introduce(&a, &b).await;
    let now = unix_now();
    let g = grants.grant(ORG, "dev-a", "dev-b", "echo/1", now, now + 60);
    assert!(open_with_grant(&mut a, "c1", "dev-b", g, 0).await.ok);

    let report = next(&mut b.rx, Duration::from_secs(5), |m| match m {
        Msg::CertificateReport(r) => Some(r),
        _ => None,
    })
    .await
    .expect("a CertificateReport");
    assert_eq!(report.certificates.len(), 1);
    let seen = &report.certificates[0];
    assert_eq!(seen.device_id, "dev-a");
    assert_eq!(seen.serial, serial(&a_cert));
    assert_eq!(
        seen.cert_sha256,
        nodea_p2p::keystore::sha256(&a_cert).to_vec()
    );
    assert!(seen.seen_at_ms > 0);
    let again = next(&mut b.rx, Duration::from_secs(1), |m| match m {
        Msg::CertificateReport(r) => Some(r),
        _ => None,
    })
    .await;
    assert!(again.is_none(), "reported once");
}

/// The backend's clock is 10 minutes ahead and the certificate starts 5
/// minutes from now on this machine's clock (scenario N12's shape).
async fn skewed(no_clock_offset: bool) -> bool {
    let mut opts = options();
    opts.no_clock_offset = no_clock_offset;
    let a = node("dev-a", opts).await;
    let (ca, grants) = (TestCa::new(), GrantKey::new());
    let start = SystemTime::now() + Duration::from_secs(300);
    let cert = ca.issue_for(
        &a.key,
        "dev-a",
        ORG,
        start,
        start + Duration::from_secs(24 * 3600),
    );
    a.rt.handle(cert_msg(&ca, &grants, cert, now_ms() + 10 * 60 * 1000))
        .await;
    a.rt.links().await.unwrap().trust().is_some()
}

#[tokio::test]
async fn the_backend_clock_offset_is_used() {
    assert!(skewed(false).await);
}

#[tokio::test]
async fn without_the_offset_a_skewed_clock_fails() {
    assert!(!skewed(true).await);
}
