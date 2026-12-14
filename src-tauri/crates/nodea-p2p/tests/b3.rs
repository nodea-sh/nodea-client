//! B3 on PeerLinks over real QUIC on loopback (base appendix A, revision
//! 3.2): verifier path 2, grant-authorised streams, revocations, offline mode
//! and the seen-certificate report. Path 1 is covered, unchanged, by link.rs.

use nodea_p2p::echo::{Echo, PURPOSE as ECHO};
use nodea_p2p::grant::Grant;
use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::links::{BoxFuture, PeerStream};
use nodea_p2p::pki::{self, Clock, Trust};
use nodea_p2p::testing::{unix_now, GrantKey, TestCa};
use nodea_p2p::{
    codes, AllowEntry, CandidateSource, Config, LinkError, OpenedStream, PeerLinks, PurposeLimits,
    StreamHandler,
};
use nodea_proto::StreamHeader;
use rustls::pki_types::CertificateDer;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

const A: &str = "dev-a";
const B: &str = "dev-b";
const ORG: i64 = 7;
/// A purpose that takes grants, for these tests.
const GRANTED: &str = "granted/1";

/// Echo that also accepts grants whose scope names model `m-1`, and keeps
/// the grants its streams were accepted on.
#[derive(Clone, Default)]
struct GrantedEcho {
    seen: Arc<Mutex<Vec<Grant>>>,
}

impl StreamHandler for GrantedEcho {
    fn check(&self, entry: Option<&AllowEntry>, header: &StreamHeader) -> Result<(), u32> {
        Echo.check(entry, header)
    }

    fn check_grant(&self, grant: &Grant, _header: &StreamHeader) -> Result<(), u32> {
        match grant.scope_text("model") {
            Some("m-1") => Ok(()),
            _ => Err(codes::SCOPE_REFUSED),
        }
    }

    fn serve<'a>(&'a self, stream: &'a mut PeerStream) -> BoxFuture<'a> {
        if let Some(g) = &stream.grant {
            self.seen.lock().unwrap().push(g.clone());
        }
        Box::pin(async move {
            while let Ok(Some(frame)) = stream.read_frame().await {
                if stream.write_frame(&frame).await.is_err() {
                    return;
                }
            }
        })
    }
}

struct Node {
    links: PeerLinks,
    cert: Vec<u8>,
}

struct World {
    ca: TestCa,
    grants: GrantKey,
    a: Node,
    b: Node,
    handler: GrantedEcho,
}

fn start(id: &str) -> (PeerLinks, Arc<DeviceKey>) {
    start_with(id, &|_| {})
}

fn start_with(id: &str, tweak: &dyn Fn(&mut Config)) -> (PeerLinks, Arc<DeviceKey>) {
    let mut cfg = Config::new(id);
    cfg.bind = "127.0.0.1:0".parse().unwrap();
    tweak(&mut cfg);
    let key = Arc::new(DeviceKey::ephemeral());
    (PeerLinks::start(cfg, key.clone()).unwrap(), key)
}

fn trust_for(ca: &TestCa, grants: &GrantKey, id: &str, key: &DeviceKey, cert: Vec<u8>) -> Trust {
    Trust::new(
        id,
        key,
        cert,
        vec![ca.root_der.clone()],
        vec![grants.entry()],
        Clock::System,
    )
    .unwrap()
}

/// Two certified devices of one org; `a` knows `b`'s address and key from
/// the backend; `b` serves `echo/1` and `granted/1`.
fn world() -> World {
    world_with(&|_| {})
}

/// `world`, with both devices' configs changed by `tweak`.
fn world_with(tweak: &dyn Fn(&mut Config)) -> World {
    let ca = TestCa::new();
    let grants = GrantKey::new();
    let handler = GrantedEcho::default();
    let node = |id: &str| {
        let (links, key) = start_with(id, tweak);
        let cert = ca.issue_now(&key, id, ORG);
        links
            .set_trust(Some(trust_for(&ca, &grants, id, &key, cert.clone())))
            .unwrap();
        Node { links, cert }
    };
    let (a, b) = (node(A), node(B));
    b.links.on_stream(ECHO, PurposeLimits::default(), Echo);
    b.links
        .on_stream(GRANTED, PurposeLimits::default(), handler.clone());
    introduce(&a.links, &b.links, b.links.spki_sha256());
    World {
        ca,
        grants,
        a,
        b,
        handler,
    }
}

fn introduce(from: &PeerLinks, to: &PeerLinks, pin: [u8; 32]) {
    from.add_candidates(
        to.device_id(),
        CandidateSource::Backend,
        vec![to.local_addr().unwrap()],
        pin,
    );
}

fn grant(w: &World, from: &str, to: &str, purpose: &str, life: i64) -> Vec<u8> {
    let now = unix_now();
    w.grants.grant(ORG, from, to, purpose, now, now + life)
}

fn refused_code(r: Result<OpenedStream, LinkError>) -> u32 {
    match r {
        Err(LinkError::Refused { code, .. }) => code,
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(_) => panic!("expected a refusal, got a stream"),
    }
}

async fn echoes(s: &mut OpenedStream) -> bool {
    s.write_frame(b"hello").await.is_ok()
        && matches!(s.read_frame().await, Ok(Some(f)) if f == b"hello")
}

async fn eventually(mut check: impl FnMut() -> bool) -> bool {
    for _ in 0..100 {
        if check() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    false
}

fn serial_of(cert: &[u8]) -> Vec<u8> {
    pki::parse(&CertificateDer::from(cert.to_vec()))
        .unwrap()
        .serial
}

#[tokio::test]
async fn a_grant_opens_a_stream_without_an_allow_entry() {
    let w = world();
    let g = grant(&w, A, B, GRANTED, 60);
    let mut s =
        w.a.links
            .open_stream_with_grant(B, GRANTED, vec![], g)
            .await
            .unwrap();
    assert!(echoes(&mut s).await);
    assert_eq!(w.b.links.allow_entries(), 0);
    assert_eq!(w.b.links.certified_connections(), 1);
}

#[tokio::test]
async fn a_leased_connection_stays_open_while_idle_on_both_ends() {
    // Project 2 §7 (N27): the requester holds its connection to a leased
    // device so its keep-alives keep the NAT mappings for the next request.
    // The provider serves on a grant, with no allow entry, so nothing holds
    // it there: it must not close a connection the peer dialed and holds.
    let w = world_with(&|c| {
        c.idle_timeout = Duration::from_secs(2);
        c.keep_alive = Duration::from_millis(500);
    });
    w.a.links.add_candidates(
        B,
        CandidateSource::Lease,
        vec![w.b.links.local_addr().unwrap()],
        w.b.links.spki_sha256(),
    );
    let g = grant(&w, A, B, GRANTED, 60);
    let mut s =
        w.a.links
            .open_stream_with_grant(B, GRANTED, vec![], g)
            .await
            .unwrap();
    assert!(echoes(&mut s).await);
    drop(s);
    assert_eq!(w.b.links.allow_entries(), 0);

    tokio::time::sleep(Duration::from_secs(8)).await;
    assert_eq!(
        w.a.links.connections(),
        1,
        "the requester holds it by the lease"
    );
    assert_eq!(
        w.b.links.connections(),
        1,
        "the provider keeps the requester's connection"
    );

    // No lease names B any more: the requester reaps it, which closes it on
    // both ends.
    w.a.links.retain_candidates(CandidateSource::Lease, &[]);
    for _ in 0..100 {
        if w.a.links.connections() == 0 && w.b.links.connections() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(w.a.links.connections(), 0, "reaped once no lease holds it");
    assert_eq!(w.b.links.connections(), 0, "closed on the provider too");
}

#[tokio::test]
async fn a_connection_made_before_the_certificates_is_renewed_for_a_grant() {
    // Linked on path 1 before either side had a certificate, as happens
    // between the discovery key and the first DeviceCert.
    let ca = TestCa::new();
    let grants = GrantKey::new();
    let (a, a_key) = start(A);
    let (b, b_key) = start(B);
    b.on_stream(ECHO, PurposeLimits::default(), Echo);
    b.on_stream(GRANTED, PurposeLimits::default(), GrantedEcho::default());
    introduce(&a, &b, b.spki_sha256());
    let _allow = b.allow_peer(AllowEntry {
        peer_spki_sha256: a.spki_sha256(),
        peer_device_id: A.into(),
        purpose: ECHO.into(),
        context_match: vec![],
        holder: "test".into(),
    });
    drop(a.open_stream(B, ECHO, vec![]).await.unwrap());
    let before = a.connection_id(B).unwrap();

    let a_cert = ca.issue_now(&a_key, A, ORG);
    a.set_trust(Some(trust_for(&ca, &grants, A, &a_key, a_cert)))
        .unwrap();
    let b_cert = ca.issue_now(&b_key, B, ORG);
    b.set_trust(Some(trust_for(&ca, &grants, B, &b_key, b_cert)))
        .unwrap();

    let now = unix_now();
    let g = grants.grant(ORG, A, B, GRANTED, now, now + 60);
    let mut s = a
        .open_stream_with_grant(B, GRANTED, vec![], g)
        .await
        .unwrap();
    assert!(echoes(&mut s).await);
    assert_ne!(s.connection_id, before, "a fresh, certified connection");
}

#[tokio::test]
async fn an_entry_still_opens_a_stream_with_no_grant() {
    let w = world();
    let _allow = w.b.links.allow_peer(AllowEntry {
        peer_spki_sha256: w.a.links.spki_sha256(),
        peer_device_id: A.into(),
        purpose: ECHO.into(),
        context_match: b"ctx".to_vec(),
        holder: "test".into(),
    });
    let mut s =
        w.a.links
            .open_stream(B, ECHO, b"ctx".to_vec())
            .await
            .unwrap();
    assert!(echoes(&mut s).await);
}

#[tokio::test]
async fn the_handler_sees_the_grant_and_can_refuse_its_scope() {
    let w = world();
    let g = grant(&w, A, B, GRANTED, 60);
    let _s =
        w.a.links
            .open_stream_with_grant(B, GRANTED, vec![], g)
            .await
            .unwrap();
    assert!(eventually(|| !w.handler.seen.lock().unwrap().is_empty()).await);
    assert_eq!(w.handler.seen.lock().unwrap()[0].from, A);

    // Same grant fields, another model: the purpose refuses its scope.
    let now = unix_now();
    let mut payload = nodea_p2p::testing::payload(ORG, A, B, GRANTED, now, now + 60);
    let at = payload.windows(3).position(|x| x == b"m-1").unwrap();
    payload[at + 2] = b'2';
    let other_model = w.grants.sign_payload(payload);
    assert_eq!(
        refused_code(
            w.a.links
                .open_stream_with_grant(B, GRANTED, vec![], other_model)
                .await
        ),
        codes::SCOPE_REFUSED
    );
}

#[tokio::test]
async fn a_purpose_that_takes_no_grants_refuses_one() {
    let w = world();
    let g = grant(&w, A, B, ECHO, 60);
    assert_eq!(
        refused_code(w.a.links.open_stream_with_grant(B, ECHO, vec![], g).await),
        codes::GRANT_INVALID
    );
}

#[tokio::test]
async fn a_forged_grant_is_grant_invalid() {
    let w = world();
    let now = unix_now();
    let forged = GrantKey::new().grant(ORG, A, B, GRANTED, now, now + 60);
    assert_eq!(
        refused_code(
            w.a.links
                .open_stream_with_grant(B, GRANTED, vec![], forged)
                .await
        ),
        codes::GRANT_INVALID
    );
}

#[tokio::test]
async fn an_expired_grant_is_grant_invalid() {
    let w = world();
    let now = unix_now();
    let old = w.grants.grant(ORG, A, B, GRANTED, now - 120, now - 60);
    assert_eq!(
        refused_code(
            w.a.links
                .open_stream_with_grant(B, GRANTED, vec![], old)
                .await
        ),
        codes::GRANT_INVALID
    );
}

#[tokio::test]
async fn a_grant_for_another_device_is_grant_invalid() {
    let w = world();
    // Issued to dev-c, replayed by dev-a.
    let g = grant(&w, "dev-c", B, GRANTED, 60);
    assert_eq!(
        refused_code(
            w.a.links
                .open_stream_with_grant(B, GRANTED, vec![], g)
                .await
        ),
        codes::GRANT_INVALID
    );
}

#[tokio::test]
async fn a_grant_from_an_uncertified_peer_is_refused() {
    let w = world();
    // dev-a with its pinned key but no CA certificate (path 1 only).
    let (a, _) = start(A);
    introduce(&a, &w.b.links, w.b.links.spki_sha256());
    let g = grant(&w, A, B, GRANTED, 60);
    assert_eq!(
        refused_code(a.open_stream_with_grant(B, GRANTED, vec![], g).await),
        codes::GRANT_INVALID
    );
}

#[tokio::test]
async fn a_forged_certificate_is_not_path_2() {
    let w = world();
    // dev-a certified by another CA, with a valid grant: not path 2.
    let rogue = TestCa::new();
    let (a, key) = start(A);
    let cert = rogue.issue_now(&key, A, ORG);
    a.set_trust(Some(
        Trust::new(
            A,
            &key,
            cert,
            vec![rogue.root_der.clone()],
            vec![w.grants.entry()],
            Clock::System,
        )
        .unwrap(),
    ))
    .unwrap();
    introduce(&a, &w.b.links, w.b.links.spki_sha256());
    let g = grant(&w, A, B, GRANTED, 60);
    assert_eq!(
        refused_code(a.open_stream_with_grant(B, GRANTED, vec![], g).await),
        codes::GRANT_INVALID
    );
    assert_eq!(w.b.links.certified_connections(), 0);
}

#[tokio::test]
async fn a_stale_pin_accepts_the_certified_device_dialed() {
    let w = world();
    // The backend's pin is out of date; the peer's certificate names dev-b.
    introduce(&w.a.links, &w.b.links, [9; 32]);
    let g = grant(&w, A, B, GRANTED, 60);
    let mut s =
        w.a.links
            .open_stream_with_grant(B, GRANTED, vec![], g)
            .await
            .unwrap();
    assert!(echoes(&mut s).await);
}

#[tokio::test]
async fn a_dial_refuses_a_certificate_of_another_org() {
    let w = world();
    // dev-b certified for org 8 by the same CA, under a stale pin.
    let (b, key) = start(B);
    let cert = w.ca.issue_now(&key, B, ORG + 1);
    b.set_trust(Some(trust_for(&w.ca, &w.grants, B, &key, cert)))
        .unwrap();
    introduce(&w.a.links, &b, [9; 32]);
    assert_eq!(
        w.a.links.open_stream(B, ECHO, vec![]).await.err(),
        Some(LinkError::PinMismatch)
    );
}

#[tokio::test]
async fn a_dial_refuses_a_certificate_for_another_device() {
    let w = world();
    // A real certificate of the org, but for dev-c, answering for dev-b.
    let (c, key) = start("dev-c");
    let cert = w.ca.issue_now(&key, "dev-c", ORG);
    c.set_trust(Some(trust_for(&w.ca, &w.grants, "dev-c", &key, cert)))
        .unwrap();
    w.a.links.add_candidates(
        B,
        CandidateSource::Backend,
        vec![c.local_addr().unwrap()],
        [9; 32],
    );
    assert_eq!(
        w.a.links.open_stream(B, ECHO, vec![]).await.err(),
        Some(LinkError::PinMismatch)
    );
}

#[tokio::test]
async fn a_revoked_peer_is_dropped_within_a_second() {
    let w = world();
    let g = grant(&w, A, B, GRANTED, 60);
    let mut s =
        w.a.links
            .open_stream_with_grant(B, GRANTED, vec![], g)
            .await
            .unwrap();
    assert!(echoes(&mut s).await);

    let started = std::time::Instant::now();
    w.b.links.set_revocations(vec![serial_of(&w.a.cert)]);
    assert!(eventually(|| w.b.links.connections() == 0).await);
    assert!(started.elapsed() < Duration::from_secs(1));

    // And it can't come back.
    let g = grant(&w, A, B, GRANTED, 60);
    assert!(w
        .a
        .links
        .open_stream_with_grant(B, GRANTED, vec![], g)
        .await
        .is_err());
    assert_eq!(w.b.links.certified_connections(), 0);
}

#[tokio::test]
async fn revocations_with_a_leading_zero_still_match() {
    let w = world();
    let g = grant(&w, A, B, GRANTED, 60);
    let _s =
        w.a.links
            .open_stream_with_grant(B, GRANTED, vec![], g)
            .await
            .unwrap();
    let mut padded = vec![0];
    padded.extend(serial_of(&w.a.cert));
    w.b.links.set_revocations(vec![padded]);
    assert!(eventually(|| w.b.links.connections() == 0).await);
}

#[tokio::test]
async fn grants_work_with_the_backend_gone() {
    let w = world();
    w.a.links.go_offline();
    w.b.links.go_offline();
    let g = grant(&w, A, B, GRANTED, 60);
    let mut s =
        w.a.links
            .open_stream_with_grant(B, GRANTED, vec![], g)
            .await
            .unwrap();
    assert!(echoes(&mut s).await);
}

#[tokio::test]
async fn offline_drops_entries_and_pinned_connections() {
    let w = world();
    // dev-p: pinned only, no certificate (path 1).
    let (p, _) = start("dev-p");
    introduce(&p, &w.b.links, w.b.links.spki_sha256());
    let _allow = w.b.links.allow_peer(AllowEntry {
        peer_spki_sha256: p.spki_sha256(),
        peer_device_id: "dev-p".into(),
        purpose: ECHO.into(),
        context_match: vec![],
        holder: "test".into(),
    });
    let _pinned = p.open_stream(B, ECHO, vec![]).await.unwrap();
    let g = grant(&w, A, B, GRANTED, 60);
    let mut certified =
        w.a.links
            .open_stream_with_grant(B, GRANTED, vec![], g)
            .await
            .unwrap();
    assert_eq!(w.b.links.connections(), 2);

    w.b.links.go_offline();

    assert_eq!(w.b.links.allow_entries(), 0);
    assert!(eventually(|| w.b.links.connections() == 1).await);
    assert!(echoes(&mut certified).await, "the certified link stays");
    assert!(p.open_stream(B, ECHO, vec![]).await.is_err());

    w.b.links.resume();
    assert!(!w.b.links.is_offline());
}

#[tokio::test]
async fn offline_keeps_certified_links_until_the_certificate_expires() {
    let ca = TestCa::new();
    let grants = GrantKey::new();
    let (a, a_key) = start(A);
    let (b, b_key) = start(B);
    // dev-a's certificate expires in 2 seconds.
    let soon = ca.issue_for(
        &a_key,
        A,
        ORG,
        SystemTime::now() - Duration::from_secs(300),
        SystemTime::now() + Duration::from_secs(2),
    );
    a.set_trust(Some(trust_for(&ca, &grants, A, &a_key, soon)))
        .unwrap();
    let b_cert = ca.issue_now(&b_key, B, ORG);
    b.set_trust(Some(trust_for(&ca, &grants, B, &b_key, b_cert)))
        .unwrap();
    b.on_stream(GRANTED, PurposeLimits::default(), GrantedEcho::default());
    introduce(&a, &b, b.spki_sha256());
    let now = unix_now();
    let g = grants.grant(ORG, A, B, GRANTED, now, now + 60);
    let _s = a
        .open_stream_with_grant(B, GRANTED, vec![], g)
        .await
        .unwrap();

    b.go_offline();
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(b.connections(), 1, "still certified");
    assert!(
        eventually_for(Duration::from_secs(4), || b.connections() == 0).await,
        "closed once the certificate expired"
    );
}

#[tokio::test]
async fn offline_refuses_a_grant_after_exp() {
    let w = world();
    w.b.links.go_offline();
    let now = unix_now();
    // A 2-second grant: the stream is reset once it expires.
    let g = w.grants.grant(ORG, A, B, GRANTED, now, now + 2);
    let mut s =
        w.a.links
            .open_stream_with_grant(B, GRANTED, vec![], g)
            .await
            .unwrap();
    assert!(echoes(&mut s).await);
    let mut reset = false;
    for _ in 0..40 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if !echoes(&mut s).await {
            reset = true;
            break;
        }
    }
    assert!(reset, "the stream was reset after the grant expired");
    let expired = w.grants.grant(ORG, A, B, GRANTED, now, now + 2);
    assert_eq!(
        refused_code(
            w.a.links
                .open_stream_with_grant(B, GRANTED, vec![], expired)
                .await
        ),
        codes::GRANT_INVALID
    );
}

#[tokio::test]
async fn suspend_still_closes_everything() {
    let w = world();
    let g = grant(&w, A, B, GRANTED, 60);
    let _s =
        w.a.links
            .open_stream_with_grant(B, GRANTED, vec![], g)
            .await
            .unwrap();

    w.b.links.suspend();

    assert!(eventually(|| w.b.links.connections() == 0).await);
    let g = grant(&w, A, B, GRANTED, 60);
    assert!(w
        .a
        .links
        .open_stream_with_grant(B, GRANTED, vec![], g)
        .await
        .is_err());
}

#[tokio::test]
async fn seen_certificates_are_taken_once() {
    let w = world();
    let g = grant(&w, A, B, GRANTED, 60);
    let _s =
        w.a.links
            .open_stream_with_grant(B, GRANTED, vec![], g)
            .await
            .unwrap();

    let seen = w.b.links.take_seen_certificates();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].device_id, A);
    assert_eq!(seen[0].serial, serial_of(&w.a.cert));
    assert_eq!(seen[0].cert_sha256, nodea_p2p::keystore::sha256(&w.a.cert));
    assert!(w.b.links.take_seen_certificates().is_empty());
    // The dialer saw dev-b's.
    assert_eq!(w.a.links.take_seen_certificates()[0].device_id, B);
}

#[tokio::test]
async fn without_trust_nothing_changes() {
    // No set_trust on either side: grants are refused, nothing is seen.
    let (a, _) = start(A);
    let (b, _) = start(B);
    b.on_stream(GRANTED, PurposeLimits::default(), GrantedEcho::default());
    introduce(&a, &b, b.spki_sha256());
    let grants = GrantKey::new();
    let now = unix_now();
    let g = grants.grant(ORG, A, B, GRANTED, now, now + 60);
    assert_eq!(
        refused_code(a.open_stream_with_grant(B, GRANTED, vec![], g).await),
        codes::GRANT_INVALID
    );
    assert!(b.take_seen_certificates().is_empty());
    assert_eq!(b.certified_connections(), 0);
    assert!(b.trust().is_none());
}

async fn eventually_for(limit: Duration, mut check: impl FnMut() -> bool) -> bool {
    let until = std::time::Instant::now() + limit;
    while std::time::Instant::now() < until {
        if check() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    check()
}
