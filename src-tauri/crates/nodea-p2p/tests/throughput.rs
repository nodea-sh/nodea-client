//! Throughput with 16 MiB frames (p2p shared base §5.4, project 1's
//! activation frames), directly and through a blind relay over UDP and TCP
//! (project 2 §8.5). Ignored: a measurement, not a gate. Run with
//! `cargo test -p nodea-p2p --release --test throughput -- --ignored --nocapture --test-threads 1`.
//!
//! The relay tests use the in-process `TestRelay` unless `P2P_BENCH_RELAY_UDP`
//! and `P2P_BENCH_RELAY_TCP` name a real one (the backend's relay server), with
//! `P2P_BENCH_SESSION` (hex) and `P2P_BENCH_TOKEN_A`, `P2P_BENCH_TOKEN_B` (hex,
//! for devices `dev-a` and `dev-b`).

use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::links::{BoxFuture, PeerStream, StreamHandler};
use nodea_p2p::netinfo::Medium;
use nodea_p2p::testing::{RelayMode, TestRelay};
use nodea_p2p::{AllowEntry, CandidateSource, Config, PeerLinks, PurposeLimits};
use nodea_proto::StreamHeader;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

const SINK: &str = "sink/1";
const FRAME: usize = 16 * 1024 * 1024;
const FRAMES: usize = 64;
/// Fewer through the relay: `TestRelay` keeps every byte it forwards.
const RELAY_FRAMES: usize = 8;

/// Reads frames until the sender finishes, then answers with the byte count.
struct Sink;

impl StreamHandler for Sink {
    fn check(&self, entry: Option<&AllowEntry>, _header: &StreamHeader) -> Result<(), u32> {
        entry.map(|_| ()).ok_or(nodea_p2p::codes::NOT_ALLOWED)
    }

    fn serve<'a>(&'a self, stream: &'a mut PeerStream) -> BoxFuture<'a> {
        Box::pin(async move {
            let mut total: u64 = 0;
            while let Ok(Some(frame)) = stream.read_frame().await {
                total += frame.len() as u64;
            }
            let _ = stream.write_frame(&total.to_be_bytes()).await;
        })
    }
}

fn start(id: &str) -> PeerLinks {
    let mut c = Config::new(id);
    c.bind = "127.0.0.1:0".parse().unwrap();
    c.relay_after = Duration::from_millis(100);
    PeerLinks::start(c, Arc::new(DeviceKey::ephemeral())).unwrap()
}

/// `a` may open `SINK` streams to `b`, which it knows at `addrs`.
fn pair(addrs: Vec<SocketAddr>) -> (PeerLinks, PeerLinks) {
    let a = start("dev-a");
    let b = start("dev-b");
    b.on_stream(SINK, PurposeLimits { max_frame: FRAME }, Sink);
    a.add_candidates(
        b.device_id(),
        CandidateSource::Lease,
        addrs,
        b.spki_sha256(),
    );
    let _ = Box::leak(Box::new(b.allow_peer(AllowEntry {
        peer_spki_sha256: a.spki_sha256(),
        peer_device_id: a.device_id().into(),
        purpose: SINK.into(),
        context_match: Vec::new(),
        holder: "bench".into(),
    })));
    (a, b)
}

/// Sends `frames` frames of 16 MiB from `a` to `b` and prints the rate.
async fn measure(what: &str, a: &PeerLinks, frames: usize) -> Medium {
    let payload = vec![0xA5u8; FRAME];
    let mut stream = a.open_stream("dev-b", SINK, Vec::new()).await.unwrap();
    let started = Instant::now();
    for _ in 0..frames {
        stream.write_frame(&payload).await.unwrap();
    }
    stream.send.finish().unwrap();
    let ack = stream.read_frame().await.unwrap().unwrap();
    let elapsed = started.elapsed();

    let bytes = u64::from_be_bytes(ack.try_into().unwrap());
    assert_eq!(bytes, (FRAME * frames) as u64);
    let mbps = bytes as f64 * 8.0 / elapsed.as_secs_f64() / 1e6;
    println!(
        "{what}: {frames} x 16 MiB in {:.2}s: {:.0} Mbit/s ({:.1} ms per frame)",
        elapsed.as_secs_f64(),
        mbps,
        elapsed.as_secs_f64() * 1000.0 / frames as f64
    );
    a.connection_info("dev-b").expect("a connection").2
}

/// A relay session both devices joined: the real relay named by the
/// environment, or a `TestRelay`.
async fn join(a: &PeerLinks, b: &PeerLinks, tcp_only: bool) -> Option<TestRelay> {
    let env = |k: &str| std::env::var(k).ok();
    let (udp, tcp, session, token_a, token_b, relay) =
        match (env("P2P_BENCH_RELAY_UDP"), env("P2P_BENCH_RELAY_TCP")) {
            (Some(udp), Some(tcp)) => {
                let hex = |k: &str| hex::decode(env(k).unwrap_or_else(|| panic!("{k}"))).unwrap();
                let session: [u8; 16] = hex("P2P_BENCH_SESSION").try_into().unwrap();
                (
                    udp.parse().unwrap(),
                    tcp.parse().unwrap(),
                    session,
                    hex("P2P_BENCH_TOKEN_A"),
                    hex("P2P_BENCH_TOKEN_B"),
                    None,
                )
            }
            _ => {
                let relay = TestRelay::new(RelayMode::Forward);
                let session = [9u8; 16];
                (
                    relay.udp().await,
                    relay.tcp().await,
                    session,
                    session.to_vec(),
                    session.to_vec(),
                    Some(relay),
                )
            }
        };
    // A port nothing answers on stands in for blocked UDP.
    let blocked = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let udp = if tcp_only {
        Box::leak(Box::new(blocked)).local_addr().unwrap()
    } else {
        udp
    };
    let (ra, rb) = tokio::join!(
        a.join_relay("dev-b", session, &token_a, Some(udp), Some(tcp)),
        b.join_relay("dev-a", session, &token_b, Some(udp), Some(tcp)),
    );
    ra.unwrap();
    rb.unwrap();
    relay
}

/// Through the relay only: `a` knows no direct address of `b`.
async fn through_relay(tcp_only: bool) {
    let hole = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let (a, b) = pair(vec![hole.local_addr().unwrap()]);
    let relay = join(&a, &b, tcp_only).await;
    let what = match (&relay, tcp_only) {
        (Some(_), false) => "TestRelay over UDP",
        (Some(_), true) => "TestRelay over TCP",
        (None, false) => "the relay server over UDP",
        (None, true) => "the relay server over TCP",
    };
    assert_eq!(measure(what, &a, RELAY_FRAMES).await, Medium::Relay);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "measurement: run with --ignored --nocapture"]
async fn sixteen_mib_frames_over_loopback() {
    let a = start("dev-a");
    let b = start("dev-b");
    b.on_stream(SINK, PurposeLimits { max_frame: FRAME }, Sink);
    a.add_candidates(
        b.device_id(),
        CandidateSource::Backend,
        vec![b.local_addr().unwrap()],
        b.spki_sha256(),
    );
    let _allow = b.allow_peer(AllowEntry {
        peer_spki_sha256: a.spki_sha256(),
        peer_device_id: a.device_id().into(),
        purpose: SINK.into(),
        context_match: Vec::new(),
        holder: "bench".into(),
    });
    measure("direct", &a, FRAMES).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "measurement: run with --ignored --nocapture"]
async fn sixteen_mib_frames_through_the_relay_over_udp() {
    through_relay(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "measurement: run with --ignored --nocapture"]
async fn sixteen_mib_frames_through_the_relay_over_tcp() {
    through_relay(true).await;
}
