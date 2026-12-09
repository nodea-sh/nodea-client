//! Throughput with 16 MiB frames (p2p shared base §5.4, project 1's
//! activation frames). Ignored: a measurement, not a gate. Run with
//! `cargo test -p nodea-p2p --release --test throughput -- --ignored --nocapture`.

use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::links::{BoxFuture, PeerStream, StreamHandler};
use nodea_p2p::{AllowEntry, CandidateSource, Config, PeerLinks, PurposeLimits};
use nodea_proto::StreamHeader;
use std::sync::Arc;
use std::time::Instant;

const SINK: &str = "sink/1";
const FRAME: usize = 16 * 1024 * 1024;
const FRAMES: usize = 64;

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
    PeerLinks::start(c, Arc::new(DeviceKey::ephemeral())).unwrap()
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

    let payload = vec![0xA5u8; FRAME];
    let mut stream = a.open_stream("dev-b", SINK, Vec::new()).await.unwrap();
    let started = Instant::now();
    for _ in 0..FRAMES {
        stream.write_frame(&payload).await.unwrap();
    }
    stream.send.finish().unwrap();
    let ack = stream.read_frame().await.unwrap().unwrap();
    let elapsed = started.elapsed();

    let bytes = u64::from_be_bytes(ack.try_into().unwrap());
    assert_eq!(bytes, (FRAME * FRAMES) as u64);
    let mbps = bytes as f64 * 8.0 / elapsed.as_secs_f64() / 1e6;
    println!(
        "{FRAMES} x 16 MiB in {:.2}s: {:.0} Mbit/s ({:.1} ms per frame)",
        elapsed.as_secs_f64(),
        mbps,
        elapsed.as_secs_f64() * 1000.0 / FRAMES as f64
    );
}
