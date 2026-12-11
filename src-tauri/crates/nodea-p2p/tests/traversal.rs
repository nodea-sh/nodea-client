//! Beyond the LAN (P2P project 2 §7) on loopback: the reflexive address from
//! a reflector, hole punches on the QUIC port, and links through a blind
//! relay over UDP and TCP. T15: the relay sees no plaintext, and a relay that
//! alters packets gets no connection.

use nodea_p2p::echo::{Echo, PURPOSE as ECHO};
use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::netinfo::Medium;
use nodea_p2p::traversal::{self, SessionId, DATA, REGISTER, REGISTERED, RELAY_MARK};
use nodea_p2p::{AllowEntry, CandidateSource, Config, PeerLinks, PurposeLimits};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, UdpSocket};
use tokio::sync::mpsc;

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

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Forward,
    /// Flips a byte of every packet it forwards (T15).
    Tamper,
}

enum To {
    Udp(SocketAddr),
    Tcp(mpsc::UnboundedSender<Vec<u8>>),
}

/// A session's registered addresses, by transport and address.
type Registered = Vec<(String, To)>;

/// A blind relay with the backend's frames (services/traversal.py); its
/// "token" is the session id, and it records every payload it forwards.
#[derive(Clone)]
struct TestRelay {
    mode: Mode,
    sessions: Arc<Mutex<HashMap<SessionId, Registered>>>,
    seen: Arc<Mutex<Vec<u8>>>,
}

impl TestRelay {
    fn new(mode: Mode) -> Self {
        Self {
            mode,
            sessions: Arc::default(),
            seen: Arc::default(),
        }
    }

    /// Handle a frame from `key`; returns the reply, if any.
    fn handle(
        &self,
        frame: &[u8],
        key: String,
        to: To,
        udp: Option<&UdpSocket>,
    ) -> Option<Vec<u8>> {
        if frame.len() < 18 || frame[0] != RELAY_MARK {
            return None;
        }
        let session: SessionId = frame[2..18].try_into().unwrap();
        let mut sessions = self.sessions.lock().unwrap();
        match frame[1] {
            REGISTER => {
                let peers = sessions.entry(session).or_default();
                peers.retain(|(k, _)| *k != key);
                peers.push((key, to));
                let mut reply = vec![RELAY_MARK, REGISTERED];
                reply.extend_from_slice(&session);
                Some(reply)
            }
            DATA => {
                let mut out = frame.to_vec();
                self.seen.lock().unwrap().extend_from_slice(&out[18..]);
                if self.mode == Mode::Tamper && out.len() > 40 {
                    let at = out.len() - 20;
                    out[at] ^= 0xFF;
                }
                for (k, dest) in sessions.get(&session).into_iter().flatten() {
                    if *k == key {
                        continue;
                    }
                    match dest {
                        To::Udp(addr) => {
                            let _ = udp.map(|s| s.try_send_to(&out, *addr));
                        }
                        To::Tcp(tx) => {
                            let _ = tx.send(out.clone());
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    async fn udp(&self) -> SocketAddr {
        let socket = Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap());
        let addr = socket.local_addr().unwrap();
        let me = self.clone();
        tokio::spawn(async move {
            let mut buf = vec![0u8; 2048];
            while let Ok((n, from)) = socket.recv_from(&mut buf).await {
                if let Some(reply) = me.handle(
                    &buf[..n],
                    format!("udp {from}"),
                    To::Udp(from),
                    Some(&socket),
                ) {
                    let _ = socket.send_to(&reply, from).await;
                }
            }
        });
        addr
    }

    async fn tcp(&self) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let me = self.clone();
        tokio::spawn(async move {
            while let Ok((stream, from)) = listener.accept().await {
                let me = me.clone();
                tokio::spawn(async move {
                    let (mut r, mut w) = stream.into_split();
                    let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
                    tokio::spawn(async move {
                        while let Some(f) = rx.recv().await {
                            let mut out = (f.len() as u16).to_be_bytes().to_vec();
                            out.extend_from_slice(&f);
                            if w.write_all(&out).await.is_err() {
                                return;
                            }
                        }
                    });
                    loop {
                        let mut len = [0u8; 2];
                        if r.read_exact(&mut len).await.is_err() {
                            return;
                        }
                        let mut frame = vec![0u8; u16::from_be_bytes(len) as usize];
                        if r.read_exact(&mut frame).await.is_err() {
                            return;
                        }
                        if let Some(reply) =
                            me.handle(&frame, format!("tcp {from}"), To::Tcp(tx.clone()), None)
                        {
                            let _ = tx.send(reply);
                        }
                    }
                });
            }
        });
        addr
    }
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
    let reflector = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let at = reflector.local_addr().unwrap();
    tokio::spawn(async move {
        let mut buf = [0u8; 512];
        while let Ok((n, from)) = reflector.recv_from(&mut buf).await {
            if n < 20 {
                continue;
            }
            // A Binding Success with XOR-MAPPED-ADDRESS (RFC 8489 §14.2).
            let SocketAddr::V4(v4) = from else { continue };
            let mut out = vec![0x01, 0x01, 0x00, 0x0C, 0x21, 0x12, 0xA4, 0x42];
            out.extend_from_slice(&buf[8..20]);
            out.extend_from_slice(&[0x00, 0x20, 0x00, 0x08, 0x00, 0x01]);
            out.extend_from_slice(&(v4.port() ^ 0x2112).to_be_bytes());
            let cookie = [0x21, 0x12, 0xA4, 0x42];
            for (i, o) in v4.ip().octets().iter().enumerate() {
                out.push(o ^ cookie[i]);
            }
            let _ = reflector.send_to(&out, from).await;
        }
    });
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
