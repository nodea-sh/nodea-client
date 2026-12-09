//! The prober (§7.1, §7.2): `probe/1` streams to every candidate peer within
//! the budget, RTT from 10 pings, bandwidth on request, backoff on failure,
//! and the `PeerLink` view the node reports to the backend.

use crate::allow::AllowEntry;
use crate::codes;
use crate::links::{
    BoxFuture, CandidateSource, DeviceId, LinkError, PeerLinks, PeerStream, PurposeLimits,
    StreamHandler, PROBE,
};
use nodea_proto::{LinkState as WireState, PeerLink, StreamHeader};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::watch;

const PING: u8 = 1;
const PONG: u8 = 2;
const BW_DATA: u8 = 4;
const BW_END: u8 = 5;
const BW_RESULT: u8 = 6;

/// Probe stream contexts.
const RTT: &[u8] = b"rtt";
const BANDWIDTH: &[u8] = b"bw";

const BW_WARMUP: u64 = 256 * 1024;
const BW_CHUNK: usize = 1024 * 1024;
pub const DEFAULT_BANDWIDTH_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct ProberConfig {
    /// Peers probed at most (`P2P_MAX_PROBE_PEERS`, §6.2), mDNS ones included.
    pub budget: usize,
    pub pings: usize,
    /// RTT is re-measured this often while both are online.
    pub remeasure: Duration,
    /// Retry delays after consecutive failures; the last repeats.
    pub backoff: Vec<Duration>,
    /// A probe accepted from a peer at most this often (§5.5).
    pub accept_rtt_every: Duration,
    pub accept_bandwidth_every: Duration,
    /// The higher device id waits this long for the lower one to dial (§5.1).
    pub higher_id_wait: Duration,
    pub tick: Duration,
}

impl Default for ProberConfig {
    fn default() -> Self {
        Self {
            budget: 32,
            pings: 10,
            remeasure: Duration::from_secs(60),
            backoff: [1, 5, 15, 60]
                .iter()
                .map(|m| Duration::from_secs(m * 60))
                .collect(),
            accept_rtt_every: Duration::from_secs(10),
            accept_bandwidth_every: Duration::from_secs(600),
            higher_id_wait: Duration::from_secs(5),
            tick: Duration::from_secs(1),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Measured {
    rtt_p50: Duration,
    rtt_p90: Duration,
    medium: &'static str,
    peer_spki: [u8; 32],
    at: SystemTime,
}

#[derive(Default)]
struct PeerProbe {
    failures: u32,
    next_at: Option<Instant>,
    running: bool,
    waited_for_lower: bool,
    up: Option<Measured>,
    down: Option<&'static str>,
    mbps: Option<u32>,
    bandwidth_wanted: Option<u64>,
}

#[derive(Default)]
struct State {
    peers: HashMap<DeviceId, PeerProbe>,
    /// Last probe accepted from each peer, by kind.
    accepted_rtt: HashMap<DeviceId, Instant>,
    accepted_bw: HashMap<DeviceId, Instant>,
}

#[derive(Clone)]
pub struct Prober {
    links: PeerLinks,
    cfg: Arc<ProberConfig>,
    state: Arc<Mutex<State>>,
    changes: Arc<watch::Sender<u64>>,
}

impl Prober {
    /// Register `probe/1` on `links` and start probing.
    pub fn start(links: PeerLinks, cfg: ProberConfig) -> Self {
        let prober = Self {
            links: links.clone(),
            cfg: Arc::new(cfg),
            state: Arc::default(),
            changes: Arc::new(watch::channel(0).0),
        };
        links.on_probe(
            PurposeLimits {
                max_frame: BW_CHUNK + 16,
            },
            ProbeHandler {
                cfg: prober.cfg.clone(),
                state: prober.state.clone(),
            },
        );
        tokio::spawn(run(prober.clone()));
        prober
    }

    /// Changes to the reported view; the value only counts them.
    pub fn changes(&self) -> watch::Receiver<u64> {
        self.changes.subscribe()
    }

    /// Retry everything now: an interface changed (§7.1).
    pub fn interfaces_changed(&self) {
        let mut st = self.state.lock().unwrap();
        for p in st.peers.values_mut() {
            p.next_at = None;
            p.failures = 0;
        }
    }

    /// `ProbeRequest` from the backend (§7.1).
    pub fn request_bandwidth(&self, peer: &str, bytes: u64) {
        let bytes = if bytes == 0 {
            DEFAULT_BANDWIDTH_BYTES
        } else {
            bytes
        };
        let mut st = self.state.lock().unwrap();
        st.peers
            .entry(peer.to_string())
            .or_default()
            .bandwidth_wanted = Some(bytes);
    }

    /// The full view for `PeerLinkReport` (§7.2).
    pub fn report(&self) -> Vec<PeerLink> {
        let st = self.state.lock().unwrap();
        let mut links: Vec<PeerLink> = st
            .peers
            .iter()
            .filter_map(|(peer, p)| {
                if let Some(reason) = p.down {
                    return Some(PeerLink {
                        peer_device_id: peer.clone(),
                        state: WireState::Down as i32,
                        down_reason: Some(reason.to_string()),
                        peer_spki_sha256: p
                            .up
                            .as_ref()
                            .map(|m| m.peer_spki.to_vec())
                            .unwrap_or_default(),
                        measured_at_ms: now_ms(),
                        ..Default::default()
                    });
                }
                let m = p.up.as_ref()?;
                Some(PeerLink {
                    peer_device_id: peer.clone(),
                    state: WireState::Up as i32,
                    down_reason: None,
                    rtt_p50_us: micros(m.rtt_p50),
                    rtt_p90_us: micros(m.rtt_p90),
                    mbps: p.mbps,
                    medium: m.medium.to_string(),
                    measured_at_ms: m
                        .at
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_millis() as i64)
                        .unwrap_or(0),
                    peer_spki_sha256: m.peer_spki.to_vec(),
                })
            })
            .collect();
        links.sort_by(|a, b| a.peer_device_id.cmp(&b.peer_device_id));
        links
    }

    fn changed(&self) {
        self.changes.send_modify(|n| *n += 1);
    }

    /// Peers to probe: backend candidates first, then mDNS, within the budget.
    fn wanted(&self) -> Vec<DeviceId> {
        let mut peers = self.links.candidate_peers();
        peers.sort_by_key(|(id, sources)| {
            let rank = if sources.contains(&CandidateSource::Backend)
                || sources.contains(&CandidateSource::Project)
            {
                0
            } else {
                1
            };
            (rank, id.clone())
        });
        peers
            .into_iter()
            .take(self.cfg.budget)
            .map(|(id, _)| id)
            .collect()
    }

    async fn probe(&self, peer: DeviceId) {
        // The lower device id dials first; the higher waits once for it.
        let wait = {
            let mut st = self.state.lock().unwrap();
            let p = st.peers.entry(peer.clone()).or_default();
            let wait = self.links.device_id() > peer.as_str() && !p.waited_for_lower;
            p.waited_for_lower = true;
            wait
        };
        if wait && self.links.connection_id(&peer).is_none() {
            tokio::time::sleep(self.cfg.higher_id_wait).await;
        }
        let result = self.measure_rtt(&peer).await;
        let connection = self.links.connection_info(&peer);
        self.links.release_if_unheld(&peer);

        let mut st = self.state.lock().unwrap();
        let Some(p) = st.peers.get_mut(&peer) else {
            return;
        };
        p.running = false;
        let before = (p.up.is_some(), p.down);
        match result {
            Ok((p50, p90)) => {
                let (spki, _, medium) =
                    connection.unwrap_or(([0; 32], Duration::ZERO, crate::netinfo::Medium::Other));
                p.failures = 0;
                p.down = None;
                p.up = Some(Measured {
                    rtt_p50: p50,
                    rtt_p90: p90,
                    medium: medium.as_str(),
                    peer_spki: spki,
                    at: SystemTime::now(),
                });
                p.next_at = Some(Instant::now() + self.cfg.remeasure);
            }
            // The peer limits how often it answers probes (§5.5): a refusal
            // for that says nothing about the link, so keep what we knew.
            Err(LinkError::Refused { code, .. }) if code == codes::OVERLOADED => {
                p.next_at = Some(Instant::now() + self.cfg.accept_rtt_every);
            }
            Err(e) => {
                p.failures += 1;
                let i = (p.failures as usize - 1).min(self.cfg.backoff.len() - 1);
                p.next_at = Some(Instant::now() + self.cfg.backoff[i]);
                p.down = Some(e.down_reason().as_str());
                eprintln!("[p2p] probe to {peer} failed: {e}");
            }
        }
        let after = (p.up.is_some(), p.down);
        drop(st);
        // Every success refreshes measured_at; report state changes promptly.
        if before != after {
            self.changed();
        }
    }

    /// One bandwidth measurement for a `ProbeRequest`, on a peer that is up.
    async fn bandwidth(&self, peer: DeviceId, bytes: u64) {
        let result = self.measure_bandwidth(&peer, bytes).await;
        self.links.release_if_unheld(&peer);
        let mut st = self.state.lock().unwrap();
        let Some(p) = st.peers.get_mut(&peer) else {
            return;
        };
        p.running = false;
        p.bandwidth_wanted = None;
        match result {
            Ok(mbps) => {
                p.mbps = Some(mbps);
                drop(st);
                self.changed();
            }
            Err(e) => eprintln!("[p2p] bandwidth probe to {peer} failed: {e}"),
        }
    }

    async fn measure_rtt(&self, peer: &str) -> Result<(Duration, Duration), LinkError> {
        let mut s = self.links.open_stream(peer, PROBE, RTT.to_vec()).await?;
        let mut samples = Vec::with_capacity(self.cfg.pings);
        for seq in 0..self.cfg.pings as u64 {
            let mut ping = vec![PING];
            ping.extend_from_slice(&seq.to_be_bytes());
            let started = Instant::now();
            s.write_frame(&ping)
                .await
                .map_err(|e| LinkError::Unreachable(e.to_string()))?;
            let pong = tokio::time::timeout(Duration::from_secs(2), s.read_frame())
                .await
                .map_err(|_| LinkError::TimedOut)?
                .map_err(|e| LinkError::Unreachable(e.to_string()))?
                .ok_or_else(|| LinkError::Unreachable("probe closed".into()))?;
            if pong.first() != Some(&PONG) || pong[1..] != seq.to_be_bytes() {
                return Err(LinkError::Unreachable("bad pong".into()));
            }
            samples.push(started.elapsed());
        }
        let _ = s.send.finish();
        samples.sort();
        Ok((percentile(&samples, 50), percentile(&samples, 90)))
    }

    /// Send for 1 s or `bytes`; the peer times what arrives after the first
    /// 256 KB and answers with the figure, prober -> peer (§7.1).
    async fn measure_bandwidth(&self, peer: &str, bytes: u64) -> Result<u32, LinkError> {
        let io = |e: std::io::Error| LinkError::Unreachable(e.to_string());
        let mut s = self
            .links
            .open_stream(peer, PROBE, BANDWIDTH.to_vec())
            .await?;
        let mut chunk = vec![0u8; BW_CHUNK];
        chunk[0] = BW_DATA;
        let started = Instant::now();
        let mut sent = 0u64;
        while sent < bytes && started.elapsed() < Duration::from_secs(1) {
            let n = ((bytes - sent) as usize).min(BW_CHUNK - 1);
            s.write_frame(&chunk[..n + 1]).await.map_err(io)?;
            sent += n as u64;
        }
        s.write_frame(&[BW_END]).await.map_err(io)?;
        let result = tokio::time::timeout(Duration::from_secs(10), s.read_frame())
            .await
            .map_err(|_| LinkError::TimedOut)?
            .map_err(|e| LinkError::Unreachable(e.to_string()))?
            .ok_or_else(|| LinkError::Unreachable("no bandwidth result".into()))?;
        if result.len() != 17 || result[0] != BW_RESULT {
            return Err(LinkError::Unreachable("bad bandwidth result".into()));
        }
        let counted = u64::from_be_bytes(result[1..9].try_into().unwrap());
        let micros = u64::from_be_bytes(result[9..17].try_into().unwrap()).max(1);
        Ok((counted * 8 / micros).min(u32::MAX as u64) as u32)
    }
}

async fn run(prober: Prober) {
    loop {
        tokio::time::sleep(prober.cfg.tick).await;
        let wanted = prober.wanted();
        let due: Vec<(DeviceId, Option<u64>)> = {
            let mut st = prober.state.lock().unwrap();
            let before = st.peers.len();
            st.peers.retain(|peer, _| wanted.contains(peer));
            if st.peers.len() != before {
                drop(st);
                prober.changed();
                st = prober.state.lock().unwrap();
            }
            let now = Instant::now();
            let mut due = Vec::new();
            for peer in &wanted {
                let p = st.peers.entry(peer.clone()).or_default();
                if p.running {
                    continue;
                }
                if p.next_at.is_none_or(|t| t <= now) {
                    p.running = true;
                    due.push((peer.clone(), None));
                } else if let (Some(bytes), Some(_)) = (p.bandwidth_wanted, &p.up) {
                    p.running = true;
                    due.push((peer.clone(), Some(bytes)));
                }
            }
            due
        };
        for (peer, bandwidth) in due {
            let prober = prober.clone();
            tokio::spawn(async move {
                match bandwidth {
                    None => prober.probe(peer).await,
                    Some(bytes) => prober.bandwidth(peer, bytes).await,
                }
            });
        }
    }
}

fn percentile(sorted: &[Duration], p: usize) -> Duration {
    if sorted.is_empty() {
        return Duration::ZERO;
    }
    let i = ((sorted.len() * p).div_ceil(100))
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[i]
}

fn micros(d: Duration) -> u32 {
    d.as_micros().min(u32::MAX as u128) as u32
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Acceptor side of `probe/1`: pongs and the bandwidth sink, rate limited
/// per peer (§5.5). The org proof was checked by the link already.
struct ProbeHandler {
    cfg: Arc<ProberConfig>,
    state: Arc<Mutex<State>>,
}

impl StreamHandler for ProbeHandler {
    fn check(&self, _entry: Option<&AllowEntry>, header: &StreamHeader) -> Result<(), u32> {
        let mut st = self.state.lock().unwrap();
        let (seen, every) = match header.context.as_slice() {
            RTT => (&mut st.accepted_rtt, self.cfg.accept_rtt_every),
            BANDWIDTH => (&mut st.accepted_bw, self.cfg.accept_bandwidth_every),
            _ => return Err(codes::SCOPE_REFUSED),
        };
        let now = Instant::now();
        if seen
            .get(&header.from_device_id)
            .is_some_and(|t| now.duration_since(*t) < every)
        {
            return Err(codes::OVERLOADED);
        }
        seen.insert(header.from_device_id.clone(), now);
        Ok(())
    }

    fn serve<'a>(&'a self, stream: &'a mut PeerStream) -> BoxFuture<'a> {
        Box::pin(async move {
            if stream.context == RTT {
                while let Ok(Some(mut frame)) = stream.read_frame().await {
                    if frame.first() != Some(&PING) {
                        stream.reset(codes::CANCELLED);
                        return;
                    }
                    frame[0] = PONG;
                    if stream.write_frame(&frame).await.is_err() {
                        return;
                    }
                }
                return;
            }
            let mut total = 0u64;
            let mut counted = 0u64;
            let mut timer: Option<Instant> = None;
            loop {
                match stream.read_frame().await {
                    Ok(Some(frame)) if frame.first() == Some(&BW_DATA) => {
                        total += frame.len() as u64 - 1;
                        if total > BW_WARMUP {
                            timer.get_or_insert_with(Instant::now);
                            counted += frame.len() as u64 - 1;
                        }
                    }
                    Ok(Some(frame)) if frame.first() == Some(&BW_END) => break,
                    _ => {
                        stream.reset(codes::CANCELLED);
                        return;
                    }
                }
            }
            let elapsed = timer.map(|t| t.elapsed()).unwrap_or_default();
            let mut result = vec![BW_RESULT];
            result.extend_from_slice(&counted.to_be_bytes());
            result.extend_from_slice(&(elapsed.as_micros() as u64).to_be_bytes());
            let _ = stream.write_frame(&result).await;
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles() {
        let s: Vec<Duration> = (1..=10).map(Duration::from_millis).collect();
        assert_eq!(percentile(&s, 50), Duration::from_millis(5));
        assert_eq!(percentile(&s, 90), Duration::from_millis(9));
        assert_eq!(percentile(&[], 50), Duration::ZERO);
    }

    #[test]
    fn defaults_follow_the_spec() {
        let c = ProberConfig::default();
        assert_eq!(c.budget, 32);
        assert_eq!(c.pings, 10);
        assert_eq!(c.remeasure, Duration::from_secs(60));
        assert_eq!(c.accept_rtt_every, Duration::from_secs(10));
        assert_eq!(c.accept_bandwidth_every, Duration::from_secs(600));
        assert_eq!(c.higher_id_wait, Duration::from_secs(5));
        assert_eq!(DEFAULT_BANDWIDTH_BYTES, 64 << 20);
    }

    #[test]
    fn backoff_schedule_is_1_5_15_then_60_minutes() {
        let b = ProberConfig::default().backoff;
        assert_eq!(
            b.iter().map(|d| d.as_secs() / 60).collect::<Vec<_>>(),
            vec![1, 5, 15, 60]
        );
    }
}
