//! The node side of the P2P shared base on the backend stream (base §11,
//! "stream glue"): what the node says about its key, shared by the app's and
//! the headless node's connection loops.

use crate::proto::{stream_events_request, DeviceKey as DeviceKeyMsg, StreamEventsRequest};
use nodea_p2p::keystore::DeviceKey;

/// The capability that says this build has the P2P link (base §9).
pub const P2P_CAPABILITY: &str = "p2p_link_v1";

/// What a node sends first on every stream: its `DeviceIdentity` and, right
/// after it, its `DeviceKey` when it has one (base §4.2).
pub fn hello(
    device_id: &str,
    identity: crate::proto::DeviceIdentity,
    key: Option<&DeviceKey>,
) -> Vec<StreamEventsRequest> {
    let envelope = |msg| StreamEventsRequest {
        msg: Some(msg),
        user_id: String::new(),
        device_id: device_id.to_string(),
    };
    let advertises_p2p = identity.capabilities.iter().any(|c| c == P2P_CAPABILITY);
    let mut messages = vec![envelope(stream_events_request::Msg::DeviceIdentity(
        identity,
    ))];
    if let (true, Some(key)) = (advertises_p2p, key) {
        messages.push(envelope(stream_events_request::Msg::DeviceKey(
            DeviceKeyMsg {
                spki_der: key.spki_der().to_vec(),
                key_storage: key.key_storage().to_string(),
            },
        )));
    }
    messages
}

use crate::node::Outbox;
use crate::proto::{
    p2p_test_command, Candidate as CandidateMsg, P2pTestCommand, P2pTestReport, PeerAdvert,
    PeerLinkReport,
};
use crate::protocol::P2pMessage;
use nodea_p2p::echo::{Echo, PURPOSE as ECHO};
use nodea_p2p::mdns::{Identity, Mdns};
use nodea_p2p::prober::{Prober, ProberConfig};
use nodea_p2p::seal::DiscoveryKey as OrgKey;
use nodea_p2p::{
    codes, netinfo, AllowEntry, AllowGuard, CandidateSource, Config, LinkError, PeerLinks,
    PurposeLimits, WarmGuard,
};
use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How the node runs the P2P base. The test fields exist for the network
/// e2e harness and are set only by `nodea-node --p2p-test`; the desktop app
/// has no way to set them.
#[derive(Clone, Debug)]
pub struct P2pOptions {
    /// UDP port for the link; 0 lets the OS choose (BQ1).
    pub quic_port: u16,
    pub mdns: bool,
    /// Register `echo/1` and obey `P2PTestCommand` (Revision 3.1).
    pub test_mode: bool,
    /// Test only: announce this identity over mDNS instead of our own.
    pub announce_as: Option<(String, [u8; 32])>,
    /// Without the backend this long, drop every entry and link (§5.1).
    pub backend_grace: Duration,
    pub report_every: Duration,
    pub report_min_gap: Duration,
    pub prober: ProberConfig,
}

impl Default for P2pOptions {
    fn default() -> Self {
        Self {
            quic_port: 0,
            mdns: true,
            test_mode: false,
            announce_as: None,
            backend_grace: Duration::from_secs(60),
            report_every: Duration::from_secs(30),
            report_min_gap: Duration::from_secs(5),
            prober: ProberConfig::default(),
        }
    }
}

struct Running {
    links: PeerLinks,
    prober: Prober,
    mdns: Option<Mdns>,
}

struct Inner {
    device_id: String,
    key: Option<Arc<DeviceKey>>,
    opts: P2pOptions,
    outbox: Mutex<Option<Outbox>>,
    running: tokio::sync::Mutex<Option<Running>>,
    /// When the backend stream went down; None while it is up.
    disconnected_at: Mutex<Option<Instant>>,
    test_entries: Mutex<HashMap<String, AllowGuard>>,
    test_warm: Mutex<HashMap<String, WarmGuard>>,
    /// P2P project 1: this member's hops in each pool.
    pool_links: crate::pool_links::PoolLinkTable,
    /// P2P project 1: the node's stage sessions, which `pool_stage/1` feeds.
    stage_sessions: Mutex<Option<Arc<crate::stage::StageSessions>>>,
}

/// The node's half of the P2P base (§11 "stream glue"): starts the link when
/// the backend sends a discovery key, applies candidates and probe requests,
/// sends `PeerAdvert` and `PeerLinkReport`, and fails closed without the
/// backend (§5.1).
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct P2pStatus {
    pub active: bool,
    pub connected_peers: usize,
    pub os_denied: bool,
}

#[derive(Clone)]
pub struct P2pRuntime {
    inner: Arc<Inner>,
}

impl P2pRuntime {
    pub fn new(device_id: &str, key: Option<Arc<DeviceKey>>, opts: P2pOptions) -> Self {
        Self {
            inner: Arc::new(Inner {
                device_id: device_id.to_string(),
                key,
                opts,
                outbox: Mutex::new(None),
                running: tokio::sync::Mutex::new(None),
                disconnected_at: Mutex::new(None),
                test_entries: Mutex::new(HashMap::new()),
                test_warm: Mutex::new(HashMap::new()),
                pool_links: Default::default(),
                stage_sessions: Mutex::new(None),
            }),
        }
    }

    /// Serve `pool_stage/1` into these sessions once the link starts (P2P
    /// project 1 §4.4). Set before the backend session, by the node that
    /// owns them.
    pub fn serve_stages(&self, sessions: Arc<crate::stage::StageSessions>) {
        *self.inner.stage_sessions.lock().unwrap() = Some(sessions);
    }

    /// No key: the backend never sends P2P messages to such a node, and any
    /// that arrive are ignored.
    pub fn disabled() -> Self {
        Self::new("", None, P2pOptions::default())
    }

    /// The links, once running.
    pub async fn links(&self) -> Option<PeerLinks> {
        self.inner
            .running
            .lock()
            .await
            .as_ref()
            .map(|r| r.links.clone())
    }

    /// This member's pool hops (P2P project 1).
    pub fn pool_links(&self) -> crate::pool_links::PoolLinkTable {
        self.inner.pool_links.clone()
    }

    /// What the Node page shows: whether links run, and whether the OS
    /// blocks them.
    pub async fn status(&self) -> P2pStatus {
        match self.links().await {
            Some(links) => P2pStatus {
                active: !links.is_suspended(),
                connected_peers: links.connected_peers().len(),
                os_denied: links.os_denied(),
            },
            None => P2pStatus::default(),
        }
    }

    /// The backend stream is up and sends through `tx`.
    pub async fn connected(&self, tx: Outbox) {
        *self.inner.outbox.lock().unwrap() = Some(tx);
        *self.inner.disconnected_at.lock().unwrap() = None;
        // A full report on session open (§7.2). The advert follows the
        // DiscoveryKey the backend sends on open.
        if let Some(r) = self.inner.running.lock().await.as_ref() {
            self.send_report(&r.prober).await;
        }
    }

    /// `connected` now; `disconnected` when the returned guard drops, so
    /// every way out of a connection loop counts.
    pub async fn session(&self, tx: Outbox) -> SessionGuard {
        self.connected(tx).await;
        SessionGuard(self.clone())
    }

    /// The backend stream ended. After the grace, everything is dropped.
    pub fn disconnected(&self) {
        let at = Instant::now();
        *self.inner.outbox.lock().unwrap() = None;
        *self.inner.disconnected_at.lock().unwrap() = Some(at);
        let this = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(this.inner.opts.backend_grace).await;
            if *this.inner.disconnected_at.lock().unwrap() != Some(at) {
                return;
            }
            if let Some(r) = this.inner.running.lock().await.as_ref() {
                eprintln!(
                    "[p2p] backend unreachable for {:?}: dropping every link",
                    this.inner.opts.backend_grace
                );
                this.inner.test_entries.lock().unwrap().clear();
                this.inner.pool_links.clear();
                r.links.suspend();
            }
        });
    }

    pub async fn handle(&self, message: P2pMessage) {
        match message {
            P2pMessage::DiscoveryKey(key) => self.on_discovery_key(key).await,
            P2pMessage::PeerCandidates(candidates) => {
                let Some(links) = self.links().await else {
                    return;
                };
                let mut keep = Vec::new();
                for peer in candidates.peers {
                    let Ok(pin) = <[u8; 32]>::try_from(peer.spki_sha256.as_slice()) else {
                        continue;
                    };
                    links.add_candidates(
                        &peer.device_id,
                        CandidateSource::Backend,
                        addrs(&peer.candidates),
                        pin,
                    );
                    keep.push(peer.device_id);
                }
                links.retain_candidates(CandidateSource::Backend, &keep);
            }
            P2pMessage::ProbeRequest(probe) => {
                if let Some(r) = self.inner.running.lock().await.as_ref() {
                    r.prober
                        .request_bandwidth(&probe.peer_device_id, probe.bytes as u64);
                }
            }
            P2pMessage::PoolLinks(msg) => {
                let Some(links) = self.links().await else {
                    return;
                };
                let (pool_id, hops) = (msg.pool_id.clone(), msg.hops.len());
                println!("[pool-links] pool {pool_id}: {hops} hop(s)");
                if let Some(status) = self.inner.pool_links.apply(&links, msg) {
                    self.send(stream_events_request::Msg::PoolLinkStatus(status))
                        .await;
                }
            }
            // Base B3: applied once the node has p2p_cert_v1 (next step).
            P2pMessage::DeviceCert(_) | P2pMessage::PeerRevocations(_) => {}
            P2pMessage::TestCommand(command) => {
                if !self.inner.opts.test_mode {
                    eprintln!("[p2p] ignoring a test command: not started with --p2p-test");
                    return;
                }
                let this = self.clone();
                tokio::spawn(async move {
                    let report = this.test_command(command).await;
                    this.send(crate::proto::stream_events_request::Msg::P2pTestReport(
                        report,
                    ))
                    .await;
                });
            }
        }
    }

    async fn on_discovery_key(&self, msg: crate::proto::DiscoveryKey) {
        let Some(device_key) = self.inner.key.clone() else {
            return;
        };
        let mut running = self.inner.running.lock().await;
        let Some(org_key) = OrgKey::new(msg.key_id, &msg.key) else {
            // Empty: P2P is off for this node (Revision 3.1).
            if let Some(r) = running.as_ref() {
                r.links.set_discovery_key(None);
                if let Some(m) = &r.mdns {
                    m.set_key(None);
                }
                self.inner.test_entries.lock().unwrap().clear();
                self.inner.pool_links.clear();
                r.links.suspend();
            }
            return;
        };
        if running.is_none() {
            match self.start(device_key) {
                Ok(r) => *running = Some(r),
                Err(e) => {
                    eprintln!("[p2p] could not start the link: {e}");
                    return;
                }
            }
        }
        let r = running.as_ref().expect("started above");
        r.links.resume();
        r.links.set_discovery_key(Some(org_key.clone()));
        if let Some(m) = &r.mdns {
            m.set_key(Some(org_key));
        }
        let links = r.links.clone();
        drop(running);
        self.send_advert(&links).await;
    }

    fn start(&self, key: Arc<DeviceKey>) -> std::io::Result<Running> {
        let opts = &self.inner.opts;
        let mut cfg = Config::new(&self.inner.device_id);
        cfg.bind = SocketAddr::new(IpAddr::from([0, 0, 0, 0]), opts.quic_port);
        let links = PeerLinks::start(cfg, key.clone())?;
        if opts.test_mode {
            links.on_stream(ECHO, PurposeLimits::default(), Echo);
        }
        if let Some(sessions) = self.inner.stage_sessions.lock().unwrap().clone() {
            links.on_stream(
                crate::pool_links::POOL_STAGE,
                PurposeLimits {
                    max_frame: crate::direct::MAX_FRAME,
                },
                crate::direct::StageHandler { sessions },
            );
        }
        let prober = Prober::start(links.clone(), opts.prober.clone());
        let mdns = if opts.mdns {
            let (device_id, spki_sha256) = opts
                .announce_as
                .clone()
                .unwrap_or_else(|| (self.inner.device_id.clone(), key.spki_sha256()));
            match Mdns::start(
                links.clone(),
                Identity {
                    device_id,
                    spki_sha256,
                },
            ) {
                Ok(m) => Some(m),
                Err(e) => {
                    eprintln!("[p2p] mDNS unavailable: {e}");
                    None
                }
            }
        } else {
            None
        };
        println!(
            "[p2p] link up on udp {} (mDNS {})",
            links.local_addr().map(|a| a.port()).unwrap_or(0),
            if mdns.is_some() { "on" } else { "off" }
        );
        tokio::spawn(report_loop(self.clone(), prober.clone()));
        tokio::spawn(pool_status_loop(self.clone(), links.clone()));
        tokio::spawn(interface_loop(self.clone(), links.clone(), prober.clone()));
        Ok(Running {
            links,
            prober,
            mdns,
        })
    }

    async fn send(&self, msg: crate::proto::stream_events_request::Msg) {
        let tx = self.inner.outbox.lock().unwrap().clone();
        if let Some(tx) = tx {
            let _ = tx
                .send(StreamEventsRequest {
                    msg: Some(msg),
                    user_id: String::new(),
                    device_id: self.inner.device_id.clone(),
                })
                .await;
        }
    }

    /// An interface changed: re-advertise and retry probes now (§6.1, §7.1).
    pub async fn interfaces_changed(&self) {
        let running = self.inner.running.lock().await;
        let Some(r) = running.as_ref() else { return };
        let (links, prober) = (r.links.clone(), r.prober.clone());
        drop(running);
        self.on_interfaces_changed(&links, &prober).await;
    }

    async fn on_interfaces_changed(&self, links: &PeerLinks, prober: &Prober) {
        self.send_advert(links).await;
        prober.interfaces_changed();
    }

    async fn send_advert(&self, links: &PeerLinks) {
        let port = links.local_addr().map(|a| a.port()).unwrap_or(0) as u32;
        let candidates = netinfo::advertised(&netinfo::local_interfaces())
            .into_iter()
            .map(|(ip, prefix_len)| CandidateMsg {
                ip: ip.to_string(),
                port,
                prefix_len: prefix_len as u32,
                kind: 0,
            })
            .collect();
        let advert = PeerAdvert {
            candidates,
            network_profile: netinfo::network_profile(),
        };
        self.send(stream_events_request::Msg::PeerAdvert(advert))
            .await;
    }

    async fn send_report(&self, prober: &Prober) {
        let report = PeerLinkReport {
            links: prober.report(),
        };
        self.send(stream_events_request::Msg::PeerLinkReport(report))
            .await;
    }

    async fn test_command(&self, command: P2pTestCommand) -> P2pTestReport {
        let mut report = P2pTestReport {
            command_id: command.command_id.clone(),
            ..Default::default()
        };
        let Some(links) = self.links().await else {
            report.message = "link not running".into();
            return report;
        };
        match command.op {
            Some(p2p_test_command::Op::Allow(a)) => {
                match <[u8; 32]>::try_from(a.peer_spki_sha256.as_slice()) {
                    Ok(spki) => {
                        let guard = links.allow_peer(AllowEntry {
                            peer_spki_sha256: spki,
                            peer_device_id: a.peer_device_id,
                            purpose: ECHO.into(),
                            context_match: a.context,
                            holder: "test".into(),
                        });
                        self.inner
                            .test_entries
                            .lock()
                            .unwrap()
                            .insert(a.entry_id, guard);
                        report.ok = true;
                    }
                    Err(_) => report.message = "bad key hash".into(),
                }
            }
            Some(p2p_test_command::Op::Withdraw(w)) => {
                report.ok = self
                    .inner
                    .test_entries
                    .lock()
                    .unwrap()
                    .remove(&w.entry_id)
                    .is_some();
            }
            Some(p2p_test_command::Op::KeepWarm(k)) => {
                let mut warm = self.inner.test_warm.lock().unwrap();
                if k.on {
                    warm.insert(
                        k.peer_device_id.clone(),
                        links.keep_warm(&k.peer_device_id, &k.holder),
                    );
                } else {
                    warm.remove(&k.peer_device_id);
                }
                report.ok = true;
            }
            Some(p2p_test_command::Op::Open(o)) => {
                if let Ok(pin) = <[u8; 32]>::try_from(o.peer_spki_sha256.as_slice()) {
                    links.add_candidates(
                        &o.peer_device_id,
                        CandidateSource::Project,
                        addrs(&o.candidates),
                        pin,
                    );
                }
                test_open(&links, o, &mut report).await;
            }
            Some(p2p_test_command::Op::Status(_)) | None => report.ok = true,
        }
        report.connections = links.connections() as u32;
        report.allow_entries = links.allow_entries() as u32;
        report
    }
}

/// Marks the backend session ended when dropped.
pub struct SessionGuard(P2pRuntime);

impl Drop for SessionGuard {
    fn drop(&mut self) {
        self.0.disconnected();
    }
}

/// Why the peer ended an echo stream: the code it reset or stopped the stream
/// with or, when its connection close arrived first, the code it closed with.
fn peer_code(e: &std::io::Error) -> Option<u32> {
    nodea_p2p::frame::stream_code(e).or_else(|| nodea_p2p::frame::close_code(e))
}

/// `echo/1` round trips for the harness: one frame per size, each echo
/// checked, then frames every 200 ms for `hold_ms`.
async fn test_open(links: &PeerLinks, o: crate::proto::P2pTestOpen, report: &mut P2pTestReport) {
    let mut s = match links.open_stream(&o.peer_device_id, ECHO, o.context).await {
        Ok(s) => s,
        Err(e) => {
            report.error = match &e {
                LinkError::Refused { code, .. } => *code,
                LinkError::Withdrawn => codes::WITHDRAWN,
                LinkError::TimedOut => codes::TIMEOUT,
                _ => 0,
            };
            report.message = e.to_string();
            return;
        }
    };
    report.connection_id = s.connection_id as u64;
    let fail = |report: &mut P2pTestReport, code: Option<u32>, why: String| {
        report.error = code.unwrap_or(0);
        report.message = why;
    };
    for size in o.frame_sizes {
        let frame = vec![0x5a; size as usize];
        if let Err(e) = s.write_frame(&frame).await {
            fail(report, peer_code(&e), e.to_string());
            return;
        }
        match s.read_frame().await {
            Ok(Some(echo)) if echo == frame => report.frames_echoed += 1,
            Ok(_) => return fail(report, None, "echo differs".into()),
            Err(nodea_p2p::frame::FrameError::Io(e)) => {
                return fail(report, peer_code(&e), e.to_string())
            }
            Err(e) => return fail(report, None, e.to_string()),
        }
    }
    let until = Instant::now() + Duration::from_millis(o.hold_ms as u64);
    while Instant::now() < until {
        tokio::time::sleep(Duration::from_millis(200)).await;
        if let Err(e) = s.write_frame(b"hold").await {
            return fail(report, peer_code(&e), e.to_string());
        }
        match s.read_frame().await {
            Ok(Some(_)) => {}
            Ok(None) => return fail(report, None, "closed".into()),
            Err(nodea_p2p::frame::FrameError::Io(e)) => {
                return fail(report, peer_code(&e), e.to_string())
            }
            Err(e) => return fail(report, None, e.to_string()),
        }
    }
    report.ok = true;
}

fn addrs(candidates: &[CandidateMsg]) -> Vec<SocketAddr> {
    candidates
        .iter()
        .filter_map(|c| {
            let ip: IpAddr = c.ip.parse().ok()?;
            Some(SocketAddr::new(ip, u16::try_from(c.port).ok()?))
        })
        .collect()
}

/// Full report every 30 s; on change at most every 5 s (§7.2).
async fn report_loop(rt: P2pRuntime, prober: Prober) {
    let mut changes = prober.changes();
    let mut last = Instant::now() - rt.inner.opts.report_min_gap;
    let mut every = tokio::time::interval(rt.inner.opts.report_every);
    loop {
        tokio::select! {
            _ = every.tick() => {}
            changed = changes.changed() => {
                if changed.is_err() {
                    return;
                }
                let wait = rt.inner.opts.report_min_gap.saturating_sub(last.elapsed());
                tokio::time::sleep(wait).await;
                changes.borrow_and_update();
            }
        }
        rt.send_report(&prober).await;
        last = Instant::now();
    }
}

/// Report each pool hop's link changes (P2P project 1 §4.2).
async fn pool_status_loop(rt: P2pRuntime, links: PeerLinks) {
    let mut events = links.subscribe();
    // Also re-read each outgoing hop on the report interval: after a request
    // fails on a hop, the backend holds it down until it is reported again,
    // which a link that never changed state would not do (§4.7).
    let mut every = tokio::time::interval(rt.inner.opts.report_every);
    loop {
        let peers = tokio::select! {
            event = events.recv() => match event {
                Ok(event) => vec![event.peer],
                // Missed events: re-read every outgoing peer's state.
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                    rt.inner.pool_links.outgoing_peers()
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return,
            },
            _ = every.tick() => rt.inner.pool_links.outgoing_peers(),
        };
        for peer in peers {
            let state = links.link_state(&peer);
            for status in rt.inner.pool_links.on_link_state(&peer, &state) {
                rt.send(stream_events_request::Msg::PoolLinkStatus(status))
                    .await;
            }
        }
    }
}

/// Watch the interfaces every 5 s and act on any change.
async fn interface_loop(rt: P2pRuntime, links: PeerLinks, prober: Prober) {
    let mut known = netinfo::advertised(&netinfo::local_interfaces());
    loop {
        tokio::time::sleep(Duration::from_secs(5)).await;
        let now = netinfo::advertised(&netinfo::local_interfaces());
        if now != known {
            known = now;
            rt.on_interfaces_changed(&links, &prober).await;
        }
    }
}
