//! The node side of the P2P shared base on the backend stream (base §11,
//! "stream glue"): what the node says about its key, shared by the app's and
//! the headless node's connection loops.

use crate::proto::{stream_events_request, DeviceKey as DeviceKeyMsg, StreamEventsRequest};
use nodea_p2p::keystore::DeviceKey;

/// The capability that says this build has the P2P link (base §9).
pub const P2P_CAPABILITY: &str = "p2p_link_v1";

/// The capability that says this build takes B3 certificates, revocations
/// and verifier path 2 (base appendix A, revision 3.2).
pub const CERT_CAPABILITY: &str = "p2p_cert_v1";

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
    p2p_test_command, Candidate as CandidateMsg, CertificateReport, DeviceCertRequest,
    P2pTestCommand, P2pTestReport, PeerAdvert, PeerLinkReport, SeenCertificate as SeenMsg,
};
use crate::protocol::P2pMessage;
use nodea_p2p::echo::{Echo, PURPOSE as ECHO};
use nodea_p2p::grant::Grant;
use nodea_p2p::links::{BoxFuture, PeerStream};
use nodea_p2p::mdns::{Identity, Mdns};
use nodea_p2p::pki::{Clock, Trust};
use nodea_p2p::prober::{Prober, ProberConfig};
use nodea_p2p::seal::DiscoveryKey as OrgKey;
use nodea_p2p::{
    codes, netinfo, AllowEntry, AllowGuard, CandidateSource, Config, LinkError, PeerLinks,
    PurposeLimits, StreamHandler, WarmGuard,
};
use nodea_proto::StreamHeader;
use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// What `infer/1` serves from: the generator and the node's generations.
type Inference = (
    Arc<dyn crate::infer::Generator>,
    Arc<crate::generations::Generations>,
);
type Embedding = (
    Arc<dyn crate::embed_direct::Embedder>,
    Arc<crate::generations::Generations>,
);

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
    /// Without the backend this long, drop every entry and link (§5.1);
    /// with B3 trust, only path 1 (revision 3.2).
    pub backend_grace: Duration,
    /// Test only (`--p2p-test-no-clock-offset`): check certificates and
    /// grants on the system clock instead of the backend's (scenario N12).
    pub no_clock_offset: bool,
    pub report_every: Duration,
    pub report_min_gap: Duration,
    /// How often signed receipts are reported (P2P project 2 §8).
    pub receipt_every: Duration,
    pub prober: ProberConfig,
    /// P2P project 2 §7: reflexive candidates, hole punches and blind relay
    /// sessions (`--traversal off` turns them off and drops the capability).
    pub traversal: bool,
    /// P2P project 2 §7 (N26): with traversal, ask the router for a NAT-PMP
    /// mapping of the link's port (`--port-mapping off` does not).
    pub port_mapping: bool,
    /// Test only: the NAT-PMP server instead of the default gateway's.
    pub natpmp_server: Option<SocketAddr>,
}

impl Default for P2pOptions {
    fn default() -> Self {
        Self {
            quic_port: 0,
            mdns: true,
            test_mode: false,
            announce_as: None,
            backend_grace: Duration::from_secs(60),
            no_clock_offset: false,
            report_every: Duration::from_secs(30),
            report_min_gap: Duration::from_secs(5),
            receipt_every: Duration::from_secs(10),
            prober: ProberConfig::default(),
            traversal: true,
            port_mapping: true,
            natpmp_server: None,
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
    /// B3: the org's last revocation list, applied whenever the links run.
    revocations: Mutex<Vec<Vec<u8>>>,
    /// B3: bumped on every new certificate, so only the latest renewal timer
    /// fires.
    cert_generation: std::sync::atomic::AtomicU64,
    /// P2P project 2: what `infer/1` serves from, set by the node.
    inference: Mutex<Option<Inference>>,
    /// P2P project 2 §8: signed receipts waiting for the next report.
    receipts: crate::infer::ReceiptBox,
    /// The `infer/1` streams this device serves, by model: reported to nodea,
    /// which counts them with its own when it routes and ranks leases.
    direct: Arc<crate::infer::InFlight>,
    /// P2P project 2 §4.1: this device's route leases, as a requester.
    leases: Mutex<crate::leases::LeaseBook>,
    /// Woken on every `RouteLease` and `LeaseWithdraw`.
    lease_changed: tokio::sync::Notify,
    /// P2P project 2 §4.5: local endpoint requests nodea is serving, by id.
    relayed: Mutex<HashMap<String, tokio::sync::mpsc::Sender<crate::proto::LocalChatEvent>>>,
    /// Local endpoint embeddings nodea is serving, by id: one answer each.
    relayed_embeddings:
        Mutex<HashMap<String, tokio::sync::oneshot::Sender<crate::proto::LocalEmbeddingEvent>>>,
    /// What `embed/1` embeds with, once set.
    embedding: Mutex<Option<Embedding>>,
    /// The local endpoint's model lists asked of nodea, by request id.
    models_asked: Mutex<HashMap<String, tokio::sync::oneshot::Sender<crate::proto::LocalModels>>>,
    /// P2P project 2 §5.2: the org's policy, as nodea last sent it. Kept
    /// while nodea is unreachable: private mode holds offline too.
    policy: Mutex<crate::proto::OrgPolicy>,
    /// When local requests were refused for want of a private path (§10.5).
    private_refusals: Mutex<std::collections::VecDeque<Instant>>,
    /// P2P project 2 §7: the link's address as nodea's reflector last saw
    /// it, advertised as a reflexive candidate. A new reflector bumps the
    /// generation, which stops the old refresh loop.
    reflexive: Mutex<Option<SocketAddr>>,
    /// P2P project 2 §7 (N26): the public address the router forwards to the
    /// link's port, from NAT-PMP; also advertised as a reflexive candidate.
    mapped: Mutex<Option<SocketAddr>>,
    reflector_generation: std::sync::atomic::AtomicU64,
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
                revocations: Mutex::new(Vec::new()),
                cert_generation: std::sync::atomic::AtomicU64::new(0),
                inference: Mutex::new(None),
                receipts: Default::default(),
                direct: Default::default(),
                leases: Default::default(),
                lease_changed: tokio::sync::Notify::new(),
                relayed: Mutex::new(HashMap::new()),
                relayed_embeddings: Mutex::new(HashMap::new()),
                embedding: Mutex::new(None),
                models_asked: Mutex::new(HashMap::new()),
                policy: Mutex::new(crate::proto::OrgPolicy::default()),
                private_refusals: Mutex::new(std::collections::VecDeque::new()),
                reflexive: Mutex::new(None),
                mapped: Mutex::new(None),
                reflector_generation: std::sync::atomic::AtomicU64::new(0),
            }),
        }
    }

    /// Serve `pool_stage/1` into these sessions once the link starts (P2P
    /// project 1 §4.4). Set before the backend session, by the node that
    /// owns them.
    pub fn serve_stages(&self, sessions: Arc<crate::stage::StageSessions>) {
        *self.inner.stage_sessions.lock().unwrap() = Some(sessions);
    }

    /// Serve `infer/1` from this generator once the link starts (P2P project
    /// 2 §4.2). Set before the backend session, by the node that owns it.
    pub fn serve_inference(
        &self,
        generator: Arc<dyn crate::infer::Generator>,
        generations: Arc<crate::generations::Generations>,
    ) {
        *self.inner.inference.lock().unwrap() = Some((generator, generations));
    }

    /// Serve `embed/1` from this embedder once the link starts. Set before
    /// the backend session, by the node that owns it.
    pub fn serve_embeddings(
        &self,
        embedder: Arc<dyn crate::embed_direct::Embedder>,
        generations: Arc<crate::generations::Generations>,
    ) {
        *self.inner.embedding.lock().unwrap() = Some((embedder, generations));
    }

    /// Receipts waiting for the next `UsageReceipts` report (§8).
    pub fn receipts(&self) -> crate::infer::ReceiptBox {
        self.inner.receipts.clone()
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
        // A new backend session knows none of this device's interest.
        self.inner.leases.lock().unwrap().resend_interest();
        // A full report on session open (§7.2). The advert follows the
        // DiscoveryKey the backend sends on open.
        if let Some(r) = self.inner.running.lock().await.as_ref() {
            self.send_report(&r.prober).await;
        }
    }

    /// The backend stream's outbox while connected.
    pub fn outbox(&self) -> Option<Outbox> {
        self.inner.outbox.lock().unwrap().clone()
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
        self.inner.receipts.redeliver(at);
        // The answers to requests sent through nodea on that stream can no
        // longer come: end them (an error to the app, never a hang).
        self.inner.relayed.lock().unwrap().clear();
        self.inner.models_asked.lock().unwrap().clear();
        let this = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(this.inner.opts.backend_grace).await;
            if *this.inner.disconnected_at.lock().unwrap() != Some(at) {
                return;
            }
            if let Some(r) = this.inner.running.lock().await.as_ref() {
                this.inner.test_entries.lock().unwrap().clear();
                this.inner.pool_links.clear();
                if r.links.trust().is_some() {
                    eprintln!(
                        "[p2p] backend unreachable for {:?}: dropping pinned links, keeping certified ones",
                        this.inner.opts.backend_grace
                    );
                    r.links.go_offline();
                } else {
                    eprintln!(
                        "[p2p] backend unreachable for {:?}: dropping every link",
                        this.inner.opts.backend_grace
                    );
                    r.links.suspend();
                }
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
            P2pMessage::DeviceCert(cert) => self.on_device_cert(cert).await,
            P2pMessage::PeerRevocations(list) => {
                *self.inner.revocations.lock().unwrap() = list.serials.clone();
                if let Some(links) = self.links().await {
                    links.set_revocations(list.serials);
                }
            }
            // Project 2 M2: applied by the lease cache (§4.1), added next.
            P2pMessage::RouteLease(lease) => self.on_route_lease(lease).await,
            P2pMessage::OrgPolicy(policy) => {
                println!(
                    "[p2p] request routing: {}",
                    if policy.private_data_plane {
                        "direct only (private mode)"
                    } else {
                        "direct when possible"
                    }
                );
                *self.inner.policy.lock().unwrap() = policy;
                if !self.relay_allowed() {
                    if let Some(links) = self.links().await {
                        for peer in links.relayed_peers() {
                            links.leave_relay(&peer);
                        }
                    }
                }
            }
            P2pMessage::PunchRequest(punch) => self.on_punch_request(punch).await,
            P2pMessage::RelaySession(session) => self.on_relay_session(session).await,
            P2pMessage::LocalChatEvent(event) => {
                let tx = self
                    .inner
                    .relayed
                    .lock()
                    .unwrap()
                    .get(&event.request_id)
                    .cloned();
                if let Some(tx) = tx {
                    // A full buffer means the app stopped reading; nodea is
                    // told by the cancel when its request drops.
                    let _ = tx.try_send(event);
                }
            }
            P2pMessage::LocalEmbeddingEvent(event) => {
                let tx = self
                    .inner
                    .relayed_embeddings
                    .lock()
                    .unwrap()
                    .remove(&event.request_id);
                if let Some(tx) = tx {
                    let _ = tx.send(event);
                }
            }
            P2pMessage::LocalModels(models) => {
                let tx = self
                    .inner
                    .models_asked
                    .lock()
                    .unwrap()
                    .remove(&models.request_id);
                if let Some(tx) = tx {
                    let _ = tx.send(models);
                }
            }
            P2pMessage::LeaseWithdraw(w) => {
                let ended = self.inner.leases.lock().unwrap().withdraw(&w);
                self.keep_lease_pins().await;
                self.inner.lease_changed.notify_waiters();
                if ended {
                    // §8: receipts go out at lease end too.
                    self.send_receipts().await;
                }
            }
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
        self.watch_reflector(&links, msg.reflector);
        self.request_cert().await;
    }

    /// Learn the link's reflexive address from the reflector nodea named
    /// (project 2 §7), now and every `REFLEXIVE_EVERY` as NAT mappings
    /// change, and advertise it when it does. With port mapping, also ask
    /// the router to forward a port to the link's (N26), renewed as often.
    fn watch_reflector(&self, links: &PeerLinks, reflector: String) {
        use std::sync::atomic::Ordering::SeqCst;
        let generation = self.inner.reflector_generation.fetch_add(1, SeqCst) + 1;
        if reflector.is_empty() || !self.inner.opts.traversal {
            *self.inner.reflexive.lock().unwrap() = None;
            *self.inner.mapped.lock().unwrap() = None;
            return;
        }
        let (this, links) = (self.clone(), links.clone());
        tokio::spawn(async move {
            while this.inner.reflector_generation.load(SeqCst) == generation {
                let found = match resolve(&reflector).await {
                    Some(at) => links.reflexive_address(at).await.ok(),
                    None => None,
                };
                let changed = found.is_some() && {
                    let mut known = this.inner.reflexive.lock().unwrap();
                    std::mem::replace(&mut *known, found) != found
                };
                // Advertised at once: a router without NAT-PMP takes a while
                // to not answer, and a lease in between would get no punch.
                if changed {
                    println!("[p2p] reflexive candidate updated");
                    this.send_advert(&links).await;
                }
                let mapped = this.port_mapping(&links).await;
                let remapped =
                    std::mem::replace(&mut *this.inner.mapped.lock().unwrap(), mapped) != mapped;
                if remapped {
                    match mapped {
                        Some(_) => println!("[p2p] port mapping updated"),
                        None => println!("[p2p] port mapping gone"),
                    }
                    this.send_advert(&links).await;
                }
                tokio::time::sleep(REFLEXIVE_EVERY).await;
            }
        });
    }

    /// A NAT-PMP mapping of the link's port, if port mapping is on and the
    /// router grants one; it outlives several `REFLEXIVE_EVERY` renewals.
    async fn port_mapping(&self, links: &PeerLinks) -> Option<SocketAddr> {
        if !self.inner.opts.port_mapping {
            return None;
        }
        let server = self
            .inner
            .opts
            .natpmp_server
            .or_else(nodea_p2p::portmap::default_server)?;
        let port = links.local_addr().ok()?.port();
        nodea_p2p::portmap::map_udp(server, port, PORT_MAPPING_LIFETIME)
            .await
            .map(|m| SocketAddr::V4(m.public))
    }

    /// Whether the org lets this device use a blind relay (§7, §5.2):
    /// always in standard mode, in private mode with `allow_blind_relay`.
    fn relay_allowed(&self) -> bool {
        let policy = self.inner.policy.lock().unwrap();
        !policy.private_data_plane || policy.allow_blind_relay
    }

    /// `PunchRequest` (§7): punch towards the peer's reflexive address at
    /// the moment nodea named, on nodea's clock.
    async fn on_punch_request(&self, msg: crate::proto::PunchRequest) {
        if !self.inner.opts.traversal {
            return;
        }
        // The router forwards a port to ours (N26): the peer gets in through
        // it. A punch would leave from another port on a symmetric NAT, and
        // the flow it opens clashes with the peer's coming in.
        if self.inner.mapped.lock().unwrap().is_some() {
            println!(
                "[p2p] not punching towards {}: the router maps our port",
                msg.peer_device_id
            );
            return;
        }
        let Some(links) = self.links().await else {
            return;
        };
        let now_ms = links
            .trust()
            .map(|t| t.now_ms())
            .unwrap_or_else(|| Clock::System.now_ms());
        let wait =
            Duration::from_millis(msg.start_at_ms.saturating_sub(now_ms).clamp(0, 5_000) as u64);
        let targets = addrs(&msg.candidates);
        println!(
            "[p2p] punching towards {} ({} address(es))",
            msg.peer_device_id,
            targets.len()
        );
        links.punch(&msg.peer_device_id, targets, Instant::now() + wait);
    }

    /// `RelaySession` (§7): join the pair's blind relay session, so a dial
    /// whose punch fails goes through it. Refused in private mode unless the
    /// org allows the blind relay. Never logs the token or session id.
    async fn on_relay_session(&self, msg: crate::proto::RelaySession) {
        if !self.inner.opts.traversal || !self.relay_allowed() {
            return;
        }
        let Some(links) = self.links().await else {
            return;
        };
        let Ok(session_id) = <[u8; 16]>::try_from(msg.session_id.as_slice()) else {
            return;
        };
        // Nodea sends this just before the lease: a dial for the lease must
        // know the relay is coming while its endpoints resolve.
        links.expect_relay(&msg.peer_device_id, session_id);
        tokio::spawn(async move {
            let udp = resolve(&msg.udp_endpoint).await;
            let tcp = resolve(&msg.tcp_endpoint).await;
            let peer = msg.peer_device_id;
            match links
                .join_relay(&peer, session_id, &msg.token, udp, tcp)
                .await
            {
                Ok(_) => println!("[p2p] blind relay session with {peer} ready"),
                Err(e) => eprintln!("[p2p] blind relay session with {peer} failed: {e}"),
            }
        });
    }

    /// Ask the backend for a certificate for our key (B3).
    async fn request_cert(&self) {
        let Some(key) = self.inner.key.as_ref() else {
            return;
        };
        self.send(stream_events_request::Msg::DeviceCertRequest(
            DeviceCertRequest {
                spki_der: key.spki_der().to_vec(),
            },
        ))
        .await;
    }

    /// Apply a `DeviceCert` (B3): trust its roots and grant keys on the
    /// backend's clock, present the certificate, renew at half life.
    async fn on_device_cert(&self, msg: crate::proto::DeviceCert) {
        let Some(key) = self.inner.key.clone() else {
            return;
        };
        let Some(links) = self.links().await else {
            return;
        };
        if !msg.error.is_empty() {
            eprintln!("[p2p] no device certificate: {}", msg.error);
            return;
        }
        let clock = if self.inner.opts.no_clock_offset {
            Clock::System
        } else {
            Clock::from_server_time(msg.server_time_ms)
        };
        let grant_keys = msg
            .grant_keys
            .into_iter()
            .map(|k| (k.kid, k.spki_der))
            .collect();
        let trust = match Trust::new(
            &self.inner.device_id,
            &key,
            msg.cert_der,
            msg.ca_roots_der,
            grant_keys,
            clock,
        ) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[p2p] refusing the device certificate: {e}");
                return;
            }
        };
        let renew_in =
            Duration::from_millis((trust.renew_at_ms() - trust.now_ms()).max(1000) as u64);
        let offset_s = trust.clock().offset_ms() / 1000;
        if let Err(e) = links.set_trust(Some(trust)) {
            eprintln!("[p2p] could not present the device certificate: {e}");
            return;
        }
        links.set_revocations(self.inner.revocations.lock().unwrap().clone());
        println!(
            "[p2p] device certificate applied (clock offset {offset_s} s, renewal in {} s)",
            renew_in.as_secs()
        );
        let generation = self
            .inner
            .cert_generation
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1;
        let this = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(renew_in).await;
            if this
                .inner
                .cert_generation
                .load(std::sync::atomic::Ordering::SeqCst)
                == generation
            {
                this.request_cert().await;
            }
        });
    }

    /// Report the peer certificates seen since the last report (project 2
    /// §6), only while the backend session is up so none are lost.
    async fn send_cert_report(&self, links: &PeerLinks) {
        if self.inner.outbox.lock().unwrap().is_none() {
            return;
        }
        let certificates: Vec<SeenMsg> = links
            .take_seen_certificates()
            .into_iter()
            .map(|c| SeenMsg {
                serial: c.serial,
                device_id: c.device_id,
                cert_sha256: c.cert_sha256.to_vec(),
                seen_at_ms: c.seen_at_ms,
            })
            .collect();
        if !certificates.is_empty() {
            self.send(stream_events_request::Msg::CertificateReport(
                CertificateReport { certificates },
            ))
            .await;
        }
    }

    fn start(&self, key: Arc<DeviceKey>) -> std::io::Result<Running> {
        let opts = &self.inner.opts;
        let mut cfg = Config::new(&self.inner.device_id);
        // Dual-stack: IPv4 and global IPv6 candidates on one port (N28).
        cfg.bind = SocketAddr::new(IpAddr::from([0u16; 8]), opts.quic_port);
        let links = PeerLinks::start(cfg, key.clone())?;
        if opts.test_mode {
            links.on_stream(ECHO, PurposeLimits::default(), TestEcho);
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
        if let Some((embedder, generations)) = self.inner.embedding.lock().unwrap().clone() {
            links.on_stream(
                crate::embed_direct::PURPOSE,
                PurposeLimits {
                    max_frame: crate::embed_direct::MAX_FRAME,
                },
                crate::embed_direct::EmbedHandler::new(
                    embedder,
                    generations,
                    key.clone(),
                    &self.inner.device_id,
                    self.inner.receipts.clone(),
                ),
            );
        }
        if let Some((generator, generations)) = self.inner.inference.lock().unwrap().clone() {
            links.on_stream(
                crate::infer::PURPOSE,
                PurposeLimits {
                    max_frame: crate::infer::MAX_FRAME,
                },
                crate::infer::InferHandler::new(
                    generator,
                    generations,
                    key.clone(),
                    &self.inner.device_id,
                    self.inner.receipts.clone(),
                )
                .with_in_flight(self.inner.direct.clone())
                .with_pools(
                    self.inner
                        .stage_sessions
                        .lock()
                        .unwrap()
                        .clone()
                        .map(|sessions| crate::infer::PooledDeps {
                            sessions,
                            direct: crate::direct::DirectDeps {
                                links: links.clone(),
                                table: self.inner.pool_links.clone(),
                            },
                        }),
                ),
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
        if !self.inner.revocations.lock().unwrap().is_empty() {
            links.set_revocations(self.inner.revocations.lock().unwrap().clone());
        }
        tokio::spawn(report_loop(self.clone(), prober.clone()));
        tokio::spawn(receipt_loop(self.clone(), links.clone()));
        tokio::spawn(direct_load_loop(self.clone(), links.clone()));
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

    /// A lease from nodea (§4.1): its devices' pins become `Lease`
    /// candidates, so the link can dial them.
    async fn on_route_lease(&self, msg: crate::proto::RouteLease) {
        let links = self.links().await;
        let now_ms = links
            .as_ref()
            .and_then(|l| l.trust())
            .map(|t| t.now_ms())
            .unwrap_or_else(|| Clock::System.now_ms());
        let remaining =
            Duration::from_millis(msg.expires_at_ms.saturating_sub(now_ms).max(0) as u64);
        let lease = crate::leases::Lease::from_msg(msg, remaining, Instant::now(), addrs);
        if let Some(links) = &links {
            for u in lease
                .units
                .iter()
                .flat_map(|u| std::iter::once(u).chain(u.head.as_deref()))
            {
                links.add_candidates(
                    &u.device_id,
                    CandidateSource::Lease,
                    u.addrs.clone(),
                    u.spki_sha256,
                );
            }
        }
        let ended = self.inner.leases.lock().unwrap().apply(lease);
        self.keep_lease_pins().await;
        self.inner.lease_changed.notify_waiters();
        if ended {
            // §8: the lease it replaced ended; its receipts go out now.
            self.send_receipts().await;
        }
    }

    /// Drop the `Lease` candidates of devices no lease names any more.
    async fn keep_lease_pins(&self) {
        let devices = self.inner.leases.lock().unwrap().devices();
        if let Some(links) = self.links().await {
            links.retain_candidates(CandidateSource::Lease, &devices);
        }
    }

    /// The model's lease: the one held, or a new one asked for with
    /// `LeaseRequest` and awaited for up to `FIRST_WAIT` (§4.1). Otherwise
    /// the fallback reason.
    async fn lease_for(&self, model_ref: &str) -> Result<crate::leases::Lease, String> {
        let now = Instant::now();
        let reason = {
            let mut book = self.inner.leases.lock().unwrap();
            book.touch(model_ref, now);
            if let Some(l) = book.current(model_ref, now) {
                return Ok(l.clone());
            }
            if book.expired(model_ref, now) {
                "expired"
            } else {
                "first_request"
            }
        };
        if self.inner.outbox.lock().unwrap().is_none() {
            return Err("no_lease".into());
        }
        let changed = self.inner.lease_changed.notified();
        tokio::pin!(changed);
        changed.as_mut().enable();
        self.send(stream_events_request::Msg::LeaseRequest(
            crate::proto::LeaseRequest {
                model_ref: model_ref.to_string(),
                reason: reason.into(),
            },
        ))
        .await;
        let deadline = tokio::time::Instant::now() + crate::leases::FIRST_WAIT;
        loop {
            {
                let book = self.inner.leases.lock().unwrap();
                if let Some(l) = book.current(model_ref, Instant::now()) {
                    return Ok(l.clone());
                }
                if let Some(reason) = book.withdrawn(model_ref) {
                    return Err(reason.to_string());
                }
            }
            if tokio::time::timeout_at(deadline, changed.as_mut())
                .await
                .is_err()
            {
                return Err("no_lease".into());
            }
            changed.set(self.inner.lease_changed.notified());
            changed.as_mut().enable();
        }
    }

    /// The org's policy as nodea last sent it (§5.2); the defaults until then.
    pub fn policy(&self) -> crate::proto::OrgPolicy {
        self.inner.policy.lock().unwrap().clone()
    }

    /// "Direct only" (§5.2): no request of this device ever goes through
    /// nodea, and no error it sends carries anything but a code (§5.3).
    pub fn private(&self) -> bool {
        self.inner.policy.lock().unwrap().private_data_plane
    }

    /// A local request refused with `private_route_unavailable`, for the
    /// node page's message (§10.5).
    pub fn note_private_refusal(&self) {
        self.inner
            .private_refusals
            .lock()
            .unwrap()
            .push_back(Instant::now());
        self.private_refusals_last_hour();
    }

    pub fn private_refusals_last_hour(&self) -> usize {
        let mut refused = self.inner.private_refusals.lock().unwrap();
        let hour_ago = Instant::now().checked_sub(Duration::from_secs(3600));
        while refused.front().is_some_and(|t| Some(*t) < hour_ago) {
            refused.pop_front();
        }
        refused.len()
    }

    /// A message for nodea, cleaned by the telemetry sanitizer (§5.3).
    pub fn sanitize(&self, msg: StreamEventsRequest) -> StreamEventsRequest {
        crate::telemetry::sanitize(msg, self.private())
    }

    /// Serve a request directly on the model's lease (§4.1). In private mode
    /// (§4.5) a request no unit took is tried again, on a fresh lease if one
    /// comes, for up to `PRIVATE_RETRY`, since it has no other path; the
    /// caller then answers `private_route_unavailable`.
    pub async fn route(
        &self,
        model_ref: &str,
        chat: &crate::proto::ChatCompletionRequest,
        mut on_text: impl FnMut(crate::proto::GeneratedText) + Send,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Routed {
        if !self.private() {
            return self.route_once(model_ref, chat, on_text, cancel).await;
        }
        let deadline = Instant::now() + PRIVATE_RETRY;
        loop {
            match self
                .route_once(model_ref, chat, &mut on_text, cancel.clone())
                .await
            {
                Routed::Fallback(reason) if Instant::now() + PRIVATE_RETRY_EVERY < deadline => {
                    tokio::select! {
                        _ = tokio::time::sleep(PRIVATE_RETRY_EVERY) => {}
                        _ = cancel.cancelled() => return Routed::Fallback(reason),
                    }
                }
                other => return other,
            }
        }
    }

    /// Serve a request over a route lease (§4.1, §4.2): the primary unit,
    /// then the next ones if it is busy, unreachable or refuses, reporting
    /// the switch in a `LeaseRequest`. `Fallback` means nothing streamed and
    /// the caller may use the public path (§4.5).
    async fn route_once(
        &self,
        model_ref: &str,
        chat: &crate::proto::ChatCompletionRequest,
        mut on_text: impl FnMut(crate::proto::GeneratedText) + Send,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Routed {
        let (Some(links), Some(key)) = (self.links().await, self.inner.key.clone()) else {
            return Routed::Fallback("p2p_off".into());
        };
        let lease = match self.lease_for(model_ref).await {
            Ok(l) => l,
            Err(reason) => return Routed::Fallback(reason),
        };
        if let Some(r) = lease.refuse_chat() {
            return Routed::Refused(r);
        }
        let mut last = "no_unit";
        for (i, unit) in lease.units.iter().enumerate() {
            let ctx = crate::proto::InferContext {
                request_id: request_id(),
                lease_id: lease.lease_id.clone(),
                model_ref: model_ref.to_string(),
            };
            let out = match &unit.head {
                None => {
                    crate::infer::request(
                        &links,
                        &key,
                        &unit.device_id,
                        unit.grant.clone(),
                        ctx,
                        chat,
                        &mut on_text,
                        cancel.clone(),
                    )
                    .await
                }
                // A pool (§4.3): the head's receipt is kept beside the tail's.
                Some(head) => crate::infer::pooled_request(
                    &links,
                    &key,
                    crate::infer::PoolTarget {
                        device_id: &head.device_id,
                        grant: head.grant.clone(),
                        placement: head.placement.clone().unwrap_or_default(),
                    },
                    crate::infer::PoolTarget {
                        device_id: &unit.device_id,
                        grant: unit.grant.clone(),
                        placement: unit.placement.clone().unwrap_or_default(),
                    },
                    ctx,
                    chat,
                    &mut on_text,
                    cancel.clone(),
                )
                .await
                .map(|(tail, head)| {
                    if let Some(r) = head {
                        self.inner.receipts.push(r);
                    }
                    tail
                }),
            };
            match out {
                Ok(receipt) => {
                    if let Some(r) = &receipt {
                        self.inner.receipts.push(r.clone());
                    }
                    return Routed::Served {
                        provider: unit.device_id.clone(),
                        receipt,
                    };
                }
                Err(e) if e.try_next() => {
                    if i == 0 {
                        let reason = match e {
                            crate::infer::InferError::Busy => "primary_busy",
                            _ => "primary_unreachable",
                        };
                        self.send(stream_events_request::Msg::LeaseRequest(
                            crate::proto::LeaseRequest {
                                model_ref: model_ref.to_string(),
                                reason: reason.into(),
                            },
                        ))
                        .await;
                    }
                    last = e.reason();
                }
                Err(e) => return Routed::Failed(e.reason().into()),
            }
        }
        Routed::Fallback(last.into())
    }

    /// Send a local endpoint request through nodea (§4.5). The events come
    /// on the returned receiver; dropping the guard forgets the request and,
    /// unless it ended, cancels it at nodea. None without a backend stream.
    /// The organization's models, asked of nodea for the local endpoint's
    /// GET /openai/v1/models. None when nodea is unreachable or does not
    /// answer within `MODELS_WAIT`.
    pub async fn models_from_nodea(&self) -> Option<crate::proto::LocalModels> {
        let tx = self.inner.outbox.lock().unwrap().clone()?;
        let request_id = request_id();
        let (answer_tx, answer) = tokio::sync::oneshot::channel();
        self.inner
            .models_asked
            .lock()
            .unwrap()
            .insert(request_id.clone(), answer_tx);
        let msg =
            stream_events_request::Msg::LocalModelsRequest(crate::proto::LocalModelsRequest {
                request_id: request_id.clone(),
            });
        let sent = tx.try_send(StreamEventsRequest {
            msg: Some(msg),
            user_id: String::new(),
            device_id: self.inner.device_id.clone(),
        });
        let answer = match sent {
            Ok(()) => tokio::time::timeout(MODELS_WAIT, answer)
                .await
                .ok()
                .and_then(Result::ok),
            Err(_) => None,
        };
        self.inner.models_asked.lock().unwrap().remove(&request_id);
        answer
    }

    pub fn through_nodea(&self, body: Vec<u8>, fallback_reason: &str) -> Option<Relayed> {
        let tx = self.inner.outbox.lock().unwrap().clone()?;
        let request_id = request_id();
        let (events_tx, events) = tokio::sync::mpsc::channel(RELAY_BUFFER);
        self.inner
            .relayed
            .lock()
            .unwrap()
            .insert(request_id.clone(), events_tx);
        let msg = stream_events_request::Msg::LocalChatRequest(crate::proto::LocalChatRequest {
            request_id: request_id.clone(),
            body,
            fallback_reason: fallback_reason.to_string(),
        });
        let device_id = self.inner.device_id.clone();
        let sent = tx.try_send(StreamEventsRequest {
            msg: Some(msg),
            user_id: String::new(),
            device_id,
        });
        if sent.is_err() {
            self.inner.relayed.lock().unwrap().remove(&request_id);
            return None;
        }
        Some(Relayed {
            rt: self.clone(),
            request_id,
            events,
            ended: false,
        })
    }

    /// Serve an embeddings request directly on the model's lease, as `route`
    /// does a chat request: the units in order, then the reason to fall back.
    /// In private mode a request no unit took is tried again for up to
    /// `PRIVATE_RETRY`.
    pub async fn route_embedding(
        &self,
        model_ref: &str,
        request: &crate::proto::EmbeddingRequest,
    ) -> RoutedEmbedding {
        if !self.private() {
            return self.route_embedding_once(model_ref, request).await;
        }
        let deadline = Instant::now() + PRIVATE_RETRY;
        loop {
            match self.route_embedding_once(model_ref, request).await {
                RoutedEmbedding::Fallback(_) if Instant::now() + PRIVATE_RETRY_EVERY < deadline => {
                    tokio::time::sleep(PRIVATE_RETRY_EVERY).await;
                }
                other => return other,
            }
        }
    }

    async fn route_embedding_once(
        &self,
        model_ref: &str,
        request: &crate::proto::EmbeddingRequest,
    ) -> RoutedEmbedding {
        let (Some(links), Some(key)) = (self.links().await, self.inner.key.clone()) else {
            return RoutedEmbedding::Fallback("p2p_off".into());
        };
        let lease = match self.lease_for(model_ref).await {
            Ok(l) => l,
            Err(reason) => return RoutedEmbedding::Fallback(reason),
        };
        if let Some(r) = lease.refuse_embedding(request.dimensions) {
            return RoutedEmbedding::Refused(r);
        }
        let mut last = "no_unit";
        // Embedding models are never pooled: a pooled unit is not for them.
        for (i, unit) in lease.units.iter().filter(|u| u.head.is_none()).enumerate() {
            let ctx = crate::proto::InferContext {
                request_id: request_id(),
                lease_id: lease.lease_id.clone(),
                model_ref: model_ref.to_string(),
            };
            let out = crate::embed_direct::request(
                &links,
                &key,
                &unit.device_id,
                unit.grant.clone(),
                ctx,
                request,
            )
            .await;
            match out {
                Ok((result, receipt)) => {
                    if let Some(r) = &receipt {
                        self.inner.receipts.push(r.clone());
                    }
                    return RoutedEmbedding::Served {
                        provider: unit.device_id.clone(),
                        result,
                    };
                }
                Err(e) if e.try_next() => {
                    if i == 0 {
                        let reason = match e {
                            crate::infer::InferError::Busy => "primary_busy",
                            _ => "primary_unreachable",
                        };
                        self.send(stream_events_request::Msg::LeaseRequest(
                            crate::proto::LeaseRequest {
                                model_ref: model_ref.to_string(),
                                reason: reason.into(),
                            },
                        ))
                        .await;
                    }
                    last = e.reason();
                }
                Err(e) => return RoutedEmbedding::Failed(e.reason().into()),
            }
        }
        RoutedEmbedding::Fallback(last.into())
    }

    /// Send a local endpoint embeddings request through nodea. Its one
    /// answer comes on the returned guard. None without a backend stream.
    pub fn embed_through_nodea(
        &self,
        body: Vec<u8>,
        fallback_reason: &str,
    ) -> Option<RelayedEmbedding> {
        let tx = self.inner.outbox.lock().unwrap().clone()?;
        let request_id = request_id();
        let (answer_tx, answer) = tokio::sync::oneshot::channel();
        self.inner
            .relayed_embeddings
            .lock()
            .unwrap()
            .insert(request_id.clone(), answer_tx);
        let msg = stream_events_request::Msg::LocalEmbeddingRequest(
            crate::proto::LocalEmbeddingRequest {
                request_id: request_id.clone(),
                body,
                fallback_reason: fallback_reason.to_string(),
            },
        );
        let sent = tx.try_send(StreamEventsRequest {
            msg: Some(msg),
            user_id: String::new(),
            device_id: self.inner.device_id.clone(),
        });
        if sent.is_err() {
            self.inner
                .relayed_embeddings
                .lock()
                .unwrap()
                .remove(&request_id);
            return None;
        }
        Some(RelayedEmbedding {
            rt: self.clone(),
            request_id,
            answer: Some(answer),
        })
    }

    /// Send `LeaseInterest` when the models in use change (§4.1).
    async fn send_interest(&self) {
        let changed = self.inner.leases.lock().unwrap().interest(Instant::now());
        if let Some(model_refs) = changed {
            self.send(stream_events_request::Msg::LeaseInterest(
                crate::proto::LeaseInterest { model_refs },
            ))
            .await;
            self.keep_lease_pins().await;
        }
    }

    /// Report the receipts kept so far (§8). Only while the backend stream is
    /// up; a failed send puts them back, and those the stream may have lost
    /// when it ends go out again (`ReceiptBox::redeliver`).
    async fn send_receipts(&self) {
        let Some(tx) = self.inner.outbox.lock().unwrap().clone() else {
            return;
        };
        let receipts = self.inner.receipts.take();
        if receipts.is_empty() {
            return;
        }
        let copies = receipts.clone();
        let msg =
            stream_events_request::Msg::UsageReceipts(crate::proto::UsageReceipts { receipts });
        let sent = tx
            .send(StreamEventsRequest {
                msg: Some(msg),
                user_id: String::new(),
                device_id: self.inner.device_id.clone(),
            })
            .await;
        match sent {
            Ok(()) => self.inner.receipts.reported(&copies, Instant::now()),
            Err(e) => {
                if let Some(stream_events_request::Msg::UsageReceipts(u)) = e.0.msg {
                    for r in u.receipts {
                        self.inner.receipts.push(r);
                    }
                }
            }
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
            .chain(
                [
                    *self.inner.reflexive.lock().unwrap(),
                    *self.inner.mapped.lock().unwrap(),
                ]
                .into_iter()
                .flatten()
                .map(|r| CandidateMsg {
                    ip: r.ip().to_string(),
                    port: r.port() as u32,
                    prefix_len: 0,
                    kind: crate::proto::candidate::Kind::Reflexive as i32,
                }),
            )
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
                let peer = o.peer_device_id.clone();
                test_open(&links, o, &mut report).await;
                // The harness reads this when the backend was away while the
                // stream ran and the report could not reach it.
                println!(
                    "[p2p-test] open {} to {peer}: ok={} frames={} error={}",
                    report.command_id,
                    report.ok,
                    report.frames_echoed,
                    codes::name(report.error)
                );
            }
            Some(p2p_test_command::Op::Status(_)) | None => report.ok = true,
        }
        report.connections = links.connections() as u32;
        report.allow_entries = links.allow_entries() as u32;
        report.certified_connections = links.certified_connections() as u32;
        if let Some(t) = links.trust() {
            report.cert_serial = t.own().serial.clone();
        }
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
    let opened = links
        .open_stream_with_grant(&o.peer_device_id, ECHO, o.context, o.grant)
        .await;
    let mut s = match opened {
        Ok(s) => s,
        Err(e) => {
            report.error = match &e {
                LinkError::Refused { code, .. } => *code,
                LinkError::Withdrawn => codes::WITHDRAWN,
                LinkError::TimedOut => codes::TIMEOUT,
                LinkError::PinMismatch => codes::NOT_ALLOWED,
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

/// `echo/1` under `--p2p-test`: the base's echo, also accepting B3 grants
/// (any scope) so the harness can test grant streams without a product
/// purpose.
struct TestEcho;

impl StreamHandler for TestEcho {
    fn check(&self, entry: Option<&AllowEntry>, header: &StreamHeader) -> Result<(), u32> {
        Echo.check(entry, header)
    }

    fn check_grant(&self, _grant: &Grant, _header: &StreamHeader) -> Result<(), u32> {
        Ok(())
    }

    fn serve<'a>(&'a self, stream: &'a mut PeerStream) -> BoxFuture<'a> {
        Echo.serve(stream)
    }
}

/// How often the reflexive address is checked: NAT mappings for UDP often
/// last 30 s (§7).
const REFLEXIVE_EVERY: Duration = Duration::from_secs(25);
/// How long a NAT-PMP mapping is asked for: renewed every `REFLEXIVE_EVERY`,
/// so it survives a few missed renewals and lapses soon after the node stops.
const PORT_MAPPING_LIFETIME: Duration = Duration::from_secs(120);

/// The first IPv4 address of `host:port`, if it resolves.
async fn resolve(endpoint: &str) -> Option<SocketAddr> {
    if endpoint.is_empty() {
        return None;
    }
    tokio::net::lookup_host(endpoint)
        .await
        .ok()?
        .find(|a| a.is_ipv4())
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
        if let Some(links) = rt.links().await {
            rt.send_cert_report(&links).await;
        }
        last = Instant::now();
    }
}

/// How a request went over a route lease.
#[derive(Debug)]
pub enum Routed {
    /// Served by `provider`; the receipt, countersigned, if it came intact.
    Served {
        provider: String,
        receipt: Option<crate::proto::UsageReceipt>,
    },
    /// Nothing was sent to any provider, or every unit refused before
    /// streaming: the reason, for the public path (§4.5).
    Fallback(String),
    /// The provider failed mid-request: an error to the caller, no resend.
    Failed(String),
    /// Refused here, from the lease, as the public API refuses it; nothing
    /// was sent.
    Refused(crate::leases::Refusal),
}

/// How `route_embedding` ended.
#[derive(Debug)]
pub enum RoutedEmbedding {
    /// Served by `provider`: its result, which may be a refusal (an
    /// overlong input) the caller passes on.
    Served {
        provider: String,
        result: crate::proto::EmbeddingResult,
    },
    /// No provider took it: the reason, for the path through nodea.
    Fallback(String),
    /// The provider failed mid-request: an error to the caller, no resend.
    Failed(String),
    /// Refused here, from the lease, as the public API refuses it; nothing
    /// was sent.
    Refused(crate::leases::Refusal),
}

/// A local endpoint embeddings request nodea is serving.
pub struct RelayedEmbedding {
    rt: P2pRuntime,
    request_id: String,
    answer: Option<tokio::sync::oneshot::Receiver<crate::proto::LocalEmbeddingEvent>>,
}

impl RelayedEmbedding {
    /// Nodea's answer; None if the backend stream went away first.
    pub async fn answer(&mut self) -> Option<crate::proto::local_embedding_event::Event> {
        self.answer.take()?.await.ok()?.event
    }
}

impl Drop for RelayedEmbedding {
    fn drop(&mut self) {
        self.rt
            .inner
            .relayed_embeddings
            .lock()
            .unwrap()
            .remove(&self.request_id);
    }
}

/// How long a private-mode request keeps trying the lease's units (§4.5).
pub const PRIVATE_RETRY: Duration = Duration::from_secs(2);
/// The pause between those tries.
const PRIVATE_RETRY_EVERY: Duration = Duration::from_millis(200);

/// Events buffered per relayed request before the app reads them.
const RELAY_BUFFER: usize = 1024;

/// How long the local endpoint waits for nodea's model list.
pub const MODELS_WAIT: Duration = Duration::from_secs(5);

/// A local endpoint request nodea is serving (§4.5).
pub struct Relayed {
    rt: P2pRuntime,
    request_id: String,
    events: tokio::sync::mpsc::Receiver<crate::proto::LocalChatEvent>,
    ended: bool,
}

impl Relayed {
    /// The next event; None if the backend stream went away first.
    pub async fn next(&mut self) -> Option<crate::proto::local_chat_event::Event> {
        use crate::proto::local_chat_event::Event;
        let event = self.events.recv().await?.event?;
        let finished = match &event {
            Event::Refused(_) | Event::End(_) => true,
            Event::Token(t) => t.error.is_some(),
            Event::Accepted(_) => false,
        };
        self.ended |= finished;
        Some(event)
    }
}

impl Drop for Relayed {
    fn drop(&mut self) {
        self.rt
            .inner
            .relayed
            .lock()
            .unwrap()
            .remove(&self.request_id);
        if self.ended {
            return;
        }
        let tx = self.rt.inner.outbox.lock().unwrap().clone();
        if let Some(tx) = tx {
            let _ = tx.try_send(StreamEventsRequest {
                msg: Some(stream_events_request::Msg::LocalChatCancel(
                    crate::proto::LocalChatCancel {
                        request_id: self.request_id.clone(),
                    },
                )),
                user_id: String::new(),
                device_id: self.rt.inner.device_id.clone(),
            });
        }
    }
}

/// A request id no one can guess (§4.2: the provider refuses a replay).
fn request_id() -> String {
    new_request_id()
}

/// 32 random hex digits.
pub fn new_request_id() -> String {
    use ring::rand::SecureRandom;
    let mut b = [0u8; 16];
    ring::rand::SystemRandom::new()
        .fill(&mut b)
        .expect("system randomness");
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Every `receipt_every`, until the link stops: send `LeaseInterest` if the
/// models in use changed (§4.1) and the kept receipts (§8).
async fn receipt_loop(rt: P2pRuntime, links: PeerLinks) {
    let mut events = links.subscribe();
    let mut every = tokio::time::interval(rt.inner.opts.receipt_every);
    loop {
        tokio::select! {
            _ = every.tick() => {
                rt.send_interest().await;
                rt.send_receipts().await;
            }
            e = events.recv() => {
                if let Err(tokio::sync::broadcast::error::RecvError::Closed) = e {
                    return;
                }
            }
        }
    }
}

/// After a change, how long to wait for more before reporting: a burst of
/// requests starting or ending goes out as one `DirectLoad`.
const DIRECT_LOAD_SETTLE: Duration = Duration::from_millis(200);

/// The `DirectLoad` for `counts`: models serving none are left out.
pub(crate) fn direct_load(counts: &[(String, usize)]) -> crate::proto::DirectLoad {
    crate::proto::DirectLoad {
        models: counts
            .iter()
            .filter(|(_, n)| *n > 0)
            .map(|(model_ref, n)| crate::proto::ModelLoad {
                model_ref: model_ref.clone(),
                running: (*n).min(u32::MAX as usize) as u32,
            })
            .collect(),
    }
}

/// Until the link stops: report the `infer/1` streams served, by model,
/// when they change, and every `report_every` while any run (a new stream
/// with nodea starts from none).
async fn direct_load_loop(rt: P2pRuntime, links: PeerLinks) {
    let mut events = links.subscribe();
    let mut every = tokio::time::interval(rt.inner.opts.report_every);
    let mut last = crate::proto::DirectLoad::default();
    loop {
        let again = tokio::select! {
            _ = rt.inner.direct.changed() => {
                tokio::time::sleep(DIRECT_LOAD_SETTLE).await;
                false
            }
            _ = every.tick() => true,
            e = events.recv() => {
                if let Err(tokio::sync::broadcast::error::RecvError::Closed) = e {
                    return;
                }
                continue;
            }
        };
        let now = direct_load(&rt.inner.direct.snapshot());
        if now != last || (again && !now.models.is_empty()) {
            rt.send(stream_events_request::Msg::DirectLoad(now.clone()))
                .await;
            last = now;
        }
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
