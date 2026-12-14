//! `PeerLinks` (§5.4): one QUIC endpoint per device, a connection cache keyed
//! by peer device id, the duplicate rule, stream headers and accepts, allow
//! entries, the purposes registry and the limits of §5.5.
//!
//! B3 (appendix A, revision 3.2), all additive and inert until `set_trust`:
//! verifier path 2 (CA certificate, same org, not revoked), streams accepted
//! on a signed grant, revocation lists, and an offline mode in which only
//! path 1 (pinned keys and allow entries) is dropped.

use crate::allow::{AllowEntry, AllowTable};
use crate::codes;
use crate::frame::{self, FrameError, HEADER_MAX};
use crate::grant::{self, Grant};
use crate::keystore::{hex, DeviceKey};
use crate::netinfo::{self, Medium};
use crate::pki::{PeerCert, Trust};
use crate::proof;
use crate::seal::{hour_now, DiscoveryKey};
use crate::tls;
use crate::traversal::{self, TraversalSocket};
use nodea_proto::{StreamAccept, StreamHeader};
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};
use tokio::sync::{broadcast, watch};

pub type DeviceId = String;
pub type BoxFuture<'a> = Pin<Box<dyn Future<Output = ()> + Send + 'a>>;

/// The base's own purpose: authorised by the org proof, not by entries (§6.5).
pub const PROBE: &str = "probe/1";

#[derive(Clone, Debug)]
pub struct Config {
    pub device_id: DeviceId,
    /// UDP address to bind; port 0 lets the OS choose (BQ1: a fixed port).
    pub bind: SocketAddr,
    pub max_connections: usize,
    pub max_streams_per_connection: u32,
    pub handshakes_per_second: u32,
    /// Total receive memory reserved by accepted streams (§5.5).
    pub receive_memory_cap: usize,
    pub stream_receive_window: u64,
    pub connection_receive_window: u64,
    /// How long an opener waits for StreamAccept, and an acceptor for the header.
    pub accept_timeout: Duration,
    pub idle_timeout: Duration,
    pub keep_alive: Duration,
    pub dial_timeout: Duration,
    /// Delay between parallel dial attempts (§5.4).
    pub dial_stagger: Duration,
    /// Project 2 §7: how long a dial tries direct paths before it also tries
    /// the peer's blind relay session, if it has one.
    pub relay_after: Duration,
}

impl Config {
    pub fn new(device_id: impl Into<String>) -> Self {
        Self {
            device_id: device_id.into(),
            bind: (std::net::Ipv4Addr::UNSPECIFIED, 0).into(),
            max_connections: 16,
            max_streams_per_connection: 64,
            handshakes_per_second: 10,
            receive_memory_cap: 256 * 1024 * 1024,
            stream_receive_window: 32 * 1024 * 1024,
            connection_receive_window: 64 * 1024 * 1024,
            accept_timeout: Duration::from_secs(2),
            idle_timeout: Duration::from_secs(30),
            keep_alive: Duration::from_secs(10),
            dial_timeout: Duration::from_secs(10),
            dial_stagger: Duration::from_millis(250),
            relay_after: Duration::from_millis(1500),
        }
    }
}

/// Where a candidate address and its pin came from. Pins from mDNS are used
/// only for `probe/1` (§6.6 rule 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CandidateSource {
    /// `PeerCandidates`: the peer's live session (§6.2).
    Backend,
    /// A project message such as project 1's `PoolLinks`.
    Project,
    /// A route lease target (project 2 §4.1; base revision 3.3): kept apart
    /// from `Project` so pool links clearing theirs never clears a lease's.
    Lease,
    /// A sealed mDNS announcement (§6.4).
    Mdns,
}

impl CandidateSource {
    fn pins_purpose_streams(self) -> bool {
        !matches!(self, CandidateSource::Mdns)
    }

    /// B3: whether a certificate naming the dialed device may stand in for
    /// a pin from this source. Never for mDNS: a pair found only there must
    /// match the announced key (base §6.4, revision 3.2).
    fn certificate_stands_in(self) -> bool {
        !matches!(self, CandidateSource::Mdns)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DownReason {
    Unreachable,
    PinMismatch,
    NotAllowed,
    Withdrawn,
    Timeout,
    OsDenied,
    NoCandidates,
}

impl DownReason {
    /// `PeerLink.down_reason` (§9).
    pub fn as_str(self) -> &'static str {
        match self {
            DownReason::Unreachable => "unreachable",
            DownReason::PinMismatch => "pin_mismatch",
            DownReason::NotAllowed => "not_allowed",
            DownReason::Withdrawn => "withdrawn",
            DownReason::Timeout => "timeout",
            DownReason::OsDenied => "os_denied",
            DownReason::NoCandidates => "no_candidates",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum LinkState {
    Unknown,
    Connecting,
    Up { rtt: Duration, medium: Medium },
    Down { reason: DownReason },
}

#[derive(Clone, Debug)]
pub struct LinkEvent {
    pub peer: DeviceId,
    pub state: LinkState,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkError {
    NoCandidates,
    Unreachable(String),
    OsDenied,
    PinMismatch,
    /// The peer answered StreamAccept{ok=false} with this §5.2 code.
    Refused {
        code: u32,
        message: String,
    },
    Withdrawn,
    NoLocalKey,
    TimedOut,
    ShuttingDown,
}

impl LinkError {
    pub fn down_reason(&self) -> DownReason {
        match self {
            LinkError::NoCandidates => DownReason::NoCandidates,
            LinkError::Unreachable(_) | LinkError::NoLocalKey | LinkError::ShuttingDown => {
                DownReason::Unreachable
            }
            LinkError::OsDenied => DownReason::OsDenied,
            LinkError::PinMismatch => DownReason::PinMismatch,
            LinkError::Refused { .. } => DownReason::NotAllowed,
            LinkError::Withdrawn => DownReason::Withdrawn,
            LinkError::TimedOut => DownReason::Timeout,
        }
    }
}

impl std::fmt::Display for LinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LinkError::Refused { code, message } => {
                write!(f, "refused: {} ({message})", codes::name(*code))
            }
            LinkError::Unreachable(why) => write!(f, "unreachable: {why}"),
            other => write!(f, "{}", other.down_reason().as_str()),
        }
    }
}

impl std::error::Error for LinkError {}

#[derive(Clone, Copy, Debug)]
pub struct PurposeLimits {
    pub max_frame: usize,
}

impl Default for PurposeLimits {
    fn default() -> Self {
        Self {
            max_frame: frame::DEFAULT_PURPOSE_MAX,
        }
    }
}

/// A purpose's handler for incoming streams (§5.6).
pub trait StreamHandler: Send + Sync + 'static {
    /// Accept or refuse before any purpose frame is read. `entry` is the
    /// matching allow entry (None for `probe/1`, authorised by the org
    /// proof); check `context_match` against live state here. Return the
    /// §5.2 code to refuse with, usually `scope_refused`.
    fn check(&self, entry: Option<&AllowEntry>, header: &StreamHeader) -> Result<(), u32>;

    /// Accept or refuse a stream that carries a valid grant (B3) instead of
    /// matching an allow entry: the grant's signature, org, devices, purpose
    /// and times are already checked; check its scope against live state
    /// here. Purposes that don't take grants keep this default refusal.
    fn check_grant(&self, _grant: &Grant, _header: &StreamHeader) -> Result<(), u32> {
        Err(codes::GRANT_INVALID)
    }

    /// Serve an accepted stream. If the entry is withdrawn meanwhile, this
    /// future is dropped and the stream reset with `withdrawn`.
    fn serve<'a>(&'a self, stream: &'a mut PeerStream) -> BoxFuture<'a>;
}

/// An accepted incoming stream, after its StreamAccept{ok}.
pub struct PeerStream {
    pub peer_device_id: DeviceId,
    pub peer_spki_sha256: [u8; 32],
    pub purpose: String,
    pub context: Vec<u8>,
    pub entry: Option<AllowEntry>,
    /// The grant the stream was accepted on (B3), when not on an entry.
    pub grant: Option<Grant>,
    /// The peer's verified CA certificate (B3 path 2), if it has one.
    pub peer_cert: Option<PeerCert>,
    pub send: quinn::SendStream,
    pub recv: quinn::RecvStream,
    pub max_frame: usize,
    pub connection_id: usize,
    pub remote: SocketAddr,
}

impl PeerStream {
    /// Read a purpose frame, resetting the stream with `frame_too_large`
    /// above the limit (§5.2).
    pub async fn read_frame(&mut self) -> Result<Option<Vec<u8>>, FrameError> {
        let result = frame::read_link_frame(&mut self.recv, self.max_frame).await;
        if let Err(FrameError::TooLarge(_)) = result {
            self.reset(codes::FRAME_TOO_LARGE);
        }
        result
    }

    pub async fn write_frame(&mut self, payload: &[u8]) -> std::io::Result<()> {
        frame::write_frame(&mut self.send, payload).await
    }

    /// End the stream early with a §5.2 or purpose code.
    pub fn reset(&mut self, code: u32) {
        let _ = self.send.reset(codes::varint(code));
        let _ = self.recv.stop(codes::varint(code));
    }
}

/// A stream this device opened. Holds the connection open while it lives.
pub struct OpenedStream {
    pub send: quinn::SendStream,
    pub recv: quinn::RecvStream,
    pub connection_id: usize,
    pub max_frame: usize,
    _hold: StreamHold,
}

impl OpenedStream {
    pub async fn read_frame(&mut self) -> Result<Option<Vec<u8>>, FrameError> {
        let result = frame::read_link_frame(&mut self.recv, self.max_frame).await;
        if let Err(FrameError::TooLarge(_)) = result {
            let _ = self.send.reset(codes::varint(codes::FRAME_TOO_LARGE));
        }
        result
    }

    pub async fn write_frame(&mut self, payload: &[u8]) -> std::io::Result<()> {
        frame::write_frame(&mut self.send, payload).await
    }
}

struct StreamHold(Arc<Conn>);

impl Drop for StreamHold {
    fn drop(&mut self) {
        self.0.outgoing.fetch_sub(1, Ordering::SeqCst);
        self.0.touch();
    }
}

/// Counts an incoming stream from the moment the connection hands it over,
/// header unread: a connection retired by the duplicate rule then waits for
/// it instead of closing under a stream it is about to accept (§5.1).
struct IncomingHold(Arc<Conn>);

impl IncomingHold {
    fn new(conn: &Arc<Conn>) -> Self {
        conn.incoming.fetch_add(1, Ordering::SeqCst);
        IncomingHold(conn.clone())
    }
}

impl Drop for IncomingHold {
    fn drop(&mut self) {
        self.0.incoming.fetch_sub(1, Ordering::SeqCst);
        self.0.touch();
    }
}

/// Withdraws its entry when dropped (§5.3).
pub struct AllowGuard {
    inner: Weak<Inner>,
    id: u64,
}

impl AllowGuard {
    /// Withdraw now (same as dropping).
    pub fn withdraw(self) {}
}

impl Drop for AllowGuard {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.upgrade() {
            inner.withdraw(self.id);
        }
    }
}

/// Keeps a connection to a peer open while it lives (§5.4).
pub struct WarmGuard {
    inner: Weak<Inner>,
    peer: DeviceId,
    id: u64,
}

impl Drop for WarmGuard {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.upgrade() {
            inner.unwarm(&self.peer, self.id);
        }
    }
}

struct Conn {
    conn: quinn::Connection,
    id: usize,
    peer_spki: [u8; 32],
    /// Verifier path 2: the peer's certificate, verified at the handshake.
    cert: Option<PeerCert>,
    /// When the CA certificate we presented on this connection expires;
    /// None if we presented a self-signed one (no trust yet).
    presented_until_ms: Option<i64>,
    dialed_by_us: bool,
    device: Mutex<Option<DeviceId>>,
    /// Accepted streams open on it.
    incoming: AtomicUsize,
    /// Streams we opened on it, still held.
    outgoing: AtomicUsize,
    last_activity: Mutex<Instant>,
    retiring: AtomicBool,
}

impl Conn {
    fn touch(&self) {
        *self.last_activity.lock().unwrap() = Instant::now();
    }

    fn device(&self) -> Option<DeviceId> {
        self.device.lock().unwrap().clone()
    }

    fn busy(&self) -> bool {
        self.incoming.load(Ordering::SeqCst) + self.outgoing.load(Ordering::SeqCst) > 0
    }

    /// Path 2 holds now: a CA certificate still valid at `now_ms`.
    fn certified_at(&self, now_ms: i64) -> bool {
        self.cert.as_ref().is_some_and(|c| c.not_after_ms > now_ms)
    }

    /// Both ends were certified when the connection was made, and both
    /// certificates are still valid: a grant stream can be accepted on it.
    fn carries_grants_at(&self, now_ms: i64) -> bool {
        self.certified_at(now_ms) && self.presented_until_ms.is_some_and(|t| t > now_ms)
    }
}

enum Auth {
    Entries,
    OrgProof,
}

struct Registered {
    limits: PurposeLimits,
    handler: Arc<dyn StreamHandler>,
    auth: Auth,
}

struct Accepted {
    entry_id: Option<u64>,
    /// When the stream's grant expires (unix seconds), for offline mode.
    grant_exp: Option<i64>,
    reset: watch::Sender<Option<u32>>,
}

/// Per source: addresses and the key to pin.
type Candidates = HashMap<CandidateSource, (Vec<SocketAddr>, [u8; 32])>;

/// What authorising a stream found: the handler, its limits, and the entry
/// or the grant it was accepted on.
type Authorised = (
    Arc<dyn StreamHandler>,
    PurposeLimits,
    Option<(u64, AllowEntry)>,
    Option<Grant>,
);

/// A peer certificate this device saw on a link, for `CertificateReport`
/// (project 2 §6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeenCertificate {
    pub serial: Vec<u8>,
    pub device_id: DeviceId,
    pub cert_sha256: [u8; 32],
    pub seen_at_ms: i64,
}

/// At most this many unreported certificates are kept (the backend takes
/// 256 per report).
const SEEN_MAX: usize = 256;
/// Project 2 §7: how long after the peer's punch a dial to a punched
/// address starts, and how long a punch is remembered for dials.
const PUNCH_SETTLE: Duration = Duration::from_millis(50);
const PUNCH_MEMORY: Duration = Duration::from_secs(10);
/// How many reported certificate hashes are remembered to report each once.
const REPORTED_MAX: usize = 4096;

#[derive(Default)]
struct State {
    conns: HashMap<usize, Arc<Conn>>,
    by_device: HashMap<DeviceId, usize>,
    candidates: HashMap<DeviceId, Candidates>,
    warm: HashMap<DeviceId, HashMap<u64, String>>,
    links: HashMap<DeviceId, LinkState>,
    allow: AllowTable,
    accepted: HashMap<u64, Accepted>,
    purposes: HashMap<String, Registered>,
    dial_locks: HashMap<DeviceId, Arc<tokio::sync::Mutex<()>>>,
    handshakes: HashMap<IpAddr, (Instant, u32)>,
    org_key: Option<DiscoveryKey>,
    suspended: bool,
    shutting_down: bool,
    trust: Option<Arc<Trust>>,
    revoked: HashSet<Vec<u8>>,
    /// Backend gone with B3 trust: path 1 dropped, path 2 kept (rev 3.2).
    offline: bool,
    seen: Vec<SeenCertificate>,
    reported: HashSet<[u8; 32]>,
    /// Project 2 §7: per peer, the addresses punched and when (dials to
    /// them wait for it), and its blind relay session.
    punches: HashMap<DeviceId, (Vec<SocketAddr>, Instant)>,
    relays: HashMap<DeviceId, PeerRelay>,
}

impl State {
    /// Whether something keeps the connection to `peer` open while idle: an
    /// allow entry, a warm guard, or a route lease naming the peer (project 2
    /// §7: its keep-alives hold the NAT mappings, so the next request needs
    /// no new punch).
    fn holds(&self, peer: &str) -> bool {
        self.allow.any_for_peer(peer)
            || self.warm.get(peer).is_some_and(|w| !w.is_empty())
            || self
                .candidates
                .get(peer)
                .is_some_and(|c| c.contains_key(&CandidateSource::Lease))
    }
}

/// A peer's blind relay session: its synthetic address once registered.
struct PeerRelay {
    session_id: traversal::SessionId,
    synthetic: Option<SocketAddr>,
}

struct Inner {
    cfg: Config,
    key: Arc<DeviceKey>,
    endpoint: quinn::Endpoint,
    socket: TraversalSocket,
    transport: Arc<quinn::TransportConfig>,
    state: Mutex<State>,
    events: broadcast::Sender<LinkEvent>,
    memory: AtomicUsize,
    next_id: AtomicU64,
}

/// The node's links to other devices of its organization (§5.4).
#[derive(Clone)]
pub struct PeerLinks {
    inner: Arc<Inner>,
}

/// The link's UDP socket. The unspecified IPv6 address binds dual-stack, so
/// one port speaks IPv4 and IPv6 (project 2 §7, N28); on a host without
/// IPv6 it falls back to IPv4 alone.
fn bind_link_socket(addr: SocketAddr) -> std::io::Result<std::net::UdpSocket> {
    match addr {
        SocketAddr::V6(v6) if v6.ip().is_unspecified() => {
            let dual = || -> std::io::Result<std::net::UdpSocket> {
                use socket2::{Domain, Protocol, Socket, Type};
                let socket = Socket::new(Domain::IPV6, Type::DGRAM, Some(Protocol::UDP))?;
                socket.set_only_v6(false)?;
                socket.bind(&addr.into())?;
                Ok(socket.into())
            };
            dual().or_else(|_| {
                std::net::UdpSocket::bind((std::net::Ipv4Addr::UNSPECIFIED, addr.port()))
            })
        }
        _ => std::net::UdpSocket::bind(addr),
    }
}

impl PeerLinks {
    /// Bind the endpoint and start accepting. Must run inside a tokio runtime.
    pub fn start(cfg: Config, key: Arc<DeviceKey>) -> std::io::Result<Self> {
        let transport = Arc::new(transport_config(&cfg));
        let server = quic_server_config(&key, &transport, None)?;
        // Project 2 §7: STUN, hole punches and the blind relay share the
        // QUIC port, so the NAT mapping a peer dials is the link's own.
        let runtime: Arc<dyn quinn::Runtime> = Arc::new(quinn::TokioRuntime);
        let socket = TraversalSocket::new(runtime.wrap_udp_socket(bind_link_socket(cfg.bind)?)?);
        let endpoint = quinn::Endpoint::new_with_abstract_socket(
            quinn::EndpointConfig::default(),
            Some(server),
            Arc::new(socket.clone()),
            runtime,
        )?;
        let (events, _) = broadcast::channel(256);
        let inner = Arc::new(Inner {
            cfg,
            key,
            endpoint,
            socket,
            transport,
            state: Mutex::new(State::default()),
            events,
            memory: AtomicUsize::new(0),
            next_id: AtomicU64::new(1),
        });
        tokio::spawn(accept_loop(Arc::downgrade(&inner), inner.endpoint.clone()));
        tokio::spawn(reaper(Arc::downgrade(&inner)));
        tokio::spawn(b3_watch(Arc::downgrade(&inner)));
        Ok(Self { inner })
    }

    pub fn device_id(&self) -> &str {
        &self.inner.cfg.device_id
    }

    pub fn spki_sha256(&self) -> [u8; 32] {
        self.inner.key.spki_sha256()
    }

    /// The bound UDP address; its port goes into `PeerAdvert`.
    pub fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.inner.endpoint.local_addr()
    }

    /// Project 2 §7: the link socket's address as the reflector sees it,
    /// its reflexive candidate.
    pub async fn reflexive_address(&self, reflector: SocketAddr) -> std::io::Result<SocketAddr> {
        self.inner.socket.reflexive_address(reflector).await
    }

    /// Project 2 §7 (`PunchRequest`): at `at`, send hole punches to `addrs`,
    /// `peer`'s punch candidates, to open this side's NAT towards them;
    /// again 100 and 250 ms later. Dials to those addresses wait for it.
    pub fn punch(&self, peer: &str, addrs: Vec<SocketAddr>, at: Instant) {
        if addrs.is_empty() {
            return;
        }
        self.inner
            .state
            .lock()
            .unwrap()
            .punches
            .insert(peer.to_string(), (addrs.clone(), at));
        let socket = self.inner.socket.clone();
        tokio::spawn(async move {
            for offset in [0u64, 100, 250] {
                tokio::time::sleep_until((at + Duration::from_millis(offset)).into()).await;
                for addr in &addrs {
                    let _ = socket.punch(*addr).await;
                }
            }
        });
    }

    /// Project 2 §7: a relay session with `peer` is on its way (its
    /// endpoints are still being resolved): a dial that starts now waits for
    /// it after `relay_after` instead of ruling the relay out. `join_relay`
    /// completes it, or drops it if the join fails.
    pub fn expect_relay(&self, peer: &str, session_id: traversal::SessionId) {
        let mut st = self.inner.state.lock().unwrap();
        if st.relays.get(peer).map(|r| r.session_id) != Some(session_id) {
            let previous = st.relays.insert(
                peer.to_string(),
                PeerRelay {
                    session_id,
                    synthetic: None,
                },
            );
            if let Some(old) = previous {
                self.inner.socket.remove_relay(&old.session_id);
            }
        }
    }

    /// Project 2 §7 (`RelaySession`): join `peer`'s blind relay session over
    /// UDP, or over TCP if UDP gets no answer. Dials to `peer` then also try
    /// the relay after `relay_after`; a connection the peer makes through it
    /// is accepted like any other. Replaces the peer's previous session; a
    /// new token for the same session renews it in place.
    pub async fn join_relay(
        &self,
        peer: &str,
        session_id: traversal::SessionId,
        token: &[u8],
        udp: Option<SocketAddr>,
        tcp: Option<SocketAddr>,
    ) -> std::io::Result<SocketAddr> {
        let current = {
            let st = self.inner.state.lock().unwrap();
            st.relays
                .get(peer)
                .filter(|r| r.session_id == session_id)
                .and_then(|r| r.synthetic)
        };
        if let Some(synthetic) = current {
            if self.inner.socket.renew_relay(&session_id, token).await {
                return Ok(synthetic);
            }
        }
        self.expect_relay(peer, session_id);
        let mut joined = Err(std::io::Error::other("no relay endpoint"));
        if let Some(relay) = udp {
            joined = self.inner.socket.relay_udp(session_id, token, relay).await;
        }
        if joined.is_err() {
            if let Some(relay) = tcp {
                joined = self.inner.socket.relay_tcp(session_id, token, relay).await;
            }
        }
        let mut st = self.inner.state.lock().unwrap();
        match (&joined, st.relays.get_mut(peer)) {
            (Ok(synthetic), Some(r)) if r.session_id == session_id => {
                r.synthetic = Some(*synthetic);
            }
            (Err(_), Some(r)) if r.session_id == session_id => {
                st.relays.remove(peer);
            }
            _ => {}
        }
        joined
    }

    /// Leave `peer`'s blind relay session (the org no longer allows it).
    pub fn leave_relay(&self, peer: &str) {
        let removed = self.inner.state.lock().unwrap().relays.remove(peer);
        if let Some(r) = removed {
            self.inner.socket.remove_relay(&r.session_id);
        }
    }

    /// Peers with a registered blind relay session.
    pub fn relayed_peers(&self) -> Vec<DeviceId> {
        let st = self.inner.state.lock().unwrap();
        let mut peers: Vec<_> = st
            .relays
            .iter()
            .filter(|(_, r)| r.synthetic.is_some())
            .map(|(p, _)| p.clone())
            .collect();
        peers.sort();
        peers
    }

    /// Open a stream to `peer` for `purpose`, dialing or reusing a
    /// connection. Returns after the peer's StreamAccept{ok}.
    pub async fn open_stream(
        &self,
        peer: &str,
        purpose: &str,
        context: Vec<u8>,
    ) -> Result<OpenedStream, LinkError> {
        self.open_stream_with_grant(peer, purpose, context, Vec::new())
            .await
    }

    /// [`open_stream`](Self::open_stream) carrying a grant from the backend
    /// in `StreamHeader.grant` (B3): the peer accepts it without an allow
    /// entry if this device has a CA certificate and the grant is valid.
    pub async fn open_stream_with_grant(
        &self,
        peer: &str,
        purpose: &str,
        context: Vec<u8>,
        grant: Vec<u8>,
    ) -> Result<OpenedStream, LinkError> {
        let probe = purpose == PROBE;
        let mut conn = self.inner.connection(peer, probe).await?;
        if !grant.is_empty() {
            conn = self.inner.renewed_for_grants(conn, peer).await?;
        }
        match self
            .open_on(&conn, purpose, context.clone(), grant.clone())
            .await
        {
            // Both devices dialed and the peer closed this one as the
            // duplicate (§5.1) before it saw our stream: the stream never
            // opened, so open it on the connection that was kept.
            Err(LinkError::Unreachable(_)) if closed_as_duplicate(&conn) => {
                let kept = self.inner.kept_instead_of(&conn, peer, probe).await?;
                self.open_on(&kept, purpose, context, grant).await
            }
            other => other,
        }
    }

    async fn open_on(
        &self,
        conn: &Arc<Conn>,
        purpose: &str,
        context: Vec<u8>,
        grant: Vec<u8>,
    ) -> Result<OpenedStream, LinkError> {
        let inner = &self.inner;
        let probe = purpose == PROBE;
        let org_proof = if probe {
            let key = inner.state.lock().unwrap().org_key.clone();
            let key = key.ok_or(LinkError::Withdrawn)?;
            let exporter = proof::exporter(&conn.conn).ok_or(LinkError::Withdrawn)?;
            proof::make(&key, hour_now(), &exporter, &inner.cfg.device_id)
        } else {
            Vec::new()
        };
        let max_frame = inner
            .state
            .lock()
            .unwrap()
            .purposes
            .get(purpose)
            .map(|r| r.limits.max_frame)
            .unwrap_or(frame::DEFAULT_PURPOSE_MAX);
        conn.outgoing.fetch_add(1, Ordering::SeqCst);
        conn.touch();
        let hold = StreamHold(conn.clone());
        let (mut send, mut recv) = conn.conn.open_bi().await.map_err(|e| lost(conn, e))?;
        let header = StreamHeader {
            purpose: purpose.to_string(),
            context,
            from_device_id: inner.cfg.device_id.clone(),
            org_proof,
            grant,
        };
        frame::write_msg(&mut send, &header)
            .await
            .map_err(|e| lost(conn, e))?;
        let accept: StreamAccept = match tokio::time::timeout(
            inner.cfg.accept_timeout,
            frame::read_msg(&mut recv, HEADER_MAX),
        )
        .await
        {
            Err(_) => {
                let _ = send.reset(codes::varint(codes::TIMEOUT));
                return Err(LinkError::TimedOut);
            }
            Ok(Err(e)) => {
                return Err(match stream_reset_code(&e) {
                    Some(codes::WITHDRAWN) => LinkError::Withdrawn,
                    Some(code) => LinkError::Refused {
                        code,
                        message: String::new(),
                    },
                    None => lost(conn, e),
                })
            }
            Ok(Ok(accept)) => accept,
        };
        if !accept.ok {
            return Err(LinkError::Refused {
                code: accept.error,
                message: accept.message,
            });
        }
        Ok(OpenedStream {
            send,
            recv,
            connection_id: conn.id,
            max_frame,
            _hold: hold,
        })
    }

    /// Register the handler for incoming streams of `purpose` (§5.6).
    pub fn on_stream(&self, purpose: &str, limits: PurposeLimits, handler: impl StreamHandler) {
        self.inner
            .register(purpose, limits, Arc::new(handler), Auth::Entries);
    }

    /// Register `probe/1`'s handler: authorised by the org proof (§6.5).
    pub(crate) fn on_probe(&self, limits: PurposeLimits, handler: impl StreamHandler) {
        self.inner
            .register(PROBE, limits, Arc::new(handler), Auth::OrgProof);
    }

    /// Allow `entry.peer` to open streams of `entry.purpose` (§5.3). Dropping
    /// the guard withdraws the entry.
    pub fn allow_peer(&self, entry: AllowEntry) -> AllowGuard {
        let id = self.inner.state.lock().unwrap().allow.insert(entry);
        AllowGuard {
            inner: Arc::downgrade(&self.inner),
            id,
        }
    }

    /// Add addresses for `peer` with the key to pin (§5.4). Replaces what
    /// `source` said before; an empty list forgets the source.
    pub fn add_candidates(
        &self,
        peer: &str,
        source: CandidateSource,
        candidates: Vec<SocketAddr>,
        spki_sha256: [u8; 32],
    ) {
        let mut st = self.inner.state.lock().unwrap();
        let by_source = st.candidates.entry(peer.to_string()).or_default();
        if candidates.is_empty() {
            by_source.remove(&source);
        } else {
            by_source.insert(source, (candidates, spki_sha256));
        }
        if by_source.is_empty() {
            st.candidates.remove(peer);
        }
    }

    /// Forget every candidate from `source` except for the peers in `keep`.
    pub fn retain_candidates(&self, source: CandidateSource, keep: &[DeviceId]) {
        let mut st = self.inner.state.lock().unwrap();
        for (peer, by_source) in st.candidates.iter_mut() {
            if !keep.contains(peer) {
                by_source.remove(&source);
            }
        }
        st.candidates.retain(|_, s| !s.is_empty());
    }

    /// Peers with candidates, and whether any of them came from the backend.
    pub fn candidate_peers(&self) -> Vec<(DeviceId, Vec<CandidateSource>)> {
        let st = self.inner.state.lock().unwrap();
        st.candidates
            .iter()
            .map(|(p, s)| (p.clone(), s.keys().copied().collect()))
            .collect()
    }

    /// Keep a connection to `peer` open, dialing if needed, until the guard
    /// is dropped. `holder` names the user, e.g. "pool:<pool_id>".
    pub fn keep_warm(&self, peer: &str, holder: &str) -> WarmGuard {
        let id = self.inner.next_id.fetch_add(1, Ordering::SeqCst);
        self.inner
            .state
            .lock()
            .unwrap()
            .warm
            .entry(peer.to_string())
            .or_default()
            .insert(id, holder.to_string());
        tokio::spawn(warm_loop(Arc::downgrade(&self.inner), peer.to_string(), id));
        WarmGuard {
            inner: Arc::downgrade(&self.inner),
            peer: peer.to_string(),
            id,
        }
    }

    pub fn link_state(&self, peer: &str) -> LinkState {
        self.inner
            .state
            .lock()
            .unwrap()
            .links
            .get(peer)
            .cloned()
            .unwrap_or(LinkState::Unknown)
    }

    /// Close the connection to `peer` and forget its state, so the link is
    /// established again from scratch: a holder (`keep_warm`) dials a new
    /// one, and the dial's outcome is the link's next state. For a stream
    /// that timed out on a link that still looked up (P2P project 1 §4.7):
    /// until the idle timeout the old connection would keep reporting up.
    pub fn redial(&self, peer: &str) {
        let conn = {
            let mut st = self.inner.state.lock().unwrap();
            let Some(id) = st.by_device.remove(peer) else {
                return;
            };
            let conn = st.conns.remove(&id);
            self.inner.emit(&mut st, peer, LinkState::Unknown);
            conn
        };
        if let Some(c) = conn {
            c.conn.close(codes::varint(codes::NONE), b"redial");
        }
    }

    /// Some peer is unreachable because the OS refused local-network access
    /// (macOS Local Network privacy), so the user can be told how to allow it.
    pub fn os_denied(&self) -> bool {
        self.inner.state.lock().unwrap().links.values().any(|s| {
            matches!(
                s,
                LinkState::Down {
                    reason: DownReason::OsDenied
                }
            )
        })
    }

    pub fn subscribe(&self) -> broadcast::Receiver<LinkEvent> {
        self.inner.events.subscribe()
    }

    /// The org discovery key for probe proofs; None turns probes off.
    pub fn set_discovery_key(&self, key: Option<DiscoveryKey>) {
        self.inner.state.lock().unwrap().org_key = key;
    }

    pub fn discovery_key(&self) -> Option<DiscoveryKey> {
        self.inner.state.lock().unwrap().org_key.clone()
    }

    /// The node's backend session has been down too long (§5.1), or P2P was
    /// turned off: drop every allow entry, close every connection and serve
    /// nothing until `resume`.
    pub fn suspend(&self) {
        let ids = {
            let mut st = self.inner.state.lock().unwrap();
            st.suspended = true;
            st.allow.ids()
        };
        for id in ids {
            self.inner.withdraw(id);
        }
        self.inner.close_all(codes::WITHDRAWN);
    }

    pub fn resume(&self) {
        let mut st = self.inner.state.lock().unwrap();
        st.suspended = false;
        st.offline = false;
    }

    /// The backend has been gone too long, with B3 trust (revision 3.2):
    /// like [`suspend`](Self::suspend) for path 1 (every allow entry dropped,
    /// connections without a valid CA certificate closed), but certified
    /// connections and grant streams stay until the certificate or the grant
    /// expires on the corrected clock. Ended by `resume`.
    pub fn go_offline(&self) {
        let ids = {
            let mut st = self.inner.state.lock().unwrap();
            st.offline = true;
            st.allow.ids()
        };
        for id in ids {
            self.inner.withdraw(id);
        }
        let now = self.inner.now_ms();
        let uncertified: Vec<Arc<Conn>> = {
            let st = self.inner.state.lock().unwrap();
            st.conns
                .values()
                .filter(|c| !c.certified_at(now))
                .cloned()
                .collect()
        };
        for c in uncertified {
            c.conn.close(
                codes::varint(codes::WITHDRAWN),
                codes::name(codes::WITHDRAWN).as_bytes(),
            );
        }
    }

    pub fn is_offline(&self) -> bool {
        self.inner.state.lock().unwrap().offline
    }

    /// Our CA certificate, the roots, grant keys and the corrected clock
    /// (B3); None turns path 2 and grants off. New connections present the
    /// certificate; existing ones keep what they negotiated.
    pub fn set_trust(&self, trust: Option<Trust>) -> std::io::Result<()> {
        let trust = trust.map(Arc::new);
        let presented = trust.as_ref().map(|t| t.own_cert().clone());
        let server =
            quic_server_config(&self.inner.key, &self.inner.transport, presented.as_ref())?;
        self.inner.endpoint.set_server_config(Some(server));
        self.inner.state.lock().unwrap().trust = trust;
        Ok(())
    }

    pub fn trust(&self) -> Option<Arc<Trust>> {
        self.inner.state.lock().unwrap().trust.clone()
    }

    /// The org's whole revocation list (`PeerRevocations`): connections to a
    /// revoked certificate close at once with `revoked`, and no new one is
    /// accepted.
    pub fn set_revocations(&self, serials: Vec<Vec<u8>>) {
        let revoked: Vec<Arc<Conn>> = {
            let mut st = self.inner.state.lock().unwrap();
            st.revoked = serials
                .into_iter()
                .map(|s| s.into_iter().skip_while(|b| *b == 0).collect())
                .collect();
            st.conns
                .values()
                .filter(|c| {
                    c.cert
                        .as_ref()
                        .is_some_and(|p| st.revoked.contains(&p.serial))
                })
                .cloned()
                .collect()
        };
        for c in revoked {
            c.conn.close(
                codes::varint(codes::REVOKED),
                codes::name(codes::REVOKED).as_bytes(),
            );
        }
    }

    /// Peer certificates seen since the last call, each reported once.
    pub fn take_seen_certificates(&self) -> Vec<SeenCertificate> {
        let mut st = self.inner.state.lock().unwrap();
        let seen = std::mem::take(&mut st.seen);
        if st.reported.len() + seen.len() > REPORTED_MAX {
            st.reported.clear();
        }
        st.reported.extend(seen.iter().map(|c| c.cert_sha256));
        seen
    }

    /// Live connections whose peer passed verifier path 2.
    pub fn certified_connections(&self) -> usize {
        let now = self.inner.now_ms();
        let st = self.inner.state.lock().unwrap();
        st.conns.values().filter(|c| c.certified_at(now)).count()
    }

    pub fn is_suspended(&self) -> bool {
        self.inner.state.lock().unwrap().suspended
    }

    /// Close every connection with `shutting_down` and stop the endpoint.
    pub async fn shutdown(&self) {
        self.inner.state.lock().unwrap().shutting_down = true;
        self.inner.close_all(codes::SHUTTING_DOWN);
        self.inner
            .endpoint
            .close(codes::varint(codes::SHUTTING_DOWN), b"");
        self.inner.endpoint.wait_idle().await;
    }

    /// Close the connection to `peer` unless a purpose holds it (§7.1: probe
    /// connections are closed after measuring).
    pub fn release_if_unheld(&self, peer: &str) {
        let conn = {
            let st = self.inner.state.lock().unwrap();
            if st.holds(peer) {
                return;
            }
            st.by_device
                .get(peer)
                .and_then(|id| st.conns.get(id))
                .cloned()
        };
        if let Some(conn) = conn {
            if !conn.busy() {
                conn.conn.close(codes::varint(codes::NONE), b"");
            }
        }
    }

    /// Live connection facts for `peer`, if connected: its key, RTT and medium.
    pub fn connection_info(&self, peer: &str) -> Option<([u8; 32], Duration, Medium)> {
        let conn = {
            let st = self.inner.state.lock().unwrap();
            st.by_device
                .get(peer)
                .and_then(|id| st.conns.get(id))
                .cloned()
        }?;
        let medium = netinfo::medium_towards(
            traversal::canonical(conn.conn.remote_address()),
            &netinfo::local_interfaces(),
        );
        Some((conn.peer_spki, conn.conn.rtt(), medium))
    }

    /// Peers with a live connection.
    pub fn connected_peers(&self) -> Vec<DeviceId> {
        let st = self.inner.state.lock().unwrap();
        st.by_device.keys().cloned().collect()
    }

    pub fn connections(&self) -> usize {
        self.inner.state.lock().unwrap().conns.len()
    }

    pub fn allow_entries(&self) -> usize {
        self.inner.state.lock().unwrap().allow.len()
    }

    /// Receive memory reserved by accepted streams now.
    pub fn reserved_memory(&self) -> usize {
        self.inner.memory.load(Ordering::SeqCst)
    }

    /// The connection id `open_stream` to `peer` would reuse, if any.
    pub fn connection_id(&self, peer: &str) -> Option<usize> {
        self.inner
            .state
            .lock()
            .unwrap()
            .by_device
            .get(peer)
            .copied()
    }
}

fn quic_server_config(
    key: &DeviceKey,
    transport: &Arc<quinn::TransportConfig>,
    presented: Option<&rustls::pki_types::CertificateDer<'static>>,
) -> std::io::Result<quinn::ServerConfig> {
    let crypto = tls::server_config_with(key, presented)
        .map_err(|e| std::io::Error::other(format!("TLS config: {e}")))?;
    let mut server = quinn::ServerConfig::with_crypto(Arc::new(crypto));
    server.transport_config(transport.clone());
    Ok(server)
}

fn transport_config(cfg: &Config) -> quinn::TransportConfig {
    let mut t = quinn::TransportConfig::default();
    t.max_concurrent_bidi_streams(quinn::VarInt::from_u32(cfg.max_streams_per_connection))
        .max_concurrent_uni_streams(quinn::VarInt::from_u32(0))
        .stream_receive_window(
            quinn::VarInt::from_u64(cfg.stream_receive_window).expect("window fits a varint"),
        )
        .receive_window(
            quinn::VarInt::from_u64(cfg.connection_receive_window).expect("window fits a varint"),
        )
        .send_window(cfg.connection_receive_window)
        .max_idle_timeout(Some(
            quinn::IdleTimeout::try_from(cfg.idle_timeout).expect("idle timeout fits"),
        ))
        .keep_alive_interval(Some(cfg.keep_alive));
    t
}

/// Whether the peer closed `conn` because it kept another connection (§5.1).
fn closed_as_duplicate(conn: &Conn) -> bool {
    matches!(
        conn.conn.close_reason(),
        Some(quinn::ConnectionError::ApplicationClosed(close))
            if close.error_code.into_inner() == codes::DUPLICATE as u64
    )
}

/// A stream on `conn` failed: unreachable, with why the connection closed
/// when it did (a code and a reason, never stream contents).
fn lost(conn: &Conn, e: impl std::fmt::Display) -> LinkError {
    LinkError::Unreachable(match conn.conn.close_reason() {
        Some(reason) => format!("{e} ({reason})"),
        None => e.to_string(),
    })
}

/// The reset code in a frame error, if the peer reset the stream.
fn stream_reset_code(e: &FrameError) -> Option<u32> {
    let FrameError::Io(io) = e else { return None };
    let read = io.get_ref()?.downcast_ref::<quinn::ReadError>()?;
    match read {
        quinn::ReadError::Reset(code) => u32::try_from(code.into_inner()).ok(),
        _ => None,
    }
}

impl Inner {
    /// The corrected clock when there is trust, else the system clock.
    fn now_ms(&self) -> i64 {
        match self.state.lock().unwrap().trust.as_ref() {
            Some(t) => t.now_ms(),
            None => crate::pki::Clock::System.now_ms(),
        }
    }

    fn emit(&self, st: &mut State, peer: &str, state: LinkState) {
        if st.links.get(peer) == Some(&state) {
            return;
        }
        st.links.insert(peer.to_string(), state.clone());
        let _ = self.events.send(LinkEvent {
            peer: peer.to_string(),
            state,
        });
    }

    fn register(
        &self,
        purpose: &str,
        limits: PurposeLimits,
        handler: Arc<dyn StreamHandler>,
        auth: Auth,
    ) {
        self.state.lock().unwrap().purposes.insert(
            purpose.to_string(),
            Registered {
                limits,
                handler,
                auth,
            },
        );
    }

    fn withdraw(&self, id: u64) {
        let (conn, resets) = {
            let mut st = self.state.lock().unwrap();
            let Some(entry) = st.allow.remove(id) else {
                return;
            };
            let resets: Vec<watch::Sender<Option<u32>>> = st
                .accepted
                .values()
                .filter(|a| a.entry_id == Some(id))
                .map(|a| a.reset.clone())
                .collect();
            let peer = entry.peer_device_id;
            let held = st.holds(&peer);
            let conn = if held {
                None
            } else {
                st.by_device
                    .get(&peer)
                    .and_then(|c| st.conns.get(c))
                    .cloned()
            };
            (conn, resets)
        };
        for reset in resets {
            let _ = reset.send(Some(codes::WITHDRAWN));
        }
        // The last entry for this peer: close the connection unless we hold
        // it ourselves with an open stream (§5.3).
        if let Some(conn) = conn {
            if conn.outgoing.load(Ordering::SeqCst) == 0 {
                tokio::spawn(async move {
                    // Let the resets go out first.
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    conn.conn
                        .close(codes::varint(codes::WITHDRAWN), b"withdrawn");
                });
            }
        }
    }

    fn unwarm(&self, peer: &str, id: u64) {
        let mut st = self.state.lock().unwrap();
        if let Some(w) = st.warm.get_mut(peer) {
            w.remove(&id);
            if w.is_empty() {
                st.warm.remove(peer);
            }
        }
    }

    fn close_all(&self, code: u32) {
        let conns: Vec<Arc<Conn>> = self.state.lock().unwrap().conns.values().cloned().collect();
        for c in conns {
            c.conn
                .close(codes::varint(code), codes::name(code).as_bytes());
        }
    }

    /// Pin and addresses for a dial to `peer`, and whether a certificate may
    /// stand in for the pin. Purpose streams take pins only from the backend
    /// or a project; probes take any, preferring those.
    fn dial_target(&self, peer: &str, probe: bool) -> Option<(Vec<SocketAddr>, [u8; 32], bool)> {
        let st = self.state.lock().unwrap();
        let by_source = st.candidates.get(peer)?;
        let order = [
            CandidateSource::Backend,
            CandidateSource::Project,
            CandidateSource::Lease,
            CandidateSource::Mdns,
        ];
        let pin_source = order
            .into_iter()
            .find(|s| by_source.contains_key(s) && (probe || s.pins_purpose_streams()))?;
        let pin = by_source[&pin_source].1;
        // Addresses from every source that agrees on the pin.
        let mut addrs = Vec::new();
        for (source, (a, p)) in by_source {
            if *p == pin && (probe || source.pins_purpose_streams()) {
                addrs.extend(a.iter().copied());
            }
        }
        Some((addrs, pin, pin_source.certificate_stands_in()))
    }

    /// The connection to `peer` the duplicate rule kept instead of `lost`.
    /// The peer closes the loser only once it holds the winner, whose
    /// handshake ends here moments later: wait for it rather than dial
    /// again, since a new dial from us would lose the rule the same way.
    async fn kept_instead_of(
        self: &Arc<Self>,
        lost: &Conn,
        peer: &str,
        probe: bool,
    ) -> Result<Arc<Conn>, LinkError> {
        if let Some((_, pin, certs)) = self.dial_target(peer, probe) {
            let until = Instant::now() + self.cfg.accept_timeout;
            while Instant::now() < until {
                if let Some(c) = self.usable(peer, &pin, certs).filter(|c| c.id != lost.id) {
                    return Ok(c);
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
        self.connection(peer, probe).await
    }

    /// A connection made before we (or the peer) had a CA certificate, or
    /// whose certificates have since expired, can't carry a grant stream:
    /// the peer checks the certificate it saw at the handshake. When nothing
    /// runs on it, close it and dial a fresh one; otherwise use it as it is.
    async fn renewed_for_grants(
        self: &Arc<Self>,
        conn: Arc<Conn>,
        peer: &str,
    ) -> Result<Arc<Conn>, LinkError> {
        let has_trust = self.state.lock().unwrap().trust.is_some();
        if !has_trust || conn.carries_grants_at(self.now_ms()) || conn.busy() {
            return Ok(conn);
        }
        conn.conn.close(codes::varint(codes::NONE), b"renew");
        self.connection(peer, false).await
    }

    fn usable(&self, peer: &str, pin: &[u8; 32], certs: bool) -> Option<Arc<Conn>> {
        let st = self.state.lock().unwrap();
        let conn = st.by_device.get(peer).and_then(|id| st.conns.get(id))?;
        let certified = certs
            && conn
                .cert
                .as_ref()
                .is_some_and(|c| c.device_id == peer && !st.revoked.contains(&c.serial));
        ((conn.peer_spki == *pin || certified)
            && !conn.retiring.load(Ordering::SeqCst)
            && conn.conn.close_reason().is_none())
        .then(|| conn.clone())
    }

    async fn connection(self: &Arc<Self>, peer: &str, probe: bool) -> Result<Arc<Conn>, LinkError> {
        {
            let st = self.state.lock().unwrap();
            if st.shutting_down {
                return Err(LinkError::ShuttingDown);
            }
            if st.suspended {
                return Err(LinkError::Withdrawn);
            }
        }
        let Some((addrs, pin, certs)) = self.dial_target(peer, probe) else {
            // A peer may have dialed us (a probe from a device we did not
            // hear): probes can use that connection as it is.
            if probe {
                let st = self.state.lock().unwrap();
                if let Some(c) = st.by_device.get(peer).and_then(|id| st.conns.get(id)) {
                    return Ok(c.clone());
                }
            }
            let mut st = self.state.lock().unwrap();
            self.emit(
                &mut st,
                peer,
                LinkState::Down {
                    reason: DownReason::NoCandidates,
                },
            );
            return Err(LinkError::NoCandidates);
        };
        if let Some(c) = self.usable(peer, &pin, certs) {
            return Ok(c);
        }
        let lock = self
            .state
            .lock()
            .unwrap()
            .dial_locks
            .entry(peer.to_string())
            .or_default()
            .clone();
        let _dialing = lock.lock().await;
        if let Some(c) = self.usable(peer, &pin, certs) {
            return Ok(c);
        }
        if addrs.is_empty() {
            return Err(LinkError::NoCandidates);
        }
        {
            let mut st = self.state.lock().unwrap();
            if st.conns.len() >= self.cfg.max_connections {
                return Err(LinkError::Refused {
                    code: codes::OVERLOADED,
                    message: "local connection limit".into(),
                });
            }
            self.emit(&mut st, peer, LinkState::Connecting);
        }
        match self.dial(peer, &addrs, pin, certs).await {
            Ok(conn) => Ok(conn),
            Err(e) => {
                let mut st = self.state.lock().unwrap();
                self.emit(
                    &mut st,
                    peer,
                    LinkState::Down {
                        reason: e.down_reason(),
                    },
                );
                Err(e)
            }
        }
    }

    async fn dial(
        self: &Arc<Self>,
        peer: &str,
        addrs: &[SocketAddr],
        pin: [u8; 32],
        certs: bool,
    ) -> Result<Arc<Conn>, LinkError> {
        let ordered = netinfo::order_candidates(addrs, &netinfo::local_interfaces());
        let trust = self.state.lock().unwrap().trust.clone();
        let presented = trust.as_ref().map(|t| t.own_cert().clone());
        let fallback = trust.filter(|_| certs).map(|trust| tls::Fallback {
            trust,
            device_id: peer.to_string(),
        });
        let (client, mismatch) =
            tls::client_config_with(&self.key, pin, presented.as_ref(), fallback)
                .map_err(|e| LinkError::Unreachable(e.to_string()))?;
        let mut client = quinn::ClientConfig::new(Arc::new(client));
        client.transport_config(self.transport.clone());

        let started = Instant::now();
        let (punched, relayed) = {
            let st = self.state.lock().unwrap();
            let recent = |(_, at): &&(Vec<SocketAddr>, Instant)| *at + PUNCH_MEMORY > started;
            (
                st.punches.get(peer).filter(recent).cloned(),
                st.relays.contains_key(peer),
            )
        };
        let mut attempts = tokio::task::JoinSet::new();
        for (i, addr) in ordered.iter().copied().enumerate() {
            let endpoint = self.endpoint.clone();
            let client = client.clone();
            let mut delay = self.cfg.dial_stagger * i as u32;
            // A punched address answers only once the peer's punch has
            // opened its NAT: a first packet sooner would be dropped, and
            // QUIC resends it only a second later.
            if let Some((_, at)) = punched.as_ref().filter(|(a, _)| a.contains(&addr)) {
                delay = delay.max((*at + PUNCH_SETTLE).saturating_duration_since(started));
            }
            attempts.spawn(async move {
                tokio::time::sleep(delay).await;
                let connecting = endpoint
                    .connect_with(client, addr, tls::SERVER_NAME)
                    .map_err(|e| (addr, e.to_string()))?;
                connecting.await.map_err(|e| (addr, e.to_string()))
            });
        }
        // Project 2 §7: the blind relay, once direct paths had their chance
        // and the session is registered.
        if relayed {
            let inner = Arc::downgrade(self);
            let endpoint = self.endpoint.clone();
            let client = client.clone();
            let peer = peer.to_string();
            let after = self.cfg.relay_after;
            attempts.spawn(async move {
                tokio::time::sleep(after).await;
                let addr = loop {
                    let Some(inner) = inner.upgrade() else {
                        return Err((SocketAddr::from(([0, 0, 0, 0], 0)), "shut down".into()));
                    };
                    let relay = inner
                        .state
                        .lock()
                        .unwrap()
                        .relays
                        .get(&peer)
                        .map(|r| r.synthetic);
                    match relay {
                        Some(Some(addr)) => break addr,
                        Some(None) => tokio::time::sleep(Duration::from_millis(100)).await,
                        None => {
                            return Err((SocketAddr::from(([0, 0, 0, 0], 0)), "no relay".into()))
                        }
                    }
                };
                let connecting = endpoint
                    .connect_with(client, addr, tls::SERVER_NAME)
                    .map_err(|e| (addr, e.to_string()))?;
                connecting.await.map_err(|e| (addr, e.to_string()))
            });
        }
        let deadline = tokio::time::sleep(self.cfg.dial_timeout);
        tokio::pin!(deadline);
        let mut last_error = String::from("no address answered");
        let mut failed: Vec<SocketAddr> = Vec::new();
        let conn = loop {
            tokio::select! {
                _ = &mut deadline => {
                    attempts.abort_all();
                    return Err(if mismatch.load(Ordering::SeqCst) { LinkError::PinMismatch } else { LinkError::Unreachable("dial timed out".into()) });
                }
                next = attempts.join_next() => match next {
                    Some(Ok(Ok(conn))) => break conn,
                    Some(Ok(Err((addr, e)))) => { failed.push(addr); last_error = e; }
                    Some(Err(_)) => {}
                    None => {
                        if mismatch.load(Ordering::SeqCst) {
                            return Err(LinkError::PinMismatch);
                        }
                        if !failed.is_empty() && failed.iter().all(|a| netinfo::local_network_denied(*a)) {
                            return Err(LinkError::OsDenied);
                        }
                        return Err(LinkError::Unreachable(last_error));
                    }
                }
            }
        };
        attempts.abort_all();
        let conn = self.adopt(conn, Some((peer, pin, certs)))?;
        self.install(&conn, peer);
        let medium = netinfo::medium_towards(
            traversal::canonical(conn.conn.remote_address()),
            &netinfo::local_interfaces(),
        );
        let mut st = self.state.lock().unwrap();
        self.emit(
            &mut st,
            peer,
            LinkState::Up {
                rtt: conn.conn.rtt(),
                medium,
            },
        );
        Ok(conn)
    }

    /// Track a new connection and serve the streams the peer opens on it.
    /// `dialed` is the peer we dialed, the pin we dialed it with and whether
    /// a certificate may stand in for that pin; None for a connection the
    /// peer dialed.
    fn adopt(
        self: &Arc<Self>,
        conn: quinn::Connection,
        dialed: Option<(&str, [u8; 32], bool)>,
    ) -> Result<Arc<Conn>, LinkError> {
        let dialed_by_us = dialed.is_some();
        let peer_spki = tls::peer_spki_sha256(&conn).ok_or(LinkError::PinMismatch)?;
        let (trust, offline) = {
            let st = self.state.lock().unwrap();
            (st.trust.clone(), st.offline)
        };
        // Verifier path 2 (B3): only with trust; a certificate that does not
        // verify simply leaves the connection on path 1.
        let cert = trust
            .as_ref()
            .and_then(|t| tls::peer_certificate(&conn).and_then(|der| t.verify_peer(&der).ok()));
        if let Some((peer, pin, certs)) = dialed {
            let certified = certs && cert.as_ref().is_some_and(|c| c.device_id == peer);
            if peer_spki != pin && !certified {
                conn.close(codes::varint(codes::NOT_ALLOWED), b"");
                return Err(LinkError::PinMismatch);
            }
        }
        if let Some(c) = &cert {
            let mut st = self.state.lock().unwrap();
            if st.revoked.contains(&c.serial) {
                drop(st);
                conn.close(
                    codes::varint(codes::REVOKED),
                    codes::name(codes::REVOKED).as_bytes(),
                );
                return Err(LinkError::Refused {
                    code: codes::REVOKED,
                    message: "revoked".into(),
                });
            }
            if !st.reported.contains(&c.cert_sha256)
                && st.seen.len() < SEEN_MAX
                && !st.seen.iter().any(|s| s.cert_sha256 == c.cert_sha256)
            {
                let seen_at_ms = trust.as_ref().map(|t| t.now_ms()).unwrap_or_default();
                st.seen.push(SeenCertificate {
                    serial: c.serial.clone(),
                    device_id: c.device_id.clone(),
                    cert_sha256: c.cert_sha256,
                    seen_at_ms,
                });
            }
        }
        let presented_until_ms = trust.as_ref().map(|t| t.own().not_after_ms);
        if offline && cert.is_none() {
            conn.close(
                codes::varint(codes::WITHDRAWN),
                codes::name(codes::WITHDRAWN).as_bytes(),
            );
            return Err(LinkError::Withdrawn);
        }
        let c = Arc::new(Conn {
            id: conn.stable_id(),
            conn,
            peer_spki,
            cert,
            presented_until_ms,
            dialed_by_us,
            device: Mutex::new(None),
            incoming: AtomicUsize::new(0),
            outgoing: AtomicUsize::new(0),
            last_activity: Mutex::new(Instant::now()),
            retiring: AtomicBool::new(false),
        });
        self.state.lock().unwrap().conns.insert(c.id, c.clone());
        tokio::spawn(serve_connection(Arc::downgrade(self), c.clone()));
        Ok(c)
    }

    /// Make `conn` the connection for `peer`, applying the duplicate rule
    /// (§5.1): when both devices dialed, the connection dialed by the lower
    /// device id is kept and the other closes with `duplicate` once its
    /// streams finish.
    fn install(self: &Arc<Self>, conn: &Arc<Conn>, peer: &str) {
        *conn.device.lock().unwrap() = Some(peer.to_string());
        let retire = {
            let mut st = self.state.lock().unwrap();
            let existing = st
                .by_device
                .get(peer)
                .and_then(|id| st.conns.get(id))
                .filter(|c| {
                    c.id != conn.id
                        && !c.retiring.load(Ordering::SeqCst)
                        && c.conn.close_reason().is_none()
                })
                .cloned();
            match existing {
                None => {
                    st.by_device.insert(peer.to_string(), conn.id);
                    None
                }
                Some(existing) if existing.peer_spki != conn.peer_spki => {
                    // Two keys claim one device id: keep the one the backend
                    // pinned, else the one already there. Not a duplicate.
                    let backend_pin = st.candidates.get(peer).and_then(|s| {
                        s.get(&CandidateSource::Backend)
                            .or_else(|| s.get(&CandidateSource::Project))
                            .or_else(|| s.get(&CandidateSource::Lease))
                            .map(|(_, p)| *p)
                    });
                    if backend_pin == Some(conn.peer_spki) {
                        st.by_device.insert(peer.to_string(), conn.id);
                    }
                    None
                }
                Some(existing) => {
                    let keep_ours = self.cfg.device_id.as_str() < peer;
                    let winner_is_new = if conn.dialed_by_us == existing.dialed_by_us {
                        true
                    } else {
                        conn.dialed_by_us == keep_ours
                    };
                    let (winner, loser) = if winner_is_new {
                        (conn.clone(), existing)
                    } else {
                        (existing, conn.clone())
                    };
                    st.by_device.insert(peer.to_string(), winner.id);
                    Some(loser)
                }
            }
        };
        if let Some(loser) = retire {
            loser.retiring.store(true, Ordering::SeqCst);
            tokio::spawn(async move {
                let until = Instant::now() + Duration::from_secs(30);
                while loser.busy() && Instant::now() < until {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                loser
                    .conn
                    .close(codes::varint(codes::DUPLICATE), b"duplicate");
            });
        }
    }

    fn allow_handshake(&self, ip: IpAddr) -> bool {
        let mut st = self.state.lock().unwrap();
        if st.shutting_down || st.conns.len() >= self.cfg.max_connections {
            return false;
        }
        let now = Instant::now();
        st.handshakes
            .retain(|_, (t, _)| now.duration_since(*t) < Duration::from_secs(1));
        let (_, count) = st.handshakes.entry(ip).or_insert((now, 0));
        *count += 1;
        *count <= self.cfg.handshakes_per_second
    }

    /// Authorise an incoming stream (§5.3, §6.5). Returns the handler, its
    /// limits and the matched entry, or the code to refuse with.
    fn authorise(
        &self,
        conn: &Conn,
        header: &StreamHeader,
    ) -> Result<Authorised, (u32, &'static str)> {
        let st = self.state.lock().unwrap();
        if st.shutting_down {
            return Err((codes::SHUTTING_DOWN, "shutting down"));
        }
        if st.suspended {
            return Err((codes::NOT_ALLOWED, "not serving"));
        }
        let Some(registered) = st.purposes.get(&header.purpose) else {
            return Err((codes::UNKNOWN_PURPOSE, "unknown purpose"));
        };
        if let Some(bound) = conn.device() {
            if bound != header.from_device_id {
                return Err((
                    codes::NOT_ALLOWED,
                    "device id differs from the connection's",
                ));
            }
        }
        match registered.auth {
            Auth::Entries => {
                let candidates =
                    st.allow
                        .matching(&conn.peer_spki, &header.from_device_id, &header.purpose);
                if candidates.is_empty() {
                    if !header.grant.is_empty() {
                        return self.authorise_grant(&st, conn, header, registered);
                    }
                    return Err((codes::NOT_ALLOWED, "no allow entry"));
                }
                let mut refusal = codes::SCOPE_REFUSED;
                for (id, entry) in candidates {
                    match registered.handler.check(Some(&entry), header) {
                        Ok(()) => {
                            return Ok((
                                registered.handler.clone(),
                                registered.limits,
                                Some((id, entry)),
                                None,
                            ))
                        }
                        Err(code) => refusal = code,
                    }
                }
                Err((refusal, "refused by the purpose"))
            }
            Auth::OrgProof => {
                let Some(key) = st.org_key.as_ref() else {
                    return Err((codes::NOT_ALLOWED, "no discovery key"));
                };
                let Some(exporter) = proof::exporter(&conn.conn) else {
                    return Err((codes::NOT_ALLOWED, "no exporter"));
                };
                if !proof::check(
                    key,
                    hour_now(),
                    &exporter,
                    &header.from_device_id,
                    &header.org_proof,
                ) {
                    return Err((codes::NOT_ALLOWED, "bad org proof"));
                }
                registered
                    .handler
                    .check(None, header)
                    .map(|()| (registered.handler.clone(), registered.limits, None, None))
                    .map_err(|code| (code, "refused by the purpose"))
            }
        }
    }

    /// A stream with no matching entry that carries a grant (B3): the
    /// opener must hold a valid, unrevoked CA certificate for the device id
    /// it claims, and the grant must be for it, us and this purpose now.
    fn authorise_grant(
        &self,
        st: &State,
        conn: &Conn,
        header: &StreamHeader,
        registered: &Registered,
    ) -> Result<Authorised, (u32, &'static str)> {
        let Some(trust) = st.trust.as_ref() else {
            return Err((codes::GRANT_INVALID, "no trust"));
        };
        let now = trust.now_ms();
        let Some(cert) = conn.cert.as_ref().filter(|_| conn.certified_at(now)) else {
            return Err((codes::GRANT_INVALID, "opener not certified"));
        };
        if st.revoked.contains(&cert.serial) {
            return Err((codes::REVOKED, "revoked"));
        }
        if cert.device_id != header.from_device_id {
            return Err((codes::NOT_ALLOWED, "device id differs from the certificate"));
        }
        let grant = grant::check(&header.grant, trust, &cert.device_id, &header.purpose)
            .map_err(|_| (codes::GRANT_INVALID, "grant invalid"))?;
        registered
            .handler
            .check_grant(&grant, header)
            .map(|()| {
                (
                    registered.handler.clone(),
                    registered.limits,
                    None,
                    Some(grant),
                )
            })
            .map_err(|code| (code, "refused by the purpose"))
    }

    fn reserve(&self, bytes: usize) -> Option<Reservation<'_>> {
        let mut current = self.memory.load(Ordering::SeqCst);
        loop {
            if current + bytes > self.cfg.receive_memory_cap {
                return None;
            }
            match self.memory.compare_exchange(
                current,
                current + bytes,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => {
                    return Some(Reservation {
                        memory: &self.memory,
                        bytes,
                    })
                }
                Err(now) => current = now,
            }
        }
    }
}

struct Reservation<'a> {
    memory: &'a AtomicUsize,
    bytes: usize,
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        self.memory.fetch_sub(self.bytes, Ordering::SeqCst);
    }
}

async fn accept_loop(inner: Weak<Inner>, endpoint: quinn::Endpoint) {
    while let Some(incoming) = endpoint.accept().await {
        let Some(inner) = inner.upgrade() else { return };
        if !inner.allow_handshake(traversal::canonical(incoming.remote_address()).ip()) {
            incoming.refuse();
            continue;
        }
        tokio::spawn(async move {
            let Ok(connecting) = incoming.accept() else {
                return;
            };
            let Ok(conn) = connecting.await else { return };
            let _ = inner.adopt(conn, None);
        });
    }
}

async fn serve_connection(inner: Weak<Inner>, conn: Arc<Conn>) {
    loop {
        let streams = conn.conn.accept_bi().await;
        let Some(strong) = inner.upgrade() else {
            return;
        };
        match streams {
            Ok((send, recv)) => {
                conn.touch();
                tokio::spawn(serve_stream(strong, conn.clone(), send, recv));
            }
            Err(e) => {
                let mut st = strong.state.lock().unwrap();
                st.conns.remove(&conn.id);
                let Some(peer) = conn.device() else { return };
                if st.by_device.get(&peer) != Some(&conn.id) {
                    return;
                }
                st.by_device.remove(&peer);
                let next = match &e {
                    quinn::ConnectionError::ApplicationClosed(c)
                        if c.error_code == codes::varint(codes::WITHDRAWN) =>
                    {
                        LinkState::Down {
                            reason: DownReason::Withdrawn,
                        }
                    }
                    quinn::ConnectionError::ApplicationClosed(c)
                        if c.error_code == codes::varint(codes::NOT_ALLOWED) =>
                    {
                        LinkState::Down {
                            reason: DownReason::NotAllowed,
                        }
                    }
                    quinn::ConnectionError::ApplicationClosed(_)
                    | quinn::ConnectionError::LocallyClosed => LinkState::Unknown,
                    quinn::ConnectionError::TimedOut => LinkState::Down {
                        reason: DownReason::Timeout,
                    },
                    _ => LinkState::Down {
                        reason: DownReason::Unreachable,
                    },
                };
                strong.emit(&mut st, &peer, next);
                return;
            }
        }
    }
}

async fn serve_stream(
    inner: Arc<Inner>,
    conn: Arc<Conn>,
    mut send: quinn::SendStream,
    mut recv: quinn::RecvStream,
) {
    let _hold = IncomingHold::new(&conn);
    let header: StreamHeader = match tokio::time::timeout(
        inner.cfg.accept_timeout,
        frame::read_msg(&mut recv, HEADER_MAX),
    )
    .await
    {
        Err(_) => {
            let _ = send.reset(codes::varint(codes::TIMEOUT));
            let _ = recv.stop(codes::varint(codes::TIMEOUT));
            return;
        }
        Ok(Err(e)) => {
            let _ = send.reset(codes::varint(e.code()));
            let _ = recv.stop(codes::varint(e.code()));
            return;
        }
        Ok(Ok(h)) => h,
    };
    let refuse = |mut send: quinn::SendStream,
                  mut recv: quinn::RecvStream,
                  code: u32,
                  why: &'static str| async move {
        let accept = StreamAccept {
            ok: false,
            error: code,
            message: why.to_string(),
        };
        let _ = frame::write_msg(&mut send, &accept).await;
        let _ = send.finish();
        let _ = recv.stop(codes::varint(code));
    };
    let (handler, limits, entry, grant) = match inner.authorise(&conn, &header) {
        Ok(found) => found,
        Err((code, why)) => {
            eprintln!(
                "[p2p] refused {} stream from {} (key {}): {}",
                header.purpose,
                header.from_device_id,
                &hex(&conn.peer_spki)[..16],
                codes::name(code)
            );
            refuse(send, recv, code, why).await;
            return;
        }
    };
    let reservation_bytes = limits
        .max_frame
        .min(inner.cfg.stream_receive_window as usize);
    let Some(_reservation) = inner.reserve(reservation_bytes) else {
        refuse(send, recv, codes::OVERLOADED, "receive memory cap").await;
        return;
    };
    if conn.device().is_none() {
        inner.install(&conn, &header.from_device_id);
        let medium = netinfo::medium_towards(
            traversal::canonical(conn.conn.remote_address()),
            &netinfo::local_interfaces(),
        );
        let mut st = inner.state.lock().unwrap();
        if st.by_device.get(&header.from_device_id) == Some(&conn.id) {
            inner.emit(
                &mut st,
                &header.from_device_id,
                LinkState::Up {
                    rtt: conn.conn.rtt(),
                    medium,
                },
            );
        }
    }
    let accept = StreamAccept {
        ok: true,
        error: codes::NONE,
        message: String::new(),
    };
    if frame::write_msg(&mut send, &accept).await.is_err() {
        return;
    }
    let stream_id = inner.next_id.fetch_add(1, Ordering::SeqCst);
    let (reset_tx, mut reset_rx) = watch::channel(None);
    inner.state.lock().unwrap().accepted.insert(
        stream_id,
        Accepted {
            entry_id: entry.as_ref().map(|(id, _)| *id),
            grant_exp: grant.as_ref().map(|g| g.exp),
            reset: reset_tx,
        },
    );
    let mut stream = PeerStream {
        peer_device_id: header.from_device_id.clone(),
        peer_spki_sha256: conn.peer_spki,
        purpose: header.purpose.clone(),
        context: header.context.clone(),
        entry: entry.map(|(_, e)| e),
        grant,
        peer_cert: conn.cert.clone(),
        send,
        recv,
        max_frame: limits.max_frame,
        connection_id: conn.id,
        remote: traversal::canonical(conn.conn.remote_address()),
    };
    let reset = {
        let serve = handler.serve(&mut stream);
        tokio::select! {
            _ = serve => None,
            r = reset_rx.wait_for(|r| r.is_some()) => r.ok().and_then(|v| *v),
        }
    };
    match reset {
        Some(code) => stream.reset(code),
        None => {
            let _ = stream.send.finish();
        }
    }
    inner.state.lock().unwrap().accepted.remove(&stream_id);
}

/// Close connections nothing holds once they have been idle (§5.1, §7.1).
async fn reaper(inner: Weak<Inner>) {
    loop {
        tokio::time::sleep(Duration::from_secs(5)).await;
        let Some(inner) = inner.upgrade() else { return };
        let idle: Vec<Arc<Conn>> = {
            let st = inner.state.lock().unwrap();
            st.conns
                .values()
                .filter(|c| {
                    // Only the side that dialed reaps (project 2 §7, N27): a
                    // requester holds its connection to a leased provider,
                    // which serves on grants and holds nothing itself. If the
                    // dialer goes, QUIC's idle timeout still closes it here.
                    let held = c.device().is_some_and(|d| st.holds(&d));
                    c.dialed_by_us
                        && !held
                        && !c.busy()
                        && c.last_activity.lock().unwrap().elapsed() >= inner.cfg.idle_timeout
                })
                .cloned()
                .collect()
        };
        for c in idle {
            c.conn.close(codes::varint(codes::NONE), b"idle");
        }
    }
}

/// Offline (revision 3.2): reset grant streams whose grant has expired and
/// close connections whose peer certificate has, on the corrected clock.
async fn b3_watch(inner: Weak<Inner>) {
    loop {
        tokio::time::sleep(Duration::from_millis(250)).await;
        let Some(inner) = inner.upgrade() else { return };
        let (resets, expired) = {
            let st = inner.state.lock().unwrap();
            let Some(trust) = st.trust.as_ref().filter(|_| st.offline) else {
                continue;
            };
            let now = trust.now_ms();
            let resets: Vec<watch::Sender<Option<u32>>> = st
                .accepted
                .values()
                .filter(|a| a.grant_exp.is_some_and(|exp| exp * 1000 <= now))
                .map(|a| a.reset.clone())
                .collect();
            let expired: Vec<Arc<Conn>> = st
                .conns
                .values()
                .filter(|c| !c.certified_at(now))
                .cloned()
                .collect();
            (resets, expired)
        };
        for reset in resets {
            let _ = reset.send(Some(codes::GRANT_INVALID));
        }
        for c in expired {
            c.conn.close(
                codes::varint(codes::WITHDRAWN),
                codes::name(codes::WITHDRAWN).as_bytes(),
            );
        }
    }
}

/// Dial and redial `peer` while the warm guard `id` lives.
async fn warm_loop(inner: Weak<Inner>, peer: DeviceId, id: u64) {
    let mut backoff = Duration::from_millis(500);
    loop {
        let Some(strong) = inner.upgrade() else {
            return;
        };
        let held = strong
            .state
            .lock()
            .unwrap()
            .warm
            .get(&peer)
            .is_some_and(|w| w.contains_key(&id));
        if !held {
            return;
        }
        match strong.connection(&peer, false).await {
            Ok(conn) => {
                backoff = Duration::from_millis(500);
                drop(strong);
                // Wake on close, or every second to notice the guard dropped.
                loop {
                    tokio::select! {
                        _ = conn.conn.closed() => break,
                        _ = tokio::time::sleep(Duration::from_secs(1)) => {}
                    }
                    let Some(strong) = inner.upgrade() else {
                        return;
                    };
                    let held = strong
                        .state
                        .lock()
                        .unwrap()
                        .warm
                        .get(&peer)
                        .is_some_and(|w| w.contains_key(&id));
                    if !held {
                        return;
                    }
                }
            }
            Err(_) => {
                drop(strong);
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(Duration::from_secs(30));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether `links`' one live connection to `peer` is one it dialed.
    fn dialed_by_us(links: &PeerLinks, peer: &str) -> Option<bool> {
        let st = links.inner.state.lock().unwrap();
        let id = st.by_device.get(peer)?;
        st.conns.get(id).map(|c| c.dialed_by_us)
    }

    #[tokio::test]
    async fn when_both_dial_the_lower_ids_connection_is_kept() {
        let start = |id: &str| {
            let mut cfg = Config::new(id);
            cfg.bind = "127.0.0.1:0".parse().unwrap();
            PeerLinks::start(cfg, Arc::new(DeviceKey::ephemeral())).unwrap()
        };
        let (a, b) = (start("dev-a"), start("dev-b"));
        for (from, to) in [(&a, &b), (&b, &a)] {
            to.on_stream(
                crate::echo::PURPOSE,
                PurposeLimits::default(),
                crate::echo::Echo,
            );
            from.add_candidates(
                to.device_id(),
                CandidateSource::Backend,
                vec![to.local_addr().unwrap()],
                to.spki_sha256(),
            );
            std::mem::forget(to.allow_peer(AllowEntry {
                peer_spki_sha256: from.spki_sha256(),
                peer_device_id: from.device_id().into(),
                purpose: crate::echo::PURPOSE.into(),
                context_match: vec![],
                holder: "test".into(),
            }));
        }
        let (sa, sb) = tokio::join!(
            a.open_stream("dev-b", crate::echo::PURPOSE, vec![]),
            b.open_stream("dev-a", crate::echo::PURPOSE, vec![])
        );
        drop((sa.unwrap(), sb.unwrap()));
        for _ in 0..100 {
            if a.connections() == 1 && b.connections() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!((a.connections(), b.connections()), (1, 1));
        assert_eq!(
            dialed_by_us(&a, "dev-b"),
            Some(true),
            "dev-a dialed the survivor"
        );
        assert_eq!(dialed_by_us(&b, "dev-a"), Some(false));
    }

    #[test]
    fn link_errors_name_their_down_reasons() {
        let cases = [
            (LinkError::NoCandidates, "no_candidates"),
            (LinkError::Unreachable("x".into()), "unreachable"),
            (LinkError::OsDenied, "os_denied"),
            (LinkError::PinMismatch, "pin_mismatch"),
            (
                LinkError::Refused {
                    code: codes::SCOPE_REFUSED,
                    message: String::new(),
                },
                "not_allowed",
            ),
            (LinkError::Withdrawn, "withdrawn"),
            (LinkError::NoLocalKey, "unreachable"),
            (LinkError::TimedOut, "timeout"),
            (LinkError::ShuttingDown, "unreachable"),
        ];
        for (err, reason) in cases {
            assert_eq!(err.down_reason().as_str(), reason, "{err:?}");
        }
        assert_eq!(
            LinkError::Refused {
                code: codes::OVERLOADED,
                message: "busy".into()
            }
            .to_string(),
            "refused: overloaded (busy)"
        );
    }

    #[test]
    fn defaults_follow_the_spec_limits() {
        let cfg = Config::new("dev-a");
        assert_eq!(cfg.max_connections, 16);
        assert_eq!(cfg.max_streams_per_connection, 64);
        assert_eq!(cfg.handshakes_per_second, 10);
        assert_eq!(cfg.receive_memory_cap, 256 << 20);
        assert_eq!(cfg.idle_timeout, Duration::from_secs(30));
        assert_eq!(cfg.keep_alive, Duration::from_secs(10));
        assert_eq!(cfg.accept_timeout, Duration::from_secs(2));
        assert_eq!(cfg.dial_stagger, Duration::from_millis(250));

        // quinn has no getters: read what the transport was given.
        let t = format!("{:?}", transport_config(&cfg));
        for want in [
            "max_concurrent_bidi_streams: 64,",
            "max_concurrent_uni_streams: 0,",
            "stream_receive_window: 33554432,",
            "receive_window: 67108864,",
            "send_window: 67108864,",
            "max_idle_timeout: Some(30000)",
            "keep_alive_interval: Some(10s)",
        ] {
            assert!(t.contains(want), "{want} not in {t}");
        }
    }

    #[tokio::test]
    async fn os_denied_follows_the_link_states() {
        let links =
            PeerLinks::start(Config::new("dev-a"), Arc::new(DeviceKey::ephemeral())).unwrap();
        assert!(!links.os_denied());
        let set = |peer: &str, state: LinkState| {
            let mut st = links.inner.state.lock().unwrap();
            links.inner.emit(&mut st, peer, state);
        };
        set(
            "dev-b",
            LinkState::Down {
                reason: DownReason::Unreachable,
            },
        );
        assert!(!links.os_denied());
        set(
            "dev-c",
            LinkState::Down {
                reason: DownReason::OsDenied,
            },
        );
        assert!(links.os_denied());
        set("dev-c", LinkState::Connecting);
        assert!(!links.os_denied());
        links.shutdown().await;
    }
}
