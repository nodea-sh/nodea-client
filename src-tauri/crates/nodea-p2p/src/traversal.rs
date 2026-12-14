//! P2P project 2 §7 (P2.7): beyond the LAN, on the link's own UDP socket.
//!
//! [`TraversalSocket`] wraps the QUIC endpoint's socket so that:
//!
//! - a STUN Binding Request (RFC 8489) can leave from the QUIC port and its
//!   answer is taken out before quinn sees it: the reflexive address it
//!   names is the one a peer behind another NAT must dial;
//! - a blind relay session gives the peer a *synthetic* address in
//!   240.0.0.0/4 (reserved, never routed). quinn dials it like any other;
//!   packets to it go to the relay in a DATA frame, over UDP or TCP, and the
//!   relay's DATA frames come back to quinn as if from it. TLS stays end to
//!   end between the devices: the relay never sees content.
//!
//! The frames are the backend's (`nodea/backend/services/traversal.py`):
//! `0xD7 0x01 token` REGISTER, `0xD7 0x02 sid` REGISTERED, `0xD7 0x03 sid
//! data` DATA; on TCP each is prefixed with its length (2 bytes, big endian).
//! A hole punch is `0xD7 0x04` and 16 random bytes, sent to a peer's
//! reflexive address to open this side's NAT; the peer drops it. None of
//! these can be a QUIC v1 packet: a long header's second byte is the
//! version's first, 0x00.

use std::collections::HashMap;
use std::fmt;
use std::io::{self, IoSliceMut};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use quinn::udp::{RecvMeta, Transmit};
use quinn::{AsyncUdpSocket, UdpPoller};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::{mpsc, oneshot};

pub const MAGIC_COOKIE: u32 = 0x2112_A442;
const STUN_HEADER: usize = 20;
const BINDING_REQUEST: u16 = 0x0001;
const BINDING_SUCCESS: u16 = 0x0101;
const XOR_MAPPED_ADDRESS: u16 = 0x0020;

pub const RELAY_MARK: u8 = 0xD7;
pub const REGISTER: u8 = 0x01;
pub const REGISTERED: u8 = 0x02;
pub const DATA: u8 = 0x03;
pub const PUNCH: u8 = 0x04;
pub const SESSION_ID_BYTES: usize = 16;
const DATA_HEADER: usize = 2 + SESSION_ID_BYTES;

/// How often a registration is renewed: the relay forgets one idle for 60 s,
/// and NAT mappings for UDP often last 30 s.
pub const RELAY_KEEPALIVE: Duration = Duration::from_secs(15);
const REGISTER_TIMEOUT: Duration = Duration::from_secs(3);

pub type SessionId = [u8; SESSION_ID_BYTES];

/// `addr` with an IPv4-mapped IPv6 address (as a dual-stack socket reports
/// an IPv4 peer) written as the IPv4 address it is.
pub fn canonical(addr: SocketAddr) -> SocketAddr {
    match addr.ip() {
        IpAddr::V6(v6) => v6
            .to_ipv4_mapped()
            .map_or(addr, |v4| SocketAddr::new(IpAddr::V4(v4), addr.port())),
        IpAddr::V4(_) => addr,
    }
}

/// Whether `addr` is a relay session's synthetic address.
pub fn is_synthetic(addr: &SocketAddr) -> bool {
    match addr.ip() {
        IpAddr::V4(ip) => ip.octets()[0] >= 240 && ip != Ipv4Addr::BROADCAST,
        IpAddr::V6(ip) => ip
            .to_ipv4_mapped()
            .is_some_and(|v4| v4.octets()[0] >= 240 && v4 != Ipv4Addr::BROADCAST),
    }
}

/// A STUN Binding Request with `transaction`.
pub fn binding_request(transaction: &[u8; 12]) -> Vec<u8> {
    let mut out = Vec::with_capacity(STUN_HEADER);
    out.extend_from_slice(&BINDING_REQUEST.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&MAGIC_COOKIE.to_be_bytes());
    out.extend_from_slice(transaction);
    out
}

fn is_stun(data: &[u8]) -> bool {
    data.len() >= STUN_HEADER
        && data[0] & 0xC0 == 0
        && u32::from_be_bytes([data[4], data[5], data[6], data[7]]) == MAGIC_COOKIE
}

/// The transaction and XOR-MAPPED-ADDRESS of a Binding Success.
pub fn parse_binding_success(data: &[u8]) -> Option<([u8; 12], SocketAddr)> {
    if !is_stun(data) || u16::from_be_bytes([data[0], data[1]]) != BINDING_SUCCESS {
        return None;
    }
    let length = u16::from_be_bytes([data[2], data[3]]) as usize;
    let transaction: [u8; 12] = data[8..20].try_into().ok()?;
    let end = (STUN_HEADER + length).min(data.len());
    let mut at = STUN_HEADER;
    while at + 4 <= end {
        let kind = u16::from_be_bytes([data[at], data[at + 1]]);
        let size = u16::from_be_bytes([data[at + 2], data[at + 3]]) as usize;
        let value = data.get(at + 4..at + 4 + size)?;
        if kind == XOR_MAPPED_ADDRESS && size >= 8 {
            let port = u16::from_be_bytes([value[2], value[3]]) ^ (MAGIC_COOKIE >> 16) as u16;
            let cookie = MAGIC_COOKIE.to_be_bytes();
            let ip = match value[1] {
                0x01 => {
                    let mut o = [0u8; 4];
                    for i in 0..4 {
                        o[i] = value[4 + i] ^ cookie[i];
                    }
                    IpAddr::from(o)
                }
                0x02 if size >= 20 => {
                    let mut key = [0u8; 16];
                    key[..4].copy_from_slice(&cookie);
                    key[4..].copy_from_slice(&transaction);
                    let mut o = [0u8; 16];
                    for i in 0..16 {
                        o[i] = value[4 + i] ^ key[i];
                    }
                    IpAddr::from(o)
                }
                _ => return None,
            };
            return Some((transaction, SocketAddr::new(ip, port)));
        }
        at += 4 + size + (4 - size % 4) % 4;
    }
    None
}

/// How a relay session's packets leave this node.
#[derive(Clone)]
enum Via {
    Udp(SocketAddr),
    Tcp(mpsc::UnboundedSender<Vec<u8>>),
}

struct Relay {
    session_id: SessionId,
    via: Via,
    /// The REGISTER frame with the latest token, sent every keep-alive.
    register: Vec<u8>,
}

#[derive(Default)]
struct Relays {
    by_synthetic: HashMap<SocketAddr, Relay>,
    by_session: HashMap<SessionId, SocketAddr>,
    next: u32,
}

struct Shared {
    stun: Mutex<HashMap<[u8; 12], oneshot::Sender<SocketAddr>>>,
    registered: Mutex<HashMap<SessionId, oneshot::Sender<()>>>,
    relays: Mutex<Relays>,
    /// Datagrams from TCP relays, already unwrapped: (payload, synthetic source).
    injected_tx: mpsc::UnboundedSender<(Vec<u8>, SocketAddr)>,
    injected_rx: Mutex<mpsc::UnboundedReceiver<(Vec<u8>, SocketAddr)>>,
}

/// The link's UDP socket with STUN and the blind relay on it (see the module docs).
#[derive(Clone)]
pub struct TraversalSocket {
    inner: Arc<dyn AsyncUdpSocket>,
    /// The socket is IPv6 (dual-stack): IPv4 addresses go on the wire
    /// IPv4-mapped, as quinn writes them on such a socket.
    dual: bool,
    shared: Arc<Shared>,
}

impl fmt::Debug for TraversalSocket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TraversalSocket").finish_non_exhaustive()
    }
}

impl TraversalSocket {
    pub fn new(inner: Arc<dyn AsyncUdpSocket>) -> Self {
        let (injected_tx, injected_rx) = mpsc::unbounded_channel();
        let dual = inner.local_addr().is_ok_and(|a| a.is_ipv6());
        Self {
            inner,
            dual,
            shared: Arc::new(Shared {
                stun: Mutex::default(),
                registered: Mutex::default(),
                relays: Mutex::default(),
                injected_tx,
                injected_rx: Mutex::new(injected_rx),
            }),
        }
    }

    /// `addr` as this socket writes it: IPv4-mapped on a dual-stack socket.
    fn on_wire(&self, addr: SocketAddr) -> SocketAddr {
        match addr {
            SocketAddr::V4(v4) if self.dual => {
                SocketAddr::new(IpAddr::V6(v4.ip().to_ipv6_mapped()), v4.port())
            }
            other => other,
        }
    }

    /// Send one datagram outside quinn (STUN, relay registrations).
    async fn send_raw(&self, to: SocketAddr, contents: &[u8]) -> io::Result<()> {
        let transmit = Transmit {
            destination: self.on_wire(to),
            ecn: None,
            contents,
            segment_size: None,
            src_ip: None,
        };
        for _ in 0..50 {
            match self.inner.try_send(&transmit) {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    tokio::time::sleep(Duration::from_millis(2)).await
                }
                other => return other,
            }
        }
        Err(io::ErrorKind::WouldBlock.into())
    }

    /// This socket's address as `reflector` sees it: the reflexive candidate
    /// a peer behind another NAT dials. Retransmits at 250, 500, 1000 ms.
    pub async fn reflexive_address(&self, reflector: SocketAddr) -> io::Result<SocketAddr> {
        let transaction: [u8; 12] = rand::random();
        let (tx, mut rx) = oneshot::channel();
        self.shared.stun.lock().unwrap().insert(transaction, tx);
        let request = binding_request(&transaction);
        let mut wait = Duration::from_millis(250);
        let result = loop {
            self.send_raw(reflector, &request).await?;
            match tokio::time::timeout(wait, &mut rx).await {
                Ok(Ok(addr)) => break Ok(addr),
                Ok(Err(_)) => break Err(io::Error::other("stun closed")),
                Err(_) if wait < Duration::from_secs(1) => wait *= 2,
                Err(_) => break Err(io::ErrorKind::TimedOut.into()),
            }
        };
        self.shared.stun.lock().unwrap().remove(&transaction);
        result
    }

    /// One hole punch to `to` (see the module docs).
    pub async fn punch(&self, to: SocketAddr) -> io::Result<()> {
        let mut frame = vec![RELAY_MARK, PUNCH];
        frame.extend_from_slice(&rand::random::<[u8; SESSION_ID_BYTES]>());
        self.send_raw(to, &frame).await
    }

    fn synthetic_for(&self, session_id: SessionId, via: Via, register: Vec<u8>) -> SocketAddr {
        let mut relays = self.shared.relays.lock().unwrap();
        if let Some(old) = relays.by_session.remove(&session_id) {
            relays.by_synthetic.remove(&old);
        }
        relays.next = relays.next.wrapping_add(1);
        let n = relays.next;
        let ip = Ipv4Addr::new(240, (n >> 16) as u8, (n >> 8) as u8, n as u8);
        let addr = SocketAddr::new(IpAddr::V4(ip), 443);
        relays.by_synthetic.insert(
            addr,
            Relay {
                session_id,
                via,
                register,
            },
        );
        relays.by_session.insert(session_id, addr);
        drop(relays);
        let me = self.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(RELAY_KEEPALIVE).await;
                if !me.send_register(&session_id, addr).await {
                    return;
                }
            }
        });
        addr
    }

    /// Send the session's REGISTER frame again; false once it is gone (or
    /// was replaced, so `synthetic` is no longer its address).
    async fn send_register(&self, session_id: &SessionId, synthetic: SocketAddr) -> bool {
        let found = {
            let relays = self.shared.relays.lock().unwrap();
            relays
                .by_synthetic
                .get(&synthetic)
                .filter(|r| r.session_id == *session_id)
                .map(|r| (r.via.clone(), r.register.clone()))
        };
        match found {
            Some((Via::Udp(relay), frame)) => {
                let _ = self.send_raw(relay, &frame).await;
                true
            }
            Some((Via::Tcp(tx), frame)) => tx.send(frame).is_ok(),
            None => false,
        }
    }

    /// A new token for a session this socket is in (nodea renews them
    /// before they expire): registered again at once, on the same synthetic
    /// address, so connections through the relay carry on. False if the
    /// session is not this socket's.
    pub async fn renew_relay(&self, session_id: &SessionId, token: &[u8]) -> bool {
        let synthetic = {
            let mut relays = self.shared.relays.lock().unwrap();
            let Some(addr) = relays.by_session.get(session_id).copied() else {
                return false;
            };
            if let Some(r) = relays.by_synthetic.get_mut(&addr) {
                r.register = Self::register_frame(token);
            }
            addr
        };
        self.send_register(session_id, synthetic).await
    }

    fn register_frame(token: &[u8]) -> Vec<u8> {
        let mut frame = vec![RELAY_MARK, REGISTER];
        frame.extend_from_slice(token);
        frame
    }

    /// Join a relay session over UDP. Returns the peer's synthetic address
    /// once the relay confirms; registrations are renewed every
    /// `RELAY_KEEPALIVE` until [`remove_relay`](Self::remove_relay).
    pub async fn relay_udp(
        &self,
        session_id: SessionId,
        token: &[u8],
        relay: SocketAddr,
    ) -> io::Result<SocketAddr> {
        let frame = Self::register_frame(token);
        let (tx, rx) = oneshot::channel();
        self.shared
            .registered
            .lock()
            .unwrap()
            .insert(session_id, tx);
        let mut confirmed = Box::pin(rx);
        let mut answered = false;
        for _ in 0..3 {
            self.send_raw(relay, &frame).await?;
            if tokio::time::timeout(REGISTER_TIMEOUT / 3, &mut confirmed)
                .await
                .is_ok_and(|r| r.is_ok())
            {
                answered = true;
                break;
            }
        }
        self.shared.registered.lock().unwrap().remove(&session_id);
        if !answered {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "the relay did not answer over UDP",
            ));
        }
        Ok(self.synthetic_for(session_id, Via::Udp(relay), frame))
    }

    /// Join a relay session over TCP (UDP blocked). The connection carries
    /// the session until it closes or the session is removed.
    pub async fn relay_tcp(
        &self,
        session_id: SessionId,
        token: &[u8],
        relay: SocketAddr,
    ) -> io::Result<SocketAddr> {
        let stream = tokio::time::timeout(REGISTER_TIMEOUT, tokio::net::TcpStream::connect(relay))
            .await
            .map_err(|_| io::Error::from(io::ErrorKind::TimedOut))??;
        stream.set_nodelay(true)?;
        let (mut reader, mut writer) = stream.into_split();
        let frame = Self::register_frame(token);
        write_tcp_frame(&mut writer, &frame).await?;
        let answer = tokio::time::timeout(REGISTER_TIMEOUT, read_tcp_frame(&mut reader))
            .await
            .map_err(|_| io::Error::from(io::ErrorKind::TimedOut))??;
        if answer.len() != 2 + SESSION_ID_BYTES
            || answer[..2] != [RELAY_MARK, REGISTERED]
            || answer[2..] != session_id
        {
            return Err(io::Error::other("the relay refused the session"));
        }
        let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
        let synthetic = self.synthetic_for(session_id, Via::Tcp(tx), frame);
        tokio::spawn(async move {
            while let Some(frame) = rx.recv().await {
                if write_tcp_frame(&mut writer, &frame).await.is_err() {
                    return;
                }
            }
        });
        let injected = self.shared.injected_tx.clone();
        tokio::spawn(async move {
            while let Ok(frame) = read_tcp_frame(&mut reader).await {
                if frame.len() > DATA_HEADER
                    && frame[..2] == [RELAY_MARK, DATA]
                    && frame[2..DATA_HEADER] == session_id
                    && injected
                        .send((frame[DATA_HEADER..].to_vec(), synthetic))
                        .is_err()
                {
                    return;
                }
            }
        });
        Ok(synthetic)
    }

    /// Leave a relay session: its synthetic address stops working.
    pub fn remove_relay(&self, session_id: &SessionId) {
        let mut relays = self.shared.relays.lock().unwrap();
        if let Some(addr) = relays.by_session.remove(session_id) {
            relays.by_synthetic.remove(&addr);
        }
    }

    /// Relay sessions this socket is in.
    pub fn relay_sessions(&self) -> usize {
        self.shared.relays.lock().unwrap().by_session.len()
    }

    /// Takes a datagram from the wire out of quinn's way when it is ours:
    /// a STUN answer or a relay control frame (consumed, returns None), or a
    /// relay DATA frame (returns its payload's start and the synthetic
    /// source). Anything else is quinn's: Some((0, addr)).
    fn classify(&self, data: &[u8], from: SocketAddr) -> Option<(usize, SocketAddr)> {
        if is_stun(data) {
            if let Some((transaction, mapped)) = parse_binding_success(data) {
                if let Some(tx) = self.shared.stun.lock().unwrap().remove(&transaction) {
                    let _ = tx.send(mapped);
                }
            }
            return None;
        }
        if data.len() >= DATA_HEADER && data[0] == RELAY_MARK {
            let session_id: SessionId = data[2..DATA_HEADER].try_into().ok()?;
            match data[1] {
                PUNCH => return None,
                REGISTERED => {
                    if let Some(tx) = self.shared.registered.lock().unwrap().remove(&session_id) {
                        let _ = tx.send(());
                    }
                    return None;
                }
                DATA => {
                    let relays = self.shared.relays.lock().unwrap();
                    let synthetic = *relays.by_session.get(&session_id)?;
                    // Only from the relay this session uses (T16 on our side).
                    return match relays.by_synthetic.get(&synthetic).map(|r| &r.via) {
                        Some(Via::Udp(relay)) if canonical(*relay) == canonical(from) => {
                            Some((DATA_HEADER, self.on_wire(synthetic)))
                        }
                        _ => None,
                    };
                }
                _ => return Some((0, from)),
            }
        }
        Some((0, from))
    }
}

async fn write_tcp_frame(w: &mut tokio::net::tcp::OwnedWriteHalf, frame: &[u8]) -> io::Result<()> {
    let len = u16::try_from(frame.len()).map_err(|_| io::Error::other("frame too large"))?;
    let mut out = Vec::with_capacity(2 + frame.len());
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(frame);
    w.write_all(&out).await
}

async fn read_tcp_frame(r: &mut tokio::net::tcp::OwnedReadHalf) -> io::Result<Vec<u8>> {
    let mut len = [0u8; 2];
    r.read_exact(&mut len).await?;
    let mut frame = vec![0u8; u16::from_be_bytes(len) as usize];
    r.read_exact(&mut frame).await?;
    Ok(frame)
}

impl AsyncUdpSocket for TraversalSocket {
    fn create_io_poller(self: Arc<Self>) -> Pin<Box<dyn UdpPoller>> {
        self.inner.clone().create_io_poller()
    }

    fn try_send(&self, transmit: &Transmit) -> io::Result<()> {
        if !is_synthetic(&transmit.destination) {
            return self.inner.try_send(transmit);
        }
        let (session_id, via) = {
            let relays = self.shared.relays.lock().unwrap();
            match relays.by_synthetic.get(&canonical(transmit.destination)) {
                Some(r) => (r.session_id, r.via.clone()),
                // A session we left: the packet goes nowhere, as on a dead path.
                None => return Ok(()),
            }
        };
        let segment = transmit
            .segment_size
            .unwrap_or(transmit.contents.len())
            .max(1);
        for chunk in transmit.contents.chunks(segment) {
            let mut frame = Vec::with_capacity(DATA_HEADER + chunk.len());
            frame.extend_from_slice(&[RELAY_MARK, DATA]);
            frame.extend_from_slice(&session_id);
            frame.extend_from_slice(chunk);
            match &via {
                Via::Udp(relay) => self.inner.try_send(&Transmit {
                    destination: self.on_wire(*relay),
                    ecn: None,
                    contents: &frame,
                    segment_size: None,
                    src_ip: None,
                })?,
                Via::Tcp(tx) => {
                    let _ = tx.send(frame);
                }
            }
        }
        Ok(())
    }

    fn poll_recv(
        &self,
        cx: &mut Context,
        bufs: &mut [IoSliceMut<'_>],
        meta: &mut [RecvMeta],
    ) -> Poll<io::Result<usize>> {
        if let Ok(mut rx) = self.shared.injected_rx.try_lock() {
            if let Poll::Ready(Some((payload, from))) = rx.poll_recv(cx) {
                let n = payload.len().min(bufs[0].len());
                bufs[0][..n].copy_from_slice(&payload[..n]);
                meta[0] = RecvMeta {
                    addr: self.on_wire(from),
                    len: n,
                    stride: n,
                    ecn: None,
                    dst_ip: None,
                };
                return Poll::Ready(Ok(1));
            }
        }
        loop {
            let n = match self.inner.poll_recv(cx, bufs, meta) {
                Poll::Ready(Ok(n)) => n,
                other => return other,
            };
            let mut kept = 0;
            for i in 0..n {
                let m = meta[i];
                let Some((skip, from)) = self.classify(&bufs[i][..m.len], m.addr) else {
                    continue;
                };
                // Unwrap relay DATA segment by segment (GRO may have joined
                // several of the relay's datagrams in one buffer).
                let (len, stride) = if skip == 0 {
                    (m.len, m.stride)
                } else {
                    let stride = m.stride.max(1);
                    let mut out = 0;
                    let mut at = 0;
                    while at < m.len {
                        let end = (at + stride).min(m.len);
                        if end - at > skip {
                            bufs[i].copy_within(at + skip..end, out);
                            out += end - at - skip;
                        }
                        at = end;
                    }
                    (out, stride.saturating_sub(skip).max(1))
                };
                if kept != i {
                    let (head, tail) = bufs.split_at_mut(i);
                    head[kept][..len].copy_from_slice(&tail[0][..len]);
                }
                meta[kept] = RecvMeta {
                    addr: from,
                    len,
                    stride,
                    ecn: m.ecn,
                    dst_ip: m.dst_ip,
                };
                kept += 1;
            }
            if kept > 0 {
                return Poll::Ready(Ok(kept));
            }
        }
    }

    fn local_addr(&self) -> io::Result<SocketAddr> {
        self.inner.local_addr()
    }

    fn max_transmit_segments(&self) -> usize {
        self.inner.max_transmit_segments()
    }

    fn max_receive_segments(&self) -> usize {
        self.inner.max_receive_segments()
    }

    fn may_fragment(&self) -> bool {
        self.inner.may_fragment()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_addresses_are_class_e_only() {
        assert!(is_synthetic(&"240.0.0.1:443".parse().unwrap()));
        assert!(is_synthetic(&"[::ffff:240.0.0.9]:443".parse().unwrap()));
        assert!(!is_synthetic(&"10.0.0.1:443".parse().unwrap()));
        assert!(!is_synthetic(&"100.64.0.1:443".parse().unwrap()));
        assert!(!is_synthetic(&"255.255.255.255:443".parse().unwrap()));
    }

    /// The backend's golden answer (services/traversal.py binding_response
    /// for 203.0.113.7:40123, transaction b"t" * 12).
    #[test]
    fn a_binding_success_names_the_mapped_address() {
        let mut reply = vec![0x01, 0x01, 0x00, 0x0C, 0x21, 0x12, 0xA4, 0x42];
        reply.extend_from_slice(&[b't'; 12]);
        let port = 40123u16 ^ 0x2112;
        let ip = [203 ^ 0x21, 0x12, 113 ^ 0xA4, 7 ^ 0x42]; // 0 ^ 0x12
        reply.extend_from_slice(&[0x00, 0x20, 0x00, 0x08, 0x00, 0x01]);
        reply.extend_from_slice(&port.to_be_bytes());
        reply.extend_from_slice(&ip);
        assert_eq!(
            parse_binding_success(&reply),
            Some(([b't'; 12], "203.0.113.7:40123".parse().unwrap()))
        );
        assert_eq!(parse_binding_success(&binding_request(&[1; 12])), None);
    }
}
