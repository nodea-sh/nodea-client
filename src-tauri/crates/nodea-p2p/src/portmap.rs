//! Port mapping (P2P project 2 §7, N26): ask the router to open the link's
//! UDP port with NAT-PMP (RFC 6886), so a peer can reach this device even
//! when its NAT defeats a hole punch (a symmetric NAT). Only NAT-PMP is
//! spoken; PCP and UPnP IGD are not.

use natpmp::{new_natpmp_async_with, NatpmpAsync, Protocol, Response};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4};
use std::time::Duration;
use tokio::net::UdpSocket;

/// Where a router listens for NAT-PMP.
pub const NATPMP_PORT: u16 = 5351;
/// How long to wait for each answer: a router on the LAN answers within
/// milliseconds, and one without NAT-PMP never does.
const WAIT: Duration = Duration::from_millis(750);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mapping {
    /// The router's public address and the port it forwards to ours.
    pub public: SocketAddrV4,
    pub lifetime: Duration,
}

/// The NAT-PMP server of the IPv4 default gateway, if there is one.
pub fn default_server() -> Option<SocketAddr> {
    natpmp::get_default_gateway()
        .ok()
        .map(|gateway| SocketAddr::new(gateway.into(), NATPMP_PORT))
}

/// Ask the NAT-PMP server at `server` to forward a public UDP port to our
/// `port` for `lifetime`. None when nothing answers, or it refuses.
pub async fn map_udp(server: SocketAddr, port: u16, lifetime: Duration) -> Option<Mapping> {
    let IpAddr::V4(gateway) = server.ip() else {
        return None;
    };
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).await.ok()?;
    socket.connect(server).await.ok()?;
    let mut client = new_natpmp_async_with(socket, gateway);
    client.send_public_address_request().await.ok()?;
    let Response::Gateway(g) = answer(&client).await? else {
        return None;
    };
    let public = *g.public_address();
    let seconds = lifetime.as_secs().min(u32::MAX as u64) as u32;
    client
        .send_port_mapping_request(Protocol::UDP, port, port, seconds)
        .await
        .ok()?;
    match answer(&client).await? {
        Response::UDP(m) if m.private_port() == port && m.public_port() != 0 => Some(Mapping {
            public: SocketAddrV4::new(public, m.public_port()),
            lifetime: *m.lifetime(),
        }),
        _ => None,
    }
}

async fn answer(client: &NatpmpAsync<UdpSocket>) -> Option<Response> {
    tokio::time::timeout(WAIT, client.read_response_or_retry())
        .await
        .ok()?
        .ok()
}
