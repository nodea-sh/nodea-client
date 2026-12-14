//! NAT-PMP port mapping (P2P project 2 §7, N26) against a fake router on
//! loopback: the mapping it grants, and nothing when it refuses or is silent.

use nodea_p2p::portmap::{map_udp, Mapping};
use nodea_p2p::testing::{test_natpmp_router as router, NatPmpRouter as Router};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::time::{Duration, Instant};

const PUBLIC: Ipv4Addr = Ipv4Addr::new(198, 51, 100, 7);

#[tokio::test]
async fn a_router_that_grants_a_mapping_gives_its_public_address_and_port() {
    let at = router(Router::Grants {
        public: PUBLIC,
        public_port: 61000,
    })
    .await;
    let mapping = map_udp(at, 47000, Duration::from_secs(120)).await;
    assert_eq!(
        mapping,
        Some(Mapping {
            public: SocketAddrV4::new(PUBLIC, 61000),
            lifetime: Duration::from_secs(120),
        })
    );
}

#[tokio::test]
async fn a_refused_mapping_is_none() {
    let at = router(Router::Refuses { public: PUBLIC }).await;
    assert_eq!(map_udp(at, 47000, Duration::from_secs(120)).await, None);
}

#[tokio::test]
async fn a_router_without_nat_pmp_is_none_within_a_second() {
    let at = router(Router::Silent).await;
    let started = Instant::now();
    assert_eq!(map_udp(at, 47000, Duration::from_secs(120)).await, None);
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn nothing_listening_is_none() {
    let closed = {
        let s = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        s.local_addr().unwrap()
    };
    assert_eq!(map_udp(closed, 47000, Duration::from_secs(120)).await, None);
}

#[tokio::test]
async fn an_ipv6_server_is_not_nat_pmp() {
    let v6: SocketAddr = "[::1]:5351".parse().unwrap();
    assert_eq!(map_udp(v6, 47000, Duration::from_secs(120)).await, None);
}
