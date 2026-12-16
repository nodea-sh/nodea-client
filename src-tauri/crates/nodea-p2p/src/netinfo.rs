//! What the device knows about its own network: the addresses it advertises
//! (§6.1), the medium a link uses (§7.1), the order candidates are dialed in
//! (§5.4), and whether the OS refused local network access (§5.7).

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Medium {
    Ethernet,
    Wifi,
    Thunderbolt,
    /// Project 2 §7: through a blind relay session.
    Relay,
    Other,
}

impl Medium {
    pub fn as_str(self) -> &'static str {
        match self {
            Medium::Ethernet => "ethernet",
            Medium::Wifi => "wifi",
            Medium::Thunderbolt => "thunderbolt",
            Medium::Relay => "relay",
            Medium::Other => "other",
        }
    }

    fn wired(self) -> bool {
        matches!(self, Medium::Ethernet | Medium::Thunderbolt)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalInterface {
    pub name: String,
    pub ip: IpAddr,
    pub prefix_len: u8,
    pub medium: Medium,
}

/// The device's usable interfaces: up, not loopback, not link-local.
pub fn local_interfaces() -> Vec<LocalInterface> {
    let Ok(ifaces) = if_addrs::get_if_addrs() else {
        return Vec::new();
    };
    ifaces
        .into_iter()
        .filter(|i| i.is_oper_up() && !i.is_loopback() && !i.is_link_local())
        .map(|i| {
            let prefix_len = match &i.addr {
                if_addrs::IfAddr::V4(a) => a.prefixlen,
                if_addrs::IfAddr::V6(a) => a.prefixlen,
            };
            LocalInterface {
                medium: classify(&i.name),
                ip: i.ip(),
                name: i.name,
                prefix_len,
            }
        })
        .collect()
}

/// Addresses for `PeerAdvert` (§6.1): private IPv4 and IPv6 that is neither
/// link-local nor loopback.
pub fn advertised(ifaces: &[LocalInterface]) -> Vec<(IpAddr, u8)> {
    let mut out: Vec<(IpAddr, u8)> = ifaces
        .iter()
        .filter(|i| match i.ip {
            IpAddr::V4(v4) => v4.is_private() || is_cgnat(v4),
            IpAddr::V6(v6) => !v6.is_loopback() && !is_v6_link_local(v6) && !v6.is_multicast(),
        })
        .map(|i| (i.ip, i.prefix_len))
        .collect();
    out.sort();
    out.dedup();
    out
}

fn is_cgnat(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    o[0] == 100 && (64..128).contains(&o[1])
}

fn is_v6_link_local(v6: Ipv6Addr) -> bool {
    (v6.segments()[0] & 0xffc0) == 0xfe80
}

pub fn in_subnet(ip: IpAddr, net: IpAddr, prefix_len: u8) -> bool {
    match (ip, net) {
        (IpAddr::V4(a), IpAddr::V4(b)) => {
            let bits = prefix_len.min(32) as u32;
            let mask = if bits == 0 {
                0
            } else {
                u32::MAX << (32 - bits)
            };
            (u32::from(a) & mask) == (u32::from(b) & mask)
        }
        (IpAddr::V6(a), IpAddr::V6(b)) => {
            let bits = prefix_len.min(128) as u32;
            let mask = if bits == 0 {
                0
            } else {
                u128::MAX << (128 - bits)
            };
            (u128::from(a) & mask) == (u128::from(b) & mask)
        }
        _ => false,
    }
}

/// Dial order (§5.4): addresses in a subnet of a local wired interface, then
/// other private IPv4, then IPv6, then anything else.
pub fn order_candidates(addrs: &[SocketAddr], ifaces: &[LocalInterface]) -> Vec<SocketAddr> {
    let rank = |a: &SocketAddr| -> u8 {
        let ip = a.ip();
        if ifaces
            .iter()
            .any(|i| i.medium.wired() && in_subnet(ip, i.ip, i.prefix_len))
        {
            0
        } else {
            match ip {
                IpAddr::V4(v4) if v4.is_private() => 1,
                IpAddr::V6(_) => 2,
                _ => 3,
            }
        }
    };
    let mut out = addrs.to_vec();
    out.sort_by_key(rank);
    out.dedup();
    out
}

/// The local address the OS would use to reach `remote` (no packet is sent).
pub fn local_ip_towards(remote: SocketAddr) -> Option<IpAddr> {
    let bind: SocketAddr = match remote {
        SocketAddr::V4(_) => (Ipv4Addr::UNSPECIFIED, 0).into(),
        SocketAddr::V6(_) => (Ipv6Addr::UNSPECIFIED, 0).into(),
    };
    let socket = UdpSocket::bind(bind).ok()?;
    socket.connect(remote).ok()?;
    Some(socket.local_addr().ok()?.ip())
}

/// The medium of the interface a link to `remote` leaves through.
pub fn medium_towards(remote: SocketAddr, ifaces: &[LocalInterface]) -> Medium {
    if crate::traversal::is_synthetic(&remote) {
        return Medium::Relay;
    }
    local_ip_towards(remote)
        .and_then(|ip| ifaces.iter().find(|i| i.ip == ip))
        .map(|i| i.medium)
        .unwrap_or(Medium::Other)
}

/// macOS Local Network privacy (§5.7): with access denied, a datagram to a
/// private address fails at once with EHOSTUNREACH. Checked only after a
/// dial failed, to name the reason `os_denied`. One byte to the peer's QUIC
/// port, which QUIC discards.
pub fn local_network_denied(remote: SocketAddr) -> bool {
    #[cfg(target_os = "macos")]
    {
        let private = match remote.ip() {
            IpAddr::V4(v4) => v4.is_private() || v4.is_link_local(),
            IpAddr::V6(v6) => (v6.segments()[0] & 0xfe00) == 0xfc00 || is_v6_link_local(v6),
        };
        if !private {
            return false;
        }
        let bind: SocketAddr = match remote {
            SocketAddr::V4(_) => (Ipv4Addr::UNSPECIFIED, 0).into(),
            SocketAddr::V6(_) => (Ipv6Addr::UNSPECIFIED, 0).into(),
        };
        let Ok(socket) = UdpSocket::bind(bind) else {
            return false;
        };
        if socket.connect(remote).is_err() {
            return false;
        }
        denied_by(socket.send(&[0]).err().and_then(|e| e.raw_os_error()))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = remote;
        false
    }
}

/// What a send to a private address failing with `errno` means on macOS:
/// EHOSTUNREACH is the Local Network permission's refusal.
#[cfg(target_os = "macos")]
fn denied_by(errno: Option<i32>) -> bool {
    const EHOSTUNREACH: i32 = 65;
    errno == Some(EHOSTUNREACH)
}

/// Windows network profile for `PeerAdvert` (§5.7): public | private | domain.
pub fn network_profile() -> Option<String> {
    #[cfg(windows)]
    {
        let out = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "(Get-NetConnectionProfile | Select-Object -First 1).NetworkCategory",
            ])
            .output()
            .ok()?;
        profile_name(&String::from_utf8_lossy(&out.stdout))
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// `Get-NetConnectionProfile`'s `NetworkCategory` as `PeerAdvert` names it.
#[cfg_attr(not(windows), allow(dead_code))]
fn profile_name(category: &str) -> Option<String> {
    match category.trim().to_lowercase().as_str() {
        "public" => Some("public".into()),
        "private" => Some("private".into()),
        "domainauthenticated" => Some("domain".into()),
        _ => None,
    }
}

#[cfg(target_os = "linux")]
fn classify(name: &str) -> Medium {
    let sys = std::path::Path::new("/sys/class/net").join(name);
    if name.starts_with("thunderbolt") {
        Medium::Thunderbolt
    } else if sys.join("wireless").exists() || sys.join("phy80211").exists() {
        Medium::Wifi
    } else if sys.join("device").exists() {
        Medium::Ethernet
    } else {
        Medium::Other
    }
}

#[cfg(target_os = "macos")]
fn classify(name: &str) -> Medium {
    use std::collections::HashMap;
    use std::sync::OnceLock;
    // `networksetup -listallhardwareports` names each device's port:
    // "Wi-Fi", "Thunderbolt Bridge", "Ethernet", "USB 10/100/1000 LAN"...
    static PORTS: OnceLock<HashMap<String, String>> = OnceLock::new();
    let ports = PORTS.get_or_init(|| {
        let mut map = HashMap::new();
        let Ok(out) = std::process::Command::new("networksetup")
            .arg("-listallhardwareports")
            .output()
        else {
            return map;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        let mut port = None;
        for line in text.lines() {
            if let Some(p) = line.strip_prefix("Hardware Port: ") {
                port = Some(p.to_string());
            } else if let Some(d) = line.strip_prefix("Device: ") {
                if let Some(p) = port.take() {
                    map.insert(d.trim().to_string(), p);
                }
            }
        }
        map
    });
    classify_port(ports.get(name).map(String::as_str).unwrap_or(""))
}

#[cfg(any(target_os = "macos", test))]
fn classify_port(port: &str) -> Medium {
    let p = port.to_lowercase();
    if p.contains("wi-fi") || p.contains("airport") {
        Medium::Wifi
    } else if p.contains("thunderbolt") {
        Medium::Thunderbolt
    } else if p.contains("ethernet") || p.contains("lan") {
        Medium::Ethernet
    } else {
        Medium::Other
    }
}

/// Windows interface names are the adapters' friendly names ("Wi-Fi",
/// "Ethernet 2"); virtual adapters ("vEthernet (WSL)") are other.
#[cfg(any(windows, test))]
fn classify_friendly_name(name: &str) -> Medium {
    let n = name.to_lowercase();
    if n.starts_with("wi-fi") || n.starts_with("wlan") || n.contains("wireless") {
        Medium::Wifi
    } else if n.starts_with("ethernet") {
        Medium::Ethernet
    } else {
        Medium::Other
    }
}

#[cfg(windows)]
fn classify(name: &str) -> Medium {
    classify_friendly_name(name)
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn classify(_name: &str) -> Medium {
    Medium::Other
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_profiles_are_named_for_the_advert() {
        assert_eq!(profile_name("Private\r\n").as_deref(), Some("private"));
        assert_eq!(profile_name("Public").as_deref(), Some("public"));
        assert_eq!(
            profile_name("DomainAuthenticated").as_deref(),
            Some("domain")
        );
        assert_eq!(profile_name(""), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn only_ehostunreach_means_the_os_denied_local_network_access() {
        assert!(denied_by(Some(65)));
        assert!(!denied_by(Some(61)), "ECONNREFUSED is a peer, not the OS");
        assert!(!denied_by(None));
    }

    #[test]
    fn public_and_loopback_addresses_are_never_os_denied() {
        assert!(!local_network_denied("8.8.8.8:51000".parse().unwrap()));
        assert!(!local_network_denied("127.0.0.1:51000".parse().unwrap()));
    }

    fn iface(ip: &str, prefix_len: u8, medium: Medium) -> LocalInterface {
        LocalInterface {
            name: "x".into(),
            ip: ip.parse().unwrap(),
            prefix_len,
            medium,
        }
    }

    fn sa(s: &str) -> SocketAddr {
        s.parse().unwrap()
    }

    #[test]
    fn dial_order_puts_wired_subnets_first_then_private_v4_then_v6() {
        let ifaces = [
            iface("10.0.0.5", 24, Medium::Ethernet),
            iface("192.168.1.5", 24, Medium::Wifi),
        ];
        let ordered = order_candidates(
            &[
                sa("[fd00::2]:5000"),
                sa("203.0.113.9:5000"),
                sa("192.168.1.9:5000"),
                sa("10.0.0.9:5000"),
            ],
            &ifaces,
        );
        assert_eq!(
            ordered,
            vec![
                sa("10.0.0.9:5000"),
                sa("192.168.1.9:5000"),
                sa("[fd00::2]:5000"),
                sa("203.0.113.9:5000"),
            ]
        );
    }

    #[test]
    fn subnets() {
        let a: IpAddr = "192.168.10.21".parse().unwrap();
        assert!(in_subnet(a, "192.168.10.34".parse().unwrap(), 24));
        assert!(!in_subnet(a, "192.168.11.34".parse().unwrap(), 24));
        assert!(in_subnet(a, "10.0.0.1".parse().unwrap(), 0));
        let b: IpAddr = "2001:db8:1:2::5".parse().unwrap();
        assert!(in_subnet(b, "2001:db8:1:2::9".parse().unwrap(), 64));
        assert!(!in_subnet(b, "2001:db8:1:3::9".parse().unwrap(), 64));
        assert!(!in_subnet(a, b, 0));
    }

    #[test]
    fn advertised_addresses_are_private_and_not_link_local() {
        let ifaces = [
            iface("192.168.1.5", 24, Medium::Wifi),
            iface("203.0.113.5", 24, Medium::Ethernet),
            iface("fd00::5", 64, Medium::Ethernet),
            iface("fe80::5", 64, Medium::Ethernet),
        ];
        let got: Vec<String> = advertised(&ifaces)
            .into_iter()
            .map(|(ip, p)| format!("{ip}/{p}"))
            .collect();
        assert_eq!(got, vec!["192.168.1.5/24", "fd00::5/64"]);
    }

    #[test]
    fn medium_names() {
        assert_eq!(classify_port("Wi-Fi"), Medium::Wifi);
        assert_eq!(classify_port("Thunderbolt Bridge"), Medium::Thunderbolt);
        assert_eq!(classify_port("USB 10/100/1000 LAN"), Medium::Ethernet);
        assert_eq!(classify_port("Ethernet"), Medium::Ethernet);
        assert_eq!(classify_port("iPhone USB"), Medium::Other);
        assert_eq!(classify_friendly_name("Wi-Fi 2"), Medium::Wifi);
        assert_eq!(classify_friendly_name("Ethernet 3"), Medium::Ethernet);
        assert_eq!(classify_friendly_name("vEthernet (WSL)"), Medium::Other);
    }

    #[test]
    fn local_ip_towards_loopback_is_loopback() {
        assert_eq!(
            local_ip_towards(sa("127.0.0.1:9")),
            Some("127.0.0.1".parse().unwrap())
        );
    }
}
