//! mDNS announce and browse (§6.4): `_nodea._udp`, a random instance name and
//! a sealed TXT record per announcement, renewed every hour, on address
//! change and on key rotation. What a listener opens becomes a probe-only
//! candidate (§6.6 rule 1); what it cannot open is ignored and not kept.

use crate::links::{CandidateSource, PeerLinks};
use crate::netinfo;
use crate::seal::{self, hour_now, Announcement, DiscoveryKey};
use mdns_sd::{ServiceDaemon, ServiceEvent, ServiceInfo};
use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const SERVICE: &str = "_nodea._udp.local.";

/// What this device announces. Tests may announce someone else's identity or
/// a key that is not theirs (`nodea-node --p2p-test` only).
#[derive(Clone, Debug)]
pub struct Identity {
    pub device_id: String,
    pub spki_sha256: [u8; 32],
}

struct State {
    key: Option<DiscoveryKey>,
    announced: Option<String>,
    announced_hour: u64,
    announced_addrs: Vec<(IpAddr, u8)>,
    /// mDNS fullname -> device id, to forget candidates when they leave.
    heard: HashMap<String, String>,
}

#[derive(Clone)]
pub struct Mdns {
    daemon: ServiceDaemon,
    links: PeerLinks,
    identity: Identity,
    port: u16,
    state: Arc<Mutex<State>>,
}

impl Mdns {
    pub fn start(links: PeerLinks, identity: Identity) -> Result<Self, mdns_sd::Error> {
        let daemon = ServiceDaemon::new()?;
        let port = links.local_addr().map(|a| a.port()).unwrap_or(0);
        let mdns = Self {
            daemon,
            links,
            identity,
            port,
            state: Arc::new(Mutex::new(State {
                key: None,
                announced: None,
                announced_hour: 0,
                announced_addrs: Vec::new(),
                heard: HashMap::new(),
            })),
        };
        let receiver = mdns.daemon.browse(SERVICE)?;
        let browser = mdns.clone();
        tokio::spawn(async move {
            while let Ok(event) = receiver.recv_async().await {
                browser.heard(event);
            }
        });
        let renewer = mdns.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(5)).await;
                renewer.renew_if_due();
            }
        });
        Ok(mdns)
    }

    /// A new org discovery key (§6.4): re-announce at once; None stops
    /// announcing and forgets every mDNS candidate.
    pub fn set_key(&self, key: Option<DiscoveryKey>) {
        let changed = {
            let mut st = self.state.lock().unwrap();
            let changed = st.key != key;
            st.key = key.clone();
            if key.is_none() {
                for device in st.heard.values() {
                    self.links
                        .add_candidates(device, CandidateSource::Mdns, Vec::new(), [0; 32]);
                }
                st.heard.clear();
            }
            changed
        };
        if changed {
            self.announce();
        }
    }

    pub fn stop(&self) {
        self.set_key(None);
        let _ = self.daemon.shutdown();
    }

    fn renew_if_due(&self) {
        let addrs = netinfo::advertised(&netinfo::local_interfaces());
        let due = {
            let st = self.state.lock().unwrap();
            st.key.is_some() && (st.announced_hour != hour_now() || st.announced_addrs != addrs)
        };
        if due {
            self.announce();
        }
    }

    fn announce(&self) {
        let mut st = self.state.lock().unwrap();
        if let Some(old) = st.announced.take() {
            let _ = self.daemon.unregister(&old);
        }
        let Some(key) = st.key.clone() else { return };
        let hour = hour_now();
        let addrs = netinfo::advertised(&netinfo::local_interfaces());
        let ips: Vec<IpAddr> = addrs.iter().map(|(ip, _)| *ip).collect();
        let ann = seal::seal(
            &key,
            hour,
            &self.identity.device_id,
            &self.identity.spki_sha256,
        );
        let instance = seal::random_instance_name();
        let host = format!("{}.local.", seal::random_instance_name());
        let txt = ann.to_txt();
        let props: Vec<(&str, &str)> = txt.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        match ServiceInfo::new(SERVICE, &instance, &host, &ips[..], self.port, &props[..]) {
            Ok(info) => {
                let fullname = info.get_fullname().to_string();
                if self.daemon.register(info).is_ok() {
                    st.announced = Some(fullname);
                }
            }
            Err(e) => eprintln!("[p2p] mDNS announce failed: {e}"),
        }
        st.announced_hour = hour;
        st.announced_addrs = addrs;
    }

    fn heard(&self, event: ServiceEvent) {
        match event {
            ServiceEvent::ServiceResolved(info) => {
                let Some(key) = self.state.lock().unwrap().key.clone() else {
                    return;
                };
                let Some(ann) = Announcement::from_txt(|k| info.get_property_val_str(k)) else {
                    return;
                };
                let Some((device_id, spki)) = seal::open(&key, hour_now(), &ann) else {
                    return; // a stranger or another org: keep nothing
                };
                if device_id == self.identity.device_id || device_id == self.links.device_id() {
                    return;
                }
                let addrs: Vec<SocketAddr> = info
                    .get_addresses()
                    .iter()
                    .map(|ip| SocketAddr::new(ip.to_ip_addr(), info.get_port()))
                    .filter(|a| !a.ip().is_loopback())
                    .collect();
                self.links
                    .add_candidates(&device_id, CandidateSource::Mdns, addrs, spki);
                self.state
                    .lock()
                    .unwrap()
                    .heard
                    .insert(info.get_fullname().to_string(), device_id);
            }
            ServiceEvent::ServiceRemoved(_, fullname) => {
                if let Some(device) = self.state.lock().unwrap().heard.remove(&fullname) {
                    self.links
                        .add_candidates(&device, CandidateSource::Mdns, Vec::new(), [0; 32]);
                }
            }
            _ => {}
        }
    }
}
