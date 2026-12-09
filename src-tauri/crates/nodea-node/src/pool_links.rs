//! The pool link manager (P2P project 1 §4.2): applies the backend's
//! `PoolLinks` to the link, and knows each outgoing hop's state.
//!
//! For each pool this member is in it holds, while the pool lasts:
//! - its outgoing hop: the peer's addresses and pin (`CandidateSource::Project`)
//!   and a warm connection to it;
//! - its incoming hops: an allow entry for `pool_stage/1` from the peer, scoped
//!   to this pool and this member's position.
//!
//! A new list for a pool replaces the old one; an empty list withdraws it.
//! Dropping the guards is what withdraws entries and releases connections.

use crate::proto::{pool_hop, LinkState as LinkStateMsg, PoolHop, PoolLinkStatus, PoolLinks};
use nodea_p2p::{AllowEntry, AllowGuard, CandidateSource, LinkState, PeerLinks, WarmGuard};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The purpose stage traffic travels on (§4.4).
pub const POOL_STAGE: &str = "pool_stage/1";

/// A stage frame write waits at most this long unless `PoolLinks` says
/// otherwise (§4.5, POOL_DIRECT_WRITE_TIMEOUT_MS).
pub const DEFAULT_WRITE_TIMEOUT: Duration = Duration::from_millis(5000);

/// What an incoming hop's allow entry is scoped to: the pool and the
/// receiving member's position.
pub fn context_match(pool_id: &str, position: u32) -> Vec<u8> {
    format!("{pool_id}\0{position}").into_bytes()
}

struct Outgoing {
    peer: String,
    to_position: u32,
    _warm: WarmGuard,
    /// The last (state, reason) reported, so each change is sent once.
    reported: Option<(i32, Option<String>)>,
}

struct Incoming {
    peer: String,
    spki_sha256: [u8; 32],
    context: Vec<u8>,
    _entry: AllowGuard,
}

#[derive(Default)]
struct Pool {
    outgoing: Option<Outgoing>,
    incoming: Vec<Incoming>,
    write_timeout: Option<Duration>,
}

/// One incoming hop, as `incoming` lists it: peer, its key, purpose, context.
pub type IncomingHop = (String, [u8; 32], String, Vec<u8>);

#[derive(Clone, Default)]
pub struct PoolLinkTable {
    pools: Arc<Mutex<HashMap<String, Pool>>>,
}

impl PoolLinkTable {
    /// Apply one `PoolLinks`. Returns the status of the outgoing hop if the
    /// link already knows it.
    pub fn apply(&self, links: &PeerLinks, msg: PoolLinks) -> Option<PoolLinkStatus> {
        let holder = format!("pool:{}", msg.pool_id);
        let mut next = Pool {
            write_timeout: (msg.write_timeout_ms > 0)
                .then(|| Duration::from_millis(msg.write_timeout_ms as u64)),
            ..Pool::default()
        };
        for hop in &msg.hops {
            let Ok(pin) = <[u8; 32]>::try_from(hop.peer_spki_sha256.as_slice()) else {
                eprintln!(
                    "[pool-links] pool {}: a hop to {} without a valid key, skipped",
                    msg.pool_id, hop.peer_device_id
                );
                continue;
            };
            if hop.direction == pool_hop::Direction::Outgoing as i32 {
                links.add_candidates(
                    &hop.peer_device_id,
                    CandidateSource::Project,
                    addrs(hop),
                    pin,
                );
                next.outgoing = Some(Outgoing {
                    peer: hop.peer_device_id.clone(),
                    to_position: hop.to_position,
                    _warm: links.keep_warm(&hop.peer_device_id, &holder),
                    reported: None,
                });
            } else {
                let context = context_match(&msg.pool_id, hop.to_position);
                next.incoming.push(Incoming {
                    peer: hop.peer_device_id.clone(),
                    spki_sha256: pin,
                    context: context.clone(),
                    _entry: links.allow_peer(AllowEntry {
                        peer_spki_sha256: pin,
                        peer_device_id: hop.peer_device_id.clone(),
                        purpose: POOL_STAGE.into(),
                        context_match: context,
                        holder: holder.clone(),
                    }),
                });
            }
        }
        let mut pools = self.pools.lock().unwrap();
        // The new guards exist before the old ones drop, so a re-sent list
        // never lets the connection go.
        let old = if msg.hops.is_empty() {
            pools.remove(&msg.pool_id)
        } else {
            let old = pools.remove(&msg.pool_id);
            if let (Some(o), Some(n)) = (
                old.as_ref().and_then(|p| p.outgoing.as_ref()),
                next.outgoing.as_mut(),
            ) {
                if o.peer == n.peer && o.to_position == n.to_position {
                    n.reported = o.reported.clone();
                }
            }
            pools.insert(msg.pool_id.clone(), next);
            old
        };
        let status = pools
            .get_mut(&msg.pool_id)
            .and_then(|p| p.outgoing.as_mut())
            .and_then(|o| {
                let state = links.link_state(&o.peer);
                report(&msg.pool_id, o, &state)
            });
        let peers_in_use: Vec<String> = pools.values().flat_map(peers_of).collect();
        drop(pools);
        if let Some(old) = old {
            let released: Vec<String> = peers_of(&old)
                .filter(|p| !peers_in_use.contains(p))
                .collect();
            drop(old);
            for peer in released {
                links.add_candidates(&peer, CandidateSource::Project, vec![], [0; 32]);
                links.release_if_unheld(&peer);
            }
        }
        status
    }

    /// The link to `peer` changed: the status of every outgoing hop to it
    /// whose reported state this changes.
    pub fn on_link_state(&self, peer: &str, state: &LinkState) -> Vec<PoolLinkStatus> {
        let mut pools = self.pools.lock().unwrap();
        pools
            .iter_mut()
            .filter_map(|(pool_id, p)| {
                let o = p.outgoing.as_mut().filter(|o| o.peer == peer)?;
                report(pool_id, o, state)
            })
            .collect()
    }

    /// The peer and position this member sends to in `pool_id`.
    pub fn outgoing(&self, pool_id: &str) -> Option<(String, u32)> {
        let pools = self.pools.lock().unwrap();
        let o = pools.get(pool_id)?.outgoing.as_ref()?;
        Some((o.peer.clone(), o.to_position))
    }

    /// How long a stage frame write may wait in `pool_id`.
    pub fn write_timeout(&self, pool_id: &str) -> Duration {
        let pools = self.pools.lock().unwrap();
        pools
            .get(pool_id)
            .and_then(|p| p.write_timeout)
            .unwrap_or(DEFAULT_WRITE_TIMEOUT)
    }

    /// Who may open `pool_stage/1` to this member in `pool_id`.
    pub fn incoming(&self, pool_id: &str) -> Vec<IncomingHop> {
        let pools = self.pools.lock().unwrap();
        pools
            .get(pool_id)
            .map(|p| {
                p.incoming
                    .iter()
                    .map(|i| {
                        (
                            i.peer.clone(),
                            i.spki_sha256,
                            POOL_STAGE.to_string(),
                            i.context.clone(),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The next member refused this member's stage stream in `pool_id`
    /// (`reason` is the refusal code's name): the hop is down, and the
    /// backend re-sends the hop when it hears why (§4.7).
    pub fn refused(&self, pool_id: &str, reason: &str) -> Option<PoolLinkStatus> {
        let mut pools = self.pools.lock().unwrap();
        let o = pools.get_mut(pool_id)?.outgoing.as_mut()?;
        let code = LinkStateMsg::Down as i32;
        o.reported = Some((code, Some(reason.to_string())));
        Some(PoolLinkStatus {
            pool_id: pool_id.to_string(),
            to_position: o.to_position,
            state: code,
            down_reason: Some(reason.to_string()),
            rtt_p50_us: 0,
        })
    }

    /// A request on `pool_id`'s outgoing hop failed and the backend marked it
    /// down: report the link's state again on the next check.
    pub fn forget_reported(&self, pool_id: &str) {
        if let Some(o) = self
            .pools
            .lock()
            .unwrap()
            .get_mut(pool_id)
            .and_then(|p| p.outgoing.as_mut())
        {
            o.reported = None;
        }
    }

    /// Every outgoing hop's peer, to re-check their state.
    pub fn outgoing_peers(&self) -> Vec<String> {
        let pools = self.pools.lock().unwrap();
        let mut peers: Vec<String> = pools
            .values()
            .filter_map(|p| p.outgoing.as_ref().map(|o| o.peer.clone()))
            .collect();
        peers.sort();
        peers.dedup();
        peers
    }

    /// Drop every pool (P2P turned off, backend gone too long).
    pub fn clear(&self) {
        self.pools.lock().unwrap().clear();
    }
}

fn peers_of(pool: &Pool) -> impl Iterator<Item = String> + '_ {
    pool.outgoing
        .iter()
        .map(|o| o.peer.clone())
        .chain(pool.incoming.iter().map(|i| i.peer.clone()))
}

/// A `PoolLinkStatus` when `state` changes what was last reported; nothing
/// while the link is still unknown or connecting.
fn report(pool_id: &str, o: &mut Outgoing, state: &LinkState) -> Option<PoolLinkStatus> {
    let (code, reason, rtt) = match state {
        LinkState::Up { rtt, .. } => (LinkStateMsg::Up as i32, None, rtt.as_micros() as u32),
        LinkState::Down { reason } => (
            LinkStateMsg::Down as i32,
            Some(reason.as_str().to_string()),
            0,
        ),
        LinkState::Unknown | LinkState::Connecting => return None,
    };
    if o.reported.as_ref() == Some(&(code, reason.clone())) {
        return None;
    }
    o.reported = Some((code, reason.clone()));
    Some(PoolLinkStatus {
        pool_id: pool_id.to_string(),
        to_position: o.to_position,
        state: code,
        down_reason: reason,
        rtt_p50_us: rtt,
    })
}

fn addrs(hop: &PoolHop) -> Vec<SocketAddr> {
    hop.candidates
        .iter()
        .filter_map(|c| {
            let ip = c.ip.parse().ok()?;
            let port = u16::try_from(c.port).ok()?;
            Some(SocketAddr::new(ip, port))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_context_names_the_pool_and_the_receiving_position() {
        assert_eq!(context_match("pool-1", 0), b"pool-1\x000".to_vec());
        assert_ne!(context_match("pool-1", 0), context_match("pool-1", 1));
        assert_ne!(context_match("pool-1", 1), context_match("pool-11", 1));
    }

    #[test]
    fn bad_candidates_are_skipped() {
        let hop = PoolHop {
            candidates: vec![
                crate::proto::Candidate {
                    ip: "10.0.0.2".into(),
                    port: 4433,
                    ..Default::default()
                },
                crate::proto::Candidate {
                    ip: "not an ip".into(),
                    port: 4433,
                    ..Default::default()
                },
                crate::proto::Candidate {
                    ip: "10.0.0.3".into(),
                    port: 70000,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        assert_eq!(addrs(&hop), vec!["10.0.0.2:4433".parse().unwrap()]);
    }
}
