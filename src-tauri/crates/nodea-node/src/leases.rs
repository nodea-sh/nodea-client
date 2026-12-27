//! The requester's route leases (P2P project 2 §4.1): the lease nodea gave
//! this device for each model, and the models it still uses. Pure state; the
//! runtime (p2p.rs) applies the backend's messages and sends `LeaseRequest`
//! and `LeaseInterest`.

use crate::proto::{LeaseTarget, LeaseWithdraw, PoolPlacement, PoolRole, RouteLease};
use std::collections::{BTreeSet, HashMap};
use std::net::SocketAddr;
use std::time::{Duration, Instant};

/// How long the first request for a model waits for its lease (§4.1).
pub const FIRST_WAIT: Duration = Duration::from_secs(1);
/// A model with no request for this long drops out of `LeaseInterest` (Q9).
pub const QUIET: Duration = Duration::from_secs(15 * 60);
/// The longest lease nodea issues (`OrgPolicy.max_lease_s`); a later expiry
/// is clamped to it.
pub const MAX_LEASE: Duration = Duration::from_secs(600);

/// What serves the model: one device, or a pool (§4.3) - its tail, which
/// streams the answer, with the head beside it. Each with what it takes to
/// reach it.
#[derive(Clone, Debug)]
pub struct Unit {
    pub device_id: String,
    pub spki_sha256: [u8; 32],
    pub addrs: Vec<SocketAddr>,
    pub grant: Vec<u8>,
    /// Set for a pool's tail (and on its head).
    pub placement: Option<PoolPlacement>,
    /// A pool's head, which takes the same request and streams no text.
    pub head: Option<Box<Unit>>,
}

#[derive(Clone, Debug)]
pub struct Lease {
    pub lease_id: String,
    pub model_ref: String,
    /// Ranked, primary first.
    pub units: Vec<Unit>,
    pub expires_at: Instant,
    /// The model's kind, "chat" or "embedding"; empty from an older backend.
    pub model_kind: String,
    /// An embedding model's allowed `dimensions`; empty: its full size only.
    pub matryoshka_dims: Vec<u32>,
}

/// A request the requester refuses itself, as the public API would (400).
#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    pub message: String,
    pub param: &'static str,
    pub code: &'static str,
}

impl Lease {
    /// The lease in `msg`, expiring `remaining` from `now`. A unit is one
    /// device, or a pool's head and tail (§4.3); anything else is skipped.
    pub fn from_msg(
        msg: RouteLease,
        remaining: Duration,
        now: Instant,
        addrs: impl Fn(&[crate::proto::Candidate]) -> Vec<SocketAddr>,
    ) -> Self {
        let target = |t: LeaseTarget| -> Option<Unit> {
            let unit = Unit {
                spki_sha256: t.spki_sha256.as_slice().try_into().ok()?,
                addrs: addrs(&t.candidates),
                device_id: t.device_id,
                grant: t.grant,
                placement: t.placement,
                head: None,
            };
            (!unit.device_id.is_empty() && !unit.grant.is_empty()).then_some(unit)
        };
        let role = |u: &Unit| crate::protocol::pool_role(&u.placement);
        let units = msg
            .units
            .into_iter()
            .filter_map(|u| {
                let mut targets: Vec<Unit> =
                    u.targets.into_iter().map(target).collect::<Option<_>>()?;
                match targets.len() {
                    1 if targets[0].placement.is_none() => targets.pop(),
                    2 => {
                        let tail = targets
                            .iter()
                            .position(|t| role(t) == Some(PoolRole::Tail))?;
                        let mut tail = targets.remove(tail);
                        let head = targets.pop()?;
                        (role(&head) == Some(PoolRole::Head)).then(|| {
                            tail.head = Some(Box::new(head));
                            tail
                        })
                    }
                    _ => None,
                }
            })
            .collect();
        Self {
            lease_id: msg.lease_id,
            model_ref: msg.model_ref,
            units,
            expires_at: now + remaining.min(MAX_LEASE),
            model_kind: msg.model_kind,
            matryoshka_dims: msg.matryoshka_dims,
        }
    }

    /// The refusal of a chat request on this lease: an embedding model's.
    pub fn refuse_chat(&self) -> Option<Refusal> {
        (self.model_kind == "embedding").then(|| Refusal {
            message: format!(
                "The model '{}' is an embedding model; it is served by /v1/embeddings.",
                self.model_ref
            ),
            param: "model",
            code: "model_kind_mismatch",
        })
    }

    /// The refusal of an embeddings request on this lease: a model of
    /// another kind, or `dimensions` the model does not allow. An empty kind
    /// (an older backend) refuses nothing.
    pub fn refuse_embedding(&self, dimensions: Option<u32>) -> Option<Refusal> {
        let model = &self.model_ref;
        match self.model_kind.as_str() {
            "" => None,
            "embedding" => {
                let d = dimensions?;
                let message = if self.matryoshka_dims.is_empty() {
                    format!("The model '{model}' does not support 'dimensions'.")
                } else if !self.matryoshka_dims.contains(&d) {
                    let allowed: Vec<String> =
                        self.matryoshka_dims.iter().map(u32::to_string).collect();
                    format!(
                        "'dimensions' must be one of {} for the model '{model}'",
                        allowed.join(", ")
                    )
                } else {
                    return None;
                };
                Some(Refusal {
                    message,
                    param: "dimensions",
                    code: "invalid_value",
                })
            }
            kind => Some(Refusal {
                message: format!(
                    "The model '{model}' is a {kind} model, not an embedding model; \
                     it is served by /v1/chat/completions."
                ),
                param: "model",
                code: "model_kind_mismatch",
            }),
        }
    }
}

/// What the runtime knows about leases.
#[derive(Default)]
pub struct LeaseBook {
    leases: HashMap<String, Lease>,
    /// Last request per model, for `LeaseInterest`.
    used: HashMap<String, Instant>,
    /// The set last sent in `LeaseInterest`.
    reported: BTreeSet<String>,
    /// Models nodea answered with a withdrawal, and its reason, until the
    /// next request for them asks again.
    withdrawn: HashMap<String, String>,
}

impl LeaseBook {
    /// Whether it replaced another lease for the model, which so ended.
    pub fn apply(&mut self, lease: Lease) -> bool {
        self.withdrawn.remove(&lease.model_ref);
        let id = lease.lease_id.clone();
        self.leases
            .insert(lease.model_ref.clone(), lease)
            .is_some_and(|old| old.lease_id != id)
    }

    /// Drop the model's lease. An empty `lease_id` is a refused
    /// `LeaseRequest`; otherwise only the lease it names goes. Whether a
    /// lease ended.
    pub fn withdraw(&mut self, msg: &LeaseWithdraw) -> bool {
        let current = self.leases.get(&msg.model_ref);
        if !msg.lease_id.is_empty() && current.is_some_and(|l| l.lease_id != msg.lease_id) {
            return false;
        }
        let ended = self.leases.remove(&msg.model_ref).is_some();
        self.withdrawn
            .insert(msg.model_ref.clone(), msg.reason.clone());
        ended
    }

    /// The model's unexpired lease, with at least one unit.
    pub fn current(&self, model_ref: &str, now: Instant) -> Option<&Lease> {
        self.leases
            .get(model_ref)
            .filter(|l| l.expires_at > now && !l.units.is_empty())
    }

    /// Why nodea gave no lease for the model, if it said.
    pub fn withdrawn(&self, model_ref: &str) -> Option<&str> {
        self.withdrawn.get(model_ref).map(String::as_str)
    }

    /// A request for the model: it is in interest again, and a withdrawal
    /// no longer stands until nodea answers again.
    pub fn touch(&mut self, model_ref: &str, now: Instant) {
        self.used.insert(model_ref.to_string(), now);
        self.withdrawn.remove(model_ref);
    }

    /// Whether the model had a lease that has since expired.
    pub fn expired(&self, model_ref: &str, now: Instant) -> bool {
        self.leases
            .get(model_ref)
            .is_some_and(|l| l.expires_at <= now)
    }

    /// Drop models quiet for `QUIET` with their leases; the new interest set
    /// if it differs from the last one sent.
    pub fn interest(&mut self, now: Instant) -> Option<Vec<String>> {
        self.used
            .retain(|_, at| now.saturating_duration_since(*at) < QUIET);
        let used = &self.used;
        self.leases.retain(|m, _| used.contains_key(m));
        let set: BTreeSet<String> = self.used.keys().cloned().collect();
        if set == self.reported {
            return None;
        }
        self.reported = set.clone();
        Some(set.into_iter().collect())
    }

    /// Forget what was last sent, so the next `interest` sends the set again
    /// (a new backend session starts with none).
    pub fn resend_interest(&mut self) {
        self.reported.clear();
    }

    /// Every device a lease names, whose pins the links keep.
    pub fn devices(&self) -> Vec<String> {
        let set: BTreeSet<&str> = self
            .leases
            .values()
            .flat_map(|l| l.units.iter())
            .flat_map(|u| std::iter::once(u).chain(u.head.as_deref()))
            .map(|u| u.device_id.as_str())
            .collect();
        set.into_iter().map(String::from).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::{Candidate, LeaseTarget, ServingUnit};

    fn msg(lease_id: &str, model: &str, devices: &[&str]) -> RouteLease {
        RouteLease {
            lease_id: lease_id.into(),
            model_ref: model.into(),
            units: devices
                .iter()
                .map(|d| ServingUnit {
                    targets: vec![LeaseTarget {
                        device_id: d.to_string(),
                        candidates: vec![Candidate {
                            ip: "10.0.0.2".into(),
                            port: 4000,
                            ..Default::default()
                        }],
                        spki_sha256: vec![1; 32],
                        grant: vec![9],
                        ..Default::default()
                    }],
                    ..Default::default()
                })
                .collect(),
            expires_at_ms: 0,
            ..Default::default()
        }
    }

    fn lease(lease_id: &str, model: &str, devices: &[&str], now: Instant) -> Lease {
        Lease::from_msg(
            msg(lease_id, model, devices),
            Duration::from_secs(60),
            now,
            |c| {
                c.iter()
                    .map(|c| SocketAddr::new(c.ip.parse().unwrap(), c.port as u16))
                    .collect()
            },
        )
    }

    fn kind_lease(kind: &str, dims: &[u32]) -> Lease {
        let mut m = msg("l1", "m", &["a"]);
        m.model_kind = kind.into();
        m.matryoshka_dims = dims.to_vec();
        Lease::from_msg(m, Duration::from_secs(60), Instant::now(), |_| vec![])
    }

    #[test]
    fn an_embedding_lease_refuses_a_chat_request_and_a_chat_lease_an_embeddings_one() {
        let chat_refused = kind_lease("embedding", &[]).refuse_chat().unwrap();
        assert_eq!(
            chat_refused.message,
            "The model 'm' is an embedding model; it is served by /v1/embeddings."
        );
        assert_eq!(
            (chat_refused.param, chat_refused.code),
            ("model", "model_kind_mismatch")
        );
        assert_eq!(kind_lease("chat", &[]).refuse_chat(), None);

        let embed_refused = kind_lease("chat", &[]).refuse_embedding(None).unwrap();
        assert_eq!(
            embed_refused.message,
            "The model 'm' is a chat model, not an embedding model; \
             it is served by /v1/chat/completions."
        );
        assert_eq!(
            (embed_refused.param, embed_refused.code),
            ("model", "model_kind_mismatch")
        );
    }

    #[test]
    fn an_embedding_lease_refuses_dimensions_the_model_does_not_allow() {
        let lease = kind_lease("embedding", &[256, 768]);
        assert_eq!(lease.refuse_embedding(None), None);
        assert_eq!(lease.refuse_embedding(Some(256)), None);
        let r = lease.refuse_embedding(Some(100)).unwrap();
        assert_eq!(
            r.message,
            "'dimensions' must be one of 256, 768 for the model 'm'"
        );
        assert_eq!((r.param, r.code), ("dimensions", "invalid_value"));

        let fixed = kind_lease("embedding", &[])
            .refuse_embedding(Some(384))
            .unwrap();
        assert_eq!(
            fixed.message,
            "The model 'm' does not support 'dimensions'."
        );
        assert_eq!((fixed.param, fixed.code), ("dimensions", "invalid_value"));
    }

    #[test]
    fn a_lease_from_an_older_backend_refuses_no_embed_or_chat_request() {
        let lease = kind_lease("", &[]);
        assert_eq!(lease.refuse_chat(), None);
        assert_eq!(lease.refuse_embedding(Some(100)), None);
    }

    fn withdraw(lease_id: &str, model: &str, reason: &str) -> LeaseWithdraw {
        LeaseWithdraw {
            lease_id: lease_id.into(),
            reason: reason.into(),
            model_ref: model.into(),
        }
    }

    fn pool_target(device: &str, role: PoolRole) -> LeaseTarget {
        LeaseTarget {
            device_id: device.into(),
            spki_sha256: vec![2; 32],
            grant: vec![8],
            placement: Some(PoolPlacement {
                pool_id: "pool-1".into(),
                role: role as i32,
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn a_pool_unit_is_its_tail_with_the_head_beside_it() {
        let now = Instant::now();
        let mut m = msg("L1", "m", &["solo"]);
        m.units.insert(
            0,
            ServingUnit {
                targets: vec![
                    pool_target("h", PoolRole::Head),
                    pool_target("t", PoolRole::Tail),
                ],
                ..Default::default()
            },
        );
        let l = Lease::from_msg(m, Duration::from_secs(60), now, |_| vec![]);
        let ids: Vec<_> = l.units.iter().map(|u| u.device_id.as_str()).collect();
        assert_eq!(ids, ["t", "solo"]);
        assert_eq!(l.units[0].head.as_ref().unwrap().device_id, "h");
        assert!(l.units[1].head.is_none());
        let mut book = LeaseBook::default();
        book.apply(l);
        assert_eq!(book.devices(), ["h", "solo", "t"]);
    }

    #[test]
    fn a_pool_unit_without_a_head_and_a_tail_is_skipped() {
        let now = Instant::now();
        let mut m = msg("L1", "m", &[]);
        for targets in [
            vec![
                pool_target("h", PoolRole::Head),
                pool_target("m", PoolRole::Middle),
            ],
            vec![pool_target("t", PoolRole::Tail)],
            vec![
                pool_target("h", PoolRole::Head),
                pool_target("m", PoolRole::Middle),
                pool_target("t", PoolRole::Tail),
            ],
        ] {
            m.units.push(ServingUnit {
                targets,
                ..Default::default()
            });
        }
        let l = Lease::from_msg(m, Duration::from_secs(60), now, |_| vec![]);
        assert!(l.units.is_empty());
    }

    #[test]
    fn a_lease_keeps_its_ranking_and_skips_unusable_units() {
        let now = Instant::now();
        let mut m = msg("L1", "m", &["a", "b", "c"]);
        m.units[1].targets[0].spki_sha256 = vec![1; 31];
        m.units[2].targets.push(LeaseTarget::default());
        let l = Lease::from_msg(m, Duration::from_secs(60), now, |_| vec![]);
        let ids: Vec<_> = l.units.iter().map(|u| u.device_id.as_str()).collect();
        assert_eq!(ids, ["a"]);
    }

    #[test]
    fn an_expiry_beyond_the_longest_lease_is_clamped() {
        let now = Instant::now();
        let l = Lease::from_msg(
            msg("L1", "m", &["a"]),
            Duration::from_secs(9999),
            now,
            |_| vec![],
        );
        assert_eq!(l.expires_at, now + MAX_LEASE);
    }

    #[test]
    fn an_expired_lease_is_not_current() {
        let now = Instant::now();
        let mut book = LeaseBook::default();
        book.apply(lease("L1", "m", &["a"], now));
        assert!(book.current("m", now).is_some());
        let later = now + Duration::from_secs(61);
        assert!(book.current("m", later).is_none());
        assert!(book.expired("m", later));
    }

    #[test]
    fn a_withdrawal_for_an_older_lease_keeps_the_newer_one() {
        let now = Instant::now();
        let mut book = LeaseBook::default();
        book.apply(lease("L2", "m", &["a"], now));
        book.withdraw(&withdraw("L1", "m", "no_unit"));
        assert_eq!(book.current("m", now).unwrap().lease_id, "L2");
        book.withdraw(&withdraw("L2", "m", "no_unit"));
        assert!(book.current("m", now).is_none());
        assert_eq!(book.withdrawn("m"), Some("no_unit"));
    }

    #[test]
    fn the_book_says_when_a_lease_ends() {
        let now = Instant::now();
        let mut book = LeaseBook::default();
        assert!(!book.apply(lease("L1", "m", &["a"], now)));
        assert!(
            !book.apply(lease("L1", "m", &["a"], now)),
            "the same lease again"
        );
        assert!(book.apply(lease("L2", "m", &["a"], now)), "replaced");
        assert!(
            !book.withdraw(&withdraw("L1", "m", "no_unit")),
            "an older lease"
        );
        assert!(book.withdraw(&withdraw("L2", "m", "no_unit")));
        assert!(
            !book.withdraw(&withdraw("", "m", "off")),
            "a refusal ends nothing"
        );
    }

    #[test]
    fn a_refused_request_is_remembered_until_the_next_request() {
        let now = Instant::now();
        let mut book = LeaseBook::default();
        book.withdraw(&withdraw("", "m", "off"));
        assert_eq!(book.withdrawn("m"), Some("off"));
        book.touch("m", now);
        assert_eq!(book.withdrawn("m"), None);
    }

    #[test]
    fn interest_is_sent_on_change_and_quiet_models_drop_out() {
        let now = Instant::now();
        let mut book = LeaseBook::default();
        assert_eq!(book.interest(now), None);
        book.touch("m1", now);
        book.apply(lease("L1", "m1", &["a"], now));
        assert_eq!(book.interest(now), Some(vec!["m1".to_string()]));
        assert_eq!(book.interest(now), None);
        book.touch("m2", now + Duration::from_secs(60));
        assert_eq!(
            book.interest(now + Duration::from_secs(60)),
            Some(vec!["m1".to_string(), "m2".to_string()])
        );
        let quiet = now + QUIET + Duration::from_secs(1);
        assert_eq!(book.interest(quiet), Some(vec!["m2".to_string()]));
        assert!(book.current("m1", now).is_none(), "its lease goes too");
        book.resend_interest();
        assert_eq!(book.interest(quiet), Some(vec!["m2".to_string()]));
    }

    #[test]
    fn devices_are_every_unit_of_every_lease() {
        let now = Instant::now();
        let mut book = LeaseBook::default();
        book.apply(lease("L1", "m1", &["b", "a"], now));
        book.apply(lease("L2", "m2", &["a", "c"], now));
        assert_eq!(book.devices(), ["a", "b", "c"]);
    }
}
