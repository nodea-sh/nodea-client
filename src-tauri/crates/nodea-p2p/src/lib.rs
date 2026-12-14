//! The P2P shared base (nodea docs/p2p-shared-base.md): the device key and
//! where it is kept (§4.2), authenticated QUIC links between devices of one
//! organization (§5), sealed mDNS discovery and the org proof (§6).
pub mod allow;
pub mod codes;
pub mod echo;
pub mod frame;
pub mod grant;
pub mod keystore;
pub mod links;
pub mod mdns;
pub mod netinfo;
pub mod pki;
pub mod portmap;
pub mod prober;
pub mod proof;
pub mod receipt;
pub mod seal;
pub mod secret;
pub mod tls;
pub mod traversal;

/// B3 test support: a CA and a grant signer. Not in release builds.
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use allow::AllowEntry;
pub use links::{
    AllowGuard, CandidateSource, Config, DeviceId, DownReason, LinkError, LinkEvent, LinkState,
    OpenedStream, PeerLinks, PeerStream, PurposeLimits, StreamHandler, WarmGuard,
};
