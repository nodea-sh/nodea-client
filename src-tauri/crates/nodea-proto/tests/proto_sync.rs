//! `protos/service.proto` lives in nodea and here, and the two copies must be
//! byte-for-byte the same (p2p shared base §9). Both repos pin the same
//! SHA-256: change the proto in both, then this constant in both
//! (nodea: backend/tests/unit/test_proto_stubs.py, PROTO_SHA256).

use sha2::{Digest, Sha256};

const PROTO_SHA256: &str = "c7ed65b3991861ee60c94ac2b8355ea43f8711a94736e003e0687ba9c57abe5f";

#[test]
fn proto_matches_the_hash_pinned_in_both_repos() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../protos/service.proto");
    let bytes = std::fs::read(path).unwrap();
    let digest: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        digest, PROTO_SHA256,
        "service.proto changed: sync nodea/protos/service.proto and update PROTO_SHA256 in both repos"
    );
}
