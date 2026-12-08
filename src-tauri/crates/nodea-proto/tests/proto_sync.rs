//! `protos/service.proto` lives in nodea and here, and the two copies must be
//! byte-for-byte the same (p2p shared base §9). Both repos pin the same
//! SHA-256: change the proto in both, then this constant in both
//! (nodea: backend/tests/unit/test_proto_stubs.py, PROTO_SHA256).

use sha2::{Digest, Sha256};

const PROTO_SHA256: &str = "530240518a21e8521548199c9948c2a05de39b767bd5cc81c9114fba3679f361";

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
