//! `protos/service.proto` lives in nodea and here, and the two copies must be
//! byte-for-byte the same (p2p shared base §9). Both repos pin the same
//! SHA-256: change the proto in both, then this constant in both
//! (nodea: backend/tests/unit/test_proto_stubs.py, PROTO_SHA256).

use sha2::{Digest, Sha256};

const PROTO_SHA256: &str = "404d6f8754f96012aaf89b3e8f4b13612c2e0fc4a813225a6751f15477df6ec3";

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

/// `protos/validation_cases.json` (P2P project 2, D3): what the public API
/// makes of chat completions bodies, generated in nodea and copied here byte
/// for byte; nodea-inference's openai_request must pass every case. Pinned in
/// nodea too (backend/tests/unit/test_validation_cases.py).
const VALIDATION_CASES_SHA256: &str =
    "2919054b3b2ec8818006d5c88a8fb51fc450c52eb713da22141d60a452d75d75";

#[test]
fn validation_cases_match_the_hash_pinned_in_both_repos() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../protos/validation_cases.json"
    );
    let bytes = std::fs::read(path).unwrap();
    let digest: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        digest, VALIDATION_CASES_SHA256,
        "validation_cases.json changed: copy nodea/protos/validation_cases.json and update the pin in both repos"
    );
}
