//! `protos/service.proto` lives in the backend and here, and the two copies
//! must be byte-for-byte the same (p2p shared base §9). Both repos pin the same
//! SHA-256: change the proto in both, then this constant in both (the backend
//! pins it in its proto stub test).

use sha2::{Digest, Sha256};

const PROTO_SHA256: &str = "a1448e66f15f5e537b26327f72cdf7837bb4c404be52d90ea35cf4d39109023a";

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
        "service.proto changed: sync the backend's protos/service.proto and update PROTO_SHA256 in both repos"
    );
}

/// `protos/validation_cases.json` (P2P project 2, D3): what the public API
/// makes of chat completions bodies, generated in the backend and copied here byte
/// for byte; nodea-inference's openai_request must pass every case. Pinned in
/// the backend too.
const VALIDATION_CASES_SHA256: &str =
    "8d4d095780f41718697ed88b1b7afdbf7e47cb29e307cbbe3c7603126c6eb633";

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
        "validation_cases.json changed: copy the backend's protos/validation_cases.json and update the pin in both repos"
    );
}
