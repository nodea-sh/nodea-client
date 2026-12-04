//! Reading a model from Hugging Face in byte ranges, checked against the
//! pinned file on disk:
//!
//! - the header fetched over HTTP gives the same tensors and the same planning
//!   profile as the file;
//! - a slice downloaded range by range is byte for byte the slice cut from the
//!   file, for a range that starts and ends inside the model, and it costs
//!   well under the whole file.
//!
//! Needs the network, so runs only with `NODEA_PIPELINE_NETWORK=1` (CI's
//! inference job sets it), and with the pinned model fetched:
//!
//!   NODEA_PIPELINE_NETWORK=1 cargo test -p nodea-pipeline --test remote

use nodea_inference::test_models;
use nodea_pipeline::plan::Profile;
use nodea_pipeline::{gguf, pinned_model, remote};

fn network() -> bool {
    let on = std::env::var("NODEA_PIPELINE_NETWORK").is_ok_and(|v| v == "1");
    if !on {
        let test = std::thread::current().name().unwrap_or("?").to_string();
        eprintln!("SKIP {test}: set NODEA_PIPELINE_NETWORK=1");
    }
    on
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

fn the_remote_header_is_the_files(name: &str) {
    if !network() {
        return;
    }
    let Some(path) = pinned_model(name) else {
        return;
    };
    let url = test_models::get(name).unwrap().url();
    let local = gguf::read_header(&path).unwrap();
    let (fetched, bytes) = runtime().block_on(remote::fetch_header(&url)).unwrap();

    assert_eq!(fetched.file_len, local.file_len);
    assert_eq!(fetched.data_start, local.data_start);
    assert_eq!(fetched.tensors, local.tensors);
    assert_eq!(fetched.kvs, local.kvs);
    assert_eq!(
        Profile::from_header(&fetched).unwrap(),
        Profile::from_header(&local).unwrap()
    );
    assert!(bytes < local.file_len, "{bytes} bytes for the header");
}

fn a_downloaded_slice_is_the_local_slice(name: &str) {
    if !network() {
        return;
    }
    let Some(path) = pinned_model(name) else {
        return;
    };
    let url = test_models::get(name).unwrap().url();
    let n_layer = gguf::read_header(&path).unwrap().block_count().unwrap();
    // Inside the model: neither the first nor the last layer.
    let (a, b) = (n_layer / 3, 2 * n_layer / 3);

    let dir = tempfile::tempdir().unwrap();
    let local = dir.path().join("local.gguf");
    gguf::write_slice(&path, &local, a, b).unwrap();
    let downloaded = dir.path().join("downloaded.gguf");
    let mut calls = 0;
    let download = runtime()
        .block_on(remote::download_slice(&url, &downloaded, a, b, |_, _| {
            calls += 1
        }))
        .unwrap();

    let (want, got) = (
        std::fs::read(&local).unwrap(),
        std::fs::read(&downloaded).unwrap(),
    );
    assert_eq!(got.len(), want.len());
    if let Some(i) = (0..want.len()).find(|&i| want[i] != got[i]) {
        panic!("{name} layers {a}..{b}: the downloaded slice differs at byte {i}");
    }
    assert!(
        download.bytes < download.model_bytes,
        "{name}: downloaded {} of {} bytes",
        download.bytes,
        download.model_bytes
    );
    assert!(
        (1..=3).contains(&download.requests),
        "{} requests",
        download.requests
    );
    assert!((1..=101).contains(&calls), "progress called {calls} times");
    eprintln!(
        "{name} layers {a}..{b}: {} of {} MiB in {} requests",
        download.bytes >> 20,
        download.model_bytes >> 20,
        download.requests
    );
}

#[test]
fn smoke_remote_header_is_the_files() {
    the_remote_header_is_the_files("smoke");
}

#[test]
fn lfm2_remote_header_is_the_files() {
    the_remote_header_is_the_files("lfm2");
}

#[test]
fn tools_remote_header_is_the_files() {
    the_remote_header_is_the_files("tools");
}

#[test]
fn gemma3_remote_header_is_the_files() {
    the_remote_header_is_the_files("gemma3");
}

#[test]
fn smoke_downloaded_slice_is_the_local_slice() {
    a_downloaded_slice_is_the_local_slice("smoke");
}

#[test]
fn lfm2_downloaded_slice_is_the_local_slice() {
    a_downloaded_slice_is_the_local_slice("lfm2");
}

#[test]
fn tools_downloaded_slice_is_the_local_slice() {
    a_downloaded_slice_is_the_local_slice("tools");
}

#[test]
fn gemma3_downloaded_slice_is_the_local_slice() {
    a_downloaded_slice_is_the_local_slice("gemma3");
}
