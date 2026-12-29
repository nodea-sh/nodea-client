//! Partial model files: a compact partial GGUF holding only one device's
//! layer range, its name, range-downloading with resume and integrity, reuse of
//! local files, and the startup cache scan (spec §9, D7/D8).
//!
//! Each device stores only the tensors its range needs. A partial is a valid
//! GGUF: the original header KVs unchanged (nothing renumbered), the kept
//! tensors under their original names, plus `nodea.*` keys recording the range
//! and source. Loading `[start, end)` from such a file with the fork's
//! `layer_range` override finds exactly the tensors it kept.

pub mod cache;
pub mod download;
pub mod gguf;
pub mod http;
pub mod naming;
pub mod roles;
pub mod writer;

pub use cache::{scan, Holding, ScanResult};
pub use download::{
    download_partial, download_partial_with_progress, fetch_header, plan_slice, DownloadError,
    RangeSource, Source,
};
pub use gguf::{read_header, Header, NodeaKeys};
pub use naming::{parse_partial_file_name, partial_file_name, NameRange};
pub use writer::{cut_from_file, plan_partial};
