//! Cache-directory scan at startup (§9.5).
//!
//! The scan classifies every `*.gguf` in the cache directory into a holding the
//! node can advertise. A partial file whose header disagrees with its name is
//! corrupt and is deleted; `.part` files (in-flight downloads) are skipped.

use std::path::{Path, PathBuf};

use super::gguf::{self, nodea_layer_range};
use super::naming::parse_partial_file_name;

/// What a file in the cache turned out to be.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Holding {
    /// A whole model file (no `nodea.layer_range`).
    Whole { path: PathBuf, file_name: String },
    /// A partial file holding a half-open `[start, end)` of `n_layer` layers.
    Partial {
        path: PathBuf,
        file_name: String,
        start: u32,
        end: u32,
        n_layer: u32,
    },
}

/// The outcome of a scan: the holdings found and the corrupt partials deleted.
#[derive(Debug, Default)]
pub struct ScanResult {
    pub holdings: Vec<Holding>,
    pub deleted: Vec<PathBuf>,
}

/// Classify one cache entry by name alone, before reading any header. `None`
/// means "not a file the scan cares about" (e.g. a `.part` or a non-gguf).
enum Candidate {
    /// A `*.gguf` with no partial-name shape: expected whole.
    Whole,
    /// A `*.layers-{first}-{last}-of-{n}.gguf`: expected partial with this
    /// half-open range, to be confirmed against the header.
    Partial { start: u32, end: u32, n_layer: u32 },
}

fn candidate(file_name: &str) -> Option<Candidate> {
    if file_name.ends_with(".part") || file_name.ends_with(".part.json") {
        return None; // in-flight download, skip (§9.5).
    }
    if !file_name.to_ascii_lowercase().ends_with(".gguf") {
        return None;
    }
    match parse_partial_file_name(file_name) {
        Some((_stem, range)) => {
            let (start, end) = range.to_half_open();
            Some(Candidate::Partial {
                start,
                end,
                n_layer: range.n,
            })
        }
        None => Some(Candidate::Whole),
    }
}

/// Scan `cache_dir`, classifying each `.gguf` and deleting corrupt partials.
pub fn scan(cache_dir: &Path) -> std::io::Result<ScanResult> {
    let mut result = ScanResult::default();
    let entries = match std::fs::read_dir(cache_dir) {
        Ok(e) => e,
        // A missing cache directory just means no holdings yet.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(result),
        Err(e) => return Err(e),
    };

    for entry in entries {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let path = entry.path();
        let file_name = match path.file_name().and_then(|n| n.to_str()) {
            Some(n) => n.to_string(),
            None => continue,
        };
        match classify_file(&path, &file_name) {
            Classified::Holding(h) => result.holdings.push(h),
            Classified::Corrupt => {
                // A partial whose header disagrees with its name is deleted.
                if std::fs::remove_file(&path).is_ok() {
                    result.deleted.push(path);
                }
            }
            Classified::Skip => {}
        }
    }
    // Sort for a stable, reproducible holdings order.
    result
        .holdings
        .sort_by(|a, b| holding_name(a).cmp(holding_name(b)));
    Ok(result)
}

fn holding_name(h: &Holding) -> &str {
    match h {
        Holding::Whole { file_name, .. } | Holding::Partial { file_name, .. } => file_name,
    }
}

enum Classified {
    Holding(Holding),
    Corrupt,
    Skip,
}

/// Whether a part was written before every part kept the `rope_*` tensors, for
/// an architecture whose models can have them. The file does not say whether
/// they were left out, and the engine does not notice.
fn may_lack_rope_tensors(header: &gguf::Header, is_tail: bool) -> bool {
    header.get_u32("nodea.format_version") == Some(1)
        && !is_tail
        && matches!(header.arch(), Some("llama" | "phi3"))
}

fn classify_file(path: &Path, file_name: &str) -> Classified {
    let cand = match candidate(file_name) {
        Some(c) => c,
        None => return Classified::Skip,
    };

    match cand {
        Candidate::Whole => {
            // A whole-named file that is actually a partial (has a layer_range)
            // is misnamed/corrupt; otherwise it is a whole holding. We only
            // read the header when we must decide, which is cheap.
            match gguf::read_header(path) {
                Ok(header) if nodea_layer_range(&header).is_some() => Classified::Corrupt,
                Ok(_) => Classified::Holding(Holding::Whole {
                    path: path.to_path_buf(),
                    file_name: file_name.to_string(),
                }),
                // Unreadable header: not a usable holding, but we do not delete a
                // whole-named file (it may be a download in progress by the old
                // path, or a user file); leave it and skip.
                Err(_) => Classified::Skip,
            }
        }
        Candidate::Partial {
            start,
            end,
            n_layer,
        } => match gguf::read_header(path) {
            Ok(header) => {
                let header_range = nodea_layer_range(&header);
                let header_n = header.block_count();
                // The header's nodea.layer_range and block_count must agree with
                // the name, or the file is corrupt (§9.2, §9.5).
                if header_range == Some((start, end))
                    && header_n == Some(n_layer)
                    && !may_lack_rope_tensors(&header, end == n_layer)
                {
                    Classified::Holding(Holding::Partial {
                        path: path.to_path_buf(),
                        file_name: file_name.to_string(),
                        start,
                        end,
                        n_layer,
                    })
                } else {
                    Classified::Corrupt
                }
            }
            Err(_) => Classified::Corrupt,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partial::gguf::{
        build_header_image, pack_offsets, ArrayValue, NodeaKeys, TensorInfo, Value,
    };
    use crate::partial::naming::{partial_file_name, NameRange};

    fn tinfo(name: &str, n: u64) -> TensorInfo {
        TensorInfo {
            name: name.to_string(),
            dims: vec![n],
            ggml_type: 0,
            offset: 0,
            n_bytes: n,
        }
    }

    /// Write a minimal valid GGUF with the given KVs and one tensor.
    fn write_gguf(path: &Path, kv: &[(String, Value)]) {
        let infos = vec![tinfo("token_embd.weight", 32)];
        let (kept, data_len) = pack_offsets(&infos, 32);
        let mut image = build_header_image(kv, &kept, 32);
        image.resize(image.len() + data_len as usize, 0);
        std::fs::write(path, image).unwrap();
    }

    fn whole_kv() -> Vec<(String, Value)> {
        vec![
            (
                "general.architecture".to_string(),
                Value::String("llama".into()),
            ),
            ("llama.block_count".to_string(), Value::U32(8)),
            (
                "tokenizer.ggml.tokens".to_string(),
                Value::Array(ArrayValue::String(vec!["a".into()])),
            ),
        ]
    }

    fn partial_kv(start: u32, end: u32) -> Vec<(String, Value)> {
        let mut kv = whole_kv();
        kv.extend(
            NodeaKeys {
                layer_start: start,
                layer_end: end,
                source_repo: "r".into(),
                source_revision: "v".into(),
                source_filename: "M.gguf".into(),
                source_header_sha256: "h".into(),
                source_file_sha256: String::new(),
            }
            .to_kv(),
        );
        kv
    }

    #[test]
    fn classifies_whole_partial_part_and_corrupt() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();

        // A whole file.
        write_gguf(&d.join("Model-Q4.gguf"), &whole_kv());
        // A valid partial [0, 4) of 8.
        let good = partial_file_name("Model-Q4", NameRange::from_half_open(0, 4, 8));
        write_gguf(&d.join(&good), &partial_kv(0, 4));
        // An in-flight .part and its sidecar: skipped, never deleted.
        std::fs::write(d.join("Model-Q4.layers-4-7-of-8.gguf.part"), b"x").unwrap();
        std::fs::write(d.join("Model-Q4.layers-4-7-of-8.gguf.part.json"), b"{}").unwrap();
        // A corrupt partial: name says [4, 8) but header says [0, 4).
        let bad = partial_file_name("Model-Q4", NameRange::from_half_open(4, 8, 8));
        write_gguf(&d.join(&bad), &partial_kv(0, 4));
        // A corrupt partial: name says a range of n=16 but header block_count is 8.
        let bad_n = partial_file_name("Model-Q4", NameRange::from_half_open(0, 4, 16));
        write_gguf(&d.join(&bad_n), &partial_kv(0, 4));

        let result = scan(d).unwrap();

        let holdings = &result.holdings;
        assert!(
            holdings.iter().any(
                |h| matches!(h, Holding::Whole { file_name, .. } if file_name == "Model-Q4.gguf")
            ),
            "whole not found: {holdings:?}"
        );
        assert!(
            holdings.iter().any(|h| matches!(
                h,
                Holding::Partial {
                    start: 0,
                    end: 4,
                    n_layer: 8,
                    ..
                }
            )),
            "good partial not found: {holdings:?}"
        );
        // Two corrupt partials deleted; the .part and sidecar survive.
        assert_eq!(result.deleted.len(), 2, "deleted: {:?}", result.deleted);
        assert!(d.join("Model-Q4.layers-4-7-of-8.gguf.part").exists());
        assert!(!d.join(&bad).exists(), "corrupt partial not deleted");
        assert!(!d.join(&bad_n).exists(), "wrong-n partial not deleted");
        // Exactly the whole + the one good partial remain as holdings.
        assert_eq!(holdings.len(), 2, "{holdings:?}");
    }

    /// Version 1 left the rope tensors out of heads and middles, so a part of
    /// a model that may have them is downloaded again.
    #[test]
    fn a_version_1_part_that_may_lack_rope_tensors_is_deleted() {
        let dir = tempfile::tempdir().unwrap();
        for (arch, start, end, kept) in [
            ("llama", 0, 4, false),
            ("phi3", 2, 6, false),
            ("llama", 4, 8, true),
            ("qwen3", 0, 4, true),
        ] {
            let mut kv = partial_kv(start, end);
            for (key, value) in &mut kv {
                match key.as_str() {
                    "general.architecture" => *value = Value::String(arch.into()),
                    "llama.block_count" => *key = format!("{arch}.block_count"),
                    "nodea.format_version" => *value = Value::U32(1),
                    _ => {}
                }
            }
            let name = partial_file_name(arch, NameRange::from_half_open(start, end, 8));
            write_gguf(&dir.path().join(&name), &kv);
            scan(dir.path()).unwrap();
            assert_eq!(dir.path().join(&name).exists(), kept, "{name}");
        }
    }

    #[test]
    fn a_whole_named_file_carrying_a_layer_range_is_corrupt() {
        let dir = tempfile::tempdir().unwrap();
        // Whole name, but the header has a nodea.layer_range -> misnamed.
        write_gguf(&dir.path().join("sneaky.gguf"), &partial_kv(0, 4));
        let result = scan(dir.path()).unwrap();
        assert!(result.holdings.is_empty(), "{:?}", result.holdings);
        assert_eq!(result.deleted.len(), 1);
    }

    #[test]
    fn a_missing_cache_dir_is_an_empty_scan() {
        let dir = tempfile::tempdir().unwrap();
        let result = scan(&dir.path().join("does-not-exist")).unwrap();
        assert!(result.holdings.is_empty());
        assert!(result.deleted.is_empty());
    }
}
