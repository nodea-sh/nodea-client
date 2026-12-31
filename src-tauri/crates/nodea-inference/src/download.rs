//! Downloading a model file into the cache directory.

use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Clone, serde::Serialize)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub percentage: f32,
    pub status: String,
}

// `LoadModel.model_name` comes from the backend and ends up in
// `cache_dir.join(model_name)`. Unchecked, a name like
// `../../Library/LaunchAgents/x.plist` (or an absolute path) would write a
// download anywhere the user can write, so it is held to the shape a real
// registry entry has: a plain `*.gguf` file name.

/// One path segment of plain ASCII, never `.` or `..`.
pub fn is_safe_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && segment
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// Ok for a plain GGUF file name that stays inside the cache directory.
pub fn validate_model_file_name(name: &str) -> Result<(), String> {
    let ok = is_safe_segment(name)
        && !name.starts_with('.')
        && name.to_ascii_lowercase().ends_with(".gguf");
    if ok {
        Ok(())
    } else {
        Err(format!(
            "Refusing model file name {:?}: not a plain .gguf file name",
            name
        ))
    }
}

pub mod whole;

/// Timeouts for a model download.
///
/// There is no total timeout: a slow but steady link must finish, whatever
/// the file's size. `idle` is the longest a range request may wait for its
/// headers or its next bytes; a range that stalls is retried.
#[derive(Clone, Copy, Debug)]
pub struct DownloadTimeouts {
    pub idle: Duration,
}

impl Default for DownloadTimeouts {
    fn default() -> Self {
        Self {
            idle: crate::partial::http::IDLE_TIMEOUT,
        }
    }
}

fn progress(downloaded_bytes: u64, total_bytes: u64) -> DownloadProgress {
    const GB: f64 = 1_073_741_824.0;
    let percentage = if total_bytes > 0 {
        (downloaded_bytes as f64 / total_bytes as f64 * 100.0) as f32
    } else {
        0.0
    };
    let status = if total_bytes > 0 && downloaded_bytes == total_bytes {
        "Download complete".to_string()
    } else {
        format!(
            "Downloading: {:.2} GB / {:.2} GB",
            downloaded_bytes as f64 / GB,
            total_bytes as f64 / GB
        )
    };
    DownloadProgress {
        downloaded_bytes,
        total_bytes,
        percentage,
        status,
    }
}

/// Download `url` to `dest_path` in ranges (`whole::download_whole`), on a
/// blocking task.
async fn download_to_path<F>(
    url: &str,
    dest_path: &Path,
    expected_sha256: Option<&str>,
    timeouts: DownloadTimeouts,
    progress_callback: F,
) -> Result<(), whole::WholeError>
where
    F: Fn(DownloadProgress) + Send + 'static,
{
    progress_callback(DownloadProgress {
        downloaded_bytes: 0,
        total_bytes: 0,
        percentage: 0.0,
        status: "Starting download...".to_string(),
    });
    let url = url.to_string();
    let dest = dest_path.to_path_buf();
    let expected_sha256 = expected_sha256.map(str::to_string);
    // An old download of this file in the previous format, never resumable.
    let _ = std::fs::remove_file(dest.with_extension("tmp"));
    let callback = std::sync::Mutex::new(progress_callback);
    // The blocking HTTP client must be made and dropped off the runtime.
    tokio::task::spawn_blocking(move || {
        let source = crate::partial::http::HttpRangeSource::from_url_with_idle(url, timeouts.idle)
            .map_err(whole::WholeError::Failed)?;
        let options = whole::Options {
            expected_sha256,
            ..whole::Options::default()
        };
        whole::download_whole(&source, &dest, &options, &|done, total| {
            if let Ok(callback) = callback.lock() {
                callback(progress(done, total));
            }
        })
    })
    .await
    .map_err(|e| whole::WholeError::Failed(format!("download task: {e}")))?
}

/// Download a model into `cache_dir`, unless it is already there.
///
/// A free function so it needs no ModelManager - and therefore no
/// model_manager lock. A node serves generations under that lock, so a
/// download that held it would take the node out of service for minutes.
///
/// The file is checked against `expected_sha256` when given, else against the
/// source's own sha256 (its linked ETag). A download that would leave less
/// than 10 GB free is refused before it starts, as
/// `whole::WholeError::InsufficientDisk`.
pub async fn download_model_to<F>(
    cache_dir: &Path,
    url: &str,
    model_name: &str,
    expected_sha256: Option<&str>,
    timeouts: DownloadTimeouts,
    progress_callback: F,
) -> Result<PathBuf, whole::WholeError>
where
    F: Fn(DownloadProgress) + Send + 'static,
{
    validate_model_file_name(model_name).map_err(whole::WholeError::Failed)?;
    let dest_path = cache_dir.join(model_name);

    // Check if already exists
    if dest_path.exists() {
        progress_callback(DownloadProgress {
            downloaded_bytes: 0,
            total_bytes: 0,
            percentage: 100.0,
            status: "Model already cached".to_string(),
        });
        return Ok(dest_path);
    }

    println!("Downloading model from: {}", url);
    download_to_path(
        url,
        &dest_path,
        expected_sha256,
        timeouts,
        progress_callback,
    )
    .await?;
    println!("Download complete: {:?}", dest_path);
    Ok(dest_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn download_model_to_skips_a_file_already_cached() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model.gguf"), b"x").unwrap();

        let path = download_model_to(
            dir.path(),
            "http://127.0.0.1:9/unreachable",
            "model.gguf",
            None,
            DownloadTimeouts::default(),
            |_| {},
        )
        .await
        .unwrap();

        assert_eq!(path, dir.path().join("model.gguf"));
    }
}
