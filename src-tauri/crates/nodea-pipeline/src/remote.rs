//! A model's GGUF on an HTTP server (Hugging Face), read in byte ranges: the
//! header alone, or one slice of the model, never the whole file.
//!
//! A GGUF header lists every tensor with its offset and size, so the bytes of
//! a layer range are known before any of them is downloaded
//! ([`gguf::plan_slice`]). A slice downloaded here is byte for byte the file
//! [`gguf::write_slice`] cuts from the full model on disk.
//!
//! What is lost: the pinned sha256 covers the whole file, so a slice cannot
//! be checked against it. Each response must carry exactly the range asked
//! for, and the transport is TLS.

use crate::gguf::{self, Header};
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::ops::Range;
use std::path::Path;

/// `bytes a-b/total` -> `(a, b + 1, total)`.
fn parse_content_range(value: &str) -> Option<(u64, u64, u64)> {
    let (range, total) = value.strip_prefix("bytes ")?.split_once('/')?;
    let (a, b) = range.split_once('-')?;
    let (a, b): (u64, u64) = (a.parse().ok()?, b.parse().ok()?);
    Some((a, b.checked_add(1)?, total.parse().ok()?))
}

/// A request for bytes `range` of `url`, answered with exactly that range.
/// Returns the response, to read the body from, and the file's length.
async fn get_range(
    client: &reqwest::Client,
    url: &str,
    range: Range<u64>,
) -> Result<(reqwest::Response, u64), String> {
    let response = client
        .get(url)
        .header(
            reqwest::header::RANGE,
            format!("bytes={}-{}", range.start, range.end - 1),
        )
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| format!("{url}: bytes {range:?}: {e}"))?;
    if response.status() != reqwest::StatusCode::PARTIAL_CONTENT {
        return Err(format!(
            "{url}: expected 206 to a range request, got {}",
            response.status()
        ));
    }
    let content_range = response
        .headers()
        .get(reqwest::header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(parse_content_range);
    match content_range {
        // A server may cut a range that runs past the end of the file.
        Some((a, b, total)) if a == range.start && b == range.end.min(total) => {
            Ok((response, total))
        }
        _ => Err(format!(
            "{url}: asked for bytes {range:?}, got Content-Range {:?}",
            response.headers().get(reqwest::header::CONTENT_RANGE)
        )),
    }
}

/// The header of the GGUF at `url`, from range requests for its first bytes,
/// doubling the range until the header fits. Returns the header and how many
/// bytes were fetched.
pub async fn fetch_header(url: &str) -> Result<(Header, u64), String> {
    const FIRST: u64 = 8 << 20;
    const LIMIT: u64 = 256 << 20;
    let client = reqwest::Client::new();
    let mut len = FIRST;
    loop {
        let (response, file_len) = get_range(&client, url, 0..len).await?;
        let bytes = response
            .bytes()
            .await
            .map_err(|e| format!("could not read the header of {url}: {e}"))?;
        match gguf::read_header_prefix(&bytes, file_len) {
            Ok(header) => return Ok((header, bytes.len() as u64)),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof && len < file_len.min(LIMIT) => {
                len *= 2;
            }
            Err(e) => return Err(format!("{url}: {e}")),
        }
    }
}

/// What [`download_slice`] fetched.
#[derive(Debug)]
pub struct Download {
    /// Tensor bytes downloaded, the header fetch not included.
    pub bytes: u64,
    /// Range requests for tensor bytes.
    pub requests: usize,
    /// Size of the whole model file, for comparison.
    pub model_bytes: u64,
}

/// Download layers `start..end` of the GGUF at `url` to `dst` as a complete
/// `end - start` layer model: the header, then only the byte ranges the slice
/// needs. Written to a temporary name and renamed, so a file at `dst` is
/// always whole. `progress(done, total)` is called as the tensor bytes
/// arrive, at most once per percent.
pub async fn download_slice(
    url: &str,
    dst: &Path,
    start: u64,
    end: u64,
    mut progress: impl FnMut(u64, u64),
) -> Result<Download, String> {
    let (header, _) = fetch_header(url).await?;
    let plan = gguf::plan_slice(&header, start, end).map_err(|e| format!("{url}: {e}"))?;
    let total = plan.source_bytes();
    let ranges = plan.ranges();

    let tmp = dst.with_extension("partial");
    let io_err = |e: io::Error| format!("{}: {e}", tmp.display());
    let mut w = BufWriter::new(File::create(&tmp).map_err(io_err)?);
    w.write_all(&plan.header).map_err(io_err)?;
    let client = reqwest::Client::new();
    let mut done = 0;
    let mut reported = None;
    for (range, zeros) in &ranges {
        let (mut response, _) = get_range(&client, url, range.clone()).await?;
        let mut got = 0;
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|e| format!("{url}: bytes {range:?}: {e}"))?
        {
            w.write_all(&chunk).map_err(io_err)?;
            got += chunk.len() as u64;
            done += chunk.len() as u64;
            let percent = done * 100 / total.max(1);
            if reported != Some(percent) {
                reported = Some(percent);
                progress(done, total);
            }
        }
        if got != range.end - range.start {
            return Err(format!("{url}: bytes {range:?}: got {got} bytes"));
        }
        io::copy(&mut io::repeat(0).take(*zeros), &mut w).map_err(io_err)?;
    }
    w.into_inner()
        .map_err(|e| io_err(e.into_error()))?
        .sync_all()
        .map_err(io_err)?;
    std::fs::rename(&tmp, dst).map_err(io_err)?;
    Ok(Download {
        bytes: done,
        requests: ranges.len(),
        model_bytes: header.file_len,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_content_range_is_the_range_and_the_files_length() {
        assert_eq!(
            parse_content_range("bytes 0-1048575/396705472"),
            Some((0, 1048576, 396705472))
        );
        for bad in ["bytes */100", "0-1/100", "bytes 1-x/100", "bytes 0-1"] {
            assert_eq!(parse_content_range(bad), None, "{bad}");
        }
    }
}
