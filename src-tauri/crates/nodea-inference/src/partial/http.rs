//! The production `RangeSource`: HTTP Range requests against Hugging Face.
//!
//! Partial downloads are synchronous file IO (seek + write at packed offsets),
//! so this uses reqwest's blocking client. URLs are always pinned to a commit
//! SHA via `resolve/{revision}` — never `main` (§9.3, §9.4).

use std::time::Duration;

use reqwest::blocking::Client;
use reqwest::header::{HeaderMap, CONTENT_RANGE, RANGE};

use super::download::{RangeResponse, RangeSource};

/// Hugging Face's `X-Linked-Etag` header: the whole file's sha256 (§9.4).
const LINKED_ETAG: &str = "x-linked-etag";

/// A range source for `https://huggingface.co/{repo}/resolve/{revision}/{file}`.
pub struct HttpRangeSource {
    client: Client,
    url: String,
}

impl HttpRangeSource {
    /// Build a source pinned to a commit SHA. `revision` must be a commit, not
    /// a branch name, so the file cannot change under us (§9.4 step 1).
    pub fn new(repo: &str, revision: &str, file: &str) -> Result<Self, String> {
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .timeout(Duration::from_secs(300))
            .build()
            .map_err(|e| format!("http client: {e}"))?;
        let url = format!("https://huggingface.co/{repo}/resolve/{revision}/{file}");
        Ok(Self { client, url })
    }
}

fn parse_content_range(headers: &HeaderMap) -> Option<(u64, u64)> {
    // "bytes {start}-{end}/{total}"
    let value = headers.get(CONTENT_RANGE)?.to_str().ok()?;
    let spec = value.strip_prefix("bytes ")?;
    let range = spec.split('/').next()?;
    let (start, end) = range.split_once('-')?;
    Some((start.trim().parse().ok()?, end.trim().parse().ok()?))
}

/// The `/{total}` size from a `Content-Range` header.
fn parse_total_size(headers: &HeaderMap) -> Option<u64> {
    let value = headers.get(CONTENT_RANGE)?.to_str().ok()?;
    let total = value.rsplit_once('/')?.1.trim();
    if total == "*" {
        return None;
    }
    total.parse().ok()
}

fn parse_linked_etag(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(LINKED_ETAG)?.to_str().ok()?;
    // HF wraps the sha256 in quotes and sometimes a weak-etag `W/` prefix.
    Some(raw.trim_start_matches("W/").trim_matches('"').to_string())
}

impl RangeSource for HttpRangeSource {
    fn fetch(&self, start: u64, end: u64) -> Result<RangeResponse, String> {
        // HTTP Range is inclusive on both ends; our `[start, end)` becomes
        // `start-(end-1)`.
        let range = format!("bytes={}-{}", start, end.saturating_sub(1));
        let resp = self
            .client
            .get(&self.url)
            .header(RANGE, range)
            .send()
            .map_err(|e| format!("GET {}: {e}", self.url))?;

        if !resp.status().is_success() {
            return Err(format!("HTTP {} for {}", resp.status(), self.url));
        }
        let headers = resp.headers().clone();
        let content_range = parse_content_range(&headers);
        let total_size = parse_total_size(&headers);
        let linked_etag = parse_linked_etag(&headers);
        let bytes = resp.bytes().map_err(|e| format!("body: {e}"))?.to_vec();
        Ok(RangeResponse {
            bytes,
            content_range,
            total_size,
            linked_etag,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_is_pinned_to_the_revision() {
        let s = HttpRangeSource::new("owner/Model-GGUF", "abc123def", "Model-Q4.gguf").unwrap();
        assert_eq!(
            s.url,
            "https://huggingface.co/owner/Model-GGUF/resolve/abc123def/Model-Q4.gguf"
        );
        assert!(!s.url.contains("/main/"), "must never resolve against main");
    }

    #[test]
    fn content_range_parses_the_inclusive_span_and_total() {
        let mut h = HeaderMap::new();
        h.insert(CONTENT_RANGE, "bytes 100-199/4096".parse().unwrap());
        assert_eq!(parse_content_range(&h), Some((100, 199)));
        assert_eq!(parse_total_size(&h), Some(4096));
        // An unknown total ("*") is None.
        let mut h2 = HeaderMap::new();
        h2.insert(CONTENT_RANGE, "bytes 0-9/*".parse().unwrap());
        assert_eq!(parse_total_size(&h2), None);
    }

    #[test]
    fn linked_etag_is_unwrapped() {
        let mut h = HeaderMap::new();
        h.insert(LINKED_ETAG, "\"deadbeef\"".parse().unwrap());
        assert_eq!(parse_linked_etag(&h), Some("deadbeef".to_string()));
        let mut h2 = HeaderMap::new();
        h2.insert(LINKED_ETAG, "W/\"cafe\"".parse().unwrap());
        assert_eq!(parse_linked_etag(&h2), Some("cafe".to_string()));
    }
}
