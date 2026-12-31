//! The production `RangeSource`: HTTP Range requests against Hugging Face.
//!
//! Partial downloads are synchronous file IO (seek + write at packed offsets),
//! so this uses reqwest's blocking client. URLs are always pinned to a commit
//! SHA via `resolve/{revision}` — never `main` (§9.3, §9.4).

use std::io::Read;
use std::time::Duration;

use reqwest::blocking::Client;
use reqwest::header::{HeaderMap, CONTENT_RANGE, LOCATION, RANGE};
use reqwest::redirect::Policy;
use reqwest::Url;

use super::download::{RangeResponse, RangeSource};

/// Hugging Face's `X-Linked-Etag` header: the whole file's sha256 (§9.4).
/// HF sends it on the 302 from `resolve/`, not on the CDN response the
/// redirect leads to, so redirects are followed here rather than by reqwest.
const LINKED_ETAG: &str = "x-linked-etag";

/// Redirects followed before giving up (HF uses one, to its CDN).
const MAX_REDIRECTS: usize = 5;

/// How long a request may wait for its headers or for the next piece of its
/// body. The blocking client applies its timeout to each wait, not to the
/// whole body, so a slow but steady transfer never times out.
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// A range source for `https://huggingface.co/{repo}/resolve/{revision}/{file}`.
pub struct HttpRangeSource {
    client: Client,
    url: String,
}

impl HttpRangeSource {
    /// Build a source pinned to a commit SHA. `revision` must be a commit, not
    /// a branch name, so the file cannot change under us (§9.4 step 1).
    pub fn new(repo: &str, revision: &str, file: &str) -> Result<Self, String> {
        Self::from_url(format!(
            "https://huggingface.co/{repo}/resolve/{revision}/{file}"
        ))
    }

    /// A source for any URL, such as an unpinned `resolve/main` one, with
    /// `idle` as the longest wait for the next bytes.
    pub fn from_url_with_idle(url: String, idle: Duration) -> Result<Self, String> {
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .timeout(idle)
            .redirect(Policy::none())
            .build()
            .map_err(|e| format!("http client: {e}"))?;
        Ok(Self { client, url })
    }

    fn from_url(url: String) -> Result<Self, String> {
        Self::from_url_with_idle(url, IDLE_TIMEOUT)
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
        self.fetch_counted(start, end, &|_| {})
    }

    fn fetch_counted(
        &self,
        start: u64,
        end: u64,
        on_bytes: &dyn Fn(u64),
    ) -> Result<RangeResponse, String> {
        // HTTP Range is inclusive on both ends; our `[start, end)` becomes
        // `start-(end-1)`.
        let range = format!("bytes={}-{}", start, end.saturating_sub(1));
        let mut url = Url::parse(&self.url).map_err(|e| format!("{}: {e}", self.url))?;
        // The first X-Linked-Etag on the way, which is on HF's redirect.
        let mut linked_etag = None;
        let mut redirects = 0;
        let resp = loop {
            let resp = self
                .client
                .get(url.clone())
                .header(RANGE, &range)
                .send()
                .map_err(|e| format!("GET {url}: {e}"))?;
            linked_etag = linked_etag.or_else(|| parse_linked_etag(resp.headers()));
            if !resp.status().is_redirection() {
                break resp;
            }
            redirects += 1;
            if redirects > MAX_REDIRECTS {
                return Err(format!(
                    "more than {MAX_REDIRECTS} redirects for {}",
                    self.url
                ));
            }
            let location = resp
                .headers()
                .get(LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| format!("HTTP {} without a Location for {url}", resp.status()))?;
            url = url
                .join(location)
                .map_err(|e| format!("bad Location {location:?}: {e}"))?;
        };

        if !resp.status().is_success() {
            return Err(format!("HTTP {} for {}", resp.status(), self.url));
        }
        let headers = resp.headers().clone();
        let content_range = parse_content_range(&headers);
        let total_size = parse_total_size(&headers);
        // Read in pieces, so the timeout is per piece; and never more than
        // was asked for, so a server that ignores Range cannot fill memory.
        let want = end.saturating_sub(start);
        let mut bytes = Vec::with_capacity(want as usize);
        let mut body = resp.take(want + 1);
        let mut piece = vec![0u8; 256 << 10];
        loop {
            let n = body.read(&mut piece).map_err(|e| format!("body: {e}"))?;
            if n == 0 {
                break;
            }
            bytes.extend_from_slice(&piece[..n]);
            on_bytes(n as u64);
        }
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

    /// A one-shot HTTP server shaped like Hugging Face: `/resolve` answers 302
    /// with `X-Linked-Etag` and sends the client on to `/cdn`, which serves the
    /// range with only its own ETag. Returns the base URL. One request per
    /// connection, so every response says `Connection: close` - otherwise the
    /// client reuses the first connection for `/cdn` and finds it closed.
    fn hf_like_server(body: &'static [u8]) -> String {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming().take(2) {
                let mut stream = stream.unwrap();
                let mut request_line = String::new();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                reader.read_line(&mut request_line).unwrap();
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                }
                let response = if request_line.contains("/resolve") {
                    "HTTP/1.1 302 Found\r\nConnection: close\r\nLocation: /cdn\r\n\
                     X-Linked-Etag: \"cafef00d\"\r\nContent-Length: 0\r\n\r\n"
                        .to_string()
                } else {
                    format!(
                        "HTTP/1.1 206 Partial Content\r\nConnection: close\r\nETag: \"xet-hash\"\r\n\
                         Content-Range: bytes 0-{}/4096\r\nContent-Length: {}\r\n\r\n",
                        body.len() - 1,
                        body.len()
                    )
                };
                stream.write_all(response.as_bytes()).unwrap();
                if !request_line.contains("/resolve") {
                    stream.write_all(body).unwrap();
                }
            }
        });
        base
    }

    #[test]
    fn the_linked_etag_survives_the_redirect_to_the_cdn() {
        let base = hf_like_server(b"GGUF");
        let source = HttpRangeSource::from_url(format!("{base}/resolve/abc/m.gguf")).unwrap();

        let resp = source.fetch(0, 4).unwrap();

        assert_eq!(resp.bytes, b"GGUF");
        assert_eq!(resp.content_range, Some((0, 3)));
        assert_eq!(resp.linked_etag.as_deref(), Some("cafef00d"));
    }

    #[test]
    fn a_stalled_body_fails_after_the_idle_timeout_and_a_slow_one_does_not() {
        use std::io::{Read as _, Write};
        use std::net::TcpListener;

        // Sends the headers and `sent` of 4 bytes, `gap` apart, then holds on.
        fn server(sent: usize, gap: Duration) -> String {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(
                    b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-3/4\r\n\
                      Content-Length: 4\r\n\r\n",
                );
                for b in &b"GGUF"[..sent] {
                    std::thread::sleep(gap);
                    let _ = stream.write_all(&[*b]);
                }
                std::thread::sleep(Duration::from_secs(5));
            });
            base
        }
        let idle = Duration::from_millis(300);

        let source = HttpRangeSource::from_url_with_idle(server(2, Duration::ZERO), idle).unwrap();
        let started = std::time::Instant::now();
        assert!(source.fetch(0, 4).is_err());
        assert!(started.elapsed() < Duration::from_secs(3));

        // 4 bytes 200 ms apart: longer than the idle timeout in all, never idle.
        let source =
            HttpRangeSource::from_url_with_idle(server(4, Duration::from_millis(200)), idle)
                .unwrap();
        assert_eq!(source.fetch(0, 4).unwrap().bytes, b"GGUF");
    }
}
