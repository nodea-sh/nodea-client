//! A whole model file, downloaded in ranges: several at a time, resumable
//! after a stop or a restart, checked against its sha256, and refused up front
//! when the disk would fill.
//!
//! Synchronous file and network IO, like the partial downloader it shares its
//! range checks with: run it on a blocking task.

use std::collections::BTreeSet;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::partial::download::{fetch_checked, RangeSource};

/// Bytes per range request.
pub const RANGE_BYTES: u64 = 16 << 20;
/// Range requests in flight at once.
pub const PARALLEL: usize = 8;
/// Free space a download must leave on the disk.
pub const DISK_MARGIN_BYTES: u64 = 10_000_000_000;
/// Tries per range after its first, waiting 1, 2, 4, 8 then 16 s between them.
pub const RANGE_RETRIES: u32 = 5;

/// Why a whole-file download failed.
#[derive(Debug, PartialEq, Eq)]
pub enum WholeError {
    /// Downloading `remaining` more bytes would leave less than the margin
    /// out of `free`. Nothing was written.
    InsufficientDisk { remaining: u64, free: u64 },
    /// The finished file's sha256 was not the expected one; it was deleted.
    ShaMismatch { expected: String, got: String },
    /// Anything else: a range that kept failing, a changed file, IO.
    Failed(String),
}

impl std::fmt::Display for WholeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const GB: f64 = 1e9;
        match self {
            WholeError::InsufficientDisk { remaining, free } => write!(
                f,
                "Not enough disk space: the model needs {:.1} GB more and {:.1} GB is free, \
                 but {:.0} GB must stay free",
                *remaining as f64 / GB,
                *free as f64 / GB,
                DISK_MARGIN_BYTES as f64 / GB
            ),
            WholeError::ShaMismatch { expected, got } => write!(
                f,
                "The downloaded file is corrupt: sha256 {got}, expected {expected}"
            ),
            WholeError::Failed(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for WholeError {}

/// Free bytes on the file system holding `path`.
pub fn free_bytes(path: &Path) -> std::io::Result<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `c` is a valid C string and `stat` a valid out-pointer.
    if unsafe { libc::statvfs(c.as_ptr(), &mut stat) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(stat.f_bavail as u64 * stat.f_frsize as u64)
}

/// Refuse a download of `remaining` bytes into `dir` that would leave less
/// than the margin free.
pub fn check_disk(
    dir: &Path,
    remaining: u64,
    free: &dyn Fn(&Path) -> std::io::Result<u64>,
) -> Result<(), WholeError> {
    let free = free(dir).map_err(|e| WholeError::Failed(format!("free disk space: {e}")))?;
    if free.saturating_sub(remaining) < DISK_MARGIN_BYTES {
        return Err(WholeError::InsufficientDisk { remaining, free });
    }
    Ok(())
}

/// What a resumed download needs to know: which file it was, and which
/// ranges are already in the `.part`.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
struct Sidecar {
    total: u64,
    linked_etag: Option<String>,
    expected_sha256: Option<String>,
    /// Indices of the ranges fully written.
    done: BTreeSet<u64>,
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

fn load_sidecar(path: &Path) -> Option<Sidecar> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

fn save_sidecar(path: &Path, sidecar: &Sidecar) -> Result<(), WholeError> {
    let bytes = serde_json::to_vec(sidecar).map_err(|e| WholeError::Failed(e.to_string()))?;
    let tmp = with_suffix(path, ".tmp");
    std::fs::write(&tmp, bytes)
        .and_then(|_| std::fs::rename(&tmp, path))
        .map_err(|e| WholeError::Failed(format!("save {}: {e}", path.display())))
}

/// How a download runs; the defaults are the production ones.
pub struct Options<'a> {
    /// The sha256 the file must have, when the registry knows it. Without
    /// one, the source's linked ETag is used.
    pub expected_sha256: Option<String>,
    pub free_bytes: &'a (dyn Fn(&Path) -> std::io::Result<u64> + Sync),
    pub range_bytes: u64,
    pub parallel: usize,
    /// Wait before retry `n` (0-based): 1 s doubling, in production.
    pub backoff: &'a (dyn Fn(u32) -> Duration + Sync),
    /// Set to stop the download where it is, keeping what was written.
    pub stop: Option<&'a AtomicBool>,
}

fn production_backoff(n: u32) -> Duration {
    Duration::from_secs(1 << n.min(4))
}

impl Default for Options<'_> {
    fn default() -> Self {
        Self {
            expected_sha256: None,
            free_bytes: &free_bytes,
            range_bytes: RANGE_BYTES,
            parallel: PARALLEL,
            backoff: &production_backoff,
            stop: None,
        }
    }
}

/// Download all of `net` to `dest`, through `dest.part` and its sidecar
/// `dest.part.json`. A `.part` left by an earlier run of the same file is
/// resumed: only its missing ranges are fetched. `on_progress(done, total)`
/// is called once the size is known (resumed bytes count as done), then at
/// most once a second, and once at the end.
pub fn download_whole(
    net: &(dyn RangeSource + Sync),
    dest: &Path,
    options: &Options,
    on_progress: &(dyn Fn(u64, u64) + Sync),
) -> Result<(), WholeError> {
    let part = with_suffix(dest, ".part");
    let sidecar_path = with_suffix(&part, ".json");
    let dir = dest.parent().unwrap_or(Path::new("."));

    // The size and the file's identity, from a 1-byte range.
    let first = net
        .fetch(0, 1)
        .map_err(|e| WholeError::Failed(format!("Failed to start download: {e}")))?;
    let total = match (first.content_range, first.total_size) {
        (Some((0, 0)), Some(total)) if total > 0 => total,
        _ => {
            return Err(WholeError::Failed(
                "the server does not serve byte ranges".to_string(),
            ))
        }
    };
    let n_ranges = total.div_ceil(options.range_bytes);

    let resumed = load_sidecar(&sidecar_path).filter(|s| {
        s.total == total
            && s.linked_etag == first.linked_etag
            && s.expected_sha256 == options.expected_sha256
            && std::fs::metadata(&part).is_ok_and(|m| m.len() == total)
    });
    let sidecar = resumed.clone().unwrap_or(Sidecar {
        total,
        linked_etag: first.linked_etag.clone(),
        expected_sha256: options.expected_sha256.clone(),
        done: BTreeSet::new(),
    });
    let range_len = |i: u64| (total - i * options.range_bytes).min(options.range_bytes);
    let done_bytes: u64 = sidecar.done.iter().map(|&i| range_len(i)).sum();

    check_disk(dir, total - done_bytes, options.free_bytes)?;

    let file = if resumed.is_some() {
        std::fs::OpenOptions::new()
            .write(true)
            .read(true)
            .open(&part)
    } else {
        std::fs::File::create(&part).and_then(|f| f.set_len(total).map(|_| f))
    }
    .map_err(|e| WholeError::Failed(format!("Failed to create {}: {e}", part.display())))?;
    if resumed.is_none() {
        save_sidecar(&sidecar_path, &sidecar)?;
    }

    let todo: Vec<u64> = (0..n_ranges)
        .filter(|i| !sidecar.done.contains(i))
        .collect();
    let next = AtomicUsize::new(0);
    let downloaded = AtomicU64::new(done_bytes);
    let failed = AtomicBool::new(false);
    let state = Mutex::new((sidecar, Instant::now(), None::<WholeError>));
    on_progress(done_bytes, total);

    let worker = || loop {
        if failed.load(Ordering::SeqCst) || options.stop.is_some_and(|s| s.load(Ordering::SeqCst)) {
            return;
        }
        let Some(&index) = todo.get(next.fetch_add(1, Ordering::SeqCst)) else {
            return;
        };
        let start = index * options.range_bytes;
        let end = start + range_len(index);
        let mut etag = first.linked_etag.clone();
        let mut attempt = 0;
        let bytes = loop {
            match fetch_checked(net, start, end, &mut etag) {
                Ok(bytes) if etag == first.linked_etag => break Ok(bytes),
                Ok(_) => break Err("the file changed during the download".to_string()),
                Err(e) if attempt < RANGE_RETRIES => {
                    attempt += 1;
                    eprintln!("[download] bytes {start}-{end}: {e}; retry {attempt}");
                    std::thread::sleep((options.backoff)(attempt - 1));
                }
                Err(e) => break Err(format!("Download failed at bytes {start}-{end}: {e}")),
            }
        };
        let result = bytes.and_then(|b| {
            file.write_all_at(&b, start)
                .map_err(|e| format!("Failed to write to file: {e}"))
        });
        let mut st = state.lock().unwrap();
        match result {
            Ok(()) => {
                st.0.done.insert(index);
                let now = downloaded.fetch_add(end - start, Ordering::SeqCst) + (end - start);
                if st.1.elapsed() >= Duration::from_secs(1) {
                    st.1 = Instant::now();
                    if let Err(e) = save_sidecar(&sidecar_path, &st.0) {
                        st.2.get_or_insert(e);
                        failed.store(true, Ordering::SeqCst);
                    }
                    on_progress(now, total);
                }
            }
            Err(e) => {
                st.2.get_or_insert(WholeError::Failed(e));
                failed.store(true, Ordering::SeqCst);
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..options.parallel.max(1) {
            scope.spawn(worker);
        }
    });

    let (sidecar, _, error) = state.into_inner().unwrap();
    save_sidecar(&sidecar_path, &sidecar)?;
    if let Some(error) = error {
        return Err(error);
    }
    if (sidecar.done.len() as u64) < n_ranges {
        return Err(WholeError::Failed("Download stopped".to_string()));
    }
    file.sync_all()
        .map_err(|e| WholeError::Failed(format!("Failed to flush file: {e}")))?;
    drop(file);

    if let Some(expected) = options
        .expected_sha256
        .as_ref()
        .or(first.linked_etag.as_ref())
    {
        let got = sha256_file(&part)?;
        if !got.eq_ignore_ascii_case(expected) {
            let _ = std::fs::remove_file(&part);
            let _ = std::fs::remove_file(&sidecar_path);
            return Err(WholeError::ShaMismatch {
                expected: expected.clone(),
                got,
            });
        }
    }
    std::fs::rename(&part, dest)
        .map_err(|e| WholeError::Failed(format!("Failed to finalize file: {e}")))?;
    let _ = std::fs::remove_file(&sidecar_path);
    on_progress(total, total);
    Ok(())
}

fn sha256_file(path: &Path) -> Result<String, WholeError> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| WholeError::Failed(format!("open {}: {e}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| WholeError::Failed(format!("read {}: {e}", path.display())))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partial::download::RangeResponse;
    use std::sync::atomic::AtomicU32;

    /// An in-memory file served in ranges, counting requests, with faults.
    struct Net {
        bytes: Vec<u8>,
        etag: Option<String>,
        requests: Mutex<Vec<(u64, u64)>>,
        in_flight: AtomicU32,
        max_in_flight: AtomicU32,
        /// Ranges starting here fail this many times.
        fail: Mutex<Vec<(u64, u32)>>,
    }

    impl Net {
        fn new(bytes: Vec<u8>) -> Self {
            let etag = Some(sha256_hex(&bytes));
            Self {
                bytes,
                etag,
                requests: Mutex::default(),
                in_flight: AtomicU32::new(0),
                max_in_flight: AtomicU32::new(0),
                fail: Mutex::default(),
            }
        }
        fn data_requests(&self) -> Vec<(u64, u64)> {
            let mut r: Vec<_> = self
                .requests
                .lock()
                .unwrap()
                .iter()
                .copied()
                .filter(|&(s, e)| (s, e) != (0, 1))
                .collect();
            r.sort();
            r
        }
    }

    impl RangeSource for Net {
        fn fetch(&self, start: u64, end: u64) -> Result<RangeResponse, String> {
            let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(5));
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            self.requests.lock().unwrap().push((start, end));
            let mut fail = self.fail.lock().unwrap();
            if let Some(f) = fail.iter_mut().find(|(s, n)| *s == start && *n > 0) {
                f.1 -= 1;
                return Err("connection reset".into());
            }
            let total = self.bytes.len() as u64;
            let end = end.min(total);
            Ok(RangeResponse {
                bytes: self.bytes[start as usize..end as usize].to_vec(),
                content_range: Some((start, end - 1)),
                total_size: Some(total),
                linked_etag: self.etag.clone(),
            })
        }
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    fn file(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 31 % 251) as u8).collect()
    }

    fn plenty(_: &Path) -> std::io::Result<u64> {
        Ok(100 * DISK_MARGIN_BYTES)
    }

    fn no_wait(_: u32) -> Duration {
        Duration::ZERO
    }

    fn options<'a>() -> Options<'a> {
        Options {
            free_bytes: &plenty,
            range_bytes: 1000,
            parallel: 4,
            backoff: &no_wait,
            ..Options::default()
        }
    }

    #[test]
    fn a_file_arrives_in_ranges_several_at_a_time() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        let net = Net::new(file(10_500));

        download_whole(&net, &dest, &options(), &|_, _| {}).unwrap();

        assert_eq!(std::fs::read(&dest).unwrap(), net.bytes);
        assert_eq!(net.data_requests().len(), 11);
        assert!(net.max_in_flight.load(Ordering::SeqCst) > 1);
        assert!(!with_suffix(&dest, ".part").exists());
        assert!(!with_suffix(&dest, ".part.json").exists());
    }

    #[test]
    fn a_failing_range_is_retried_then_gives_up() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        let net = Net::new(file(5000));
        net.fail.lock().unwrap().push((2000, RANGE_RETRIES));
        download_whole(&net, &dest, &options(), &|_, _| {}).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), net.bytes);

        let dest = dir.path().join("n.gguf");
        let net = Net::new(file(5000));
        net.fail.lock().unwrap().push((2000, RANGE_RETRIES + 1));
        let err = download_whole(&net, &dest, &options(), &|_, _| {}).unwrap_err();
        assert!(err.to_string().contains("bytes 2000-3000"), "{err}");
        assert!(!dest.exists());
    }

    #[test]
    fn a_stopped_download_resumes_with_only_the_missing_ranges() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("r.gguf");
        let net = Net::new(file(20_000));
        let half = AtomicBool::new(false);
        let opts = Options {
            parallel: 1,
            stop: Some(&half),
            ..options()
        };
        let calls = AtomicU32::new(0);
        let watcher = || {
            while net.data_requests().len() < 10 {
                std::thread::sleep(Duration::from_millis(1));
            }
            half.store(true, Ordering::SeqCst);
        };
        std::thread::scope(|s| {
            s.spawn(watcher);
            let err = download_whole(&net, &dest, &opts, &|_, _| {
                calls.fetch_add(1, Ordering::SeqCst);
            })
            .unwrap_err();
            assert!(err.to_string().contains("stopped"), "{err}");
        });
        let fetched = net.data_requests();
        assert!(fetched.len() >= 10 && fetched.len() < 20, "{fetched:?}");
        assert!(!dest.exists());

        let resumed_from = AtomicU64::new(u64::MAX);
        let net2 = Net::new(file(20_000));
        download_whole(&net2, &dest, &options(), &|done, _| {
            resumed_from.fetch_min(done, Ordering::SeqCst);
        })
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), net2.bytes);
        let again = net2.data_requests();
        assert_eq!(again.len(), 20 - fetched.len());
        assert!(again.iter().all(|r| !fetched.contains(r)));
        assert_eq!(
            resumed_from.load(Ordering::SeqCst),
            1000 * fetched.len() as u64
        );
    }

    #[test]
    fn a_wrong_sha256_deletes_the_download() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        let net = Net::new(file(3000));
        let opts = Options {
            expected_sha256: Some("00".repeat(32)),
            ..options()
        };
        let err = download_whole(&net, &dest, &opts, &|_, _| {}).unwrap_err();
        assert!(matches!(err, WholeError::ShaMismatch { .. }), "{err}");
        assert!(!dest.exists());
        assert!(!with_suffix(&dest, ".part").exists());

        let opts = Options {
            expected_sha256: Some(sha256_hex(&net.bytes)),
            ..options()
        };
        download_whole(&net, &dest, &opts, &|_, _| {}).unwrap();
        assert!(dest.exists());
    }

    #[test]
    fn a_corrupt_range_fails_the_etag_check() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        let mut net = Net::new(file(3000));
        net.bytes[1500] ^= 0xff; // served bytes differ from the ETag's file
        let err = download_whole(&net, &dest, &options(), &|_, _| {}).unwrap_err();
        assert!(matches!(err, WholeError::ShaMismatch { .. }), "{err}");
        assert!(!dest.exists());
    }

    #[test]
    fn a_download_that_would_fill_the_disk_is_refused_before_any_data() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        let net = Net::new(file(3000));
        let tight = |_: &Path| Ok(DISK_MARGIN_BYTES + 2999);
        let opts = Options {
            free_bytes: &tight,
            ..options()
        };
        let err = download_whole(&net, &dest, &opts, &|_, _| {}).unwrap_err();
        assert_eq!(
            err,
            WholeError::InsufficientDisk {
                remaining: 3000,
                free: DISK_MARGIN_BYTES + 2999
            }
        );
        assert!(net.data_requests().is_empty());
        assert!(!with_suffix(&dest, ".part").exists());

        let enough = |_: &Path| Ok(DISK_MARGIN_BYTES + 3000);
        let opts = Options {
            free_bytes: &enough,
            ..options()
        };
        download_whole(&net, &dest, &opts, &|_, _| {}).unwrap();
    }

    #[test]
    fn a_server_without_ranges_is_refused() {
        struct Whole;
        impl RangeSource for Whole {
            fn fetch(&self, _: u64, _: u64) -> Result<RangeResponse, String> {
                Ok(RangeResponse {
                    bytes: vec![0; 2],
                    content_range: None,
                    total_size: None,
                    linked_etag: None,
                })
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let err =
            download_whole(&Whole, &dir.path().join("m.gguf"), &options(), &|_, _| {}).unwrap_err();
        assert!(err.to_string().contains("byte ranges"), "{err}");
    }

    #[test]
    fn free_bytes_reads_the_file_system() {
        let dir = tempfile::tempdir().unwrap();
        assert!(free_bytes(dir.path()).unwrap() > 0);
    }
}
