//! Range-downloading a partial GGUF (§9.3, §9.4).
//!
//! The flow: fetch the whole file's header by doubling HTTP Range requests,
//! parse it, plan the byte ranges of the tensors this device's range keeps,
//! stream them into a `.part` with a resume sidecar, verify (§9.4), then rename
//! into place. Reuse of a local whole or overlapping partial is handled first,
//! so the network only fetches what is missing.
//!
//! All HTTP goes through a `RangeSource`, so the contract/unit tests drive the
//! exact same code against a local range server.

use std::collections::BTreeSet;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::gguf::{
    self, build_header_image, merged_kv, pack_offsets, read_header, Header, NodeaKeys, TensorInfo,
};
use super::roles::{has_output_weight, role_of, role_tensors};
use super::writer::{part_file, PartialPlan};

/// The most one request asks for. A response is held in memory and has one
/// timeout, and a single tensor can be over 10 GB.
const MAX_REQUEST_BYTES: u64 = 64 << 20;

/// A contiguous HTTP byte range `[start, end)` into the source file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteRange {
    pub start: u64,
    pub end: u64,
}

impl ByteRange {
    pub fn len(&self) -> u64 {
        self.end - self.start
    }
    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }
}

/// One range response: its bytes and the headers §9.4 checks.
pub struct RangeResponse {
    pub bytes: Vec<u8>,
    /// `Content-Range`'s `start-end` (inclusive end), parsed. `None` if absent.
    pub content_range: Option<(u64, u64)>,
    /// The whole file's total size from `Content-Range`'s `/{total}`, needed to
    /// size the last tensor (whose byte length runs to the file's end).
    pub total_size: Option<u64>,
    /// `X-Linked-Etag`: the whole file's sha256, same on every response.
    pub linked_etag: Option<String>,
}

/// Something bytes can be range-read from: HF over HTTP in production, a local
/// server or an in-memory file in tests.
pub trait RangeSource {
    /// Fetch `[start, end)` (end exclusive). Implementations should request the
    /// HTTP range `start-(end-1)` inclusive.
    fn fetch(&self, start: u64, end: u64) -> Result<RangeResponse, String>;

    /// `fetch`, calling `on_bytes(n)` as body bytes arrive, so progress can
    /// move within a range. The default reports them all at the end.
    fn fetch_counted(
        &self,
        start: u64,
        end: u64,
        on_bytes: &dyn Fn(u64),
    ) -> Result<RangeResponse, String> {
        let resp = self.fetch(start, end)?;
        on_bytes(resp.bytes.len() as u64);
        Ok(resp)
    }
}

/// The integrity failures §9.4 guards against.
#[derive(Debug)]
pub enum DownloadError {
    /// A range response's `X-Linked-Etag` differed from the first — a different
    /// file mid-download.
    EtagMismatch { expected: String, got: String },
    /// The source file's known sha256 did not match the ETag.
    SourceShaMismatch { expected: String, got: String },
    /// A `Content-Range` header was missing or did not match the request.
    BadContentRange(String),
    /// The received length did not equal the requested length.
    ShortRead { want: u64, got: u64 },
    /// `nodea.source.header_sha256` of the written header differed from the
    /// header bytes actually fetched.
    HeaderHashMismatch,
    /// A transport or IO failure.
    Io(String),
    /// The header could not be parsed, or a planned tensor was missing.
    Plan(String),
}

impl std::fmt::Display for DownloadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DownloadError::EtagMismatch { expected, got } => {
                write!(
                    f,
                    "the file changed mid-download: X-Linked-Etag {got} != {expected}"
                )
            }
            DownloadError::SourceShaMismatch { expected, got } => {
                write!(f, "source sha256 {got} != registry {expected}")
            }
            DownloadError::BadContentRange(m) => write!(f, "bad Content-Range: {m}"),
            DownloadError::ShortRead { want, got } => {
                write!(f, "short read: wanted {want} bytes, got {got}")
            }
            DownloadError::HeaderHashMismatch => write!(f, "header hash mismatch"),
            DownloadError::Io(m) => write!(f, "io: {m}"),
            DownloadError::Plan(m) => write!(f, "plan: {m}"),
        }
    }
}

impl std::error::Error for DownloadError {}

/// Fetch and parse the GGUF header by doubling the range until it parses
/// (PR #42's `fetch_header`). Returns the parsed header, the raw header bytes
/// (through `data_offset`), and the linked ETag seen.
pub fn fetch_header(
    source: &dyn RangeSource,
    initial: u64,
    max: u64,
) -> Result<(Header, Vec<u8>, Option<String>), DownloadError> {
    let mut len = initial.max(1);
    let mut etag = None;
    let mut total_size = None;
    loop {
        let resp = source.fetch(0, len).map_err(DownloadError::Io)?;
        if etag.is_none() {
            etag = resp.linked_etag.clone();
        }
        if total_size.is_none() {
            total_size = resp.total_size;
        }
        // The header parses once we have at least through its data_offset.
        match gguf::read_header_from(&resp.bytes[..]) {
            Ok(mut header) => {
                if header.data_offset <= resp.bytes.len() as u64 {
                    // Size the tensors against the *whole* file length (from the
                    // Content-Range total), so the last tensor's byte length runs
                    // to the true file end, not the fetched window.
                    let file_len = total_size.ok_or_else(|| {
                        DownloadError::Plan("no Content-Range total to size tensors".into())
                    })?;
                    gguf::fill_tensor_sizes(&mut header, file_len);
                    let header_bytes = resp.bytes[..header.data_offset as usize].to_vec();
                    return Ok((header, header_bytes, etag));
                }
                // Parsed but we do not yet hold the full header region; grow.
            }
            Err(_) => { /* not enough bytes yet; grow. */ }
        }
        if len >= max {
            return Err(DownloadError::Plan(format!(
                "header did not parse within {max} bytes"
            )));
        }
        len = (len * 2).min(max);
    }
}

/// The byte ranges of the tensors a `[start, end)` slice keeps, merged into
/// contiguous runs (§9.3 step 2: usually 1–3 requests). Each run maps to the
/// source file's *absolute* byte offsets.
pub fn plan_slice(header: &Header, start: u32, end: u32) -> Result<Vec<ByteRange>, DownloadError> {
    let n_layer = header
        .n_layer()
        .ok_or_else(|| DownloadError::Plan("no block_count".into()))?;
    if start >= end || end > n_layer {
        return Err(DownloadError::Plan(format!(
            "[{start}, {end}) for {n_layer} layers"
        )));
    }
    let role = role_of(start, end, n_layer);
    let names = role_tensors(
        &header.tensors,
        start,
        end,
        role,
        has_output_weight(header),
        header.arch(),
    );

    let mut ranges = Vec::new();
    for name in &names {
        let t = header
            .tensor(name)
            .ok_or_else(|| DownloadError::Plan(format!("missing tensor {name}")))?;
        let abs = header.data_offset + t.offset;
        ranges.push(ByteRange {
            start: abs,
            end: abs + t.n_bytes,
        });
    }
    Ok(merge_ranges(ranges))
}

/// Sort and coalesce adjacent/overlapping ranges into contiguous runs.
fn merge_ranges(mut ranges: Vec<ByteRange>) -> Vec<ByteRange> {
    ranges.retain(|r| !r.is_empty());
    ranges.sort_by_key(|r| r.start);
    let mut merged: Vec<ByteRange> = Vec::new();
    for r in ranges {
        match merged.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => merged.push(r),
        }
    }
    merged
}

/// The resume sidecar: which planned ranges have already been written into the
/// `.part`. Keyed by the range's `start`, which is unique within a plan.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Sidecar {
    /// Starts (absolute source offsets) of the ranges fully written.
    pub done: BTreeSet<u64>,
    /// The tensor being written, as `(start, bytes written)`.
    #[serde(default)]
    pub partial: Option<(u64, u64)>,
    /// The linked ETag locked in on the first response, so a resumed download
    /// rejects a changed file.
    pub linked_etag: Option<String>,
}

fn sidecar_path(part: &Path) -> PathBuf {
    let mut s = part.as_os_str().to_os_string();
    s.push(".json");
    PathBuf::from(s)
}

fn load_sidecar(part: &Path) -> Sidecar {
    let path = sidecar_path(part);
    std::fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

fn save_sidecar(part: &Path, sidecar: &Sidecar) -> Result<(), DownloadError> {
    let path = sidecar_path(part);
    let bytes = serde_json::to_vec(sidecar).map_err(|e| DownloadError::Io(e.to_string()))?;
    std::fs::write(path, bytes).map_err(|e| DownloadError::Io(e.to_string()))
}

/// Build the partial's write plan and the `.part` layout: where in the `.part`
/// file each source byte-range lands. The header image comes first; then each
/// kept tensor at its packed, aligned offset.
struct PartLayout {
    plan: PartialPlan,
    /// Absolute offset in the `.part` of the data section.
    data_start: u64,
}

fn build_plan(
    header: &Header,
    start: u32,
    end: u32,
    nodea: &NodeaKeys,
) -> Result<PartLayout, DownloadError> {
    let n_layer = header
        .n_layer()
        .ok_or_else(|| DownloadError::Plan("no block_count".into()))?;
    let role = role_of(start, end, n_layer);
    let names = role_tensors(
        &header.tensors,
        start,
        end,
        role,
        has_output_weight(header),
        header.arch(),
    );
    let mut kept_infos: Vec<TensorInfo> = Vec::new();
    for name in &names {
        let t = header
            .tensor(name)
            .ok_or_else(|| DownloadError::Plan(format!("missing tensor {name}")))?;
        kept_infos.push(t.clone());
    }
    let (kept, _) = pack_offsets(&kept_infos, header.alignment);
    let kv = merged_kv(&header.kv, nodea);
    let image = build_header_image(&kv, &kept, header.alignment);
    let data_start = image.len() as u64;
    Ok(PartLayout {
        plan: PartialPlan {
            kv,
            kept,
            alignment: header.alignment,
            role,
        },
        data_start,
    })
}

/// Everything the download needs about the source file.
pub struct Source<'a> {
    pub net: &'a dyn RangeSource,
    pub repo: String,
    pub revision: String,
    pub filename: String,
    /// The registry's sha256 for the whole file, if known (§9.4 step 5).
    pub expected_file_sha256: Option<String>,
}

/// Download the `[start, end)` partial of `source` into `dest_path`. Reuses a
/// local whole or overlapping partial listed in `local` first, fetching only
/// the missing tensor bytes. Writes `dest_path.part` + sidecar, verifies, and
/// renames into place.
pub fn download_partial(
    source: &Source,
    start: u32,
    end: u32,
    dest_path: &Path,
    local: &[PathBuf],
) -> Result<(), DownloadError> {
    download_partial_with_progress(source, start, end, dest_path, local, &mut |_, _| {})
}

/// [`download_partial`], reporting `(done_bytes, total_bytes)` of this part's
/// tensor data as it is written - the size of this device's share, not of
/// the whole model. Called once the plan is known (resumed bytes count as
/// done) and after every request.
pub fn download_partial_with_progress(
    source: &Source,
    start: u32,
    end: u32,
    dest_path: &Path,
    local: &[PathBuf],
    on_progress: &mut dyn FnMut(u64, u64),
) -> Result<(), DownloadError> {
    download_in_requests(
        source,
        start,
        end,
        dest_path,
        local,
        MAX_REQUEST_BYTES,
        on_progress,
    )
}

fn download_in_requests(
    source: &Source,
    start: u32,
    end: u32,
    dest_path: &Path,
    local: &[PathBuf],
    max_request: u64,
    on_progress: &mut dyn FnMut(u64, u64),
) -> Result<(), DownloadError> {
    // 1. Header.
    let (header, header_bytes, etag) = fetch_header(source.net, 1 << 20, 64 << 20)?;

    // ETag vs the registry sha256, when known.
    if let (Some(expected), Some(got)) = (&source.expected_file_sha256, &etag) {
        if expected != got {
            return Err(DownloadError::SourceShaMismatch {
                expected: expected.clone(),
                got: got.clone(),
            });
        }
    }

    let header_sha256 = sha256_hex(&header_bytes);
    let nodea = NodeaKeys {
        layer_start: start,
        layer_end: end,
        source_repo: source.repo.clone(),
        source_revision: source.revision.clone(),
        source_filename: source.filename.clone(),
        source_header_sha256: header_sha256.clone(),
        source_file_sha256: etag.clone().unwrap_or_default(),
    };

    let layout = build_plan(&header, start, end, &nodea)?;
    let part = part_file(dest_path);

    // 2. Which kept-tensor bytes a local whole/partial file can supply.
    let reuse = plan_reuse(&header, &layout.plan, start, end, local)?;

    // 3. Write the header image and fill the data section (from reuse + net).
    write_part(
        source,
        &header,
        &layout,
        &part,
        &reuse,
        max_request,
        on_progress,
    )?;

    // 4. Verify the written header hash matches what we fetched (§9.4 step 4).
    let written = read_header(&part).map_err(|e| DownloadError::Io(e.to_string()))?;
    if written.get_str("nodea.source.header_sha256") != Some(header_sha256.as_str()) {
        return Err(DownloadError::HeaderHashMismatch);
    }

    // 5. Rename into place, drop the sidecar.
    std::fs::rename(&part, dest_path).map_err(|e| DownloadError::Io(e.to_string()))?;
    let _ = std::fs::remove_file(sidecar_path(&part));
    Ok(())
}

/// For each kept tensor, where (if anywhere) a local file already holds its
/// bytes. Indexed by the kept-tensor index.
struct Reuse {
    /// `Some((path, src_offset))` to read this tensor's bytes from a local file
    /// instead of the network, or `None` to fetch it.
    from_local: Vec<Option<(PathBuf, u64)>>,
}

/// Find local whole/overlapping-partial files that already hold some of the
/// kept tensors, so the download fetches only what is missing (§9.3 reuse).
fn plan_reuse(
    header: &Header,
    plan: &PartialPlan,
    _start: u32,
    _end: u32,
    local: &[PathBuf],
) -> Result<Reuse, DownloadError> {
    let mut from_local = vec![None; plan.kept.len()];
    for path in local {
        let Ok(local_header) = read_header(path) else {
            continue;
        };
        // Only reuse a file of the same model: same block_count and the tensor
        // bytes must be interchangeable (same names, same sizes).
        if local_header.n_layer() != header.n_layer() {
            continue;
        }
        for (i, k) in plan.kept.iter().enumerate() {
            if from_local[i].is_some() {
                continue;
            }
            if let Some(t) = local_header.tensor(&k.info.name) {
                if t.n_bytes == k.info.n_bytes {
                    from_local[i] = Some((path.clone(), local_header.data_offset + t.offset));
                }
            }
        }
    }
    Ok(Reuse { from_local })
}

/// Write the `.part`: header image, then every kept tensor's bytes, from a
/// local file when `reuse` supplies it and from the network otherwise. Resume
/// uses the sidecar so an interrupted download refetches only missing ranges.
fn write_part(
    source: &Source,
    _header: &Header,
    layout: &PartLayout,
    part: &Path,
    reuse: &Reuse,
    max_request: u64,
    on_progress: &mut dyn FnMut(u64, u64),
) -> Result<(), DownloadError> {
    let mut sidecar = load_sidecar(part);

    // A fresh download starts the .part over. So does one for a different file,
    // or one that an older version laid out differently: its tensors are at
    // other offsets.
    let image = build_header_image(&layout.plan.kv, &layout.plan.kept, layout.plan.alignment);
    let fresh = !starts_with(part, &image)
        || sidecar
            .linked_etag
            .as_ref()
            .zip(source.expected_file_sha256.as_ref())
            .is_some_and(|(a, b)| a != b);
    if fresh {
        sidecar = Sidecar::default();
    }

    let mut file = open_part(part, fresh, &image)?;

    let total: u64 = layout.plan.kept.iter().map(|k| k.info.n_bytes).sum();
    let mut done: u64 = layout
        .plan
        .kept
        .iter()
        .filter(|k| !fresh && sidecar.done.contains(&(layout.data_start + k.new_offset)))
        .map(|k| k.info.n_bytes)
        .sum();
    done += sidecar.partial.map_or(0, |(_, written)| written);
    on_progress(done, total);

    for (i, k) in layout.plan.kept.iter().enumerate() {
        let dest = layout.data_start + k.new_offset;
        // Already written in a prior run? (keyed by dest offset).
        if !fresh && sidecar.done.contains(&dest) {
            continue;
        }
        file.seek(SeekFrom::Start(dest))
            .map_err(|e| DownloadError::Io(e.to_string()))?;
        match &reuse.from_local[i] {
            Some((local_path, src_offset)) => {
                let mut src = std::fs::File::open(local_path)
                    .map_err(|e| DownloadError::Io(e.to_string()))?;
                gguf::copy_tensor_bytes(&mut src, *src_offset, k.info.n_bytes, &mut file)
                    .map_err(|e| DownloadError::Io(e.to_string()))?;
                done += k.info.n_bytes;
            }
            None => {
                let abs = source_abs_offset(_header, &k.info);
                let mut written = match sidecar.partial {
                    Some((start, written)) if start == dest => written,
                    _ => 0,
                };
                file.seek(SeekFrom::Start(dest + written))
                    .map_err(|e| DownloadError::Io(e.to_string()))?;
                while written < k.info.n_bytes {
                    let len = max_request.min(k.info.n_bytes - written);
                    let bytes = fetch_checked(
                        source.net,
                        abs + written,
                        abs + written + len,
                        &mut sidecar.linked_etag,
                        &|_| {},
                    )?;
                    file.write_all(&bytes)
                        .map_err(|e| DownloadError::Io(e.to_string()))?;
                    written += len;
                    done += len;
                    if written < k.info.n_bytes {
                        sidecar.partial = Some((dest, written));
                        save_sidecar(part, &sidecar)?;
                        on_progress(done, total);
                    }
                }
            }
        }
        sidecar.partial = None;
        sidecar.done.insert(dest);
        // Persist resume progress after each range.
        file.flush().map_err(|e| DownloadError::Io(e.to_string()))?;
        save_sidecar(part, &sidecar)?;
        on_progress(done, total);
    }
    file.flush().map_err(|e| DownloadError::Io(e.to_string()))?;
    Ok(())
}

fn source_abs_offset(header: &Header, info: &TensorInfo) -> u64 {
    header.data_offset + info.offset
}

fn starts_with(path: &Path, image: &[u8]) -> bool {
    let mut start = vec![0; image.len()];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut start))
        .is_ok_and(|()| start == image)
}

fn open_part(part: &Path, fresh: bool, image: &[u8]) -> Result<std::fs::File, DownloadError> {
    if fresh {
        let mut f = std::fs::File::create(part).map_err(|e| DownloadError::Io(e.to_string()))?;
        // Write the header image up front; tensors are seeked into place after.
        f.write_all(image)
            .map_err(|e| DownloadError::Io(e.to_string()))?;
        Ok(f)
    } else {
        std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(part)
            .map_err(|e| DownloadError::Io(e.to_string()))
    }
}

/// Fetch `[start, end)`, checking the ETag, Content-Range and length (§9.4).
pub(crate) fn fetch_checked(
    net: &dyn RangeSource,
    start: u64,
    end: u64,
    linked_etag: &mut Option<String>,
    on_bytes: &dyn Fn(u64),
) -> Result<Vec<u8>, DownloadError> {
    let want = end - start;
    let resp = net
        .fetch_counted(start, end, on_bytes)
        .map_err(DownloadError::Io)?;

    // X-Linked-Etag must be the same file across every request.
    if let Some(got) = &resp.linked_etag {
        match linked_etag {
            Some(expected) if expected != got => {
                return Err(DownloadError::EtagMismatch {
                    expected: expected.clone(),
                    got: got.clone(),
                })
            }
            None => *linked_etag = Some(got.clone()),
            _ => {}
        }
    }

    // Content-Range must be exactly the requested window (inclusive end).
    match resp.content_range {
        Some((s, e)) if s == start && e + 1 == end => {}
        other => {
            return Err(DownloadError::BadContentRange(format!(
                "wanted {}-{}, got {:?}",
                start,
                end - 1,
                other
            )))
        }
    }

    if resp.bytes.len() as u64 != want {
        return Err(DownloadError::ShortRead {
            want,
            got: resp.bytes.len() as u64,
        });
    }
    Ok(resp.bytes)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partial::gguf::{build_header_image, pack_offsets, read_header, ArrayValue, Value};
    use crate::partial::naming::{partial_file_name, NameRange};
    use std::sync::Mutex;

    fn tinfo(name: &str, n: u64) -> TensorInfo {
        TensorInfo {
            name: name.to_string(),
            dims: vec![n],
            ggml_type: 0,
            offset: 0,
            n_bytes: n,
        }
    }

    /// A whole-model GGUF image (tied: token_embd + N layers + output_norm),
    /// each tensor filled with a byte unique to its index.
    fn whole_image(arch: &str, n_layer: u32) -> Vec<u8> {
        let kv = vec![
            (
                "general.architecture".to_string(),
                Value::String(arch.into()),
            ),
            (format!("{arch}.block_count"), Value::U32(n_layer)),
            ("general.alignment".to_string(), Value::U32(32)),
            (
                "tokenizer.ggml.tokens".to_string(),
                Value::Array(ArrayValue::String(vec!["a".into()])),
            ),
        ];
        let mut infos = vec![tinfo("token_embd.weight", 64)];
        for i in 0..n_layer {
            infos.push(tinfo(&format!("blk.{i}.w"), 96));
        }
        infos.push(tinfo("output_norm.weight", 32));
        let (kept, data_len) = pack_offsets(&infos, 32);
        let mut image = build_header_image(&kv, &kept, 32);
        let data_start = image.len();
        image.resize(image.len() + data_len as usize, 0);
        for (i, k) in kept.iter().enumerate() {
            let s = data_start + k.new_offset as usize;
            for b in &mut image[s..s + k.info.n_bytes as usize] {
                *b = (i + 1) as u8;
            }
        }
        image
    }

    /// An in-memory range source over a byte image, recording the ranges it was
    /// asked for and serving a configurable ETag.
    struct MemSource {
        bytes: Vec<u8>,
        etag: Option<String>,
        /// Overrides for fault injection, by request start offset.
        wrong_content_range_at: Option<u64>,
        etag_flip_after: Mutex<usize>,
        requests: Mutex<Vec<(u64, u64)>>,
    }

    impl MemSource {
        fn new(bytes: Vec<u8>) -> Self {
            Self {
                bytes,
                etag: Some("etag-abc".into()),
                wrong_content_range_at: None,
                etag_flip_after: Mutex::new(usize::MAX),
                requests: Mutex::new(Vec::new()),
            }
        }
    }

    impl RangeSource for MemSource {
        fn fetch(&self, start: u64, end: u64) -> Result<RangeResponse, String> {
            self.requests.lock().unwrap().push((start, end));
            let end = end.min(self.bytes.len() as u64);
            let bytes = self.bytes[start as usize..end as usize].to_vec();
            let mut etag = self.etag.clone();
            {
                let mut n = self.etag_flip_after.lock().unwrap();
                if *n == 0 {
                    etag = Some("etag-changed".into());
                }
                *n = n.saturating_sub(1);
            }
            let content_range = if Some(start) == self.wrong_content_range_at {
                Some((start + 1, end)) // deliberately off by one
            } else {
                Some((start, end.saturating_sub(1)))
            };
            Ok(RangeResponse {
                bytes,
                content_range,
                total_size: Some(self.bytes.len() as u64),
                linked_etag: etag,
            })
        }
    }

    fn src<'a>(net: &'a MemSource, sha: Option<&str>) -> Source<'a> {
        Source {
            net,
            repo: "owner/M-GGUF".into(),
            revision: "rev123".into(),
            filename: "M.gguf".into(),
            expected_file_sha256: sha.map(str::to_string),
        }
    }

    #[test]
    fn fetch_header_doubles_until_it_parses() {
        let image = whole_image("llama", 8);
        let net = MemSource::new(image.clone());
        // Start tiny so it must double several times.
        let (header, bytes, etag) = fetch_header(&net, 16, 1 << 20).unwrap();
        assert_eq!(header.block_count(), Some(8));
        assert_eq!(etag.as_deref(), Some("etag-abc"));
        assert_eq!(bytes.len() as u64, header.data_offset);
        // It grew by doubling, so more than one request was made.
        assert!(net.requests.lock().unwrap().len() > 1);
    }

    #[test]
    fn plan_slice_is_contiguous_runs() {
        let image = whole_image("llama", 8);
        let header = {
            let net = MemSource::new(image.clone());
            fetch_header(&net, 1 << 20, 1 << 20).unwrap().0
        };
        // A head keeps token_embd + blk.0..blk.3 (contiguous), but NOT the tail's
        // output_norm (§9.1), so the plan coalesces to a single leading run.
        let ranges = plan_slice(&header, 0, 4).unwrap();
        assert!(!ranges.is_empty());
        assert!(ranges.len() <= 2, "head plan should coalesce: {ranges:?}");
        // The total planned bytes equal the kept tensors' bytes.
        let planned: u64 = ranges.iter().map(|r| r.len()).sum();
        let kept: u64 = [
            "token_embd.weight",
            "blk.0.w",
            "blk.1.w",
            "blk.2.w",
            "blk.3.w",
        ]
        .iter()
        .map(|n| header.tensor(n).unwrap().n_bytes)
        .sum();
        assert_eq!(planned, kept);
    }

    #[test]
    fn downloads_a_head_partial_that_reloads() {
        let dir = tempfile::tempdir().unwrap();
        let image = whole_image("llama", 8);
        let net = MemSource::new(image);
        let name = partial_file_name("M", NameRange::from_half_open(0, 4, 8));
        let dest = dir.path().join(name);

        download_partial(&src(&net, None), 0, 4, &dest, &[]).unwrap();

        let header = read_header(&dest).unwrap();
        assert_eq!(gguf::nodea_layer_range(&header), Some((0, 4)));
        assert!(header.tensor("token_embd.weight").is_some());
        assert!(header.tensor("blk.3.w").is_some());
        assert!(header.tensor("blk.4.w").is_none());
        assert_eq!(header.get_str("nodea.source.revision"), Some("rev123"));
        assert_eq!(header.get_str("nodea.source.file_sha256"), Some("etag-abc"));
        // The .part and sidecar are gone after a clean finish.
        assert!(!part_file(&dest).exists());
        assert!(!dest.with_extension("gguf.part.json").exists());
    }

    #[test]
    fn etag_mismatch_mid_download_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let image = whole_image("llama", 8);
        let mut net = MemSource::new(image);
        // Flip the ETag after the header + first tensor range.
        *net.etag_flip_after.get_mut().unwrap() = 2;
        let dest = dir.path().join("M.layers-0-3-of-8.gguf");
        let err = download_partial(&src(&net, None), 0, 4, &dest, &[]).unwrap_err();
        assert!(matches!(err, DownloadError::EtagMismatch { .. }), "{err}");
        assert!(!dest.exists(), "a failed download left a file in place");
    }

    #[test]
    fn source_sha_mismatch_against_the_registry_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let net = MemSource::new(whole_image("llama", 8));
        let dest = dir.path().join("M.layers-0-3-of-8.gguf");
        let err = download_partial(&src(&net, Some("not-the-etag")), 0, 4, &dest, &[]).unwrap_err();
        assert!(
            matches!(err, DownloadError::SourceShaMismatch { .. }),
            "{err}"
        );
    }

    #[test]
    fn wrong_content_range_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let mut net = MemSource::new(whole_image("llama", 8));
        // Make the first *tensor* fetch (after the header) report a bad range.
        // The header fetch is [0, _); the first tensor fetch starts at
        // token_embd's absolute offset, which is the data_offset.
        let header = {
            let probe = MemSource::new(net.bytes.clone());
            fetch_header(&probe, 1 << 20, 1 << 20).unwrap().0
        };
        net.wrong_content_range_at = Some(header.data_offset);
        let dest = dir.path().join("M.layers-0-3-of-8.gguf");
        let err = download_partial(&src(&net, None), 0, 4, &dest, &[]).unwrap_err();
        assert!(matches!(err, DownloadError::BadContentRange(_)), "{err}");
    }

    #[test]
    fn resume_refetches_only_missing_ranges() {
        let dir = tempfile::tempdir().unwrap();
        let image = whole_image("llama", 8);

        // First attempt: fail partway by flipping the ETag after 2 fetches.
        let mut net1 = MemSource::new(image.clone());
        *net1.etag_flip_after.get_mut().unwrap() = 2;
        let dest = dir.path().join("M.layers-0-3-of-8.gguf");
        let _ = download_partial(&src(&net1, None), 0, 4, &dest, &[]).unwrap_err();
        // The .part and sidecar survive a failed attempt for resume.
        let part = part_file(&dest);
        assert!(part.exists(), "a failed download kept no .part for resume");

        // Second attempt with a healthy source resumes and completes.
        let net2 = MemSource::new(image);
        download_partial(&src(&net2, None), 0, 4, &dest, &[]).unwrap();
        let header = read_header(&dest).unwrap();
        assert!(header.tensor("blk.3.w").is_some());
        // The resume refetched fewer-or-equal tensor ranges than a cold run's
        // kept count, because the healthy run reused the ranges already on disk.
        let n_tensor_fetches = net2
            .requests
            .lock()
            .unwrap()
            .iter()
            .filter(|(s, _)| *s >= header.data_offset) // tensor, not header
            .count();
        assert!(
            n_tensor_fetches < 5,
            "resume refetched everything: {n_tensor_fetches}"
        );
    }

    /// One tensor can be over 10 GB: too much to hold in memory or to fetch
    /// again from the start after a failure.
    #[test]
    fn a_large_tensor_is_fetched_and_resumed_in_bounded_requests() {
        let dir = tempfile::tempdir().unwrap();
        let image = whole_image("llama", 8);
        let cold = dir.path().join("cold.gguf");
        download_partial(&src(&MemSource::new(image.clone()), None), 0, 4, &cold, &[]).unwrap();
        let run = |net: &MemSource, dest: &Path, seen: &mut Vec<u64>| {
            download_in_requests(&src(net, None), 0, 4, dest, &[], 40, &mut |d, _| {
                seen.push(d)
            })
        };

        // token_embd (64 bytes) takes two requests and each layer (96) three.
        // The header is one; the fifth tensor request, inside blk.0, fails.
        let mut net = MemSource::new(image.clone());
        *net.etag_flip_after.get_mut().unwrap() = 5;
        let dest = dir.path().join("M.layers-0-3-of-8.gguf");
        let mut seen = Vec::new();
        run(&net, &dest, &mut seen).unwrap_err();
        assert_eq!(seen, [0, 40, 64, 104, 144]);

        let net = MemSource::new(image);
        let mut seen = Vec::new();
        run(&net, &dest, &mut seen).unwrap();
        assert_eq!(seen[..2], [144, 160], "resumes inside the tensor");
        assert_eq!(seen.last(), Some(&(64 + 4 * 96)));
        let requests = net.requests.lock().unwrap();
        assert!(requests[1..].iter().all(|(start, end)| end - start <= 40));
        assert!(std::fs::read(&dest).unwrap() == std::fs::read(&cold).unwrap());
    }

    /// An app update can lay a part out differently, and what was written
    /// before it is then at the wrong offsets.
    #[test]
    fn resume_starts_over_when_the_part_was_laid_out_differently() {
        let dir = tempfile::tempdir().unwrap();
        let image = whole_image("llama", 8);
        let mut net1 = MemSource::new(image.clone());
        *net1.etag_flip_after.get_mut().unwrap() = 2;
        let dest = dir.path().join("M.layers-0-3-of-8.gguf");
        let _ = download_partial(&src(&net1, None), 0, 4, &dest, &[]).unwrap_err();
        // What another version left behind: same offsets, another header.
        let part = part_file(&dest);
        let mut bytes = std::fs::read(&part).unwrap();
        let version = b"nodea.format_version";
        let at = bytes
            .windows(version.len())
            .position(|w| w == version)
            .unwrap();
        bytes[at + version.len() + 4] = 1;
        std::fs::write(&part, &bytes).unwrap();

        download_partial(&src(&MemSource::new(image.clone()), None), 0, 4, &dest, &[]).unwrap();
        let cold = dir.path().join("cold.gguf");
        download_partial(&src(&MemSource::new(image), None), 0, 4, &cold, &[]).unwrap();
        assert!(std::fs::read(&dest).unwrap() == std::fs::read(&cold).unwrap());
    }

    #[test]
    fn reuse_from_a_local_whole_file_avoids_the_network() {
        let dir = tempfile::tempdir().unwrap();
        let image = whole_image("llama", 8);
        // Put the whole file on disk.
        let whole = dir.path().join("M.gguf");
        std::fs::write(&whole, &image).unwrap();

        let net = MemSource::new(image);
        let dest = dir.path().join("M.layers-0-3-of-8.gguf");
        download_partial(&src(&net, None), 0, 4, &dest, &[whole]).unwrap();

        let header = read_header(&dest).unwrap();
        assert!(header.tensor("blk.3.w").is_some());
        // Only the header was fetched; every tensor came from the local file.
        let tensor_fetches = net
            .requests
            .lock()
            .unwrap()
            .iter()
            .filter(|(s, _)| *s >= header.data_offset)
            .count();
        assert_eq!(tensor_fetches, 0, "a local whole file should need no net");
    }

    #[test]
    fn progress_counts_this_parts_tensor_bytes_up_to_its_share() {
        let dir = tempfile::tempdir().unwrap();
        let net = MemSource::new(whole_image("llama", 8));
        let dest = dir.path().join("M.layers-0-3-of-8.gguf");
        let mut seen = Vec::new();
        download_partial_with_progress(&src(&net, None), 0, 4, &dest, &[], &mut |d, t| {
            seen.push((d, t))
        })
        .unwrap();

        // Head part [0, 4): token_embd (64) + 4 layers (96 each); the tail's
        // output_norm and the other 4 layers are not this device's share.
        let share = 64 + 4 * 96;
        assert_eq!(seen.first(), Some(&(0, share)));
        assert_eq!(seen.last(), Some(&(share, share)));
        assert!(seen.windows(2).all(|w| w[0].0 <= w[1].0 && w[0].1 == share));
    }

    #[test]
    fn reuse_from_an_overlapping_partial_fetches_only_the_rest() {
        let dir = tempfile::tempdir().unwrap();
        let image = whole_image("llama", 8);

        // Build a [0, 4) partial on disk from the whole file.
        let whole = dir.path().join("M.gguf");
        std::fs::write(&whole, &image).unwrap();
        let old = dir.path().join("M.layers-0-3-of-8.gguf");
        crate::partial::writer::cut_from_file(
            &whole,
            &old,
            0,
            4,
            &NodeaKeys {
                layer_start: 0,
                layer_end: 4,
                source_repo: "owner/M-GGUF".into(),
                source_revision: "rev123".into(),
                source_filename: "M.gguf".into(),
                source_header_sha256: "h".into(),
                source_file_sha256: String::new(),
            },
        )
        .unwrap();

        // Now download [0, 6): it should reuse blk.0..3 + token_embd from `old`
        // and fetch only blk.4, blk.5.
        let net = MemSource::new(image);
        let dest = dir.path().join("M.layers-0-5-of-8.gguf");
        download_partial(&src(&net, None), 0, 6, &dest, &[old]).unwrap();

        let header = read_header(&dest).unwrap();
        assert!(header.tensor("blk.5.w").is_some());
        assert!(header.tensor("blk.0.w").is_some());
        let tensor_fetches = net
            .requests
            .lock()
            .unwrap()
            .iter()
            .filter(|(s, _)| *s >= header.data_offset)
            .count();
        // token_embd + blk.0..3 reused (5); only blk.4, blk.5 fetched.
        assert_eq!(
            tensor_fetches, 2,
            "reuse should fetch only the two new layers"
        );
    }
}
