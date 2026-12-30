//! A minimal GGUF reader and a compact partial-GGUF writer (§9.1).
//!
//! The reader parses only what the partial subsystem needs: the header KVs
//! (every value type, including arrays) and the tensor-info list. It does not
//! touch the tensor data. The writer copies the original KVs and the kept
//! tensors unchanged — same names, same bytes — adds the `nodea.*` keys, and
//! repacks the kept tensors into a smaller data section with the original
//! alignment.
//!
//! A tensor's byte length is derived from the *original* file's offsets (the
//! next tensor's offset, or the file end for the last), so the writer never
//! needs a ggml-type/block-size table: it copies whatever bytes the original
//! stored between two offsets.

use std::collections::BTreeMap;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
pub const VERSION: u32 = 3;
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// A metadata value. Arrays keep their element type so the writer round-trips
/// them byte-for-byte.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(ArrayValue),
}

/// A GGUF array: a homogeneous element type and its values.
#[derive(Clone, Debug, PartialEq)]
pub enum ArrayValue {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bool(Vec<bool>),
    String(Vec<String>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
}

impl Value {
    fn type_id(&self) -> u32 {
        match self {
            Value::U8(_) => 0,
            Value::I8(_) => 1,
            Value::U16(_) => 2,
            Value::I16(_) => 3,
            Value::U32(_) => 4,
            Value::I32(_) => 5,
            Value::F32(_) => 6,
            Value::Bool(_) => 7,
            Value::String(_) => 8,
            Value::Array(_) => 9,
            Value::U64(_) => 10,
            Value::I64(_) => 11,
            Value::F64(_) => 12,
        }
    }
}

fn array_type_id(a: &ArrayValue) -> u32 {
    match a {
        ArrayValue::U8(_) => 0,
        ArrayValue::I8(_) => 1,
        ArrayValue::U16(_) => 2,
        ArrayValue::I16(_) => 3,
        ArrayValue::U32(_) => 4,
        ArrayValue::I32(_) => 5,
        ArrayValue::F32(_) => 6,
        ArrayValue::Bool(_) => 7,
        ArrayValue::String(_) => 8,
        ArrayValue::U64(_) => 10,
        ArrayValue::I64(_) => 11,
        ArrayValue::F64(_) => 12,
    }
}

/// One tensor's info, with its offset into the original data section and the
/// byte length derived from neighbouring offsets.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Offset into the data section of the file this info came from.
    pub offset: u64,
    /// Byte length of the tensor data. Derived, never stored in GGUF.
    pub n_bytes: u64,
}

/// A parsed GGUF header: KVs in order, tensors in order, and where the data
/// section starts in the file.
#[derive(Clone, Debug)]
pub struct Header {
    /// KVs in file order. A map would lose order and GGUF keys are ordered.
    pub kv: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    /// Absolute byte offset in the file where tensor data begins.
    pub data_offset: u64,
    pub alignment: u64,
}

impl Header {
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.kv.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.get(key) {
            Some(Value::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        match self.get(key) {
            Some(Value::U32(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn arch(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }

    /// `{arch}.block_count`: the whole model's layer count.
    pub fn block_count(&self) -> Option<u32> {
        let arch = self.arch()?;
        self.get_u32(&format!("{arch}.block_count"))
    }

    /// The layers a chain of parts runs, numbered from 0. Some models end in
    /// extra prediction layers (`nextn_predict_layers`, counted in
    /// `block_count`): plain generation does not use them and no part holds them.
    pub fn n_layer(&self) -> Option<u32> {
        let arch = self.arch()?;
        let extra = self
            .get_u32(&format!("{arch}.nextn_predict_layers"))
            .unwrap_or(0);
        Some(self.block_count()?.saturating_sub(extra))
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

fn align_up(offset: u64, alignment: u64) -> u64 {
    debug_assert!(alignment > 0);
    offset + (alignment - (offset % alignment)) % alignment
}

// ---- Reading ----------------------------------------------------------------

struct Reader<R> {
    inner: R,
    pos: u64,
}

impl<R: Read> Reader<R> {
    fn new(inner: R) -> Self {
        Self { inner, pos: 0 }
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> io::Result<()> {
        self.inner.read_exact(buf)?;
        self.pos += buf.len() as u64;
        Ok(())
    }

    fn u32(&mut self) -> io::Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> io::Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn string(&mut self) -> io::Result<String> {
        let len = self.u64()? as usize;
        let mut b = vec![0u8; len];
        self.read_exact(&mut b)?;
        String::from_utf8(b).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    fn scalar(&mut self, type_id: u32) -> io::Result<Value> {
        let read_n = |r: &mut Self, n: usize| -> io::Result<Vec<u8>> {
            let mut b = vec![0u8; n];
            r.read_exact(&mut b)?;
            Ok(b)
        };
        Ok(match type_id {
            0 => Value::U8(read_n(self, 1)?[0]),
            1 => Value::I8(read_n(self, 1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(read_n(self, 2)?.try_into().unwrap())),
            3 => Value::I16(i16::from_le_bytes(read_n(self, 2)?.try_into().unwrap())),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(read_n(self, 4)?.try_into().unwrap())),
            6 => Value::F32(f32::from_le_bytes(read_n(self, 4)?.try_into().unwrap())),
            7 => Value::Bool(read_n(self, 1)?[0] != 0),
            8 => Value::String(self.string()?),
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(read_n(self, 8)?.try_into().unwrap())),
            12 => Value::F64(f64::from_le_bytes(read_n(self, 8)?.try_into().unwrap())),
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("not a scalar GGUF value type: {other}"),
                ))
            }
        })
    }

    fn value(&mut self, type_id: u32) -> io::Result<Value> {
        if type_id != 9 {
            return self.scalar(type_id);
        }
        let elem_type = self.u32()?;
        let count = self.u64()? as usize;
        let arr = match elem_type {
            0 => ArrayValue::U8(
                (0..count)
                    .map(|_| self.scalar(0).map(as_u8))
                    .collect::<io::Result<_>>()?,
            ),
            1 => ArrayValue::I8(
                (0..count)
                    .map(|_| self.scalar(1).map(as_i8))
                    .collect::<io::Result<_>>()?,
            ),
            2 => ArrayValue::U16(
                (0..count)
                    .map(|_| self.scalar(2).map(as_u16))
                    .collect::<io::Result<_>>()?,
            ),
            3 => ArrayValue::I16(
                (0..count)
                    .map(|_| self.scalar(3).map(as_i16))
                    .collect::<io::Result<_>>()?,
            ),
            4 => ArrayValue::U32(
                (0..count)
                    .map(|_| self.scalar(4).map(as_u32))
                    .collect::<io::Result<_>>()?,
            ),
            5 => ArrayValue::I32(
                (0..count)
                    .map(|_| self.scalar(5).map(as_i32))
                    .collect::<io::Result<_>>()?,
            ),
            6 => ArrayValue::F32(
                (0..count)
                    .map(|_| self.scalar(6).map(as_f32))
                    .collect::<io::Result<_>>()?,
            ),
            7 => ArrayValue::Bool(
                (0..count)
                    .map(|_| self.scalar(7).map(as_bool))
                    .collect::<io::Result<_>>()?,
            ),
            8 => ArrayValue::String(
                (0..count)
                    .map(|_| self.string())
                    .collect::<io::Result<_>>()?,
            ),
            10 => ArrayValue::U64(
                (0..count)
                    .map(|_| self.scalar(10).map(as_u64))
                    .collect::<io::Result<_>>()?,
            ),
            11 => ArrayValue::I64(
                (0..count)
                    .map(|_| self.scalar(11).map(as_i64))
                    .collect::<io::Result<_>>()?,
            ),
            12 => ArrayValue::F64(
                (0..count)
                    .map(|_| self.scalar(12).map(as_f64))
                    .collect::<io::Result<_>>()?,
            ),
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("array of nested arrays or unknown element type {other}"),
                ))
            }
        };
        Ok(Value::Array(arr))
    }
}

/// Parse the header of a GGUF reader, leaving the data section unread.
///
/// `n_bytes` on each tensor is derived from the next tensor's offset (file end
/// for the last), so callers must pass the total data-section length.
pub fn read_header_from<R: Read>(reader: R) -> io::Result<Header> {
    let mut r = Reader::new(reader);
    let magic = r.u32()?;
    if magic != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("not a GGUF file: magic {magic:#010x}"),
        ));
    }
    let version = r.u32()?;
    if version != VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported GGUF version {version}"),
        ));
    }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;

    let mut kv = Vec::with_capacity(n_kv as usize);
    for _ in 0..n_kv {
        let key = r.string()?;
        let type_id = r.u32()?;
        let value = r.value(type_id)?;
        kv.push((key, value));
    }

    let alignment = match kv.iter().find(|(k, _)| k == "general.alignment") {
        Some((_, Value::U32(a))) if *a > 0 => *a as u64,
        _ => DEFAULT_ALIGNMENT,
    };

    let mut tensors = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = r.string()?;
        let n_dims = r.u32()? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(r.u64()?);
        }
        let ggml_type = r.u32()?;
        let offset = r.u64()?;
        tensors.push(TensorInfo {
            name,
            dims,
            ggml_type,
            offset,
            n_bytes: 0, // filled in below
        });
    }

    let data_offset = align_up(r.pos, alignment);
    Ok(Header {
        kv,
        tensors,
        data_offset,
        alignment,
    })
}

/// Read the header of the GGUF file at `path`, filling each tensor's `n_bytes`
/// from the gaps between offsets and the data-section length.
pub fn read_header(path: &Path) -> io::Result<Header> {
    let mut file = std::fs::File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut header = read_header_from(&mut file)?;
    fill_tensor_sizes(&mut header, file_len);
    Ok(header)
}

/// Fill `n_bytes` on every tensor from the offsets and the total file length.
/// Tensors are already in offset order in practice, but we sort by offset to be
/// safe before diffing neighbours.
pub fn fill_tensor_sizes(header: &mut Header, file_len: u64) {
    let data_len = file_len.saturating_sub(header.data_offset);
    let mut idx: Vec<usize> = (0..header.tensors.len()).collect();
    idx.sort_by_key(|&i| header.tensors[i].offset);
    for w in 0..idx.len() {
        let here = header.tensors[idx[w]].offset;
        let next = if w + 1 < idx.len() {
            header.tensors[idx[w + 1]].offset
        } else {
            data_len
        };
        header.tensors[idx[w]].n_bytes = next.saturating_sub(here);
    }
}

fn as_u8(v: Value) -> u8 {
    if let Value::U8(x) = v {
        x
    } else {
        unreachable!()
    }
}
fn as_i8(v: Value) -> i8 {
    if let Value::I8(x) = v {
        x
    } else {
        unreachable!()
    }
}
fn as_u16(v: Value) -> u16 {
    if let Value::U16(x) = v {
        x
    } else {
        unreachable!()
    }
}
fn as_i16(v: Value) -> i16 {
    if let Value::I16(x) = v {
        x
    } else {
        unreachable!()
    }
}
fn as_u32(v: Value) -> u32 {
    if let Value::U32(x) = v {
        x
    } else {
        unreachable!()
    }
}
fn as_i32(v: Value) -> i32 {
    if let Value::I32(x) = v {
        x
    } else {
        unreachable!()
    }
}
fn as_f32(v: Value) -> f32 {
    if let Value::F32(x) = v {
        x
    } else {
        unreachable!()
    }
}
fn as_bool(v: Value) -> bool {
    if let Value::Bool(x) = v {
        x
    } else {
        unreachable!()
    }
}
fn as_u64(v: Value) -> u64 {
    if let Value::U64(x) = v {
        x
    } else {
        unreachable!()
    }
}
fn as_i64(v: Value) -> i64 {
    if let Value::I64(x) = v {
        x
    } else {
        unreachable!()
    }
}
fn as_f64(v: Value) -> f64 {
    if let Value::F64(x) = v {
        x
    } else {
        unreachable!()
    }
}

// ---- Writing ----------------------------------------------------------------

fn write_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_value(out: &mut Vec<u8>, v: &Value) {
    match v {
        Value::U8(x) => out.push(*x),
        Value::I8(x) => out.push(*x as u8),
        Value::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::Bool(x) => out.push(*x as u8),
        Value::String(s) => write_string(out, s),
        Value::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::Array(a) => {
            out.extend_from_slice(&array_type_id(a).to_le_bytes());
            let count = array_len(a);
            out.extend_from_slice(&(count as u64).to_le_bytes());
            write_array_elems(out, a);
        }
    }
}

fn array_len(a: &ArrayValue) -> usize {
    match a {
        ArrayValue::U8(v) => v.len(),
        ArrayValue::I8(v) => v.len(),
        ArrayValue::U16(v) => v.len(),
        ArrayValue::I16(v) => v.len(),
        ArrayValue::U32(v) => v.len(),
        ArrayValue::I32(v) => v.len(),
        ArrayValue::F32(v) => v.len(),
        ArrayValue::Bool(v) => v.len(),
        ArrayValue::String(v) => v.len(),
        ArrayValue::U64(v) => v.len(),
        ArrayValue::I64(v) => v.len(),
        ArrayValue::F64(v) => v.len(),
    }
}

fn write_array_elems(out: &mut Vec<u8>, a: &ArrayValue) {
    match a {
        ArrayValue::U8(v) => out.extend_from_slice(v),
        ArrayValue::I8(v) => v.iter().for_each(|x| out.push(*x as u8)),
        ArrayValue::U16(v) => v
            .iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        ArrayValue::I16(v) => v
            .iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        ArrayValue::U32(v) => v
            .iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        ArrayValue::I32(v) => v
            .iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        ArrayValue::F32(v) => v
            .iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        ArrayValue::Bool(v) => v.iter().for_each(|x| out.push(*x as u8)),
        ArrayValue::String(v) => v.iter().for_each(|s| write_string(out, s)),
        ArrayValue::U64(v) => v
            .iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        ArrayValue::I64(v) => v
            .iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        ArrayValue::F64(v) => v
            .iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
    }
}

/// A tensor the partial writer keeps: its original info plus its new packed
/// offset into the partial's data section.
#[derive(Clone, Debug)]
pub struct KeptTensor {
    pub info: TensorInfo,
    pub new_offset: u64,
}

/// Build the byte image of the partial GGUF *header* (everything before the
/// tensor data) given the KVs (already including `nodea.*`), the kept tensors
/// with their new offsets, and the alignment. Returns the header bytes padded
/// to the data-section boundary, so appending tensor data starts correctly.
pub fn build_header_image(kv: &[(String, Value)], kept: &[KeptTensor], alignment: u64) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC.to_le_bytes());
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(kept.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    for (k, v) in kv {
        write_string(&mut out, k);
        out.extend_from_slice(&v.type_id().to_le_bytes());
        write_value(&mut out, v);
    }
    for k in kept {
        write_string(&mut out, &k.info.name);
        out.extend_from_slice(&(k.info.dims.len() as u32).to_le_bytes());
        for d in &k.info.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&k.info.ggml_type.to_le_bytes());
        out.extend_from_slice(&k.new_offset.to_le_bytes());
    }
    let padded = align_up(out.len() as u64, alignment) as usize;
    out.resize(padded, 0);
    out
}

/// Pack kept tensors into a data section, assigning aligned new offsets in the
/// order given. Returns the kept list with `new_offset` set and the total data
/// section length.
pub fn pack_offsets(tensors: &[TensorInfo], alignment: u64) -> (Vec<KeptTensor>, u64) {
    let mut kept = Vec::with_capacity(tensors.len());
    let mut cursor = 0u64;
    for t in tensors {
        let new_offset = align_up(cursor, alignment);
        kept.push(KeptTensor {
            info: t.clone(),
            new_offset,
        });
        cursor = new_offset + t.n_bytes;
    }
    (kept, cursor)
}

/// Copy `n_bytes` from `src` at absolute `src_offset` to `out`.
pub fn copy_tensor_bytes<R: Read + Seek>(
    src: &mut R,
    src_offset: u64,
    n_bytes: u64,
    out: &mut impl Write,
) -> io::Result<()> {
    src.seek(SeekFrom::Start(src_offset))?;
    let mut remaining = n_bytes;
    let mut buf = vec![0u8; 1 << 20];
    while remaining > 0 {
        let want = remaining.min(buf.len() as u64) as usize;
        src.read_exact(&mut buf[..want])?;
        out.write_all(&buf[..want])?;
        remaining -= want as u64;
    }
    Ok(())
}

/// Version 2 keeps the `rope_*` tensors in every part, not only in the tail.
pub const FORMAT_VERSION: u32 = 2;

/// The `nodea.*` KVs a partial carries (§9.1). `file_sha256` is the whole
/// file's sha256 (the HF LFS ETag, §9.4 Q10); empty when unknown.
pub struct NodeaKeys {
    pub layer_start: u32,
    pub layer_end: u32,
    pub source_repo: String,
    pub source_revision: String,
    pub source_filename: String,
    pub source_header_sha256: String,
    pub source_file_sha256: String,
}

impl NodeaKeys {
    /// The KVs in the canonical order §9.1 lists them.
    pub fn to_kv(&self) -> Vec<(String, Value)> {
        let mut kv = vec![(
            "nodea.layer_range".to_string(),
            Value::Array(ArrayValue::U32(vec![self.layer_start, self.layer_end])),
        )];
        let mut push = |k: &str, v: &str| {
            if !v.is_empty() {
                kv.push((k.to_string(), Value::String(v.to_string())));
            }
        };
        push("nodea.source.repo", &self.source_repo);
        push("nodea.source.revision", &self.source_revision);
        push("nodea.source.filename", &self.source_filename);
        push("nodea.source.header_sha256", &self.source_header_sha256);
        push("nodea.source.file_sha256", &self.source_file_sha256);
        kv.push((
            "nodea.format_version".to_string(),
            Value::U32(FORMAT_VERSION),
        ));
        kv
    }
}

/// The original KVs with any pre-existing `nodea.*` keys dropped and the new
/// ones appended, so re-writing a partial does not duplicate keys.
pub fn merged_kv(original: &[(String, Value)], nodea: &NodeaKeys) -> Vec<(String, Value)> {
    let mut kv: Vec<(String, Value)> = original
        .iter()
        .filter(|(k, _)| !k.starts_with("nodea."))
        .cloned()
        .collect();
    kv.extend(nodea.to_kv());
    kv
}

/// Convenience: the `nodea.layer_range` on a partial header, if present.
pub fn nodea_layer_range(header: &Header) -> Option<(u32, u32)> {
    match header.get("nodea.layer_range") {
        Some(Value::Array(ArrayValue::U32(v))) if v.len() == 2 => Some((v[0], v[1])),
        _ => None,
    }
}

/// A read of the `nodea.source.*` strings, for cache reuse and integrity.
pub fn nodea_source(header: &Header) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for (k, v) in &header.kv {
        if let (true, Value::String(s)) = (k.starts_with("nodea.source."), v) {
            m.insert(k.clone(), s.clone());
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip_kv() -> Vec<(String, Value)> {
        vec![
            (
                "general.architecture".to_string(),
                Value::String("llama".to_string()),
            ),
            ("llama.block_count".to_string(), Value::U32(8)),
            ("general.alignment".to_string(), Value::U32(32)),
            (
                "llama.attention.head_count".to_string(),
                Value::Array(ArrayValue::U32(vec![4, 4, 4, 4, 4, 4, 4, 4])),
            ),
            (
                "tokenizer.ggml.tokens".to_string(),
                Value::Array(ArrayValue::String(vec!["a".into(), "b".into()])),
            ),
            ("some.bool".to_string(), Value::Bool(true)),
            ("some.f32".to_string(), Value::F32(1.5)),
            ("some.i64".to_string(), Value::I64(-9)),
        ]
    }

    /// Build a tiny but valid GGUF image with the given KVs and tensors (each
    /// tensor's data is `n_bytes` of a fill byte equal to its index + 1).
    fn build_image(kv: &[(String, Value)], tensors: &[TensorInfo], alignment: u64) -> Vec<u8> {
        let (kept, data_len) = pack_offsets(tensors, alignment);
        let mut image = build_header_image(kv, &kept, alignment);
        image.resize(image.len() + data_len as usize, 0);
        let data_start = image.len() - data_len as usize;
        for (i, k) in kept.iter().enumerate() {
            let start = data_start + k.new_offset as usize;
            for b in &mut image[start..start + k.info.n_bytes as usize] {
                *b = (i + 1) as u8;
            }
        }
        image
    }

    fn t(name: &str, n_bytes: u64) -> TensorInfo {
        TensorInfo {
            name: name.to_string(),
            dims: vec![n_bytes],
            ggml_type: 0,
            offset: 0,
            n_bytes,
        }
    }

    #[test]
    fn header_round_trips_every_value_type() {
        let kv = roundtrip_kv();
        let tensors = vec![t("token_embd.weight", 64), t("blk.0.x", 96)];
        let image = build_image(&kv, &tensors, 32);

        let mut header = read_header_from(&image[..]).unwrap();
        fill_tensor_sizes(&mut header, image.len() as u64);

        assert_eq!(header.kv, kv, "KVs did not round-trip");
        assert_eq!(header.arch(), Some("llama"));
        assert_eq!(header.block_count(), Some(8));
        assert_eq!(header.tensors.len(), 2);
        assert_eq!(header.tensor("token_embd.weight").unwrap().n_bytes, 64);
        assert_eq!(header.tensor("blk.0.x").unwrap().n_bytes, 96);
    }

    /// A chain of parts runs the layers before the extra prediction ones.
    #[test]
    fn prediction_layers_are_not_part_of_a_split() {
        let mut kv = roundtrip_kv();
        let count = |kv: &[(String, Value)]| {
            let image = build_image(kv, &[t("blk.0.x", 32)], 32);
            let header = read_header_from(&image[..]).unwrap();
            (header.block_count(), header.n_layer())
        };
        assert_eq!(count(&kv), (Some(8), Some(8)));
        kv.push(("llama.nextn_predict_layers".to_string(), Value::U32(1)));
        assert_eq!(count(&kv), (Some(8), Some(7)));
    }

    #[test]
    fn offsets_are_aligned_and_sizes_preserved() {
        // 64 is a multiple of 32; 40 is not, so the next offset must pad.
        let tensors = vec![t("a", 40), t("b", 64)];
        let (kept, data_len) = pack_offsets(&tensors, 32);
        assert_eq!(kept[0].new_offset, 0);
        assert_eq!(kept[1].new_offset, 64, "40 bytes must pad up to 64");
        assert_eq!(data_len, 64 + 64);
        for k in &kept {
            assert_eq!(k.new_offset % 32, 0, "every offset aligns");
        }
    }

    #[test]
    fn nodea_keys_round_trip_through_the_header() {
        let kv = merged_kv(
            &roundtrip_kv(),
            &NodeaKeys {
                layer_start: 2,
                layer_end: 6,
                source_repo: "owner/Model-GGUF".into(),
                source_revision: "abc123".into(),
                source_filename: "Model-Q4.gguf".into(),
                source_header_sha256: "deadbeef".into(),
                source_file_sha256: "cafef00d".into(),
            },
        );
        let tensors = vec![t("blk.2.x", 32)];
        let image = build_image(&kv, &tensors, 32);
        let mut header = read_header_from(&image[..]).unwrap();
        fill_tensor_sizes(&mut header, image.len() as u64);

        assert_eq!(nodea_layer_range(&header), Some((2, 6)));
        assert_eq!(header.get_u32("nodea.format_version"), Some(FORMAT_VERSION));
        let src = nodea_source(&header);
        assert_eq!(src["nodea.source.repo"], "owner/Model-GGUF");
        assert_eq!(src["nodea.source.revision"], "abc123");
        assert_eq!(src["nodea.source.file_sha256"], "cafef00d");
        // The original block_count KV is unchanged — nothing renumbered (§9.1).
        assert_eq!(header.block_count(), Some(8));
    }

    #[test]
    fn merged_kv_does_not_duplicate_nodea_keys_when_rewritten() {
        let keys = NodeaKeys {
            layer_start: 0,
            layer_end: 4,
            source_repo: "r".into(),
            source_revision: "v".into(),
            source_filename: "f.gguf".into(),
            source_header_sha256: "h".into(),
            source_file_sha256: String::new(),
        };
        let once = merged_kv(&roundtrip_kv(), &keys);
        let twice = merged_kv(&once, &keys);
        assert_eq!(once, twice, "re-writing a partial duplicated nodea.* keys");
        // file_sha256 was empty, so it is omitted.
        assert!(once.iter().all(|(k, _)| k != "nodea.source.file_sha256"));
    }

    #[test]
    fn copy_tensor_bytes_copies_the_exact_window() {
        let data: Vec<u8> = (0..=255u8).collect();
        let mut src = io::Cursor::new(data);
        let mut out = Vec::new();
        copy_tensor_bytes(&mut src, 10, 5, &mut out).unwrap();
        assert_eq!(out, vec![10, 11, 12, 13, 14]);
    }
}
