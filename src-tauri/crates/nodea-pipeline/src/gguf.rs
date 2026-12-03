//! A minimal GGUF v3 reader, and a writer for one layer range of a model.
//!
//! llama.cpp has no "run only layers a..b" option and refuses a file whose
//! `blk.*` tensors do not match `{arch}.block_count` exactly. So a slice is a
//! new file that looks like a complete model of `b - a` layers: `blk.a..b`
//! renamed to `blk.0..n`, `block_count = n`, every per-layer array KV cut to
//! the same range, and every non-`blk.` tensor (`token_embd`, `output_norm`,
//! `output`) kept. Tensor bytes are streamed file to file, never changed.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"GGUF";
const VERSION: u32 = 3;
const DEFAULT_ALIGNMENT: u64 = 32;

// Value type ids, from gguf.h.
const T_U8: u32 = 0;
const T_I8: u32 = 1;
const T_U16: u32 = 2;
const T_I16: u32 = 3;
const T_U32: u32 = 4;
const T_I32: u32 = 5;
const T_F32: u32 = 6;
const T_BOOL: u32 = 7;
const T_STRING: u32 = 8;
const T_ARRAY: u32 = 9;
const T_U64: u32 = 10;
const T_I64: u32 = 11;
const T_F64: u32 = 12;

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
    /// Bytes, not `String`: GGUF says UTF-8 but some vocabularies are not.
    Str(Vec<u8>),
    Array {
        elem_type: u32,
        items: Vec<Value>,
    },
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    fn type_id(&self) -> u32 {
        match self {
            Value::U8(_) => T_U8,
            Value::I8(_) => T_I8,
            Value::U16(_) => T_U16,
            Value::I16(_) => T_I16,
            Value::U32(_) => T_U32,
            Value::I32(_) => T_I32,
            Value::F32(_) => T_F32,
            Value::Bool(_) => T_BOOL,
            Value::Str(_) => T_STRING,
            Value::Array { .. } => T_ARRAY,
            Value::U64(_) => T_U64,
            Value::I64(_) => T_I64,
            Value::F64(_) => T_F64,
        }
    }

    /// The value as an unsigned integer, for counts such as `block_count`.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v.into()),
            Value::U16(v) => Some(v.into()),
            Value::U32(v) => Some(v.into()),
            Value::U64(v) => Some(v),
            Value::I8(v) => u64::try_from(v).ok(),
            Value::I16(v) => u64::try_from(v).ok(),
            Value::I32(v) => u64::try_from(v).ok(),
            Value::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// The same integer type holding `v`.
    fn with_u64(&self, v: u64) -> io::Result<Value> {
        let out_of_range = || invalid(format!("{v} does not fit {self:?}"));
        Ok(match self {
            Value::U8(_) => Value::U8(v.try_into().map_err(|_| out_of_range())?),
            Value::U16(_) => Value::U16(v.try_into().map_err(|_| out_of_range())?),
            Value::U32(_) => Value::U32(v.try_into().map_err(|_| out_of_range())?),
            Value::U64(_) => Value::U64(v),
            Value::I8(_) => Value::I8(v.try_into().map_err(|_| out_of_range())?),
            Value::I16(_) => Value::I16(v.try_into().map_err(|_| out_of_range())?),
            Value::I32(_) => Value::I32(v.try_into().map_err(|_| out_of_range())?),
            Value::I64(_) => Value::I64(v.try_into().map_err(|_| out_of_range())?),
            _ => return Err(invalid(format!("{self:?} is not an integer"))),
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Relative to the start of the data section.
    pub offset: u64,
}

#[derive(Clone, Debug)]
pub struct Header {
    pub kvs: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// Absolute file offset of the data section.
    pub data_start: u64,
    pub file_len: u64,
}

impl Header {
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.kvs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn arch(&self) -> Option<&str> {
        match self.get("general.architecture")? {
            Value::Str(s) => std::str::from_utf8(s).ok(),
            _ => None,
        }
    }

    fn arch_u64(&self, suffix: &str) -> Option<u64> {
        self.get(&format!("{}.{suffix}", self.arch()?))?.as_u64()
    }

    pub fn block_count(&self) -> Option<u64> {
        self.arch_u64("block_count")
    }

    pub fn embedding_length(&self) -> Option<u64> {
        self.arch_u64("embedding_length")
    }

    /// Bytes tensor `i` takes in the data section, padding included. GGUF
    /// requires tensors to be laid out in info order, each at the previous
    /// one's end rounded up to the alignment, so this is the gap to the next.
    fn padded_size(&self, i: usize) -> u64 {
        match self.tensors.get(i + 1) {
            Some(next) => next.offset - self.tensors[i].offset,
            None => align(
                self.file_len - self.data_start - self.tensors[i].offset,
                self.alignment,
            ),
        }
    }
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn align(n: u64, alignment: u64) -> u64 {
    n.div_ceil(alignment) * alignment
}

struct Reader<R> {
    inner: R,
    file_len: u64,
}

impl<R: Read> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut buf = [0u8; N];
        self.inner.read_exact(&mut buf)?;
        Ok(buf)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    /// A length that cannot exceed the file, so a corrupt one fails here
    /// instead of in an allocation.
    fn len(&mut self) -> io::Result<usize> {
        let n = self.u64()?;
        if n > self.file_len {
            return Err(invalid(format!("length {n} is past the end of the file")));
        }
        Ok(n as usize)
    }
    fn string(&mut self) -> io::Result<Vec<u8>> {
        let n = self.len()?;
        let mut buf = vec![0u8; n];
        self.inner.read_exact(&mut buf)?;
        Ok(buf)
    }
    fn value(&mut self, t: u32) -> io::Result<Value> {
        Ok(match t {
            T_U8 => Value::U8(self.bytes::<1>()?[0]),
            T_I8 => Value::I8(self.bytes::<1>()?[0] as i8),
            T_U16 => Value::U16(u16::from_le_bytes(self.bytes()?)),
            T_I16 => Value::I16(i16::from_le_bytes(self.bytes()?)),
            T_U32 => Value::U32(self.u32()?),
            T_I32 => Value::I32(i32::from_le_bytes(self.bytes()?)),
            T_F32 => Value::F32(f32::from_le_bytes(self.bytes()?)),
            T_BOOL => Value::Bool(self.bytes::<1>()?[0] != 0),
            T_STRING => Value::Str(self.string()?),
            T_ARRAY => {
                let elem_type = self.u32()?;
                let n = self.len()?;
                let items = (0..n)
                    .map(|_| self.value(elem_type))
                    .collect::<io::Result<_>>()?;
                Value::Array { elem_type, items }
            }
            T_U64 => Value::U64(self.u64()?),
            T_I64 => Value::I64(i64::from_le_bytes(self.bytes()?)),
            T_F64 => Value::F64(f64::from_le_bytes(self.bytes()?)),
            t => return Err(invalid(format!("unknown GGUF value type {t}"))),
        })
    }
}

fn utf8(bytes: Vec<u8>) -> io::Result<String> {
    String::from_utf8(bytes).map_err(|e| invalid(e.to_string()))
}

pub fn read_header(path: &Path) -> io::Result<Header> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut r = Reader {
        inner: BufReader::new(file),
        file_len,
    };

    if &r.bytes::<4>()? != MAGIC {
        return Err(invalid(format!("{} is not a GGUF file", path.display())));
    }
    let version = r.u32()?;
    if version != VERSION {
        return Err(invalid(format!("GGUF version {version}, only 3 is read")));
    }
    let n_tensors = r.len()?;
    let n_kvs = r.len()?;

    let mut kvs = Vec::with_capacity(n_kvs);
    for _ in 0..n_kvs {
        let key = utf8(r.string()?)?;
        let t = r.u32()?;
        kvs.push((key, r.value(t)?));
    }

    let mut tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = utf8(r.string()?)?;
        let n_dims = r.u32()?;
        let dims = (0..n_dims).map(|_| r.u64()).collect::<io::Result<_>>()?;
        let ggml_type = r.u32()?;
        let offset = r.u64()?;
        tensors.push(TensorInfo {
            name,
            dims,
            ggml_type,
            offset,
        });
    }

    let header_end = r.inner.stream_position()?;
    let mut header = Header {
        kvs,
        tensors,
        alignment: DEFAULT_ALIGNMENT,
        data_start: 0,
        file_len,
    };
    if let Some(a) = header.get("general.alignment").and_then(Value::as_u64) {
        if a == 0 || !a.is_power_of_two() {
            return Err(invalid(format!("general.alignment {a}")));
        }
        header.alignment = a;
    }
    header.data_start = align(header_end, header.alignment);
    for w in header.tensors.windows(2) {
        if w[1].offset < w[0].offset {
            return Err(invalid("tensor data is not in info order"));
        }
    }
    Ok(header)
}

fn write_string(w: &mut impl Write, s: &[u8]) -> io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s)
}

fn write_value(w: &mut impl Write, v: &Value) -> io::Result<()> {
    match v {
        Value::U8(x) => w.write_all(&[*x]),
        Value::I8(x) => w.write_all(&x.to_le_bytes()),
        Value::U16(x) => w.write_all(&x.to_le_bytes()),
        Value::I16(x) => w.write_all(&x.to_le_bytes()),
        Value::U32(x) => w.write_all(&x.to_le_bytes()),
        Value::I32(x) => w.write_all(&x.to_le_bytes()),
        Value::F32(x) => w.write_all(&x.to_le_bytes()),
        Value::Bool(x) => w.write_all(&[u8::from(*x)]),
        Value::Str(s) => write_string(w, s),
        Value::Array { elem_type, items } => {
            w.write_all(&elem_type.to_le_bytes())?;
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            items.iter().try_for_each(|item| write_value(w, item))
        }
        Value::U64(x) => w.write_all(&x.to_le_bytes()),
        Value::I64(x) => w.write_all(&x.to_le_bytes()),
        Value::F64(x) => w.write_all(&x.to_le_bytes()),
    }
}

/// `blk.{i}.rest` -> `Some((i, rest))`.
fn block_index(name: &str) -> Option<(u64, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (i, rest) = rest.split_once('.')?;
    Some((i.parse().ok()?, rest))
}

/// Write layers `start..end` of the model at `src` to `dst` as a complete
/// `end - start` layer model. Written to a temporary name and renamed, so a
/// file at `dst` is always whole.
pub fn write_slice(src: &Path, dst: &Path, start: u64, end: u64) -> io::Result<()> {
    let header = read_header(src)?;
    let arch = header
        .arch()
        .ok_or_else(|| invalid("no general.architecture"))?
        .to_string();
    let n_old = header
        .block_count()
        .ok_or_else(|| invalid(format!("no {arch}.block_count")))?;
    if start >= end || end > n_old {
        return Err(invalid(format!(
            "layer range {start}..{end} is not inside 0..{n_old}"
        )));
    }
    let block_count_key = format!("{arch}.block_count");

    let mut kvs = Vec::with_capacity(header.kvs.len());
    for (key, value) in &header.kvs {
        let value = match value {
            _ if *key == block_count_key => value.with_u64(end - start)?,
            Value::Array { elem_type, items } if items.len() as u64 == n_old => Value::Array {
                elem_type: *elem_type,
                items: items[start as usize..end as usize].to_vec(),
            },
            _ => value.clone(),
        };
        kvs.push((key.clone(), value));
    }

    // (source index, new info). Offsets are laid out afresh: each tensor at
    // the previous one's padded end.
    let mut kept = Vec::new();
    let mut offset = 0u64;
    for (i, t) in header.tensors.iter().enumerate() {
        let name = match block_index(&t.name) {
            Some((b, _)) if b < start || b >= end => continue,
            Some((b, rest)) => format!("blk.{}.{rest}", b - start),
            None => t.name.clone(),
        };
        kept.push((
            i,
            TensorInfo {
                name,
                dims: t.dims.clone(),
                ggml_type: t.ggml_type,
                offset,
            },
        ));
        offset += header.padded_size(i);
    }

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(kept.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (key, value) in &kvs {
        write_string(&mut out, key.as_bytes())?;
        out.extend_from_slice(&value.type_id().to_le_bytes());
        write_value(&mut out, value)?;
    }
    for (_, t) in &kept {
        write_string(&mut out, t.name.as_bytes())?;
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ggml_type.to_le_bytes());
        out.extend_from_slice(&t.offset.to_le_bytes());
    }
    out.resize(align(out.len() as u64, header.alignment) as usize, 0);

    let tmp = dst.with_extension("partial");
    let mut w = BufWriter::new(File::create(&tmp)?);
    w.write_all(&out)?;
    let mut src_file = File::open(src)?;
    for (i, _) in &kept {
        let t = &header.tensors[*i];
        let size = header.padded_size(*i);
        src_file.seek(SeekFrom::Start(header.data_start + t.offset))?;
        // The last tensor may end short of its padding in the source.
        let available = (header.file_len - header.data_start - t.offset).min(size);
        let copied = io::copy(&mut (&mut src_file).take(available), &mut w)?;
        if copied != available {
            return Err(invalid(format!("{} is truncated", t.name)));
        }
        io::copy(&mut io::repeat(0).take(size - available), &mut w)?;
    }
    w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    std::fs::rename(&tmp, dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny model: 3 layers, one per-layer array, one tensor per layer plus
    /// `token_embd`, with distinct bytes so a misplaced copy shows.
    fn fake_model(path: &Path) {
        let kvs = vec![
            (
                "general.architecture".to_string(),
                Value::Str(b"llama".to_vec()),
            ),
            ("llama.block_count".to_string(), Value::U32(3)),
            (
                "llama.per_layer".to_string(),
                Value::Array {
                    elem_type: T_I32,
                    items: vec![Value::I32(10), Value::I32(11), Value::I32(12)],
                },
            ),
            (
                "tokenizer.ggml.tokens".to_string(),
                Value::Array {
                    elem_type: T_STRING,
                    items: vec![Value::Str(b"a".to_vec()), Value::Str(b"b".to_vec())],
                },
            ),
        ];
        let names = ["token_embd.weight", "blk.0.w", "blk.1.w", "blk.2.w"];
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(names.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in &kvs {
            write_string(&mut out, k.as_bytes()).unwrap();
            out.extend_from_slice(&v.type_id().to_le_bytes());
            write_value(&mut out, v).unwrap();
        }
        for (i, name) in names.iter().enumerate() {
            write_string(&mut out, name.as_bytes()).unwrap();
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&5u64.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(i as u64 * 32).to_le_bytes());
        }
        out.resize(align(out.len() as u64, 32) as usize, 0);
        for i in 0..names.len() {
            let mut data = vec![i as u8 + 1; 5];
            data.resize(32, 0);
            out.extend_from_slice(&data);
        }
        out.truncate(out.len() - 27); // the last tensor's padding is optional
        std::fs::write(path, out).unwrap();
    }

    fn data_of(path: &Path, h: &Header, name: &str) -> Vec<u8> {
        let t = h.tensors.iter().find(|t| t.name == name).unwrap();
        let bytes = std::fs::read(path).unwrap();
        let at = (h.data_start + t.offset) as usize;
        bytes[at..at + 5].to_vec()
    }

    #[test]
    fn a_slice_renumbers_layers_and_cuts_per_layer_arrays() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("m.gguf");
        let dst = dir.path().join("m.L1-3.gguf");
        fake_model(&src);

        write_slice(&src, &dst, 1, 3).unwrap();
        let h = read_header(&dst).unwrap();

        assert_eq!(h.block_count(), Some(2));
        assert_eq!(h.get("llama.block_count"), Some(&Value::U32(2)));
        assert_eq!(
            h.get("llama.per_layer"),
            Some(&Value::Array {
                elem_type: T_I32,
                items: vec![Value::I32(11), Value::I32(12)]
            })
        );
        let names: Vec<_> = h.tensors.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["token_embd.weight", "blk.0.w", "blk.1.w"]);
        assert_eq!(data_of(&dst, &h, "token_embd.weight"), [1; 5]);
        assert_eq!(data_of(&dst, &h, "blk.0.w"), [3; 5]);
        assert_eq!(data_of(&dst, &h, "blk.1.w"), [4; 5]);
        assert_eq!(h.data_start % 32, 0);
    }

    #[test]
    fn a_range_outside_the_model_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("m.gguf");
        fake_model(&src);
        assert!(write_slice(&src, &dir.path().join("x.gguf"), 2, 4).is_err());
        assert!(write_slice(&src, &dir.path().join("x.gguf"), 2, 2).is_err());
    }

    #[test]
    fn the_smoke_model_slices_into_two_halves_llama_cpp_loads() {
        let Some(path) = crate::pinned_model("smoke") else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let full = read_header(&path).unwrap();
        assert_eq!(full.block_count(), Some(30));

        for (a, b) in [(0, 15), (15, 30)] {
            let dst = dir.path().join(format!("smoke.L{a}-{b}.gguf"));
            write_slice(&path, &dst, a, b).unwrap();
            let h = read_header(&dst).unwrap();

            assert_eq!(h.block_count(), Some(15));
            assert_eq!(h.alignment, full.alignment);
            let blk: Vec<_> = h
                .tensors
                .iter()
                .filter_map(|t| block_index(&t.name))
                .collect();
            assert_eq!(blk.iter().map(|(i, _)| *i).max(), Some(14));
            // Every layer tensor of a..b, and every non-layer tensor.
            let expected = full
                .tensors
                .iter()
                .filter(|t| block_index(&t.name).is_none_or(|(i, _)| (a..b).contains(&i)))
                .count();
            assert_eq!(h.tensors.len(), expected);
            for name in ["token_embd.weight", "output_norm.weight"] {
                assert!(h.tensors.iter().any(|t| t.name == name), "{name}");
            }

            let model = crate::load_model(&dst).unwrap();
            assert_eq!(model.n_layer(), 15);
        }
    }
}
