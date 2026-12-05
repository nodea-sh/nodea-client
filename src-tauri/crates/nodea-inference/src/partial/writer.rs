//! Writing a compact partial GGUF (§9.1), and cutting one from a local file.
//!
//! `write_partial` takes an already-parsed source header, the kept tensors (in
//! order), a byte source for each tensor's data, and the `nodea.*` keys, and
//! streams a valid partial to a writer. `cut_from_file` is the no-network path:
//! it reads the kept tensors straight out of a whole or partial file on disk.

use std::io::{self, Read, Seek, Write};
use std::path::Path;

use super::gguf::{
    self, build_header_image, copy_tensor_bytes, merged_kv, pack_offsets, Header, KeptTensor,
    NodeaKeys, TensorInfo,
};
use super::roles::{has_output_weight, role_of, role_tensors};
use crate::slice::StageRole;

/// A plan for a partial: the kept tensors with their new packed offsets, the
/// merged KVs, and the alignment. Shared by the local-cut and download paths.
pub struct PartialPlan {
    pub kv: Vec<(String, gguf::Value)>,
    pub kept: Vec<KeptTensor>,
    pub alignment: u64,
    pub role: StageRole,
}

/// The set of whole-model layer indices a source file holds, from its
/// `blk.{i}.*` tensor names.
fn source_layers(source: &Header) -> std::collections::BTreeSet<u32> {
    source
        .tensors
        .iter()
        .filter_map(|t| super::roles::blk_index(&t.name))
        .collect()
}

/// Build the plan for cutting `[start, end)` out of `source` (a parsed header
/// of a whole or partial file). Fails if a required tensor is missing from the
/// source (e.g. cutting a tail out of a head-only partial).
pub fn plan_partial(
    source: &Header,
    start: u32,
    end: u32,
    nodea: &NodeaKeys,
) -> Result<PartialPlan, String> {
    let n_layer = source
        .block_count()
        .ok_or("source header has no block_count")?;
    if start >= end || end > n_layer {
        return Err(format!(
            "[{start}, {end}) for a model with {n_layer} layers"
        ));
    }
    let role = role_of(start, end, n_layer);

    // A partial source holds only a sub-range, so verify it actually covers
    // every layer of the requested range (role_tensors can only classify the
    // tensors that are present, so it cannot notice a layer that simply is not
    // there). A role-aware source carries only its role's non-`blk` globals, so
    // re-cutting a head/tail/middle out of a wider partial relies on that source
    // already holding the globals the new range's role needs.
    let have_layer = source_layers(source);
    for i in start..end {
        if !have_layer.contains(&i) {
            return Err(format!(
                "source is missing layer {i}, needed for [{start}, {end})"
            ));
        }
    }

    let names = role_tensors(
        &source.tensors,
        start,
        end,
        role,
        has_output_weight(source),
        source.arch(),
    );
    let mut kept_infos: Vec<TensorInfo> = Vec::with_capacity(names.len());
    for name in &names {
        let info = source.tensor(name).ok_or_else(|| {
            format!("source is missing tensor {name:?} needed for [{start}, {end})")
        })?;
        kept_infos.push(info.clone());
    }

    let (kept, _data_len) = pack_offsets(&kept_infos, source.alignment);
    let kv = merged_kv(&source.kv, nodea);
    Ok(PartialPlan {
        kv,
        kept,
        alignment: source.alignment,
        role,
    })
}

/// Stream a partial GGUF to `out`: the header image, then each kept tensor's
/// bytes read from `src` at its *original* offset in the source data section.
/// `src_data_offset` is where the source's data section begins.
pub fn write_partial<R: Read + Seek, W: Write>(
    plan: &PartialPlan,
    src: &mut R,
    src_data_offset: u64,
    out: &mut W,
) -> io::Result<()> {
    let image = build_header_image(&plan.kv, &plan.kept, plan.alignment);
    out.write_all(&image)?;
    // The tensors in `kept` are packed in order with aligned offsets; writing
    // them in that same order, with alignment padding between, reproduces the
    // data section the offsets describe.
    let mut written = 0u64;
    for k in &plan.kept {
        // Pad to this tensor's aligned offset.
        while written < k.new_offset {
            out.write_all(&[0u8])?;
            written += 1;
        }
        copy_tensor_bytes(src, src_data_offset + k.info.offset, k.info.n_bytes, out)?;
        written += k.info.n_bytes;
    }
    Ok(())
}

/// Cut `[start, end)` out of the whole or partial GGUF at `source_path`, with
/// no network, writing the compact partial to `dest_path` via a `.part` file
/// renamed into place. Returns the kept-tensor count.
pub fn cut_from_file(
    source_path: &Path,
    dest_path: &Path,
    start: u32,
    end: u32,
    nodea: &NodeaKeys,
) -> Result<usize, String> {
    let header = gguf::read_header(source_path).map_err(|e| format!("reading source: {e}"))?;
    let plan = plan_partial(&header, start, end, nodea)?;

    let part_path = part_file(dest_path);
    let mut src = std::fs::File::open(source_path).map_err(|e| e.to_string())?;
    {
        let mut out = std::fs::File::create(&part_path).map_err(|e| e.to_string())?;
        write_partial(&plan, &mut src, header.data_offset, &mut out)
            .map_err(|e| format!("writing partial: {e}"))?;
        out.flush().map_err(|e| e.to_string())?;
    }
    std::fs::rename(&part_path, dest_path).map_err(|e| format!("finalizing: {e}"))?;
    Ok(plan.kept.len())
}

/// The sibling `.part` path for a destination file.
pub fn part_file(dest: &Path) -> std::path::PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".part");
    std::path::PathBuf::from(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partial::gguf::{
        fill_tensor_sizes, read_header, read_header_from, ArrayValue, Value,
    };
    use crate::partial::naming::{partial_file_name, NameRange};

    /// Build a whole-model GGUF image for a tied model: token_embd, N layers of
    /// one tensor each, output_norm. Each tensor's data is `n_bytes` of a byte
    /// unique to its index, so we can check the right bytes were copied.
    fn whole_image(arch: &str, n_layer: u32, alignment: u64) -> (Vec<u8>, u64) {
        let kv = vec![
            (
                "general.architecture".to_string(),
                Value::String(arch.to_string()),
            ),
            (format!("{arch}.block_count"), Value::U32(n_layer)),
            (
                "general.alignment".to_string(),
                Value::U32(alignment as u32),
            ),
            (
                "tokenizer.ggml.tokens".to_string(),
                Value::Array(ArrayValue::String(vec!["a".into(), "b".into()])),
            ),
        ];
        // Sizes are multiples of the alignment, so there is no padding between
        // tensors and each tensor's derived byte length equals its logical size
        // — which lets the byte-copy assertions below be exact.
        let mut infos = vec![tinfo("token_embd.weight", 64)];
        for i in 0..n_layer {
            infos.push(tinfo(&format!("blk.{i}.w"), 64 + i as u64 * 32));
        }
        infos.push(tinfo("output_norm.weight", 32));

        let (kept, data_len) = pack_offsets(&infos, alignment);
        let mut image = build_header_image(&kv, &kept, alignment);
        let data_start = image.len();
        image.resize(image.len() + data_len as usize, 0);
        for (i, k) in kept.iter().enumerate() {
            let s = data_start + k.new_offset as usize;
            for b in &mut image[s..s + k.info.n_bytes as usize] {
                *b = (i + 1) as u8;
            }
        }
        (image, data_start as u64)
    }

    fn tinfo(name: &str, n: u64) -> TensorInfo {
        TensorInfo {
            name: name.to_string(),
            dims: vec![n],
            ggml_type: 0,
            offset: 0,
            n_bytes: n,
        }
    }

    fn keys(start: u32, end: u32) -> NodeaKeys {
        NodeaKeys {
            layer_start: start,
            layer_end: end,
            source_repo: "owner/M-GGUF".into(),
            source_revision: "rev".into(),
            source_filename: "M.gguf".into(),
            source_header_sha256: "h".into(),
            source_file_sha256: String::new(),
        }
    }

    #[test]
    fn cut_from_a_whole_file_keeps_the_right_tensors_and_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let (image, _data_off) = whole_image("llama", 8, 32);
        let whole = dir.path().join("M.gguf");
        std::fs::write(&whole, &image).unwrap();

        // Cut the head [0, 4).
        let name = partial_file_name("M", NameRange::from_half_open(0, 4, 8));
        let dest = dir.path().join(&name);
        let n = cut_from_file(&whole, &dest, 0, 4, &keys(0, 4)).unwrap();

        let header = read_header(&dest).unwrap();
        // A head keeps its input global + its layers, and DROPS the tail's
        // output_norm (§9.1): token_embd + blk.0..blk.3 = 5 tensors.
        assert_eq!(n, 5);
        assert!(header.tensor("token_embd.weight").is_some());
        assert!(
            header.tensor("output_norm.weight").is_none(),
            "a head drops output_norm (§9.1)"
        );
        assert!(header.tensor("blk.3.w").is_some());
        // The out-of-range layers are physically absent — the disk saving.
        assert!(header.tensor("blk.4.w").is_none());
        assert_eq!(
            crate::partial::gguf::nodea_layer_range(&header),
            Some((0, 4))
        );

        // The whole file's block_count is unchanged (§9.1: nothing renumbered).
        assert_eq!(header.block_count(), Some(8));

        // The data copied for blk.0 is the whole file's blk.0 bytes.
        let whole_header = read_header(&whole).unwrap();
        let src_blk0 = whole_header.tensor("blk.0.w").unwrap();
        let part_blk0 = header.tensor("blk.0.w").unwrap();
        assert_eq!(part_blk0.n_bytes, src_blk0.n_bytes);
        let part_bytes = std::fs::read(&dest).unwrap();
        let start = (header.data_offset + part_blk0.offset) as usize;
        let slice = &part_bytes[start..start + part_blk0.n_bytes as usize];
        // blk.0 is the 2nd tensor in the whole file (index 1) -> fill byte 2.
        assert!(
            slice.iter().all(|&b| b == 2),
            "blk.0 bytes not copied right"
        );
    }

    #[test]
    fn cut_tail_is_tied_and_keeps_token_embd() {
        let dir = tempfile::tempdir().unwrap();
        let (image, _) = whole_image("qwen3", 8, 32);
        let whole = dir.path().join("M.gguf");
        std::fs::write(&whole, &image).unwrap();

        let dest = dir.path().join("M.layers-4-7-of-8.gguf");
        cut_from_file(&whole, &dest, 4, 8, &keys(4, 8)).unwrap();

        let header = read_header(&dest).unwrap();
        assert!(header.tensor("output_norm.weight").is_some());
        // Tied output: the tail keeps token_embd.weight.
        assert!(header.tensor("token_embd.weight").is_some());
        assert!(header.tensor("blk.4.w").is_some());
        assert!(header.tensor("blk.3.w").is_none());
    }

    #[test]
    fn cutting_a_range_the_source_lacks_fails() {
        let dir = tempfile::tempdir().unwrap();
        // Make a head-only partial, then try to cut a tail out of it.
        let (image, _) = whole_image("llama", 8, 32);
        let whole = dir.path().join("M.gguf");
        std::fs::write(&whole, &image).unwrap();
        let head = dir.path().join("M.layers-0-3-of-8.gguf");
        cut_from_file(&whole, &head, 0, 4, &keys(0, 4)).unwrap();

        // The head holds neither layers 4..8 nor output_norm, so a tail cut
        // must fail rather than silently write an incomplete partial.
        let tail = dir.path().join("M.layers-4-7-of-8.gguf");
        let err = cut_from_file(&head, &tail, 4, 8, &keys(4, 8)).unwrap_err();
        assert!(
            err.contains("missing layer") || err.contains("missing"),
            "{err}"
        );
    }

    #[test]
    fn a_written_partial_reparses_with_aligned_offsets() {
        let dir = tempfile::tempdir().unwrap();
        let (image, _) = whole_image("llama", 8, 32);
        let whole = dir.path().join("M.gguf");
        std::fs::write(&whole, &image).unwrap();
        let dest = dir.path().join("M.layers-0-3-of-8.gguf");
        cut_from_file(&whole, &dest, 0, 4, &keys(0, 4)).unwrap();

        let bytes = std::fs::read(&dest).unwrap();
        let mut header = read_header_from(&bytes[..]).unwrap();
        fill_tensor_sizes(&mut header, bytes.len() as u64);
        for t in &header.tensors {
            assert_eq!(t.offset % header.alignment, 0, "{} not aligned", t.name);
        }
        assert_eq!(header.data_offset % header.alignment, 0);
    }
}
