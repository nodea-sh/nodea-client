//! Models cut the way a pool cuts them: partial files with only each part's
//! tensors, run as a head, a middle and a tail, give the logits of the whole
//! model.
//!
//! Two tiny models of new architectures run everywhere. The whole split list
//! needs the small random models that the engine's own test suite writes, too
//! many to download here, so that test runs by hand after the list changes:
//!
//!   LLAMA_TEST_N_LAYER=6 test-llama-archs -s 1 -o DIR   (in an engine build)
//!   NODEA_GENERATED_MODELS_DIR=DIR cargo test -p nodea-inference \
//!     --test contract_split_archs -- --ignored --nocapture

mod support;

use llama_cpp_4::token::LlamaToken;
use nodea_inference::partial::gguf::{
    build_header_image, pack_offsets, read_header, ArrayValue, TensorInfo, Value,
};
use nodea_inference::partial::writer::cut_from_file;
use nodea_inference::partial::NodeaKeys;
use nodea_inference::slice::{LayerRange, ModelSlice, StageOutput, SPLITTABLE_ARCHS};
use nodea_inference::{ContextSize, LoadOptions};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use support::rt;

const LOAD: LoadOptions = LoadOptions {
    n_gpu_layers: 0,
    n_ctx: ContextSize::Fixed(256),
    ..support::FIXTURE_LOAD
};

/// The logits of the last row of each step, from one request run through `parts`.
fn run(parts: &[ModelSlice], steps: &[Vec<LlamaToken>]) -> Result<Vec<Vec<f32>>, String> {
    let mut stages = Vec::new();
    for part in parts {
        stages.push(part.open(256).map_err(|e| e.to_string())?);
    }
    let mut pos = 0;
    let mut logits = Vec::new();
    for tokens in steps {
        let mut out = stages[0]
            .forward_tokens(tokens, pos)
            .map_err(|e| e.to_string())?;
        for stage in &mut stages[1..] {
            let StageOutput::Hidden(hidden) = &out else {
                return Err("a part gave logits before the tail".into());
            };
            out = stage
                .forward_hidden(hidden, pos)
                .map_err(|e| e.to_string())?;
        }
        let StageOutput::Logits(row) = out else {
            return Err("the tail gave no logits".into());
        };
        logits.push(row);
        pos += tokens.len() as u32;
    }
    Ok(logits)
}

fn check(path: &Path) -> Result<f64, String> {
    let header = read_header(path).map_err(|e| e.to_string())?;
    let n = header.n_layer().ok_or("no layer count")?;
    if n < 3 {
        return Err(format!("only {n} layers"));
    }
    let load = |path: &Path, start, end| {
        rt().block_on(ModelSlice::load(path, LayerRange { start, end }, LOAD))
            .map_err(|e| format!("[{start}, {end}): {e}"))
    };
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let mut parts = Vec::new();
    for (start, end) in [(0, n / 3), (n / 3, 2 * n / 3), (2 * n / 3, n)] {
        let part = dir.path().join(format!("{start}.gguf"));
        let keys = NodeaKeys {
            layer_start: start,
            layer_end: end,
            source_repo: "test/local".into(),
            source_revision: "0".repeat(40),
            source_filename: "model.gguf".into(),
            source_header_sha256: "test".into(),
            source_file_sha256: String::new(),
        };
        cut_from_file(path, &part, start, end, &keys)?;
        parts.push(load(&part, start, end)?);
    }

    // a prompt in chunks, longer than a sliding window, then token by token
    let token = |i: i32| LlamaToken((i * 37 + 11) % 128);
    let steps: Vec<Vec<LlamaToken>> = (0..3)
        .map(|c| (c * 32..(c + 1) * 32).map(token).collect())
        .chain((96..104).map(|i| vec![token(i)]))
        .collect();
    let whole = run(&[load(path, 0, n)?], &steps)?;
    let split = run(&parts, &steps)?;

    let mut worst = 0f64;
    for (a, b) in whole.iter().zip(&split) {
        let err: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
        let size: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum();
        worst = worst.max(err / size);
    }
    if worst < 1e-6 {
        Ok(worst)
    } else {
        Err(format!("wrong logits, error {worst:.1e}"))
    }
}

/// Writes a model of `arch` with 6 layers, 32 wide, 128 tokens and random
/// weights. `tensors` gives the names and shapes; `blk.` stands for every layer.
fn write_tiny(path: &Path, arch: &str, kv: Vec<(&str, Value)>, tensors: &[(&str, &[u64])]) {
    let mut kvs = vec![
        (
            "general.architecture".to_string(),
            Value::String(arch.into()),
        ),
        (
            "tokenizer.ggml.model".to_string(),
            Value::String("test".into()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            Value::Array(ArrayValue::String(
                (0..128).map(|i| format!("tok_{i}")).collect(),
            )),
        ),
    ];
    for (key, value) in [
        ("vocab_size", 128),
        ("context_length", 256),
        ("embedding_length", 32),
        ("block_count", 6),
        ("feed_forward_length", 64),
        ("attention.head_count", 2),
    ] {
        kvs.push((format!("{arch}.{key}"), Value::U32(value)));
    }
    kvs.extend(kv.into_iter().map(|(k, v)| (format!("{arch}.{k}"), v)));

    let mut infos = Vec::new();
    for (name, dims) in tensors {
        let names: Vec<String> = match name.strip_prefix("blk.") {
            Some(rest) => (0..6).map(|i| format!("blk.{i}.{rest}")).collect(),
            None => vec![name.to_string()],
        };
        infos.extend(names.into_iter().map(|name| TensorInfo {
            name,
            dims: dims.to_vec(),
            ggml_type: 0,
            offset: 0,
            n_bytes: dims.iter().product::<u64>() * 4,
        }));
    }
    let (kept, data_len) = pack_offsets(&infos, 32);
    let mut file = build_header_image(&kvs, &kept, 32);
    let mut seed = 1u32;
    for _ in 0..data_len.div_ceil(4) {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let value = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
        file.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(path, file).unwrap();
}

/// Positions with several axes: each hidden state goes in with four.
#[test]
fn a_model_with_multi_axis_positions_splits() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    write_tiny(
        &path,
        "qwen2vl",
        vec![
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
            (
                "rope.dimension_sections",
                Value::Array(ArrayValue::U32(vec![4, 2, 2, 0])),
            ),
        ],
        &[
            ("token_embd.weight", &[32, 128]),
            ("output_norm.weight", &[32]),
            ("output.weight", &[32, 128]),
            ("blk.attn_norm.weight", &[32]),
            ("blk.attn_q.weight", &[32, 32]),
            ("blk.attn_k.weight", &[32, 32]),
            ("blk.attn_v.weight", &[32, 32]),
            ("blk.attn_output.weight", &[32, 32]),
            ("blk.attn_q.bias", &[32]),
            ("blk.attn_k.bias", &[32]),
            ("blk.attn_v.bias", &[32]),
            ("blk.ffn_norm.weight", &[32]),
            ("blk.ffn_gate.weight", &[32, 64]),
            ("blk.ffn_down.weight", &[64, 32]),
            ("blk.ffn_up.weight", &[32, 64]),
        ],
    );
    check(&path).unwrap();
}

/// Learned positions are a tensor of their own, which only the head reads.
#[test]
fn a_model_with_learned_positions_splits() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    write_tiny(
        &path,
        "gpt2",
        vec![("attention.layer_norm_epsilon", Value::F32(1e-5))],
        &[
            ("token_embd.weight", &[32, 128]),
            ("position_embd.weight", &[32, 256]),
            ("output_norm.weight", &[32]),
            ("output_norm.bias", &[32]),
            ("output.weight", &[32, 128]),
            ("blk.attn_norm.weight", &[32]),
            ("blk.attn_norm.bias", &[32]),
            ("blk.attn_qkv.weight", &[32, 96]),
            ("blk.attn_qkv.bias", &[96]),
            ("blk.attn_output.weight", &[32, 32]),
            ("blk.attn_output.bias", &[32]),
            ("blk.ffn_norm.weight", &[32]),
            ("blk.ffn_norm.bias", &[32]),
            ("blk.ffn_down.weight", &[64, 32]),
            ("blk.ffn_down.bias", &[32]),
            ("blk.ffn_up.weight", &[32, 64]),
            ("blk.ffn_up.bias", &[64]),
        ],
    );
    check(&path).unwrap();
}

/// The engine writes a generated model without the keys that are zero, but does
/// not load a Gemma 4 without this one.
fn with_no_embedding_per_layer(path: &Path, dir: &Path) -> PathBuf {
    let mut header = read_header(path).unwrap();
    header.kv.push((
        "gemma4.embedding_length_per_layer_input".into(),
        Value::U32(0),
    ));
    let (kept, _) = pack_offsets(&header.tensors, header.alignment);
    let mut file = build_header_image(&header.kv, &kept, header.alignment);
    let data_start = file.len();
    let source = std::fs::read(path).unwrap();
    for (old, new) in header.tensors.iter().zip(&kept) {
        let from = (header.data_offset + old.offset) as usize;
        file.resize(data_start + new.new_offset as usize, 0);
        file.extend_from_slice(&source[from..from + old.n_bytes as usize]);
    }
    let fixed = dir.join(path.file_name().unwrap());
    std::fs::write(&fixed, file).unwrap();
    fixed
}

#[test]
#[ignore = "needs generated models, see the top of this file"]
fn every_arch_on_the_list_splits_into_partial_files() {
    let dir = std::env::var("NODEA_GENERATED_MODELS_DIR").expect("NODEA_GENERATED_MODELS_DIR");
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();

    let dir = tempfile::tempdir().unwrap();
    let mut seen = BTreeSet::new();
    let mut failed = Vec::new();
    for path in files {
        let Some(arch) = read_header(&path)
            .ok()
            .and_then(|h| h.arch().map(str::to_string))
        else {
            continue;
        };
        if !SPLITTABLE_ARCHS.contains(&arch.as_str()) {
            continue;
        }
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        let result = if arch == "gemma4" {
            check(&with_no_embedding_per_layer(&path, dir.path()))
        } else {
            check(&path)
        };
        match result {
            Ok(worst) => println!("OK    {name}: {worst:.1e}"),
            Err(e) => {
                println!("FAIL  {name}: {e}");
                failed.push(name);
            }
        }
        seen.insert(arch);
    }
    let missing: Vec<_> = SPLITTABLE_ARCHS
        .iter()
        .filter(|a| !seen.contains(**a))
        .collect();
    assert!(failed.is_empty(), "failed: {failed:?}");
    assert!(missing.is_empty(), "no generated model for {missing:?}");
}
