//! Models cut the way a pool cuts them: partial files with only each part's
//! tensors, run as a head, a middle and a tail, give the logits of the whole
//! model.
//!
//! Tiny models of a few architectures run everywhere. The whole split list
//! needs the small random models that the engine's own test suite writes, too
//! many to download here, so that test runs by hand after the list changes:
//!
//!   LLAMA_TEST_N_LAYER=6 test-llama-archs -s 1 -o DIR   (in an engine build)
//!   NODEA_GENERATED_MODELS_DIR=DIR cargo test -p nodea-inference \
//!     --test contract_split_archs -- --ignored --nocapture

mod support;

use llama_cpp_4::token::LlamaToken;
use nodea_inference::partial::gguf::{
    build_header_image, pack_offsets, read_header, ArrayValue, Header, TensorInfo, Value,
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
        let StageOutput::Logits = out else {
            return Err("the tail gave no logits".into());
        };
        logits.push(stages.last().unwrap().last_logits().to_vec());
        pos += tokens.len() as u32;
    }
    Ok(logits)
}

/// The fewest layers the first part can have: all those that read the lookup
/// table of the text tokens.
fn first_part_min(header: &Header) -> u32 {
    let key = format!("{}.ple.layers", header.arch().unwrap_or_default());
    match header.get(&key) {
        Some(Value::Array(ArrayValue::U32(layers))) => {
            layers.iter().max().map_or(1, |last| last + 1)
        }
        _ => 1,
    }
}

/// One cut in three parts.
fn check(path: &Path) -> Result<f64, String> {
    let header = read_header(path).map_err(|e| e.to_string())?;
    let n = header.n_layer().ok_or("no layer count")?;
    if n < 3 {
        return Err(format!("only {n} layers"));
    }
    let first = (n / 3).max(first_part_min(&header));
    check_cuts(path, n, &[vec![first, (first + 1).max(2 * n / 3)]])
}

/// Every cut in two and in three parts that the model allows.
fn check_every_cut(path: &Path) -> Result<f64, String> {
    let header = read_header(path).map_err(|e| e.to_string())?;
    let n = header.n_layer().ok_or("no layer count")?;
    let mut cuts = Vec::new();
    for a in first_part_min(&header)..n {
        cuts.push(vec![a]);
        cuts.extend((a + 1..n).map(|b| vec![a, b]));
    }
    check_cuts(path, n, &cuts)
}

/// The largest error of the logits, over the cuts: each gives the layers where
/// a new part starts.
fn check_cuts(path: &Path, n: u32, cuts: &[Vec<u32>]) -> Result<f64, String> {
    let load = |path: &Path, start, end| {
        rt().block_on(ModelSlice::load(path, LayerRange { start, end }, LOAD))
            .map_err(|e| format!("[{start}, {end}): {e}"))
    };
    let cut_part = |dir: &Path, start, end| {
        let part = dir.join(format!("{start}.gguf"));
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
        load(&part, start, end)
    };

    // a prompt in chunks, longer than a sliding window, then token by token
    let token = |i: i32| LlamaToken((i * 37 + 11) % 128);
    let steps: Vec<Vec<LlamaToken>> = (0..3)
        .map(|c| (c * 32..(c + 1) * 32).map(token).collect())
        .chain((96..104).map(|i| vec![token(i)]))
        .collect();
    let whole = run(&[load(path, 0, n)?], &steps)?;

    let mut worst = 0f64;
    for cut in cuts {
        let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        let starts = std::iter::once(0).chain(cut.iter().copied());
        let ends = cut.iter().copied().chain([n]);
        let parts = starts
            .zip(ends)
            .map(|(start, end)| cut_part(dir.path(), start, end))
            .collect::<Result<Vec<_>, _>>()?;
        let split = run(&parts, &steps)?;
        for (a, b) in whole.iter().zip(&split) {
            let err: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
            let size: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum();
            let error = err / size;
            // not a number is wrong too
            if !matches!(error, 0.0..1e-6) {
                return Err(format!("cut at {cut:?}: wrong logits, error {error:.1e}"));
            }
            worst = worst.max(error);
        }
    }
    Ok(worst)
}

/// Writes a model of `arch` with 6 layers, 32 wide, 128 tokens and random
/// weights. `tensors` gives the names and shapes; `blk.` stands for every layer,
/// `blk.3.` for one.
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
            Some(rest) if !rest.starts_with(|c: char| c.is_ascii_digit()) => {
                (0..6).map(|i| format!("blk.{i}.{rest}")).collect()
            }
            _ => vec![name.to_string()],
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

/// The shape of Qwen 4: 4 streams between the layers, linear attention except on
/// layer 3, and a table that layer 1 reads with the text tokens.
fn write_tiny_qwen4(path: &Path) {
    let u32s = |v: &[u32]| Value::Array(ArrayValue::U32(v.to_vec()));
    let u64s = |v: &[u64]| Value::Array(ArrayValue::U64(v.to_vec()));
    let linear = [0, 1, 2, 4, 5];
    let mut tensors: Vec<(String, Vec<u64>)> = Vec::new();
    let mut add = |name: String, dims: &[u64]| tensors.push((name, dims.to_vec()));
    for (name, dims) in [
        ("token_embd.weight", &[32, 128][..]),
        ("output.weight", &[32, 128]),
        ("per_layer_token_embd.weight", &[8, 512]),
        ("per_layer_token_embd.scale", &[1]),
        ("output_hc_norm.weight", &[32, 4]),
        ("output_hc_down.weight", &[128, 8]),
        ("output_hc_up.weight", &[8, 128]),
        ("blk.hc_attn_norm.weight", &[32, 4]),
        ("blk.hc_attn_down.weight", &[128, 8]),
        ("blk.hc_attn_up.weight", &[8, 128]),
        ("blk.hc_attn_inject.weight", &[128, 4]),
        ("blk.hc_ffn_norm.weight", &[32, 4]),
        ("blk.hc_ffn_down.weight", &[128, 8]),
        ("blk.hc_ffn_up.weight", &[8, 128]),
        ("blk.hc_ffn_inject.weight", &[128, 4]),
        ("blk.ffn_gate_inp.weight", &[32, 2]),
        ("blk.ffn_down_exps.weight", &[64, 32, 2]),
        ("blk.ffn_gate_exps.weight", &[32, 64, 2]),
        ("blk.ffn_up_exps.weight", &[32, 64, 2]),
        ("blk.ffn_gate_inp_shexp.weight", &[32]),
        ("blk.ffn_gate_shexp.weight", &[32, 64]),
        ("blk.ffn_down_shexp.weight", &[64, 32]),
        ("blk.ffn_up_shexp.weight", &[32, 64]),
        ("blk.1.ple_key.weight", &[32, 128]),
        ("blk.1.ple_value.weight", &[32, 32]),
        ("blk.1.ple_norm_key.weight", &[32, 4]),
        ("blk.1.ple_norm_query.weight", &[32, 4]),
        ("blk.1.ple_norm_conv.weight", &[32, 4]),
        ("blk.1.ple_conv1d.weight", &[4, 1, 128]),
        ("blk.3.attn_q.weight", &[32, 64]),
        ("blk.3.attn_k.weight", &[32, 32]),
        ("blk.3.attn_v.weight", &[32, 32]),
        ("blk.3.attn_output.weight", &[32, 32]),
        ("blk.3.attn_q_norm.weight", &[16]),
        ("blk.3.attn_k_norm.weight", &[16]),
        ("blk.3.indexer.q_proj.weight", &[32, 32]),
        ("blk.3.indexer.k_proj.weight", &[32, 16]),
        ("blk.3.indexer.q_norm.weight", &[16]),
        ("blk.3.indexer.k_norm.weight", &[16]),
    ] {
        add(name.into(), dims);
    }
    for il in linear {
        for (name, dims) in [
            ("attn_qkv.weight", &[32, 96][..]),
            ("attn_gate.weight", &[32, 32]),
            ("ssm_conv1d.weight", &[4, 96]),
            ("ssm_dt.bias", &[2]),
            ("ssm_a", &[2]),
            ("ssm_alpha.weight", &[32, 2]),
            ("ssm_beta.weight", &[32, 2]),
            ("ssm_norm.weight", &[16]),
            ("ssm_out.weight", &[32, 32]),
        ] {
            add(format!("blk.{il}.{name}"), dims);
        }
    }
    let tensors: Vec<(&str, &[u64])> = tensors
        .iter()
        .map(|(name, dims)| (name.as_str(), dims.as_slice()))
        .collect();
    write_tiny(
        path,
        "qwen4exp",
        vec![
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
            ("attention.head_count_kv", Value::U32(2)),
            ("attention.key_length", Value::U32(16)),
            ("attention.value_length", Value::U32(16)),
            ("attention.recurrent_layers", u32s(&[1, 1, 1, 0, 1, 1])),
            ("attention.compress_ratios", u32s(&[4; 6])),
            ("attention.indexer.head_count", Value::U32(2)),
            ("attention.indexer.key_length", Value::U32(16)),
            ("attention.indexer.top_k", Value::U32(64)),
            ("rope.dimension_count", Value::U32(16)),
            ("rope.dimension_sections", u32s(&[4, 2, 2, 0])),
            ("expert_count", Value::U32(2)),
            ("expert_used_count", Value::U32(2)),
            ("expert_feed_forward_length", Value::U32(64)),
            ("expert_shared_feed_forward_length", Value::U32(64)),
            ("hyper_connection.count", Value::U32(4)),
            ("hyper_connection.low_rank", Value::U32(8)),
            ("ssm.inner_size", Value::U32(32)),
            ("ssm.conv_kernel", Value::U32(4)),
            ("ssm.state_size", Value::U32(16)),
            ("ssm.time_step_rank", Value::U32(2)),
            ("ssm.group_count", Value::U32(2)),
            ("ple.layers", u32s(&[1])),
            ("ple.ngram_size", Value::U32(3)),
            ("ple.heads_per_ngram", Value::U32(2)),
            ("ple.conv_kernel", Value::U32(4)),
            ("ple.eos_token_id", Value::U32(0)),
            ("ple.layer_multipliers", u64s(&[1, 3, 5])),
            ("ple.head_offsets", u64s(&[0, 128, 256, 384])),
            ("ple.head_vocab_sizes", u64s(&[128; 4])),
            ("embedding_length_per_layer_input", Value::U32(8)),
        ],
        &tensors,
    );
}

/// Several streams per token, and a table that only the first part holds.
#[test]
fn a_model_with_streams_and_a_token_table_splits_at_every_allowed_layer() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    write_tiny_qwen4(&path);
    let error = check_every_cut(&path).unwrap();
    // A GPU merges neighbouring operations and a cut separates some of them, so
    // there every arch rounds a little differently, within `check_cuts`'s limit.
    if cfg!(not(feature = "metal")) {
        assert_eq!(error, 0.0);
    }

    let range = LayerRange { start: 0, end: 2 };
    let head = rt().block_on(ModelSlice::load(&path, range, LOAD)).unwrap();
    assert_eq!(head.info().row_width, 4 * 32);
}

/// Only the first part has the text tokens, so the layer that reads the table
/// can be in no other.
#[test]
fn a_cut_in_front_of_the_layer_that_reads_the_token_table_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    write_tiny_qwen4(&path);
    let range = LayerRange { start: 1, end: 6 };
    let refused = rt().block_on(ModelSlice::load(&path, range, LOAD));
    let reason = refused.err().expect("the cut must be refused").to_string();
    assert!(
        reason.contains("layer 1 reads a table with the tokens"),
        "{reason}"
    );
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
            check_every_cut(&with_no_embedding_per_layer(&path, dir.path()))
        } else if arch == "qwen3next" {
            // Known bug: the engine crashes on a part after the first that has
            // only full-attention layers, so not every cut works yet.
            check(&path)
        } else {
            check_every_cut(&path)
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
