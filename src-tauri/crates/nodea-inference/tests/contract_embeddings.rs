//! Embedding contract: every pinned embedding model (one per pooling type)
//! loads without a chat template, and turns inputs into unit-length vectors
//! that match the reference, in input order, alone or batched.

mod support;

use nodea_inference::{model_kind, EmbeddingModel, ModelKind};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use support::{model_path, rt};

/// Each pinned embedding model, and the pooling its GGUF asks for.
const MODELS: &[(&str, &str)] = &[
    ("embed_mean", "mean"),
    ("embed_cls", "cls"),
    ("embed_decoder", "last"),
];

static LOADED: OnceLock<Mutex<HashMap<String, Arc<EmbeddingModel>>>> = OnceLock::new();

fn embedder(name: &str) -> Option<Arc<EmbeddingModel>> {
    let path = model_path(name)?;
    let mut models = LOADED
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(model) = models.get(name) {
        return Some(model.clone());
    }
    let loaded = Arc::new(
        rt().block_on(EmbeddingModel::load(&path, 0))
            .unwrap_or_else(|e| panic!("could not load test model {name}: {e}")),
    );
    models.insert(name.to_string(), loaded.clone());
    Some(loaded)
}

fn embed(model: &EmbeddingModel, inputs: &[&str], dimensions: Option<u32>) -> Vec<Vec<f32>> {
    rt().block_on(model.embed(inputs.iter().map(|s| s.to_string()).collect(), dimensions))
        .unwrap_or_else(|e| panic!("embed failed: {e:?}"))
        .vectors
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

fn norm(v: &[f32]) -> f64 {
    v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt()
}

#[derive(serde::Deserialize)]
struct Reference {
    input: String,
    vectors: HashMap<String, Vec<f32>>,
}

fn reference() -> Reference {
    serde_json::from_str(include_str!("embeddings_reference.json")).unwrap()
}

#[test]
fn embedding_models_load_without_a_chat_template() {
    for &(name, pooling) in MODELS {
        let Some(model) = embedder(name) else {
            continue;
        };
        let info = model.info();
        assert_eq!(info.kind, ModelKind::Embedding, "{name}");
        assert_eq!(info.pooling.as_deref(), Some(pooling), "{name}");
        assert!(info.n_embd_out.is_some_and(|n| n > 0), "{name}: {info:?}");
        assert!(info.n_ctx_train.is_some_and(|n| n > 0), "{name}: {info:?}");
        assert!(
            model.max_input_tokens() <= info.n_ctx_train.unwrap(),
            "{name}"
        );
        assert_eq!(info.chat_format, None, "{name}");
    }
}

#[test]
fn embedding_vectors_have_the_model_size_and_unit_length() {
    for &(name, _) in MODELS {
        let Some(model) = embedder(name) else {
            continue;
        };
        let n_embd = model.info().n_embd_out.unwrap() as usize;
        for vector in embed(
            &model,
            &["hello", "a second, longer input than the first"],
            None,
        ) {
            assert_eq!(vector.len(), n_embd, "{name}");
            assert!(
                (norm(&vector) - 1.0).abs() < 1e-4,
                "{name}: {}",
                norm(&vector)
            );
        }
    }
}

#[test]
fn embedding_vectors_match_the_reference() {
    let reference = reference();
    for &(name, _) in MODELS {
        let Some(model) = embedder(name) else {
            continue;
        };
        let vector = &embed(&model, &[&reference.input], None)[0];
        let similarity = cosine(vector, &reference.vectors[name]);
        assert!(similarity >= 0.999, "{name}: cosine {similarity}");
    }
}

#[test]
fn embedding_alone_or_in_a_batch_is_the_same() {
    let inputs = [
        "first input",
        "the second input is a little longer",
        "third",
    ];
    for &(name, _) in MODELS {
        let Some(model) = embedder(name) else {
            continue;
        };
        let batched = embed(&model, &inputs, None);
        for (i, input) in inputs.iter().enumerate() {
            let alone = &embed(&model, &[input], None)[0];
            let similarity = cosine(alone, &batched[i]);
            assert!(
                similarity >= 0.9999,
                "{name} input {i}: cosine {similarity}"
            );
        }
    }
}

#[test]
fn embedding_keeps_the_input_order() {
    for &(name, _) in MODELS {
        let Some(model) = embedder(name) else {
            continue;
        };
        let forward = embed(&model, &["apples and pears", "a car engine"], None);
        let backward = embed(&model, &["a car engine", "apples and pears"], None);
        assert!(cosine(&forward[0], &backward[1]) >= 0.9999, "{name}");
        assert!(cosine(&forward[1], &backward[0]) >= 0.9999, "{name}");
        assert!(
            cosine(&forward[0], &forward[1]) < 0.99,
            "{name}: different inputs"
        );
    }
}

#[test]
fn embedding_dimensions_truncate_and_renormalise() {
    for &(name, _) in MODELS {
        let Some(model) = embedder(name) else {
            continue;
        };
        let full = &embed(&model, &["matryoshka"], None)[0];
        let short = &embed(&model, &["matryoshka"], Some(64))[0];
        assert_eq!(short.len(), 64, "{name}");
        assert!((norm(short) - 1.0).abs() < 1e-4, "{name}");
        assert!(cosine(short, &full[..64]) >= 0.9999, "{name}");
    }
}

#[test]
fn embedding_an_overlong_input_is_refused_with_its_index() {
    for &(name, _) in MODELS {
        let Some(model) = embedder(name) else {
            continue;
        };
        let long = "word ".repeat(model.max_input_tokens() as usize + 8);
        let error = rt()
            .block_on(model.embed(vec!["short".into(), long], None))
            .unwrap_err();
        assert_eq!(error.code, "input_too_long", "{name}: {error:?}");
        assert_eq!(error.index, Some(1), "{name}");
    }
}

#[test]
fn embedding_an_empty_input_is_refused() {
    for &(name, _) in MODELS {
        let Some(model) = embedder(name) else {
            continue;
        };
        let error = rt()
            .block_on(model.embed(vec!["fine".into(), String::new()], None))
            .unwrap_err();
        assert_eq!(error.code, "invalid_input", "{name}");
        assert_eq!(error.index, Some(1), "{name}");
        let none = rt().block_on(model.embed(Vec::new(), None)).unwrap_err();
        assert_eq!(none.code, "invalid_input", "{name}");
    }
}

#[test]
fn embedding_dimensions_beyond_the_model_are_refused() {
    for &(name, _) in MODELS {
        let Some(model) = embedder(name) else {
            continue;
        };
        let too_many = model.info().n_embd_out.unwrap() + 1;
        let error = rt()
            .block_on(model.embed(vec!["x".into()], Some(too_many)))
            .unwrap_err();
        assert_eq!(error.code, "invalid_input", "{name}");
    }
}

#[test]
fn embedding_counts_prompt_tokens() {
    for &(name, _) in MODELS {
        let Some(model) = embedder(name) else {
            continue;
        };
        let one = rt()
            .block_on(model.embed(vec!["hello".into()], None))
            .unwrap();
        let two = rt()
            .block_on(model.embed(vec!["hello".into(), "hello".into()], None))
            .unwrap();
        assert!(one.prompt_tokens > 0, "{name}");
        assert_eq!(two.prompt_tokens, 2 * one.prompt_tokens, "{name}");
    }
}

#[test]
fn embedding_models_are_told_from_chat_models_by_their_header() {
    for &(name, _) in MODELS {
        let Some(path) = model_path(name) else {
            continue;
        };
        assert_eq!(model_kind(&path), Ok(ModelKind::Embedding), "{name}");
    }
    for name in ["smoke", "tools"] {
        let Some(path) = model_path(name) else {
            continue;
        };
        assert_eq!(model_kind(&path), Ok(ModelKind::Chat), "{name}");
    }
}
