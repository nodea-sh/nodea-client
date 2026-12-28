//! Every case of `protos/validation_cases.json` (P2P project 2, D3): the
//! local endpoint refuses and builds exactly what nodea's public API does.
//! Pure parsing, no model: not a contract test of the engine.

use nodea_inference::openai_request::{parse_value, J};
use nodea_inference::proto::ChatCompletionRequest;
use serde_json::{json, Map, Value};

fn table_bytes() -> Vec<u8> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../protos/validation_cases.json"
    );
    std::fs::read(path).unwrap()
}

/// Each case's body as read in body order (serde_json's own Value sorts keys).
fn ordered_bodies(bytes: &[u8]) -> Vec<J> {
    let field = |o: &[(String, J)], k: &str| o.iter().find(|(n, _)| n == k).unwrap().1.clone();
    let J::Obj(doc) = serde_json::from_slice::<J>(bytes).unwrap() else {
        panic!()
    };
    let J::Arr(cases) = field(&doc, "cases") else {
        panic!()
    };
    cases
        .into_iter()
        .map(|c| match c {
            J::Obj(o) => field(&o, "body"),
            _ => panic!(),
        })
        .collect()
}

fn f32_value(x: f32) -> Value {
    json!(x as f64)
}

fn decoded(s: &str) -> Value {
    serde_json::from_str(s).unwrap()
}

/// The same shape as the generator's `node_request_dict`.
fn request_dict(r: &ChatCompletionRequest) -> Value {
    let mut out = Map::new();
    let messages: Vec<Value> = r
        .messages
        .iter()
        .map(|m| {
            let mut msg = Map::new();
            msg.insert("role".into(), json!(m.role));
            msg.insert("content".into(), json!(m.content));
            if let Some(n) = &m.name {
                msg.insert("name".into(), json!(n));
            }
            if let Some(t) = &m.tool_calls {
                msg.insert("tool_calls".into(), decoded(t));
            }
            if let Some(id) = &m.tool_call_id {
                msg.insert("tool_call_id".into(), json!(id));
            }
            Value::Object(msg)
        })
        .collect();
    out.insert("messages".into(), Value::Array(messages));
    for (name, v) in [
        ("temperature", r.temperature),
        ("top_p", r.top_p),
        ("frequency_penalty", r.frequency_penalty),
        ("presence_penalty", r.presence_penalty),
        ("min_p", r.min_p),
    ] {
        if let Some(v) = v {
            out.insert(name.into(), f32_value(v));
        }
    }
    if let Some(v) = r.max_tokens {
        out.insert("max_tokens".into(), json!(v));
    }
    if let Some(v) = r.seed {
        out.insert("seed".into(), json!(v));
    }
    if let Some(v) = r.top_k {
        out.insert("top_k".into(), json!(v));
    }
    if let Some(v) = r.top_logprobs {
        out.insert("top_logprobs".into(), json!(v));
    }
    if let Some(v) = r.n {
        out.insert("n".into(), json!(v));
    }
    if let Some(v) = r.logprobs {
        out.insert("logprobs".into(), json!(v));
    }
    if let Some(v) = &r.reasoning_effort {
        out.insert("reasoning_effort".into(), json!(v));
    }
    if let Some(v) = r.include_reasoning {
        out.insert("include_reasoning".into(), json!(v));
    }
    if let Some(v) = r.tool_call_deltas {
        out.insert("tool_call_deltas".into(), json!(v));
    }
    for (name, v) in [
        ("response_format", &r.response_format),
        ("tools", &r.tools),
        ("tool_choice", &r.tool_choice),
        ("web_search_options", &r.web_search_options),
    ] {
        if let Some(v) = v {
            out.insert(name.into(), decoded(v));
        }
    }
    if !r.stop.is_empty() {
        out.insert("stop".into(), json!(r.stop));
    }
    if !r.logit_bias.is_empty() {
        let bias: Map<String, Value> = r
            .logit_bias
            .iter()
            .map(|(k, v)| (k.to_string(), f32_value(*v)))
            .collect();
        out.insert("logit_bias".into(), Value::Object(bias));
    }
    Value::Object(out)
}

#[test]
fn every_case_is_refused_or_built_as_the_public_api_does() {
    let bytes = table_bytes();
    let table: Value = serde_json::from_slice(&bytes).unwrap();
    let cases = table["cases"].as_array().unwrap();
    let bodies = ordered_bodies(&bytes);
    assert!(cases.len() >= 90, "the table has its cases");
    let mut failures = Vec::new();
    for (case, body) in cases.iter().zip(&bodies) {
        if case["endpoint"] == "embeddings" {
            continue;
        }
        let name = case["name"].as_str().unwrap();
        let caps: Vec<&str> = case["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_str().unwrap())
            .collect();
        let got = match parse_value(body, &caps) {
            Err(r) => json!({"error": {"message": r.message, "param": r.param, "code": r.code}}),
            Ok(p) => json!({"ok": {
                "model": p.model,
                "stream": p.stream,
                "include_usage": p.include_usage,
                "ignored": p.ignored,
                "required_capabilities": p.required_capabilities,
                "request": request_dict(&p.request),
            }}),
        };
        if got != case["expect"] {
            failures.push(format!(
                "{name}:\n  expected {}\n  got      {got}",
                case["expect"]
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Embedding cases the node cannot decide: they need the model registry (the
/// model's kind, its allowed `dimensions`), which only nodea has. The
/// provider still refuses a `dimensions` above the model's size.
const EMBED_CASES_NEEDING_THE_REGISTRY: &[&str] = &[
    "embeddings_chat_model",
    "embeddings_dimensions_not_allowed",
    "embeddings_dimensions_fixed_model",
];

#[test]
fn every_embedding_case_is_refused_or_read_as_the_public_api_does() {
    use nodea_inference::openai_embeddings::{self, Encoding};
    let table: Value = serde_json::from_slice(&table_bytes()).unwrap();
    let cases: Vec<&Value> = table["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["endpoint"] == "embeddings")
        .collect();
    assert!(cases.len() >= 30, "the table has its embedding cases");
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        if EMBED_CASES_NEEDING_THE_REGISTRY.contains(&name) {
            continue;
        }
        let got = match openai_embeddings::parse_value(&case["body"]) {
            Err(r) => json!({"error": {"message": r.message, "param": r.param, "code": r.code}}),
            Ok(b) => json!({"ok": {
                "model": b.model,
                "inputs": b.inputs,
                "encoding_format": match b.encoding {
                    Encoding::Float => "float",
                    Encoding::Base64 => "base64",
                },
                "dimensions": b.dimensions,
            }}),
        };
        if got != case["expect"] {
            failures.push(format!("{name}:\n  want {}\n  got  {got}", case["expect"]));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
