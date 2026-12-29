//! An OpenAI embeddings body, checked as the public API checks it, and the
//! response built from an `EmbeddingResult`.
//!
//! The rules follow the public API's word for word, so the local endpoint
//! refuses what it would refuse with the same message, parameter and code
//! (`tests/openai_request_cases.rs` runs the shared cases). Two rules need
//! the model registry, which only nodea has: that the model is an embedding
//! model, and which `dimensions` it allows. The node leaves those to the
//! path that serves the request.

use crate::openai_request::{Refusal, JSON_PARSE_ERROR};
use nodea_proto::EmbeddingResult;
use serde_json::{json, Value};

/// At most this many strings in `input`.
pub const MAX_INPUTS: usize = 2048;
/// At most this many input tokens in a request, estimated from its size.
pub const MAX_REQUEST_TOKENS: usize = 300_000;
/// The public API's estimate of bytes per token.
const BYTES_PER_TOKEN: usize = 4;

/// How the vectors are encoded in the response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Float,
    Base64,
}

/// A checked embeddings body.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddingsBody {
    pub model: String,
    pub inputs: Vec<String>,
    pub encoding: Encoding,
    pub dimensions: Option<u32>,
}

fn refuse(message: &str, param: Option<&str>, code: Option<&str>) -> Refusal {
    Refusal {
        message: message.to_string(),
        param: param.map(str::to_string),
        code: code.map(str::to_string),
    }
}

/// Check an embeddings body as the public API does.
pub fn parse_body(body: &[u8]) -> Result<EmbeddingsBody, Refusal> {
    let data: Value =
        serde_json::from_slice(body).map_err(|_| refuse(JSON_PARSE_ERROR, None, None))?;
    parse_value(&data)
}

pub fn parse_value(data: &Value) -> Result<EmbeddingsBody, Refusal> {
    let Some(obj) = data.as_object() else {
        return Err(refuse(
            "The request body must be a JSON object.",
            None,
            None,
        ));
    };
    let model = match obj.get("model") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => {
            return Err(refuse(
                "you must provide a 'model' parameter",
                Some("model"),
                Some("missing_required_parameter"),
            ))
        }
    };
    let inputs = inputs(obj.get("input"))?;

    let encoding = match obj.get("encoding_format") {
        None | Some(Value::Null) => Encoding::Float,
        Some(Value::String(s)) if s == "float" => Encoding::Float,
        Some(Value::String(s)) if s == "base64" => Encoding::Base64,
        Some(_) => {
            return Err(refuse(
                "'encoding_format' must be 'float' or 'base64'",
                Some("encoding_format"),
                Some("invalid_value"),
            ))
        }
    };

    let dimensions = match obj.get("dimensions") {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) if n.as_u64().is_some_and(|d| d >= 1) => {
            Some(u32::try_from(n.as_u64().unwrap()).unwrap_or(u32::MAX))
        }
        Some(_) => {
            return Err(refuse(
                "'dimensions' must be a positive integer",
                Some("dimensions"),
                Some("invalid_value"),
            ))
        }
    };
    // `user` is accepted and ignored, as is any field OpenAI may add.
    Ok(EmbeddingsBody {
        model,
        inputs,
        encoding,
        dimensions,
    })
}

fn inputs(value: Option<&Value>) -> Result<Vec<String>, Refusal> {
    let not_strings = || {
        refuse(
            "'input' must be a string or an array of strings",
            Some("input"),
            Some("invalid_value"),
        )
    };
    let (inputs, single) = match value {
        None | Some(Value::Null) => {
            return Err(refuse(
                "you must provide an 'input' parameter",
                Some("input"),
                Some("missing_required_parameter"),
            ))
        }
        Some(Value::String(s)) => (vec![s.clone()], true),
        Some(Value::Array(items)) => {
            // An integer (not a bool) or a nested array: token input.
            let tokens = items
                .iter()
                .any(|i| i.is_array() || i.as_i64().is_some() || i.as_u64().is_some());
            if tokens {
                return Err(refuse(
                    "Token arrays are not supported as 'input'; send the text as a string \
                     or an array of strings.",
                    Some("input"),
                    Some("unsupported_value"),
                ));
            }
            let strings: Option<Vec<String>> = items
                .iter()
                .map(|i| i.as_str().map(str::to_string))
                .collect();
            (strings.ok_or_else(not_strings)?, false)
        }
        Some(_) => return Err(not_strings()),
    };
    if inputs.is_empty() {
        return Err(refuse(
            "'input' must not be an empty array",
            Some("input"),
            Some("invalid_value"),
        ));
    }
    if inputs.len() > MAX_INPUTS {
        return Err(refuse(
            &format!("'input' may hold at most {MAX_INPUTS} strings"),
            Some("input"),
            Some("invalid_value"),
        ));
    }
    if let Some(index) = inputs.iter().position(String::is_empty) {
        let param = if single {
            "input".to_string()
        } else {
            format!("input[{index}]")
        };
        return Err(refuse(
            &format!("'{param}' must not be empty"),
            Some(&param),
            Some("invalid_value"),
        ));
    }
    let bytes: usize = inputs.iter().map(String::len).sum();
    if bytes / BYTES_PER_TOKEN > MAX_REQUEST_TOKENS {
        return Err(refuse(
            &format!("The request may hold at most {MAX_REQUEST_TOKENS} input tokens in all"),
            Some("input"),
            Some("invalid_value"),
        ));
    }
    Ok(inputs)
}

/// One vector as OpenAI returns it: floats, or base64 of their
/// little-endian float32 bytes.
pub fn encode(vector: &[f32], encoding: Encoding) -> Value {
    match encoding {
        Encoding::Float => json!(vector),
        Encoding::Base64 => {
            use base64::Engine;
            let bytes: Vec<u8> = vector.iter().flat_map(|v| v.to_le_bytes()).collect();
            Value::String(base64::engine::general_purpose::STANDARD.encode(bytes))
        }
    }
}

/// The response body for a successful result.
pub fn response(result: &EmbeddingResult, model: &str, encoding: Encoding) -> Value {
    let prompt_tokens = result.usage.as_ref().map_or(0, |u| u.prompt_tokens);
    json!({
        "object": "list",
        "data": result.data.iter().map(|e| json!({
            "object": "embedding",
            "index": e.index,
            "embedding": encode(&e.values, encoding),
        })).collect::<Vec<_>>(),
        "model": model,
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
    })
}

/// The HTTP status, message, param and code for a result that failed, as
/// the public API answers it: the input's fault is a 400 naming it.
pub fn failure(result: &EmbeddingResult) -> (u16, String, Option<String>, Option<String>) {
    let message = result
        .error
        .clone()
        .unwrap_or_else(|| "The embeddings request failed.".into());
    match result.error_code.as_deref() {
        Some(code @ ("input_too_long" | "invalid_input")) => {
            let param = match result.error_index {
                Some(i) => format!("input[{i}]"),
                None => "input".to_string(),
            };
            let code = if code == "invalid_input" {
                "invalid_value"
            } else {
                code
            };
            (400, message, Some(param), Some(code.to_string()))
        }
        Some(code @ ("model_not_loaded" | "wrong_model_kind")) => {
            (503, message, None, Some(code.to_string()))
        }
        Some("public_api_disabled") => (403, message, None, Some("public_api_disabled".into())),
        code => (500, message, None, code.map(str::to_string)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodea_proto::{Embedding, Usage};

    fn parse(body: &str) -> Result<EmbeddingsBody, Refusal> {
        parse_body(body.as_bytes())
    }

    fn code(body: &str) -> (Option<String>, Option<String>) {
        let r = parse(body).unwrap_err();
        (r.param, r.code)
    }

    #[test]
    fn a_string_or_an_array_of_strings_is_accepted() {
        let one = parse(r#"{"model":"m","input":"hi"}"#).unwrap();
        assert_eq!(one.inputs, ["hi"]);
        assert_eq!(one.encoding, Encoding::Float);
        let two = parse(r#"{"model":"m","input":["a","b"],"encoding_format":"base64","dimensions":64,"user":"u"}"#)
            .unwrap();
        assert_eq!(two.inputs, ["a", "b"]);
        assert_eq!(two.encoding, Encoding::Base64);
        assert_eq!(two.dimensions, Some(64));
    }

    #[test]
    fn the_public_api_refusals_are_mirrored() {
        assert_eq!(
            code(r#"{"input":"x"}"#),
            (
                Some("model".into()),
                Some("missing_required_parameter".into())
            )
        );
        assert_eq!(
            code(r#"{"model":"m"}"#),
            (
                Some("input".into()),
                Some("missing_required_parameter".into())
            )
        );
        assert_eq!(
            code(r#"{"model":"m","input":[1,2]}"#),
            (Some("input".into()), Some("unsupported_value".into()))
        );
        assert_eq!(
            code(r#"{"model":"m","input":[[1]]}"#),
            (Some("input".into()), Some("unsupported_value".into()))
        );
        assert_eq!(
            code(r#"{"model":"m","input":[true]}"#),
            (Some("input".into()), Some("invalid_value".into()))
        );
        assert_eq!(
            code(r#"{"model":"m","input":[]}"#),
            (Some("input".into()), Some("invalid_value".into()))
        );
        assert_eq!(
            code(r#"{"model":"m","input":["a",""]}"#),
            (Some("input[1]".into()), Some("invalid_value".into()))
        );
        assert_eq!(
            code(r#"{"model":"m","input":""}"#),
            (Some("input".into()), Some("invalid_value".into()))
        );
        assert_eq!(
            code(r#"{"model":"m","input":"x","encoding_format":"int8"}"#),
            (Some("encoding_format".into()), Some("invalid_value".into()))
        );
        for bad in ["0", "-1", "1.5", "true", "\"64\""] {
            let body = format!(r#"{{"model":"m","input":"x","dimensions":{bad}}}"#);
            assert_eq!(
                code(&body),
                (Some("dimensions".into()), Some("invalid_value".into())),
                "{bad}"
            );
        }
        let many: Vec<String> = (0..=MAX_INPUTS).map(|_| "\"a\"".to_string()).collect();
        let body = format!(r#"{{"model":"m","input":[{}]}}"#, many.join(","));
        assert_eq!(
            code(&body),
            (Some("input".into()), Some("invalid_value".into()))
        );
    }

    #[test]
    fn the_response_has_the_openai_shape_in_both_encodings() {
        let result = EmbeddingResult {
            data: vec![Embedding {
                index: 0,
                values: vec![0.5, -1.0],
            }],
            usage: Some(Usage {
                prompt_tokens: 3,
                completion_tokens: 0,
                cached_tokens: None,
                prompt_ms: None,
                decode_ms: None,
            }),
            ..Default::default()
        };
        let floats = response(&result, "m", Encoding::Float);
        assert_eq!(
            floats,
            json!({"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.5,-1.0]}],
                   "model":"m","usage":{"prompt_tokens":3,"total_tokens":3}})
        );
        let b64 = response(&result, "m", Encoding::Base64);
        use base64::Engine;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(b64["data"][0]["embedding"].as_str().unwrap())
            .unwrap();
        let back: Vec<f32> = bytes
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(back, [0.5, -1.0]);
    }

    #[test]
    fn an_input_failure_is_a_400_naming_the_input() {
        let result = EmbeddingResult {
            error: Some("too long".into()),
            error_code: Some("input_too_long".into()),
            error_index: Some(2),
            ..Default::default()
        };
        assert_eq!(
            failure(&result),
            (
                400,
                "too long".into(),
                Some("input[2]".into()),
                Some("input_too_long".into())
            )
        );
    }
}
