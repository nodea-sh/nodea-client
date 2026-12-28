//! An OpenAI chat completions body checked and turned into the node request,
//! exactly as the public API does it (P2P project 2, D3). The node's local
//! endpoint uses it before sending a request to a provider, so a request nodea
//! would refuse is refused the same way, with the same message.
//!
//! `protos/validation_cases.json`, generated from the Python and copied byte
//! for byte into nodea-proto, is the contract: tests/openai_request_cases.rs
//! runs every case. The policy is the default one (`OPENAI_UNSUPPORTED_PARAMS`
//! is a deployment knob of the public API, not of nodes).

use nodea_proto::{ChatCompletionRequest, ChatMessage};
use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use std::collections::{BTreeSet, HashMap};
use std::fmt;

/// A request the public API would refuse with a 400, and how it says so.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub message: String,
    pub param: Option<String>,
    pub code: Option<String>,
}

/// A body the public API would accept.
#[derive(Clone, Debug)]
pub struct Parsed {
    pub model: String,
    pub stream: bool,
    pub include_usage: bool,
    /// Fields accepted and dropped, for `x-nodea-ignored-params`.
    pub ignored: Vec<String>,
    /// What the serving node must advertise.
    pub required_capabilities: BTreeSet<String>,
    /// For a node with structured messages (every node that serves `infer/1`).
    pub request: ChatCompletionRequest,
}

pub const JSON_PARSE_ERROR: &str = "We could not parse the JSON body of your request.";

/// Check `body` and build the node request, for a node that advertises
/// `node_capabilities`.
pub fn parse_body(body: &[u8], node_capabilities: &[&str]) -> Result<Parsed, Refusal> {
    let data: J = serde_json::from_slice(body).map_err(|_| refuse(JSON_PARSE_ERROR, None, None))?;
    parse_value(&data, node_capabilities)
}

/// As `parse_body`, for a body already parsed.
pub fn parse_value(data: &J, node_capabilities: &[&str]) -> Result<Parsed, Refusal> {
    let caps: BTreeSet<&str> = node_capabilities.iter().copied().collect();
    let (model, stream, include_usage) = validate_body(data)?;
    let body = data.as_obj().expect("checked by validate_body");

    let ignored = resolve_params(body, &caps)?;
    let messages = get(body, "messages").expect("checked by validate_body");
    let (messages, message_caps) = parse_messages(messages.as_arr().unwrap_or(&[]), &caps)?;
    let mut required = message_caps;
    for (field, value) in body {
        let Some(spec) = policy(field) else { continue };
        if spec.support == Support::Honoured
            && !value.is_null()
            && !is_default_noop(field, value)
            && !ignored.iter().any(|i| i == field)
        {
            required.extend(
                needed_capabilities(field, value)
                    .into_iter()
                    .map(String::from),
            );
        }
    }

    let invalid = |message: String| refuse(&message, None, Some("invalid_value"));
    let sampling = parse_sampling(body).map_err(invalid)?;
    let response_format = parse_response_format(body).map_err(invalid)?;
    let (tools, tool_choice) = parse_tools(body).map_err(invalid)?;
    let (logprobs, top_logprobs) = parse_logprobs(body).map_err(invalid)?;
    let n = parse_n(body).map_err(invalid)?;
    let logit_bias = parse_logit_bias(body).map_err(invalid)?;
    let web_search_options = parse_web_search_options(body).map_err(invalid)?;
    let reasoning_effort = parse_reasoning_effort(body).map_err(invalid)?;

    let tool_call_deltas =
        (stream && tools.is_some() && caps.contains("tool_call_deltas_v1")).then_some(true);
    let request = ChatCompletionRequest {
        messages,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        max_tokens: sampling.max_tokens,
        seed: sampling.seed,
        stop: sampling.stop,
        frequency_penalty: sampling.frequency_penalty,
        presence_penalty: sampling.presence_penalty,
        top_k: sampling
            .top_k
            .filter(|_| caps.contains("sampling_topk_minp_v1")),
        min_p: sampling
            .min_p
            .filter(|_| caps.contains("sampling_topk_minp_v1")),
        response_format,
        tools,
        tool_choice,
        logprobs: logprobs.then_some(true),
        top_logprobs,
        n,
        logit_bias,
        web_search_options,
        reasoning_effort,
        include_reasoning: caps.contains("reasoning_v1").then_some(true),
        tool_call_deltas,
        ..Default::default()
    };
    Ok(Parsed {
        model,
        stream,
        include_usage,
        ignored,
        required_capabilities: required,
        request,
    })
}

fn refuse(message: &str, param: Option<&str>, code: Option<&str>) -> Refusal {
    Refusal {
        message: message.to_string(),
        param: param.map(String::from),
        code: code.map(String::from),
    }
}

// --- JSON as Python's json module reads it ----------------------------------

/// A JSON value that keeps object keys in body order, as a Python dict does:
/// the first field refused is the first in the body. A repeated key keeps
/// its first position and takes the last value, also as in Python.
#[derive(Clone, Debug, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    Num(serde_json::Number),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    fn is_null(&self) -> bool {
        matches!(self, J::Null)
    }
    fn as_obj(&self) -> Option<&[(String, J)]> {
        match self {
            J::Obj(o) => Some(o),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[J]> {
        match self {
            J::Arr(a) => Some(a),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }
    /// Python's `isinstance(v, int)` for a JSON number (bool is not one here).
    fn as_int(&self) -> Option<i64> {
        match self {
            J::Num(n) if !n.is_f64() => n.as_i64().or_else(|| n.as_u64().map(|_| i64::MAX)),
            _ => None,
        }
    }
    /// Python's `isinstance(v, (int, float))` and the value.
    fn as_number(&self) -> Option<f64> {
        match self {
            J::Num(n) => n.as_f64(),
            _ => None,
        }
    }
    /// Python's truthiness.
    fn truthy(&self) -> bool {
        match self {
            J::Null => false,
            J::Bool(b) => *b,
            J::Num(n) => n.as_f64().is_some_and(|f| f != 0.0),
            J::Str(s) => !s.is_empty(),
            J::Arr(a) => !a.is_empty(),
            J::Obj(o) => !o.is_empty(),
        }
    }
    /// Python's `v == 1` (true for 1, 1.0 and True).
    fn equals_one(&self) -> bool {
        match self {
            J::Bool(b) => *b,
            J::Num(n) => n.as_f64() == Some(1.0),
            _ => false,
        }
    }
    pub fn to_value(&self) -> serde_json::Value {
        match self {
            J::Null => serde_json::Value::Null,
            J::Bool(b) => serde_json::Value::Bool(*b),
            J::Num(n) => serde_json::Value::Number(n.clone()),
            J::Str(s) => serde_json::Value::String(s.clone()),
            J::Arr(a) => serde_json::Value::Array(a.iter().map(J::to_value).collect()),
            J::Obj(o) => serde_json::Value::Object(
                o.iter().map(|(k, v)| (k.clone(), v.to_value())).collect(),
            ),
        }
    }
    /// The JSON carried in a node request string field.
    fn dumps(&self) -> String {
        self.to_value().to_string()
    }
}

/// `d.get(key)`, with JSON null as `None` (an SDK's null is an omission).
fn get<'a>(obj: &'a [(String, J)], key: &str) -> Option<&'a J> {
    obj.iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
        .filter(|v| !v.is_null())
}

fn has(obj: &[(String, J)], key: &str) -> bool {
    obj.iter().any(|(k, _)| k == key)
}

impl<'de> Deserialize<'de> for J {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = J;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("JSON")
            }
            fn visit_unit<E>(self) -> Result<J, E> {
                Ok(J::Null)
            }
            fn visit_none<E>(self) -> Result<J, E> {
                Ok(J::Null)
            }
            fn visit_bool<E>(self, b: bool) -> Result<J, E> {
                Ok(J::Bool(b))
            }
            fn visit_i64<E>(self, n: i64) -> Result<J, E> {
                Ok(J::Num(n.into()))
            }
            fn visit_u64<E>(self, n: u64) -> Result<J, E> {
                Ok(J::Num(n.into()))
            }
            fn visit_f64<E: serde::de::Error>(self, n: f64) -> Result<J, E> {
                serde_json::Number::from_f64(n)
                    .map(J::Num)
                    .ok_or_else(|| E::custom("not a finite number"))
            }
            fn visit_str<E>(self, s: &str) -> Result<J, E> {
                Ok(J::Str(s.to_string()))
            }
            fn visit_string<E>(self, s: String) -> Result<J, E> {
                Ok(J::Str(s))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<J, A::Error> {
                let mut out = Vec::new();
                while let Some(v) = seq.next_element()? {
                    out.push(v);
                }
                Ok(J::Arr(out))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<J, A::Error> {
                let mut out: Vec<(String, J)> = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, J>()? {
                    match out.iter_mut().find(|(key, _)| *key == k) {
                        Some(slot) => slot.1 = v,
                        None => out.push((k, v)),
                    }
                }
                Ok(J::Obj(out))
            }
        }
        d.deserialize_any(V)
    }
}

// --- validate_body ----------------------------------------------------------

fn validate_body(data: &J) -> Result<(String, bool, bool), Refusal> {
    let Some(body) = data.as_obj() else {
        return Err(refuse(
            "The request body must be a JSON object.",
            None,
            None,
        ));
    };
    let model = get(body, "model");
    if !model.is_some_and(J::truthy) {
        return Err(refuse(
            "you must provide a 'model' parameter",
            Some("model"),
            Some("missing_required_parameter"),
        ));
    }
    let messages = get(body, "messages");
    if !messages.is_some_and(|m| m.truthy() && m.as_arr().is_some()) {
        return Err(refuse(
            "'messages' must be a non-empty array",
            Some("messages"),
            Some("invalid_value"),
        ));
    }
    let stream = get(body, "stream").is_some_and(J::truthy);
    let options = get(body, "stream_options").filter(|o| o.truthy());
    let include_usage = match options {
        None => false,
        Some(J::Obj(o)) => {
            if !stream {
                return Err(refuse(
                    "'stream_options' is only allowed when 'stream' is true",
                    Some("stream_options"),
                    Some("invalid_value"),
                ));
            }
            get(o, "include_usage").is_some_and(J::truthy)
        }
        Some(_) => {
            return Err(refuse(
                "'stream_options' must be an object",
                Some("stream_options"),
                Some("invalid_value"),
            ))
        }
    };
    let model = match model.unwrap() {
        J::Str(s) => s.clone(),
        other => other.dumps(),
    };
    Ok((model, stream, include_usage))
}

// --- PARAM_POLICY -----------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Support {
    Honoured,
    Unsupported,
    Platform,
}

struct Spec {
    support: Support,
    reason: &'static str,
    capability: Option<&'static str>,
}

const fn honoured(capability: Option<&'static str>) -> Spec {
    Spec {
        support: Support::Honoured,
        reason: "",
        capability,
    }
}

fn policy(field: &str) -> Option<Spec> {
    use Support::*;
    let other = |support, reason| {
        Some(Spec {
            support,
            reason,
            capability: None,
        })
    };
    Some(match field {
        "model"
        | "messages"
        | "stream"
        | "temperature"
        | "top_p"
        | "max_tokens"
        | "max_completion_tokens"
        | "stop"
        | "frequency_penalty"
        | "presence_penalty" => honoured(None),
        "stream_options" => honoured(Some("terminal_metadata")),
        "response_format" => honoured(Some("response_format")),
        "tools" | "tool_choice" | "functions" | "function_call" => honoured(Some("tools")),
        "logprobs" | "top_logprobs" => honoured(Some("logprobs")),
        "n" => honoured(Some("n_choices")),
        "logit_bias" => honoured(Some("logit_bias")),
        "web_search_options" => honoured(Some("web_search")),
        "reasoning_effort" => honoured(Some("reasoning_effort")),
        "seed" | "parallel_tool_calls" => honoured(Some("llama_cpp_engine")),
        // Not OpenAI's; best-effort like seed.
        "top_k" | "min_p" => honoured(Some("sampling_topk_minp_v1")),
        "prediction" => return other(
            Unsupported,
            "'prediction' (Predicted Outputs) is not supported: speculative decoding here needs a \
             second draft model chosen when the node loads, and there is no way to speculate \
             against per-request text.",
        ),
        "verbosity" => {
            return other(
                Unsupported,
                "'verbosity' is not supported: the inference engine has no equivalent.",
            )
        }
        "moderation" => return other(
            Unsupported,
            "'moderation' is not supported: there is no moderation pipeline here, so no request \
             can be moderated and 'refusal' is always null.",
        ),
        "modalities" => {
            return other(
                Unsupported,
                "'modalities' is not supported: nodes load text models only, so text is the only \
             output modality available.",
            )
        }
        "audio" => {
            return other(
                Unsupported,
                "'audio' output is not supported: nodes load text models only.",
            )
        }
        "user" => {
            return other(
                Platform,
                "'user' is accepted and inert: callers are already identified by organization and \
             API key, and there is no per-end-user abuse tooling for it to feed.",
            )
        }
        "safety_identifier" => {
            return other(
                Platform,
                "'safety_identifier' is accepted and inert: there is no safety pipeline here to \
             enforce policy against.",
            )
        }
        "store" => return other(
            Platform,
            "'store' is accepted and inert: completions are not persisted server-side, and there \
             is no endpoint to retrieve them from.",
        ),
        "metadata" => return other(
            Platform,
            "'metadata' is accepted and inert: it is meaningless without 'store', which is itself \
             inert.",
        ),
        "service_tier" => return other(
            Platform,
            "'service_tier' is accepted and inert: there is one dispatch path and no processing \
             tiers.",
        ),
        "prompt_cache_key" => return other(
            Platform,
            "'prompt_cache_key' is accepted and inert: a node caches one conversation per model, \
             the last it served, so there is nothing to key.",
        ),
        "prompt_cache_retention" => {
            return other(
                Platform,
                "'prompt_cache_retention' is accepted and inert: a node keeps the last \
             conversation per model in its prefix cache until the next one replaces it.",
            )
        }
        "prompt_cache_options" => {
            return other(
                Platform,
                "'prompt_cache_options' is accepted and inert: a node's prefix cache has no \
             options.",
            )
        }
        _ => return None,
    })
}

/// `DEFAULT_IGNORED_PARAMS`: accepted and dropped whatever the node.
const FORCED_IGNORE: &[&str] = &[
    "user",
    "safety_identifier",
    "store",
    "metadata",
    "service_tier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "prompt_cache_options",
    "seed",
    "top_k",
    "min_p",
];
/// `BEST_EFFORT_PARAMS`.
const BEST_EFFORT: &[&str] = &["seed", "top_k", "min_p"];

fn is_default_noop(field: &str, value: &J) -> bool {
    match field {
        "n" => value.equals_one(),
        "parallel_tool_calls" => matches!(value, J::Bool(true)),
        _ => false,
    }
}

fn needed_capabilities(field: &str, value: &J) -> BTreeSet<&'static str> {
    let mut out = BTreeSet::new();
    if let Some(cap) = policy(field).and_then(|s| s.capability) {
        out.insert(cap);
    }
    let forced_choice = match (field, value) {
        ("tool_choice", J::Str(s)) => s == "required",
        ("tool_choice", J::Obj(_)) | ("function_call", J::Obj(_)) => true,
        _ => false,
    };
    if forced_choice {
        out.insert("llama_cpp_engine");
    }
    out
}

fn resolve_params(body: &[(String, J)], caps: &BTreeSet<&str>) -> Result<Vec<String>, Refusal> {
    let mut ignored = Vec::new();
    for (field, value) in body {
        if value.is_null() {
            continue;
        }
        let Some(spec) = policy(field) else { continue };
        if is_default_noop(field, value) {
            continue;
        }
        if spec.support == Support::Honoured {
            let missing: Vec<&str> = needed_capabilities(field, value)
                .into_iter()
                .filter(|c| !caps.contains(c))
                .collect();
            let Some(first) = missing.first() else {
                continue;
            };
            if BEST_EFFORT.contains(&field.as_str()) && FORCED_IGNORE.contains(&field.as_str()) {
                ignored.push(field.clone());
                continue;
            }
            return Err(refuse(
                &format!(
                    "'{field}' is supported, but the node serving this model does not advertise \
                     the '{first}' capability. Update the desktop app on the node, or route to one \
                     that has."
                ),
                Some(field),
                Some("unsupported_by_node"),
            ));
        }
        if FORCED_IGNORE.contains(&field.as_str()) {
            ignored.push(field.clone());
            continue;
        }
        return Err(refuse(
            spec.reason,
            Some(field),
            Some("unsupported_parameter"),
        ));
    }
    Ok(ignored)
}

// --- messages ---------------------------------------------------------------

fn bad_message(index: usize, field: &str, message: &str, code: &str) -> Refusal {
    let param = if field.is_empty() {
        format!("messages[{index}]")
    } else {
        format!("messages[{index}].{field}")
    };
    refuse(message, Some(&param), Some(code))
}

fn message_text(index: usize, content: &J) -> Result<String, Refusal> {
    let parts = match content {
        J::Str(s) => return Ok(s.clone()),
        J::Arr(parts) => parts,
        _ => {
            return Err(bad_message(
                index,
                "content",
                "'content' must be a string or an array of content parts",
                "invalid_value",
            ))
        }
    };
    let mut text = String::new();
    for part in parts {
        let Some(part) = part.as_obj() else {
            return Err(bad_message(
                index,
                "content",
                "each content part must be an object",
                "invalid_value",
            ));
        };
        let kind = get(part, "type");
        if kind.and_then(J::as_str) != Some("text") {
            let shown = match kind {
                None => "None".to_string(),
                Some(J::Str(s)) => s.clone(),
                Some(other) => other.dumps(),
            };
            return Err(bad_message(
                index,
                "content",
                &format!(
                    "content parts of type '{shown}' are not supported: nodes load text models \
                     only, so image, audio and file input cannot be read."
                ),
                "unsupported_content_part",
            ));
        }
        match get(part, "text").filter(|t| t.truthy()) {
            None => {}
            Some(J::Str(s)) => text.push_str(s),
            Some(_) => {
                return Err(bad_message(
                    index,
                    "content",
                    "each text part's 'text' must be a string",
                    "invalid_value",
                ))
            }
        }
    }
    Ok(text)
}

fn parse_messages(
    raw: &[J],
    caps: &BTreeSet<&str>,
) -> Result<(Vec<ChatMessage>, BTreeSet<String>), Refusal> {
    let mut messages = Vec::new();
    let mut required = BTreeSet::new();
    for (index, raw) in raw.iter().enumerate() {
        let Some(m) = raw.as_obj() else {
            return Err(bad_message(
                index,
                "",
                "each message must be an object",
                "invalid_value",
            ));
        };
        let Some(raw_role) = get(m, "role").and_then(J::as_str) else {
            return Err(bad_message(
                index,
                "role",
                "'role' must be a string",
                "invalid_value",
            ));
        };
        let mut role = if raw_role == "developer" {
            "system"
        } else {
            raw_role
        };
        if role == "tool" || role == "function" {
            if !caps.contains("tools") {
                return Err(bad_message(
                    index,
                    "role",
                    &format!(
                        "messages with role '{raw_role}' need tool support, and the node serving \
                         this model does not advertise the 'tools' capability."
                    ),
                    "unsupported_by_node",
                ));
            }
            required.insert("tools".to_string());
            role = "tool";
        } else if !matches!(role, "system" | "user" | "assistant") {
            return Err(bad_message(
                index,
                "role",
                &format!(
                    "'{role}' is not a supported message role. Use one of: system, developer, \
                     user, assistant, tool."
                ),
                "invalid_value",
            ));
        }

        let tool_calls = get(m, "tool_calls");
        if let Some(calls) = tool_calls {
            if !caps.contains("tools") {
                return Err(bad_message(
                    index,
                    "tool_calls",
                    "replaying an assistant turn's 'tool_calls' needs tool support, and the node \
                     serving this model does not advertise the 'tools' capability.",
                    "unsupported_by_node",
                ));
            }
            if !calls.as_arr().is_some_and(|a| !a.is_empty()) {
                return Err(bad_message(
                    index,
                    "tool_calls",
                    "'tool_calls' must be a non-empty array",
                    "invalid_value",
                ));
            }
            required.insert("tools".to_string());
        }

        let tool_call_id = if role == "tool" {
            match get(m, "tool_call_id").and_then(J::as_str) {
                Some(id) => Some(id.to_string()),
                None => {
                    return Err(bad_message(
                        index,
                        "tool_call_id",
                        "a message with role 'tool' must have a 'tool_call_id'",
                        "missing_required_parameter",
                    ))
                }
            }
        } else {
            None
        };

        let content = if !has(m, "content") {
            if tool_calls.is_none() {
                return Err(bad_message(
                    index,
                    "content",
                    "each message must have a 'content' field",
                    "missing_required_parameter",
                ));
            }
            String::new()
        } else {
            message_text(index, get(m, "content").unwrap_or(&J::Str(String::new())))?
        };

        let name = match get(m, "name") {
            None => None,
            Some(J::Str(s)) => Some(s.clone()),
            Some(_) => {
                return Err(bad_message(
                    index,
                    "name",
                    "'name' must be a string",
                    "invalid_value",
                ))
            }
        };

        messages.push(ChatMessage {
            role: role.to_string(),
            content,
            name,
            tool_calls: tool_calls.map(J::dumps),
            tool_call_id,
        });
    }
    Ok((messages, required))
}

// --- sampling and the other fields -----------------------------------------

struct Sampling {
    temperature: Option<f32>,
    top_p: Option<f32>,
    max_tokens: Option<u32>,
    seed: Option<i64>,
    stop: Vec<String>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
}

/// `_number`: `low` and `high` as Python's `{:g}` prints them.
fn number(body: &[(String, J)], key: &str, low: f64, high: f64) -> Result<Option<f32>, String> {
    let Some(v) = get(body, key) else {
        return Ok(None);
    };
    match v.as_number() {
        Some(x) if (low..=high).contains(&x) => Ok(Some(x as f32)),
        _ => Err(format!("'{key}' must be a number between {low} and {high}")),
    }
}

fn integer(body: &[(String, J)], key: &str, low: Option<i64>) -> Result<Option<i64>, String> {
    let Some(v) = get(body, key) else {
        return Ok(None);
    };
    match v.as_int() {
        Some(x) if low.is_none_or(|l| x >= l) => Ok(Some(x)),
        _ => Err(match low {
            Some(l) => format!("'{key}' must be an integer greater than or equal to {l}"),
            None => format!("'{key}' must be an integer"),
        }),
    }
}

const MAX_STOP_SEQUENCES: usize = 4;

fn parse_sampling(body: &[(String, J)]) -> Result<Sampling, String> {
    let max_tokens = match integer(body, "max_completion_tokens", Some(1))? {
        Some(n) => Some(n),
        None => integer(body, "max_tokens", Some(1))?,
    };
    let max_tokens = max_tokens
        .map(|n| u32::try_from(n).map_err(|_| "'max_tokens' is too large".to_string()))
        .transpose()?;
    let temperature = number(body, "temperature", 0.0, 2.0)?;
    let top_p = number(body, "top_p", 0.0, 1.0)?;
    let seed = integer(body, "seed", None)?;
    let stop = match get(body, "stop") {
        None => vec![],
        Some(J::Str(s)) => vec![s.clone()],
        Some(J::Arr(a))
            if a.len() <= MAX_STOP_SEQUENCES && a.iter().all(|s| s.as_str().is_some()) =>
        {
            a.iter()
                .filter_map(|s| s.as_str().map(String::from))
                .collect()
        }
        Some(_) => {
            return Err(format!(
                "'stop' must be a string or an array of up to {MAX_STOP_SEQUENCES} strings"
            ))
        }
    };
    Ok(Sampling {
        temperature,
        top_p,
        max_tokens,
        seed,
        stop,
        frequency_penalty: number(body, "frequency_penalty", -2.0, 2.0)?,
        presence_penalty: number(body, "presence_penalty", -2.0, 2.0)?,
        top_k: integer(body, "top_k", Some(0))?.map(|k| u32::try_from(k).unwrap_or(u32::MAX)),
        min_p: number(body, "min_p", 0.0, 1.0)?,
    })
}

fn parse_response_format(body: &[(String, J)]) -> Result<Option<String>, String> {
    let Some(value) = get(body, "response_format") else {
        return Ok(None);
    };
    let Some(obj) = value.as_obj() else {
        return Err("'response_format' must be an object".into());
    };
    let kind = get(obj, "type").and_then(J::as_str);
    if !matches!(kind, Some("text" | "json_object" | "json_schema")) {
        return Err("'response_format.type' must be one of: text, json_object, json_schema".into());
    }
    if kind == Some("text") {
        return Ok(None);
    }
    if kind == Some("json_schema") {
        let Some(wrapper) = get(obj, "json_schema").and_then(J::as_obj) else {
            return Err(
                "'response_format.json_schema' must be an object when type is 'json_schema'".into(),
            );
        };
        if get(wrapper, "schema").and_then(J::as_obj).is_none() {
            return Err("'response_format.json_schema.schema' must be a JSON Schema object".into());
        }
    }
    Ok(Some(value.dumps()))
}

fn validate_tool(index: usize, tool: &J) -> Result<(), String> {
    let Some(tool) = tool.as_obj() else {
        return Err(format!("'tools[{index}]' must be an object"));
    };
    if get(tool, "type").and_then(J::as_str) != Some("function") {
        return Err(format!("'tools[{index}].type' must be 'function'"));
    }
    let named = get(tool, "function")
        .and_then(J::as_obj)
        .is_some_and(|f| get(f, "name").and_then(J::as_str).is_some());
    if !named {
        return Err(format!("'tools[{index}].function.name' is required"));
    }
    Ok(())
}

fn parse_tools(body: &[(String, J)]) -> Result<(Option<String>, Option<String>), String> {
    let mut tools = get(body, "tools").cloned();
    let functions = get(body, "functions");
    if tools.is_some() && functions.is_some() {
        return Err("'tools' and the deprecated 'functions' cannot both be set".into());
    }
    if let (None, Some(functions)) = (&tools, functions) {
        let list = functions
            .as_arr()
            .filter(|a| !a.is_empty())
            .ok_or("'functions' must be a non-empty array")?;
        let mut translated = Vec::new();
        for (index, f) in list.iter().enumerate() {
            let named = f
                .as_obj()
                .is_some_and(|o| get(o, "name").and_then(J::as_str).is_some());
            if !named {
                return Err(format!("'functions[{index}].name' is required"));
            }
            translated.push(J::Obj(vec![
                ("type".into(), J::Str("function".into())),
                ("function".into(), f.clone()),
            ]));
        }
        tools = Some(J::Arr(translated));
    }
    if let Some(t) = &tools {
        let list = t
            .as_arr()
            .filter(|a| !a.is_empty())
            .ok_or("'tools' must be a non-empty array")?;
        for (index, tool) in list.iter().enumerate() {
            validate_tool(index, tool)?;
        }
    }

    let mut choice = get(body, "tool_choice").cloned();
    let function_call = get(body, "function_call");
    if choice.is_some() && function_call.is_some() {
        return Err("'tool_choice' and the deprecated 'function_call' cannot both be set".into());
    }
    if let (None, Some(call)) = (&choice, function_call) {
        choice = Some(match call {
            J::Str(_) => call.clone(),
            J::Obj(o) if get(o, "name").and_then(J::as_str).is_some() => J::Obj(vec![
                ("type".into(), J::Str("function".into())),
                (
                    "function".into(),
                    J::Obj(vec![("name".into(), get(o, "name").unwrap().clone())]),
                ),
            ]),
            _ => return Err("'function_call' must be 'none', 'auto', or {\"name\": ...}".into()),
        });
    }
    if let Some(c) = &choice {
        match c {
            J::Str(s) => {
                if !matches!(s.as_str(), "none" | "auto" | "required") {
                    return Err(
                        "'tool_choice' must be 'none', 'auto', 'required', or an object".into(),
                    );
                }
            }
            J::Obj(o) => {
                let named = get(o, "type").and_then(J::as_str) == Some("function")
                    && get(o, "function")
                        .filter(|f| f.truthy())
                        .and_then(J::as_obj)
                        .is_some_and(|f| get(f, "name").and_then(J::as_str).is_some());
                if !named {
                    return Err("'tool_choice' object must be {\"type\": \"function\", \
                                \"function\": {\"name\": ...}}"
                        .into());
                }
            }
            _ => return Err("'tool_choice' must be a string or an object".into()),
        }
        if tools.is_none() {
            return Err("'tool_choice' requires 'tools'".into());
        }
    }
    Ok((tools.map(|t| t.dumps()), choice.map(|c| c.dumps())))
}

const MAX_TOP_LOGPROBS: i64 = 20;

fn parse_logprobs(body: &[(String, J)]) -> Result<(bool, Option<u32>), String> {
    let logprobs = match get(body, "logprobs") {
        None => None,
        Some(J::Bool(b)) => Some(*b),
        Some(_) => return Err("'logprobs' must be a boolean".into()),
    };
    let Some(top) = get(body, "top_logprobs") else {
        return Ok((logprobs.unwrap_or(false), None));
    };
    let top = top
        .as_int()
        .filter(|t| (0..=MAX_TOP_LOGPROBS).contains(t))
        .ok_or(format!(
            "'top_logprobs' must be an integer between 0 and {MAX_TOP_LOGPROBS}"
        ))?;
    if logprobs != Some(true) {
        return Err("'top_logprobs' requires 'logprobs' to be true".into());
    }
    Ok((true, Some(top as u32)))
}

const MAX_N_CHOICES: i64 = 8;

fn parse_n(body: &[(String, J)]) -> Result<Option<u32>, String> {
    let Some(v) = get(body, "n") else {
        return Ok(None);
    };
    let n = v
        .as_int()
        .filter(|n| *n >= 1)
        .ok_or("'n' must be an integer greater than or equal to 1")?;
    if n > MAX_N_CHOICES {
        return Err(format!("'n' must be at most {MAX_N_CHOICES}"));
    }
    Ok((n != 1).then_some(n as u32))
}

const LOGIT_BIAS_LIMIT: f64 = 100.0;

fn parse_logit_bias(body: &[(String, J)]) -> Result<HashMap<u32, f32>, String> {
    let Some(v) = get(body, "logit_bias") else {
        return Ok(HashMap::new());
    };
    let Some(obj) = v.as_obj() else {
        return Err("'logit_bias' must be an object mapping token ids to biases".into());
    };
    let mut out = HashMap::new();
    for (key, bias) in obj {
        let Some(id) = python_int(key) else {
            return Err(format!(
                "'logit_bias' keys must be token ids; got {}",
                python_repr(key)
            ));
        };
        if id < 0 {
            return Err(format!(
                "'logit_bias' token ids must not be negative; got {id}"
            ));
        }
        let bias = bias
            .as_number()
            .filter(|b| (-LOGIT_BIAS_LIMIT..=LOGIT_BIAS_LIMIT).contains(b))
            .ok_or("'logit_bias' values must be numbers between -100 and 100")?;
        let id =
            u32::try_from(id).map_err(|_| format!("'logit_bias' token id {id} is too large"))?;
        out.insert(id, bias as f32);
    }
    Ok(out)
}

/// Python's `int(s)` for a decimal string: surrounding whitespace, a sign, and
/// single underscores between digits.
fn python_int(s: &str) -> Option<i64> {
    let t = s.trim();
    let (negative, digits) = match t.as_bytes().first()? {
        b'-' => (true, &t[1..]),
        b'+' => (false, &t[1..]),
        _ => (false, t),
    };
    if digits.is_empty()
        || digits.starts_with('_')
        || digits.ends_with('_')
        || digits.contains("__")
        || !digits.chars().all(|c| c.is_ascii_digit() || c == '_')
    {
        return None;
    }
    let n: i64 = digits.replace('_', "").parse().ok()?;
    Some(if negative { -n } else { n })
}

/// Python's `repr` of a string, as the refusal quotes a key.
fn python_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

const SEARCH_CONTEXT_SIZES: &[&str] = &["low", "medium", "high"];
const USER_LOCATION_FIELDS: &[&str] = &["city", "country", "region", "timezone"];

fn parse_web_search_options(body: &[(String, J)]) -> Result<Option<String>, String> {
    let Some(v) = get(body, "web_search_options") else {
        return Ok(None);
    };
    let Some(obj) = v.as_obj() else {
        return Err("'web_search_options' must be an object".into());
    };
    if let Some(size) = get(obj, "search_context_size") {
        if !size
            .as_str()
            .is_some_and(|s| SEARCH_CONTEXT_SIZES.contains(&s))
        {
            return Err(
                "'web_search_options.search_context_size' must be one of: low, medium, high".into(),
            );
        }
    }
    let Some(location) = get(obj, "user_location") else {
        return Ok(Some(v.dumps()));
    };
    let approximate_type = location
        .as_obj()
        .is_some_and(|l| get(l, "type").and_then(J::as_str) == Some("approximate"));
    if !approximate_type {
        return Err("'web_search_options.user_location.type' must be 'approximate'".into());
    }
    let Some(approximate) = get(location.as_obj().unwrap(), "approximate").and_then(J::as_obj)
    else {
        return Err("'web_search_options.user_location.approximate' must be an object".into());
    };
    for name in USER_LOCATION_FIELDS {
        if let Some((_, value)) = approximate.iter().find(|(k, _)| k == name) {
            if value.as_str().is_none() {
                return Err(format!(
                    "'web_search_options.user_location.approximate.{name}' must be a string"
                ));
            }
        }
    }
    let filled = J::Obj(
        USER_LOCATION_FIELDS
            .iter()
            .map(|name| {
                let value = approximate
                    .iter()
                    .find(|(k, _)| k == name)
                    .map(|(_, v)| v.clone())
                    .unwrap_or(J::Str(String::new()));
                (name.to_string(), value)
            })
            .collect(),
    );
    let mut out = obj.to_vec();
    for slot in out.iter_mut().filter(|(k, _)| k == "user_location") {
        slot.1 = J::Obj(vec![
            ("type".into(), J::Str("approximate".into())),
            ("approximate".into(), filled.clone()),
        ]);
    }
    Ok(Some(J::Obj(out).dumps()))
}

const OPENAI_REASONING_EFFORTS: &[&str] =
    &["none", "minimal", "low", "medium", "high", "xhigh", "max"];
const SUPPORTED_REASONING_EFFORTS: &[&str] = &["low", "medium", "high"];

fn parse_reasoning_effort(body: &[(String, J)]) -> Result<Option<String>, String> {
    let Some(v) = get(body, "reasoning_effort") else {
        return Ok(None);
    };
    let Some(effort) = v.as_str().filter(|s| OPENAI_REASONING_EFFORTS.contains(s)) else {
        return Err(format!(
            "'reasoning_effort' must be one of: {}",
            OPENAI_REASONING_EFFORTS.join(", ")
        ));
    };
    if !SUPPORTED_REASONING_EFFORTS.contains(&effort) {
        return Err(format!(
            "'reasoning_effort: \"{effort}\"' is not supported: the inference engine expresses \
             only {}. Pick one of those rather than have this rounded silently.",
            SUPPORTED_REASONING_EFFORTS.join(", ")
        ));
    }
    Ok(Some(effort.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_int_takes_what_int_of_a_string_takes() {
        assert_eq!(python_int(" 7 "), Some(7));
        assert_eq!(python_int("+5"), Some(5));
        assert_eq!(python_int("-1"), Some(-1));
        assert_eq!(python_int("1_000"), Some(1000));
        for bad in ["", "abc", "1.0", "_1", "1_", "1__0", "0x10", "--1"] {
            assert_eq!(python_int(bad), None, "{bad}");
        }
    }

    #[test]
    fn python_repr_quotes_like_python() {
        assert_eq!(python_repr("abc"), "'abc'");
        assert_eq!(python_repr("it's"), "\"it's\"");
        assert_eq!(python_repr("a'\"b"), "'a\\'\"b'");
        assert_eq!(python_repr("a\nb"), "'a\\nb'");
    }

    #[test]
    fn a_repeated_key_keeps_its_place_and_takes_the_last_value() {
        let j: J = serde_json::from_str(r#"{"a": 1, "b": 2, "a": 3}"#).unwrap();
        let J::Obj(o) = j else { panic!() };
        assert_eq!(o[0].0, "a");
        assert_eq!(o[0].1, J::Num(3.into()));
        assert_eq!(o.len(), 2);
    }
}
