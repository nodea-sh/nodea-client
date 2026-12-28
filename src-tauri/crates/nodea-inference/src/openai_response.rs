//! A node's `GeneratedText` stream as the public API answers it (its
//! streaming and non-streaming handlers): the local endpoint answers a
//! request served by a peer, or relayed through nodea, in the same shape and
//! with the same statuses (P2P project 2 §4.4).

use nodea_proto::GeneratedText;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub const SYSTEM_FINGERPRINT: &str = "fp_nodea_local";
pub const IGNORED_PARAMS_HEADER: &str = "x-nodea-ignored-params";

const EMPTY_STREAM_MESSAGE: &str =
    "The node serving this model closed the connection without generating a response.";

/// What happened, per choice, as `inference_dispatch` names it.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Started(u32),
    Text {
        index: u32,
        text: String,
        logprob: Option<Value>,
    },
    /// The next pieces of the tool calls, as OpenAI's delta.tool_calls.
    ToolCallDeltas {
        index: u32,
        deltas: Vec<Value>,
    },
    /// The model's reasoning, apart from its answer (`reasoning_content`).
    Reasoning {
        index: u32,
        text: String,
    },
    ToolCalls {
        index: u32,
        calls: Vec<Value>,
    },
    Finish {
        index: u32,
        reason: String,
    },
    Done(Option<Usage>),
    Failed(Failure),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    pub kind: &'static str,
    pub message: String,
    pub code: Option<String>,
}

const POOL_ERROR_KINDS: &[&str] = &["pool_member_lost", "pool_backpressure", "pool_link_failed"];

/// `classify_error_token` after `servicer.error_kind_of`.
fn classify(t: &GeneratedText) -> Failure {
    let error = t.error.clone().unwrap_or_default();
    let or = |default: &str| {
        if error.is_empty() {
            default.to_string()
        } else {
            error.clone()
        }
    };
    match t.error_code.as_deref() {
        Some("context_length_exceeded") => Failure {
            kind: "context_length_exceeded",
            message: or("The prompt does not fit the model's context window."),
            code: None,
        },
        Some("invalid_request") => Failure {
            kind: "invalid_request",
            message: or("The node serving this model cannot serve this request."),
            code: None,
        },
        // Only from nodea (a request relayed for the local endpoint): it
        // timed out waiting for the node serving it.
        Some("timeout") => Failure {
            kind: "timeout",
            message: or("Timed out waiting for the node serving this model."),
            code: None,
        },
        Some(code) if POOL_ERROR_KINDS.contains(&code) => Failure {
            kind: "pool",
            message: or("The devices serving this model could not finish the request."),
            code: Some(code.to_string()),
        },
        _ => Failure {
            kind: "node_error",
            message: or("The node serving this model reported an error."),
            code: None,
        },
    }
}

/// `Dispatch.events`: fold tokens into events, ending in `Done` or `Failed`.
#[derive(Default)]
pub struct Events {
    started: BTreeSet<u32>,
    last_usage: Option<Option<Usage>>,
    over: bool,
}

impl Events {
    pub fn feed(&mut self, t: &GeneratedText) -> Vec<Event> {
        if self.over {
            return vec![];
        }
        if t.error.is_some() {
            self.over = true;
            return vec![Event::Failed(classify(t))];
        }
        self.last_usage = Some(t.usage.as_ref().map(|u| Usage {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
        }));
        let index = t.choice_index.unwrap_or(0);
        let mut out = Vec::new();
        if self.started.insert(index) {
            out.push(Event::Started(index));
        }
        if let Some(text) = t.reasoning.as_deref().filter(|r| !r.is_empty()) {
            out.push(Event::Reasoning {
                index,
                text: text.to_string(),
            });
        }
        let logprob = t
            .logprobs
            .as_deref()
            .and_then(|l| serde_json::from_str::<Value>(l).ok());
        if !t.text.is_empty() || logprob.is_some() {
            out.push(Event::Text {
                index,
                text: t.text.clone(),
                logprob,
            });
        }
        if let Some(deltas) = t.tool_call_deltas.as_deref() {
            if let Ok(Value::Array(deltas)) = serde_json::from_str(deltas) {
                out.push(Event::ToolCallDeltas { index, deltas });
            }
        }
        if let Some(calls) = t.tool_calls.as_deref() {
            if let Ok(Value::Array(calls)) = serde_json::from_str(calls) {
                out.push(Event::ToolCalls { index, calls });
            }
        }
        if let Some(reason) = t.finish_reason.as_deref().filter(|r| !r.is_empty()) {
            out.push(Event::Finish {
                index,
                reason: reason.to_string(),
            });
        }
        out
    }

    /// The stream closed: `Done`, or `Failed` if it never said anything.
    pub fn end(&mut self) -> Option<Event> {
        if self.over {
            return None;
        }
        self.over = true;
        Some(match self.last_usage {
            None => Event::Failed(Failure {
                kind: "empty",
                message: EMPTY_STREAM_MESSAGE.into(),
                code: None,
            }),
            Some(usage) => Event::Done(usage),
        })
    }
}

/// An HTTP error in OpenAI's envelope.
#[derive(Clone, Debug, PartialEq)]
pub struct ErrorResponse {
    pub status: u16,
    pub body: Value,
    pub retry_after: Option<&'static str>,
}

/// `_STATUS_ERROR_TYPES`.
pub fn error_type(status: u16) -> &'static str {
    match status {
        400 | 404 | 405 | 409 | 413 | 415 | 422 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        408 | 504 => "timeout_error",
        429 => "rate_limit_error",
        _ => "server_error",
    }
}

pub fn error_body(
    message: &str,
    error_type: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> Value {
    json!({"error": {"message": message, "type": error_type, "param": param, "code": code}})
}

/// `openai_error`: the type follows the status.
pub fn openai_error(
    status: u16,
    message: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> ErrorResponse {
    ErrorResponse {
        status,
        body: error_body(message, error_type(status), param, code),
        retry_after: None,
    }
}

/// `_failure_fields`: (status, type, param, code).
fn failure_fields(f: &Failure) -> (u16, &'static str, Option<&'static str>, String) {
    match f.kind {
        "context_length_exceeded" => (
            400,
            "invalid_request_error",
            Some("messages"),
            "context_length_exceeded".into(),
        ),
        "invalid_request" => (400, "invalid_request_error", None, "invalid_value".into()),
        "pool" => (
            503,
            "server_error",
            None,
            f.code.clone().unwrap_or_default(),
        ),
        "timeout" => (504, "timeout_error", None, "timeout".into()),
        _ => (502, "server_error", None, "node_error".into()),
    }
}

/// `_failure_response`.
pub fn failure_response(f: &Failure) -> ErrorResponse {
    let (status, kind, param, code) = failure_fields(f);
    ErrorResponse {
        status,
        body: error_body(&f.message, kind, param, Some(&code)),
        retry_after: (status == 503).then_some(if f.code.as_deref() == Some("pool_link_failed") {
            "1"
        } else {
            "5"
        }),
    }
}

/// Who the response is for: the same three fields on every chunk.
#[derive(Clone, Debug)]
pub struct Completion {
    pub id: String,
    pub model: String,
    pub created: i64,
}

impl Completion {
    fn envelope(&self, object: &str, choices: Vec<Value>) -> Value {
        json!({
            "id": self.id,
            "object": object,
            "created": self.created,
            "model": self.model,
            "system_fingerprint": SYSTEM_FINGERPRINT,
            "choices": choices,
        })
    }
}

fn choice_json(
    index: u32,
    message: Option<Value>,
    delta: Option<Value>,
    finish_reason: Option<&str>,
    logprobs: &[Value],
) -> Value {
    let mut c = serde_json::Map::new();
    c.insert("index".into(), json!(index));
    if let Some(m) = message {
        c.insert("message".into(), m);
    }
    if let Some(d) = delta {
        c.insert("delta".into(), d);
    }
    c.insert(
        "logprobs".into(),
        if logprobs.is_empty() {
            Value::Null
        } else {
            json!({ "content": logprobs })
        },
    );
    c.insert("finish_reason".into(), json!(finish_reason));
    Value::Object(c)
}

fn usage_json(u: &Usage) -> Value {
    json!({
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "total_tokens": u.prompt_tokens + u.completion_tokens,
    })
}

fn sse(payload: &Value) -> String {
    format!("data: {payload}\n\n")
}

pub const SSE_DONE: &str = "data: [DONE]\n\n";

/// What to do with the HTTP response after one event of a stream.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamStep {
    /// Write these (opening the 200 first if nothing went out yet).
    Write(Vec<String>),
    /// Nothing went out yet: answer with this error instead.
    Fail(ErrorResponse),
    /// Write these, then close the stream.
    Close(Vec<String>),
}

/// `_handle_streaming_completion`, one event at a time.
pub struct StreamWriter {
    completion: Completion,
    include_usage: bool,
    opened: bool,
    started: BTreeSet<u32>,
    finished: BTreeMap<u32, String>,
    usage: Option<Usage>,
    /// Choices whose tool calls arrived as deltas.
    streamed_calls: BTreeSet<u32>,
}

impl StreamWriter {
    pub fn new(completion: Completion, include_usage: bool) -> Self {
        Self {
            completion,
            include_usage,
            opened: false,
            started: BTreeSet::new(),
            finished: BTreeMap::new(),
            usage: None,
            streamed_calls: BTreeSet::new(),
        }
    }

    /// Whether the 200 and its headers went out.
    pub fn opened(&self) -> bool {
        self.opened
    }

    fn chunk(&self, index: u32, delta: Value, reason: Option<&str>, logprobs: &[Value]) -> String {
        sse(&self.completion.envelope(
            "chat.completion.chunk",
            vec![choice_json(index, None, Some(delta), reason, logprobs)],
        ))
    }

    pub fn on(&mut self, event: Event) -> StreamStep {
        match event {
            Event::Failed(f) => {
                if !self.opened {
                    return StreamStep::Fail(failure_response(&f));
                }
                // An error chunk and no [DONE]: a truncated stream.
                let (_, kind, param, code) = failure_fields(&f);
                StreamStep::Close(vec![sse(&error_body(&f.message, kind, param, Some(&code)))])
            }
            Event::Done(usage) => {
                self.usage = usage;
                let mut out = Vec::new();
                for index in self
                    .started
                    .iter()
                    .filter(|i| !self.finished.contains_key(i))
                {
                    out.push(self.chunk(*index, json!({}), Some("stop"), &[]));
                }
                if self.include_usage {
                    let mut payload = self.completion.envelope("chat.completion.chunk", vec![]);
                    payload["usage"] = self.usage.as_ref().map(usage_json).unwrap_or(Value::Null);
                    out.push(sse(&payload));
                }
                out.push(SSE_DONE.to_string());
                StreamStep::Close(out)
            }
            Event::Started(index) => {
                self.opened = true;
                self.started.insert(index);
                StreamStep::Write(vec![self.chunk(
                    index,
                    json!({"role": "assistant", "content": ""}),
                    None,
                    &[],
                )])
            }
            Event::Text {
                index,
                text,
                logprob,
            } => {
                self.opened = true;
                if text.is_empty() {
                    return StreamStep::Write(vec![]);
                }
                let logprobs: Vec<Value> = logprob.into_iter().collect();
                StreamStep::Write(vec![self.chunk(
                    index,
                    json!({ "content": text }),
                    None,
                    &logprobs,
                )])
            }
            Event::Reasoning { index, text } => {
                self.opened = true;
                StreamStep::Write(vec![self.chunk(
                    index,
                    json!({ "reasoning_content": text }),
                    None,
                    &[],
                )])
            }
            Event::ToolCallDeltas { index, deltas } => {
                self.opened = true;
                self.streamed_calls.insert(index);
                StreamStep::Write(vec![self.chunk(
                    index,
                    json!({ "tool_calls": deltas }),
                    None,
                    &[],
                )])
            }
            // A choice whose calls were streamed already sent them.
            Event::ToolCalls { index, .. } if self.streamed_calls.contains(&index) => {
                StreamStep::Write(vec![])
            }
            Event::ToolCalls { index, calls } => {
                self.opened = true;
                StreamStep::Write(vec![self.chunk(
                    index,
                    json!({ "tool_calls": calls }),
                    None,
                    &[],
                )])
            }
            Event::Finish { index, reason } => {
                self.opened = true;
                let chunk = self.chunk(index, json!({}), Some(&reason), &[]);
                self.finished.insert(index, reason);
                StreamStep::Write(vec![chunk])
            }
        }
    }
}

#[derive(Default)]
struct Choice {
    text: String,
    reasoning: String,
    tool_calls: Vec<Value>,
    logprobs: Vec<Value>,
    finish_reason: Option<String>,
}

/// `_handle_non_streaming_completion` and `ChoiceAccumulator`.
pub struct Accumulator {
    completion: Completion,
    choices: BTreeMap<u32, Choice>,
}

impl Accumulator {
    pub fn new(completion: Completion) -> Self {
        Self {
            completion,
            choices: BTreeMap::new(),
        }
    }

    /// Fold in one event: `Some` when the response is complete.
    pub fn on(&mut self, event: Event) -> Option<Result<Value, ErrorResponse>> {
        match event {
            Event::Failed(f) => Some(Err(failure_response(&f))),
            Event::Done(usage) => Some(Ok(self.response(usage))),
            Event::Started(index) => {
                self.choices.entry(index).or_default();
                None
            }
            Event::Text {
                index,
                text,
                logprob,
            } => {
                let c = self.choices.entry(index).or_default();
                c.text.push_str(&text);
                c.logprobs.extend(logprob);
                None
            }
            Event::Reasoning { index, text } => {
                self.choices
                    .entry(index)
                    .or_default()
                    .reasoning
                    .push_str(&text);
                None
            }
            // The whole calls arrive with the finish; the pieces add nothing.
            Event::ToolCallDeltas { .. } => None,
            Event::ToolCalls { index, calls } => {
                self.choices
                    .entry(index)
                    .or_default()
                    .tool_calls
                    .extend(calls);
                None
            }
            Event::Finish { index, reason } => {
                self.choices.entry(index).or_default().finish_reason = Some(reason);
                None
            }
        }
    }

    fn response(&self, usage: Option<Usage>) -> Value {
        let choices = self
            .choices
            .iter()
            .map(|(index, c)| {
                let mut message = json!({"role": "assistant", "content": c.text, "refusal": null});
                if !c.tool_calls.is_empty() {
                    message["content"] = if c.text.is_empty() {
                        Value::Null
                    } else {
                        json!(c.text)
                    };
                    message["tool_calls"] = json!(c.tool_calls);
                }
                if !c.reasoning.is_empty() {
                    message["reasoning_content"] = json!(c.reasoning);
                }
                choice_json(
                    *index,
                    Some(message),
                    None,
                    Some(c.finish_reason.as_deref().unwrap_or("stop")),
                    &c.logprobs,
                )
            })
            .collect();
        let mut body = self.completion.envelope("chat.completion", choices);
        if let Some(u) = usage {
            body["usage"] = usage_json(&u);
        }
        body
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodea_proto::GeneratedText as G;

    fn c() -> Completion {
        Completion {
            id: "chatcmpl-1".into(),
            model: "m".into(),
            created: 7,
        }
    }

    fn text(t: &str) -> G {
        G {
            text: t.into(),
            ..Default::default()
        }
    }

    fn last(reason: &str, usage: (u32, u32)) -> G {
        G {
            last: true,
            finish_reason: Some(reason.into()),
            usage: Some(nodea_proto::Usage {
                prompt_tokens: usage.0,
                completion_tokens: usage.1,
                cached_tokens: None,
                prompt_ms: None,
                decode_ms: None,
            }),
            ..Default::default()
        }
    }

    fn events(tokens: &[G]) -> Vec<Event> {
        let mut e = Events::default();
        let mut out: Vec<Event> = tokens.iter().flat_map(|t| e.feed(t)).collect();
        out.extend(e.end());
        out
    }

    fn data(chunk: &str) -> Value {
        serde_json::from_str(chunk.strip_prefix("data: ").unwrap().trim_end()).unwrap()
    }

    #[test]
    fn tokens_become_started_text_finish_done() {
        let got = events(&[text("Hel"), text("lo"), last("stop", (3, 2))]);
        assert_eq!(
            got,
            vec![
                Event::Started(0),
                Event::Text {
                    index: 0,
                    text: "Hel".into(),
                    logprob: None
                },
                Event::Text {
                    index: 0,
                    text: "lo".into(),
                    logprob: None
                },
                Event::Finish {
                    index: 0,
                    reason: "stop".into()
                },
                Event::Done(Some(Usage {
                    prompt_tokens: 3,
                    completion_tokens: 2
                })),
            ]
        );
    }

    #[test]
    fn an_empty_stream_fails() {
        assert!(matches!(
            &events(&[])[..],
            [Event::Failed(Failure { kind: "empty", .. })]
        ));
    }

    #[test]
    fn error_codes_map_to_the_public_statuses() {
        let err = |code: Option<&str>| G {
            error: Some("boom".into()),
            error_code: code.map(String::from),
            ..Default::default()
        };
        let status = |g: G| match &events(&[g])[..] {
            [Event::Failed(f)] => failure_response(f).status,
            other => panic!("{other:?}"),
        };
        assert_eq!(status(err(Some("context_length_exceeded"))), 400);
        assert_eq!(status(err(Some("invalid_request"))), 400);
        assert_eq!(status(err(Some("pool_member_lost"))), 503);
        assert_eq!(status(err(Some("timeout"))), 504);
        assert_eq!(status(err(Some("something_new"))), 502);
        assert_eq!(status(err(None)), 502);
        let f = classify(&err(Some("pool_link_failed")));
        assert_eq!(failure_response(&f).retry_after, Some("1"));
    }

    #[test]
    fn a_stream_opens_on_the_first_event_and_ends_with_done() {
        let mut w = StreamWriter::new(c(), true);
        let mut written = Vec::new();
        for e in events(&[text("Hi"), last("length", (1, 1))]) {
            match w.on(e) {
                StreamStep::Write(v) | StreamStep::Close(v) => written.extend(v),
                StreamStep::Fail(f) => panic!("{f:?}"),
            }
        }
        assert_eq!(written.last().unwrap(), SSE_DONE);
        let first = data(&written[0]);
        assert_eq!(
            first["choices"][0]["delta"],
            json!({"role": "assistant", "content": ""})
        );
        assert_eq!(first["object"], "chat.completion.chunk");
        assert_eq!(first["choices"][0]["finish_reason"], Value::Null);
        assert_eq!(data(&written[1])["choices"][0]["delta"]["content"], "Hi");
        assert_eq!(data(&written[2])["choices"][0]["finish_reason"], "length");
        let usage = data(&written[3]);
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["total_tokens"], 2);
    }

    #[test]
    fn a_choice_without_a_finish_gets_stop() {
        let mut w = StreamWriter::new(c(), false);
        w.on(Event::Started(0));
        let StreamStep::Close(out) = w.on(Event::Done(None)) else {
            panic!()
        };
        assert_eq!(data(&out[0])["choices"][0]["finish_reason"], "stop");
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn a_failure_before_anything_is_an_http_error_and_after_is_a_truncated_stream() {
        let f = Failure {
            kind: "node_error",
            message: "x".into(),
            code: None,
        };
        let mut w = StreamWriter::new(c(), false);
        assert!(matches!(w.on(Event::Failed(f.clone())), StreamStep::Fail(r) if r.status == 502));
        let mut w = StreamWriter::new(c(), false);
        w.on(Event::Started(0));
        let StreamStep::Close(out) = w.on(Event::Failed(f)) else {
            panic!()
        };
        assert_eq!(out.len(), 1);
        assert_eq!(data(&out[0])["error"]["code"], "node_error");
    }

    #[test]
    fn a_whole_response_collects_choices_in_order() {
        let mut a = Accumulator::new(c());
        let calls =
            json!([{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]);
        let tokens = [
            G {
                text: "b".into(),
                choice_index: Some(1),
                ..Default::default()
            },
            G {
                text: "a".into(),
                ..Default::default()
            },
            G {
                tool_calls: Some(calls.to_string()),
                finish_reason: Some("tool_calls".into()),
                choice_index: Some(1),
                ..Default::default()
            },
            last("stop", (4, 2)),
        ];
        let mut body = None;
        for e in events(&tokens) {
            if let Some(r) = a.on(e) {
                body = Some(r.unwrap());
            }
        }
        let body = body.unwrap();
        assert_eq!(body["object"], "chat.completion");
        assert_eq!(body["choices"][0]["message"]["content"], "a");
        assert_eq!(body["choices"][0]["message"]["refusal"], Value::Null);
        assert_eq!(body["choices"][1]["message"]["content"], "b");
        assert_eq!(body["choices"][1]["message"]["tool_calls"], calls);
        assert_eq!(body["choices"][1]["finish_reason"], "tool_calls");
        assert_eq!(body["usage"]["total_tokens"], 6);
    }

    #[test]
    fn reasoning_is_reasoning_content_streamed_and_whole() {
        let thought = G {
            reasoning: Some("hmm".into()),
            ..Default::default()
        };
        let tokens = [thought, text("42"), last("stop", (3, 2))];

        let mut w = StreamWriter::new(c(), false);
        let mut written = Vec::new();
        for e in events(&tokens) {
            if let StreamStep::Write(v) | StreamStep::Close(v) = w.on(e) {
                written.extend(v);
            }
        }
        assert_eq!(
            data(&written[1])["choices"][0]["delta"],
            json!({"reasoning_content": "hmm"})
        );
        assert_eq!(data(&written[2])["choices"][0]["delta"]["content"], "42");

        let mut a = Accumulator::new(c());
        let body = events(&tokens)
            .into_iter()
            .find_map(|e| a.on(e))
            .unwrap()
            .unwrap();
        assert_eq!(body["choices"][0]["message"]["reasoning_content"], "hmm");
        assert_eq!(body["choices"][0]["message"]["content"], "42");
    }

    #[test]
    fn streamed_tool_calls_are_sent_once_as_deltas() {
        let calls =
            json!([{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]);
        let head = json!([{"index": 0, "id": "c", "type": "function",
            "function": {"name": "f", "arguments": ""}}]);
        let piece = json!([{"index": 0, "function": {"arguments": "{}"}}]);
        let tokens = [
            G {
                tool_call_deltas: Some(head.to_string()),
                ..Default::default()
            },
            G {
                tool_call_deltas: Some(piece.to_string()),
                tool_calls: Some(calls.to_string()),
                finish_reason: Some("tool_calls".into()),
                last: true,
                usage: Some(nodea_proto::Usage {
                    prompt_tokens: 3,
                    completion_tokens: 4,
                    cached_tokens: None,
                    prompt_ms: None,
                    decode_ms: None,
                }),
                ..Default::default()
            },
        ];

        let mut w = StreamWriter::new(c(), false);
        let mut written = Vec::new();
        for e in events(&tokens) {
            if let StreamStep::Write(v) | StreamStep::Close(v) = w.on(e) {
                written.extend(v);
            }
        }
        let deltas: Vec<Value> = written
            .iter()
            .filter(|w| w.starts_with("data: {"))
            .map(|w| data(w)["choices"][0]["delta"]["tool_calls"].clone())
            .filter(|d| !d.is_null())
            .collect();
        assert_eq!(deltas, vec![head, piece]);

        let mut a = Accumulator::new(c());
        let body = events(&tokens)
            .into_iter()
            .find_map(|e| a.on(e))
            .unwrap()
            .unwrap();
        assert_eq!(body["choices"][0]["message"]["tool_calls"], calls);
    }

    #[test]
    fn no_reasoning_means_no_reasoning_content() {
        let mut a = Accumulator::new(c());
        let body = events(&[text("42"), last("stop", (3, 1))])
            .into_iter()
            .find_map(|e| a.on(e))
            .unwrap()
            .unwrap();
        assert!(body["choices"][0]["message"]
            .get("reasoning_content")
            .is_none());
    }
}
