//! Streamed tool calls: what the parser's latest tool calls add to what was
//! already sent, as OpenAI's `delta.tool_calls` entries.
//!
//! A call is announced once its name is known (index, id, type and name, with
//! empty arguments); after that only the new end of its arguments is sent.
//! Joined in order, the pieces equal the final `tool_calls`. Sent text is
//! never taken back: if a later parse no longer extends it, nothing more is
//! streamed and a line is logged.

use serde_json::{json, Value};

#[derive(Default)]
pub(super) struct ToolDeltas {
    sent: Vec<Sent>,
    diverged: bool,
}

struct Sent {
    id: String,
    name: String,
    arguments: String,
}

impl ToolDeltas {
    /// The delta entries `calls` (the parser's tool calls, partial unless
    /// `last`) add. On the last parse, arguments the parser left out are
    /// `{}`, as in `chat::openai_tool_calls`.
    pub fn step(&mut self, calls: &[Value], choice: usize, last: bool) -> Vec<Value> {
        let mut out = Vec::new();
        if self.diverged {
            return out;
        }
        for (k, call) in calls.iter().enumerate() {
            let function = &call["function"];
            let name = function["name"].as_str().unwrap_or_default();
            let arguments = match &function["arguments"] {
                Value::String(s) => s.clone(),
                Value::Null if last => "{}".to_string(),
                Value::Null => String::new(),
                other if last => other.to_string(),
                // Arguments as an object are not text that grows: wait.
                _ => return out,
            };
            let id = call["id"]
                .as_str()
                .filter(|id| !id.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{choice}_{k}"));
            if k == self.sent.len() {
                if name.is_empty() && !last {
                    break;
                }
                out.push(json!({
                    "index": k,
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": ""},
                }));
                self.sent.push(Sent {
                    id: id.clone(),
                    name: name.to_string(),
                    arguments: String::new(),
                });
            }
            let sent = &mut self.sent[k];
            if sent.id != id || sent.name != name {
                return self.diverge(out);
            }
            match arguments.strip_prefix(sent.arguments.as_str()) {
                Some("") => {}
                Some(rest) => {
                    out.push(json!({"index": k, "function": {"arguments": rest}}));
                    sent.arguments = arguments;
                }
                None => return self.diverge(out),
            }
        }
        if last && calls.len() < self.sent.len() {
            return self.diverge(out);
        }
        out
    }

    fn diverge(&mut self, out: Vec<Value>) -> Vec<Value> {
        eprintln!("The parsed tool calls no longer extend what was streamed; streaming no more");
        self.diverged = true;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(id: &str, name: &str, arguments: Value) -> Value {
        json!({"id": id, "function": {"name": name, "arguments": arguments}})
    }

    /// The deltas joined, as `tool_calls`.
    fn joined(deltas: &[Value]) -> Vec<Value> {
        let mut calls: Vec<Value> = Vec::new();
        for d in deltas {
            let k = d["index"].as_u64().unwrap() as usize;
            if k == calls.len() {
                calls.push(json!({"id": d["id"], "type": d["type"],
                    "function": {"name": d["function"]["name"], "arguments": ""}}));
            }
            let piece = d["function"]["arguments"].as_str().unwrap_or_default();
            let args = calls[k]["function"]["arguments"]
                .as_str()
                .unwrap()
                .to_string()
                + piece;
            calls[k]["function"]["arguments"] = json!(args);
        }
        calls
    }

    #[test]
    fn a_call_is_announced_then_its_arguments_grow() {
        let mut t = ToolDeltas::default();
        let mut all = Vec::new();
        all.extend(t.step(&[call("", "", Value::Null)], 0, false));
        assert!(all.is_empty(), "nothing before the name");
        all.extend(t.step(&[call("", "get_weather", Value::Null)], 0, false));
        all.extend(t.step(&[call("", "get_weather", json!("{\"city\":"))], 0, false));
        all.extend(t.step(&[call("", "get_weather", json!("{\"city\":"))], 0, false));
        let last = [call("", "get_weather", json!("{\"city\":\"Oslo\"}"))];
        all.extend(t.step(&last, 0, true));

        assert_eq!(all.len(), 3);
        assert_eq!(all[0]["id"], "call_0_0");
        assert_eq!(all[0]["function"]["arguments"], "");
        assert_eq!(all[2]["function"]["arguments"], "\"Oslo\"}");
        assert_eq!(
            joined(&all),
            chat_calls(&last, 0),
            "joined deltas equal the final tool_calls"
        );
    }

    #[test]
    fn several_calls_get_their_own_index() {
        let mut t = ToolDeltas::default();
        let mut all = t.step(&[call("a", "f", json!("{}"))], 1, false);
        let last = [
            call("a", "f", json!("{}")),
            call("b", "g", json!("{\"x\":1}")),
        ];
        all.extend(t.step(&last, 1, true));
        assert_eq!(joined(&all), chat_calls(&last, 1));
        assert_eq!(all.last().unwrap()["index"], 1);
    }

    #[test]
    fn arguments_the_parser_left_out_end_as_an_empty_object() {
        let mut t = ToolDeltas::default();
        let mut all = t.step(&[call("", "f", Value::Null)], 0, false);
        let last = [call("", "f", Value::Null)];
        all.extend(t.step(&last, 0, true));
        assert_eq!(joined(&all), chat_calls(&last, 0));
    }

    #[test]
    fn a_parse_that_rewrites_what_was_sent_stops_the_stream() {
        let mut t = ToolDeltas::default();
        t.step(&[call("", "f", json!("{\"a\""))], 0, false);
        assert!(t
            .step(&[call("", "f", json!("{\"b\":1}"))], 0, false)
            .is_empty());
        assert!(t
            .step(&[call("", "f", json!("{\"b\":1}"))], 0, true)
            .is_empty());
        let mut t = ToolDeltas::default();
        t.step(&[call("", "f", json!("{}"))], 0, false);
        assert!(t.step(&[call("", "g", json!("{}"))], 0, true).is_empty());
    }

    fn chat_calls(calls: &[Value], choice: usize) -> Vec<Value> {
        match super::super::chat::openai_tool_calls(calls, choice) {
            Value::Array(calls) => calls,
            other => panic!("{other}"),
        }
    }
}
