//! JSON lines on stderr, one per event: `{"ts", "proc", "event", ...fields}`.
//! `ts` is Unix time in milliseconds. Every call site goes through [`emit`],
//! so the e2e test can read any process's log the same way.

use serde_json::{Map, Value};
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};
use tracing::field::{Field, Visit};
use tracing::{Event, Subscriber};
use tracing_subscriber::fmt::format::Writer;
use tracing_subscriber::fmt::{FmtContext, FormatEvent, FormatFields};
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::EnvFilter;

/// Install the logger for process `proc_name` (`orchestrator` or a node id).
pub fn init(proc_name: &str) {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(EnvFilter::new("nodea_pipeline=info"))
        .event_format(JsonLines {
            proc_name: proc_name.to_string(),
        })
        .init();
}

/// Log `event` with `fields`, a JSON object merged into the line.
pub fn emit(event: &str, fields: Value) {
    tracing::info!(event = event, fields = %fields);
}

struct JsonLines {
    proc_name: String,
}

impl<S, N> FormatEvent<S, N> for JsonLines
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
{
    fn format_event(
        &self,
        _: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let mut fields = Fields::default();
        event.record(&mut fields);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);

        let mut line = Map::new();
        line.insert("ts".into(), ts.into());
        line.insert("proc".into(), self.proc_name.clone().into());
        line.insert(
            "event".into(),
            fields.0.remove("event").unwrap_or_else(|| "message".into()),
        );
        if let Some(Value::String(json)) = fields.0.remove("fields") {
            if let Ok(Value::Object(extra)) = serde_json::from_str(&json) {
                line.extend(extra);
            }
        }
        line.extend(fields.0);
        writeln!(writer, "{}", Value::Object(line))
    }
}

#[derive(Default)]
struct Fields(Map<String, Value>);

impl Visit for Fields {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name().into(), value.into());
    }
    fn record_i64(&mut self, field: &Field, value: i64) {
        self.0.insert(field.name().into(), value.into());
    }
    fn record_u64(&mut self, field: &Field, value: u64) {
        self.0.insert(field.name().into(), value.into());
    }
    fn record_bool(&mut self, field: &Field, value: bool) {
        self.0.insert(field.name().into(), value.into());
    }
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.0
            .insert(field.name().into(), format!("{value:?}").into());
    }
}
