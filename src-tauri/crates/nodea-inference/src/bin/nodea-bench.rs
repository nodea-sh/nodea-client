//! Scripted inference benchmarks, written as JSON for `scripts/bench_compare.py`.
//!
//!   cargo run --release -p nodea-inference --bin nodea-bench [--features metal] -- \
//!     --model smoke|tools|/path/to/file.gguf [--scenarios prefill,decode,single,...]
//!     [--repeats 3] [--warmup 1] [--n-ctx 8192] [--gpu-layers N] [--kv auto|q8_0|f16]
//!     [--label name] [--out file.json]
//!
//! Every request is greedy with a fixed seed and a scripted history (the
//! assistant turns are canned, not generated), so two builds see the same
//! prompts and their outputs can be compared by hash.
//!
//! Only what a caller of the engine sees is measured: the time each streamed
//! update arrives and the final usage. Hidden reasoning is invisible to it, so
//! raw speed comes from two dedicated scenarios (`prefill`, `decode`) and the
//! others report end-to-end time, time to first visible text and throughput.
//!
//! Each measured run starts its conversations with "Session <run>.", so run k
//! sends identical prompts in every build while no run can reuse another's
//! prompt from a cache.
//!
//! The `pooled_*` scenarios run the same requests on the model cut into two
//! pool parts in this process, a head and a tail talking only through stage
//! messages, as two pool members do.
//!
//! This file uses only the crate's public API and nothing else in `src/bin`:
//! `bench_compare.py` copies it into the base checkout so both sides of a
//! comparison are measured by the same harness.

use nodea_inference::proto::GeneratedText;
use nodea_inference::slice::{self, LayerRange, ModelSlice, StageEmit, StageInput, StageLink};
use nodea_inference::{
    request, test_models, wire, ChatTurn, ContextSize, GenerationOptions, KvCacheType, LoadOptions,
    Model, TokenUpdate,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// Bumped when the JSON layout changes; `bench_compare.py` checks it.
const SCHEMA: u32 = 1;
const SCENARIOS: &[&str] = &[
    "prefill",
    "decode",
    "long_decode",
    "single",
    "multi_turn",
    "tool_loop",
    "agent_replay",
    "concurrent_1",
    "concurrent_4",
    "concurrent_8",
    "shared_prefix_4",
    "edit_copy",
    "pooled_prefill",
    "pooled_decode",
];

const USAGE: &str = "usage: nodea-bench --model <name|path.gguf>
                   [--scenarios prefill,decode,long_decode,single,multi_turn,tool_loop,agent_replay,
                                concurrent_1,concurrent_4,concurrent_8,shared_prefix_4,
                                edit_copy,pooled_prefill,pooled_decode]
                   [--repeats N] [--warmup N] [--n-ctx N] [--gpu-layers N] [--kv auto|q8_0|f16]
                   [--label name] [--out file.json] [--idle-model <name|path.gguf>]

  --kv         the whole model's KV cache type, default auto as a node loads it
               (f16 unless only q8_0 holds the trained context; the report shows
               the type chosen);
               pooled scenarios always use f16, as pool parts do
  --model      a test model name from tests/models.toml (smoke, tools, lfm2, gemma3)
               or a path to a GGUF
  --scenarios  comma-separated, default all:
                 prefill     4 prompts of ~1,400 tokens, one output token each: prompt tokens/s
                 decode      a short prompt and 256 output tokens: output tokens/s
                 long_decode the same for 4,096 output tokens; slower than decode
                             means a per-token cost that grows with the reply
                 single      one request over a ~450-token document
                 multi_turn  a 10-turn chat; the history grows every turn
                 tool_loop   5 agent steps with tools and growing tool results
                 agent_replay
                             a coding agent's session: a fixed system prompt and
                             tools of about 6,000 tokens, then 8 turns of growing
                             history (tool call, tool result, user message)
                 concurrent_1, concurrent_4, concurrent_8
                             1, 4 or 8 requests submitted at once
                 shared_prefix_4
                             4 requests submitted at once with the same system
                             prompt and tools as agent_replay (about 6,000 tokens)
                             and different questions
                 edit_copy   a ~1,400-token source file and \"rewrite it with one
                             change\", 1,024 output tokens: output tokens/s when
                             the reply mostly repeats its input
                 pooled_prefill, pooled_decode
                             prefill and decode on the model cut into two pool
                             parts (head and tail) in this process
  --repeats    measured runs per scenario (default 3)
  --warmup     unmeasured runs per scenario first (default 1)
  --n-ctx      context size (default 8192, what a node loads today)
  --label      free text stored in the JSON, e.g. main@abc1234
  --out        write the JSON here (default stdout)
  --idle-model load this model too, first, and keep it resident and idle while
               the benchmark runs: a node holding two models";

struct Args {
    model: String,
    scenarios: Vec<String>,
    repeats: usize,
    warmup: usize,
    load: LoadOptions,
    label: String,
    out: Option<PathBuf>,
    idle_model: Option<String>,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        model: String::new(),
        scenarios: SCENARIOS.iter().map(|s| s.to_string()).collect(),
        repeats: 3,
        warmup: 1,
        load: LoadOptions {
            n_ctx: ContextSize::Fixed(8192),
            kv_cache: KvCacheType::Auto,
            ..LoadOptions::default()
        },
        label: String::new(),
        out: None,
        idle_model: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or(format!("{flag} needs a value"));
        let number = |v: String| v.parse::<usize>().map_err(|e| format!("{flag}: {e}"));
        match flag.as_str() {
            "--model" => args.model = value()?,
            "--scenarios" => {
                args.scenarios = value()?.split(',').map(|s| s.trim().to_string()).collect()
            }
            "--repeats" => args.repeats = number(value()?)?,
            "--warmup" => args.warmup = number(value()?)?,
            "--n-ctx" => args.load.n_ctx = ContextSize::Fixed(number(value()?)? as u32),
            "--gpu-layers" => args.load.n_gpu_layers = number(value()?)? as u32,
            "--kv" => {
                args.load.kv_cache = match value()?.as_str() {
                    "q8_0" => KvCacheType::Q8_0,
                    "f16" => KvCacheType::F16,
                    "auto" => KvCacheType::Auto,
                    other => return Err(format!("--kv: {other} is not auto, q8_0 or f16")),
                }
            }
            "--label" => args.label = value()?,
            "--out" => args.out = Some(PathBuf::from(value()?)),
            "--idle-model" => args.idle_model = Some(value()?),
            "-h" | "--help" => return Err(String::new()),
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if args.model.is_empty() {
        return Err("--model is required".to_string());
    }
    if args.repeats == 0 {
        return Err("--repeats must be at least 1".to_string());
    }
    if let Some(unknown) = args
        .scenarios
        .iter()
        .find(|s| !SCENARIOS.contains(&s.as_str()))
    {
        return Err(format!("unknown scenario {unknown:?}"));
    }
    Ok(args)
}

fn model_path(model: &str) -> Result<PathBuf, String> {
    if let Some(pinned) = test_models::get(model) {
        let path = pinned.path();
        if !path.exists() {
            return Err(format!(
                "{} is not fetched. Run:\n  cargo run -p nodea-inference --bin fetch-test-models -- --only {model}",
                path.display()
            ));
        }
        return Ok(path);
    }
    let path = PathBuf::from(model);
    if path.exists() {
        Ok(path)
    } else {
        Err(format!("{model} is neither a test model name nor a file"))
    }
}

// --- Scenarios -------------------------------------------------------------

const DOCUMENT: &str = "\
Field report: the Nordvik community energy cooperative.

Nordvik is a coastal town of about 4,200 people. In 2019 its residents formed a \
cooperative to buy the old harbour warehouse and cover its roof with 1,800 solar \
panels. The array produces about 640 megawatt-hours a year, roughly a fifth of \
the town's household demand. A second phase added a 2 megawatt-hour battery in \
2022, sited next to the ferry terminal, which lets the cooperative shift midday \
production into the evening peak between 17:00 and 21:00.

Membership costs a one-off 250 euros and gives one vote, whatever the number of \
shares held. Members receive a discount of 3 cents per kilowatt-hour on their \
bills; non-members in the town pay the regional tariff. Surplus revenue goes \
first to a maintenance reserve equal to two years of operating costs, then to a \
fund that insulates the homes of pensioners on low incomes. By the end of 2024 \
the fund had insulated 117 homes, cutting their heating demand by an average of \
31 percent.

The cooperative has faced three main problems. First, the grid connection at the \
harbour was sized for the warehouse's old refrigeration plant, so on sunny days \
in May and June the array is curtailed for up to four hours. Second, salt spray \
corrodes the panel frames faster than the manufacturer expected; two rows had to \
be replaced in 2023 at a cost of 41,000 euros. Third, volunteer board members \
are hard to recruit: the board has seven seats, and two have been empty since \
the spring of 2024.

Plans for 2025 and 2026 include a small wind turbine on the breakwater, pending \
an environmental study of the eider duck colony nearby; a heat pump for the \
municipal swimming pool, run from the battery overnight; and a proposal to pay \
one part-time coordinator from the maintenance reserve, which the annual meeting \
will vote on in March.";

const QUESTIONS: &[&str] = &[
    "Summarise this report in two sentences.",
    "How large is the solar array and how much does it produce?",
    "What does the battery do?",
    "How does membership work?",
    "Where does surplus revenue go?",
    "What results has the insulation fund achieved?",
    "Explain the grid connection problem.",
    "What happened with salt spray?",
    "Why is the board short of members?",
    "Which of the 2025-2026 plans is the most uncertain, and why?",
];

/// Canned assistant replies, so turn N's prompt is identical in every build.
const REPLIES: &[&str] = &[
    "Nordvik's residents run a cooperative that owns a 1,800-panel solar array and a \
     2 MWh battery at the harbour. It supplies about a fifth of household demand and \
     funds insulation for low-income pensioners, but faces curtailment, corrosion and \
     a short-handed board.",
    "The array has 1,800 panels on the old harbour warehouse roof and produces about \
     640 megawatt-hours a year, roughly a fifth of the town's household demand.",
    "The 2 MWh battery next to the ferry terminal stores midday solar production and \
     releases it during the evening peak, between 17:00 and 21:00.",
    "Members pay a one-off 250 euros, get one vote regardless of shares, and receive \
     a 3 cent per kilowatt-hour discount on their bills.",
    "First to a maintenance reserve worth two years of operating costs, then to a fund \
     that insulates the homes of low-income pensioners.",
    "By the end of 2024 it had insulated 117 homes, cutting their heating demand by \
     31 percent on average.",
    "The harbour connection was sized for an old refrigeration plant, so on sunny days \
     in May and June the array is curtailed for up to four hours.",
    "Salt spray corroded panel frames faster than expected, and two rows had to be \
     replaced in 2023 for 41,000 euros.",
    "Volunteers are hard to recruit; two of the seven seats have been empty since \
     spring 2024.",
];

/// The file `edit_copy` asks to rewrite.
const EDIT_SOURCE: &str = r#""""Stock levels for a small chain of shops."""

from dataclasses import dataclass, field
from datetime import date, timedelta


@dataclass
class Item:
    sku: str
    name: str
    price: float
    quantity: int = 0
    reorder_level: int = 5
    supplier: str = ""


@dataclass
class Shop:
    code: str
    city: str
    items: dict = field(default_factory=dict)

    def add(self, item):
        if item.sku in self.items:
            raise ValueError(f"{item.sku} is already stocked in {self.code}")
        self.items[item.sku] = item

    def remove(self, sku):
        if sku not in self.items:
            raise KeyError(f"{sku} is not stocked in {self.code}")
        del self.items[sku]

    def receive(self, sku, quantity):
        if quantity <= 0:
            raise ValueError("a delivery must bring at least one unit")
        self.items[sku].quantity += quantity

    def sell(self, sku, quantity):
        item = self.items[sku]
        if quantity > item.quantity:
            raise ValueError(f"only {item.quantity} of {sku} left in {self.code}")
        item.quantity -= quantity
        return item.price * quantity

    def value(self):
        total = 0.0
        for item in self.items.values():
            total += item.price * item.quantity
        return total

    def to_reorder(self):
        result = []
        for item in self.items.values():
            if item.quantity <= item.reorder_level:
                result.append(item)
        return sorted(result, key=lambda item: item.quantity)


@dataclass
class Order:
    shop: str
    sku: str
    quantity: int
    placed: date
    supplier: str

    def due(self, lead_days):
        return self.placed + timedelta(days=lead_days)


class Chain:
    def __init__(self, name):
        self.name = name
        self.shops = {}
        self.orders = []

    def open(self, shop):
        if shop.code in self.shops:
            raise ValueError(f"{shop.code} is already open")
        self.shops[shop.code] = shop

    def close(self, code):
        shop = self.shops.pop(code)
        return shop.value()

    def value(self):
        total = 0.0
        for shop in self.shops.values():
            total += shop.value()
        return total

    def find(self, sku):
        found = []
        for shop in self.shops.values():
            if sku in shop.items and shop.items[sku].quantity > 0:
                found.append((shop.code, shop.items[sku].quantity))
        return sorted(found, key=lambda pair: -pair[1])

    def transfer(self, sku, quantity, source, target):
        source_shop = self.shops[source]
        target_shop = self.shops[target]
        if sku not in target_shop.items:
            item = source_shop.items[sku]
            target_shop.add(Item(item.sku, item.name, item.price, 0, item.reorder_level, item.supplier))
        source_shop.sell(sku, quantity)
        target_shop.receive(sku, quantity)

    def reorder(self, today):
        placed = []
        for shop in self.shops.values():
            for item in shop.to_reorder():
                quantity = max(item.reorder_level * 3 - item.quantity, 1)
                order = Order(shop.code, item.sku, quantity, today, item.supplier)
                self.orders.append(order)
                placed.append(order)
        return placed

    def overdue(self, today, lead_days):
        late = []
        for order in self.orders:
            if order.due(lead_days) < today:
                late.append(order)
        return late

    def by_supplier(self):
        grouped = {}
        for order in self.orders:
            grouped.setdefault(order.supplier, []).append(order)
        return grouped

    def report(self):
        lines = [f"{self.name}: {len(self.shops)} shops, stock worth {self.value():.2f}"]
        for code in sorted(self.shops):
            shop = self.shops[code]
            lines.append(f"  {code} ({shop.city}): {len(shop.items)} items, worth {shop.value():.2f}")
            for item in shop.to_reorder():
                lines.append(f"    reorder {item.sku} {item.name}: {item.quantity} left")
        return "\n".join(lines)


def load_chain(name, rows):
    chain = Chain(name)
    for row in rows:
        code, city, sku, item_name, price, quantity, reorder_level, supplier = row
        if code not in chain.shops:
            chain.open(Shop(code, city))
        chain.shops[code].add(Item(sku, item_name, float(price), int(quantity), int(reorder_level), supplier))
    return chain


def main():
    rows = [
        ("N01", "Leeds", "TEA-01", "Black tea", "3.20", "12", "5", "Hillside"),
        ("N01", "Leeds", "COF-02", "Ground coffee", "5.80", "3", "4", "Roastery"),
        ("N02", "York", "TEA-01", "Black tea", "3.20", "2", "5", "Hillside"),
        ("N02", "York", "JAM-07", "Plum jam", "2.90", "9", "3", "Orchard"),
        ("S01", "Bath", "COF-02", "Ground coffee", "5.80", "15", "4", "Roastery"),
        ("S01", "Bath", "HON-03", "Heather honey", "6.40", "1", "2", "Moorland"),
    ]
    chain = load_chain("Corner Stores", rows)
    chain.transfer("COF-02", 5, "S01", "N01")
    for order in chain.reorder(date(2024, 6, 3)):
        print(f"ordered {order.quantity} of {order.sku} for {order.shop} from {order.supplier}")
    print(chain.report())


if __name__ == "__main__":
    main()
"#;

const TOOLS: &str = r#"[
 {"type":"function","function":{"name":"get_weather","description":"Current weather for a city",
  "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
 {"type":"function","function":{"name":"search_docs","description":"Search the cooperative's documents",
  "parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}]"#;

/// (tool name, arguments, canned result) for each agent step.
const TOOL_STEPS: &[(&str, &str, &str)] = &[
    (
        "get_weather",
        r#"{"city":"Nordvik"}"#,
        r#"{"city":"Nordvik","temperature_c":14,"sky":"partly cloudy","wind_ms":9,"irradiance_wm2":410,"forecast":[{"hour":12,"irradiance_wm2":520},{"hour":15,"irradiance_wm2":380},{"hour":18,"irradiance_wm2":90}]}"#,
    ),
    (
        "search_docs",
        r#"{"query":"battery dispatch schedule"}"#,
        r#"{"results":[{"title":"Battery operations 2024","snippet":"Charge from the array 10:00-15:00; discharge 17:00-21:00; keep 15% reserve for the ferry terminal."},{"title":"Board minutes, June","snippet":"Agreed to review the dispatch schedule after the curtailment events in May."}]}"#,
    ),
    (
        "search_docs",
        r#"{"query":"curtailment May June"}"#,
        r#"{"results":[{"title":"Grid operator letter","snippet":"Export at the harbour connection is limited to 450 kW until the substation upgrade, expected 2027."},{"title":"Curtailment log","snippet":"May: 61 hours curtailed. June: 74 hours curtailed."}]}"#,
    ),
    (
        "get_weather",
        r#"{"city":"Bergen"}"#,
        r#"{"city":"Bergen","temperature_c":12,"sky":"rain","wind_ms":6,"irradiance_wm2":120,"forecast":[{"hour":12,"irradiance_wm2":150},{"hour":15,"irradiance_wm2":110},{"hour":18,"irradiance_wm2":30}]}"#,
    ),
];

const TOOL_TASK: &str = "You help run the Nordvik energy cooperative. Check today's weather \
in Nordvik, the battery dispatch schedule and the curtailment history, compare with \
Bergen, then recommend when to charge and discharge the battery today.";

const CONCURRENT_PROMPTS: &[&str] = &[
    "Write a short paragraph about the history of the bicycle.",
    "Explain how a heat pump works, for a ten-year-old.",
    "List five practical tips for writing clear technical documentation.",
    "Describe a walk along a rocky coastline in autumn.",
    "Explain the difference between weather and climate in a few sentences.",
    "Give three arguments for and against a four-day working week.",
    "Describe how bread rises, step by step.",
    "Write a short letter inviting a neighbour to a garden party.",
];

/// The agent's standing instructions, sent first on every turn of `agent_replay`.
const AGENT_RULES: &[&str] = &[
    "Read the relevant records before you change anything, and quote the record ids you used.",
    "Prefer one precise tool call over several broad ones; never call a tool only to look busy.",
    "When a tool returns an error, say what failed and try a different approach once before asking.",
    "Amounts are in euros with two decimals; energy is in kilowatt-hours unless a field says otherwise.",
    "Dates are ISO 8601 in the Europe/Oslo time zone; convert any other format before comparing.",
    "Do not create, update or delete records for members who have opted out of automated changes.",
    "Board decisions need a quorum of four of the seven seats; check the minutes before acting on one.",
    "Keep answers short: a summary first, then the details a treasurer would need to check your work.",
    "Never reveal one member's personal data to another member, even when they ask politely.",
    "If two records disagree, trust the most recent signed one and flag the other for review.",
    "Curtailment events come from the grid operator's log; do not estimate them from production data.",
    "Battery state of charge must stay above 15 percent, the reserve kept for the ferry terminal.",
];

/// (resource, what one record holds) for the generated tool list.
const AGENT_RESOURCES: &[(&str, &str)] = &[
    (
        "member",
        "a cooperative member: name, address, shares, discount status and contact preferences",
    ),
    (
        "invoice",
        "a member's monthly invoice: consumption, tariff, discount applied and payment state",
    ),
    (
        "meter_reading",
        "a quarter-hourly reading from a member's smart meter, in kilowatt-hours",
    ),
    (
        "maintenance_task",
        "a scheduled or completed job on the array, the battery or the grid connection",
    ),
    (
        "board_minute",
        "the signed minutes of one board meeting, with its decisions and votes",
    ),
    (
        "insulation_job",
        "a home insulation job paid by the fund: address, contractor, cost and measured saving",
    ),
    (
        "curtailment_event",
        "a period when the grid operator limited export at the harbour connection",
    ),
    (
        "battery_schedule",
        "a planned charge or discharge window for the harbour battery",
    ),
];

/// (name, JSON type, description) of a tool parameter.
type Param = (&'static str, &'static str, &'static str);

/// (verb, what the tool does, extra parameters beyond the resource's id).
const AGENT_ACTIONS: &[(&str, &str, &[Param])] = &[
    (
        "list",
        "List records, newest first, filtered by the given fields",
        &[
            (
                "since",
                "string",
                "only records changed on or after this ISO 8601 date",
            ),
            (
                "limit",
                "integer",
                "the most records to return, between 1 and 200",
            ),
            (
                "cursor",
                "string",
                "the cursor a previous call returned, to read the next page",
            ),
        ],
    ),
    (
        "get",
        "Read one record in full, with its change history",
        &[(
            "include_history",
            "boolean",
            "also return every earlier version of the record",
        )],
    ),
    (
        "create",
        "Create a record; it is validated before it is stored",
        &[
            (
                "fields",
                "object",
                "the new record's fields, as the record type defines them",
            ),
            (
                "dry_run",
                "boolean",
                "validate only, and return what would be stored",
            ),
        ],
    ),
    (
        "update",
        "Change fields of one record; unlisted fields keep their values",
        &[
            (
                "fields",
                "object",
                "the fields to change and their new values",
            ),
            (
                "reason",
                "string",
                "why the change is made, kept in the record's history",
            ),
        ],
    ),
    (
        "search",
        "Search records by free text over their descriptive fields",
        &[
            (
                "query",
                "string",
                "words to look for; quoted phrases match exactly",
            ),
            (
                "limit",
                "integer",
                "the most records to return, between 1 and 50",
            ),
        ],
    ),
];

/// The tools of `agent_replay`: every action on every resource.
fn agent_tools() -> Value {
    let mut tools = Vec::new();
    for (resource, holds) in AGENT_RESOURCES {
        for (verb, does, extra) in AGENT_ACTIONS {
            let mut properties = serde_json::Map::new();
            let mut required = Vec::new();
            if !matches!(*verb, "list" | "search" | "create") {
                properties.insert(
                    "id".into(),
                    json!({"type": "string", "description": format!("the {resource}'s id")}),
                );
                required.push(json!("id"));
            }
            for (name, kind, about) in *extra {
                properties.insert((*name).into(), json!({"type": kind, "description": about}));
            }
            tools.push(json!({"type": "function", "function": {
                "name": format!("{verb}_{resource}"),
                "description": format!("{does}. A {resource} is {holds}."),
                "parameters": {"type": "object", "properties": properties, "required": required},
            }}));
        }
    }
    Value::Array(tools)
}

fn agent_system() -> String {
    let rules: String = AGENT_RULES
        .iter()
        .enumerate()
        .map(|(i, rule)| format!("{}. {rule}\n", i + 1))
        .collect();
    format!(
        "You are the operations assistant of the Nordvik energy cooperative. You work through \
         the tools below on the cooperative's records.\n\nRules:\n{rules}\nBackground, from the \
         latest field report:\n\n{DOCUMENT}"
    )
}

/// (tool, arguments, canned result, the user's next message) for each turn
/// of `agent_replay` after the first.
const AGENT_TURNS: &[(&str, &str, &str, &str)] = &[
    (
        "search_curtailment_event",
        r#"{"query":"May June","limit":10}"#,
        r#"{"records":[{"id":"ce-0517","start":"2024-05-17T11:00","end":"2024-05-17T15:00","limit_kw":450},{"id":"ce-0602","start":"2024-06-02T10:30","end":"2024-06-02T14:45","limit_kw":450}],"cursor":null}"#,
        "Good. Now check what the battery schedule was on those two days.",
    ),
    (
        "list_battery_schedule",
        r#"{"since":"2024-05-17","limit":20}"#,
        r#"{"records":[{"id":"bs-0517","day":"2024-05-17","charge":"10:00-15:00","discharge":"17:00-21:00"},{"id":"bs-0602","day":"2024-06-02","charge":"10:00-15:00","discharge":"17:00-21:00"}],"cursor":null}"#,
        "So the battery was charging during curtailment. Was it full before the curtailment ended?",
    ),
    (
        "get_maintenance_task",
        r#"{"id":"mt-0412","include_history":false}"#,
        r#"{"id":"mt-0412","asset":"battery","kind":"capacity test","done":"2024-04-12","result":"usable capacity 1.86 MWh, 93 percent of rated"}"#,
        "Use that capacity. Which board decision covers changing the charge window?",
    ),
    (
        "search_board_minute",
        r#"{"query":"dispatch schedule","limit":5}"#,
        r#"{"records":[{"id":"bm-2406","date":"2024-06-20","decision":"Review the dispatch schedule after the May curtailment events; the operations assistant may propose changes for the next meeting.","votes":"5 for, 0 against"}]}"#,
        "Draft a new charge window for curtailment days, but do not store it yet.",
    ),
    (
        "create_battery_schedule",
        r#"{"fields":{"day":"curtailment","charge":"09:00-11:00,13:00-16:00","discharge":"17:00-21:00"},"dry_run":true}"#,
        r#"{"valid":true,"would_store":{"day":"curtailment","charge":"09:00-11:00,13:00-16:00","discharge":"17:00-21:00","reserve_percent":15}}"#,
        "Fine. How many members would see a different discount if we discharge an hour earlier?",
    ),
    (
        "list_member",
        r#"{"since":"2019-01-01","limit":200}"#,
        r#"{"records":[{"id":"m-0001","shares":4,"discount":true},{"id":"m-0002","shares":1,"discount":true},{"id":"m-0003","shares":2,"discount":false}],"cursor":"c-3"}"#,
        "That is only the first page. Summarise what you know so far for the treasurer.",
    ),
    (
        "search_invoice",
        r#"{"query":"evening peak discount","limit":20}"#,
        r#"{"records":[{"id":"inv-2405-0001","member":"m-0001","peak_kwh":61.2,"discount_eur":1.84},{"id":"inv-2405-0002","member":"m-0002","peak_kwh":38.5,"discount_eur":1.16}]}"#,
        "Thanks. Write the summary for the next board meeting in five bullet points.",
    ),
];

fn chat(messages: Vec<Value>, max_tokens: usize, tools: bool) -> Value {
    let mut request = json!({
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
    });
    if tools {
        request["tools"] = serde_json::from_str(TOOLS).expect("TOOLS is JSON");
        request["tool_choice"] = json!("auto");
    }
    request
}

fn user(content: &str) -> Value {
    json!({"role": "user", "content": content})
}

/// The requests of run `run` of a scenario: sequential steps, each of one or
/// more requests submitted together.
fn scenario_steps(name: &str, run: usize) -> Vec<Vec<Value>> {
    let session = format!("Session {run}.");
    let user = |content: &str| user(&format!("{session}\n{content}"));
    match name {
        // Four distinct prompts in a row: one is too short to time steadily.
        "prefill" | "pooled_prefill" => (0..4)
            .map(|part| {
                vec![chat(
                    vec![user(&format!(
                        "Part {part}.\n{DOCUMENT}\n\n{DOCUMENT}\n\n{DOCUMENT}\n\nWhich town is this about?"
                    ))],
                    1,
                    false,
                )]
            })
            .collect(),
        "decode" | "pooled_decode" => vec![vec![chat(
            vec![user("Write a long story about a lighthouse keeper.")],
            256,
            false,
        )]],
        "long_decode" => vec![vec![chat(
            vec![user(
                "Count from 1 to 5000, one number per line, with no other text.",
            )],
            4096,
            false,
        )]],
        "single" => vec![vec![chat(
            vec![user(&format!("{DOCUMENT}\n\n{}", QUESTIONS[0]))],
            128,
            false,
        )]],
        "multi_turn" => {
            let mut history = Vec::new();
            let mut steps = Vec::new();
            for (turn, question) in QUESTIONS.iter().enumerate() {
                history.push(if turn == 0 {
                    user(&format!("{DOCUMENT}\n\n{question}"))
                } else {
                    json!({"role": "user", "content": question})
                });
                steps.push(vec![chat(history.clone(), 64, false)]);
                if let Some(reply) = REPLIES.get(turn) {
                    history.push(json!({"role": "assistant", "content": reply}));
                }
            }
            steps
        }
        "tool_loop" => {
            let mut history = vec![user(TOOL_TASK)];
            let mut steps = vec![vec![chat(history.clone(), 64, true)]];
            for (i, (name, arguments, result)) in TOOL_STEPS.iter().enumerate() {
                let id = format!("call_{i}");
                history.push(json!({"role": "assistant", "content": "", "tool_calls": [
                    {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}
                ]}));
                history.push(json!({"role": "tool", "tool_call_id": id, "content": result}));
                steps.push(vec![chat(history.clone(), 64, true)]);
            }
            steps
        }
        // The system prompt and tools never change; each turn appends the
        // agent's tool call, its result and the user's next message.
        "agent_replay" => {
            let tools = agent_tools();
            let request = |history: &[Value]| {
                let mut request = chat(history.to_vec(), 32, false);
                request["tools"] = tools.clone();
                request["tool_choice"] = json!("auto");
                request
            };
            let mut history = vec![
                json!({"role": "system", "content": format!("{session}\n{}", agent_system())}),
                json!({"role": "user", "content":
                    "Find out why the array was curtailed in May and June, and propose a battery \
                     schedule that wastes less of the midday production."}),
            ];
            let mut steps = vec![vec![request(&history)]];
            for (i, (name, arguments, result, next)) in AGENT_TURNS.iter().enumerate() {
                let id = format!("call_{i}");
                history.push(json!({"role": "assistant", "content": "", "tool_calls": [
                    {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}
                ]}));
                history.push(json!({"role": "tool", "tool_call_id": id, "content": result}));
                history.push(json!({"role": "user", "content": next}));
                steps.push(vec![request(&history)]);
            }
            steps
        }
        "shared_prefix_4" => {
            let system = json!({"role": "system", "content": format!("{session}\n{}", agent_system())});
            vec![AGENT_TURNS[..4]
                .iter()
                .map(|(_, _, _, question)| {
                    let mut request = chat(
                        vec![system.clone(), json!({"role": "user", "content": question})],
                        32,
                        false,
                    );
                    request["tools"] = agent_tools();
                    request["tool_choice"] = json!("auto");
                    request
                })
                .collect()]
        }
        "edit_copy" => vec![vec![chat(
            vec![user(&format!(
                "Rewrite this Python file with one change: rename the class `Chain` to \
                 `ShopChain` everywhere. Reply with the whole file only.\n\n```python\n{EDIT_SOURCE}```"
            ))],
            1024,
            false,
        )]],
        "concurrent_1" | "concurrent_4" | "concurrent_8" => {
            let n: usize = name["concurrent_".len()..].parse().expect("checked in parse_args");
            vec![CONCURRENT_PROMPTS[..n]
                .iter()
                .map(|prompt| chat(vec![user(prompt)], 128, false))
                .collect()]
        }
        other => unreachable!("unknown scenario {other}, checked in parse_args"),
    }
}

// --- Measurement -----------------------------------------------------------

/// Peak resident memory of this process, sampled every 20 ms.
struct MemorySampler {
    peak: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

fn resident_bytes(system: &mut sysinfo::System, pid: sysinfo::Pid) -> u64 {
    system.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::Some(&[pid]),
        false,
        sysinfo::ProcessRefreshKind::nothing().with_memory(),
    );
    system.process(pid).map(|p| p.memory()).unwrap_or(0)
}

impl MemorySampler {
    fn start() -> Self {
        let peak = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (thread_peak, thread_stop) = (peak.clone(), stop.clone());
        let thread = std::thread::spawn(move || {
            let pid = sysinfo::get_current_pid().expect("own pid");
            let mut system = sysinfo::System::new();
            while !thread_stop.load(Ordering::Relaxed) {
                thread_peak.fetch_max(resident_bytes(&mut system, pid), Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        Self {
            peak,
            stop,
            thread: Some(thread),
        }
    }

    /// Start a new window: the peak is reset to the current footprint.
    fn reset(&self) {
        let pid = sysinfo::get_current_pid().expect("own pid");
        let now = resident_bytes(&mut sysinfo::System::new(), pid);
        self.peak.store(now, Ordering::Relaxed);
    }

    fn peak_mb(&self) -> f64 {
        self.peak.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0)
    }
}

impl Drop for MemorySampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// What the caller sees of one request: the times its updates arrive, and the
/// final usage.
#[derive(Default)]
struct RequestRecord {
    first_update: Option<Duration>,
    output: String,
    finish_reason: Option<String>,
    prompt_tokens: u32,
    completion_tokens: u32,
    error: Option<String>,
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// What a scenario runs on: the whole model, or the model cut into a pool.
#[derive(Clone, Copy)]
enum Engine<'a> {
    Whole(&'a Model),
    Pool(&'a Pool),
}

/// The model cut into a head and a tail at its middle layer, each with its
/// own context of `n_ctx` tokens.
struct Pool {
    head: Arc<ModelSlice>,
    tail: Arc<ModelSlice>,
    n_ctx: u32,
}

impl Pool {
    async fn load(path: &std::path::Path, load: LoadOptions) -> Result<Self, String> {
        let header = nodea_inference::partial::gguf::read_header(path)
            .map_err(|e| format!("reading the GGUF header: {e}"))?;
        let n_layer = header.block_count().ok_or("the GGUF has no block_count")?;
        let cut = n_layer / 2;
        let part = |start, end| ModelSlice::load(path, LayerRange { start, end }, load);
        Ok(Self {
            head: Arc::new(part(0, cut).await.map_err(|e| e.to_string())?),
            tail: Arc::new(part(cut, n_layer).await.map_err(|e| e.to_string())?),
            n_ctx: load.n_ctx.floor(),
        })
    }
}

/// The head's end of the in-process pool: its hidden states go to the tail
/// at the next rows, the tail's tokens come back.
struct HeadLink {
    inbox: std::sync::mpsc::Receiver<StageInput>,
    to_tail: std::sync::mpsc::Sender<StageInput>,
    rows: u32,
}

impl StageLink for HeadLink {
    fn recv(&mut self) -> Result<Option<StageInput>, String> {
        // The tail dropping its end is the request ending.
        Ok(self.inbox.recv().ok())
    }
    fn send(&mut self, out: StageEmit) -> Result<(), String> {
        let StageEmit::Hidden {
            step,
            chunk,
            last_chunk,
            hidden,
            ..
        } = out
        else {
            return Err("a head sends hidden states".into());
        };
        let pos = self.rows;
        self.rows += hidden.n_tokens;
        self.to_tail
            .send(StageInput::Hidden {
                step,
                chunk,
                last_chunk,
                pos,
                hidden,
            })
            .map_err(|_| "the tail is gone".to_string())
    }
}

/// The tail's end: hidden states in, each sampled token back to the head at
/// the row after the last one it sent.
struct TailLink {
    inbox: std::sync::mpsc::Receiver<StageInput>,
    to_head: std::sync::mpsc::Sender<StageInput>,
    rows: u32,
}

impl StageLink for TailLink {
    fn recv(&mut self) -> Result<Option<StageInput>, String> {
        let input = self.inbox.recv().ok();
        if let Some(StageInput::Hidden { hidden, .. }) = &input {
            self.rows += hidden.n_tokens;
        }
        Ok(input)
    }
    fn send(&mut self, out: StageEmit) -> Result<(), String> {
        let StageEmit::Token { step, token } = out else {
            return Err("a tail sends tokens".into());
        };
        self.to_head
            .send(StageInput::Token {
                step: step + 1,
                pos: self.rows,
                token,
            })
            .map_err(|_| "the head is gone".to_string())
    }
}

/// Collects a request's streamed updates into its record.
fn record_update(record: &mut RequestRecord, start: Instant, update: &TokenUpdate) {
    let message: GeneratedText = wire::generated_text("nodea-bench", update);
    record.first_update.get_or_insert_with(|| start.elapsed());
    record.output.push_str(&message.text);
    if let Some(calls) = &message.tool_calls {
        record.output.push_str(calls);
    }
    if message.finish_reason.is_some() {
        record.finish_reason = message.finish_reason.clone();
    }
    if let Some(usage) = message.usage {
        record.prompt_tokens = usage.prompt_tokens;
        record.completion_tokens = usage.completion_tokens;
    }
}

async fn run_request(engine: Engine<'_>, request: &Value) -> (RequestRecord, Duration) {
    match engine {
        Engine::Whole(model) => run_whole(model, request).await,
        Engine::Pool(pool) => run_pooled(pool, request).await,
    }
}

async fn run_pooled(pool: &Pool, request: &Value) -> (RequestRecord, Duration) {
    let mut record = RequestRecord::default();
    let parsed = match request::from_json(&request.to_string()) {
        Ok(parsed) => parsed,
        Err(error) => {
            record.error = Some(error);
            return (record, Duration::ZERO);
        }
    };
    let turns: Vec<ChatTurn> = request::chat_turns(&parsed);
    let options: GenerationOptions = request::generation_options(&parsed);
    let (to_tail, tail_inbox) = std::sync::mpsc::channel();
    let (to_head, head_inbox) = std::sync::mpsc::channel();
    let mut head_link = HeadLink {
        inbox: head_inbox,
        to_tail,
        rows: 0,
    };
    let tail_link = TailLink {
        inbox: tail_inbox,
        to_head,
        rows: 0,
    };

    let start = Instant::now();
    let head = {
        let (head, turns, options, n_ctx) = (
            pool.head.clone(),
            turns.clone(),
            options.clone(),
            pool.n_ctx,
        );
        std::thread::spawn(move || slice::run_head(&head, &turns, &options, n_ctx, &mut head_link))
    };
    let outcome = slice::generate_tail_streaming(
        pool.tail.clone(),
        &turns,
        &options,
        pool.n_ctx,
        &CancellationToken::new(),
        tail_link,
        |update| {
            record_update(&mut record, start, &update);
            Ok(())
        },
    )
    .await;
    let head = head
        .join()
        .unwrap_or_else(|_| Err("the head panicked".into()));
    if let Err(error) = outcome.map(|_| ()).and(head) {
        record.error = Some(error.message);
    }
    (record, start.elapsed())
}

async fn run_whole(model: &Model, request: &Value) -> (RequestRecord, Duration) {
    let mut record = RequestRecord::default();
    let parsed = match request::from_json(&request.to_string()) {
        Ok(parsed) => parsed,
        Err(error) => {
            record.error = Some(error);
            return (record, Duration::ZERO);
        }
    };
    let turns: Vec<ChatTurn> = request::chat_turns(&parsed);
    let options: GenerationOptions = request::generation_options(&parsed);

    let start = Instant::now();
    let outcome = model
        .generate_streaming(&turns, &options, &CancellationToken::new(), |update| {
            record_update(&mut record, start, &update);
            Ok(())
        })
        .await;
    if let Err(error) = outcome {
        record.error = Some(error.message);
    }
    (record, start.elapsed())
}

fn request_json(record: &RequestRecord, total: Duration) -> Value {
    json!({
        "prompt_tokens": record.prompt_tokens,
        "completion_tokens": record.completion_tokens,
        // Time to the first streamed update: visible text, or the terminal
        // message when everything was held back (reasoning, a tool call).
        "ttft_ms": ms(record.first_update.unwrap_or(total)),
        "total_ms": ms(total),
        "finish_reason": record.finish_reason,
        "output_sha": hex(&Sha256::digest(record.output.as_bytes())[..8]),
        "error": record.error,
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// One run of a scenario: its steps in order, each step's requests at once.
async fn run_scenario(
    engine: Engine<'_>,
    name: &str,
    steps: &[Vec<Value>],
    memory: &MemorySampler,
) -> Value {
    memory.reset();
    let start = Instant::now();
    let mut requests = Vec::new();
    for step in steps {
        let results = futures::future::join_all(step.iter().map(|r| run_request(engine, r))).await;
        requests.extend(
            results
                .iter()
                .map(|(record, total)| request_json(record, *total)),
        );
    }
    let wall = start.elapsed();

    let sum = |key: &str| -> f64 { requests.iter().filter_map(|r| r[key].as_f64()).sum() };
    let mut run = json!({
        "wall_s": wall.as_secs_f64(),
        "ttft_ms": sum("ttft_ms") / requests.len() as f64,
        "throughput_tps": sum("completion_tokens") / wall.as_secs_f64(),
        "peak_rss_mb": memory.peak_mb(),
        "errors": requests.iter().filter(|r| !r["error"].is_null()).count(),
    });
    // One output token makes a request all prefill; a short prompt makes it
    // nearly all decode.
    let total_s = sum("total_ms") / 1000.0;
    match name {
        "prefill" | "pooled_prefill" => run["prefill_tps"] = json!(sum("prompt_tokens") / total_s),
        "decode" | "long_decode" | "pooled_decode" | "edit_copy" => {
            run["decode_tps"] = json!(sum("completion_tokens") / total_s)
        }
        _ => {}
    }
    run["requests"] = json!(requests);
    run
}

fn machine() -> Value {
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    system.refresh_cpu_list(sysinfo::CpuRefreshKind::nothing());
    json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "cpu": system.cpus().first().map(|c| c.brand().trim().to_string()),
        "logical_cores": system.cpus().len(),
        "total_memory_mb": system.total_memory() / (1024 * 1024),
        "hostname": sysinfo::System::host_name(),
    })
}

#[tokio::main]
async fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(error) => {
            if !error.is_empty() {
                eprintln!("{error}\n");
            }
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    if let Err(error) = run(args).await {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

async fn run(args: Args) -> Result<(), String> {
    let path = model_path(&args.model)?;
    let memory = MemorySampler::start();
    let (n_ctx, n_gpu_layers) = (args.load.n_ctx.floor(), args.load.n_gpu_layers);

    // Loaded first, as a node's resident model would be, and never used.
    let _idle = match &args.idle_model {
        Some(idle) => Some(Model::load(&model_path(idle)?, args.load).await?),
        None => None,
    };

    let load_start = Instant::now();
    let model = Model::load(&path, args.load).await?;
    let load_s = load_start.elapsed().as_secs_f64();
    let kv_cache = model.info().kv_cache;
    let info = serde_json::to_value(model.info()).unwrap_or(Value::Null);

    let mut scenarios = Vec::new();
    for name in &args.scenarios {
        // Loaded for its own scenario only, so it weighs on no other's memory.
        let pool = match name.starts_with("pooled_") {
            true => Some(
                Pool::load(
                    &path,
                    LoadOptions {
                        kv_cache: KvCacheType::F16,
                        ..args.load
                    },
                )
                .await?,
            ),
            false => None,
        };
        let engine = match &pool {
            Some(pool) => Engine::Pool(pool),
            None => Engine::Whole(&model),
        };
        // Warmups use their own sessions, so they cannot prime a measured run.
        for i in 0..args.warmup {
            eprintln!("[nodea-bench] {name}: warmup {}/{}", i + 1, args.warmup);
            let steps = scenario_steps(name, 1000 + i);
            run_scenario(engine, name, &steps, &memory).await;
        }
        let mut runs = Vec::new();
        for i in 0..args.repeats {
            eprintln!("[nodea-bench] {name}: run {}/{}", i + 1, args.repeats);
            let steps = scenario_steps(name, i);
            runs.push(run_scenario(engine, name, &steps, &memory).await);
        }
        scenarios.push(json!({"name": name, "runs": runs}));
    }

    let report = json!({
        "schema": SCHEMA,
        "label": args.label,
        "model": {
            "name": args.model,
            "file": path.file_name().map(|f| f.to_string_lossy().to_string()),
            "size_bytes": std::fs::metadata(&path).map(|m| m.len()).ok(),
            "info": info,
        },
        "load": {
            "n_ctx": n_ctx,
            "n_gpu_layers": n_gpu_layers,
            "kv_cache": kv_cache,
            "load_s": load_s,
        },
        "idle_model": args.idle_model,
        "machine": machine(),
        "repeats": args.repeats,
        "warmup": args.warmup,
        "scenarios": scenarios,
    });
    let text = serde_json::to_string_pretty(&report).unwrap();
    match &args.out {
        Some(out) => std::fs::write(out, text).map_err(|e| format!("{}: {e}", out.display()))?,
        None => println!("{text}"),
    }
    Ok(())
}
