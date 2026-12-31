//! Scripted inference benchmarks, written as JSON for `scripts/bench_compare.py`.
//!
//!   cargo run --release -p nodea-inference --bin nodea-bench [--features metal] -- \
//!     --model smoke|tools|/path/to/file.gguf [--scenarios prefill,decode,single,...]
//!     [--repeats 3] [--warmup 1] [--n-ctx 8192] [--gpu-layers N] [--kv auto|q8_0|f16]
//!     [--label name] [--out file.json]
//!   ... nodea-bench --endpoint http://127.0.0.1:8080/v1 --served-model NAME [--pid N]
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
//! With `--endpoint` the same requests go to a server speaking the OpenAI chat
//! API instead, streamed over HTTP, and no model is loaded here.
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
/// Run only when named.
const EXTRA_SCENARIOS: &[&str] = &["decode_drop", "kept_caches", "one_off"];

/// `decode_drop` times these tokens of its reply: `(from, to)`.
const DROP_EARLY: (usize, usize) = (50, 150);
const DROP_LATE: (usize, usize) = (7_900, 8_100);
const DROP_TOKENS: usize = 8_192;

/// The endpoint's API key, never a flag: arguments show in the process list.
const API_KEY_ENV: &str = "NODEA_BENCH_API_KEY";

const USAGE: &str = "usage: nodea-bench --model <name|path.gguf>
                   [--scenarios prefill,decode,long_decode,single,multi_turn,tool_loop,agent_replay,
                                concurrent_1,concurrent_4,concurrent_8,shared_prefix_4,
                                edit_copy,pooled_prefill,pooled_decode]
                   [--repeats N] [--warmup N] [--n-ctx N] [--gpu-layers N] [--kv auto|q8_0|f16]
                   [--label name] [--out file.json] [--idle-model <name|path.gguf>]
                   [--speculation on|off] [--reasoning] [--end-tokens ID,ID]
       nodea-bench --endpoint URL --served-model NAME [--pid N] [--n-ctx N]
                   [--scenarios ...] [--repeats N] [--warmup N] [--end-tokens ID,ID]
                   [--label name] [--out file.json]

  --endpoint   send the requests to URL/chat/completions and load no model;
               the API key, if any, comes from NODEA_BENCH_API_KEY
  --served-model
               the model those requests name
  --pid        with --endpoint, the server process whose memory is reported
  --speculation
               drafting in the whole model, default on
  --reasoning  stream the model's reasoning, as an endpoint does, so the first
               update is the first token thought rather than the first answered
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
                 decode_drop only when named: one reply of 8,192 tokens, its speed
                             around token 100 and around token 8,000. Needs
                             --n-ctx above 8,192 and a server that streams
                             token by token
                 kept_caches only when named: three conversations of about 6,000
                             tokens, each kept on a lane, then concurrent_1's
                             request alone. Its first update against that of
                             concurrent_1, run just before, is what keeping them
                             costs. Needs four lanes: --n-ctx 32768
                 one_off     only when named: five unrelated prompts, of about 33,
                             165, 375 and 600 tokens, and one of 570 that is
                             nearly all system message
  --end-tokens the model's end tokens, comma-separated ids, which decode_drop
               bans so that no reply ends early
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
    endpoint: Option<String>,
    served_model: String,
    pid: Option<u32>,
    speculation: bool,
    reasoning: bool,
    end_tokens: Vec<u32>,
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
        endpoint: None,
        served_model: String::new(),
        pid: None,
        speculation: true,
        reasoning: false,
        end_tokens: Vec::new(),
    };
    let mut named_scenarios = false;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or(format!("{flag} needs a value"));
        let number = |v: String| v.parse::<usize>().map_err(|e| format!("{flag}: {e}"));
        match flag.as_str() {
            "--model" => args.model = value()?,
            "--scenarios" => {
                named_scenarios = true;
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
            "--endpoint" => args.endpoint = Some(value()?.trim_end_matches('/').to_string()),
            "--served-model" => args.served_model = value()?,
            "--pid" => args.pid = Some(number(value()?)? as u32),
            "--speculation" => {
                args.speculation = match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("--speculation: {other} is not on or off")),
                }
            }
            "--reasoning" => args.reasoning = true,
            "--end-tokens" => {
                args.end_tokens = value()?
                    .split(',')
                    .map(|id| id.trim().parse().map_err(|e| format!("{flag}: {id}: {e}")))
                    .collect::<Result<_, _>>()?
            }
            "-h" | "--help" => return Err(String::new()),
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if args.endpoint.is_some() {
        if !args.model.is_empty() || args.idle_model.is_some() {
            return Err("--endpoint loads no model: use --served-model".to_string());
        }
        if args.served_model.is_empty() {
            return Err("--endpoint needs --served-model".to_string());
        }
        if !args.speculation || args.reasoning {
            return Err(
                "--speculation and --reasoning set up the engine, not a server".to_string(),
            );
        }
        if !named_scenarios {
            args.scenarios.retain(|s| !s.starts_with("pooled_"));
        }
        if args.scenarios.iter().any(|s| s.starts_with("pooled_")) {
            return Err("the pooled scenarios run in this process, not on an endpoint".to_string());
        }
    } else if args.model.is_empty() {
        return Err("--model is required".to_string());
    } else if args.pid.is_some() || !args.served_model.is_empty() {
        return Err("--pid and --served-model go with --endpoint".to_string());
    }
    if args.repeats == 0 {
        return Err("--repeats must be at least 1".to_string());
    }
    if let Some(unknown) = args
        .scenarios
        .iter()
        .find(|s| !SCENARIOS.contains(&s.as_str()) && !EXTRA_SCENARIOS.contains(&s.as_str()))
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
        "long_decode" | "decode_drop" => vec![vec![chat(
            vec![user(
                "Count from 1 to 5000, one number per line, with no other text.",
            )],
            if name == "decode_drop" { DROP_TOKENS } else { 4096 },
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
        "one_off" => [0, 22, 57, 95]
            .iter()
            .map(|&notes| {
                // Each prompt starts in its own way, so none continues another.
                let start = format!("{run}-{notes}. ");
                let notes = "Parcel left depot nine today. ".repeat(notes);
                vec![chat(vec![user(&format!("{start}{notes}Name one sea."))], 2, false)]
            })
            .chain([{
                let notes = "Parcel left depot nine today. ".repeat(91);
                let system = json!({"role": "system", "content": format!("{run}-system. {notes}")});
                vec![chat(vec![system, user("Name one sea.")], 2, false)]
            }])
            .collect(),
        "kept_caches" => {
            let kept = (1..=3).map(|i| {
                let long = format!("Report {i}.\n{}", format!("{DOCUMENT}\n\n").repeat(14));
                vec![chat(vec![user(&long)], 1, false)]
            });
            let lone = scenario_steps("concurrent_1", run);
            kept.chain(lone).collect()
        }
        other => unreachable!("unknown scenario {other}, checked in parse_args"),
    }
}

// --- Measurement -----------------------------------------------------------

/// Peak resident memory of one process, sampled every 20 ms.
struct MemorySampler {
    pid: sysinfo::Pid,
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
    fn start(pid: sysinfo::Pid) -> Self {
        let peak = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (thread_peak, thread_stop) = (peak.clone(), stop.clone());
        let thread = std::thread::spawn(move || {
            let mut system = sysinfo::System::new();
            while !thread_stop.load(Ordering::Relaxed) {
                thread_peak.fetch_max(resident_bytes(&mut system, pid), Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        Self {
            pid,
            peak,
            stop,
            thread: Some(thread),
        }
    }

    /// Start a new window: the peak is reset to the current footprint.
    fn reset(&self) {
        let now = resident_bytes(&mut sysinfo::System::new(), self.pid);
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
    /// Each update carrying text or reasoning: when it arrived, and what it added.
    updates: Vec<(Duration, String)>,
    output: String,
    finish_reason: Option<String>,
    prompt_tokens: u32,
    completion_tokens: u32,
    error: Option<String>,
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// What a scenario runs on: the whole model, the model cut into a pool, or a
/// server.
#[derive(Clone, Copy)]
enum Engine<'a> {
    Whole(&'a Model),
    Pool(&'a Pool),
    Http(&'a Endpoint),
}

/// A server speaking the OpenAI chat API.
struct Endpoint {
    client: reqwest::Client,
    url: String,
    model: String,
    api_key: Option<String>,
}

impl Endpoint {
    fn new(base: &str, model: &str, api_key: Option<String>) -> Self {
        Self {
            // A new connection each time: a server may close a kept one just as
            // the next request goes out, and fail a request it never saw.
            client: reqwest::Client::builder()
                .pool_max_idle_per_host(0)
                .build()
                .expect("an HTTP client"),
            url: format!("{base}/chat/completions"),
            model: model.to_string(),
            api_key,
        }
    }

    /// Stream one request into `record`. Any reply that is not a complete
    /// stream ending in its token counts is an error, never a fast request.
    async fn stream(
        &self,
        request: &Value,
        start: Instant,
        record: &mut RequestRecord,
    ) -> Result<(), String> {
        let mut body = request.clone();
        body["model"] = json!(self.model);
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": true});
        let mut call = self.client.post(&self.url).json(&body);
        if let Some(key) = &self.api_key {
            call = call.bearer_auth(key);
        }
        let mut response = call.send().await.map_err(|e| e.to_string())?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            return Err(format!("HTTP {status}: {text}"));
        }

        let mut pending = Vec::new();
        let mut has_usage = false;
        while let Some(bytes) = response.chunk().await.map_err(|e| e.to_string())? {
            let arrived = start.elapsed();
            pending.extend_from_slice(&bytes);
            while let Some(end) = pending.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = pending.drain(..=end).collect();
                let line = std::str::from_utf8(&line).map_err(|e| e.to_string())?;
                let Some(data) = line.trim().strip_prefix("data:") else {
                    continue; // blank separators, comments and event names
                };
                if data.trim() == "[DONE]" {
                    return match (has_usage, record.completion_tokens) {
                        (false, _) => Err("the stream reported no usage".to_string()),
                        // Its end would otherwise count as a fast first update.
                        (true, 0) => Err("the reply has no tokens".to_string()),
                        (true, _) => Ok(()),
                    };
                }
                let chunk: Value = serde_json::from_str(data)
                    .map_err(|e| format!("a stream chunk is not JSON: {e}"))?;
                has_usage |= record_chunk(record, arrived, &chunk)?;
            }
        }
        Err("the stream ended before [DONE]".to_string())
    }
}

/// Collects one streamed chunk into its request's record; true when it
/// carried the token counts.
fn record_chunk(
    record: &mut RequestRecord,
    arrived: Duration,
    chunk: &Value,
) -> Result<bool, String> {
    if let Some(error) = chunk.get("error").filter(|e| !e.is_null()) {
        return Err(format!("the stream reported an error: {error}"));
    }
    let choice = &chunk["choices"][0];
    let delta = &choice["delta"];
    let text = delta["content"].as_str().unwrap_or_default();
    let reasoning = delta["reasoning_content"].as_str().unwrap_or_default();
    let calls = delta["tool_calls"].as_array().filter(|c| !c.is_empty());
    record.output.push_str(text);
    if let Some(calls) = calls {
        record
            .output
            .push_str(&Value::from(calls.clone()).to_string());
    }
    // A chunk with only a role is sent before the model has read the prompt.
    if !text.is_empty() || !reasoning.is_empty() {
        record.updates.push((arrived, format!("{reasoning}{text}")));
    }
    if !text.is_empty() || !reasoning.is_empty() || calls.is_some() {
        record.first_update.get_or_insert(arrived);
    }
    if let Some(reason) = choice["finish_reason"].as_str() {
        record.finish_reason = Some(reason.to_string());
    }
    let count = |key: &str| chunk["usage"][key].as_u64().map(|n| n as u32);
    match (count("prompt_tokens"), count("completion_tokens")) {
        (Some(prompt), Some(completion)) => {
            record.prompt_tokens = prompt;
            record.completion_tokens = completion;
            Ok(true)
        }
        _ => Ok(false),
    }
}

async fn run_http(endpoint: &Endpoint, request: &Value) -> (RequestRecord, Duration) {
    let mut record = RequestRecord::default();
    let start = Instant::now();
    if let Err(error) = endpoint.stream(request, start, &mut record).await {
        record.error = Some(error);
    }
    (record, start.elapsed())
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
        let n_layer = header.n_layer().ok_or("the GGUF has no block_count")?;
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
    let arrived = start.elapsed();
    record.first_update.get_or_insert(arrived);
    let added = message.reasoning.clone().unwrap_or_default() + &message.text;
    if !added.is_empty() {
        record.updates.push((arrived, added));
    }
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
        Engine::Http(endpoint) => run_http(endpoint, request).await,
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

/// `decode_drop`'s speeds: around token 100 and around token 8,000.
/// `tokens_by(i)` is how many tokens the first `i + 1` updates hold: an update
/// may carry several.
fn decode_drop(
    record: &RequestRecord,
    tokens_by: impl Fn(usize) -> usize,
) -> Result<(f64, f64), String> {
    let tokens = record.completion_tokens as usize;
    if tokens < DROP_TOKENS {
        return Err(format!(
            "the reply ended after {tokens} of {DROP_TOKENS} tokens (see --end-tokens)"
        ));
    }
    // A few tokens show nothing, such as reasoning tags.
    let last = record.updates.len().checked_sub(1).ok_or("no updates")?;
    let seen = tokens_by(last);
    if seen.abs_diff(tokens) > tokens / 100 {
        return Err(format!(
            "{tokens} tokens were generated but {seen} counted in the stream, so they cannot be timed"
        ));
    }
    // The first update that reaches token `n`: its token count and time.
    let reach = |n: usize| {
        let (mut low, mut high) = (0, last);
        while low < high {
            let middle = (low + high) / 2;
            match tokens_by(middle) < n {
                true => low = middle + 1,
                false => high = middle,
            }
        }
        (tokens_by(low), record.updates[low].0)
    };
    let speed = |(from, to)| {
        let ((from, start), (to, end)) = (reach(from), reach(to));
        (to - from) as f64 / (end - start).as_secs_f64()
    };
    Ok((speed(DROP_EARLY), speed(DROP_LATE)))
}

/// One run of a scenario: its steps in order, each step's requests at once.
async fn run_scenario(
    engine: Engine<'_>,
    name: &str,
    steps: &[Vec<Value>],
    memory: Option<&MemorySampler>,
) -> Value {
    if let Some(memory) = memory {
        memory.reset();
    }
    let start = Instant::now();
    let mut requests = Vec::new();
    let mut drop = None;
    for step in steps {
        let results = futures::future::join_all(step.iter().map(|r| run_request(engine, r))).await;
        if let ("decode_drop", [(record, _)]) = (name, results.as_slice()) {
            if record.error.is_none() {
                drop = Some(decode_drop(record, |i| match engine {
                    // The engine gathers what it generates in some 20 ms.
                    Engine::Whole(model) => {
                        let text: String =
                            record.updates[..=i].iter().map(|u| u.1.as_str()).collect();
                        model.tokenize(&text).map_or(0, |t| t.len())
                    }
                    // A server is taken to stream token by token, and
                    // `decode_drop` refuses one that does not.
                    _ => i + 1,
                }));
            }
        }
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
        "peak_rss_mb": memory.map(MemorySampler::peak_mb),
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
    match drop {
        Some(Ok((early, late))) => {
            run["decode_tps_100"] = json!(early);
            run["decode_tps_8000"] = json!(late);
        }
        Some(Err(error)) => {
            requests[0]["error"] = json!(error);
            run["errors"] = json!(1);
        }
        None => {}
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
    if let Some(url) = args.endpoint.clone() {
        return run_endpoint(args, &url).await;
    }
    let path = model_path(&args.model)?;
    let memory = MemorySampler::start(sysinfo::get_current_pid().expect("own pid"));
    let (n_ctx, n_gpu_layers) = (args.load.n_ctx.floor(), args.load.n_gpu_layers);

    // Loaded first, as a node's resident model would be, and never used.
    let _idle = match &args.idle_model {
        Some(idle) => Some(Model::load(&model_path(idle)?, args.load).await?),
        None => None,
    };

    let load_start = Instant::now();
    let model = Model::load(&path, args.load).await?;
    let load_s = load_start.elapsed().as_secs_f64();
    if !args.speculation {
        model.set_speculation(false);
    }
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
        scenarios.push(measure(engine, name, &args, Some(&memory)).await);
    }

    let mut report = report(&args, scenarios);
    report["model"] = json!({
        "name": args.model,
        "file": path.file_name().map(|f| f.to_string_lossy().to_string()),
        "size_bytes": std::fs::metadata(&path).map(|m| m.len()).ok(),
        "info": info,
    });
    report["load"] = json!({
        "n_ctx": n_ctx,
        "n_gpu_layers": n_gpu_layers,
        "kv_cache": kv_cache,
        "load_s": load_s,
    });
    report["idle_model"] = json!(args.idle_model);
    report["speculation"] = json!(args.speculation);
    write_report(&args, &report)
}

/// The scenarios against a server: how it loaded its model is its own
/// business, so the report has no load time, and `n_ctx` is what `--n-ctx` says.
async fn run_endpoint(args: Args, url: &str) -> Result<(), String> {
    let endpoint = Endpoint::new(url, &args.served_model, std::env::var(API_KEY_ENV).ok());
    let memory = match args.pid.map(sysinfo::Pid::from_u32) {
        Some(pid) if resident_bytes(&mut sysinfo::System::new(), pid) == 0 => {
            return Err(format!("--pid {pid}: no such process"));
        }
        Some(pid) => Some(MemorySampler::start(pid)),
        None => None,
    };
    let mut scenarios = Vec::new();
    for name in &args.scenarios {
        scenarios.push(measure(Engine::Http(&endpoint), name, &args, memory.as_ref()).await);
    }
    let mut report = report(&args, scenarios);
    report["model"] = json!({"name": args.served_model});
    report["load"] = json!({"n_ctx": args.load.n_ctx.floor()});
    report["endpoint"] = json!(url);
    write_report(&args, &report)
}

/// A scenario's warmups and measured runs.
async fn measure(
    engine: Engine<'_>,
    name: &str,
    args: &Args,
    memory: Option<&MemorySampler>,
) -> Value {
    let steps = |run| {
        let mut steps = scenario_steps(name, run);
        if name == "decode_drop" && !args.end_tokens.is_empty() {
            let banned = args
                .end_tokens
                .iter()
                .map(|id| (id.to_string(), json!(-100)));
            steps[0][0]["logit_bias"] = Value::Object(banned.collect());
        }
        // `decode_drop` times every token, the ones thought included. A server
        // is not asked: it streams reasoning by itself, and may refuse a field
        // that is not OpenAI's.
        if matches!(engine, Engine::Whole(_)) && (args.reasoning || name == "decode_drop") {
            for request in steps.iter_mut().flatten() {
                request["include_reasoning"] = json!(true);
                request["tool_call_deltas"] = json!(true);
            }
        }
        steps
    };
    // Warmups use their own sessions, so they cannot prime a measured run.
    for i in 0..args.warmup {
        eprintln!("[nodea-bench] {name}: warmup {}/{}", i + 1, args.warmup);
        run_scenario(engine, name, &steps(1000 + i), memory).await;
    }
    let mut runs = Vec::new();
    for i in 0..args.repeats {
        eprintln!("[nodea-bench] {name}: run {}/{}", i + 1, args.repeats);
        runs.push(run_scenario(engine, name, &steps(i), memory).await);
    }
    json!({"name": name, "runs": runs})
}

/// What every report has; the caller adds the model and how it was loaded.
fn report(args: &Args, scenarios: Vec<Value>) -> Value {
    json!({
        "schema": SCHEMA,
        "label": args.label,
        "machine": machine(),
        "repeats": args.repeats,
        "warmup": args.warmup,
        "scenarios": scenarios,
    })
}

fn write_report(args: &Args, report: &Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(report).unwrap();
    match &args.out {
        Some(out) => std::fs::write(out, text).map_err(|e| format!("{}: {e}", out.display()))?,
        None => println!("{text}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    /// Serves one request with `response` and returns what was asked.
    fn serve(response: String) -> (Endpoint, std::thread::JoinHandle<String>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let served = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut asked = Vec::new();
            let mut buffer = [0; 4096];
            while !String::from_utf8_lossy(&asked).contains("\"stream_options\"") {
                let n = socket.read(&mut buffer).unwrap();
                assert!(n > 0, "the request ended early");
                asked.extend_from_slice(&buffer[..n]);
            }
            socket.write_all(response.as_bytes()).unwrap();
            String::from_utf8(asked).unwrap()
        });
        (
            Endpoint::new(&base, "served", Some("secret".into())),
            served,
        )
    }

    fn sse(chunks: &[Value], end: &str) -> String {
        let events: String = chunks.iter().map(|c| format!("data: {c}\n\n")).collect();
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{events}{end}"
        )
    }

    fn delta(delta: Value) -> Value {
        json!({"choices": [{"index": 0, "delta": delta, "finish_reason": null}]})
    }

    fn usage() -> Value {
        json!({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3}})
    }

    async fn ask(response: String) -> (RequestRecord, String) {
        let (endpoint, served) = serve(response);
        let request = chat(vec![user("hi")], 8, false);
        let (record, _) = run_http(&endpoint, &request).await;
        (record, served.join().unwrap())
    }

    #[tokio::test]
    async fn a_stream_is_recorded_like_an_in_process_reply() {
        let (record, asked) = ask(sse(
            &[
                delta(json!({"role": "assistant", "content": null})),
                delta(json!({"reasoning_content": "hm"})),
                delta(json!({"content": "Hé"})),
                json!({"choices": [{"index": 0, "delta": {"content": "llo"}, "finish_reason": "stop"}]}),
                usage(),
            ],
            "data: [DONE]\n\n",
        ))
        .await;
        assert_eq!(record.error, None);
        assert_eq!(record.output, "Héllo");
        assert_eq!(record.updates.len(), 3);
        assert_eq!(record.first_update, Some(record.updates[0].0));
        assert_eq!(record.finish_reason.as_deref(), Some("stop"));
        assert_eq!((record.prompt_tokens, record.completion_tokens), (7, 3));
        assert!(asked.starts_with("POST /v1/chat/completions "), "{asked}");
        assert!(asked.contains("Bearer secret"), "{asked}");
        assert!(asked.contains("\"model\":\"served\""), "{asked}");
    }

    /// A server may close a connection it kept open just as the next request
    /// goes out on it, which would fail a request it never saw.
    #[tokio::test]
    async fn each_request_opens_its_own_connection() {
        let body = format!("data: {}\n\ndata: [DONE]\n\n", usage());
        let reply = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let mut open = Vec::new(); // kept, as a server with keep-alive does
            for _ in 0..2 {
                let (mut socket, _) = listener.accept().unwrap();
                let _ = socket.read(&mut [0; 4096]).unwrap();
                socket.write_all(reply.as_bytes()).unwrap();
                open.push(socket);
            }
            std::thread::sleep(Duration::from_secs(5));
        });
        let endpoint = Endpoint::new(&base, "served", None);
        let request = chat(vec![user("hi")], 8, false);
        for _ in 0..2 {
            let reply = tokio::time::timeout(Duration::from_secs(2), run_http(&endpoint, &request));
            let (record, _) = reply.await.expect("a new connection");
            assert_eq!(record.error, None);
        }
    }

    #[test]
    fn a_role_alone_is_not_the_first_update() {
        let mut record = RequestRecord::default();
        let at = Duration::from_millis;
        for role in [
            json!({"role": "assistant", "content": null}),
            json!({"role": "assistant", "content": ""}),
        ] {
            record_chunk(&mut record, at(1), &delta(role)).unwrap();
        }
        assert_eq!(record.first_update, None);
        let call = json!({"tool_calls": [{"index": 0, "function": {"name": "find"}}]});
        record_chunk(&mut record, at(2), &delta(call)).unwrap();
        assert_eq!(record.first_update, Some(at(2)));
        assert!(record.output.contains("find"));
    }

    #[tokio::test]
    async fn an_incomplete_reply_is_an_error() {
        let text = delta(json!({"content": "Hi"}));
        for (response, expected) in [
            (sse(&[text.clone(), usage()], ""), "before [DONE]"),
            (
                sse(std::slice::from_ref(&text), "data: [DONE]\n\n"),
                "no usage",
            ),
            (
                sse(
                    &[
                        json!({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 0}}),
                    ],
                    "data: [DONE]\n\n",
                ),
                "no tokens",
            ),
            (
                sse(&[text, json!({"error": {"message": "boom"}})], ""),
                "boom",
            ),
            (
                "HTTP/1.1 503 Busy\r\nContent-Length: 4\r\n\r\nfull".to_string(),
                "HTTP 503",
            ),
        ] {
            let (record, _) = ask(response).await;
            let error = record.error.expect("an error");
            assert!(error.contains(expected), "{error}");
        }
    }

    /// 100 tokens a second for the first half of the reply, 50 for the rest,
    /// `per_update` tokens in each update.
    fn slowing(tokens: usize, per_update: usize) -> RequestRecord {
        let mut now = Duration::ZERO;
        RequestRecord {
            updates: (1..=tokens)
                .filter_map(|n| {
                    now += Duration::from_millis(if n <= tokens / 2 { 10 } else { 20 });
                    (n % per_update == 0 || n == tokens).then(|| (now, "x".repeat(per_update)))
                })
                .collect(),
            completion_tokens: tokens as u32,
            ..Default::default()
        }
    }

    #[test]
    fn decode_drop_compares_the_start_with_the_end() {
        for per_update in [1, 4] {
            let record = slowing(DROP_TOKENS, per_update);
            let (early, late) = decode_drop(&record, |i| (i + 1) * per_update).unwrap();
            assert!((early - 100.0).abs() < 0.01, "{early}");
            assert!((late - 50.0).abs() < 0.01, "{late}");
        }
    }

    #[test]
    fn decode_drop_refuses_what_it_cannot_time() {
        let error = decode_drop(&slowing(DROP_TOKENS - 1, 1), |i| i + 1).unwrap_err();
        assert!(error.contains("ended after 8191"), "{error}");
        let error = decode_drop(&slowing(DROP_TOKENS, 4), |i| i + 1).unwrap_err();
        assert!(error.contains("2048 counted"), "{error}");
    }
}
