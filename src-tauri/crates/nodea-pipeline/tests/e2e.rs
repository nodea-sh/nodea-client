//! End to end: the orchestrator and two nodes as separate processes, followed
//! through their logs, for every model in [`MODELS`]. Each node starts with
//! no model on disk and must download only its slice (checked from its log).
//! Once the shards are loaded the orchestrator runs [`REQUESTS`], each with the orchestrator
//! simulated in a different place (same machine, customer LAN, cloud), and
//! each one's tokens are checked against the full model run in this process. The test ends with a table of tokens/s per request.
//!
//! Runs only with `NODEA_PIPELINE_E2E=1` (see `make pipeline-e2e`). Each run
//! keeps its logs in `.cache/pipeline-runs/<timestamp>/<model>/`.

use nodea_pipeline::stage::{generate, Stage};
use nodea_pipeline::{load_model, pinned_model};
use serde_json::Value;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// Pinned models (`nodea-inference/tests/models.toml`), smallest first.
const MODELS: [&str; 5] = ["smoke", "lfm2", "tools", "gemma3", "medium"];

/// Where the orchestrator runs relative to the nodes, and the one-way latency
/// of the link between it and each node. Every `Forward` and `ForwardResult`
/// crosses that link, so each token pays it four times (two nodes, there and
/// back). Both nodes get the same latency.
struct Placement {
    name: &'static str,
    one_way_ms: f64,
}

/// Run one after another on the same loaded shards, each in its own session
/// and with the orchestrator in its own place. The orchestrator is most
/// likely in the cloud; a customer may also run it in their own LAN.
/// Latencies are typical one-way node-to-orchestrator figures.
const REQUESTS: [(Placement, &str); 7] = [
    (
        Placement {
            name: "same machine (reference)",
            one_way_ms: 0.0,
        },
        "The capital of France is",
    ),
    (
        Placement {
            name: "customer LAN, wired",
            one_way_ms: 1.0,
        },
        "Write a short poem about the sea:",
    ),
    (
        Placement {
            name: "customer LAN, Wi-Fi",
            one_way_ms: 4.0,
        },
        "def fibonacci(n):",
    ),
    (
        Placement {
            name: "cloud, nearest region",
            one_way_ms: 10.0,
        },
        "List three uses for a paperclip:",
    ),
    (
        Placement {
            name: "cloud, same continent",
            one_way_ms: 25.0,
        },
        "Explain photosynthesis in one sentence.",
    ),
    (
        Placement {
            name: "cloud, across the Atlantic",
            one_way_ms: 45.0,
        },
        "Translate 'good morning' into Spanish:",
    ),
    (
        Placement {
            name: "cloud, other side of the world",
            one_way_ms: 100.0,
        },
        "The three primary colors are",
    ),
];
const MAX_TOKENS: usize = 32;
const NODES: [&str; 2] = ["node-a", "node-b"];

struct Proc {
    name: String,
    child: Child,
    log: PathBuf,
    read: u64,
    partial: String,
    events: Vec<Value>,
}

struct Run {
    dir: PathBuf,
    procs: Vec<Proc>,
}

impl Drop for Run {
    fn drop(&mut self) {
        for p in &mut self.procs {
            let _ = p.child.kill();
            let _ = p.child.wait();
        }
    }
}

impl Run {
    /// Start `bin` as `name`, its stdout and stderr both in `<dir>/<name>.log`.
    fn spawn(&mut self, name: &str, bin: &str, args: &[&str]) {
        let log = self.dir.join(format!("{name}.log"));
        let out = File::create(&log).unwrap();
        let child = Command::new(bin)
            .args(args)
            .stdout(Stdio::from(out.try_clone().unwrap()))
            .stderr(Stdio::from(out))
            .spawn()
            .unwrap_or_else(|e| panic!("could not start {bin}: {e}"));
        self.procs.push(Proc {
            name: name.into(),
            child,
            log,
            read: 0,
            partial: String::new(),
            events: Vec::new(),
        });
    }

    /// Read what the logs gained since the last poll. A `failed` or `error`
    /// event anywhere fails the run.
    fn poll(&mut self) -> Result<(), String> {
        for p in &mut self.procs {
            let mut file = File::open(&p.log).map_err(|e| e.to_string())?;
            file.seek(SeekFrom::Start(p.read))
                .map_err(|e| e.to_string())?;
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
            p.read += bytes.len() as u64;
            p.partial.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(end) = p.partial.find('\n') {
                let line: String = p.partial.drain(..=end).collect();
                // llama.cpp's own log and stray prints are not JSON.
                let Ok(event) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                if matches!(event["event"].as_str(), Some("failed" | "error")) {
                    return Err(format!("{} logged {}", p.name, line.trim()));
                }
                p.events.push(event);
            }
        }
        Ok(())
    }

    fn count(&self, proc_name: &str, event: &str) -> usize {
        self.procs
            .iter()
            .filter(|p| p.name == proc_name)
            .flat_map(|p| &p.events)
            .filter(|e| e["event"] == event)
            .count()
    }

    fn all(&self, proc_name: &str, event: &str) -> Vec<&Value> {
        self.procs
            .iter()
            .filter(|p| p.name == proc_name)
            .flat_map(|p| &p.events)
            .filter(|e| e["event"] == event)
            .collect()
    }

    /// Wait until `proc_name` has logged `event` `n` times. Fails on a
    /// timeout, a failure event, or any process exiting first.
    fn milestone(
        &mut self,
        proc_name: &str,
        event: &str,
        n: usize,
        timeout: Duration,
    ) -> Result<(), String> {
        let started = Instant::now();
        loop {
            // Exits first, then the logs: a process that logged the milestone
            // and exited between the two is not an early exit.
            let mut exited = None;
            for p in &mut self.procs {
                if let Ok(Some(status)) = p.child.try_wait() {
                    exited = Some(format!("{} exited early ({status})", p.name));
                }
            }
            self.poll()?;
            if self.count(proc_name, event) >= n {
                eprintln!(
                    "  {event} x{n} after {:.1}s",
                    started.elapsed().as_secs_f64()
                );
                return Ok(());
            }
            if let Some(exited) = exited {
                return Err(format!("{exited} while waiting for {event} x{n}"));
            }
            if started.elapsed() > timeout {
                return Err(format!(
                    "timed out after {timeout:?} waiting for {event} x{n}"
                ));
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Wait for every process to exit, and require success.
    fn finish(&mut self, timeout: Duration) -> Result<(), String> {
        let started = Instant::now();
        for p in &mut self.procs {
            loop {
                match p.child.try_wait().map_err(|e| e.to_string())? {
                    Some(status) if status.success() => break,
                    Some(status) => return Err(format!("{} exited with {status}", p.name)),
                    None if started.elapsed() > timeout => {
                        return Err(format!("{} did not exit within {timeout:?}", p.name))
                    }
                    None => std::thread::sleep(Duration::from_millis(50)),
                }
            }
        }
        self.poll()
    }

    fn dump(&self) {
        eprintln!("\nrun dir: {}", self.dir.display());
        for p in &self.procs {
            let text = std::fs::read_to_string(&p.log).unwrap_or_default();
            let lines: Vec<_> = text.lines().collect();
            eprintln!(
                "\n--- {} (last {} of {} lines) ---",
                p.log.display(),
                lines.len().min(50),
                lines.len()
            );
            for line in &lines[lines.len().saturating_sub(50)..] {
                eprintln!("{line}");
            }
        }
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn first_difference(a: &[i64], b: &[i64]) -> Option<usize> {
    (0..a.len().max(b.len())).find(|&i| a.get(i) != b.get(i))
}

/// One request's result, as the orchestrator logged it.
struct Generated {
    tokens: Vec<i64>,
    ms: f64,
    prefill_ms: f64,
    decode_ms_per_token: f64,
}

/// Every request's result, in [`REQUESTS`] order.
fn pipeline(run: &mut Run, model: &str) -> Result<Vec<Generated>, String> {
    let port = free_port();
    let listen = format!("127.0.0.1:{port}");
    let max_tokens = MAX_TOKENS.to_string();
    let requests: Vec<String> = REQUESTS
        .iter()
        .map(|(place, prompt)| format!("{}:{prompt}", place.one_way_ms))
        .collect();
    let mut args = vec![
        "--listen",
        &listen,
        "--model",
        model,
        "--max-tokens",
        &max_tokens,
    ];
    for request in &requests {
        args.extend(["--request", request.as_str()]);
    }
    run.spawn(
        "orchestrator",
        env!("CARGO_BIN_EXE_pipeline-orchestrator"),
        &args,
    );
    run.milestone("orchestrator", "listening", 1, Duration::from_secs(30))?;

    let url = format!("http://{listen}");
    // Empty, so each node downloads its slice from Hugging Face; removed
    // when the run ends.
    let slices = tempfile::tempdir().unwrap();
    let models_dir = slices.path().to_str().unwrap();
    for id in NODES {
        run.spawn(
            id,
            env!("CARGO_BIN_EXE_pipeline-node"),
            &[
                "--orchestrator",
                &url,
                "--id",
                id,
                "--models-dir",
                models_dir,
            ],
        );
    }

    let o = "orchestrator";
    run.milestone(o, "node_connected", 2, Duration::from_secs(30))?;
    run.milestone(o, "plan_created", 1, Duration::from_secs(120))?;
    run.milestone(o, "shard_ready", 2, Duration::from_secs(300))?;
    for id in NODES {
        let done = run.all(id, "download_done");
        let [done] = done.as_slice() else {
            return Err(format!("{id} logged {} download_done", done.len()));
        };
        let (bytes, of) = (done["bytes"].as_u64(), done["model_bytes"].as_u64());
        match (bytes, of) {
            (Some(bytes), Some(of)) if done["cached"] == false && bytes < of => eprintln!(
                "  {id} downloaded {} of {} MiB in {} requests",
                bytes >> 20,
                of >> 20,
                done["requests"]
            ),
            _ => return Err(format!("{id} did not download only its slice: {done}")),
        }
    }
    for n in 1..=REQUESTS.len() {
        run.milestone(o, "request", n, Duration::from_secs(60))?;
        run.milestone(o, "prefill_done", n, Duration::from_secs(60))?;
        run.milestone(o, "generation_done", n, Duration::from_secs(300))?;
    }
    run.milestone(o, "all_done", 1, Duration::from_secs(30))?;
    run.finish(Duration::from_secs(30))?;

    let done = run.all(o, "generation_done");
    let mut results = Vec::new();
    for ((place, prompt), done) in REQUESTS.iter().zip(done) {
        if done["prompt"] != *prompt {
            return Err(format!("expected a response to {prompt:?}, got {done}"));
        }
        let number = |key: &str| done[key].as_f64().unwrap_or_default();
        eprintln!(
            "  request  {prompt:?}, orchestrator: {} ({} ms one way to each node)\n  response {:?}\n           {} ms (prefill {:.1} ms, {:.1} ms/token)",
            place.name,
            place.one_way_ms,
            done["text"].as_str().unwrap_or_default(),
            done["ms"],
            number("prefill_ms"),
            number("decode_ms_per_token")
        );
        results.push(Generated {
            tokens: done["tokens"]
                .as_array()
                .and_then(|t| t.iter().map(Value::as_i64).collect())
                .ok_or_else(|| format!("generation_done has no token list: {done}"))?,
            ms: number("ms"),
            prefill_ms: number("prefill_ms"),
            decode_ms_per_token: number("decode_ms_per_token"),
        });
    }
    Ok(results)
}

/// One row of the final table.
struct Row {
    model: &'static str,
    orchestrator: &'static str,
    one_way_ms: f64,
    prompt: &'static str,
    pipelined: Generated,
    /// The full model in this process, end to end.
    full_tokens_per_s: f64,
}

/// Run `model` through the pipeline and check every request against the full
/// model. The table rows, or why the model failed.
fn run_model(model: &'static str, dir: PathBuf) -> Result<Vec<Row>, String> {
    let Some(path) = pinned_model(model) else {
        return Ok(Vec::new());
    };
    std::fs::create_dir_all(&dir).unwrap();
    let dir = dir.canonicalize().unwrap();
    eprintln!("\nmodel {model}, run dir {}", dir.display());

    let mut run = Run {
        dir,
        procs: Vec::new(),
    };
    let generated = pipeline(&mut run, model).inspect_err(|_| run.dump())?;

    // The reference: each prompt on the full model, from an empty KV cache.
    let full = load_model(&path)?;
    let mut rows = Vec::new();
    for ((place, prompt), pipelined) in REQUESTS.iter().zip(generated) {
        let mut stage = [Stage::new(&full, true, true)?];
        let started = Instant::now();
        let expected: Vec<i64> = generate(&mut stage, prompt, MAX_TOKENS)?
            .into_iter()
            .map(i64::from)
            .collect();
        let full_tokens_per_s = expected.len() as f64 / started.elapsed().as_secs_f64();
        if let Some(i) = first_difference(&expected, &pipelined.tokens) {
            run.dump();
            return Err(format!(
                "{prompt:?}: pipelined tokens differ from the full model at index {i}\n  full:      {expected:?}\n  pipelined: {:?}",
                pipelined.tokens
            ));
        }
        rows.push(Row {
            model,
            orchestrator: place.name,
            one_way_ms: place.one_way_ms,
            prompt,
            pipelined,
            full_tokens_per_s,
        });
    }
    eprintln!(
        "  {model}: {} requests equal the full model's tokens",
        REQUESTS.len()
    );
    Ok(rows)
}

/// Tokens/s per request, as a Markdown table.
fn print_table(rows: &[Row]) {
    eprintln!(
        "\n| model | orchestrator | node ↔ orchestrator ms (one way) | prompt | tokens | prefill ms | decode tok/s | end-to-end tok/s | full model tok/s |"
    );
    eprintln!("|---|---|---:|---|---:|---:|---:|---:|---:|");
    for r in rows {
        let g = &r.pipelined;
        // A request that ends on its first token has no decode step.
        let decode = if g.tokens.len() > 1 {
            format!("{:.1}", 1000.0 / g.decode_ms_per_token)
        } else {
            "–".into()
        };
        eprintln!(
            "| {} | {} | {} | {:?} | {} | {:.1} | {} | {:.1} | {:.1} |",
            r.model,
            r.orchestrator,
            r.one_way_ms,
            r.prompt,
            g.tokens.len(),
            g.prefill_ms,
            decode,
            g.tokens.len() as f64 * 1000.0 / g.ms.max(1.0),
            r.full_tokens_per_s
        );
    }
    eprintln!(
        "\ndecode tok/s excludes the prompt; end-to-end tok/s is every token over the whole request, prompt and session setup included. full model: one process, no orchestrator or network."
    );
}

#[test]
fn two_nodes_generate_what_the_full_model_does() {
    if std::env::var("NODEA_PIPELINE_E2E").as_deref() != Ok("1") {
        eprintln!("SKIP: set NODEA_PIPELINE_E2E=1 (make pipeline-e2e) to run");
        return;
    }
    let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S").to_string();
    let root = repo_root().join(".cache/pipeline-runs").join(stamp);
    std::fs::create_dir_all(&root).unwrap();
    let root = root.canonicalize().unwrap();

    let mut rows = Vec::new();
    let mut failures = Vec::new();
    for model in MODELS {
        match run_model(model, root.join(model)) {
            Ok(r) => rows.extend(r),
            Err(e) => failures.push(format!("{model}: {e}")),
        }
    }
    print_table(&rows);
    eprintln!("run dir {}", root.display());
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}
