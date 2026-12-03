//! End to end: the orchestrator and two nodes as separate processes, followed
//! through their logs. Once the shards are loaded the orchestrator runs several
//! requests, and each one's tokens are checked against the full model run in
//! this process.
//!
//! Runs only with `NODEA_PIPELINE_E2E=1` (see `make pipeline-e2e`);
//! `NODEA_PIPELINE_MODEL` picks the pinned model (default `smoke`). Each run
//! keeps its logs in `.cache/pipeline-runs/<timestamp>/`.

use nodea_pipeline::stage::{generate, Stage};
use nodea_pipeline::{load_model, pinned_model};
use serde_json::Value;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// Run one after another on the same loaded shards, each in its own session.
const PROMPTS: [&str; 3] = [
    "The capital of France is",
    "Write a short poem about the sea:",
    "def fibonacci(n):",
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

/// Every request's generated tokens, in prompt order.
fn pipeline(run: &mut Run, model: &str) -> Result<Vec<Vec<i64>>, String> {
    let port = free_port();
    let listen = format!("127.0.0.1:{port}");
    let max_tokens = MAX_TOKENS.to_string();
    let mut args = vec![
        "--listen",
        &listen,
        "--model",
        model,
        "--max-tokens",
        &max_tokens,
    ];
    for prompt in PROMPTS {
        args.extend(["--prompt", prompt]);
    }
    run.spawn(
        "orchestrator",
        env!("CARGO_BIN_EXE_pipeline-orchestrator"),
        &args,
    );
    run.milestone("orchestrator", "listening", 1, Duration::from_secs(30))?;

    let url = format!("http://{listen}");
    let models_dir = nodea_inference::test_models::models_dir();
    let models_dir = models_dir.to_str().unwrap();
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
    for n in 1..=PROMPTS.len() {
        run.milestone(o, "request", n, Duration::from_secs(60))?;
        run.milestone(o, "prefill_done", n, Duration::from_secs(60))?;
        run.milestone(o, "generation_done", n, Duration::from_secs(300))?;
    }
    run.milestone(o, "all_done", 1, Duration::from_secs(30))?;
    run.finish(Duration::from_secs(30))?;

    let done = run.all(o, "generation_done");
    let mut tokens = Vec::new();
    for (prompt, done) in PROMPTS.iter().zip(done) {
        if done["prompt"] != *prompt {
            return Err(format!("expected a response to {prompt:?}, got {done}"));
        }
        eprintln!(
            "  request  {prompt:?}\n  response {:?}\n           {} ms (prefill {:.1} ms, {:.1} ms/token)",
            done["text"].as_str().unwrap_or_default(),
            done["ms"],
            done["prefill_ms"].as_f64().unwrap_or_default(),
            done["decode_ms_per_token"].as_f64().unwrap_or_default()
        );
        tokens.push(
            done["tokens"]
                .as_array()
                .and_then(|t| t.iter().map(Value::as_i64).collect())
                .ok_or_else(|| format!("generation_done has no token list: {done}"))?,
        );
    }
    Ok(tokens)
}

#[test]
fn two_nodes_generate_what_the_full_model_does() {
    if std::env::var("NODEA_PIPELINE_E2E").as_deref() != Ok("1") {
        eprintln!("SKIP: set NODEA_PIPELINE_E2E=1 (make pipeline-e2e) to run");
        return;
    }
    let model = std::env::var("NODEA_PIPELINE_MODEL").unwrap_or_else(|_| "smoke".into());
    let Some(path) = pinned_model(&model) else {
        return;
    };

    let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S").to_string();
    let dir = repo_root().join(".cache/pipeline-runs").join(stamp);
    std::fs::create_dir_all(&dir).unwrap();
    let dir = dir.canonicalize().unwrap();
    eprintln!("model {model}, run dir {}", dir.display());

    let mut run = Run {
        dir,
        procs: Vec::new(),
    };
    let actual = match pipeline(&mut run, &model) {
        Ok(tokens) => tokens,
        Err(e) => {
            run.dump();
            panic!("{e}");
        }
    };

    // The reference: each prompt on the full model, from an empty KV cache.
    let full = load_model(&path).unwrap();
    for (prompt, actual) in PROMPTS.iter().zip(&actual) {
        let mut stage = [Stage::new(&full, true, true).unwrap()];
        let expected: Vec<i64> = generate(&mut stage, prompt, MAX_TOKENS)
            .unwrap()
            .into_iter()
            .map(i64::from)
            .collect();
        if let Some(i) = first_difference(&expected, actual) {
            run.dump();
            panic!(
                "{prompt:?}: pipelined tokens differ from the full model at index {i}\n  full:      {expected:?}\n  pipelined: {actual:?}"
            );
        }
    }
    eprintln!(
        "  {} requests equal the full model's tokens; run dir {}",
        PROMPTS.len(),
        run.dir.display()
    );
}
