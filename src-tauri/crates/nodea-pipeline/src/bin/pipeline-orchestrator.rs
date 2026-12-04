//! The thin orchestrator: waits for two nodes, splits the model's layers
//! between them by the memory each reports (from the model's GGUF header,
//! read with a range request, see `nodea_pipeline::plan` and `::remote`),
//! then generates
//! each prompt in turn on the loaded shards,
//! relaying hidden states from the first node to the second. Each prompt is
//! its own session, so it starts from an empty KV cache.
//!
//! Each request carries a simulated one-way latency between the orchestrator
//! and each node (it may run in the cloud, or in the customer's LAN): the
//! orchestrator waits that long before sending every `Forward` and after
//! receiving every `ForwardResult`, as if each message crossed a link that
//! slow. Bandwidth is not simulated.
//!
//!   pipeline-orchestrator --listen 127.0.0.1:50051 --model smoke --request "0:..." [--request "25:..."] --max-tokens 16

use nodea_inference::test_models;
use nodea_pipeline::log::emit;
use nodea_pipeline::plan;
use nodea_pipeline::proto::pipeline_server::{Pipeline, PipelineServer};
use nodea_pipeline::proto::{
    forward, forward_result, node_msg, orch_msg, shard_status::Status, EndSession, Forward,
    ForwardResult, Hidden, LoadShard, NodeMsg, OrchMsg,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::{Request, Response, Status as GrpcStatus, Streaming};

const N_NODES: usize = 2;

struct Args {
    listen: SocketAddr,
    model: String,
    requests: Vec<GenRequest>,
    max_tokens: usize,
}

/// `--request MS:PROMPT`: a prompt and the one-way latency, in milliseconds,
/// between the orchestrator and each node.
struct GenRequest {
    latency: Duration,
    prompt: String,
}

fn parse_request(value: &str) -> Result<GenRequest, String> {
    let (ms, prompt) = value
        .split_once(':')
        .ok_or_else(|| format!("--request {value:?}: expected MS:PROMPT"))?;
    let ms: f64 = ms
        .parse()
        .map_err(|e| format!("--request {value:?}: latency: {e}"))?;
    if !ms.is_finite() || ms < 0.0 || prompt.is_empty() {
        return Err(format!("--request {value:?}: expected MS:PROMPT, MS >= 0"));
    }
    Ok(GenRequest {
        latency: Duration::from_secs_f64(ms / 1000.0),
        prompt: prompt.to_string(),
    })
}

fn parse_args() -> Result<Args, String> {
    let mut listen = None;
    let mut model = None;
    let mut requests = Vec::new();
    let mut max_tokens = 16;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--listen" => listen = Some(value.parse().map_err(|e| format!("--listen: {e}"))?),
            "--model" => model = Some(value),
            "--request" => requests.push(parse_request(&value)?),
            "--max-tokens" => {
                max_tokens = value.parse().map_err(|e| format!("--max-tokens: {e}"))?
            }
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    Ok(Args {
        listen: listen.ok_or("--listen is required")?,
        model: model.ok_or("--model is required")?,
        requests: if requests.is_empty() {
            return Err("--request is required".into());
        } else {
            requests
        },
        max_tokens,
    })
}

#[tokio::main]
async fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(e) => {
            eprintln!("{e}\nusage: pipeline-orchestrator --listen ADDR --model NAME --request MS:PROMPT [--request MS:PROMPT ...] [--max-tokens N]");
            std::process::exit(2);
        }
    };
    nodea_pipeline::log::init("orchestrator");
    match run(args).await {
        Ok(()) => std::process::exit(0),
        Err(reason) => {
            emit("failed", json!({ "reason": reason }));
            std::process::exit(1);
        }
    }
}

/// What the gRPC service hands the driver.
enum Event {
    Connected(u64, mpsc::Sender<Result<OrchMsg, GrpcStatus>>),
    Msg(u64, NodeMsg),
    Closed(u64, Option<String>),
}

struct Service {
    events: mpsc::Sender<Event>,
    next_conn: AtomicU64,
}

#[tonic::async_trait]
impl Pipeline for Service {
    type ConnectStream = ReceiverStream<Result<OrchMsg, GrpcStatus>>;

    async fn connect(
        &self,
        request: Request<Streaming<NodeMsg>>,
    ) -> Result<Response<Self::ConnectStream>, GrpcStatus> {
        let conn = self.next_conn.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel(16);
        let events = self.events.clone();
        let _ = events.send(Event::Connected(conn, tx)).await;
        let mut inbound = request.into_inner();
        tokio::spawn(async move {
            loop {
                let event = match inbound.message().await {
                    Ok(Some(msg)) => Event::Msg(conn, msg),
                    Ok(None) => Event::Closed(conn, None),
                    Err(e) => Event::Closed(conn, Some(e.to_string())),
                };
                let closed = matches!(event, Event::Closed(..));
                if events.send(event).await.is_err() || closed {
                    break;
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(rx)))
    }
}

async fn run(args: Args) -> Result<(), String> {
    let model =
        test_models::get(&args.model).ok_or_else(|| format!("unknown model {:?}", args.model))?;

    let listener = tokio::net::TcpListener::bind(args.listen)
        .await
        .map_err(|e| format!("could not listen on {}: {e}", args.listen))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let (events_tx, events) = mpsc::channel(64);
    let service = Service {
        events: events_tx,
        next_conn: AtomicU64::new(0),
    };
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(PipelineServer::new(service))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );

    let mut orch = Orchestrator {
        events,
        links: HashMap::new(),
        nodes: Vec::new(),
        plan: Vec::new(),
        model_name: args.model.clone(),
        session: String::new(),
        latency: Duration::ZERO,
        tokens: Vec::new(),
        step: 0,
        requests_done: 0,
    };
    orch.transition("listening", json!({ "addr": addr.to_string() }));

    // 1. Two nodes, in connect order.
    while orch.nodes.len() < N_NODES {
        let (conn, msg) = orch.next().await?;
        match msg {
            node_msg::Msg::Hello(h) => {
                orch.nodes.push(Node {
                    conn,
                    id: h.node_id.clone(),
                    status: "connected",
                    total_mem_mb: h.total_mem_mb,
                    accelerator_mem_mb: h.accelerator_mem_mb,
                });
                orch.transition("node_connected", json!({ "node": h.node_id }));
            }
            other => return Err(format!("expected Hello, got {}", kind(&other))),
        }
    }

    // 2. The model's header, read here with a range request for the start of
    //    the file: no node downloads anything to plan.
    let started = Instant::now();
    let (header, header_bytes) = nodea_pipeline::remote::fetch_header(&model.url()).await?;
    let profile = plan::Profile::from_header(&header)?;
    emit(
        "model_info",
        json!({
            "arch": profile.arch, "n_layer": profile.n_layer, "n_embd": profile.n_embd,
            "n_vocab": profile.n_vocab, "file_bytes": header.file_len,
            "header_bytes": header_bytes, "ms": started.elapsed().as_millis() as u64,
        }),
    );

    // 3. Split the layers by each node's memory budget, in connect order.
    let budgets: Vec<u64> = orch
        .nodes
        .iter()
        .map(|n| plan::budget_bytes(n.total_mem_mb, n.accelerator_mem_mb))
        .collect();
    let stages = plan::plan(&profile, &budgets)?;
    for (node, stage) in orch.nodes.iter().zip(&stages) {
        orch.plan
            .push((node.conn, stage.layer_start, stage.layer_end));
    }
    const MIB: u64 = 1024 * 1024;
    orch.transition(
        "plan_created",
        json!({
            "per_node_mib": profile.node_cost() / MIB,
            "stages": stages.iter().zip(&budgets).map(|(s, b)| json!({
                "layers": [s.layer_start, s.layer_end],
                "estimated_mib": s.bytes / MIB, "budget_mib": b / MIB,
            })).collect::<Vec<_>>(),
        }),
    );

    // 4. Load both shards.
    for (i, &(conn, a, b)) in orch.plan.clone().iter().enumerate() {
        orch.send(
            conn,
            orch_msg::Msg::LoadShard(LoadShard {
                repo: model.repo.clone(),
                file: model.file.clone(),
                revision: model.revision.clone(),
                layer_start: a,
                layer_end: b,
                is_first: i == 0,
                is_last: i + 1 == N_NODES,
            }),
        )
        .await?;
        orch.node_mut(conn).status = "assigned";
    }
    while orch.nodes.iter().any(|n| n.status != "ready") {
        let (conn, msg) = orch.next().await?;
        let node_msg::Msg::ShardStatus(s) = msg else {
            return Err(format!("expected ShardStatus, got {}", kind(&msg)));
        };
        let status = Status::try_from(s.status).unwrap_or(Status::Unspecified);
        let id = orch.node_mut(conn).id.clone();
        match status {
            Status::Failed => return Err(format!("{id} could not load its shard: {}", s.error)),
            Status::Ready => {
                orch.node_mut(conn).status = "ready";
                orch.transition("shard_ready", json!({ "node": id }));
            }
            Status::Downloading if s.progress > 0.0 => {} // progress ticks
            other => {
                let label = other.as_str_name().to_lowercase();
                orch.node_mut(conn).status = match other {
                    Status::Downloading => "downloading",
                    Status::Loading => "loading",
                    _ => "assigned",
                };
                orch.transition("shard_status", json!({ "node": id, "status": label }));
            }
        }
    }

    // 5 and 6. For each prompt: prefill, then one token at a time.
    for (i, request) in args.requests.iter().enumerate() {
        let prompt = &request.prompt;
        orch.session = format!("s{}", i + 1);
        orch.step = 0;
        orch.latency = request.latency;
        orch.tokens.clear();
        let latency_ms = request.latency.as_secs_f64() * 1000.0;
        orch.transition(
            "request",
            json!({ "prompt": prompt, "latency_ms": latency_ms }),
        );
        let mut done = orch.generate(prompt, args.max_tokens).await?;
        done["latency_ms"] = latency_ms.into();
        orch.requests_done += 1;
        orch.transition("generation_done", done);
    }
    orch.transition("all_done", json!({ "requests": orch.requests_done }));

    // Close the streams, so the nodes see a clean end, and wait for them to
    // hang up before exiting.
    orch.links.clear();
    let mut open = N_NODES;
    let deadline = tokio::time::sleep(Duration::from_secs(5));
    tokio::pin!(deadline);
    while open > 0 {
        tokio::select! {
            event = orch.events.recv() => match event {
                Some(Event::Closed(..)) | None => open -= 1,
                Some(_) => {}
            },
            _ = &mut deadline => break,
        }
    }
    Ok(())
}

/// A message's type, for errors; never its payload.
fn kind(msg: &node_msg::Msg) -> &'static str {
    match msg {
        node_msg::Msg::Hello(_) => "Hello",
        node_msg::Msg::ShardStatus(_) => "ShardStatus",
        node_msg::Msg::ForwardResult(_) => "ForwardResult",
    }
}

struct Node {
    conn: u64,
    id: String,
    status: &'static str,
    total_mem_mb: u64,
    accelerator_mem_mb: u64,
}

struct Orchestrator {
    events: mpsc::Receiver<Event>,
    links: HashMap<u64, mpsc::Sender<Result<OrchMsg, GrpcStatus>>>,
    nodes: Vec<Node>,
    /// (conn, layer_start, layer_end), in pipeline order.
    plan: Vec<(u64, u32, u32)>,
    model_name: String,
    /// The current request's session.
    session: String,
    /// Simulated one-way latency to each node, paid by every `Forward` and
    /// `ForwardResult`.
    latency: Duration,
    tokens: Vec<i32>,
    step: u32,
    requests_done: usize,
}

impl Orchestrator {
    fn snapshot(&self) -> Value {
        let id = |conn: u64| {
            self.nodes
                .iter()
                .find(|n| n.conn == conn)
                .map_or("?", |n| n.id.as_str())
        };
        json!({
            "nodes": self.nodes.iter().map(|n| json!({
                "id": n.id, "status": n.status, "total_mem_mb": n.total_mem_mb,
                "accelerator_mem_mb": n.accelerator_mem_mb,
            })).collect::<Vec<_>>(),
            "plan": {
                "model": self.model_name,
                "stages": self.plan.iter().map(|&(c, a, b)| json!({
                    "node": id(c), "layers": [a, b],
                })).collect::<Vec<_>>(),
            },
            "session": { "id": self.session, "step": self.step, "tokens": self.tokens },
            "requests_done": self.requests_done,
        })
    }

    /// Log `event` with the full state, after a state change.
    fn transition(&self, event: &str, mut fields: Value) {
        fields["state"] = self.snapshot();
        emit(event, fields);
    }

    fn node_mut(&mut self, conn: u64) -> &mut Node {
        self.nodes
            .iter_mut()
            .find(|n| n.conn == conn)
            .expect("a message from a node that never said Hello")
    }

    fn name(&self, conn: u64) -> String {
        self.nodes
            .iter()
            .find(|n| n.conn == conn)
            .map_or_else(|| format!("conn-{conn}"), |n| n.id.clone())
    }

    /// The next message from any node. A node hanging up is an error.
    async fn next(&mut self) -> Result<(u64, node_msg::Msg), String> {
        loop {
            match self.events.recv().await {
                Some(Event::Connected(conn, tx)) => {
                    self.links.insert(conn, tx);
                }
                Some(Event::Msg(conn, msg)) => {
                    let mut fields = msg.summary();
                    fields["node"] = self.name(conn).into();
                    emit("msg_in", fields);
                    let Some(msg) = msg.msg else { continue };
                    return Ok((conn, msg));
                }
                Some(Event::Closed(conn, error)) => {
                    return Err(format!(
                        "{} disconnected{}",
                        self.name(conn),
                        error.map(|e| format!(": {e}")).unwrap_or_default()
                    ));
                }
                None => return Err("the gRPC server stopped".into()),
            }
        }
    }

    async fn next_from(&mut self, from: u64) -> Result<node_msg::Msg, String> {
        let (conn, msg) = self.next().await?;
        if conn != from {
            return Err(format!(
                "expected a message from {}, got {} from {}",
                self.name(from),
                kind(&msg),
                self.name(conn)
            ));
        }
        Ok(msg)
    }

    async fn send(&self, conn: u64, msg: orch_msg::Msg) -> Result<(), String> {
        let msg = OrchMsg { msg: Some(msg) };
        let mut fields = msg.summary();
        fields["node"] = self.name(conn).into();
        emit("msg_out", fields);
        self.links
            .get(&conn)
            .ok_or_else(|| format!("no stream to {}", self.name(conn)))?
            .send(Ok(msg))
            .await
            .map_err(|_| format!("{} hung up", self.name(conn)))
    }

    /// Generate `prompt` in the current session until an end-of-generation
    /// token or `max_tokens`, then end the session on every node. Returns the
    /// `generation_done` fields: the prompt, the response text and timings.
    async fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<Value, String> {
        let started = Instant::now();
        let mut input = forward::Input::PromptText(prompt.to_string());
        let mut pos = 0;
        let mut text = String::new();
        let mut prefill_ms = 0.0;
        let mut decode_ms = Vec::new();
        while self.tokens.len() < max_tokens {
            let step_started = Instant::now();
            let (token, n_tokens) = self.forward_step(input, pos).await?;
            let ms = step_started.elapsed().as_secs_f64() * 1000.0;
            pos += n_tokens as i32;
            self.tokens.push(token.id);
            text.push_str(&token.piece);
            if self.step == 1 {
                prefill_ms = ms;
                self.transition("prefill_done", json!({ "n_tokens": n_tokens, "ms": ms }));
            } else {
                decode_ms.push(ms);
            }
            self.transition(
                "token",
                json!({ "id": token.id, "piece": token.piece, "is_eog": token.is_eog, "ms": ms }),
            );
            if token.is_eog {
                break;
            }
            input = forward::Input::TokenId(token.id);
        }

        for &(conn, _, _) in &self.plan.clone() {
            self.send(
                conn,
                orch_msg::Msg::EndSession(EndSession {
                    session_id: self.session.clone(),
                }),
            )
            .await?;
        }
        let decode_avg = decode_ms.iter().sum::<f64>() / decode_ms.len().max(1) as f64;
        Ok(json!({
            "prompt": prompt, "text": text, "tokens": self.tokens,
            "ms": started.elapsed().as_millis() as u64,
            "prefill_ms": prefill_ms, "decode_ms_per_token": decode_avg,
        }))
    }

    /// The simulated time a `Forward` or `ForwardResult` spends on the wire.
    async fn delay(&self) {
        if !self.latency.is_zero() {
            tokio::time::sleep(self.latency).await;
        }
    }

    /// One pass through every stage; the last returns the next token.
    async fn forward_step(
        &mut self,
        input: forward::Input,
        pos_start: i32,
    ) -> Result<(nodea_pipeline::proto::Token, u32), String> {
        self.step += 1;
        let mut input = input;
        let mut n_tokens = 1;
        for (i, &(conn, _, _)) in self.plan.clone().iter().enumerate() {
            self.delay().await;
            self.send(
                conn,
                orch_msg::Msg::Forward(Forward {
                    session_id: self.session.clone(),
                    step: self.step,
                    pos_start,
                    input: Some(input),
                }),
            )
            .await?;
            let result = match self.next_from(conn).await? {
                node_msg::Msg::ForwardResult(r) => r,
                other => return Err(format!("expected ForwardResult, got {}", kind(&other))),
            };
            self.delay().await;
            let ForwardResult {
                step,
                output,
                error,
                ..
            } = result;
            if !error.is_empty() {
                return Err(format!("{} failed step {step}: {error}", self.name(conn)));
            }
            if step != self.step {
                return Err(format!("expected step {}, got {step}", self.step));
            }
            let last = i + 1 == self.plan.len();
            match output {
                Some(forward_result::Output::Hidden(Hidden { data, n_tokens: n })) if !last => {
                    n_tokens = n;
                    input = forward::Input::Hidden(Hidden { data, n_tokens: n });
                }
                Some(forward_result::Output::Token(token)) if last => return Ok((token, n_tokens)),
                other => {
                    let what = match other {
                        Some(forward_result::Output::Hidden(_)) => "a hidden state",
                        Some(forward_result::Output::Token(_)) => "a token",
                        None => "nothing",
                    };
                    return Err(format!("{} unexpectedly returned {what}", self.name(conn)));
                }
            }
        }
        Err("the plan has no stages".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_is_the_latency_then_the_prompt() {
        let r = parse_request("2.5:def f(n):").unwrap();
        assert_eq!(r.latency, Duration::from_micros(2500));
        assert_eq!(r.prompt, "def f(n):");
    }

    #[test]
    fn a_request_needs_a_valid_latency_and_a_prompt() {
        for bad in ["no latency", "x:prompt", "-1:prompt", "5:"] {
            assert!(parse_request(bad).is_err(), "{bad}");
        }
    }
}
