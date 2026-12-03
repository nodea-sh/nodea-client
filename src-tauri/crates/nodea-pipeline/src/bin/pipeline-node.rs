//! A pipeline node: dials the orchestrator, loads the layer range it is given
//! and runs forwards for it.
//!
//!   pipeline-node --orchestrator http://127.0.0.1:50051 --id node-a --models-dir DIR

use llama_cpp_4::model::LlamaModel;
use llama_cpp_4::token::LlamaToken;
use nodea_inference::download::{download_model_to, DownloadTimeouts};
use nodea_inference::test_models;
use nodea_pipeline::log::emit;
use nodea_pipeline::proto::{
    forward, forward_result, node_msg, orch_msg, shard_status::Status, DescribeModel, Forward,
    ForwardResult, Hello, Hidden, LoadShard, ModelInfo, NodeMsg, OrchMsg, ShardStatus, Token,
};
use nodea_pipeline::stage::{Output, Stage};
use nodea_pipeline::{gguf, load_model};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc as std_mpsc;
use std::time::Instant;
use tokio::runtime::Handle;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

struct Args {
    orchestrator: String,
    id: String,
    models_dir: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let mut orchestrator = None;
    let mut id = None;
    let mut models_dir = None;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--orchestrator" => orchestrator = Some(value),
            "--id" => id = Some(value),
            "--models-dir" => models_dir = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    Ok(Args {
        orchestrator: orchestrator.ok_or("--orchestrator is required")?,
        id: id.ok_or("--id is required")?,
        models_dir: models_dir.unwrap_or_else(test_models::models_dir),
    })
}

#[tokio::main]
async fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(e) => {
            eprintln!("{e}\nusage: pipeline-node --orchestrator URL --id ID [--models-dir DIR]");
            std::process::exit(2);
        }
    };
    nodea_pipeline::log::init(&args.id);
    if let Err(reason) = run(args).await {
        emit("failed", json!({ "reason": reason }));
        std::process::exit(1);
    }
}

/// Messages to the orchestrator, each logged on the way out.
#[derive(Clone)]
struct Outbox(mpsc::Sender<NodeMsg>);

impl Outbox {
    fn send(&self, msg: node_msg::Msg) {
        let msg = NodeMsg { msg: Some(msg) };
        emit("msg_out", msg.summary());
        // Only fails once the stream is gone, which the main loop reports.
        let _ = self.0.blocking_send(msg);
    }

    fn status(&self, status: Status, progress: f32, error: &str) {
        self.send(node_msg::Msg::ShardStatus(ShardStatus {
            status: status as i32,
            progress,
            error: error.to_string(),
        }));
    }
}

async fn run(args: Args) -> Result<(), String> {
    let (tx, rx) = mpsc::channel(16);
    let outbox = Outbox(tx);
    let hello = NodeMsg {
        msg: Some(node_msg::Msg::Hello(Hello {
            node_id: args.id.clone(),
            total_mem_mb: nodea_inference::memory::probe().total_memory_mb.into(),
        })),
    };
    emit("msg_out", hello.summary());
    outbox.0.send(hello).await.map_err(|e| e.to_string())?;

    let mut inbound = connect(&args.orchestrator, rx).await?;
    emit(
        "connected",
        json!({ "orchestrator": args.orchestrator, "state": NodeState::new(&args.id).snapshot() }),
    );

    // llama.cpp work is blocking and its context is tied to one thread, so
    // a worker thread owns the model and runs every message in order.
    let (work_tx, work_rx) = std_mpsc::channel();
    let handle = Handle::current();
    let worker = std::thread::spawn(move || Worker::new(args, outbox, handle).run(work_rx));

    loop {
        match inbound.message().await {
            Ok(Some(msg)) => {
                emit("msg_in", msg.summary());
                if work_tx.send(msg).is_err() {
                    break;
                }
            }
            Ok(None) => {
                emit("disconnected", json!({}));
                break;
            }
            Err(e) => return Err(format!("stream from the orchestrator failed: {e}")),
        }
    }
    drop(work_tx);
    worker
        .join()
        .map_err(|_| "the worker thread panicked".to_string())
}

/// `Pipeline/Connect` by hand: the generated client is not built, because
/// its `connect` constructor collides with the rpc's name.
async fn connect(
    url: &str,
    outbound: mpsc::Receiver<NodeMsg>,
) -> Result<tonic::Streaming<OrchMsg>, String> {
    let channel = tonic::transport::Endpoint::from_shared(url.to_string())
        .map_err(|e| e.to_string())?
        .connect()
        .await
        .map_err(|e| format!("could not connect to {url}: {e}"))?;
    let mut grpc = tonic::client::Grpc::new(channel);
    grpc.ready().await.map_err(|e| e.to_string())?;
    let path =
        tonic::codegen::http::uri::PathAndQuery::from_static("/nodea.pipeline.v1.Pipeline/Connect");
    let codec = tonic::codec::ProstCodec::<NodeMsg, OrchMsg>::default();
    let response = grpc
        .streaming(
            tonic::Request::new(ReceiverStream::new(outbound)),
            path,
            codec,
        )
        .await
        .map_err(|e| format!("Connect failed: {e}"))?;
    Ok(response.into_inner())
}

struct NodeState {
    id: String,
    phase: &'static str,
    model: Option<String>,
    layers: Option<(u32, u32)>,
    is_first: bool,
    is_last: bool,
    sessions: usize,
}

impl NodeState {
    fn new(id: &str) -> Self {
        Self {
            id: id.to_string(),
            phase: "connected",
            model: None,
            layers: None,
            is_first: false,
            is_last: false,
            sessions: 0,
        }
    }

    fn snapshot(&self) -> Value {
        json!({
            "id": self.id,
            "phase": self.phase,
            "model": self.model,
            "layers": self.layers,
            "is_first": self.is_first,
            "is_last": self.is_last,
            "sessions": self.sessions,
        })
    }
}

struct Worker {
    args: Args,
    out: Outbox,
    rt: Handle,
    state: NodeState,
}

impl Worker {
    fn new(args: Args, out: Outbox, rt: Handle) -> Self {
        let state = NodeState::new(&args.id);
        Self {
            args,
            out,
            rt,
            state,
        }
    }

    /// Log `event` with the full state, after a state change.
    fn transition(&mut self, phase: &'static str, event: &str, mut fields: Value) {
        self.state.phase = phase;
        fields["state"] = self.state.snapshot();
        emit(event, fields);
    }

    fn run(mut self, rx: std_mpsc::Receiver<OrchMsg>) {
        // Until a shard is loaded.
        let (model, is_first, is_last) = loop {
            let Ok(msg) = rx.recv() else { return };
            match msg.msg {
                Some(orch_msg::Msg::DescribeModel(d)) => self.describe(&d),
                Some(orch_msg::Msg::LoadShard(l)) => match self.load_shard(&l) {
                    Ok(model) => break (model, l.is_first, l.is_last),
                    Err(reason) => {
                        self.out.status(Status::Failed, 0.0, &reason);
                        self.transition("failed", "failed", json!({ "reason": reason }));
                    }
                },
                Some(orch_msg::Msg::Forward(f)) => {
                    self.reply_error(&f, "no shard is loaded".into());
                }
                Some(orch_msg::Msg::EndSession(_)) | None => {}
            }
        };

        // Serving: one stage, and so one KV cache, per session.
        let mut sessions: HashMap<String, Stage> = HashMap::new();
        for msg in rx {
            match msg.msg {
                Some(orch_msg::Msg::Forward(f)) => {
                    if !sessions.contains_key(&f.session_id) {
                        match Stage::new(&model, is_first, is_last) {
                            Ok(stage) => {
                                sessions.insert(f.session_id.clone(), stage);
                                self.state.sessions = sessions.len();
                                self.transition(
                                    "ready",
                                    "session_started",
                                    json!({ "session": f.session_id }),
                                );
                            }
                            Err(e) => {
                                self.reply_error(&f, e);
                                continue;
                            }
                        }
                    }
                    let stage = sessions.get_mut(&f.session_id).expect("inserted above");
                    match forward(stage, &f) {
                        Ok(output) => self.out.send(node_msg::Msg::ForwardResult(ForwardResult {
                            session_id: f.session_id,
                            step: f.step,
                            output: Some(output),
                            error: String::new(),
                        })),
                        Err(e) => self.reply_error(&f, e),
                    }
                }
                Some(orch_msg::Msg::EndSession(e)) => {
                    if sessions.remove(&e.session_id).is_some() {
                        self.state.sessions = sessions.len();
                        self.transition(
                            "ready",
                            "session_ended",
                            json!({ "session": e.session_id }),
                        );
                    }
                }
                Some(orch_msg::Msg::LoadShard(_)) => {
                    let reason = "a shard is already loaded; re-planning is not supported";
                    self.out.status(Status::Failed, 0.0, reason);
                    emit("error", json!({ "reason": reason }));
                }
                Some(orch_msg::Msg::DescribeModel(d)) => self.describe(&d),
                None => {}
            }
        }
    }

    fn reply_error(&self, f: &Forward, error: String) {
        emit(
            "error",
            json!({ "session": f.session_id, "step": f.step, "reason": error }),
        );
        self.out.send(node_msg::Msg::ForwardResult(ForwardResult {
            session_id: f.session_id.clone(),
            step: f.step,
            output: None,
            error,
        }));
    }

    fn describe(&mut self, d: &DescribeModel) {
        let info = self
            .ensure_downloaded(&d.repo, &d.file, &d.revision)
            .and_then(|path| gguf::read_header(&path).map_err(|e| e.to_string()));
        match info {
            Ok(header) => self.out.send(node_msg::Msg::ModelInfo(ModelInfo {
                n_layer: header.block_count().unwrap_or(0) as u32,
                n_embd: header.embedding_length().unwrap_or(0) as u32,
                arch: header.arch().unwrap_or("").to_string(),
            })),
            Err(reason) => {
                self.out.status(Status::Failed, 0.0, &reason);
                emit("error", json!({ "reason": reason }));
            }
        }
    }

    /// Download the full GGUF unless it is already there. A fresh download of
    /// one of the pinned test models is checked against its pinned sha256; a
    /// file already on disk is trusted, since hashing it again costs seconds
    /// on every load.
    fn ensure_downloaded(
        &mut self,
        repo: &str,
        file: &str,
        revision: &str,
    ) -> Result<PathBuf, String> {
        let url = format!("https://huggingface.co/{repo}/resolve/{revision}/{file}");
        let out = self.out.clone();
        let started = Instant::now();
        let cached = self.args.models_dir.join(file).exists();
        let path = self.rt.block_on(download_model_to(
            &self.args.models_dir,
            &url,
            file,
            DownloadTimeouts::default(),
            move |p| {
                emit(
                    "download_progress",
                    json!({ "percent": p.percentage, "status": p.status }),
                );
                let _ = out.0.try_send(NodeMsg {
                    msg: Some(node_msg::Msg::ShardStatus(ShardStatus {
                        status: Status::Downloading as i32,
                        progress: p.percentage / 100.0,
                        error: String::new(),
                    })),
                });
            },
        ))?;
        let pinned = test_models::manifest()
            .into_values()
            .find(|m| m.repo == repo && m.file == file && m.revision == revision);
        let verify = !cached && pinned.is_some();
        if let (true, Some(model)) = (verify, &pinned) {
            test_models::verify(&path, model)?;
        }
        emit(
            "download_done",
            json!({
                "path": path, "cached": cached, "verified": verify,
                "ms": started.elapsed().as_millis() as u64,
            }),
        );
        Ok(path)
    }

    fn load_shard(&mut self, l: &LoadShard) -> Result<LlamaModel, String> {
        self.state.model = Some(l.file.clone());
        self.state.layers = Some((l.layer_start, l.layer_end));
        self.state.is_first = l.is_first;
        self.state.is_last = l.is_last;

        self.out.status(Status::Downloading, 0.0, "");
        self.transition("downloading", "shard_downloading", json!({}));
        let full = self.ensure_downloaded(&l.repo, &l.file, &l.revision)?;

        self.out.status(Status::Slicing, 0.0, "");
        self.transition("slicing", "shard_slicing", json!({}));
        let started = Instant::now();
        let slice = slice_path(&full, l.layer_start, l.layer_end);
        let cached = slice.exists();
        if !cached {
            gguf::write_slice(&full, &slice, l.layer_start.into(), l.layer_end.into())
                .map_err(|e| format!("could not slice {}: {e}", full.display()))?;
        }
        let bytes = std::fs::metadata(&slice).map_or(0, |m| m.len());
        emit(
            "slice_done",
            json!({ "path": slice, "cached": cached, "bytes": bytes, "ms": started.elapsed().as_millis() as u64 }),
        );

        self.out.status(Status::Loading, 0.0, "");
        self.transition("loading", "shard_loading", json!({}));
        let started = Instant::now();
        let model = load_model(&slice)?;
        emit(
            "load_done",
            json!({
                "n_layer": model.n_layer(), "n_embd": model.n_embd(),
                "devices": nodea_pipeline::device_names(&model),
                "ms": started.elapsed().as_millis() as u64,
            }),
        );

        self.out.status(Status::Ready, 1.0, "");
        self.transition("ready", "shard_ready", json!({}));
        Ok(model)
    }
}

/// `<dir>/<stem>.L{a}-{b}.gguf`, next to the full file.
fn slice_path(full: &Path, a: u32, b: u32) -> PathBuf {
    let stem = full.file_stem().unwrap_or_default().to_string_lossy();
    full.with_file_name(format!("{stem}.L{a}-{b}.gguf"))
}

fn forward(stage: &mut Stage, f: &Forward) -> Result<forward_result::Output, String> {
    let started = Instant::now();
    let (output, n_in) = match &f.input {
        Some(forward::Input::PromptText(text)) => {
            let tokens = stage.tokenize(text)?;
            (stage.forward_tokens(&tokens, f.pos_start)?, tokens.len())
        }
        Some(forward::Input::TokenId(id)) => {
            (stage.forward_tokens(&[LlamaToken(*id)], f.pos_start)?, 1)
        }
        Some(forward::Input::Hidden(h)) => {
            let data = bytes_to_f32(&h.data)?;
            let n = h.n_tokens as usize;
            (stage.forward_hidden(&data, n, f.pos_start)?, n)
        }
        None => return Err("Forward carries no input".into()),
    };
    emit(
        "forward_done",
        json!({
            "session": f.session_id, "step": f.step, "pos_start": f.pos_start,
            "n_tokens": n_in, "ms": started.elapsed().as_secs_f64() * 1000.0,
        }),
    );
    Ok(match output {
        Output::Hidden { data, n_tokens } => forward_result::Output::Hidden(Hidden {
            data: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
            n_tokens: n_tokens as u32,
        }),
        Output::Token { id, piece, is_eog } => {
            forward_result::Output::Token(Token { id, piece, is_eog })
        }
    })
}

fn bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let (rows, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(format!("hidden state of {} bytes is not f32s", bytes.len()));
    }
    Ok(rows.iter().map(|c| f32::from_le_bytes(*c)).collect())
}
