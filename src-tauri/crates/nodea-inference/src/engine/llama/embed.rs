//! Embedding models: load one, and turn inputs into vectors.
//!
//! An embedding model needs no chat template and holds a different context
//! from a chat model's: it outputs embeddings, pools them as the GGUF says
//! (mean, CLS or last token), and takes a whole input in one micro-batch,
//! because a non-causal model sees every token of an input at once. Like a
//! chat model's, the context is allocated at load and lives on its own
//! thread, which runs requests one after another.

use super::{backend, take_last_error};
use crate::types::{EmbedError, Embeddings, ModelInfo, ModelKind};
use llama_cpp_4::context::params::{LlamaContextParams, LlamaPoolingType};
use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::fit::get_device_memory_data;
use llama_cpp_4::llama_batch::LlamaBatch;
use llama_cpp_4::model::params::LlamaModelParams;
use llama_cpp_4::model::{AddBos, LlamaModel, Special};
use std::num::NonZeroU32;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::mpsc;
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;

/// The longest input an embedding model takes, whatever it was trained on.
/// A context's compute buffers grow with its micro-batch, which here is the
/// whole context, so a decoder trained on 32k tokens would need gigabytes
/// for inputs nobody sends to an embedding model.
pub const MAX_EMBEDDING_CONTEXT: u32 = 8192;

/// How many inputs one batch packs, at most.
const MAX_SEQUENCES: u32 = 16;

/// The most tokens one decode takes, unless a single input is longer. A chat
/// model's prefill on the same device waits for the decode in flight, so a
/// small one keeps chat's first token quick next to an embedding load.
/// Measured with Qwen3-Embedding-0.6B beside a chat model on one GPU: chat's
/// first token at 60 ms rather than 360 ms with 16 inputs a decode, for 6%
/// of the embedding throughput.
const BATCH_TOKENS: usize = 256;

/// A loaded embedding model.
pub struct EmbeddingModel {
    // Declared first so it drops first: the context goes before the model.
    worker: Worker,
    inner: Arc<Inner>,
    /// Requests submitted and not yet answered.
    in_flight: Arc<std::sync::atomic::AtomicU32>,
}

/// Counts a request in flight until it drops.
struct InFlight(Arc<std::sync::atomic::AtomicU32>);

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

struct Inner {
    model: LlamaModel,
    /// Tokens per input, and per batch.
    n_ctx: u32,
    n_embd: u32,
    info: ModelInfo,
    memory_mb: Option<u32>,
    /// Set once the context exists: it reads the pooling from the GGUF.
    pooling: OnceLock<&'static str>,
}

impl EmbeddingModel {
    /// Whether a request is being embedded: the model embeds one at a time.
    pub fn busy(&self) -> bool {
        self.in_flight.load(std::sync::atomic::Ordering::Relaxed) > 0
    }

    pub async fn load(path: &Path, n_gpu_layers: u32) -> Result<EmbeddingModel, String> {
        if !path.exists() {
            return Err(format!("Model file not found: {:?}", path));
        }
        let path = path.to_path_buf();
        tokio::task::spawn_blocking(move || load_blocking(&path, n_gpu_layers))
            .await
            .map_err(|e| format!("Model load panicked: {e}"))?
    }

    pub fn info(&self) -> ModelInfo {
        ModelInfo {
            pooling: self.inner.pooling.get().map(|p| p.to_string()),
            ..self.inner.info.clone()
        }
    }

    /// The longest input, in tokens, this model embeds.
    pub fn max_input_tokens(&self) -> u32 {
        self.inner.n_ctx
    }

    /// The memory this load takes, weights and context, in MB, as llama.cpp
    /// projects it. None when it could not project.
    pub fn memory_mb(&self) -> Option<u32> {
        self.inner.memory_mb
    }

    /// One L2-normalised vector per input, in input order. With
    /// `dimensions`, each vector is cut to that length before it is
    /// normalised (for models trained to allow it; the caller checks which).
    /// An empty input, or one longer than `max_input_tokens`, fails the whole
    /// request with the index of that input: nothing is truncated.
    pub async fn embed(
        &self,
        inputs: Vec<String>,
        dimensions: Option<u32>,
    ) -> Result<Embeddings, EmbedError> {
        if inputs.is_empty() {
            return Err(EmbedError::invalid_input("No input to embed", None));
        }
        if let Some(index) = inputs.iter().position(|input| input.is_empty()) {
            return Err(EmbedError::invalid_input(
                format!("Input {index} is empty"),
                Some(index as u32),
            ));
        }
        if let Some(d) = dimensions {
            if d == 0 || d > self.inner.n_embd {
                return Err(EmbedError::invalid_input(
                    format!(
                        "dimensions must be between 1 and {}, not {d}",
                        self.inner.n_embd
                    ),
                    None,
                ));
            }
        }
        self.in_flight
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _in_flight = InFlight(self.in_flight.clone());
        let inner = self.inner.clone();
        let reply = self
            .worker
            .submit(move |ctx| run(&inner, ctx, &inputs, dimensions))
            .map_err(EmbedError::failed)?;
        reply
            .await
            .map_err(|_| EmbedError::failed("The embedding thread stopped"))?
    }
}

/// What the embedding model at `path` takes loaded with `n_gpu_layers`, in
/// MB, as llama.cpp projects it. Allocates nothing. None when it cannot
/// project, e.g. the file is not a GGUF.
pub fn estimate_embedding_memory_mb(path: &Path, n_gpu_layers: u32) -> Option<u32> {
    if !path.exists() {
        return None;
    }
    // Project at the context the load will use: the trained one, capped.
    // Small encoders train at 512, and a projection at the cap would count a
    // compute buffer many times what they allocate. A header-only load fills
    // in no hyperparameters, so the trained context comes from the metadata.
    let header = LlamaModel::load_from_file(
        backend(),
        path,
        &LlamaModelParams::default().with_vocab_only(true),
    )
    .ok()?;
    let n_ctx_train = header
        .meta_val_str("general.architecture", 128)
        .and_then(|arch| header.meta_val_str(&format!("{arch}.context_length"), 32))
        .ok()
        .and_then(|n| n.trim().parse().ok())
        .unwrap_or(0);
    project(path, n_gpu_layers, context_for(n_ctx_train))
}

/// What the GGUF at `path` is for, read from its header without loading
/// the weights: an embedding model names a pooling (`<arch>.pooling_type`,
/// not 0 = none); a chat model names none. The backend applies the same rule
/// when an admin adds the model.
pub fn model_kind(path: &Path) -> Result<ModelKind, String> {
    if !path.exists() {
        return Err(format!("Model file not found: {:?}", path));
    }
    let backend = backend();
    take_last_error();
    let params = LlamaModelParams::default().with_vocab_only(true);
    let model = LlamaModel::load_from_file(backend, path, &params).map_err(|e| {
        let reason = take_last_error();
        if reason.is_empty() {
            format!("Failed to read the model: {e}")
        } else {
            format!("Failed to read the model: {reason}")
        }
    })?;
    let arch = model
        .meta_val_str("general.architecture", 128)
        .map_err(|e| format!("Failed to read the model's architecture: {e}"))?;
    Ok(
        match model.meta_val_str(&format!("{arch}.pooling_type"), 32) {
            Ok(pooling) if !matches!(pooling.trim(), "" | "0") => ModelKind::Embedding,
            _ => ModelKind::Chat,
        },
    )
}

/// The context an embedding model is loaded with: its trained one, capped.
fn context_for(n_ctx_train: u32) -> u32 {
    match n_ctx_train {
        0 => MAX_EMBEDDING_CONTEXT,
        n => n.min(MAX_EMBEDDING_CONTEXT),
    }
}

fn project(path: &Path, n_gpu_layers: u32, n_ctx: u32) -> Option<u32> {
    // One projection at a time, chat ones included: each swaps the global
    // logger (see `context_fit::ESTIMATE`).
    let _one_at_a_time = super::context_fit::ESTIMATE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let report = get_device_memory_data(
        path,
        &LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers),
        &context_params(n_ctx),
        llama_cpp_sys_4::GGML_LOG_LEVEL_ERROR,
    )
    .map_err(|error| eprintln!("Could not project an embedding model's memory: {error}"))
    .ok()?;
    let bytes: u64 = report.entries.iter().map(|e| e.used() as u64).sum();
    // The projection leaves out what the process gains besides the buffers
    // (threads, vocabulary, scratch): measured on CPU, 20-40 MB more for the
    // small encoders and about 21% more for Qwen3-Embedding-0.6B.
    let mb = crate::memory::bytes_to_mb(bytes);
    Some(mb + mb / 4 + 48)
}

fn context_params(n_ctx: u32) -> LlamaContextParams {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()) as i32;
    LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(n_ctx))
        .with_n_batch(n_ctx)
        .with_n_ubatch(n_ctx)
        .with_n_seq_max(MAX_SEQUENCES)
        // One cache for every input of a batch, so each may use the whole
        // context rather than its share of it.
        .with_kv_unified(true)
        .with_embeddings(true)
        .with_pooling_type(LlamaPoolingType::Unspecified)
        .with_n_threads(threads)
        .with_n_threads_batch(threads)
}

fn load_blocking(path: &Path, n_gpu_layers: u32) -> Result<EmbeddingModel, String> {
    eprintln!("Loading GGUF embedding model from: {:?}", path);
    let backend = backend();
    take_last_error();
    let params = LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers);
    let model = LlamaModel::load_from_file(backend, path, &params).map_err(|e| {
        let reason = take_last_error();
        if reason.is_empty() {
            format!("Failed to load model: {e}")
        } else {
            format!("Failed to load model: {reason}")
        }
    })?;
    let n_ctx_train = model.n_ctx_train();
    let n_ctx = context_for(n_ctx_train);
    let n_embd = u32::try_from(model.n_embd_out()).unwrap_or(0);
    if n_embd == 0 {
        return Err("Failed to load model: it reports no embedding size".to_string());
    }
    let memory_mb = project(path, n_gpu_layers, n_ctx);
    let inner = Arc::new(Inner {
        info: ModelInfo {
            engine: "llama.cpp",
            architecture: model.meta_val_str("general.architecture", 128).ok(),
            n_ctx: Some(n_ctx),
            n_vocab: Some(model.n_vocab() as u32),
            kind: ModelKind::Embedding,
            n_ctx_train: Some(n_ctx_train).filter(|&n| n > 0),
            n_embd_out: Some(n_embd),
            ..ModelInfo::default()
        },
        model,
        n_ctx,
        n_embd,
        memory_mb,
        pooling: OnceLock::new(),
    });
    let (worker, pooling) = Worker::start(inner.clone())?;
    let _ = inner.pooling.set(pooling_name(pooling));
    let model = EmbeddingModel {
        worker,
        inner,
        in_flight: Arc::default(),
    };
    eprintln!("Embedding model loaded: {:?}", model.info());
    Ok(model)
}

fn pooling_name(pooling: LlamaPoolingType) -> &'static str {
    match pooling {
        LlamaPoolingType::Mean => "mean",
        LlamaPoolingType::Cls => "cls",
        LlamaPoolingType::Last => "last",
        LlamaPoolingType::Rank => "rank",
        LlamaPoolingType::None | LlamaPoolingType::Unspecified => "none",
    }
}

/// Embed `inputs` on `ctx`: tokenize, refuse the overlong, pack as many
/// inputs per batch as fit, read each one's pooled vector.
fn run(
    inner: &Inner,
    ctx: &mut LlamaContext<'_>,
    inputs: &[String],
    dimensions: Option<u32>,
) -> Result<Embeddings, EmbedError> {
    let mut tokenized = Vec::with_capacity(inputs.len());
    for (index, input) in inputs.iter().enumerate() {
        // With the model's own special tokens (BOS/CLS, EOS/SEP), as the
        // model was trained.
        let tokens = inner
            .model
            .str_to_token_with_special(input, AddBos::Always, Special::Tokenize)
            .map_err(|e| {
                EmbedError::invalid_input(
                    format!("Input {index} could not be tokenized: {e}"),
                    Some(index as u32),
                )
            })?;
        if tokens.is_empty() {
            return Err(EmbedError::invalid_input(
                format!("Input {index} is empty"),
                Some(index as u32),
            ));
        }
        if tokens.len() > inner.n_ctx as usize {
            return Err(EmbedError {
                code: "input_too_long",
                message: format!(
                    "Input {index} is {} tokens; this model takes at most {}",
                    tokens.len(),
                    inner.n_ctx
                ),
                index: Some(index as u32),
            });
        }
        tokenized.push(tokens);
    }
    let prompt_tokens = tokenized.iter().map(Vec::len).sum::<usize>() as u32;

    let pooling = ctx.pooling_type();
    let encoder_only = inner.model.has_encoder() && !inner.model.has_decoder();
    let mut batch = LlamaBatch::new(inner.n_ctx as usize, 1);
    let mut vectors = Vec::with_capacity(inputs.len());
    let mut pending: Vec<usize> = Vec::new();
    let mut flush = |batch: &mut LlamaBatch,
                     pending: &mut Vec<usize>,
                     vectors: &mut Vec<Vec<f32>>|
     -> Result<(), EmbedError> {
        if pending.is_empty() {
            return Ok(());
        }
        ctx.clear_kv_cache();
        let result = if encoder_only {
            ctx.encode(batch).map_err(|e| e.to_string())
        } else {
            ctx.decode(batch).map_err(|e| e.to_string())
        };
        result.map_err(|e| EmbedError::failed(format!("The model could not embed: {e}")))?;
        let mut last = -1i32;
        for (seq, &len) in pending.iter().enumerate() {
            last += len as i32;
            let raw = match pooling {
                LlamaPoolingType::None | LlamaPoolingType::Unspecified => ctx.embeddings_ith(last),
                _ => ctx.embeddings_seq_ith(seq as i32),
            }
            .map_err(|e| EmbedError::failed(format!("No embedding for an input: {e}")))?;
            vectors.push(finish(raw, dimensions));
        }
        batch.clear();
        pending.clear();
        Ok(())
    };
    for tokens in &tokenized {
        let used: usize = pending.iter().sum();
        if used + tokens.len() > (inner.n_ctx as usize).min(BATCH_TOKENS)
            || pending.len() == MAX_SEQUENCES as usize
        {
            flush(&mut batch, &mut pending, &mut vectors)?;
        }
        batch
            .add_sequence(tokens, pending.len() as i32, false)
            .map_err(|e| EmbedError::failed(format!("Could not batch an input: {e}")))?;
        pending.push(tokens.len());
    }
    flush(&mut batch, &mut pending, &mut vectors)?;
    ctx.clear_kv_cache();
    Ok(Embeddings {
        vectors,
        prompt_tokens,
    })
}

/// Cut to `dimensions`, then scale to length 1. A zero vector stays zero.
fn finish(raw: &[f32], dimensions: Option<u32>) -> Vec<f32> {
    let n = dimensions.map_or(raw.len(), |d| (d as usize).min(raw.len()));
    let mut vector = raw[..n].to_vec();
    let norm = vector
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    if norm > 0.0 {
        for v in &mut vector {
            *v = (f64::from(*v) / norm) as f32;
        }
    }
    vector
}

type Job = Box<dyn for<'m> FnOnce(&mut LlamaContext<'m>) + Send>;

/// The thread that owns the model's one embeddings context.
struct Worker {
    jobs: Option<mpsc::Sender<Job>>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    /// Start the thread and allocate the context on it; returns the pooling
    /// the context runs with. Fails, with nothing left running, when the
    /// context cannot be allocated.
    fn start(inner: Arc<Inner>) -> Result<(Self, LlamaPoolingType), String> {
        let (jobs, queue) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<LlamaPoolingType, String>>();
        let thread = std::thread::Builder::new()
            .name("nodea-embedder".to_string())
            .spawn(move || {
                let mut ctx = match inner
                    .model
                    .new_context(backend(), context_params(inner.n_ctx))
                {
                    Ok(ctx) => {
                        let _ = ready_tx.send(Ok(ctx.pooling_type()));
                        ctx
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(format!(
                            "Failed to load model: could not create its context: {error}"
                        )));
                        return;
                    }
                };
                for job in queue {
                    // A panicking request must not take the model down: its
                    // caller sees the dropped reply.
                    let _ = catch_unwind(AssertUnwindSafe(|| job(&mut ctx)));
                }
                // `ctx` drops here, before this thread's reference to the
                // model it borrows.
            })
            .map_err(|e| format!("Could not start the embedding thread: {e}"))?;
        match ready_rx.recv() {
            Ok(Ok(pooling)) => Ok((
                Self {
                    jobs: Some(jobs),
                    thread: Some(thread),
                },
                pooling,
            )),
            Ok(Err(error)) => {
                let _ = thread.join();
                Err(error)
            }
            Err(_) => {
                let _ = thread.join();
                Err("The embedding thread stopped while allocating the context".to_string())
            }
        }
    }

    fn submit<R, F>(&self, job: F) -> Result<tokio::sync::oneshot::Receiver<R>, String>
    where
        R: Send + 'static,
        F: for<'m> FnOnce(&mut LlamaContext<'m>) -> R + Send + 'static,
    {
        let (reply, result) = tokio::sync::oneshot::channel();
        let job: Job = Box::new(move |ctx: &mut LlamaContext<'_>| {
            let _ = reply.send(job(ctx));
        });
        self.jobs
            .as_ref()
            .ok_or("The embedding thread has stopped")?
            .send(job)
            .map_err(|_| "The embedding thread has stopped".to_string())?;
        Ok(result)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::finish;

    #[test]
    fn a_vector_is_scaled_to_length_one() {
        let v = finish(&[3.0, 4.0], None);
        assert_eq!(v, vec![0.6, 0.8]);
    }

    #[test]
    fn dimensions_cut_before_normalising() {
        let v = finish(&[3.0, 0.0, 4.0], Some(1));
        assert_eq!(v, vec![1.0]);
    }

    #[test]
    fn a_zero_vector_stays_zero() {
        assert_eq!(finish(&[0.0, 0.0], None), vec![0.0, 0.0]);
    }
}
