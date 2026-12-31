//! The node's resident models. All inference lives in `nodea_inference`; this
//! owns which models are loaded, from where, and the cache directory.
//!
//! A node holds a set of residents keyed by `model_key` (design ADR-001): any
//! number of whole models within the memory budget, or one pool part on its
//! own (D2). Each resident has its own lock, held for one generation at a
//! time (D3), so different models generate in parallel. The node-wide lock
//! (`SharedModelManager`) is held only to change the set or to clone a
//! resident's `Arc`, never for a whole request. Lock order: node lock, then
//! resident lock, never the reverse.
//!
//! When a whole model does not fit next to the residents, the residents'
//! contexts shrink, largest first and only as much as it needs, never below
//! the floor; the weights stay loaded. When a model leaves, the ones that
//! shrank grow back towards the context they loaded with.
//!
//! An embedding model is one more whole resident, of kind `Embedding`. It
//! serves `embed`, never a chat completion, and its context never shrinks:
//! it has no conversation cache to give back.

use nodea_inference::slice::{LayerRange, ModelSlice};
use nodea_inference::{EmbedError, EmbeddingModel, Embeddings, Model, ModelKind};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Mutex, RwLock};
use tokio_util::sync::CancellationToken;

pub use nodea_inference::download::whole::WholeError;
pub use nodea_inference::download::{
    download_model_to, is_safe_segment, DownloadProgress, DownloadTimeouts,
};
pub use nodea_inference::{
    describe_prompt, ChatTurn, ContextSize, GenerationError, GenerationOptions, GenerationOutcome,
    GenerationUsage, KvCacheType, LoadOptions, TokenUpdate, DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEMPERATURE, MIN_CONTEXT, POOL_CONTEXT,
};

/// The error a load that does not fit next to the residents fails with
/// (R2.3); the backend reads it in `ModelLoadStatus.error`.
pub const INSUFFICIENT_MEMORY: &str = "insufficient_memory";
/// The error code of a model download refused because it would leave less
/// than 10 GB of free disk space (`ModelLoadStatus.error_code`).
pub const INSUFFICIENT_DISK: &str = "insufficient_disk";

/// What a resident holds: a whole model, or one pool member's layer range.
pub enum Loaded {
    Whole(Model),
    Part(Arc<ModelSlice>),
    Embedding(EmbeddingModel),
}

/// One loaded model and its own lock. A generation holds the lock for its
/// whole run; nothing else waits on it but another generation on the same
/// model.
pub struct Resident {
    key: String,
    path: PathBuf,
    /// The layer range of a pool part; None for a whole model.
    range: Option<LayerRange>,
    kind: ModelKind,
    /// The context a whole model runs with now, or a pool part's (which
    /// never changes). A shrink to make room for another model lowers a whole
    /// model's.
    n_ctx: AtomicU32,
    /// The context a pool part's placement asked for (None: none, the fixed
    /// default); None for a whole model. What a restore loads it with again.
    requested_n_ctx: Option<u32>,
    /// The context a whole model loaded with: it never grows past it.
    loaded_n_ctx: u32,
    /// The memory a whole model takes at its context, as llama.cpp projects
    /// it, or a pool part's, measured once its context was allocated.
    memory_mb: AtomicU32,
    /// A pool part's slice, for a stage to run on without the lock.
    slice: Option<Arc<ModelSlice>>,
    /// Load order: the most recently loaded resident has the largest.
    seq: u64,
    /// How the KV cache stores keys and values ("q8_0" or "f16"); None for
    /// an embedding model.
    kv_cache: Option<&'static str>,
    /// Requests a whole chat model runs at once (0 for the others); a
    /// resize changes it with the context.
    lanes: AtomicU32,
    /// Generations share it, up to the model's lanes; a resize or unload
    /// takes it alone, after the running ones and before any new one.
    loaded: RwLock<Loaded>,
}

impl Resident {
    pub fn key(&self) -> &str {
        &self.key
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn range(&self) -> Option<LayerRange> {
        self.range
    }

    pub fn kv_cache(&self) -> Option<&'static str> {
        self.kv_cache
    }

    pub fn lanes(&self) -> Option<u32> {
        Some(self.lanes.load(Ordering::Relaxed)).filter(|&n| n > 0)
    }

    pub fn n_ctx(&self) -> Option<u32> {
        Some(self.n_ctx.load(Ordering::Relaxed)).filter(|&n| n > 0)
    }

    /// The context a pool part's placement asked for; None for a whole model
    /// or a placement that asked for none.
    pub fn requested_n_ctx(&self) -> Option<u32> {
        self.requested_n_ctx
    }

    pub fn memory_mb(&self) -> Option<u32> {
        Some(self.memory_mb.load(Ordering::Relaxed)).filter(|&mb| mb > 0)
    }

    /// Whether the context is smaller than the one the model loaded with.
    pub fn shrunk(&self) -> bool {
        self.n_ctx().is_some_and(|n| n < self.loaded_n_ctx)
    }

    /// Resize a whole model's context to the largest that fits `budget_mb`,
    /// between its floor and the context it loaded with. Waits for the
    /// generation in progress, up to `wait` when given; the ones queued after
    /// it wait for the resize. Returns the context it runs with afterwards.
    pub async fn resize(&self, budget_mb: u32, wait: Option<Duration>) -> Result<u32, String> {
        let loaded = match wait {
            Some(wait) => tokio::time::timeout(wait, self.loaded.write())
                .await
                .map_err(|_| format!("{} stayed busy; its context was not resized", self.key))?,
            None => self.loaded.write().await,
        };
        let Loaded::Whole(model) = &*loaded else {
            return Err("Only a whole chat model's context is resized".to_string());
        };
        let resized = model.resize_context(budget_mb).await;
        // Even a failed resize may have changed the size (it falls back to
        // the old one when it can): report what the model holds.
        self.n_ctx.store(model.n_ctx(), Ordering::Relaxed);
        self.lanes.store(model.lanes(), Ordering::Relaxed);
        if let Some(mb) = model.memory_mb() {
            self.memory_mb.store(mb, Ordering::Relaxed);
        }
        resized
    }

    pub fn is_part(&self) -> bool {
        self.range.is_some()
    }

    pub fn kind(&self) -> ModelKind {
        self.kind
    }

    /// A whole chat model: what a chat completion, a shrink or a request
    /// that names no model can use.
    fn is_chat(&self) -> bool {
        !self.is_part() && self.kind == ModelKind::Chat
    }

    /// Embed `inputs` with this model. The model embeds one request at a
    /// time: a second waits for it.
    pub async fn embed(
        &self,
        inputs: Vec<String>,
        dimensions: Option<u32>,
    ) -> Result<Embeddings, EmbedError> {
        let loaded = self.loaded.read().await;
        match &*loaded {
            Loaded::Embedding(model) => model.embed(inputs, dimensions).await,
            Loaded::Whole(_) | Loaded::Part(_) => Err(EmbedError {
                code: "wrong_model_kind",
                message: format!("{} is not an embedding model", self.key),
                index: None,
            }),
        }
    }

    /// Whether a request now would wait: every lane of a whole model is
    /// running (or others wait already), an embedding is running, or the
    /// model is being resized.
    pub fn busy(&self) -> bool {
        match self.loaded.try_read() {
            Ok(loaded) => match &*loaded {
                Loaded::Whole(model) => model.busy(),
                Loaded::Embedding(model) => model.busy(),
                Loaded::Part(_) => false,
            },
            Err(_) => true,
        }
    }

    /// Generate a response with this model, streaming each update to
    /// `callback`. A whole model runs up to its lanes of requests at once;
    /// more wait for a lane, briefly, then are refused as `overloaded`.
    pub async fn generate_streaming<F>(
        &self,
        turns: &[ChatTurn],
        options: &GenerationOptions,
        cancel: &CancellationToken,
        callback: F,
    ) -> Result<GenerationOutcome, GenerationError>
    where
        F: FnMut(TokenUpdate) -> Result<(), String> + Send,
    {
        let loaded = self.loaded.read().await;
        match &*loaded {
            Loaded::Whole(model) => {
                model
                    .generate_streaming(turns, options, cancel, callback)
                    .await
            }
            Loaded::Part(_) => {
                Err("This node holds part of a pooled model, not a whole one".into())
            }
            Loaded::Embedding(_) => Err(GenerationError::invalid_request(format!(
                "{} is an embedding model",
                self.key
            ))),
        }
    }
}

/// A load checked against the residents, ready to build without the node
/// lock (reload.rs builds it that way, so the other residents keep serving).
pub struct LoadPlan {
    key: String,
    path: PathBuf,
    kind: PlanKind,
}

enum PlanKind {
    Whole {
        options: LoadOptions,
        /// Set when other models are resident: the new one must fit in what
        /// they leave of the budget, at its smallest context (R2.3), after
        /// shrinking their contexts if need be.
        must_fit_mb: Option<u32>,
        /// The other whole models, whose contexts may shrink to make room.
        others: Vec<Arc<Resident>>,
    },
    Part(LayerRange, Option<u32>),
}

/// A model built from a `LoadPlan`, not yet in the set.
pub struct Built {
    key: String,
    path: PathBuf,
    range: Option<LayerRange>,
    requested_n_ctx: Option<u32>,
    kind: ModelKind,
    loaded: Loaded,
    memory_mb: Option<u32>,
}

impl LoadPlan {
    /// Build the model. Takes no lock: the residents keep serving.
    pub async fn build(self) -> Result<Built, String> {
        let kind = match &self.kind {
            PlanKind::Whole { .. } => {
                let path = self.path.clone();
                tokio::task::spawn_blocking(move || nodea_inference::model_kind(&path))
                    .await
                    .map_err(|e| format!("Reading the model's header panicked: {e}"))??
            }
            PlanKind::Part(..) => ModelKind::Chat,
        };
        let mut requested_n_ctx = None;
        let (loaded, range, memory_mb) = match self.kind {
            PlanKind::Whole {
                options,
                must_fit_mb,
                others,
            } if kind == ModelKind::Embedding => {
                let mut shrunk = Vec::new();
                let path = self.path.clone();
                let n_gpu_layers = options.n_gpu_layers;
                let estimate = tokio::task::spawn_blocking(move || {
                    nodea_inference::estimate_embedding_memory_mb(&path, n_gpu_layers)
                })
                .await
                .map_err(|e| format!("The memory estimate panicked: {e}"))?;
                if let (Some(available), Some(needed)) = (must_fit_mb, estimate) {
                    if needed > available {
                        let freed;
                        (freed, shrunk) = make_room(&others, needed - available).await;
                        if available + freed < needed {
                            grow_back(&shrunk).await;
                            return Err(INSUFFICIENT_MEMORY.to_string());
                        }
                    }
                }
                let model = match EmbeddingModel::load(&self.path, n_gpu_layers).await {
                    Ok(model) => model,
                    Err(error) => {
                        grow_back(&shrunk).await;
                        return Err(error);
                    }
                };
                let memory_mb = model.memory_mb().or(estimate);
                (Loaded::Embedding(model), None, memory_mb)
            }
            PlanKind::Whole {
                mut options,
                must_fit_mb,
                others,
            } => {
                let mut estimate = None;
                let mut shrunk = Vec::new();
                if let Some(available) = must_fit_mb {
                    let path = self.path.clone();
                    estimate = tokio::task::spawn_blocking(move || {
                        nodea_inference::estimate_memory_mb(&path, options)
                    })
                    .await
                    .map_err(|e| format!("The memory estimate panicked: {e}"))?;
                    // A file that cannot be estimated fails in the load below.
                    if let Some(needed) = estimate.filter(|&mb| mb > available) {
                        eprintln!(
                            "{:?} needs {needed} MB, {available} MB left next to the residents",
                            self.path,
                        );
                        let freed;
                        (freed, shrunk) = make_room(&others, needed - available).await;
                        if available + freed < needed {
                            grow_back(&shrunk).await;
                            return Err(INSUFFICIENT_MEMORY.to_string());
                        }
                        // What the shrink freed is the new model's.
                        options.n_ctx = ContextSize::Fit {
                            min: options.n_ctx.floor(),
                            budget_mb: Some(available + freed),
                        };
                    }
                }
                let path = self.path.clone();
                let loaded = with_kv_fallback(options, |options| {
                    let path = path.clone();
                    async move { Model::load(&path, options).await }
                })
                .await;
                let model = match loaded {
                    Ok(model) => model,
                    Err(error) => {
                        grow_back(&shrunk).await;
                        return Err(error);
                    }
                };
                let memory_mb = model.memory_mb().or(estimate);
                (Loaded::Whole(model), None, memory_mb)
            }
            PlanKind::Part(range, n_ctx) => {
                // The context the backend planned for the pool, clamped to
                // the trained context by the slice; the old fixed size from
                // a backend that plans none.
                // Pool parts keep an F16 cache: the backend plans their
                // memory with it.
                let options = LoadOptions {
                    n_ctx: ContextSize::Fixed(n_ctx.unwrap_or(POOL_CONTEXT)),
                    kv_cache: KvCacheType::F16,
                    ..LoadOptions::default()
                };
                let slice = ModelSlice::load(&self.path, range, options)
                    .await
                    .map_err(|e| e.to_string())?;
                requested_n_ctx = n_ctx;
                let memory_mb = slice.memory_mb();
                (Loaded::Part(Arc::new(slice)), Some(range), memory_mb)
            }
        };
        Ok(Built {
            key: self.key,
            path: self.path,
            range,
            requested_n_ctx,
            kind,
            loaded,
            memory_mb,
        })
    }
}

/// How long a shrink waits for the generation in progress on a model before
/// giving up on that model, as a drain does.
const SHRINK_WAIT: Duration = Duration::from_secs(60);

/// Shrink the contexts of `others`, largest first, until `needed_mb` is free
/// or none can shrink further. Returns what was freed, in MB, and each model
/// that shrank with the memory it took before.
async fn make_room(others: &[Arc<Resident>], needed_mb: u32) -> (u32, Vec<(Arc<Resident>, u32)>) {
    let mut order: Vec<_> = others.iter().filter(|r| r.is_chat()).cloned().collect();
    order.sort_by_key(|r| std::cmp::Reverse(r.n_ctx().unwrap_or(0)));
    let mut freed = 0u32;
    let mut shrunk = Vec::new();
    for resident in order {
        if freed >= needed_mb {
            break;
        }
        let Some(before) = resident.memory_mb() else {
            continue;
        };
        let budget = before.saturating_sub(needed_mb - freed);
        let from = resident.n_ctx().unwrap_or(0);
        if let Err(error) = resident.resize(budget, Some(SHRINK_WAIT)).await {
            eprintln!("Could not shrink {}: {error}", resident.key());
        }
        let after = resident.memory_mb().unwrap_or(before);
        if after < before {
            println!(
                "Shrank {}'s context from {from} to {} tokens to make room ({} MB freed)",
                resident.key(),
                resident.n_ctx().unwrap_or(0),
                before - after
            );
            freed += before - after;
            shrunk.push((resident, before));
        }
    }
    (freed, shrunk)
}

/// Undo `make_room`: give each model back the memory it took before.
async fn grow_back(shrunk: &[(Arc<Resident>, u32)]) {
    for (resident, before) in shrunk {
        if let Err(error) = resident.resize(*before, None).await {
            eprintln!("Could not grow {} back: {error}", resident.key());
        }
    }
}

/// After a model leaves: grow each shrunk model back into the memory the
/// others leave, oldest first, up to the context it loaded with. A model
/// still busy after `wait` keeps its size.
pub async fn regrow(manager: &Mutex<ModelManager>, wait: Duration) {
    let shrunk: Vec<Arc<Resident>> = manager
        .lock()
        .await
        .residents()
        .into_iter()
        .filter(|r| r.shrunk())
        .collect();
    for resident in shrunk {
        let room = {
            let manager = manager.lock().await;
            manager
                .budget()
                .saturating_sub(manager.used_by_others_mb(resident.key()))
        };
        if resident.memory_mb().is_some_and(|mb| mb >= room) {
            continue;
        }
        let from = resident.n_ctx().unwrap_or(0);
        match resident.resize(room, Some(wait)).await {
            Ok(to) if to > from => println!(
                "Grew {}'s context back from {from} to {to} tokens",
                resident.key()
            ),
            Ok(_) => {}
            Err(error) => eprintln!("Could not grow {} back: {error}", resident.key()),
        }
    }
}

pub struct ModelManager {
    residents: HashMap<String, Arc<Resident>>,
    /// The Hugging Face repo each key was loaded from, for
    /// `DeviceIdentity.loaded_models`; set by whoever knows it.
    model_refs: HashMap<String, String>,
    next_seq: u64,
    cache_dir: PathBuf,
    /// The memory all residents' weights, KV caches and compute buffers may
    /// take, in MB. None: the share the backend plans with, probed at load.
    budget_mb: Option<u32>,
}

impl ModelManager {
    pub fn new(cache_dir: PathBuf) -> Self {
        // Create cache directory if it doesn't exist
        std::fs::create_dir_all(&cache_dir).ok();

        Self {
            residents: HashMap::new(),
            model_refs: HashMap::new(),
            next_seq: 0,
            cache_dir,
            budget_mb: None,
        }
    }

    /// Size contexts for this much memory instead of the probed budget: for a
    /// node told to report less memory than the machine has.
    pub fn set_budget_mb(&mut self, budget_mb: u32) {
        self.budget_mb = Some(budget_mb);
    }

    fn budget(&self) -> u32 {
        self.budget_mb
            .unwrap_or_else(|| crate::memory::budget_mb(&crate::memory::probe()))
    }

    /// The memory the residents other than `key` take, in MB.
    fn used_by_others_mb(&self, key: &str) -> u32 {
        self.residents
            .values()
            .filter(|r| r.key != key)
            .map(|r| r.memory_mb().unwrap_or(0))
            .fold(0u32, u32::saturating_add)
    }

    /// Check a load against the residents and free what it replaces:
    ///
    /// - a resident under the same `key` is unloaded (it is being replaced);
    /// - a pool part unloads every other resident first (R2.1, D2);
    /// - a whole model is refused while a pool part is resident (R2.1);
    /// - a whole model's context is fitted to the budget the other residents
    ///   leave (R2.5), and next to other residents it must fit at its
    ///   smallest context, once their contexts have shrunk as far as it
    ///   needs, or the build fails with `insufficient_memory` and they grow
    ///   back (R2.3). Alone, it loads as it always has.
    pub fn prepare_load(
        &mut self,
        key: &str,
        target: crate::reload::LoadTarget,
    ) -> Result<LoadPlan, String> {
        use crate::reload::LoadTarget;
        match target {
            LoadTarget::Whole(path) => {
                if self.residents.values().any(|r| r.is_part() && r.key != key) {
                    return Err(
                        "This node holds part of a pooled model; it cannot load another model next to it"
                            .to_string(),
                    );
                }
                self.unload_model(key);
                let budget = self.budget();
                let used = self.used_by_others_mb(key);
                let must_fit_mb = (!self.residents.is_empty()).then(|| budget.saturating_sub(used));
                let others = self.residents.values().cloned().collect();
                let options = LoadOptions {
                    n_ctx: ContextSize::Fit {
                        min: MIN_CONTEXT,
                        budget_mb: Some(budget.saturating_sub(used)),
                    },
                    kv_cache: WHOLE_MODEL_KV,
                    ..LoadOptions::default()
                };
                Ok(LoadPlan {
                    key: key.to_string(),
                    path,
                    kind: PlanKind::Whole {
                        options,
                        must_fit_mb,
                        others,
                    },
                })
            }
            LoadTarget::Part { path, range, n_ctx } => {
                self.unload_all();
                Ok(LoadPlan {
                    key: key.to_string(),
                    path,
                    kind: PlanKind::Part(range, n_ctx),
                })
            }
        }
    }

    /// Put a built model into the set.
    pub fn insert(&mut self, built: Built) {
        let n_ctx = match &built.loaded {
            Loaded::Whole(model) => model.info().n_ctx,
            Loaded::Embedding(model) => Some(model.max_input_tokens()),
            Loaded::Part(slice) => Some(slice.n_ctx()),
        };
        let slice = match &built.loaded {
            Loaded::Part(slice) => Some(slice.clone()),
            Loaded::Whole(_) | Loaded::Embedding(_) => None,
        };
        let kv_cache = match &built.loaded {
            Loaded::Whole(model) => model.info().kv_cache,
            Loaded::Part(_) => Some(KvCacheType::F16.as_str()),
            Loaded::Embedding(_) => None,
        };
        let lanes = match &built.loaded {
            Loaded::Whole(model) => model.lanes(),
            Loaded::Part(_) | Loaded::Embedding(_) => 0,
        };
        self.next_seq += 1;
        let resident = Resident {
            key: built.key.clone(),
            path: built.path,
            range: built.range,
            requested_n_ctx: built.requested_n_ctx,
            kind: built.kind,
            n_ctx: AtomicU32::new(n_ctx.unwrap_or(0)),
            loaded_n_ctx: n_ctx.unwrap_or(0),
            memory_mb: AtomicU32::new(built.memory_mb.unwrap_or(0)),
            slice,
            seq: self.next_seq,
            kv_cache,
            lanes: AtomicU32::new(lanes),
            loaded: RwLock::new(built.loaded),
        };
        self.residents.insert(built.key, Arc::new(resident));
    }

    /// Load a whole model under `key`, next to the residents.
    pub async fn load_model_as(
        &mut self,
        key: &str,
        model_path: impl AsRef<Path>,
    ) -> Result<(), String> {
        let target = crate::reload::LoadTarget::Whole(model_path.as_ref().to_path_buf());
        let built = self.prepare_load(key, target)?.build().await?;
        self.insert(built);
        Ok(())
    }

    /// Load layers `range` of the GGUF at `path` under `key`, as this node's
    /// pool part, with a context of `n_ctx` tokens (None: `POOL_CONTEXT`):
    /// every other resident is unloaded first (R2.1).
    pub async fn load_part_as(
        &mut self,
        key: &str,
        model_path: impl AsRef<Path>,
        range: LayerRange,
        n_ctx: Option<u32>,
    ) -> Result<(), String> {
        let target = crate::reload::LoadTarget::Part {
            path: model_path.as_ref().to_path_buf(),
            range,
            n_ctx,
        };
        let built = self.prepare_load(key, target)?.build().await?;
        self.insert(built);
        Ok(())
    }

    /// Load a model from a local path in place of every resident, keyed by
    /// its file name: the one-slot behaviour, for callers that name no key.
    pub async fn load_model(&mut self, model_path: impl AsRef<Path>) -> Result<(), String> {
        let path = model_path.as_ref();
        // Free the residents before building the next: building while they
        // are still loaded peaks both at once, which is what "This model
        // does not fit on the devices" was.
        self.unload_all();
        self.load_model_as(&key_for(path), path).await
    }

    /// Load layers `range` of the (whole or partial) GGUF at `path` as this
    /// node's part of a pool, keyed by its file name, freeing whatever was
    /// loaded first.
    pub async fn load_part(
        &mut self,
        model_path: impl AsRef<Path>,
        range: LayerRange,
        n_ctx: Option<u32>,
    ) -> Result<(), String> {
        let path = model_path.as_ref();
        self.load_part_as(&key_for(path), path, range, n_ctx).await
    }

    /// The resident under `key`; with no key, the node's only whole chat
    /// model, None when it holds none or several (R1.4). Embedding models
    /// are always named.
    pub fn resident(&self, key: Option<&str>) -> Option<Arc<Resident>> {
        match key {
            Some(key) => self.residents.get(key).cloned(),
            None => {
                let mut whole = self.residents.values().filter(|r| r.is_chat());
                match (whole.next(), whole.next()) {
                    (Some(only), None) => Some(only.clone()),
                    _ => None,
                }
            }
        }
    }

    /// Remember the Hugging Face repo the model under `key` comes from.
    pub fn set_model_ref(&mut self, key: &str, model_ref: &str) {
        self.model_refs
            .insert(key.to_string(), model_ref.to_string());
    }

    /// The Hugging Face repo the model under `key` was loaded from, if known.
    pub fn model_ref(&self, key: &str) -> Option<&str> {
        self.model_refs.get(key).map(String::as_str)
    }

    /// Every resident, in load order (oldest first).
    pub fn residents(&self) -> Vec<Arc<Resident>> {
        let mut all: Vec<_> = self.residents.values().cloned().collect();
        all.sort_by_key(|r| r.seq);
        all
    }

    /// The most recently loaded chat model (or pool part, unless
    /// `whole_only`): what the single-model fields old backends read
    /// describe. Embedding models are never one of them.
    fn latest(&self, whole_only: bool) -> Option<&Arc<Resident>> {
        self.residents
            .values()
            .filter(|r| r.kind == ModelKind::Chat && (!whole_only || !r.is_part()))
            .max_by_key(|r| r.seq)
    }

    /// Whether a generation is running on the model under `key`.
    pub fn busy(&self, key: &str) -> bool {
        self.residents.get(key).is_some_and(|r| r.busy())
    }

    /// The loaded pool part, for a stage to run on; None for whole models.
    pub fn loaded_part(&self) -> Option<Arc<ModelSlice>> {
        self.residents.values().find_map(|r| r.slice.clone())
    }

    /// The context the most recently loaded whole model runs with, in
    /// tokens; None for a pool part (not reported: pools keep a fixed
    /// context) or nothing.
    pub fn loaded_n_ctx(&self) -> Option<u32> {
        self.latest(true).and_then(|r| r.n_ctx())
    }

    /// The range of the loaded pool part; None for whole models or nothing.
    pub fn loaded_range(&self) -> Option<LayerRange> {
        self.residents.values().find_map(|r| r.range)
    }

    /// Generate a reply to a single prompt, greedily.
    pub async fn generate(&self, prompt: &str, max_tokens: usize) -> Result<String, String> {
        println!("{}", describe_prompt(prompt, max_tokens));

        let mut text = String::new();
        self.generate_streaming(
            &[ChatTurn::user(prompt)],
            &GenerationOptions::greedy(max_tokens),
            &CancellationToken::new(),
            |update| {
                text.push_str(&update.text);
                Ok(())
            },
        )
        .await
        .map_err(|e| e.to_string())?;

        println!("Generation complete!");
        Ok(text)
    }

    /// Generate a response with the node's only resident, streaming each
    /// update to `callback`, which returns Ok(()) to continue or Err to stop.
    /// Callers that hold the node lock for this block set changes for the
    /// whole run: clone the resident with `resident()` instead.
    pub async fn generate_streaming<F>(
        &self,
        turns: &[ChatTurn],
        options: &GenerationOptions,
        cancel: &CancellationToken,
        callback: F,
    ) -> Result<GenerationOutcome, GenerationError>
    where
        F: FnMut(TokenUpdate) -> Result<(), String> + Send,
    {
        let Some(resident) = self.resident(None) else {
            return Err("Model not loaded".into());
        };
        resident
            .generate_streaming(turns, options, cancel, callback)
            .await
    }

    pub fn is_loaded(&self) -> bool {
        !self.residents.is_empty()
    }

    /// Drop the model under `key`, freeing its memory once no generation
    /// holds it. Returns whether it was resident.
    pub fn unload_model(&mut self, key: &str) -> bool {
        self.residents.remove(key).is_some()
    }

    /// Drop every resident.
    pub fn unload_all(&mut self) {
        self.residents.clear();
    }

    /// Drop every resident: the one-slot meaning, for callers that name no
    /// key.
    pub fn unload(&mut self) {
        self.unload_all();
    }

    /// The file the most recently loaded resident was loaded from; None when
    /// nothing is loaded.
    pub fn loaded_model_path(&self) -> Option<&Path> {
        self.latest(false).map(|r| r.path.as_path())
    }

    /// Whether a model loaded from file `model_name` is already resident -
    /// guards against reloading (and briefly double-allocating GPU/Metal
    /// memory for) a model the server asks for again on every fresh
    /// connection, even though pausing/resuming sharing never unloads it (by
    /// design: the model stays warm so resuming is instant).
    pub fn is_model_loaded_and_matches(&self, model_name: &str) -> bool {
        self.residents.values().any(|r| {
            r.path
                .file_name()
                .is_some_and(|f| f == std::ffi::OsStr::new(model_name))
        })
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Get the local path where a model would be cached
    pub fn get_cached_model_path(&self, model_name: &str) -> PathBuf {
        self.cache_dir.join(model_name)
    }

    /// Check if a model exists in cache
    pub fn is_model_cached(&self, model_name: &str) -> bool {
        let path = self.get_cached_model_path(model_name);
        path.exists()
    }

    /// Download a model from a URL to the cache directory
    pub async fn download_model<F>(
        &self,
        url: &str,
        model_name: &str,
        progress_callback: F,
    ) -> Result<PathBuf, String>
    where
        F: Fn(DownloadProgress) + Send + 'static,
    {
        self.download_model_with_timeouts(
            url,
            model_name,
            DownloadTimeouts::default(),
            progress_callback,
        )
        .await
    }

    pub async fn download_model_with_timeouts<F>(
        &self,
        url: &str,
        model_name: &str,
        timeouts: DownloadTimeouts,
        progress_callback: F,
    ) -> Result<PathBuf, String>
    where
        F: Fn(DownloadProgress) + Send + 'static,
    {
        download_model_to(
            &self.cache_dir,
            url,
            model_name,
            None,
            timeouts,
            progress_callback,
        )
        .await
        .map_err(|e| e.to_string())
    }
}

/// The key a model loaded without one is filed under: its file name.
fn key_for(path: &Path) -> String {
    path.file_name()
        .and_then(|f| f.to_str())
        .unwrap_or_default()
        .to_string()
}

// Thread-safe global model manager
pub type SharedModelManager = Arc<Mutex<ModelManager>>;

pub fn create_model_manager(cache_dir: PathBuf) -> SharedModelManager {
    Arc::new(Mutex::new(ModelManager::new(cache_dir)))
}

/// Free the loaded model before the process exits.
///
/// Quitting with a model still loaded aborts on macOS: `exit()` runs
/// llama.cpp's static destructors, which free the Metal device while the
/// model's buffers still hold GPU memory, and llama.cpp fails an assertion
/// (`GGML_ASSERT([rsets->data count] == 0)`) instead of exiting. Dropping the
/// model first releases that memory.
///
/// A generation holds its resident's lock for its whole run, so in-flight
/// generations are cancelled first (they stop within one token); the node
/// lock and then each resident's lock are waited on for at most
/// `lock_timeout` in all. Returns whether every resident was released -
/// false means something kept a lock, e.g. a model still loading.
pub async fn release_for_exit(
    model_manager: &SharedModelManager,
    generations: &crate::generations::Generations,
    lock_timeout: std::time::Duration,
) -> bool {
    generations.drain(std::time::Duration::ZERO).await;
    let release = async {
        let residents = {
            let mut manager = model_manager.lock().await;
            let residents = manager.residents();
            manager.unload_all();
            residents
        };
        for resident in residents {
            // Once its generation lets go, this is the last reference.
            drop(resident.loaded.write().await);
        }
    };
    tokio::time::timeout(lock_timeout, release).await.is_ok()
}

/// A whole model's KV cache: F16, which decodes faster, unless it cannot hold
/// the model's trained context and Q8_0 (about twice the context in the same
/// memory) holds more.
pub const WHOLE_MODEL_KV: KvCacheType = KvCacheType::Auto;

/// Load with `options`; when a load that may use a Q8_0 cache fails (a
/// quantized V cache needs flash attention, which some devices lack), once
/// more with F16.
async fn with_kv_fallback<T, F, Fut>(options: LoadOptions, mut load: F) -> Result<T, String>
where
    F: FnMut(LoadOptions) -> Fut,
    Fut: std::future::Future<Output = Result<T, String>>,
{
    match load(options).await {
        Err(error) if options.kv_cache != KvCacheType::F16 => {
            eprintln!(
                "Loading with a {} KV cache failed ({error}); loading with F16",
                options.kv_cache.as_str()
            );
            load(LoadOptions {
                kv_cache: KvCacheType::F16,
                ..options
            })
            .await
        }
        result => result,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_failed_q8_0_or_auto_load_retries_with_f16() {
        for kv in [KvCacheType::Q8_0, KvCacheType::Auto] {
            let tried = std::sync::Mutex::new(Vec::new());
            let loaded = with_kv_fallback(
                LoadOptions {
                    kv_cache: kv,
                    ..LoadOptions::default()
                },
                |options| {
                    tried.lock().unwrap().push(options.kv_cache);
                    async move {
                        match options.kv_cache {
                            KvCacheType::F16 => Ok(options.kv_cache),
                            _ => Err("no flash attention".to_string()),
                        }
                    }
                },
            )
            .await;
            assert_eq!(loaded, Ok(KvCacheType::F16));
            assert_eq!(*tried.lock().unwrap(), vec![kv, KvCacheType::F16]);
        }
    }

    #[tokio::test]
    async fn a_q8_0_load_that_works_and_an_f16_failure_are_not_retried() {
        for kv in [KvCacheType::Q8_0, KvCacheType::F16] {
            let calls = std::sync::atomic::AtomicU32::new(0);
            let result = with_kv_fallback(
                LoadOptions {
                    kv_cache: kv,
                    ..LoadOptions::default()
                },
                |options| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    async move {
                        match options.kv_cache {
                            KvCacheType::F16 => Err("bad file".to_string()),
                            _ => Ok(()),
                        }
                    }
                },
            )
            .await;
            assert_eq!(result.is_ok(), kv == KvCacheType::Q8_0);
            assert_eq!(calls.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn a_whole_model_is_planned_with_an_automatic_cache() {
        let mut manager = ModelManager::new(std::env::temp_dir());
        let plan = manager
            .prepare_load(
                "m",
                crate::reload::LoadTarget::Whole(std::env::temp_dir().join("m.gguf")),
            )
            .unwrap();
        match plan.kind {
            PlanKind::Whole { options, .. } => assert_eq!(options.kv_cache, KvCacheType::Auto),
            PlanKind::Part(..) => panic!("a whole model planned as a part"),
        }
    }
    use crate::generations::Generations;
    use std::time::Duration;

    #[tokio::test]
    async fn release_for_exit_empties_the_slot() {
        let dir = tempfile::tempdir().unwrap();
        let shared = create_model_manager(dir.path().to_path_buf());

        let released = release_for_exit(&shared, &Generations::new(), Duration::from_secs(1)).await;

        assert!(released);
        let manager = shared.lock().await;
        assert!(!manager.is_loaded());
        assert!(manager.residents().is_empty());
    }

    #[tokio::test]
    async fn release_for_exit_cancels_in_flight_generations_first() {
        // A generation holds the model_manager lock; without the cancel, exit
        // would wait the whole timeout and then quit with the model loaded.
        let dir = tempfile::tempdir().unwrap();
        let shared = create_model_manager(dir.path().to_path_buf());
        let generations = Arc::new(Generations::new());
        let cancel = generations.begin("req-1").await.unwrap();

        let generation = {
            let shared = shared.clone();
            let generations = generations.clone();
            let cancel = cancel.clone();
            tokio::spawn(async move {
                let _lock = shared.lock().await;
                cancel.cancelled().await;
                generations.finish("req-1").await;
            })
        };
        tokio::task::yield_now().await;

        let released = release_for_exit(&shared, &generations, Duration::from_secs(5)).await;

        assert!(cancel.is_cancelled());
        assert!(released);
        generation.await.unwrap();
    }

    #[tokio::test]
    async fn release_for_exit_gives_up_when_the_lock_stays_held() {
        // Exit must not hang on a lock it cannot get, e.g. a model mid-load.
        let dir = tempfile::tempdir().unwrap();
        let shared = create_model_manager(dir.path().to_path_buf());
        let _held = shared.lock().await;

        let released =
            release_for_exit(&shared, &Generations::new(), Duration::from_millis(50)).await;

        assert!(!released);
    }

    #[test]
    fn describe_prompt_carries_lengths_not_content() {
        let line = describe_prompt("my secret prompt", 64);
        assert!(!line.contains("secret"));
        assert!(line.contains("16 chars"));
        assert!(line.contains("max_tokens 64"));
    }

    #[test]
    fn unload_leaves_nothing_loaded() {
        let dir = tempfile::tempdir().unwrap();
        let mut manager = ModelManager::new(dir.path().to_path_buf());

        manager.unload();

        assert!(manager.residents().is_empty());
        assert!(!manager.is_loaded());
        assert!(manager.loaded_model_path().is_none());
        assert!(!manager.is_model_loaded_and_matches("model.gguf"));
    }

    #[tokio::test]
    async fn a_pre_cancelled_generation_does_not_even_load() {
        // Cheap guard that the cancel argument is threaded through at all: with
        // no model loaded this fails before the loop, but the signature and the
        // call site are what regress silently.
        let manager = ModelManager::new(std::env::temp_dir());
        let cancel = CancellationToken::new();
        cancel.cancel();

        let result = manager
            .generate_streaming(
                &[ChatTurn::user("hi")],
                &GenerationOptions::default(),
                &cancel,
                |_| Ok(()),
            )
            .await;

        assert!(
            result.is_err(),
            "no model is loaded, so this cannot succeed"
        );
    }

    #[test]
    fn a_cancelled_outcome_is_distinct_from_a_completed_one() {
        // handle_chat_completion branches on this: a cancellation is not a
        // failure, because the backend already gave up on the request, so
        // nothing should be reported back for it.
        assert_ne!(GenerationOutcome::Cancelled, GenerationOutcome::Completed);
    }
}
