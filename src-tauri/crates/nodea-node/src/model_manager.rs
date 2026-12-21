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

use nodea_inference::slice::{LayerRange, ModelSlice};
use nodea_inference::Model;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

pub use nodea_inference::download::{download_model_to, DownloadProgress, DownloadTimeouts};
pub use nodea_inference::{
    describe_prompt, ChatTurn, ContextSize, GenerationError, GenerationOptions, GenerationOutcome,
    GenerationUsage, LoadOptions, TokenUpdate, DEFAULT_SYSTEM_PROMPT, DEFAULT_TEMPERATURE,
    MIN_CONTEXT, POOL_CONTEXT,
};

/// The error a load that does not fit next to the residents fails with
/// (R2.3); the backend reads it in `ModelLoadStatus.error`.
pub const INSUFFICIENT_MEMORY: &str = "insufficient_memory";

/// What a resident holds: a whole model, or one pool member's layer range.
pub enum Loaded {
    Whole(Model),
    Part(Arc<ModelSlice>),
}

/// One loaded model and its own lock. A generation holds the lock for its
/// whole run; nothing else waits on it but another generation on the same
/// model.
pub struct Resident {
    key: String,
    path: PathBuf,
    /// The layer range of a pool part; None for a whole model.
    range: Option<LayerRange>,
    /// The context a whole model runs with; None for a pool part.
    n_ctx: Option<u32>,
    /// The memory a whole model takes at its context, as llama.cpp projects
    /// it once loaded; None for a pool part (it is resident alone).
    memory_mb: Option<u32>,
    /// A pool part's slice, for a stage to run on without the lock.
    slice: Option<Arc<ModelSlice>>,
    /// Load order: the most recently loaded resident has the largest.
    seq: u64,
    loaded: Mutex<Loaded>,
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

    pub fn n_ctx(&self) -> Option<u32> {
        self.n_ctx
    }

    pub fn memory_mb(&self) -> Option<u32> {
        self.memory_mb
    }

    pub fn is_part(&self) -> bool {
        self.range.is_some()
    }

    /// Whether a generation is running on this model.
    pub fn busy(&self) -> bool {
        self.loaded.try_lock().is_err()
    }

    /// Generate a response with this model, streaming each update to
    /// `callback`. One generation at a time per model: a second waits here.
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
        let loaded = self.loaded.lock().await;
        match &*loaded {
            Loaded::Whole(model) => {
                model
                    .generate_streaming(turns, options, cancel, callback)
                    .await
            }
            Loaded::Part(_) => {
                Err("This node holds part of a pooled model, not a whole one".into())
            }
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
        /// they leave of the budget, at its smallest context (R2.3).
        must_fit_mb: Option<u32>,
    },
    Part(LayerRange),
}

/// A model built from a `LoadPlan`, not yet in the set.
pub struct Built {
    key: String,
    path: PathBuf,
    range: Option<LayerRange>,
    loaded: Loaded,
    memory_mb: Option<u32>,
}

impl LoadPlan {
    /// Build the model. Takes no lock: the residents keep serving.
    pub async fn build(self) -> Result<Built, String> {
        let (loaded, range, memory_mb) = match self.kind {
            PlanKind::Whole {
                options,
                must_fit_mb,
            } => {
                let mut estimate = None;
                if let Some(available) = must_fit_mb {
                    let path = self.path.clone();
                    estimate = tokio::task::spawn_blocking(move || {
                        nodea_inference::estimate_memory_mb(&path, options)
                    })
                    .await
                    .map_err(|e| format!("The memory estimate panicked: {e}"))?;
                    // A file that cannot be estimated fails in the load below.
                    if estimate.is_some_and(|mb| mb > available) {
                        eprintln!(
                            "{:?} needs {} MB, {} MB left next to the residents",
                            self.path,
                            estimate.unwrap_or_default(),
                            available
                        );
                        return Err(INSUFFICIENT_MEMORY.to_string());
                    }
                }
                let model = Model::load(&self.path, options).await?;
                let memory_mb = model.memory_mb().or(estimate);
                (Loaded::Whole(model), None, memory_mb)
            }
            PlanKind::Part(range) => {
                let options = LoadOptions {
                    n_ctx: ContextSize::Fixed(POOL_CONTEXT),
                    ..LoadOptions::default()
                };
                let slice = ModelSlice::load(&self.path, range, options)
                    .await
                    .map_err(|e| e.to_string())?;
                (Loaded::Part(Arc::new(slice)), Some(range), None)
            }
        };
        Ok(Built {
            key: self.key,
            path: self.path,
            range,
            loaded,
            memory_mb,
        })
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
            .map(|r| r.memory_mb.unwrap_or(0))
            .fold(0u32, u32::saturating_add)
    }

    /// Check a load against the residents and free what it replaces:
    ///
    /// - a resident under the same `key` is unloaded (it is being replaced);
    /// - a pool part unloads every other resident first (R2.1, D2);
    /// - a whole model is refused while a pool part is resident (R2.1);
    /// - a whole model's context is fitted to the budget the other residents
    ///   leave (R2.5), and next to other residents it must fit at its
    ///   smallest context or the build fails with `insufficient_memory`
    ///   (R2.3). Alone, it loads as it always has.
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
                let options = LoadOptions {
                    n_ctx: ContextSize::Fit {
                        min: MIN_CONTEXT,
                        budget_mb: Some(budget.saturating_sub(used)),
                    },
                    ..LoadOptions::default()
                };
                Ok(LoadPlan {
                    key: key.to_string(),
                    path,
                    kind: PlanKind::Whole {
                        options,
                        must_fit_mb,
                    },
                })
            }
            LoadTarget::Part { path, range } => {
                self.unload_all();
                Ok(LoadPlan {
                    key: key.to_string(),
                    path,
                    kind: PlanKind::Part(range),
                })
            }
        }
    }

    /// Put a built model into the set.
    pub fn insert(&mut self, built: Built) {
        let n_ctx = match &built.loaded {
            Loaded::Whole(model) => model.info().n_ctx,
            Loaded::Part(_) => None,
        };
        let slice = match &built.loaded {
            Loaded::Part(slice) => Some(slice.clone()),
            Loaded::Whole(_) => None,
        };
        self.next_seq += 1;
        let resident = Resident {
            key: built.key.clone(),
            path: built.path,
            range: built.range,
            n_ctx,
            memory_mb: built.memory_mb,
            slice,
            seq: self.next_seq,
            loaded: Mutex::new(built.loaded),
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
    /// pool part: every other resident is unloaded first (R2.1).
    pub async fn load_part_as(
        &mut self,
        key: &str,
        model_path: impl AsRef<Path>,
        range: LayerRange,
    ) -> Result<(), String> {
        let target = crate::reload::LoadTarget::Part {
            path: model_path.as_ref().to_path_buf(),
            range,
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
    ) -> Result<(), String> {
        let path = model_path.as_ref();
        self.load_part_as(&key_for(path), path, range).await
    }

    /// The resident under `key`; with no key, the node's only whole (chat)
    /// model, None when it holds none or several (R1.4).
    pub fn resident(&self, key: Option<&str>) -> Option<Arc<Resident>> {
        match key {
            Some(key) => self.residents.get(key).cloned(),
            None => {
                let mut whole = self.residents.values().filter(|r| !r.is_part());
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

    fn latest(&self, whole_only: bool) -> Option<&Arc<Resident>> {
        self.residents
            .values()
            .filter(|r| !whole_only || !r.is_part())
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
        self.latest(true).and_then(|r| r.n_ctx)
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
            timeouts,
            progress_callback,
        )
        .await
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
            drop(resident.loaded.lock().await);
        }
    };
    tokio::time::timeout(lock_timeout, release).await.is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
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
