// Switching one of the node's models: download, drain, unload, load.
//
// The order is the backend's capacity model (scheduler spec §6.3), so each
// step has to hold for the backend's arithmetic to be true:
//
// - The download runs with NO model_manager lock held. Generations need that
//   lock to reach their model, so a node that downloads under it serves
//   nothing for minutes while the backend still counts it as capacity.
// - Drain before taking the lock, when a resident is about to go: stop
//   accepting, let in-flight generations finish (cancelling stragglers after
//   a timeout). Loading next to the residents unloads nothing and drains
//   nothing.
// - Unload, THEN load. Building the new model while the one it replaces is
//   resident peaks both at once, which is what "This model does not fit on
//   the devices" was.
// - The build takes no lock: the other residents keep serving (ADR-001).
// - On failure, reload what was unloaded for it, and only that: a failed
//   load of model B never touches model A (R2.4).

use crate::generations::Generations;
use crate::model_manager::{Built, LoadPlan, ModelManager};
use futures::future::BoxFuture;
use nodea_inference::slice::LayerRange;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

/// What to load: a whole model, or a pool part — layers `range` of a
/// (partial or whole) GGUF, with the context its placement asks for (None:
/// the fixed context of backends that plan none).
#[derive(Clone, Debug, PartialEq)]
pub enum LoadTarget {
    Whole(PathBuf),
    Part {
        path: PathBuf,
        range: LayerRange,
        n_ctx: Option<u32>,
    },
}

impl LoadTarget {
    pub fn path(&self) -> &Path {
        match self {
            LoadTarget::Whole(path) | LoadTarget::Part { path, .. } => path,
        }
    }
}

/// The set of models reload() changes, keyed by `model_key`. ModelManager in
/// the app; a fake in tests, since a real model cannot be built without a
/// GPU. A load is split in three so the build runs without the lock.
pub trait ModelSlot: Send {
    type Plan: Send;
    type Built: Send;
    /// Every resident, oldest first.
    fn residents(&self) -> Vec<(String, LoadTarget)>;
    fn unload(&mut self, key: &str);
    /// Check the load against the residents and free what it replaces.
    fn prepare(&mut self, key: &str, target: LoadTarget) -> Result<Self::Plan, String>;
    /// Build the model, holding no lock.
    fn build(plan: Self::Plan) -> BoxFuture<'static, Result<Self::Built, String>>;
    fn insert(&mut self, built: Self::Built);
    /// After models leave, give the others back context they gave up.
    fn regrow(_manager: &Mutex<Self>, _wait: Duration) -> BoxFuture<'_, ()>
    where
        Self: Sized,
    {
        Box::pin(async {})
    }
}

impl ModelSlot for ModelManager {
    type Plan = LoadPlan;
    type Built = Built;

    fn residents(&self) -> Vec<(String, LoadTarget)> {
        ModelManager::residents(self)
            .into_iter()
            .map(|r| {
                let path = r.path().to_path_buf();
                let target = match r.range() {
                    Some(range) => LoadTarget::Part {
                        path,
                        range,
                        n_ctx: r.requested_n_ctx(),
                    },
                    None => LoadTarget::Whole(path),
                };
                (r.key().to_string(), target)
            })
            .collect()
    }

    fn unload(&mut self, key: &str) {
        self.unload_model(key);
    }

    fn prepare(&mut self, key: &str, target: LoadTarget) -> Result<LoadPlan, String> {
        self.prepare_load(key, target)
    }

    fn build(plan: LoadPlan) -> BoxFuture<'static, Result<Built, String>> {
        Box::pin(plan.build())
    }

    fn insert(&mut self, built: Built) {
        ModelManager::insert(self, built);
    }

    fn regrow(manager: &Mutex<Self>, wait: Duration) -> BoxFuture<'_, ()> {
        Box::pin(crate::model_manager::regrow(manager, wait))
    }
}

/// What a switch does to the residents other than the key it loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Others {
    /// Leave them serving: the model is added next to them.
    Keep,
    /// Unload them first, and restore them if the load fails: the one-slot
    /// switch, for a backend that sends LoadModel to swap models. A pool
    /// part always replaces everything (R2.1).
    Replace,
}

/// A step of the switch, for the caller to report as a ModelLoadStatus.
/// Downloading is reported by the download future itself.
#[derive(Clone, Debug, PartialEq)]
pub enum ReloadEvent {
    /// Download done; no longer accepting generations.
    Draining,
    /// What it replaces unloaded, new model building; `load_ms` elapsed so far.
    Loading {
        load_ms: u32,
    },
    Ready {
        load_ms: u32,
    },
    Failed {
        error: String,
    },
    /// The new model failed and a model unloaded for it is back in service.
    Restored {
        path: PathBuf,
        load_ms: u32,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct ReloadTimeouts {
    /// How long in-flight generations get to finish before being cancelled.
    pub drain: Duration,
    /// Bounds each model build - never the download, which has its own limits.
    pub load: Duration,
    /// How often Loading is re-reported with the elapsed time.
    pub loading_report_every: Duration,
}

impl Default for ReloadTimeouts {
    fn default() -> Self {
        Self {
            drain: Duration::from_secs(60),
            load: Duration::from_secs(300),
            loading_report_every: Duration::from_secs(5),
        }
    }
}

fn elapsed_ms(started: Instant) -> u32 {
    started.elapsed().as_millis().min(u32::MAX as u128) as u32
}

/// The generations a switch waits for: every one, or only those on one model.
#[derive(Clone, Copy)]
enum Scope<'a> {
    Node,
    Model(&'a str),
}

async fn drain(generations: &Generations, scope: Scope<'_>, timeout: Duration) {
    let drained = match scope {
        Scope::Node => generations.drain(timeout).await,
        Scope::Model(key) => generations.drain_model(key, timeout).await,
    };
    if drained.cancelled > 0 {
        println!(
            "Drain timed out: cancelled {} generation(s)",
            drained.cancelled
        );
    }
}

async fn resume(generations: &Generations, scope: Scope<'_>) {
    match scope {
        Scope::Node => generations.resume().await,
        Scope::Model(key) => generations.resume_model(key).await,
    }
}

/// Run the whole switch of `key`. Returns the load error if the new model is
/// not resident under `key` at the end.
#[allow(clippy::too_many_arguments)]
pub async fn reload<M, D, R>(
    manager: &Mutex<M>,
    generations: &Generations,
    key: &str,
    others: Others,
    download: D,
    timeouts: ReloadTimeouts,
    mut report: R,
) -> Result<(), String>
where
    M: ModelSlot,
    D: Future<Output = Result<LoadTarget, String>>,
    R: FnMut(ReloadEvent),
{
    let target = match download.await {
        Ok(target) => target,
        Err(error) => {
            report(ReloadEvent::Failed {
                error: error.clone(),
            });
            return Err(error);
        }
    };

    // What this load unloads, to restore if it fails.
    let replace_all = others == Others::Replace || matches!(target, LoadTarget::Part { .. });
    let evicted: Vec<(String, LoadTarget)> = manager
        .lock()
        .await
        .residents()
        .into_iter()
        .filter(|(k, _)| replace_all || k == key)
        .collect();

    report(ReloadEvent::Draining);
    // Replacing everything drains the node, as the one-slot switch did;
    // reloading one key drains only that model's generations.
    let drained = (!evicted.is_empty()).then_some(if replace_all {
        Scope::Node
    } else {
        Scope::Model(key)
    });
    if let Some(scope) = drained {
        drain(generations, scope, timeouts.drain).await;
    }

    let prepared = {
        let mut model = manager.lock().await;
        for (k, _) in &evicted {
            model.unload(k);
        }
        model.prepare(key, target)
    };
    let loaded = match prepared {
        Ok(plan) => timed_load::<M, R>(plan, &timeouts, &mut report).await,
        Err(error) => Err(error),
    };
    let result = match loaded {
        Ok((built, load_ms)) => {
            manager.lock().await.insert(built);
            report(ReloadEvent::Ready { load_ms });
            Ok(())
        }
        Err(error) => {
            report(ReloadEvent::Failed {
                error: error.clone(),
            });
            for (k, previous) in evicted {
                restore(manager, &k, previous, timeouts.load, &mut report).await;
            }
            Err(error)
        }
    };

    if let Some(scope) = drained {
        resume(generations, scope).await;
    }
    result
}

/// Free the model under `key`, or every resident when `key` is None: the
/// backend's UnloadModel. Drains first, as a switch does, so a straggling
/// generation cannot hold the model for its whole run. The models left grow
/// back into what it freed. Returns whether a model was resident.
pub async fn unload<M: ModelSlot>(
    manager: &Mutex<M>,
    generations: &Generations,
    key: Option<&str>,
    timeout: Duration,
) -> bool {
    let going: Vec<String> = manager
        .lock()
        .await
        .residents()
        .into_iter()
        .map(|(k, _)| k)
        .filter(|k| key.is_none_or(|key| key == k))
        .collect();
    if going.is_empty() {
        return false;
    }
    let scope = key.map_or(Scope::Node, Scope::Model);
    drain(generations, scope, timeout).await;
    {
        let mut model = manager.lock().await;
        for k in &going {
            model.unload(k);
        }
    }
    resume(generations, scope).await;
    if key.is_some() {
        M::regrow(manager, timeout).await;
    }
    true
}

/// Build `plan`, re-reporting Loading with the elapsed time until it is done.
async fn timed_load<M: ModelSlot, R: FnMut(ReloadEvent)>(
    plan: M::Plan,
    timeouts: &ReloadTimeouts,
    report: &mut R,
) -> Result<(M::Built, u32), String> {
    let started = Instant::now();
    let load = tokio::time::timeout(timeouts.load, M::build(plan));
    tokio::pin!(load);

    report(ReloadEvent::Loading { load_ms: 0 });
    let every = timeouts.loading_report_every;
    let mut ticker = tokio::time::interval_at(tokio::time::Instant::now() + every, every);
    loop {
        tokio::select! {
            outcome = &mut load => {
                return match outcome {
                    Ok(Ok(built)) => Ok((built, elapsed_ms(started))),
                    Ok(Err(error)) => Err(error),
                    Err(_) => Err(format!(
                        "Model load timed out after {}s", timeouts.load.as_secs()
                    )),
                };
            }
            _ = ticker.tick() => report(ReloadEvent::Loading { load_ms: elapsed_ms(started) }),
        }
    }
}

async fn restore<M: ModelSlot, R: FnMut(ReloadEvent)>(
    manager: &Mutex<M>,
    key: &str,
    previous: LoadTarget,
    load_timeout: Duration,
    report: &mut R,
) {
    let started = Instant::now();
    let plan = match manager.lock().await.prepare(key, previous.clone()) {
        Ok(plan) => plan,
        Err(error) => {
            eprintln!("Could not restore {:?} either: {}", previous, error);
            return;
        }
    };
    match tokio::time::timeout(load_timeout, M::build(plan)).await {
        Ok(Ok(built)) => {
            manager.lock().await.insert(built);
            report(ReloadEvent::Restored {
                path: previous.path().to_path_buf(),
                load_ms: elapsed_ms(started),
            })
        }
        Ok(Err(error)) => eprintln!("Could not restore {:?} either: {}", previous, error),
        Err(_) => eprintln!("Restoring {:?} timed out", previous),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tokio::sync::oneshot;

    const OLD: &str = "/models/old.gguf";
    const NEW: &str = "/models/new.gguf";

    #[derive(Default)]
    struct FakeModel {
        resident: Vec<(String, LoadTarget)>,
        /// Loads that started while another model was still resident.
        double_resident_loads: usize,
        load_delay: Duration,
        fails: Vec<PathBuf>,
    }

    const KEY: &str = "new";

    impl FakeModel {
        fn serving(path: &str) -> Self {
            Self::with(&[("old", path)])
        }

        fn with(models: &[(&str, &str)]) -> Self {
            Self {
                resident: models
                    .iter()
                    .map(|(k, p)| (k.to_string(), LoadTarget::Whole(PathBuf::from(p))))
                    .collect(),
                ..Default::default()
            }
        }

        /// The path of the only resident; None when there are none.
        fn only(&self) -> Option<PathBuf> {
            assert!(
                self.resident.len() <= 1,
                "several resident: {:?}",
                self.resident
            );
            self.resident.first().map(|(_, t)| t.path().to_path_buf())
        }

        fn loaded(&self) -> Option<LoadTarget> {
            self.resident.first().map(|(_, t)| t.clone())
        }

        fn paths(&self) -> Vec<PathBuf> {
            self.resident
                .iter()
                .map(|(_, t)| t.path().to_path_buf())
                .collect()
        }
    }

    struct FakePlan {
        key: String,
        target: LoadTarget,
        delay: Duration,
        fails: bool,
    }

    impl ModelSlot for FakeModel {
        type Plan = FakePlan;
        type Built = (String, LoadTarget);

        fn residents(&self) -> Vec<(String, LoadTarget)> {
            self.resident.clone()
        }

        fn unload(&mut self, key: &str) {
            self.resident.retain(|(k, _)| k != key);
        }

        fn prepare(&mut self, key: &str, target: LoadTarget) -> Result<FakePlan, String> {
            self.unload(key);
            if !self.resident.is_empty() {
                self.double_resident_loads += 1;
            }
            Ok(FakePlan {
                key: key.to_string(),
                fails: self.fails.contains(&target.path().to_path_buf()),
                target,
                delay: self.load_delay,
            })
        }

        fn build(plan: FakePlan) -> BoxFuture<'static, Result<(String, LoadTarget), String>> {
            Box::pin(async move {
                tokio::time::sleep(plan.delay).await;
                if plan.fails {
                    return Err(format!("cannot load {:?}", plan.target.path()));
                }
                Ok((plan.key, plan.target))
            })
        }

        fn insert(&mut self, built: (String, LoadTarget)) {
            self.resident.push(built);
        }
    }

    type Events = Arc<std::sync::Mutex<Vec<ReloadEvent>>>;

    fn recorder() -> (Events, impl FnMut(ReloadEvent) + Send + 'static) {
        let events: Events = Default::default();
        let sink = events.clone();
        (events, move |event| sink.lock().unwrap().push(event))
    }

    fn fast() -> ReloadTimeouts {
        ReloadTimeouts {
            drain: Duration::from_secs(5),
            load: Duration::from_secs(5),
            loading_report_every: Duration::from_secs(60),
        }
    }

    async fn ready(path: &str) -> Result<LoadTarget, String> {
        Ok(LoadTarget::Whole(PathBuf::from(path)))
    }

    fn kinds(events: &Events) -> Vec<&'static str> {
        events
            .lock()
            .unwrap()
            .iter()
            .map(|event| match event {
                ReloadEvent::Draining => "draining",
                ReloadEvent::Loading { .. } => "loading",
                ReloadEvent::Ready { .. } => "ready",
                ReloadEvent::Failed { .. } => "failed",
                ReloadEvent::Restored { .. } => "restored",
            })
            .collect()
    }

    #[tokio::test]
    async fn a_generation_completes_while_a_download_is_in_flight() {
        let manager = Arc::new(Mutex::new(FakeModel::serving(OLD)));
        let generations = Arc::new(Generations::new());
        let (finish_download, download) = oneshot::channel::<Result<LoadTarget, String>>();
        let (events, report) = recorder();

        let switch = tokio::spawn({
            let (manager, generations) = (manager.clone(), generations.clone());
            async move {
                reload(
                    &*manager,
                    &generations,
                    KEY,
                    Others::Replace,
                    async { download.await.unwrap() },
                    fast(),
                    report,
                )
                .await
            }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;

        // A generation mid-download: accepted, and gets the lock it needs.
        let token = generations
            .begin("r1")
            .await
            .expect("a downloading node accepts work");
        {
            let model = tokio::time::timeout(Duration::from_secs(1), manager.lock())
                .await
                .expect("the download must not hold the model_manager lock");
            assert_eq!(
                model.only(),
                Some(PathBuf::from(OLD)),
                "still serving the old model"
            );
        }
        generations.finish("r1").await;
        assert!(!token.is_cancelled());
        assert!(!switch.is_finished());
        assert!(
            events.lock().unwrap().is_empty(),
            "nothing past downloading yet"
        );

        finish_download
            .send(Ok(LoadTarget::Whole(PathBuf::from(NEW))))
            .unwrap();
        switch.await.unwrap().unwrap();

        assert_eq!(manager.lock().await.only(), Some(PathBuf::from(NEW)));
        assert_eq!(kinds(&events), ["draining", "loading", "ready"]);
    }

    #[tokio::test]
    async fn drain_waits_for_in_flight_generations_before_unloading() {
        let manager = Arc::new(Mutex::new(FakeModel::serving(OLD)));
        let generations = Arc::new(Generations::new());
        generations.begin("r1").await.unwrap();
        let (events, report) = recorder();

        let switch = tokio::spawn({
            let (manager, generations) = (manager.clone(), generations.clone());
            async move {
                reload(
                    &*manager,
                    &generations,
                    KEY,
                    Others::Replace,
                    ready(NEW),
                    fast(),
                    report,
                )
                .await
            }
        });
        tokio::time::sleep(Duration::from_millis(200)).await;

        assert_eq!(kinds(&events), ["draining"]);
        assert_eq!(manager.lock().await.only(), Some(PathBuf::from(OLD)));
        assert!(
            generations.begin("r2").await.is_none(),
            "draining stops accepting"
        );

        generations.finish("r1").await;
        switch.await.unwrap().unwrap();

        assert_eq!(kinds(&events), ["draining", "loading", "ready"]);
        assert!(
            generations.begin("r3").await.is_some(),
            "accepting again once ready"
        );
    }

    #[tokio::test]
    async fn unload_frees_the_model_after_in_flight_generations_finish() {
        let manager = Arc::new(Mutex::new(FakeModel::serving(OLD)));
        let generations = Arc::new(Generations::new());
        generations.begin("r1").await.unwrap();

        let unloading = tokio::spawn({
            let (manager, generations) = (manager.clone(), generations.clone());
            async move { unload(&*manager, &generations, None, Duration::from_secs(5)).await }
        });
        tokio::time::sleep(Duration::from_millis(200)).await;

        assert_eq!(manager.lock().await.only(), Some(PathBuf::from(OLD)));
        assert!(
            generations.begin("r2").await.is_none(),
            "draining stops accepting"
        );

        generations.finish("r1").await;

        assert!(unloading.await.unwrap(), "a model was resident");
        assert_eq!(manager.lock().await.only(), None);
        assert!(
            generations.begin("r3").await.is_some(),
            "accepting again once unloaded"
        );
    }

    #[tokio::test]
    async fn unload_with_nothing_loaded_is_a_no_op() {
        let manager = Mutex::new(FakeModel::default());
        let generations = Generations::new();

        assert!(!unload(&manager, &generations, None, Duration::from_secs(5)).await);
        assert_eq!(manager.lock().await.only(), None);
        assert!(!generations.is_draining().await);
    }

    #[tokio::test]
    async fn the_old_model_is_unloaded_before_the_new_one_loads() {
        let manager = Mutex::new(FakeModel::serving(OLD));
        let (_, report) = recorder();

        reload(
            &manager,
            &Generations::new(),
            KEY,
            Others::Replace,
            ready(NEW),
            fast(),
            report,
        )
        .await
        .unwrap();

        let model = manager.lock().await;
        assert_eq!(
            model.double_resident_loads, 0,
            "both models were resident at once"
        );
        assert_eq!(model.only(), Some(PathBuf::from(NEW)));
    }

    #[tokio::test]
    async fn load_ms_is_reported_while_loading_and_on_ready() {
        let manager = Mutex::new(FakeModel {
            load_delay: Duration::from_millis(150),
            ..Default::default()
        });
        let (events, report) = recorder();
        let timeouts = ReloadTimeouts {
            loading_report_every: Duration::from_millis(40),
            ..fast()
        };

        reload(
            &manager,
            &Generations::new(),
            KEY,
            Others::Replace,
            ready(NEW),
            timeouts,
            report,
        )
        .await
        .unwrap();

        let events = events.lock().unwrap();
        let loading: Vec<u32> = events
            .iter()
            .filter_map(|event| match event {
                ReloadEvent::Loading { load_ms } => Some(*load_ms),
                _ => None,
            })
            .collect();
        assert_eq!(loading[0], 0, "loading is reported the moment it starts");
        assert!(
            loading.iter().any(|ms| *ms > 0),
            "and again with the elapsed time: {loading:?}"
        );
        assert!(matches!(events.last(), Some(ReloadEvent::Ready { load_ms }) if *load_ms >= 150));
    }

    #[tokio::test]
    async fn a_failed_load_restores_the_previous_model() {
        let manager = Mutex::new(FakeModel {
            fails: vec![PathBuf::from(NEW)],
            ..FakeModel::serving(OLD)
        });
        let generations = Generations::new();
        let (events, report) = recorder();

        let result = reload(
            &manager,
            &generations,
            KEY,
            Others::Replace,
            ready(NEW),
            fast(),
            report,
        )
        .await;

        assert!(result.is_err());
        assert_eq!(
            kinds(&events),
            ["draining", "loading", "failed", "restored"]
        );
        assert!(matches!(
            events.lock().unwrap().last(),
            Some(ReloadEvent::Restored { path, .. }) if path == Path::new(OLD)
        ));
        assert_eq!(manager.lock().await.only(), Some(PathBuf::from(OLD)));
        assert!(
            !generations.is_draining().await,
            "back in service on the old model"
        );
    }

    #[tokio::test]
    async fn a_download_error_fails_without_draining_or_unloading() {
        let manager = Mutex::new(FakeModel::serving(OLD));
        let generations = Generations::new();
        let (events, report) = recorder();

        let result = reload(
            &manager,
            &generations,
            KEY,
            Others::Replace,
            async { Err("HTTP error: 404 Not Found".to_string()) },
            fast(),
            report,
        )
        .await;

        assert_eq!(result, Err("HTTP error: 404 Not Found".to_string()));
        assert_eq!(kinds(&events), ["failed"]);
        assert_eq!(manager.lock().await.only(), Some(PathBuf::from(OLD)));
        assert!(!generations.is_draining().await);
    }

    #[tokio::test]
    async fn a_slow_download_does_not_count_against_the_load_timeout() {
        let manager = Mutex::new(FakeModel::default());
        let (_, report) = recorder();
        let timeouts = ReloadTimeouts {
            load: Duration::from_millis(100),
            ..fast()
        };

        let download = async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            Ok(LoadTarget::Whole(PathBuf::from(NEW)))
        };

        reload(
            &manager,
            &Generations::new(),
            KEY,
            Others::Replace,
            download,
            timeouts,
            report,
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn a_slow_load_times_out_and_restores_the_previous_model() {
        let manager = Mutex::new(FakeModel {
            load_delay: Duration::from_millis(300),
            ..FakeModel::serving(OLD)
        });
        let (events, report) = recorder();
        let timeouts = ReloadTimeouts {
            load: Duration::from_millis(100),
            ..fast()
        };

        let result = reload(
            &manager,
            &Generations::new(),
            KEY,
            Others::Replace,
            ready(NEW),
            timeouts,
            report,
        )
        .await;

        assert!(result.unwrap_err().contains("timed out"));
        // The restore is bounded by the same timeout, so it times out too and
        // leaves the node empty rather than hanging.
        assert_eq!(kinds(&events), ["draining", "loading", "failed"]);
    }

    const PART: &str = "/models/new.layers-0-13-of-28.gguf";
    const HEAD: LayerRange = LayerRange { start: 0, end: 14 };

    async fn ready_part() -> Result<LoadTarget, String> {
        Ok(LoadTarget::Part {
            path: PathBuf::from(PART),
            range: HEAD,
            n_ctx: None,
        })
    }

    #[tokio::test]
    async fn a_shard_switch_loads_the_part_in_place_of_the_whole_model() {
        let manager = Mutex::new(FakeModel::serving(OLD));
        let (events, report) = recorder();

        reload(
            &manager,
            &Generations::new(),
            KEY,
            Others::Replace,
            ready_part(),
            fast(),
            report,
        )
        .await
        .unwrap();

        let model = manager.lock().await;
        assert_eq!(model.double_resident_loads, 0, "one model at a time (D11)");
        assert_eq!(
            model.loaded(),
            Some(LoadTarget::Part {
                path: PathBuf::from(PART),
                range: HEAD,
                n_ctx: None,
            })
        );
        assert_eq!(kinds(&events), ["draining", "loading", "ready"]);
    }

    #[tokio::test]
    async fn a_failed_part_load_restores_the_previous_part_with_its_range() {
        let previous = LoadTarget::Part {
            path: PathBuf::from(PART),
            range: HEAD,
            n_ctx: None,
        };
        let manager = Mutex::new(FakeModel {
            resident: vec![("part".to_string(), previous.clone())],
            fails: vec![PathBuf::from(NEW)],
            ..Default::default()
        });
        let (events, report) = recorder();

        let result = reload(
            &manager,
            &Generations::new(),
            KEY,
            Others::Replace,
            ready(NEW),
            fast(),
            report,
        )
        .await;

        assert!(result.is_err());
        assert_eq!(
            kinds(&events),
            ["draining", "loading", "failed", "restored"]
        );
        assert_eq!(manager.lock().await.loaded(), Some(previous));
        assert_eq!(manager.lock().await.resident.len(), 1);
    }

    const OTHER: &str = "/models/other.gguf";

    #[tokio::test]
    async fn a_multi_model_load_next_to_a_resident_keeps_it_and_does_not_drain() {
        let manager = Mutex::new(FakeModel::serving(OLD));
        let generations = Generations::new();
        generations.begin("r1").await.unwrap();
        let (events, report) = recorder();

        reload(
            &manager,
            &generations,
            KEY,
            Others::Keep,
            ready(NEW),
            fast(),
            report,
        )
        .await
        .unwrap();

        assert_eq!(
            manager.lock().await.paths(),
            [PathBuf::from(OLD), PathBuf::from(NEW)]
        );
        assert_eq!(kinds(&events), ["draining", "loading", "ready"]);
        assert!(
            generations.begin("r2").await.is_some(),
            "nothing was unloaded, so nothing stopped accepting"
        );
    }

    #[tokio::test]
    async fn a_multi_model_failed_load_of_b_never_touches_a() {
        let manager = Mutex::new(FakeModel {
            fails: vec![PathBuf::from(NEW)],
            ..FakeModel::serving(OLD)
        });
        let (events, report) = recorder();

        let result = reload(
            &manager,
            &Generations::new(),
            KEY,
            Others::Keep,
            ready(NEW),
            fast(),
            report,
        )
        .await;

        assert!(result.is_err());
        assert_eq!(kinds(&events), ["draining", "loading", "failed"]);
        assert_eq!(manager.lock().await.only(), Some(PathBuf::from(OLD)));
    }

    #[tokio::test]
    async fn a_multi_model_reload_of_a_key_replaces_only_that_key() {
        let manager = Mutex::new(FakeModel::with(&[(KEY, OLD), ("other", OTHER)]));
        let generations = Generations::new();
        // A generation on the other model, still running throughout.
        let on_other = generations.begin("r1").await.unwrap();
        assert!(generations.attach("r1", "other").await);
        let (_, report) = recorder();

        tokio::time::timeout(
            Duration::from_secs(1),
            reload(
                &manager,
                &generations,
                KEY,
                Others::Keep,
                ready(NEW),
                fast(),
                report,
            ),
        )
        .await
        .expect("reloading one key must not wait for another model's generations")
        .unwrap();

        assert!(!on_other.is_cancelled());
        assert_eq!(
            manager.lock().await.paths(),
            [PathBuf::from(OTHER), PathBuf::from(NEW)]
        );
    }

    #[tokio::test]
    async fn a_multi_model_failed_reload_of_a_key_restores_only_that_key() {
        let manager = Mutex::new(FakeModel {
            fails: vec![PathBuf::from(NEW)],
            ..FakeModel::with(&[(KEY, OLD), ("other", OTHER)])
        });
        let (events, report) = recorder();

        let result = reload(
            &manager,
            &Generations::new(),
            KEY,
            Others::Keep,
            ready(NEW),
            fast(),
            report,
        )
        .await;

        assert!(result.is_err());
        assert_eq!(
            kinds(&events),
            ["draining", "loading", "failed", "restored"]
        );
        assert_eq!(
            manager.lock().await.paths(),
            [PathBuf::from(OTHER), PathBuf::from(OLD)]
        );
    }

    #[tokio::test]
    async fn a_multi_model_part_replaces_every_resident_and_restores_them_on_failure() {
        let manager = Mutex::new(FakeModel {
            fails: vec![PathBuf::from(PART)],
            ..FakeModel::with(&[("a", OLD), ("b", OTHER)])
        });
        let (events, report) = recorder();

        let result = reload(
            &manager,
            &Generations::new(),
            KEY,
            Others::Keep,
            ready_part(),
            fast(),
            report,
        )
        .await;

        assert!(result.is_err());
        assert_eq!(
            manager.lock().await.double_resident_loads,
            1,
            "the part loads alone; only the second restore loads next to the first"
        );
        assert_eq!(
            kinds(&events),
            ["draining", "loading", "failed", "restored", "restored"]
        );
        assert_eq!(
            manager.lock().await.paths(),
            [PathBuf::from(OLD), PathBuf::from(OTHER)]
        );
    }

    #[tokio::test]
    async fn a_multi_model_unload_by_key_leaves_the_others() {
        let manager = Mutex::new(FakeModel::with(&[("a", OLD), ("b", OTHER)]));
        let generations = Generations::new();

        assert!(unload(&manager, &generations, Some("a"), Duration::from_secs(5)).await);
        assert!(!unload(&manager, &generations, Some("a"), Duration::from_secs(5)).await);

        assert_eq!(manager.lock().await.only(), Some(PathBuf::from(OTHER)));
        assert!(!generations.is_draining().await);
    }
}
