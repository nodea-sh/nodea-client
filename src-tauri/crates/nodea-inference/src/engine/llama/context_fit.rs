//! How large a context a whole model loads with.
//!
//! The node picks the largest context that fits, up to the model's trained
//! context, and never below a floor (8,192 in the app):
//!
//! - **free memory:** llama.cpp's own fit (`common_fit_params`), starting from
//!   the trained context and shrinking until weights, KV cache and compute
//!   buffers fit the device's free memory with a 1 GiB margin, GPU layers
//!   pinned;
//! - **the budget:** the same figure the backend plans with
//!   (`0.8 × min(accelerator, total)`, `memory::budget_mb`), so a node never
//!   takes more than the scheduler thinks it has, and the user's other apps
//!   keep their share.
//!
//! Neither estimate allocates anything: both read the GGUF with `no_alloc`.

use super::context::ContextSettings;
use super::logits_source::context_params;
use crate::types::{ContextSize, KvCacheType};
use llama_cpp_4::fit::{fit_params, get_device_memory_data, FitParams, FitParamsError};
use llama_cpp_4::llama_backend::LlamaBackend;
use llama_cpp_4::model::params::LlamaModelParams;
use std::path::Path;
use std::sync::Mutex;

/// One estimate at a time. llama.cpp's fit swaps the process-wide logger for
/// one that points at its own stack frame and restores what it found
/// afterwards: two at once can restore a pointer to a frame already gone, and
/// the next log line crashes the process.
pub(super) static ESTIMATE: Mutex<()> = Mutex::new(());

/// Contexts are chosen in whole multiples of this, so a few bytes of free
/// memory more or less do not change what a node reports.
const GRANULE: u32 = 256;

/// A resolved context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Fitted {
    pub n_ctx: u32,
    /// False when free memory or the budget cannot hold even the floor: the
    /// context is the floor all the same, and its load may fail.
    pub holds_floor: bool,
}

impl Fitted {
    fn sure(n_ctx: u32) -> Self {
        Self {
            n_ctx,
            holds_floor: true,
        }
    }
}

/// The context `size` resolves to for the model at `path`, whose trained
/// context is `n_ctx_train` (0 when the model does not say).
pub(super) fn resolve(
    backend: &LlamaBackend,
    path: &Path,
    n_gpu_layers: u32,
    size: ContextSize,
    n_ctx_train: u32,
    settings: &ContextSettings,
) -> Fitted {
    let (min, budget_mb) = match size {
        ContextSize::Fixed(n) => return Fitted::sure(clamp_to_trained(n, n_ctx_train)),
        ContextSize::Fit { min, budget_mb } => (min, budget_mb),
    };
    if n_ctx_train <= min {
        // Nothing to fit: the floor is already all the model was trained on.
        return Fitted::sure(clamp_to_trained(min, n_ctx_train));
    }

    let (free, budget) = {
        let _one_at_a_time = ESTIMATE.lock().unwrap_or_else(|e| e.into_inner());
        let free = fit_free(backend, path, n_gpu_layers, min, n_ctx_train, settings);
        let budget =
            budget_mb.and_then(|mb| fit_budget(path, n_gpu_layers, mb, min, n_ctx_train, settings));
        (free, budget)
    };
    let chosen = choose_context(free, budget, min, n_ctx_train);
    eprintln!(
        "Context: {chosen} tokens (free memory fits {}, budget fits {}, trained {n_ctx_train}, floor {min})",
        describe(free),
        describe(budget)
    );
    Fitted {
        n_ctx: chosen,
        holds_floor: free != Some(0) && budget != Some(0),
    }
}

fn describe(fit: Option<u32>) -> String {
    fit.map_or_else(|| "unknown".to_string(), |n| n.to_string())
}

/// The largest context llama.cpp says fits free memory, or None when it
/// cannot estimate. 0 when not even `min` fits.
fn fit_free(
    backend: &LlamaBackend,
    path: &Path,
    n_gpu_layers: u32,
    min: u32,
    n_ctx_train: u32,
    settings: &ContextSettings,
) -> Option<u32> {
    let request = FitParams::default()
        .with_model_params(LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers))
        .with_context_params(context_params(None, settings))
        .with_n_ctx_min(min)
        .with_log_level(llama_cpp_sys_4::GGML_LOG_LEVEL_ERROR);
    match fit_params(backend, path, request) {
        // An n_ctx llama.cpp left at 0 means it did not need to shrink it: the
        // trained context fits.
        Ok(fitted) => Some(
            fitted
                .context_params
                .n_ctx()
                .map_or(n_ctx_train, |n| n.get()),
        ),
        Err(FitParamsError::CouldNotFit) => Some(0),
        Err(error) => {
            eprintln!("Could not estimate the context that fits free memory: {error}");
            None
        }
    }
}

/// The largest context whose weights, KV cache and compute buffers stay
/// within `budget_mb`, from llama.cpp's own memory projection. None when it
/// cannot project.
fn fit_budget(
    path: &Path,
    n_gpu_layers: u32,
    budget_mb: u32,
    min: u32,
    n_ctx_train: u32,
    settings: &ContextSettings,
) -> Option<u32> {
    let model_params = LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers);
    let used = |n_ctx: u32| -> Option<u64> {
        let report = get_device_memory_data(
            path,
            &model_params,
            &context_params(Some(n_ctx), settings),
            llama_cpp_sys_4::GGML_LOG_LEVEL_ERROR,
        )
        .map_err(|error| eprintln!("Could not project memory at {n_ctx} tokens: {error}"))
        .ok()?;
        Some(report.entries.iter().map(|e| e.used() as u64).sum())
    };
    let budget = u64::from(budget_mb) * 1024 * 1024;
    let used_at_min = used(min)?;
    if used_at_min >= budget {
        // Not even the floor.
        return Some(0);
    }
    let probe = min.saturating_mul(2).min(n_ctx_train);
    within_budget(
        budget,
        min,
        used_at_min,
        probe,
        used(probe)?,
        n_ctx_train,
        used,
    )
}

/// The context a loaded model resizes to for `budget_mb`: the largest that
/// fits it by llama.cpp's projection, within `[min, ceiling]` (the context it
/// loaded with), in whole `GRANULE`s; None when it cannot project. Free
/// memory is not asked: a shrink
/// frees memory, and a regrow only gives back what the model held at load.
pub(super) fn resize_target(
    path: &Path,
    n_gpu_layers: u32,
    budget_mb: u32,
    min: u32,
    ceiling: u32,
    settings: &ContextSettings,
) -> Option<u32> {
    let budget = {
        let _one_at_a_time = ESTIMATE.lock().unwrap_or_else(|e| e.into_inner());
        fit_budget(path, n_gpu_layers, budget_mb, min, ceiling, settings)
    }?;
    Some(choose_context(Some(ceiling), Some(budget), min, ceiling))
}

/// What llama.cpp projects the model at `path` takes at `n_ctx` tokens:
/// weights, KV cache and compute buffers, in MB. None when it cannot project.
pub(super) fn projected_mb(
    path: &Path,
    n_gpu_layers: u32,
    n_ctx: u32,
    settings: &ContextSettings,
) -> Option<u32> {
    let _one_at_a_time = ESTIMATE.lock().unwrap_or_else(|e| e.into_inner());
    let report = get_device_memory_data(
        path,
        &LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers),
        &context_params(Some(n_ctx), settings),
        llama_cpp_sys_4::GGML_LOG_LEVEL_ERROR,
    )
    .map_err(|error| eprintln!("Could not project memory at {n_ctx} tokens: {error}"))
    .ok()?;
    let bytes: u64 = report.entries.iter().map(|e| e.used() as u64).sum();
    Some(crate::memory::bytes_to_mb(bytes))
}

/// Solve `used(n) <= budget` for the largest `n` in `[min, n_ctx_train]`.
/// Memory grows linearly with the context (the KV cache), so two projections
/// give the line; the answer is then checked against a real projection and
/// stepped down if the compute buffers grew faster than the line said.
fn within_budget(
    budget: u64,
    min: u32,
    used_at_min: u64,
    probe: u32,
    used_at_probe: u64,
    n_ctx_train: u32,
    mut used: impl FnMut(u32) -> Option<u64>,
) -> Option<u32> {
    if used_at_min >= budget {
        return Some(min);
    }
    if probe <= min || used_at_probe <= used_at_min {
        return Some(n_ctx_train);
    }
    let per_token = (used_at_probe - used_at_min) as f64 / f64::from(probe - min);
    let extra = ((budget - used_at_min) as f64 / per_token) as u64;
    let mut candidate = (u64::from(min) + extra).min(u64::from(n_ctx_train)) as u32;
    for _ in 0..4 {
        if candidate <= min || used(candidate)? <= budget {
            return Some(candidate.max(min));
        }
        candidate -= candidate / 16;
    }
    Some(min)
}

/// Combine the two estimates into the context to load with.
///
/// - `free` None means llama.cpp could not estimate: the floor, as before
///   contexts were fitted.
/// - `budget` None means no budget was given, or it could not be projected.
/// - Never more than the trained context, never less than the floor (or the
///   trained context, when that is smaller), in whole `GRANULE`s.
pub(super) fn choose_context(
    free: Option<u32>,
    budget: Option<u32>,
    min: u32,
    n_ctx_train: u32,
) -> u32 {
    let ceiling = if n_ctx_train > 0 { n_ctx_train } else { min };
    let floor = min.min(ceiling);
    let Some(free) = free else {
        return floor;
    };
    let fitted = free.min(budget.unwrap_or(u32::MAX)).min(ceiling);
    let rounded = if fitted == ceiling {
        fitted
    } else {
        fitted / GRANULE * GRANULE
    };
    rounded.max(floor)
}

/// The cache type and context a load with `settings` gets, `fit` giving the
/// context for one type. `Auto` is `F16`, which decodes faster, unless F16
/// cannot hold the trained context (`n_ctx_train`, 0 when the model does not
/// say) and Q8_0 holds more, or F16 cannot hold the floor and Q8_0 can.
pub(super) fn choose_kv_cache(
    settings: ContextSettings,
    n_ctx_train: u32,
    fit: impl Fn(&ContextSettings) -> Fitted,
) -> (ContextSettings, u32) {
    if settings.kv_cache() != KvCacheType::Auto {
        let n_ctx = fit(&settings).n_ctx;
        return (settings, n_ctx);
    }
    let f16 = settings.with_kv_cache(KvCacheType::F16);
    let f16_fit = fit(&f16);
    if f16_fit.holds_floor && (n_ctx_train == 0 || f16_fit.n_ctx >= n_ctx_train) {
        return (f16, f16_fit.n_ctx);
    }
    let q8_0 = settings.with_kv_cache(KvCacheType::Q8_0);
    let q8_0_fit = fit(&q8_0);
    let more = q8_0_fit.n_ctx > f16_fit.n_ctx;
    let only_q8_0_holds_the_floor = !f16_fit.holds_floor && q8_0_fit.holds_floor;
    if more || only_q8_0_holds_the_floor {
        eprintln!(
            "An F16 KV cache fits {} tokens of context{}, Q8_0 {}: using Q8_0",
            f16_fit.n_ctx,
            if f16_fit.holds_floor {
                ""
            } else {
                " (not in memory)"
            },
            q8_0_fit.n_ctx
        );
        (q8_0, q8_0_fit.n_ctx)
    } else {
        (f16, f16_fit.n_ctx)
    }
}

/// Never more than the model was trained on (0 means it does not say).
pub(super) fn clamp_to_trained(n_ctx: u32, n_ctx_train: u32) -> u32 {
    if n_ctx_train > 0 {
        n_ctx.min(n_ctx_train)
    } else {
        n_ctx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(kv_cache: KvCacheType) -> ContextSettings {
        ContextSettings::for_estimate(&crate::types::LoadOptions {
            kv_cache,
            ..Default::default()
        })
        .with_kv_cache(kv_cache)
    }

    /// A fit where Q8_0 holds `q8_0` tokens and F16 `f16`, both in memory.
    fn fit(f16: u32, q8_0: u32) -> impl Fn(&ContextSettings) -> Fitted {
        move |s| match s.kv_cache() {
            KvCacheType::Q8_0 => Fitted::sure(q8_0),
            _ => Fitted::sure(f16),
        }
    }

    fn chosen(kv_cache: KvCacheType, n_ctx_train: u32, f16: u32, q8_0: u32) -> (KvCacheType, u32) {
        let (s, n_ctx) = choose_kv_cache(settings(kv_cache), n_ctx_train, fit(f16, q8_0));
        (s.kv_cache(), n_ctx)
    }

    #[test]
    fn auto_is_f16_when_f16_holds_the_trained_context() {
        assert_eq!(
            chosen(KvCacheType::Auto, 32_768, 32_768, 32_768),
            (KvCacheType::F16, 32_768)
        );
    }

    #[test]
    fn auto_is_q8_0_when_only_q8_0_holds_more() {
        assert_eq!(
            chosen(KvCacheType::Auto, 131_072, 40_960, 81_920),
            (KvCacheType::Q8_0, 81_920)
        );
        // Both stuck at the floor: Q8_0 buys nothing.
        assert_eq!(
            chosen(KvCacheType::Auto, 131_072, 8192, 8192),
            (KvCacheType::F16, 8192)
        );
    }

    #[test]
    fn auto_is_q8_0_when_only_q8_0_holds_the_floor() {
        let at_floor = |f16_holds: bool, q8_0_holds: bool| {
            move |s: &ContextSettings| Fitted {
                n_ctx: 8192,
                holds_floor: match s.kv_cache() {
                    KvCacheType::Q8_0 => q8_0_holds,
                    _ => f16_holds,
                },
            }
        };
        let kv = |f16_holds, q8_0_holds| {
            choose_kv_cache(
                settings(KvCacheType::Auto),
                131_072,
                at_floor(f16_holds, q8_0_holds),
            )
            .0
            .kv_cache()
        };
        assert_eq!(kv(false, true), KvCacheType::Q8_0);
        // Neither holds it: F16, which a failed load does not retry.
        assert_eq!(kv(false, false), KvCacheType::F16);
        assert_eq!(kv(true, true), KvCacheType::F16);
        // The model does not say its context: the same rule.
        let unknown = choose_kv_cache(settings(KvCacheType::Auto), 0, at_floor(false, true));
        assert_eq!(unknown.0.kv_cache(), KvCacheType::Q8_0);
    }

    #[test]
    fn auto_is_f16_when_the_model_does_not_say_its_context() {
        assert_eq!(
            chosen(KvCacheType::Auto, 0, 8192, 8192),
            (KvCacheType::F16, 8192)
        );
    }

    #[test]
    fn an_explicit_type_is_kept() {
        assert_eq!(
            chosen(KvCacheType::Q8_0, 32_768, 32_768, 32_768),
            (KvCacheType::Q8_0, 32_768)
        );
        assert_eq!(
            chosen(KvCacheType::F16, 131_072, 40_960, 81_920),
            (KvCacheType::F16, 40_960)
        );
    }

    #[test]
    fn the_smaller_of_the_two_estimates_wins() {
        assert_eq!(
            choose_context(Some(60_000), Some(40_000), 8192, 131_072),
            39_936
        );
        assert_eq!(
            choose_context(Some(20_000), Some(40_000), 8192, 131_072),
            19_968
        );
    }

    #[test]
    fn with_no_budget_free_memory_decides() {
        assert_eq!(choose_context(Some(50_000), None, 8192, 131_072), 49_920);
    }

    #[test]
    fn there_is_no_cap_below_the_trained_context() {
        assert_eq!(
            choose_context(Some(131_072), Some(500_000), 8192, 131_072),
            131_072
        );
    }

    #[test]
    fn the_context_never_exceeds_what_the_model_was_trained_for() {
        assert_eq!(choose_context(Some(200_000), None, 8192, 32_768), 32_768);
        // An odd trained context is kept whole, not rounded below itself.
        assert_eq!(choose_context(Some(200_000), None, 8192, 40_000), 40_000);
    }

    #[test]
    fn too_little_memory_still_gets_the_floor() {
        assert_eq!(choose_context(Some(2048), Some(1024), 8192, 131_072), 8192);
    }

    #[test]
    fn a_failed_estimate_means_the_floor() {
        assert_eq!(choose_context(None, Some(40_000), 8192, 131_072), 8192);
    }

    #[test]
    fn a_model_trained_on_less_than_the_floor_keeps_its_own() {
        assert_eq!(choose_context(Some(50_000), None, 8192, 4096), 4096);
        assert_eq!(choose_context(None, None, 8192, 4096), 4096);
    }

    #[test]
    fn a_model_that_does_not_say_gets_the_floor() {
        assert_eq!(choose_context(Some(50_000), None, 8192, 0), 8192);
    }

    #[test]
    fn clamp_to_trained_respects_an_unknown_trained_context() {
        assert_eq!(clamp_to_trained(32_768, 4096), 4096);
        assert_eq!(clamp_to_trained(8192, 131_072), 8192);
        assert_eq!(clamp_to_trained(8192, 0), 8192);
    }

    /// Linear memory: `base` bytes plus `per_token` per context token.
    fn line(base: u64, per_token: u64) -> impl Fn(u32) -> u64 {
        move |n| base + per_token * u64::from(n)
    }

    #[test]
    fn the_budget_solves_the_line() {
        let used = line(4_000_000_000, 100_000);
        let budget = 8_000_000_000;
        let n = within_budget(
            budget,
            8192,
            used(8192),
            16_384,
            used(16_384),
            131_072,
            |n| Some(used(n)),
        )
        .unwrap();

        assert!(used(n) <= budget);
        assert!(used(n + 256) > budget, "{n} leaves room on the table");
    }

    #[test]
    fn a_budget_with_room_for_everything_allows_the_trained_context() {
        let used = line(1_000_000_000, 1000);
        let n = within_budget(
            100_000_000_000,
            8192,
            used(8192),
            16_384,
            used(16_384),
            32_768,
            |n| Some(used(n)),
        );
        assert_eq!(n, Some(32_768));
    }

    #[test]
    fn a_budget_smaller_than_the_floor_keeps_the_floor() {
        let used = line(9_000_000_000, 100_000);
        let n = within_budget(
            8_000_000_000,
            8192,
            used(8192),
            16_384,
            used(16_384),
            131_072,
            |n| Some(used(n)),
        );
        assert_eq!(n, Some(8192));
    }

    #[test]
    fn growth_faster_than_the_line_is_stepped_down() {
        // The projection at the solved point disagrees with the line: the
        // answer must still be within budget.
        let line_used = line(4_000_000_000, 100_000);
        let real = |n: u32| Some(line_used(n) + u64::from(n.saturating_sub(16_384)) * 20_000);
        let budget = 8_000_000_000;
        let n = within_budget(
            budget,
            8192,
            line_used(8192),
            16_384,
            line_used(16_384),
            131_072,
            real,
        )
        .unwrap();
        assert!(real(n).unwrap() <= budget, "{n}");
    }

    #[test]
    fn a_failed_projection_is_no_budget_estimate() {
        let used = line(4_000_000_000, 100_000);
        let n = within_budget(
            8_000_000_000,
            8192,
            used(8192),
            16_384,
            used(16_384),
            131_072,
            |_| None,
        );
        assert_eq!(n, None);
    }
}
