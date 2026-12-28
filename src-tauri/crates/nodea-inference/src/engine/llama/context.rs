//! The llama.cpp context settings that follow from how a model was loaded:
//! CPU threads and the KV cache type. Flash attention is left at llama.cpp's
//! default, `Auto`, which turns it on wherever the device supports it.

use crate::types::{KvCacheType, LoadOptions};
use llama_cpp_4::context::params::LlamaContextParams;
use llama_cpp_4::model::LlamaModel;
use llama_cpp_4::quantize::GgmlType;

#[derive(Clone, Copy, Debug)]
pub(super) struct ContextSettings {
    decode_threads: i32,
    batch_threads: i32,
    kv_cache: KvCacheType,
}

impl ContextSettings {
    pub(super) fn new(model: &LlamaModel, options: &LoadOptions) -> Self {
        let n_layer = u32::try_from(model.n_layer()).unwrap_or(u32::MAX);
        let all_on_gpu = llama_cpp_4::supports_gpu_offload() && options.n_gpu_layers >= n_layer;
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let physical = performance_cores()
            .or_else(sysinfo::System::physical_core_count)
            .unwrap_or(logical);
        let (decode_threads, batch_threads) = thread_counts(all_on_gpu, physical, logical);
        Self {
            decode_threads,
            batch_threads,
            kv_cache: options.kv_cache,
        }
    }

    pub(super) fn with_kv_cache(self, kv_cache: KvCacheType) -> Self {
        Self { kv_cache, ..self }
    }

    /// For a memory projection before the model is loaded: threads do not
    /// change what a context takes, the KV cache type does. `Auto` projects
    /// `F16`, the larger of the two.
    pub(super) fn for_estimate(options: &LoadOptions) -> Self {
        let kv_cache = match options.kv_cache {
            KvCacheType::Auto => KvCacheType::F16,
            kv_cache => kv_cache,
        };
        Self {
            decode_threads: 1,
            batch_threads: 1,
            kv_cache,
        }
    }

    pub(super) fn kv_cache(&self) -> KvCacheType {
        self.kv_cache
    }

    pub(super) fn apply(&self, params: LlamaContextParams) -> LlamaContextParams {
        let kv = match self.kv_cache {
            KvCacheType::F16 | KvCacheType::Auto => GgmlType::F16,
            KvCacheType::Q8_0 => GgmlType::Q8_0,
        };
        params
            .with_n_threads(self.decode_threads)
            .with_n_threads_batch(self.batch_threads)
            .with_cache_type_k(kv)
            .with_cache_type_v(kv)
    }
}

/// Physical performance cores, on a chip that also has efficiency cores.
/// Those are slow enough that a thread on one holds back every step.
#[cfg(target_os = "macos")]
fn performance_cores() -> Option<usize> {
    let mut cores: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>();
    // SAFETY: the name is NUL-terminated and `cores`/`len` describe a c_int.
    let status = unsafe {
        libc::sysctlbyname(
            c"hw.perflevel0.physicalcpu".as_ptr(),
            (&mut cores as *mut libc::c_int).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (status == 0 && cores > 0).then_some(cores as usize)
}

#[cfg(not(target_os = "macos"))]
fn performance_cores() -> Option<usize> {
    None
}

/// Threads for one-token decode steps and for prompt batches: one per
/// physical performance core. Every step waits for its slowest thread, so an
/// SMT sibling or an efficiency core slows the whole step down, for decode
/// and prompts alike. With every layer on the GPU the CPU only feeds it, and
/// two decode threads leave the machine to whoever is using it.
fn thread_counts(all_on_gpu: bool, physical: usize, logical: usize) -> (i32, i32) {
    let physical = physical.clamp(1, logical.max(1)) as i32;
    let decode = if all_on_gpu {
        physical.min(2)
    } else {
        physical
    };
    (decode, physical)
}

#[cfg(test)]
mod tests {
    use super::thread_counts;

    #[test]
    #[cfg(target_os = "macos")]
    fn a_mac_reports_its_performance_cores() {
        let all = std::thread::available_parallelism().unwrap().get();
        let performance = super::performance_cores().expect("macOS reports hw.perflevel0");
        assert!((1..=all).contains(&performance), "{performance} of {all}");
    }

    #[test]
    fn cpu_decode_and_batches_use_physical_cores() {
        assert_eq!(thread_counts(false, 8, 16), (8, 8));
    }

    #[test]
    fn gpu_offload_keeps_two_decode_threads() {
        assert_eq!(thread_counts(true, 8, 16), (2, 8));
        assert_eq!(thread_counts(true, 1, 1), (1, 1));
    }

    #[test]
    fn a_bad_core_count_never_yields_zero_threads() {
        assert_eq!(thread_counts(false, 0, 0), (1, 1));
        assert_eq!(thread_counts(false, 32, 8), (8, 8));
    }
}
