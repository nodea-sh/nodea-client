//! The llama.cpp context settings that follow from how a model was loaded:
//! CPU threads and the KV cache type. Flash attention is left at llama.cpp's
//! default, `Auto`, which turns it on wherever the device supports it.

use crate::types::{KvCacheType, LoadOptions};
use llama_cpp_4::context::params::LlamaContextParams;
use llama_cpp_4::model::LlamaModel;
use llama_cpp_4::quantize::GgmlType;

#[derive(Clone, Copy, Debug)]
pub(super) struct ContextSettings {
    /// Every layer of the loaded model runs on a GPU.
    all_on_gpu: bool,
    kv_cache: KvCacheType,
}

impl ContextSettings {
    pub(super) fn new(model: &LlamaModel, options: &LoadOptions) -> Self {
        let n_layer = u32::try_from(model.n_layer()).unwrap_or(u32::MAX);
        Self {
            all_on_gpu: llama_cpp_4::supports_gpu_offload() && options.n_gpu_layers >= n_layer,
            kv_cache: options.kv_cache,
        }
    }

    pub(super) fn apply(&self, params: LlamaContextParams) -> LlamaContextParams {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let physical = sysinfo::System::physical_core_count().unwrap_or(logical);
        let (decode, batch) = thread_counts(self.all_on_gpu, physical, logical);
        let kv = match self.kv_cache {
            KvCacheType::F16 => GgmlType::F16,
            KvCacheType::Q8_0 => GgmlType::Q8_0,
        };
        params
            .with_n_threads(decode)
            .with_n_threads_batch(batch)
            .with_cache_type_k(kv)
            .with_cache_type_v(kv)
    }
}

/// Threads for one-token decode steps and for prompt batches. Decode is
/// memory-bound, so SMT siblings only add contention; prompt batches are
/// compute-bound and use every core. With every layer on the GPU the CPU only
/// feeds it, and two threads leave the machine to whoever is using it.
fn thread_counts(all_on_gpu: bool, physical: usize, logical: usize) -> (i32, i32) {
    let physical = physical.clamp(1, logical.max(1));
    let (decode, batch) = if all_on_gpu {
        (physical.min(2), physical)
    } else {
        (physical, logical.max(1))
    };
    (decode as i32, batch as i32)
}

#[cfg(test)]
mod tests {
    use super::thread_counts;

    #[test]
    fn cpu_decode_uses_physical_cores_and_batches_use_all() {
        assert_eq!(thread_counts(false, 8, 16), (8, 16));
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
