//! Prototype: pipeline-parallel inference. One model is split by layer range
//! across node processes, and a thin orchestrator relays hidden states
//! between them.

pub mod gguf;
pub mod log;
pub mod stage;

/// Generated from `protos/pipeline.proto`.
pub mod proto {
    tonic::include_proto!("nodea.pipeline.v1");

    use prost::Message;
    use serde_json::{json, Value};

    /// What a message log line shows: type, session, step and encoded size,
    /// never the payload.
    pub fn summary(kind: &str, session: &str, step: u32, bytes: usize) -> Value {
        json!({ "type": kind, "session": session, "step": step, "bytes": bytes })
    }

    impl NodeMsg {
        pub fn summary(&self) -> Value {
            use node_msg::Msg;
            let bytes = self.encoded_len();
            match &self.msg {
                Some(Msg::Hello(_)) => summary("Hello", "", 0, bytes),
                Some(Msg::ModelInfo(_)) => summary("ModelInfo", "", 0, bytes),
                Some(Msg::ShardStatus(_)) => summary("ShardStatus", "", 0, bytes),
                Some(Msg::ForwardResult(r)) => {
                    summary("ForwardResult", &r.session_id, r.step, bytes)
                }
                None => summary("Empty", "", 0, bytes),
            }
        }
    }

    impl OrchMsg {
        pub fn summary(&self) -> Value {
            use orch_msg::Msg;
            let bytes = self.encoded_len();
            match &self.msg {
                Some(Msg::DescribeModel(_)) => summary("DescribeModel", "", 0, bytes),
                Some(Msg::LoadShard(_)) => summary("LoadShard", "", 0, bytes),
                Some(Msg::Forward(f)) => summary("Forward", &f.session_id, f.step, bytes),
                Some(Msg::EndSession(e)) => summary("EndSession", &e.session_id, 0, bytes),
                None => summary("Empty", "", 0, bytes),
            }
        }
    }
}

use llama_cpp_4::llama_backend::LlamaBackend;
use llama_cpp_4::model::params::LlamaModelParams;
use llama_cpp_4::model::{LlamaBackendDeviceType, LlamaModel};
use std::ffi::{c_char, c_void, CStr};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// llama.cpp must be initialised exactly once per process.
pub fn backend() -> &'static LlamaBackend {
    static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();
    BACKEND.get_or_init(|| {
        install_log_callback();
        LlamaBackend::init().expect("llama.cpp backend was initialised twice")
    })
}

/// llama.cpp's own log on stderr: warnings and errors (it reports why a load
/// failed only there), everything with `NODEA_LLAMA_LOG=1`.
fn install_log_callback() {
    const WARN: u32 = 3; // GGML_LOG_LEVEL_WARN
    const CONT: u32 = 5;
    static VERBOSE: OnceLock<bool> = OnceLock::new();
    static LAST_LEVEL: std::sync::Mutex<u32> = std::sync::Mutex::new(0);

    #[allow(clippy::unnecessary_cast)]
    unsafe extern "C" fn log(
        level: llama_cpp_sys_4::ggml_log_level,
        text: *const c_char,
        _: *mut c_void,
    ) {
        if text.is_null() {
            return;
        }
        let mut last = LAST_LEVEL.lock().unwrap_or_else(|e| e.into_inner());
        let level = match level as u32 {
            CONT => *last,
            level => level,
        };
        *last = level;
        if level >= WARN || *VERBOSE.get_or_init(|| std::env::var_os("NODEA_LLAMA_LOG").is_some()) {
            // SAFETY: llama.cpp passes a NUL-terminated string valid for the call.
            eprint!("{}", unsafe { CStr::from_ptr(text) }.to_string_lossy());
        }
    }

    // SAFETY: `log` lives for the whole process and touches only statics.
    unsafe { llama_cpp_sys_4::llama_log_set(Some(log), std::ptr::null_mut()) }
}

/// Load a GGUF with every layer on the GPU. On macOS that must be Metal: a
/// model that lands on the CPU only is an error, so a run never falls back to
/// the CPU unnoticed. Elsewhere (CI) there is no GPU build and it runs on the
/// CPU.
pub fn load_model(path: &Path) -> Result<LlamaModel, String> {
    let params = LlamaModelParams::default().with_n_gpu_layers(u32::MAX);
    let model = LlamaModel::load_from_file(backend(), path, &params)
        .map_err(|e| format!("could not load {}: {e}", path.display()))?;
    if cfg!(target_os = "macos") && !on_gpu(&model) {
        return Err(format!(
            "{} loaded without a GPU device (devices: {:?})",
            path.display(),
            device_names(&model)
        ));
    }
    Ok(model)
}

fn on_gpu(model: &LlamaModel) -> bool {
    model.devices().any(|d| {
        matches!(
            d.device_type(),
            LlamaBackendDeviceType::Gpu | LlamaBackendDeviceType::IntegratedGpu
        )
    })
}

/// The devices the model's layers are on, e.g. `["MTL0"]`.
pub fn device_names(model: &LlamaModel) -> Vec<String> {
    model
        .devices()
        .map(|d| d.name().unwrap_or("?").to_string())
        .collect()
}

/// The pinned test model `name`, or `None` (after printing SKIP) when it has
/// not been fetched. `NODEA_REQUIRE_TEST_MODELS=1` makes a missing model a
/// panic instead, as in nodea-inference.
pub fn pinned_model(name: &str) -> Option<PathBuf> {
    let model = nodea_inference::test_models::get(name)
        .unwrap_or_else(|| panic!("unknown test model {name:?}"));
    let path = model.path();
    if path.exists() {
        return Some(path);
    }
    if std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1") {
        panic!(
            "test model {name} is missing at {}. Run: make fetch-test-models ONLY={name}",
            path.display()
        );
    }
    let test = std::thread::current().name().unwrap_or("?").to_string();
    eprintln!("SKIP {test}: model {name} not fetched");
    None
}
