//! Libraries llama-cpp-sys-4's build leaves unlinked.
//!
//! With the `cuda` feature: the CUDA runtime and cuBLAS that llama.cpp's CUDA
//! backend calls. The sys crate turns the backend on (GGML_CUDA) but emits no
//! link lines for it, so the final link fails on `cudaMalloc`, `cublasCreate`
//! and the like. Linked from the toolkit the sys crate found (CUDA_PATH,
//! CUDA_HOME or /usr/local/cuda); `libcuda` comes from the toolkit's stubs, as
//! the driver provides the real one at run time. When there is no toolkit the
//! sys crate builds without CUDA, and nothing is linked here either. NCCL too
//! when ggml's CMake found and used it (GGML_CUDA_NCCL, on by default), read
//! from the sys crate's CMake cache under the target dir.
//!
//! Windows (MSVC) only: link the cpp-httplib library llama.cpp's build made.
//!
//! llama-cpp-sys-4 0.11.0 builds llama.cpp's `common` library, which links
//! cpp-httplib privately for its model-download code, but it only links the
//! libraries CMake *installs*, and cpp-httplib stays in the build tree. The
//! GNU and Apple linkers drop common's unused download objects, so this only
//! breaks MSVC, as LNK1120 on `httplib::Client` symbols. We never call that
//! code; it just has to resolve.
//!
//! The sys crate puts its CMake tree under `%LOCALAPPDATA%\llcb\<hash>` (its
//! MAX_PATH workaround), keyed by a hash we cannot reproduce, so this takes the
//! most recently built `cpp-httplib.lib` there. Cargo runs this script after
//! the sys crate's (it declares `links = "llama"`), so that is the one just
//! built. Delete this file once the sys crate links cpp-httplib itself.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        link_cuda();
    }
    if !std::env::var("TARGET")
        .unwrap_or_default()
        .contains("windows-msvc")
    {
        return;
    }

    let base = ["LOCALAPPDATA", "TEMP", "TMP"]
        .iter()
        .find_map(|var| std::env::var_os(var).map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("C:\\Temp"));

    let mut newest: Option<(SystemTime, PathBuf)> = None;
    if let Ok(builds) = std::fs::read_dir(base.join("llcb")) {
        for build in builds.flatten() {
            let vendor = build
                .path()
                .join("build")
                .join("vendor")
                .join("cpp-httplib");
            find_lib(&vendor, &mut newest);
        }
    }

    match newest {
        Some((_, lib)) => {
            let dir = lib.parent().unwrap();
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=static=cpp-httplib");
            // cpp-httplib's own system dependency.
            println!("cargo:rustc-link-lib=ws2_32");
        }
        None => println!(
            "cargo:warning=no cpp-httplib.lib under {}; linking may fail with LNK1120",
            base.join("llcb").display()
        ),
    }
}

fn link_cuda() {
    for var in ["CUDA_PATH", "CUDA_HOME"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let Some(root) = ["CUDA_PATH", "CUDA_HOME"]
        .iter()
        .find_map(|var| std::env::var_os(var).map(PathBuf::from))
        .or_else(|| Some(PathBuf::from("/usr/local/cuda")))
        .filter(|root| root.exists())
    else {
        return;
    };
    let lib = [root.join("lib64"), root.join("lib").join("x64")]
        .into_iter()
        .find(|dir| dir.exists());
    let Some(lib) = lib else {
        println!(
            "cargo:warning=no lib64 under {}; CUDA libraries not linked",
            root.display()
        );
        return;
    };
    println!("cargo:rustc-link-search=native={}", lib.display());
    if lib.join("stubs").exists() {
        println!(
            "cargo:rustc-link-search=native={}",
            lib.join("stubs").display()
        );
    }
    for name in ["cudart", "cublas", "cublasLt", "cuda"] {
        println!("cargo:rustc-link-lib={name}");
    }
    if let Some(nccl) = cmake_nccl_library() {
        if let Some(dir) = nccl.parent() {
            println!("cargo:rustc-link-search=native={}", dir.display());
        }
        println!("cargo:rustc-link-lib=nccl");
    }
}

/// The NCCL library ggml-cuda linked, from the newest CMake cache the sys
/// crate wrote under `<target dir>/llama-cmake-cache/` (it runs before us).
fn cmake_nccl_library() -> Option<PathBuf> {
    let out = PathBuf::from(std::env::var_os("OUT_DIR")?);
    let caches = out
        .ancestors()
        .map(|dir| dir.join("llama-cmake-cache"))
        .find(|dir| dir.is_dir())?;
    let mut newest: Option<(SystemTime, PathBuf)> = None;
    for build in std::fs::read_dir(caches).ok()?.flatten() {
        let cache = build.path().join("build").join("CMakeCache.txt");
        if let Ok(modified) = cache.metadata().and_then(|m| m.modified()) {
            if newest.as_ref().is_none_or(|(t, _)| modified > *t) {
                newest = Some((modified, cache));
            }
        }
    }
    let text = std::fs::read_to_string(newest?.1).ok()?;
    let value = |key: &str| {
        text.lines().find_map(|line| {
            line.strip_prefix(key)?
                .split_once('=')
                .map(|(_, v)| v.trim().to_string())
        })
    };
    if !value("GGML_CUDA_NCCL:").is_some_and(|v| v.eq_ignore_ascii_case("ON")) {
        return None;
    }
    value("NCCL_LIBRARY:")
        .map(PathBuf::from)
        .filter(|lib| lib.exists())
}

fn find_lib(dir: &Path, newest: &mut Option<(SystemTime, PathBuf)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            find_lib(&path, newest);
        } else if path
            .file_name()
            .is_some_and(|n| n.eq_ignore_ascii_case("cpp-httplib.lib"))
        {
            let modified = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            if newest.as_ref().is_none_or(|(t, _)| modified > *t) {
                *newest = Some((modified, path));
            }
        }
    }
}
