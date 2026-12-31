//! What this node reports about its memory in the DeviceIdentity handshake.
//!
//! The backend derives the budget a model must fit in from these three figures;
//! this module only measures honestly.
//!
//! - `total_memory_mb` / `available_memory_mb` come from `sysinfo` on every
//!   platform. On Windows `sysinfo` reads them with `GlobalMemoryStatusEx`
//!   (and reports free memory as "available" there); on Linux from
//!   `/proc/meminfo` (`MemTotal` / `MemAvailable`); on macOS from the kernel's
//!   page counts (see `available_bytes`).
//! - `accelerator_memory_mb` is the inference backend's own ceiling, the only
//!   figure that needs a per-platform probe:
//!   - macOS: Metal `recommendedMaxWorkingSetSize` - the GPU's share of
//!     unified memory on Apple Silicon, or the dGPU's VRAM on Intel + AMD.
//!   - Linux and Windows with the `vulkan` feature (the release builds), or
//!     Linux with the `cuda` feature: the total memory of the largest GPU ggml
//!     found, from llama.cpp's own device list - a discrete GPU if there is
//!     one, else an integrated one. `None` when there is no usable device,
//!     because llama.cpp then runs on the CPU.
//!   - CPU-only builds (dev, CI): `None`. Inference runs on the CPU and system
//!     RAM binds; reporting VRAM there would size the node for memory it
//!     cannot use.
//!
//! CI runs on Linux without a GPU, so the GPU branches need a real check on
//! each platform (the manual release checklist).

/// Memory figures in megabytes, as sent in `DeviceIdentity` fields 8-10.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryReport {
    pub total_memory_mb: u32,
    pub available_memory_mb: u32,
    pub accelerator_memory_mb: Option<u32>,
}

pub fn probe() -> MemoryReport {
    let mut system = sysinfo::System::new();
    system.refresh_memory();

    MemoryReport {
        total_memory_mb: bytes_to_mb(system.total_memory()),
        available_memory_mb: bytes_to_mb(available_bytes(&system)),
        accelerator_memory_mb: accelerator_memory_bytes().map(bytes_to_mb),
    }
}

/// The memory a program could take now without swapping. Linux and Windows:
/// `sysinfo`'s own figure. macOS: what is not in active, wired, compressed or
/// speculative pages. `sysinfo`'s figure there takes the compressor's pages
/// off the free and inactive ones, which never held them, and so falls to 0 on
/// a Mac in ordinary use.
fn available_bytes(system: &sysinfo::System) -> u64 {
    system.total_memory().saturating_sub(system.used_memory())
}

/// The share of its memory a node gives a model, as the backend plans it:
/// 0.8 of the accelerator's ceiling, or of total RAM when there is no
/// accelerator or it claims more than the machine has.
pub fn budget_mb(report: &MemoryReport) -> u32 {
    let source = report
        .accelerator_memory_mb
        .unwrap_or(report.total_memory_mb)
        .min(report.total_memory_mb);
    (u64::from(source) * 4 / 5) as u32
}

/// Whole megabytes, saturating rather than wrapping past `u32::MAX` MB.
pub fn bytes_to_mb(bytes: u64) -> u32 {
    u32::try_from(bytes / 1024 / 1024).unwrap_or(u32::MAX)
}

#[cfg(target_os = "macos")]
fn accelerator_memory_bytes() -> Option<u64> {
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};

    // None when no Metal device can be created (e.g. a non-interactive
    // process); the backend then falls back to total RAM.
    MTLCreateSystemDefaultDevice()
        .map(|device| device.recommendedMaxWorkingSetSize())
        .filter(|bytes| *bytes > 0)
}

#[cfg(all(not(target_os = "macos"), any(feature = "vulkan", feature = "cuda")))]
fn accelerator_memory_bytes() -> Option<u64> {
    use llama_cpp_sys_4::{
        ggml_backend_dev_count, ggml_backend_dev_get, ggml_backend_dev_memory,
        ggml_backend_dev_type, GGML_BACKEND_DEVICE_TYPE_GPU, GGML_BACKEND_DEVICE_TYPE_IGPU,
    };

    let mut discrete = 0u64;
    let mut integrated = 0u64;
    // SAFETY: the device list is ggml's static registry; every index below
    // `ggml_backend_dev_count()` is a valid device, and the out-pointers are
    // stack locals.
    unsafe {
        for i in 0..ggml_backend_dev_count() {
            let device = ggml_backend_dev_get(i);
            if device.is_null() {
                continue;
            }
            let (mut free, mut total) = (0usize, 0usize);
            ggml_backend_dev_memory(device, &mut free, &mut total);
            // The enum's integer type differs by platform.
            #[allow(clippy::unnecessary_cast)]
            match ggml_backend_dev_type(device) as u32 {
                kind if kind == GGML_BACKEND_DEVICE_TYPE_GPU as u32 => {
                    discrete = discrete.max(total as u64)
                }
                kind if kind == GGML_BACKEND_DEVICE_TYPE_IGPU as u32 => {
                    integrated = integrated.max(total as u64)
                }
                _ => {}
            }
        }
    }
    [discrete, integrated].into_iter().find(|bytes| *bytes > 0)
}

#[cfg(all(
    not(target_os = "macos"),
    not(any(feature = "vulkan", feature = "cuda"))
))]
fn accelerator_memory_bytes() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    fn report(total: u32, accelerator: Option<u32>) -> MemoryReport {
        MemoryReport {
            total_memory_mb: total,
            available_memory_mb: total / 2,
            accelerator_memory_mb: accelerator,
        }
    }

    #[test]
    fn the_budget_is_four_fifths_of_the_accelerator() {
        assert_eq!(budget_mb(&report(36_864, Some(27_648))), 22_118);
    }

    #[test]
    fn without_an_accelerator_the_budget_is_four_fifths_of_ram() {
        assert_eq!(budget_mb(&report(16_000, None)), 12_800);
    }

    #[test]
    fn an_accelerator_larger_than_ram_is_capped_at_ram() {
        assert_eq!(budget_mb(&report(16_000, Some(24_000))), 12_800);
    }

    use super::*;

    const MB: u64 = 1024 * 1024;

    #[test]
    fn bytes_to_mb_truncates_to_whole_megabytes() {
        assert_eq!(bytes_to_mb(16 * 1024 * MB), 16384);
        assert_eq!(bytes_to_mb(MB - 1), 0);
        assert_eq!(bytes_to_mb(MB + MB / 2), 1);
    }

    #[test]
    fn bytes_to_mb_saturates_instead_of_wrapping() {
        assert_eq!(bytes_to_mb(u64::MAX), u32::MAX);
    }

    #[test]
    fn probe_reports_real_system_memory() {
        let report = probe();

        assert!(report.total_memory_mb > 0, "{report:?}");
        assert!(report.available_memory_mb > 0, "{report:?}");
        assert!(
            report.available_memory_mb <= report.total_memory_mb,
            "{report:?}"
        );
    }

    /// Free and inactive pages are available, however many the compressor
    /// holds.
    #[cfg(target_os = "macos")]
    #[test]
    fn macos_available_memory_counts_the_free_and_inactive_pages() {
        let output = std::process::Command::new("vm_stat").output().unwrap();
        let output = String::from_utf8(output.stdout).unwrap();
        let number = |text: &str| -> u64 {
            let digits: String = text.chars().filter(char::is_ascii_digit).collect();
            digits.parse().unwrap()
        };
        let mut lines = output.lines();
        let page = number(lines.next().unwrap());
        let pages: u64 = lines
            .filter(|l| l.starts_with("Pages free") || l.starts_with("Pages inactive"))
            .map(number)
            .sum();
        let expected = bytes_to_mb(pages * page);
        let available = probe().available_memory_mb;

        // The counts move between the two reads.
        assert!(
            available.abs_diff(expected) < 1024,
            "{available} MB, vm_stat {expected} MB"
        );
    }

    #[cfg(target_os = "linux")]
    fn meminfo_mb(key: &str) -> u32 {
        let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap();
        let kb: u64 = meminfo
            .lines()
            .find_map(|line| line.strip_prefix(&format!("{key}:")))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|value| value.parse().ok())
            .unwrap_or_else(|| panic!("{key} missing from /proc/meminfo"));
        bytes_to_mb(kb * 1024)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_total_memory_matches_proc_meminfo() {
        assert_eq!(probe().total_memory_mb, meminfo_mb("MemTotal"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_available_memory_is_mem_available_not_a_constant() {
        let report = probe();
        let mem_available = meminfo_mb("MemAvailable");

        // MemAvailable moves between the two reads; allow a little drift.
        assert!(
            report.available_memory_mb.abs_diff(mem_available) < 256,
            "sysinfo {} MB vs /proc/meminfo {} MB",
            report.available_memory_mb,
            mem_available
        );
    }

    #[cfg(all(target_os = "linux", not(any(feature = "vulkan", feature = "cuda"))))]
    #[test]
    fn linux_cpu_build_reports_no_accelerator() {
        assert_eq!(probe().accelerator_memory_mb, None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_working_set_never_exceeds_total_memory() {
        let report = probe();
        if let Some(accelerator) = report.accelerator_memory_mb {
            assert!(accelerator > 0, "{report:?}");
            assert!(accelerator <= report.total_memory_mb, "{report:?}");
        }
    }
}
