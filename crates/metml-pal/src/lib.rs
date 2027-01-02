//! AxiomDL Layer 0.5 (`metml-pal`): OS Platform Abstraction Layer & `unsafe` Firewall.
//!
//! Isolates all `#[cfg(target_os)]` and raw POSIX/Windows FFI behind a zero-dependency boundary:
//! - Dynamic shared library loading (`dlopen`/`dlsym`/`dlclose` / `LoadLibrary`)
//! - `ForkEpochStamp` guarding accelerator contexts across POSIX `fork()`
//! - `NumaNodeId`, `HugePagePolicy`, and `CpuIsaFeatures` runtime probe
//! - Cache-line (64-byte) aligned host memory buffers

pub mod dlopen;
pub mod memory;

pub use dlopen::{DynamicLibrary, ForkEpochStamp, LibrarySearchPolicy, Symbol};
pub use memory::{AlignedBuffer, HugePagePolicy, NumaNodeId};

/// Runtime-probed CPU ISA capabilities for HAL kernel selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuIsaFeatures {
    pub arch: &'static str,
    pub os: &'static str,
    pub logical_cores: usize,
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
    pub avx512_bf16: bool,
    pub neon: bool,
}

impl CpuIsaFeatures {
    /// Probe the current host CPU ISA and logical concurrency without external crates.
    pub fn detect() -> Self {
        let logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let (avx2, fma, avx512f, avx512_bf16) = (
            std::arch::is_x86_feature_detected!("avx2"),
            std::arch::is_x86_feature_detected!("fma"),
            std::arch::is_x86_feature_detected!("avx512f"),
            std::arch::is_x86_feature_detected!("avx512bf16"),
        );

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let (avx2, fma, avx512f, avx512_bf16) = (false, false, false, false);

        #[cfg(target_arch = "aarch64")]
        let neon = std::arch::is_aarch64_feature_detected!("neon");
        #[cfg(not(target_arch = "aarch64"))]
        let neon = false;

        Self {
            arch: std::env::consts::ARCH,
            os: std::env::consts::OS,
            logical_cores,
            avx2,
            fma,
            avx512f,
            avx512_bf16,
            neon,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_probe_and_fork_epoch_work() {
        let isa = CpuIsaFeatures::detect();
        assert!(isa.logical_cores >= 1);
        let stamp = ForkEpochStamp::current();
        assert!(stamp.verify_current().is_ok());
    }
}
