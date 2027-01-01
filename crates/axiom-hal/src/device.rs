//! Dynamic hardware discovery & unified device capability model (zero compile-time SDK lock-in).

use axiom_pal::{CpuIsaFeatures, DynamicLibrary, ForkEpochStamp, LibrarySearchPolicy};
use core::fmt;

/// Supported accelerator backends in the AxiomDL HAL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    Cpu,
    Cuda,
    Rocm,
    Metal,
    Vulkan,
    Tpu,
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("CPU"),
            Self::Cuda => f.write_str("CUDA"),
            Self::Rocm => f.write_str("ROCm/HIP"),
            Self::Metal => f.write_str("Metal"),
            Self::Vulkan => f.write_str("Vulkan"),
            Self::Tpu => f.write_str("TPU/PJRT"),
        }
    }
}

/// Hardware execution capabilities used by `axiom-ir` TileSchedule lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceCapabilities {
    pub supports_fp64: bool,
    pub supports_bf16: bool,
    pub supports_fp8: bool,
    pub supports_tensor_cores: bool,
    pub simd_or_warp_width: usize,
    pub shared_mem_bytes: usize,
    pub max_parallel_units: usize,
}

/// Discovered device metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub id: usize,
    pub backend: BackendKind,
    pub name: String,
    pub driver_library: Option<String>,
    pub capabilities: DeviceCapabilities,
    pub fork_stamp: ForkEpochStamp,
}

/// Runtime registry populated via `axiom-pal` dynamic `dlopen` probes (no link-time GPU SDK required).
#[derive(Debug, Clone)]
pub struct DeviceRegistry {
    pub host_isa: CpuIsaFeatures,
    pub devices: Vec<DeviceInfo>,
    pub probe_notes: Vec<String>,
}

impl DeviceRegistry {
    /// Discover host CPU + dynamically probe CUDA, ROCm, Vulkan, Metal, and TPU drivers.
    pub fn discover() -> Self {
        let host_isa = CpuIsaFeatures::detect();
        let fork_stamp = ForkEpochStamp::current();
        let mut devices = Vec::new();
        let mut probe_notes = Vec::new();

        // Device 0: Always-available optimized host CPU
        let simd_width = if host_isa.avx512f {
            16
        } else if host_isa.avx2 {
            8
        } else if host_isa.neon {
            4
        } else {
            1
        };
        devices.push(DeviceInfo {
            id: 0,
            backend: BackendKind::Cpu,
            name: format!(
                "{} ({} threads, avx2={}, fma={}, avx512f={}, avx512_bf16={})",
                host_isa.arch,
                host_isa.logical_cores,
                host_isa.avx2,
                host_isa.fma,
                host_isa.avx512f,
                host_isa.avx512_bf16
            ),
            driver_library: None,
            capabilities: DeviceCapabilities {
                supports_fp64: true,
                supports_bf16: host_isa.avx512_bf16,
                supports_fp8: false,
                supports_tensor_cores: false,
                simd_or_warp_width: simd_width,
                shared_mem_bytes: 32 * 1024, // L1d tile budget
                max_parallel_units: host_isa.logical_cores,
            },
            fork_stamp,
        });

        let probes: &[(BackendKind, &[&str], &str, DeviceCapabilities)] = &[
            (
                BackendKind::Cuda,
                &["libcuda.so.1", "libcuda.so", "nvcuda.dll"],
                "cuInit",
                DeviceCapabilities {
                    supports_fp64: true,
                    supports_bf16: true,
                    supports_fp8: true,
                    supports_tensor_cores: true,
                    simd_or_warp_width: 32,
                    shared_mem_bytes: 96 * 1024,
                    max_parallel_units: 128,
                },
            ),
            (
                BackendKind::Rocm,
                &["libamdhip64.so", "libamdhip64.so.6"],
                "hipInit",
                DeviceCapabilities {
                    supports_fp64: true,
                    supports_bf16: true,
                    supports_fp8: true,
                    supports_tensor_cores: true,
                    simd_or_warp_width: 64,
                    shared_mem_bytes: 64 * 1024,
                    max_parallel_units: 128,
                },
            ),
            (
                BackendKind::Vulkan,
                &["libvulkan.so.1", "libvulkan.so", "vulkan-1.dll"],
                "vkCreateInstance",
                DeviceCapabilities {
                    supports_fp64: false,
                    supports_bf16: false,
                    supports_fp8: false,
                    supports_tensor_cores: false,
                    simd_or_warp_width: 32,
                    shared_mem_bytes: 32 * 1024,
                    max_parallel_units: 64,
                },
            ),
            (
                BackendKind::Tpu,
                &["libtpu.so"],
                "GetPjrtApi",
                DeviceCapabilities {
                    supports_fp64: false,
                    supports_bf16: true,
                    supports_fp8: true,
                    supports_tensor_cores: true,
                    simd_or_warp_width: 128,
                    shared_mem_bytes: 16 * 1024 * 1024,
                    max_parallel_units: 8,
                },
            ),
        ];

        for (backend, libs, entry_sym, caps) in probes {
            let policy = LibrarySearchPolicy::from_names(libs);
            match DynamicLibrary::open_policy(&policy) {
                Ok(lib) => {
                    let sym_ok = lib.raw_symbol(entry_sym).is_ok();
                    if sym_ok {
                        let id = devices.len();
                        let dev_name = if *backend == BackendKind::Vulkan {
                            if let Some(vk) = crate::accel::probe_vulkan_live() {
                                if let Some(first) = vk.physical_devices.first() {
                                    format!(
                                        "Vulkan {}.{}.{} [{} ({}, {} compute queues)]",
                                        vk.api_major,
                                        vk.api_minor,
                                        vk.api_patch,
                                        first.device_name,
                                        first.device_type,
                                        first.total_compute_queues
                                    )
                                } else {
                                    format!(
                                        "Vulkan {}.{}.{} Loader (0 physical ICD devices)",
                                        vk.api_major, vk.api_minor, vk.api_patch
                                    )
                                }
                            } else {
                                format!("{backend} Accelerator (dynamic PAL)")
                            }
                        } else {
                            format!("{backend} Accelerator (dynamic PAL)")
                        };
                        probe_notes.push(format!(
                            "{backend}: dynamically loaded '{}' & resolved '{entry_sym}'",
                            lib.name()
                        ));
                        devices.push(DeviceInfo {
                            id,
                            backend: *backend,
                            name: dev_name,
                            driver_library: Some(lib.name().to_string()),
                            capabilities: *caps,
                            fork_stamp,
                        });
                    } else {
                        probe_notes.push(format!(
                            "{backend}: loaded '{}' but symbol '{entry_sym}' missing",
                            lib.name()
                        ));
                    }
                }
                Err(_) => {
                    probe_notes.push(format!("{backend}: driver not present (CPU fallback active)"));
                }
            }
        }

        Self {
            host_isa,
            devices,
            probe_notes,
        }
    }

    /// Return the highest-priority accelerator (GPU/TPU if present, otherwise CPU).
    pub fn best_device(&self) -> &DeviceInfo {
        self.devices
            .iter()
            .find(|d| d.backend != BackendKind::Cpu)
            .unwrap_or(&self.devices[0])
    }

    /// Return the always-present host CPU device.
    pub fn cpu(&self) -> &DeviceInfo {
        &self.devices[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_always_yields_cpu_without_crashing() {
        let reg = DeviceRegistry::discover();
        assert!(!reg.devices.is_empty());
        assert_eq!(reg.cpu().backend, BackendKind::Cpu);
        assert!(reg.cpu().capabilities.max_parallel_units >= 1);
    }
}
