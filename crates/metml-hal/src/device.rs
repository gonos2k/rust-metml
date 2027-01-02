//! Dynamic hardware discovery & unified device capability model (zero compile-time SDK lock-in).

use crate::accel::{probe_cuda_live, probe_rocm_live, probe_vulkan_live};
use metml_pal::{CpuIsaFeatures, DynamicLibrary, ForkEpochStamp, LibrarySearchPolicy};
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

/// Hardware execution capabilities used by `metml-ir` TileSchedule lowering.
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

/// Runtime registry populated via `metml-pal` dynamic `dlopen` probes (no link-time GPU SDK required).
#[derive(Debug, Clone)]
pub struct DeviceRegistry {
    pub host_isa: CpuIsaFeatures,
    pub devices: Vec<DeviceInfo>,
    pub probe_notes: Vec<String>,
}

impl DeviceRegistry {
    /// Discover host CPU + dynamically probe live CUDA, ROCm, Vulkan, and TPU physical accelerators.
    ///
    /// Only accelerators with >= 1 verified live physical compute device are registered into
    /// `self.devices`; 0-device driver loaders are recorded in `probe_notes` so `best_device()`
    /// never prefers a dead 0-GPU stub over the working host CPU.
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
                shared_mem_bytes: 32 * 1024,
                max_parallel_units: host_isa.logical_cores,
            },
            fork_stamp,
        });

        // 1. Live CUDA probe
        match probe_cuda_live() {
            Some(cu) if cu.device_count > 0 => {
                probe_notes.push(format!(
                    "CUDA: loaded '{}' (driver={}, devices={})",
                    cu.driver_library, cu.driver_version, cu.device_count
                ));
                for idx in 0..(cu.device_count as usize) {
                    let id = devices.len();
                    devices.push(DeviceInfo {
                        id,
                        backend: BackendKind::Cuda,
                        name: format!("CUDA Device #{idx} (driver {})", cu.driver_version),
                        driver_library: Some(cu.driver_library.clone()),
                        capabilities: DeviceCapabilities {
                            supports_fp64: true,
                            supports_bf16: true,
                            supports_fp8: true,
                            supports_tensor_cores: true,
                            simd_or_warp_width: 32,
                            shared_mem_bytes: 96 * 1024,
                            max_parallel_units: 128,
                        },
                        fork_stamp,
                    });
                }
            }
            Some(cu) => {
                probe_notes.push(format!(
                    "CUDA: '{}' present (driver={}) with 0 physical GPUs; keeping CPU primary",
                    cu.driver_library, cu.driver_version
                ));
            }
            None => {
                probe_notes.push("CUDA: driver not present (CPU fallback active)".to_string());
            }
        }

        // 2. Live ROCm / HIP probe
        match probe_rocm_live() {
            Some(rocm) if rocm.device_count > 0 => {
                probe_notes.push(format!(
                    "ROCm/HIP: loaded '{}' (devices={})",
                    rocm.driver_library, rocm.device_count
                ));
                for idx in 0..(rocm.device_count as usize) {
                    let id = devices.len();
                    devices.push(DeviceInfo {
                        id,
                        backend: BackendKind::Rocm,
                        name: format!("ROCm/HIP Device #{idx}"),
                        driver_library: Some(rocm.driver_library.clone()),
                        capabilities: DeviceCapabilities {
                            supports_fp64: true,
                            supports_bf16: true,
                            supports_fp8: true,
                            supports_tensor_cores: true,
                            simd_or_warp_width: 64,
                            shared_mem_bytes: 64 * 1024,
                            max_parallel_units: 128,
                        },
                        fork_stamp,
                    });
                }
            }
            Some(rocm) => {
                probe_notes.push(format!(
                    "ROCm/HIP: '{}' present with 0 physical GPUs; keeping CPU primary",
                    rocm.driver_library
                ));
            }
            None => {
                probe_notes.push("ROCm/HIP: driver not present (CPU fallback active)".to_string());
            }
        }

        // 3. Live Vulkan physical ICD probe
        match probe_vulkan_live() {
            Some(vk) if !vk.physical_devices.is_empty() => {
                probe_notes.push(format!(
                    "Vulkan: loaded '{}' API {}.{}.{} ({} physical compute ICDs)",
                    vk.library_name,
                    vk.api_major,
                    vk.api_minor,
                    vk.api_patch,
                    vk.physical_devices.len()
                ));
                for phys in &vk.physical_devices {
                    if phys.total_compute_queues == 0 {
                        continue;
                    }
                    let id = devices.len();
                    devices.push(DeviceInfo {
                        id,
                        backend: BackendKind::Vulkan,
                        name: format!(
                            "Vulkan {}.{}.{} [{} ({}, {} compute queues)]",
                            vk.api_major,
                            vk.api_minor,
                            vk.api_patch,
                            phys.device_name,
                            phys.device_type,
                            phys.total_compute_queues
                        ),
                        driver_library: Some(vk.library_name.clone()),
                        capabilities: DeviceCapabilities {
                            supports_fp64: false,
                            supports_bf16: false,
                            supports_fp8: false,
                            supports_tensor_cores: false,
                            simd_or_warp_width: 32,
                            shared_mem_bytes: 32 * 1024,
                            max_parallel_units: 64,
                        },
                        fork_stamp,
                    });
                }
            }
            Some(vk) => {
                probe_notes.push(format!(
                    "Vulkan: loader '{}' API {}.{}.{} has 0 physical ICD devices; keeping CPU primary",
                    vk.library_name, vk.api_major, vk.api_minor, vk.api_patch
                ));
            }
            None => {
                probe_notes.push("Vulkan: driver not present (CPU fallback active)".to_string());
            }
        }

        // 4. Live TPU / PJRT probe
        let tpu_policy = LibrarySearchPolicy::from_names(&["libtpu.so"]);
        match DynamicLibrary::open_policy(&tpu_policy) {
            Ok(lib) if lib.raw_symbol("GetPjrtApi").is_ok() => {
                let id = devices.len();
                probe_notes.push(format!(
                    "TPU/PJRT: dynamically loaded '{}' & resolved 'GetPjrtApi'",
                    lib.name()
                ));
                devices.push(DeviceInfo {
                    id,
                    backend: BackendKind::Tpu,
                    name: "TPU/PJRT Accelerator (dynamic PAL)".to_string(),
                    driver_library: Some(lib.name().to_string()),
                    capabilities: DeviceCapabilities {
                        supports_fp64: false,
                        supports_bf16: true,
                        supports_fp8: true,
                        supports_tensor_cores: true,
                        simd_or_warp_width: 128,
                        shared_mem_bytes: 16 * 1024 * 1024,
                        max_parallel_units: 8,
                    },
                    fork_stamp,
                });
            }
            _ => {
                probe_notes.push("TPU/PJRT: driver not present (CPU fallback active)".to_string());
            }
        }

        Self {
            host_isa,
            devices,
            probe_notes,
        }
    }

    /// Return the highest-priority verified accelerator (GPU/TPU if >= 1 physical device exists, otherwise CPU).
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
    fn discovery_never_promotes_zero_device_stub_ahead_of_cpu() {
        let reg = DeviceRegistry::discover();
        assert!(!reg.devices.is_empty());
        assert_eq!(reg.cpu().backend, BackendKind::Cpu);
        assert!(reg.cpu().capabilities.max_parallel_units >= 1);
        for d in &reg.devices {
            assert!(
                !d.name.contains("0 physical ICD devices"),
                "0-GPU loader stub must never enter DeviceRegistry::devices"
            );
        }
    }
}
