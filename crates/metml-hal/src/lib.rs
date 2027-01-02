//! AxiomDL Layer 1 (`metml-hal`): Multi-Hardware Abstraction Layer.
//!
//! Unifies compute dispatch across CPU (with runtime AVX2+FMA SIMD + scoped threads)
//! and dynamically probed accelerators (CUDA, ROCm/HIP, Metal, Vulkan, TPU) via `metml-pal`,
//! backed by a segregated slab `MemoryPool` and Automatic Mixed Precision (`AmpController`).

pub mod accel;
pub mod amp;
pub mod cpu;
pub mod device;
pub mod pool;

pub use accel::{
    probe_cuda_live, probe_rocm_live, probe_vulkan_live, CudaRuntimeInfo, RocmRuntimeInfo,
    VulkanPhysicalDeviceInfo, VulkanRuntimeInfo,
};
pub use amp::{AmpController, AmpStepOutcome, GradScaler};
pub use cpu::{
    active_simd_isa, dot_f32, matmul_f32, matmul_f32_repro, matmul_f32_scalar, rmsnorm_f32,
    silu_f32, softmax_row_f32, KernelDispatchMode,
};
pub use device::{BackendKind, DeviceCapabilities, DeviceInfo, DeviceRegistry};
pub use pool::{MemoryPool, PoolStats, PooledBuffer, DEFAULT_MAX_CACHED_BYTES};
