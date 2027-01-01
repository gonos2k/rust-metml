# `rust-metml` (AxiomDL v0.3) — Architecture & Evolution from SynOP

## 1. Design Philosophy

**`rust-metml` (AxiomDL v0.3)** is a clean-room, zero-external-dependency (core) pure-Rust deep learning and meteorological AI framework inspired by the layered design philosophy of [SynOP](https://github.com/synop-rs/SynOP) (`arca.live/b/aihomelab/194080365`), evolved along six concrete engineering axes:

| Axis | SynOP Reference Design | `rust-metml` (AxiomDL v0.3) Evolution |
| :--- | :--- | :--- |
| **Crate & Dependency Discipline** | 22 crates + 7-language bindings (high surface area, complex maintenance) | **10 strictly layered, acyclic crates** (`axiom-core` -> `axiom-pal` -> `axiom-hal` -> `axiom-tensor` -> `axiom-ir` -> `axiom-autograd` -> `axiom-nn` -> `metml-weather` -> `axiom-ffi` / `axiom-cli`) with **zero external `crates.io` dependencies**, enforced by [`scripts/verify_architecture.py`](../scripts/verify_architecture.py) |
| **Safety Firewall (`unsafe` containment)** | Core safety with scattered backend `unsafe` | **`#![forbid(unsafe_code)]` across 7 of 10 crates** (`axiom-core`, `axiom-tensor`, `axiom-ir`, `axiom-autograd`, `axiom-nn`, `metml-weather`, `axiom-cli`). `unsafe` is strictly isolated to 5 whitelisted firewall files (`axiom-pal` `dlopen`/`memory`, `axiom-hal` `simd`/`accel`, and `axiom-ffi` C99 ABI) |
| **Deterministic 0-ULP Numerics** | Standard floating-point reductions + Philox RNG | **`Philox4x32-10`** parallel RNG **plus** `DoubleDouble` (`TwoSum`/`TwoProd`), Neumaier compensated sums, and **deterministic tree-order reductions (`ReproSum`)** guaranteeing bit-identical WMO RMSE, ACC, CRPS, and mass-conservation reductions |
| **Unified SSA + Tile/Swizzle IR** | Separate backend shader suites + SSA graph | **Single SSA IR** (CSE, algebraic fusion, DCE, interval-coloring memory planner) lowered through a **unified `TileSchedule`** emitting **CPU tiled execution + CUDA NVRTC + WGSL (Vulkan/WebGPU) + Metal MSL + ROCm HIP** |
| **Compile-Time Typestate Safety** | `TypedTensor<Finite/MaskSafe>` | Expanded **4-state zero-byte phantom typestate lattice**: `Unchecked` -> `Finite` -> `MaskSafe` -> `Normalized`, making NaN attention outputs and invalid softmax rows unrepresentable in safe APIs |
| **Operational AI-Weather & Polyglot NWP FFI** | General ML stack | Dedicated **`metml-weather`** domain engine (Orthonormal Real SHT, KIM-compatible 6-face Cubed-Sphere remap, 0-ULP RMSE/ACC/CRPS, Mass/Hydrostatic physics losses, 1D & 3D **Multi-Channel SFNO**, zero-dep **NetCDF-3 Classic** & **WMO GRIB2** codecs) + Panic-Firewalled **C99 / Python `ctypes` / Fortran 2008 `iso_c_binding`** FFI |

## 2. Strict 10-Crate Layer Contracts (Enforced by `scripts/verify_architecture.py`)

1. **Layer 0 (`axiom-core`)**: Zero dependencies, `#![forbid(unsafe_code)]`. Owns 14 DType codecs (`F64`, `F32`, `F16`, `BF16`, `FP8E4M3`, `FP8E5M2`, `MXFP4`, `NF4`, `I8`, `U8`, `I32`, `I64`, `Bool`, `BitPacked1`), `Philox4x32-10`, `DoubleDouble`/`ReproSum`, and `MutabilityState`/`PrecisionPolicy`.
2. **Layer 0.5 (`axiom-pal`)**: Depends only on `axiom-core`. Isolated OS firewall (`dlopen`/`dlsym`/`dlclose`, `ForkEpochStamp`, `NumaNodeId`, `HugePagePolicy`, 64B `AlignedBuffer`, CPUID ISA detection).
3. **Layer 1 (`axiom-hal`)**: Depends on `axiom-core`, `axiom-pal`. Runtime **AVX-512F (512-bit)** + AVX2+FMA multi-threaded GEMM, 0-ULP Repro GEMM, headless Vulkan (`VkInstance` + physical device & compute queue probe) & CUDA/NVRTC live `dlopen` bridges, slab `MemoryPool`, and `AmpController` / `GradScaler`.
4. **Layer 2 (`axiom-tensor`)**: `#![forbid(unsafe_code)]`. Depends on `axiom-core`, `axiom-hal`. Zero-copy strided `Tensor<S>`, 4-state phantom typestates, O(nnz) LSD Radix-Sort `CooMatrix -> CsrMatrix`, and pure-Rust Safetensors v1 I/O.
5. **Layer 3 (`axiom-ir`)**: `#![forbid(unsafe_code)]`. Depends on `axiom-core`, `axiom-hal`, `axiom-tensor`. SSA `IrGraph`, CSE + operator fusion (`FusedMatMulAddSiLU`, `FusedResidualRmsNorm`, `FusedSwiGLU`) + DCE, interval-coloring `MemoryPlan`, and multi-target `TileSchedule` codegen (`Cpu`, `Cuda`, `Wgsl`, `Metal`, `Hip`).
6. **Layer 4 (`axiom-autograd`)**: `#![forbid(unsafe_code)]`. Reverse-mode `Tape` VJP, Forward-mode `Dual` JVP, 4th-order Richardson `GradientChecker`, and Welford `GradHealthMonitor`.
7. **Layer 4.5 (`axiom-nn`)**: `#![forbid(unsafe_code)]`. Byte-Level `BpeTokenizer`, RoPE+YaRN, `QuantizedLinear` (`FP8`/`MXFP4`/`NF4`), `PagedKvCache` + `RadixPrefixCache`, `AdamW` & `Muon` (Newton-Schulz), `LoRAAdapter`, `GRPO`, and `AxiomLm`.
8. **Layer 4.8 (`metml-weather`)**: `#![forbid(unsafe_code)]`. Gaussian `LatLonGrid`, KIM-compatible 6-face `CubedSphereGrid`, orthonormal Real `SphericalHarmonics` (SHT), 0-ULP WMO RMSE / ACC / Ensemble CRPS, spherical stencils, mass & hydrostatic physics losses, trainable `SfnoForecaster` & coupled 3D `MultiChannelSfno` with autoregressive rollout, and zero-dep **NetCDF-3 Classic (`CDF\x01`)** & **WMO FM-92 GRIB2** binary codecs.
9. **Layer 5 (`axiom-ffi`)**: Isolated C99 ABI (`libaxiom_ffi.so`, `0x00000300`) with `catch_unwind` panic firewall, C99 header [`include/axiom_metml.h`](../include/axiom_metml.h), zero-dep Python bridge [`python/metml.py`](../python/metml.py), and Fortran 2008 NWP module [`fortran/axiom_metml_mod.f90`](../fortran/axiom_metml_mod.f90).
10. **Layer 5 (`axiom-cli`)**: `#![forbid(unsafe_code)]`. End-to-end verification & benchmark suite spanning all layers.

## 3. PlantUML Blueprints

- [`docs/architecture/01_layered_architecture.puml`](architecture/01_layered_architecture.puml) — 10-crate layering & acyclic dependency DAG
- [`docs/architecture/02_typestate_safety.puml`](architecture/02_typestate_safety.puml) — 4-state numeric typestate machine
- [`docs/architecture/03_pal_hal_ir_sequence.puml`](architecture/03_pal_hal_ir_sequence.puml) — Runtime PAL discovery -> HAL dispatch -> Unified Tile IR execution
