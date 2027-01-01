# AxiomDL Architecture & Evolution from SynOP

## 1. Design Philosophy

**AxiomDL** is a clean-room, zero-external-dependency (core) pure-Rust deep learning framework inspired by the layered design philosophy of [SynOP](https://github.com/synop-rs/SynOP) (introduced in the `arca.live/b/aihomelab/194080365` series), while evolving it along five concrete engineering axes:

| Axis | SynOP Reference Design | AxiomDL Evolution |
| :--- | :--- | :--- |
| **Crate & Dependency Discipline** | 22 crates + 7-language bindings (high surface area, complex maintenance) | **8 strictly layered, acyclic crates** (`axiom-core` -> `axiom-pal` -> `axiom-hal` -> `axiom-tensor` -> `axiom-ir` -> `axiom-autograd` -> `axiom-nn` -> `axiom-cli`) enforced by an automated Architecture Contract Guard (`scripts/verify_architecture.py`) |
| **Safety Firewall (`unsafe` containment)** | Core safety with scattered backend `unsafe` | **`#![forbid(unsafe_code)]` across 6 of 8 crates** (`core`, `tensor`, `ir`, `autograd`, `nn`, `cli`). `unsafe` is strictly isolated to `axiom-pal` (OS `dlopen`/FFI) and `axiom-hal::cpu::simd` (AVX2/FMA intrinsics) |
| **Deterministic 0-ULP Numerics** | Standard floating-point reductions + Philox RNG | **Philox4x32-10** parallel RNG **plus** `DoubleDouble` (`TwoSum`/`TwoProd`), Neumaier compensated sums, and **deterministic tree-order parallel reductions (`ReproSum`)** guaranteeing bit-identical results regardless of thread count |
| **Unified SSA + Tile/Swizzle IR** | Separate backend shader suites + SSA graph | **Single SSA IR** (DCE, CSE, algebraic simplification, fusion, static buffer lifetime coloring) lowered through a **unified `TileSchedule`** that emits **CPU tiled execution + CUDA NVRTC + WGSL (Vulkan/WebGPU) + Metal MSL + ROCm HIP** from one representation |
| **Compile-Time Typestate Safety** | `TypedTensor<Finite/MaskSafe>` | Expanded **4-state zero-byte phantom typestate lattice**: `Unchecked` -> `Finite` -> `MaskSafe` -> `Normalized`, making NaN attention outputs and invalid softmax rows unrepresentable in safe APIs |
| **End-to-End Local LLM Readiness** | Large framework stack | Self-contained, immediately runnable **Transformer/LLM training & inference stack** (RoPE+YaRN, GQA FlashAttention, SwiGLU, FP8/MXFP4/NF4 QuantizedLinear, PagedKV + RadixPrefixCache, AdamW & Muon optimizers, LoRA, GRPO, Safetensors v1) |

## 2. Layer Contracts (Enforced by `scripts/verify_architecture.py`)

1. **Layer 0 (`axiom-core`)**: Zero dependencies, `#![forbid(unsafe_code)]`. Owns DType codecs (`F64`, `F32`, `F16`, `BF16`, `FP8E4M3`, `FP8E5M2`, `MXFP4`, `NF4`, `I8`, `U8`, `I32`, `I64`, `Bool`, `BitPacked1`), `Philox4x32-10`, `DoubleDouble`/`ReproSum`, and `MutabilityState`/`PrecisionSpec`.
2. **Layer 0.5 (`axiom-pal`)**: Only depends on `axiom-core`. Isolated OS firewall (`dlopen`/`dlsym`/`dlclose`, `ForkEpochStamp`, `NumaNodeId`, `HugePagePolicy`, CPUID ISA detection).
3. **Layer 1 (`axiom-hal`)**: Depends on `axiom-core`, `axiom-pal`. Multi-hardware device registry (`Cpu`, `Cuda`, `Rocm`, `Metal`, `Vulkan`, `Tpu`), AVX2+FMA SIMD kernels + parallel execution pool, segregated slab `MemoryPool`, and `AmpController` / `GradScaler`.
4. **Layer 2 (`axiom-tensor`)**: `#![forbid(unsafe_code)]`. Depends on `axiom-core`, `axiom-hal`. Zero-copy strided `Tensor<S>`, 4-state phantom typestates, O(nnz) LSD Radix-Sort COO->CSR/CSC/BSR `SparseTensor`, and pure-Rust Safetensors v1 + GGUF-lite I/O.
5. **Layer 3 (`axiom-ir`)**: `#![forbid(unsafe_code)]`. Depends on `axiom-core`, `axiom-hal`, `axiom-tensor`. SSA `IrGraph`, optimization passes (DCE, CSE, algebraic simplification, operator fusion), interval-coloring static memory planner, and multi-target `TileSchedule` codegen (`Cpu`, `Cuda`, `Wgsl`, `Metal`, `Hip`).
6. **Layer 4 (`axiom-autograd`, `axiom-nn`)**: `#![forbid(unsafe_code)]`. Reverse-mode `Tape` VJP + Forward-mode `Dual` JVP + Richardson/Adjoint `GradientChecker` + `GradHealthMonitor`, full Transformer/LLM modules, `PagedKvCache` + `RadixPrefixCache`, `AdamW` & `Muon`, `LoRA`, and `GrpoTrainer`.
7. **Layer 5 (`axiom-cli`)**: `#![forbid(unsafe_code)]`. Runnable diagnostics, end-to-end LLM train/save/load/generate demo, IR multi-target codegen showcase, and hardware benchmarks.

## 3. PlantUML Blueprints

- [`docs/architecture/01_layered_architecture.puml`](architecture/01_layered_architecture.puml) — Crate layering & dependency DAG
- [`docs/architecture/02_typestate_safety.puml`](architecture/02_typestate_safety.puml) — 4-state numeric typestate machine
- [`docs/architecture/03_pal_hal_ir_sequence.puml`](architecture/03_pal_hal_ir_sequence.puml) — Runtime PAL discovery -> HAL dispatch -> Unified Tile IR execution
