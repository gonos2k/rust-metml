# AxiomDL (`gonos2k/rust-metml`) — Deterministic, Typestate-Safe, Multi-Hardware Pure-Rust Deep Learning Framework

Repository: <https://github.com/gonos2k/rust-metml>

**AxiomDL** is a clean-room, zero-external-dependency (core) pure-Rust deep learning framework inspired by [SynOP](https://github.com/synop-rs/SynOP) (`arca.live/b/aihomelab/194080365`), evolved with strict layer containment, 0-ULP reproducible numerics, 4-state phantom typestate numeric safety, and a unified SSA + `TileSchedule` compiler emitting CPU, CUDA, WGSL (Vulkan/WebGPU), Metal, and ROCm HIP kernels from a single graph representation.

## Workspace Layout (8 Strictly Layered Crates)

| Layer | Crate | Safety | Responsibility |
| :--- | :--- | :--- | :--- |
| **L0** | `axiom-core` | `#![forbid(unsafe_code)]` | 14 DTypes (`F64`/`F32`/`F16`/`BF16`/`FP8 E4M3`/`FP8 E5M2`/`MXFP4`/`NF4`/`BitPacked1`), `Philox4x32-10` RNG, 0-ULP `DoubleDouble`/`ReproSum`, `MutabilityState`, `PrecisionPolicy` |
| **L0.5** | `axiom-pal` | Isolated OS Firewall | Zero-dep `dlopen`/`dlsym`/`dlclose`, `ForkEpochStamp`, `NumaNodeId`, `HugePagePolicy`, 64B `AlignedBuffer`, CPUID ISA probe |
| **L1** | `axiom-hal` | Isolated SIMD only | Dynamic CUDA/ROCm/Vulkan/TPU `dlopen` probe, AVX2+FMA cache-blocked multi-threaded GEMM + 0-ULP Repro GEMM, Slab `MemoryPool`, `AmpController` / `GradScaler` |
| **L2** | `axiom-tensor` | `#![forbid(unsafe_code)]` | Zero-copy strided `Tensor<S>`, 4-state typestate (`Unchecked` -> `Finite` -> `MaskSafe` -> `Normalized`), O(nnz) LSD Radix-Sort `CooMatrix -> CsrMatrix`, pure-Rust Safetensors v1 I/O |
| **L3** | `axiom-ir` | `#![forbid(unsafe_code)]` | SSA `IrGraph`, CSE + operator fusion (`FusedMatMulAddSiLU`, `FusedResidualRmsNorm`, `FusedSwiGLU`) + DCE, interval-coloring `MemoryPlan`, unified `TileSchedule` CPU executor + CUDA/WGSL/Metal/HIP emitter |
| **L4** | `axiom-autograd` | `#![forbid(unsafe_code)]` | Reverse-mode `Tape` VJP + Forward-mode `Dual` JVP + 4th-order Richardson `GradientChecker` + Welford `GradHealthMonitor` |
| **L4.5** | `axiom-nn` | `#![forbid(unsafe_code)]` | RoPE+YaRN, `QuantizedLinear` (`FP8`/`MXFP4`/`NF4`), `PagedKvCache` + `RadixPrefixCache`, `AdamW` & `Muon` (Newton-Schulz), `LoRAAdapter`, `GRPO`, trainable/inferable `AxiomLm` |
| **L5** | `axiom-cli` | `#![forbid(unsafe_code)]` | End-to-end verification showcase, live AxiomLM training & serving demo, and hardware/quantization benchmarks |

## Quick Start

```bash
# 1. Verify strict architecture contracts (acyclic layers, zero external deps, unsafe firewall, PlantUML sync)
python3 scripts/verify_architecture.py

# 2. Lint with zero warnings across all 8 crates
cargo clippy --workspace --all-targets -- -D warnings

# 3. Run all unit & numerical gradient verification tests in release mode
cargo test --workspace --release

# 4. Run full end-to-end demo (PAL/HAL, Typestate, Radix Sparse, TileIR Codegen, AxiomLM train/save/serve, Benchmarks)
cargo run --release -p axiom-cli
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and `docs/architecture/*.puml` for PlantUML blueprints and the SynOP evolution matrix.
