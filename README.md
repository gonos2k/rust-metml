# `rust-metml` (MetML v0.6.0) — Pure-Rust Local Deep Learning, Heuristics & AI-Weather Framework

Repository: <https://github.com/gonos2k/rust-metml>

**`rust-metml` (MetML v0.6.0)** is a zero-external-dependency (core) pure-Rust deep learning, heuristics/combinatorial optimization, and meteorological AI framework inspired by [SynOP](https://github.com/synop-rs/SynOP) (`arca.live/b/aihomelab/194080365`), hardened end-to-end across **10 unified `metml-*` crates** with strict layer containment, **AVX-512F + AVX2+FMA** runtime SIMD dispatch, **106-bit Double-Double** order-invariant deterministic numerics, view-safe 4-state phantom typestate tensors, a unified SSA + register-tiled multi-target GPU compiler (`CPU`, `CUDA`, `WGSL`, `Metal`, `HIP`) with **Roofline Auto-Tuning Heuristics**, a NaN-hardened **Metaheuristics & Graph-Search Engine** (`A*`, `Beam`, `SA`, `PSO`, `DE`, `sep-CMA-ES`, `Nelder-Mead`, `2-Opt TSP`, `ACO`, `Tabu`, `Submodular Greedy`, `NSGA-II`, `1D GP-EI`, `UCB1`), **Frontier 2025–2027 Deep Learning & Inference Heuristics** (Decoupled-RoPE `MlaAttention`, `AuxFreeMoE`, `SelectiveSsm`, `GatedDeltaNet`, `differential_attention`, `TitansNeuralMemory`, nonlinear `RectifiedFlowMatcher`, `DiTBlockAdaLnZero`, `KanSplineLayer`, `GraphMeshLayer`, `PatchEmbed2D`, `PUCT MCTS`, `Wanda`, `2:4 Sparsity`, `HAWQ`, `H2O KV`, `MoD`, `PCGrad`, `RRF`, full-RoPE + multi-layer `PagedKvCache` **`MetLm`**), a comprehensive **`metml-weather`** engine (multi-block nonlinear $SO(3)$/`GELU` **SFNO**, Holmes-Featherstone $T255+$ SHT, 20 m RK2 CAPE/CIN, **NetCDF-3 `UNLIMITED`** & standard **WMO FM-92 GRIB2**), a **200-Problem Executable Use-Case Suite (`P001`–`P200`)**, and a Panic-Firewalled **C99 / Python `ctypes` / Fortran 2008 `iso_c_binding` FFI** layer (`ABI 0x00000600`).

## Workspace Layout (10 Strictly Layered `metml-*` Crates)

| Layer | Crate | Safety | Responsibility |
| :--- | :--- | :--- | :--- |
| **L0** | `metml-core` | `#![forbid(unsafe_code)]` | 14 DTypes (`F64`/`F32`/`F16`/`BF16`/`FP8 E4M3`/`FP8 E5M2`/`MXFP4`/`NF4`/`BitPacked1`), `Philox4x32-10` RNG, 106-bit `DoubleDouble`/`ReproSum`, **Metaheuristics & Search** (`A*`, `Beam`, `SA`, `PSO`, `DE`, `sep-CMA-ES`, `Nelder-Mead`, `2-Opt`, `ACO`, `Tabu`, `Submodular`, `NSGA-II`, `GP-EI`, `UCB1`) |
| **L0.5** | `metml-pal` | Isolated OS Firewall | Lifetime-bound `Symbol<'lib>` `dlopen`/`dlsym`/`dlclose`, `AtomicU64` `ForkEpochStamp`, `NumaNodeId`, `HugePagePolicy`, 64B `AlignedBuffer`, CPUID ISA probe |
| **L1** | `metml-hal` | Isolated SIMD/FFI | **AVX-512F (512-bit)** + AVX2+FMA tiled multi-threaded GEMM, Repro GEMM, RAII-guarded live Vulkan (`VkInstanceGuard` + physical compute queues), CUDA/NVRTC & ROCm `dlopen` bridges, zero-scrubbed `MemoryPool`, `AmpController`/`GradScaler` |
| **L2** | `metml-tensor` | `#![forbid(unsafe_code)]` | Zero-copy strided `Tensor<S>`, 4-state typestate (`Unchecked` -> `Finite` -> `MaskSafe` -> `Normalized`) with `ViewState` demotion, 64-bit safe LSD Radix-Sort `CooMatrix -> CsrMatrix`, verified UTF-8 Safetensors v1 I/O |
| **L3** | `metml-ir` | `#![forbid(unsafe_code)]` | Shape-verified SSA `IrGraph`, CSE + operator fusion + DCE, Best-Fit `MemoryPlan`, **Compiler Autotune Heuristics** (Roofline tile, XOR Swizzle, Split-K, Peak-Liveness scheduling, `O(√L)` checkpointing, sequence bucketing), CPU executor + register-tiled CUDA/WGSL/Metal/HIP codegen |
| **L4** | `metml-autograd` | `#![forbid(unsafe_code)]` | Reverse-mode `Tape` VJP (`rope`, `causal_gqa_attention`, `OnlineSoftmaxAcc` `cross_entropy`, `mse_loss`) + Forward-mode `Dual` JVP + NaN-strict 4th-order Richardson `GradientChecker` + Welford `GradHealthMonitor` |
| **L4.5** | `metml-nn` | `#![forbid(unsafe_code)]` | **Frontier DL & Heuristics** (Decoupled-RoPE `MlaAttention`, `AuxFreeMoE`, `SelectiveSsm`, `GatedDeltaNet`, `DiffAttn`, `Titans`, nonlinear `RectifiedFlow`, `DiT`, `KAN`, `GraphMesh`, `PatchEmbed2D`, `PUCT MCTS`, `Wanda`, `2:4`, `HAWQ`, `H2O KV`, `Early-Exit`, `MoD`, `Nucleus`/`Min-P`, `PCGrad`, `RRF`, `DPO`/`SimPO`/`GRPO`, tall/wide `Muon`, epoch-safe `PagedKvCache`/`RadixPrefixCache`, full-RoPE **`MetLm`**) |
| **L4.8** | `metml-weather` | `#![forbid(unsafe_code)]` | 20 m RK2 CAPE/CIN/Kessler, AGL PBL/Severe/Aviation/Fire (`Monin-Obukhov`, `Bunkers/SRH/STP`, `FFWI`, `Ellrod CAT`), Typhoon/Climate/Hydro (`Holland`, `Emanuel MPI`, `Dvorak`, `Lorenz-63`, `ENSO`, `AMOC`, `Gaspari-Cohn`, `Barnes`), **NH/SH Weather Heuristics** (`TC/Front tracker`, `TREC`, `AnEn`, `A* Routing`), Holmes-Featherstone $T255+$ SHT, Jacobian+halo KIM `CubedSphereGrid`, multi-block nonlinear $SO(3)$/`GELU` **`SfnoForecaster` & `MultiChannelSfno`**, **NetCDF-3 (`UNLIMITED`)** & **WMO FM-92 GRIB2** |
| **L5** | `metml-ffi` | Isolated C99 ABI | Panic-Firewalled `libmetml_ffi.so` (`0x00000600`) with alignment/aliasing/overflow checks, C99 [include/axiom_metml.h](include/axiom_metml.h), Python [python/metml.py](python/metml.py), and Fortran 2008 [fortran/axiom_metml_mod.f90](fortran/axiom_metml_mod.f90) |
| **L5** | `metml-cli` | `#![forbid(unsafe_code)]` | End-to-end showcase, benchmarks, and **200 Executable Use Cases (`--cases`)** documented in [docs/USE_CASES_200.md](docs/USE_CASES_200.md) |

## Quick Start

```bash
# 1. Verify strict 10-crate metml-* architecture & unsafe-firewall contracts
python3 scripts/verify_architecture.py

# 2. Lint with zero warnings & run all unit, physics, heuristics, frontier DL, and 200-problem tests (debug & release)
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --release

# 3. Run all 200 Atmospheric Science, Heuristics & Frontier DL use-case problems (or filter by keyword/ID)
cargo run --release -p metml-cli -- --cases
cargo run --release -p metml-cli -- --cases 휴리스틱
cargo run --release -p metml-cli -- --cases 태풍
cargo run --release -p metml-cli -- --cases MCTS

# 4. Build C99 FFI cdylib (libmetml_ffi.so) and verify Python ctypes, C99 ASan/UBSan (gcc), and Fortran 2008 (gfortran) NWP interop
cargo build --release -p metml-ffi && python3 python/metml.py
```

See [docs/USE_CASES_200.md](docs/USE_CASES_200.md) for the full 200-problem catalog and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for PlantUML blueprints.
