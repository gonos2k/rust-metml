# `rust-metml` (MetML v0.5.0) — Pure-Rust Local Deep Learning, Heuristics & AI-Weather Framework

Repository: <https://github.com/gonos2k/rust-metml>

**`rust-metml` (MetML v0.5.0)** is a zero-external-dependency (core) pure-Rust deep learning, heuristics/combinatorial optimization, and meteorological AI framework inspired by [SynOP](https://github.com/synop-rs/SynOP) (`arca.live/b/aihomelab/194080365`), evolved with strict layer containment, **AVX-512F + AVX2+FMA** runtime SIMD dispatch, **0-ULP Double-Double** deterministic numerics, 4-state phantom typestate safety, a unified SSA + `TileSchedule` multi-target compiler with **Roofline Auto-Tuning Heuristics**, a full **Metaheuristics & Graph-Search Engine** (`A*`, `Beam`, `SA`, `PSO`, `DE`, `sep-CMA-ES`, `Nelder-Mead`, `2-Opt TSP`, `ACO`, `Tabu`, `Submodular Greedy`, `NSGA-II`, `1D GP-EI`, `UCB1`), **Frontier 2025–2027 Deep Learning & Inference Heuristics** (`MlaAttention`, `AuxFreeMoE`, `SelectiveSsm`, `GatedDeltaNet`, `DiffAttention`, `TitansNeuralMemory`, `RectifiedFlowMatcher`, `DiTBlockAdaLnZero`, `KanSplineLayer`, `GraphMeshLayer`, `PatchEmbed2D`, `PUCT MCTS`, `Wanda`, `2:4 Sparsity`, `HAWQ`, `H2O KV`, `MoD`, `PCGrad`, `RRF`, `MetLm`), a comprehensive **`metml-weather`** atmospheric science & operational weather-heuristics engine, a **200-Problem Executable Use-Case Suite (`P001`–`P200`)**, and a Panic-Firewalled **C99 / Python `ctypes` / Fortran 2008 `iso_c_binding` FFI** layer.

## Workspace Layout (10 Strictly Layered Crates)

| Layer | Crate | Safety | Responsibility |
| :--- | :--- | :--- | :--- |
| **L0** | `axiom-core` | `#![forbid(unsafe_code)]` | 14 DTypes (`F64`/`F32`/`F16`/`BF16`/`FP8 E4M3`/`FP8 E5M2`/`MXFP4`/`NF4`/`BitPacked1`), `Philox4x32-10` RNG, 0-ULP `DoubleDouble`/`ReproSum`, **Metaheuristics & Search** (`A*`, `Beam`, `SA`, `PSO`, `DE`, `sep-CMA-ES`, `Nelder-Mead`, `2-Opt`, `ACO`, `Tabu`, `Submodular`, `NSGA-II`, `GP-EI`, `UCB1`) |
| **L0.5** | `axiom-pal` | Isolated OS Firewall | Zero-dep `dlopen`/`dlsym`/`dlclose`, `ForkEpochStamp`, `NumaNodeId`, `HugePagePolicy`, 64B `AlignedBuffer`, CPUID ISA probe |
| **L1** | `axiom-hal` | Isolated SIMD/FFI | **AVX-512F (512-bit)** + AVX2+FMA tiled multi-threaded GEMM, 0-ULP Repro GEMM, live Vulkan (`VkInstance` + physical compute queues) & CUDA/NVRTC `dlopen` bridges, Slab `MemoryPool`, `AmpController`/`GradScaler` |
| **L2** | `axiom-tensor` | `#![forbid(unsafe_code)]` | Zero-copy strided `Tensor<S>`, 4-state typestate (`Unchecked` -> `Finite` -> `MaskSafe` -> `Normalized`), O(nnz) LSD Radix-Sort `CooMatrix -> CsrMatrix`, pure-Rust Safetensors v1 I/O |
| **L3** | `axiom-ir` | `#![forbid(unsafe_code)]` | SSA `IrGraph`, CSE + operator fusion + DCE, interval-coloring `MemoryPlan`, **Compiler Autotune Heuristics** (Roofline tile, XOR Swizzle, Split-K, Peak-Liveness scheduling, `O(√L)` checkpointing, sequence bucketing), CPU executor + CUDA/WGSL/Metal/HIP codegen |
| **L4** | `axiom-autograd` | `#![forbid(unsafe_code)]` | Reverse-mode `Tape` VJP + Forward-mode `Dual` JVP + 4th-order Richardson `GradientChecker` + Welford `GradHealthMonitor` |
| **L4.5** | `axiom-nn` | `#![forbid(unsafe_code)]` | **Frontier DL & Heuristics** (`MlaAttention`, `AuxFreeMoE`, `SelectiveSsm`, `GatedDeltaNet`, `DiffAttn`, `Titans`, `RectifiedFlow`, `DiT`, `KAN`, `GraphMesh`, `PatchEmbed2D`, `PUCT MCTS`, `Wanda`, `2:4`, `HAWQ`, `H2O KV`, `Early-Exit`, `MoD`, `Nucleus`/`Min-P`, `PCGrad`, `RRF`, `DPO`/`SimPO`/`GRPO`, `Muon`, `MetLm`) |
| **L4.8** | `metml-weather` | `#![forbid(unsafe_code)]` | Thermo/CAPE/Kessler, PBL/Severe/Aviation/Fire (`Monin-Obukhov`, `Bunkers/SRH/STP`, `FFWI`, `Ellrod CAT`), Typhoon/Climate/Hydro (`Holland`, `Emanuel MPI`, `Dvorak`, `Lorenz-63`, `ENSO`, `AMOC`, `Gaspari-Cohn`, `Barnes`), **Weather Heuristics** (`TC/Front tracker`, `TREC`, `AnEn`, `A* Routing`), SHT, KIM `CubedSphereGrid`, 1D & 3D **`MultiChannelSfno`**, **NetCDF-3** & **GRIB2** |
| **L5** | `axiom-ffi` | Isolated C99 ABI | Panic-Firewalled `libaxiom_ffi.so` (`0x00000300`), C99 [include/axiom_metml.h](include/axiom_metml.h), Python [python/metml.py](python/metml.py), and Fortran 2008 [fortran/axiom_metml_mod.f90](fortran/axiom_metml_mod.f90) |
| **L5** | `axiom-cli` | `#![forbid(unsafe_code)]` | End-to-end showcase, benchmarks, and **200 Executable Use Cases (`--cases`)** documented in [docs/USE_CASES_200.md](docs/USE_CASES_200.md) |

## Quick Start

```bash
# 1. Verify strict 10-crate architecture contracts
python3 scripts/verify_architecture.py

# 2. Lint with zero warnings & run all unit, physics, heuristics, frontier DL, and 200-problem tests
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release

# 3. Run all 200 Atmospheric Science, Heuristics & Frontier DL use-case problems (or filter by keyword/ID)
cargo run --release -p axiom-cli -- --cases
cargo run --release -p axiom-cli -- --cases 휴리스틱
cargo run --release -p axiom-cli -- --cases 태풍
cargo run --release -p axiom-cli -- --cases MCTS

# 4. Build C99 FFI cdylib and verify Python ctypes, C99 (gcc), and Fortran 2008 (gfortran) NWP interop
cargo build --release -p axiom-ffi && python3 python/metml.py
```

See [docs/USE_CASES_200.md](docs/USE_CASES_200.md) for the full 200-problem catalog and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for PlantUML blueprints.
