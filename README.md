# `rust-metml` (MetML v0.7.0) — Pure-Rust All-Algorithms, Deep Learning & AI-Weather Framework

Repository: <https://github.com/gonos2k/rust-metml>

**`rust-metml` (MetML v0.7.0)** is a zero-external-dependency (core) pure-Rust scientific computing, canonical CS/numerical algorithms, statistical/Bayesian ML, frontier deep learning, and meteorological/oceanic AI framework hardened end-to-end across **10 unified `metml-*` crates** with strict layer containment:
- **Zero external `crates.io` dependencies** across all 10 workspace crates (`#![forbid(unsafe_code)]` across 7 safe crates; `unsafe` confined strictly to 5 OS/SIMD/FFI firewall files).
- **AVX-512F + AVX2+FMA** runtime SIMD dispatch & **106-bit Double-Double** order-invariant deterministic numerics.
- **Canonical CS, Graph, Flow, DP, Entropy & Spectral Algorithms** (`FFT`/`IFFT`, `Welch PSD`, `Haar`/`Daubechies-4` Wavelets, `Dijkstra`, `Bellman-Ford`, `Floyd-Warshall`, `Kruskal MST` + `Union-Find`, `Dinic Max-Flow/Min-Cut`, `Hungarian Kuhn-Munkres`, `Tarjan SCC`, `Kahn TopoSort`, `0/1 Knapsack DP`, `DTW`, `Levenshtein`, `KMP`, `Huffman`, `Count-Min Sketch`, `Vitter Reservoir`) + **Metaheuristics** (`A*`, `Beam`, `SA`, `PSO`, `DE`, `sep-CMA-ES`, `Nelder-Mead`, `2-Opt`, `ACO`, `Tabu`, `Submodular`, `NSGA-II`, `GP-EI`, `UCB1`).
- **Dense/Sparse Numerical Linear Algebra, Convex Optimization & Optimal Control** (`LU`, `Cholesky`, `Householder QR`, `Jacobi Eigen`, `One-Sided Jacobi SVD` + `Pseudoinverse`, Sparse `CG` / `PCG` / `GMRES(m)`, `Geometric Multigrid V-Cycle`, `L-BFGS`, `Levenberg-Marquardt`, `FISTA` / `ADMM LASSO`, `Simplex LP`, `Discrete LQR` / `Riccati`).
- **Statistical/Bayesian ML & Frontier 2025–2027 Deep Learning / RL / XAI** (`K-Means++`, `Spectral Clustering`, `DBSCAN`, `GMM-EM`, `HMM Forward/Viterbi`, `RBF SVM SMO`, `KRR`, `GBDT`, `RTS Kalman Smoother`, `SMC Particle Filter`, `Hamiltonian Monte Carlo`, `PageRank`, `Split Conformal Prediction`, `Sinkhorn Optimal Transport`, **`FlashAttention-2`** Tiled Online Kernel, **`xLSTM (sLSTM)`**, `GAE`/`PPO`/`Q-Learning`, `InfoNCE`, `Neural ODE`, `Exact Shapley`, `Integrated Gradients`, `DP-SGD`, Decoupled-RoPE `MlaAttention`, `AuxFreeMoE`, `SelectiveSsm`, `GatedDeltaNet`, `DiffAttn`, `Titans`, `RectifiedFlow`, `DiT`, `KAN`, `GraphMesh`, `PUCT MCTS`, `Wanda`, `2:4 Sparsity`, `Muon`, full-RoPE + `PagedKvCache` **`MetLm`**).
- **Atmospheric, Oceanic & Earth-System Numerical Physics & AI-Weather (`metml-weather`)** (`WENO5` SSP-RK3 shock-capturing advection, `Rusanov` Shallow-Water Riemann solver, `Thomas` / `Crank-Nicolson` implicit diffusion, `FFT` spectral Poisson inversion, `Arakawa` energy/enstrophy-conserving Jacobian, `Lorenz-96` **Strong-Constraint 4D-Var** w/ exact RK4 adjoint, **`ETKF`** square-root filter, `Benettin` maximal Lyapunov exponent, `SVD EOF` teleconnections, `Two-Stream` cloud radiation, `QG Omega` & `Eliassen-Palm` flux, `Stommel` Western Boundary Current, `Pierson-Moskowitz` wave spectrum, `Köhler` CCN droplet activation, `Fractions Skill Score (FSS)`, `Talagrand Rank Histogram`, 20 m RK2 CAPE/CIN, Holmes-Featherstone $T255+$ SHT, KIM `CubedSphereGrid`, multi-block nonlinear $SO(3)$/`GELU` **`SfnoForecaster` & `MultiChannelSfno`**, **NetCDF-3 `UNLIMITED`** & **WMO FM-92 GRIB2**).
- **300-Problem Executable Use-Case Suite (`P001`–`P300`, 24 Domains)** and Panic-Firewalled **C99 / Python `ctypes` / Fortran 2008 `iso_c_binding` FFI** (`libmetml_ffi.so`, `ABI 0x00000600`).

## Workspace Layout (10 Strictly Layered `metml-*` Crates)

| Layer | Crate | Safety | Responsibility |
| :--- | :--- | :--- | :--- |
| **L0** | `metml-core` | `#![forbid(unsafe_code)]` | 14 DTypes (`F64`/`F32`/`F16`/`BF16`/`FP8`/`MXFP4`/`NF4`/`BitPacked1`), `Philox4x32-10`, 106-bit `DoubleDouble`/`ReproSum`, **CS/Graph/Signal Algorithms** (`FFT`, `Welch`, `Haar`/`Db4`, `Dijkstra`, `Bellman-Ford`, `Floyd-Warshall`, `Kruskal`, `Dinic`, `Hungarian`, `Tarjan`, `Kahn`, `Knapsack`, `DTW`, `KMP`, `Huffman`, `CMS`, `Vitter`), **Metaheuristics** (`A*`, `Beam`, `SA`, `PSO`, `DE`, `CMA-ES`, `Nelder-Mead`, `2-Opt`, `ACO`, `Tabu`, `Submodular`, `NSGA-II`, `GP-EI`, `UCB1`) |
| **L0.5** | `metml-pal` | Isolated OS Firewall | Lifetime-bound `Symbol<'lib>` `dlopen`/`dlsym`/`dlclose`, `AtomicU64` `ForkEpochStamp`, `NumaNodeId`, `HugePagePolicy`, 64B `AlignedBuffer`, CPUID ISA probe |
| **L1** | `metml-hal` | Isolated SIMD/FFI | **AVX-512F (512-bit)** + AVX2+FMA tiled multi-threaded GEMM, Repro GEMM, RAII-guarded live Vulkan (`VkInstanceGuard` + physical compute queues), CUDA/NVRTC & ROCm `dlopen` bridges, zero-scrubbed `MemoryPool`, `AmpController`/`GradScaler` |
| **L2** | `metml-tensor` | `#![forbid(unsafe_code)]` | Zero-copy strided `Tensor<S>`, 4-state typestate (`Unchecked` -> `Finite` -> `MaskSafe` -> `Normalized`) with `ViewState` demotion, LSD Radix-Sort `CooMatrix -> CsrMatrix`, UTF-8 Safetensors v1, **Dense/Sparse Linalg, Optimization & Control** (`LU`, `Cholesky`, `QR`, `Jacobi Eigen`/`SVD`/`Pinv`, `CG`/`PCG`/`GMRES`, `Multigrid`, `L-BFGS`, `LM`, `FISTA`/`ADMM LASSO`, `Simplex LP`, `DLQR`/`Riccati`) |
| **L3** | `metml-ir` | `#![forbid(unsafe_code)]` | Shape-verified SSA `IrGraph`, CSE + operator fusion + DCE, Best-Fit `MemoryPlan`, **Compiler Autotune Heuristics** (Roofline tile, XOR Swizzle, Split-K, Peak-Liveness, `O(√L)` checkpointing, sequence bucketing), CPU executor + register-tiled CUDA/WGSL/Metal/HIP codegen |
| **L4** | `metml-autograd` | `#![forbid(unsafe_code)]` | Reverse-mode `Tape` VJP (`rope`, `causal_gqa_attention`, `OnlineSoftmaxAcc` `cross_entropy`, `mse_loss`) + Forward-mode `Dual` JVP + NaN-strict 4th-order Richardson `GradientChecker` + Welford `GradHealthMonitor` |
| **L4.5** | `metml-nn` | `#![forbid(unsafe_code)]` | **Statistical/Bayesian ML** (`K-Means++`, `Spectral`, `DBSCAN`, `GMM-EM`, `HMM`, `RBF SVM SMO`, `KRR`, `GBDT`, `RTS Smoother`, `Particle Filter`, `HMC`, `PageRank`, `Conformal`), **OT/FlashAttn/RL/XAI** (`Sinkhorn`, `FlashAttention-2`, `sLSTM`, `GAE`/`PPO`/`Q-Learning`, `InfoNCE`, `Neural ODE`, `Shapley`, `Integrated Gradients`, `DP-SGD`), & **Frontier DL** (`MlaAttention`, `AuxFreeMoE`, `SelectiveSsm`, `GatedDeltaNet`, `DiffAttn`, `Titans`, `RectifiedFlow`, `DiT`, `KAN`, `GraphMesh`, `PUCT MCTS`, `Wanda`, `2:4`, `Muon`, `PagedKvCache`, **`MetLm`**) |
| **L4.8** | `metml-weather` | `#![forbid(unsafe_code)]` | **High-Order NWP & Assimilation** (`WENO5`, `Rusanov SWE`, `Thomas`/`Crank-Nicolson`, `FFT Poisson`, `Arakawa Jacobian`, `Lorenz-96 4D-Var Adjoint`, `ETKF`, `Lyapunov`, `SVD EOF`), **Radiation/Dynamics/Ocean/Cloud** (`2-Stream`, `QG Omega`, `EP Flux`, `Stommel WBC`, `Wave Dispersion`, `Pierson-Moskowitz`, `Köhler CCN`, `FSS`, `Rank Histogram`), Thermo/PBL/Severe/TC/Climate/Hydro, Holmes-Featherstone $T255+$ SHT, KIM `CubedSphereGrid`, multi-block nonlinear $SO(3)$/`GELU` **`SfnoForecaster` & `MultiChannelSfno`**, **NetCDF-3 (`UNLIMITED`)** & **WMO FM-92 GRIB2** |
| **L5** | `metml-ffi` | Isolated C99 ABI | Panic-Firewalled `libmetml_ffi.so` (`0x00000600`) with alignment/aliasing/overflow checks, C99 [include/axiom_metml.h](include/axiom_metml.h), Python [python/metml.py](python/metml.py), and Fortran 2008 [fortran/axiom_metml_mod.f90](fortran/axiom_metml_mod.f90) |
| **L5** | `metml-cli` | `#![forbid(unsafe_code)]` | End-to-end showcase, benchmarks, and **300 Executable Use Cases (`--cases`)** documented in [docs/USE_CASES_300.md](docs/USE_CASES_300.md) |

## Quick Start

```bash
# 1. Verify strict 10-crate metml-* architecture & unsafe-firewall contracts
python3 scripts/verify_architecture.py

# 2. Lint with zero warnings & run all unit, algorithm, physics, and 300-problem tests (debug & release)
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --release

# 3. Run all 300 All-Algorithms, Atmospheric/Oceanic Science & Frontier DL use-case problems (or filter by keyword/ID)
cargo run --release -p metml-cli -- --cases
cargo run --release -p metml-cli -- --cases WENO5
cargo run --release -p metml-cli -- --cases 4D-Var
cargo run --release -p metml-cli -- --cases FlashAttention
cargo run --release -p metml-cli -- --cases P300

# 4. Build C99 FFI cdylib (libmetml_ffi.so) and verify Python ctypes, C99 ASan/UBSan (gcc), and Fortran 2008 (gfortran) NWP interop
cargo build --release -p metml-ffi && python3 python/metml.py
```

See [docs/USE_CASES_300.md](docs/USE_CASES_300.md) for the full 300-problem catalog across 24 domains and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for PlantUML blueprints.
