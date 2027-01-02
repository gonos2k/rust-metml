# `rust-metml` (MetML v0.8.0) — Pure-Rust All-Algorithms, Deep Learning & Earth-System AI Framework

Repository: <https://github.com/gonos2k/rust-metml>

**`rust-metml` (MetML v0.8.0)** is a zero-external-dependency (core) pure-Rust scientific computing, canonical CS/geometry/crypto/numerical algorithms, statistical/Bayesian/causal ML, frontier deep learning, and full Earth-system/atmospheric/oceanic AI framework hardened end-to-end across **10 unified `metml-*` crates** (incorporating 103 cumulative adversarial red-team remediations across v0.6–v0.8):
- **Zero external `crates.io` dependencies** across all 10 workspace crates (`#![forbid(unsafe_code)]` across 7 safe crates; `unsafe` confined strictly to 5 OS/SIMD/FFI firewall files).
- **AVX-512F + AVX2+FMA** runtime SIMD dispatch & **106-bit Double-Double** order-invariant deterministic numerics.
- **Canonical CS, Graph, Flow, Geometry, Succinct, ECC & Cryptographic Algorithms** (`FFT`/`IFFT`, `Welch PSD`, `Haar`/`Daubechies-4` Wavelets, `Dijkstra`, `Bellman-Ford`, `Floyd-Warshall`, `Kruskal MST`, `Dinic Max-Flow`, `Hungarian`, `Tarjan SCC`, `Kahn`, `0/1 Knapsack`, `DTW`, `Levenshtein`, `KMP`, `Huffman`, `Count-Min Sketch`, `Vitter Reservoir`, **`Convex Hull`**, **`Sutherland-Hodgman Clipping`**, **`RDP`**, **`2D KD-Tree`**, **`Voronoi/Shepard IDW`**, **`Fenwick` & `Segment Tree`**, **`Suffix Array + Kasai LCP`**, **`BWT + RLE`**, **`Bloom Filter` & `HyperLogLog`**, **`CRC-32`**, **`Hamming(8,4) SECDED`**, **`FIPS 180-4 SHA-256` & `HMAC-SHA256`**, **`Deterministic 64-bit Miller-Rabin`**, **`Shamir GF(p) Secret Sharing`**) + **Metaheuristics** (`A*`, `Beam`, `SA`, `PSO`, `DE`, `sep-CMA-ES`, `Nelder-Mead`, `2-Opt`, `ACO`, `Tabu`, `Submodular`, `NSGA-II`).
- **Dense/Sparse Numerical Linear Algebra, Spectral/FEM, Stiff/Symplectic ODEs & Optimal Control** (`LU`, `Cholesky`, `Householder QR`, `Jacobi Eigen`, `One-Sided Jacobi SVD` + `Pseudoinverse`, **`Lanczos`**, **`Padé [6/6] exp(A)`**, Sparse `CG` / `PCG` / `GMRES(m)`, `Multigrid V-Cycle`, **`1D P1 FEM`**, **`Chebyshev Spectral Collocation`**, **`Adaptive Gauss-Kronrod G7-K15`**, **`Cubic Natural Splines` & `Barycentric Chebyshev`**, **`Savitzky-Golay`**, **`Brent` & `Broyden`**, **`Implicit Backward Euler`**, **`Dormand-Prince RK45`**, **`Symplectic Velocity-Verlet`**, **`Box-QP` & `Augmented Lagrangian QP`**, **`Lee-Seung NMF`**, `L-BFGS`, `Levenberg-Marquardt`, `FISTA` / `ADMM LASSO`, `Simplex LP`, `Discrete LQR` / `Riccati`).
- **Statistical/Bayesian/Causal ML, Bandits & Frontier 2025–2027 Deep Learning / RL / Secure AI** (`K-Means++`, `Spectral Clustering`, `DBSCAN`, `GMM-EM`, `HMM`, `RBF SVM SMO`, `KRR`, `GBDT`, **`Exact Cholesky GPR`**, **`UCB1` / `Thompson Sampling` / `LinUCB`**, **`Huber IRLS` / `Logistic Newton` / `RANSAC`**, **`Pinball` & `Conformalized Quantile Regression (CQR)`**, **`Fisher LDA` & `KDE`**, **`Isolation Forest` & `LOF`**, **`Pearl Backdoor Causal ATE` & `Granger Causality`**, **`Kaplan-Meier` & `Ordinary Kriging`**, `RTS Smoother`, `Particle Filter`, `HMC`, `PageRank`, `Sinkhorn OT`, **`FlashAttention-2`**, **`xLSTM (sLSTM)`**, **`Mamba-2 SSD`**, **`DeepSeek Aux-Loss-Free MoE`**, **`OT Flow Matching` & `Consistency Distillation`**, **`1D FNO` / `PINN` / `GraphCast MPNN`**, `GAE`/`PPO`/`Q-Learning`/**`Twin-Q`**, `InfoNCE`, **`DPO`**, **`Lion` & `SAM`**, **`TIES-Merging`**, **`AWQ INT4`**, **`Matryoshka`**, **`Bonawitz Secure Aggregation`**, `Neural ODE`, `Shapley`, `Integrated Gradients`, `DP-SGD`, **`MetLm`**).
- **Full Earth-System, Radar/Satellite, Atmospheric Chemistry, Hydrology, Cryosphere & NWP PDEs (`metml-weather`)** (`WENO5` SSP-RK3, `Rusanov` SWE, `Thomas` / `Crank-Nicolson`, `FFT` Poisson, `Arakawa` Jacobian, `Lorenz-96` **Strong-Constraint 4D-Var** & **`ETKF`**, `Lyapunov`, `SVD EOF`, `Two-Stream` radiation, `QG Omega` & `EP Flux`, `Stommel` & **`Munk` WBC**, `Pierson-Moskowitz` waves, **`UNESCO Seawater Cabbeling`**, `Köhler` CCN & **`Kessler` Warm-Rain Microphysics**, **`Dual-Pol Radar (Z_H, Z_DR, K_DP)` & `Doppler Unwrapping`**, **`Planck` / `Split-Window SST` / `Rodgers OEM`**, **`Chapman` Ozone / `Leighton` Stiff NOx-O3 / `Pasquill-Gifford` Plume**, **`Penman-Monteith ET0` / `Green-Ampt` / `Muskingum` Flood Routing / `Snowpack` & `Stefan Sea-Ice`**, **`Budyko-Sellers` Ice-Albedo EBM**, `FSS`, `Rank Histogram`, Holmes-Featherstone $T255+$ SHT, KIM `CubedSphereGrid`, **`SfnoForecaster` & `MultiChannelSfno`**, **NetCDF-3** & **WMO FM-92 GRIB2**).
- **400-Problem Executable Use-Case Suite (`P001`–`P400`, 30 Domains)** and Panic-Firewalled **C99 / Python `ctypes` / Fortran 2008 `iso_c_binding` FFI** (`libmetml_ffi.so`, `ABI 0x00000800`).

## Workspace Layout (10 Strictly Layered `metml-*` Crates)

| Layer | Crate | Safety | Responsibility |
| :--- | :--- | :--- | :--- |
| **L0** | `metml-core` | `#![forbid(unsafe_code)]` | 14 DTypes (`F64`/`F32`/`F16`/`BF16`/`FP8`/`MXFP4`/`NF4`/`BitPacked1`), `Philox4x32-10`, 106-bit `DoubleDouble`/`ReproSum`, **CS/Graph/Signal** (`FFT`, `Welch`, `Haar`/`Db4`, `Dijkstra`, `Bellman-Ford`, `Floyd-Warshall`, `Kruskal`, `Dinic`, `Hungarian`, `Tarjan`, `Kahn`, `Knapsack`, `DTW`, `KMP`, `Huffman`, `CMS`, `Vitter`), **Geometry/Succinct/Crypto** (`Convex Hull`, `Clipping`, `RDP`, `KDTree2D`, `Voronoi`, `Fenwick`/`Segment`, `SA`/`BWT`, `Bloom`/`HLL`, `CRC-32`, `Hamming(8,4)`, `SHA-256`/`HMAC`, `Miller-Rabin`, `Shamir`), **Metaheuristics** |
| **L0.5** | `metml-pal` | Isolated OS Firewall | Lifetime-bound `Symbol<'lib>` `dlopen`/`dlsym`/`dlclose`, `AtomicU64` `ForkEpochStamp`, `NumaNodeId`, `HugePagePolicy`, 64B `AlignedBuffer`, CPUID ISA probe |
| **L1** | `metml-hal` | Isolated SIMD/FFI | **AVX-512F (512-bit)** + AVX2+FMA tiled multi-threaded GEMM, Repro GEMM, RAII-guarded live Vulkan (`VkInstanceGuard` + physical compute queues), CUDA/NVRTC & ROCm `dlopen` bridges, zero-scrubbed `MemoryPool`, `AmpController`/`GradScaler` |
| **L2** | `metml-tensor` | `#![forbid(unsafe_code)]` | Zero-copy strided `Tensor<S>`, 4-state typestate (`Unchecked` -> `Finite` -> `MaskSafe` -> `Normalized`), LSD Radix-Sort `CooMatrix -> CsrMatrix`, Safetensors v1, **Dense/Sparse Linalg, Spectral/FEM, ODEs & Control** (`LU`, `Cholesky`, `QR`, `Jacobi`/`Lanczos`, `Padé exp(A)`, `CG`/`PCG`/`GMRES`, `Multigrid`, `1D FEM`, `Chebyshev`, `Gauss-Kronrod`, `Splines`, `Savitzky-Golay`, `Brent`/`Broyden`, `Backward Euler`, `RK45`, `Verlet`, `Box/AL-QP`, `NMF`, `L-BFGS`, `LM`, `FISTA`/`ADMM`, `Simplex`, `DLQR`) |
| **L3** | `metml-ir` | `#![forbid(unsafe_code)]` | Shape-verified SSA `IrGraph`, CSE + operator fusion + DCE, Best-Fit `MemoryPlan`, **Compiler Autotune Heuristics** (Roofline tile, XOR Swizzle, Split-K, Peak-Liveness, `O(√L)` checkpointing), CPU executor + register-tiled CUDA/WGSL/Metal/HIP codegen |
| **L4** | `metml-autograd` | `#![forbid(unsafe_code)]` | Reverse-mode `Tape` VJP (`rope`, `causal_gqa_attention`, `OnlineSoftmaxAcc` `cross_entropy`, `mse_loss`) + Forward-mode `Dual` JVP + NaN-strict 4th-order Richardson `GradientChecker` + Welford `GradHealthMonitor` |
| **L4.5** | `metml-nn` | `#![forbid(unsafe_code)]` | **Statistical/Bayesian/Causal ML & Bandits** (`K-Means++`, `Spectral`, `DBSCAN`, `GMM-EM`, `HMM`, `RBF SVM`, `KRR`, `GBDT`, `GPR`, `UCB1`/`Thompson`/`LinUCB`, `Huber`, `Logistic`, `RANSAC`, `CQR`, `LDA`/`KDE`, `iForest`/`LOF`, `Pearl Backdoor`, `Granger`, `Kaplan-Meier`, `Kriging`, `RTS`, `SMC`, `HMC`, `PageRank`), **Frontier DL/RL/SecAgg** (`Sinkhorn`, `FlashAttention-2`, `sLSTM`, `Mamba-2 SSD`, `Aux-Free MoE`, `CFM`/`Consistency`, `FNO`/`PINN`/`MPNN`, `GAE`/`PPO`/`Q-Learn`/`Twin-Q`, `InfoNCE`, `DPO`, `Lion`/`SAM`, `TIES`, `AWQ`, `Matryoshka`, `Bonawitz SecAgg`, `Shapley`, `IG`, `DP-SGD`, **`MetLm`**) |
| **L4.8** | `metml-weather` | `#![forbid(unsafe_code)]` | **High-Order NWP & Assimilation** (`WENO5`, `Rusanov SWE`, `Thomas`/`Crank-Nicolson`, `FFT Poisson`, `Arakawa`, `Lorenz-96 4D-Var`, `ETKF`, `Lyapunov`, `EOF`), **Earth-System/Radar/Sat/Chem/Hydro/Climate** (`Dual-Pol Radar`, `Doppler Unwrap`, `Planck`/`SST`/`Rodgers OEM`, `Chapman`/`Leighton`/`Plume`, `Köhler`/`Kessler`, `Penman-Monteith`/`Green-Ampt`/`Muskingum`, `Snowpack`/`Stefan Ice`, `UNESCO Cabbeling`/`Stommel`/`Munk`, `Budyko-Sellers EBM`, `FSS`, `Rank Histogram`), $T255+$ SHT, KIM `CubedSphereGrid`, **`SfnoForecaster` & `MultiChannelSfno`**, **NetCDF-3** & **WMO FM-92 GRIB2** |
| **L5** | `metml-ffi` | Isolated C99 ABI | Panic-Firewalled `libmetml_ffi.so` (`0x00000800`) with alignment/aliasing/overflow checks, C99 [include/axiom_metml.h](include/axiom_metml.h), Python [python/metml.py](python/metml.py), and Fortran 2008 [fortran/axiom_metml_mod.f90](fortran/axiom_metml_mod.f90) |
| **L5** | `metml-cli` | `#![forbid(unsafe_code)]` | End-to-end showcase, benchmarks, and **400 Executable Use Cases (`--cases`)** documented in [docs/USE_CASES_400.md](docs/USE_CASES_400.md) |

## Quick Start

```bash
# 1. Verify strict 10-crate metml-* architecture, unsafe-firewall & ABI/symbol parity contracts
python3 scripts/verify_architecture.py

# 2. Lint with zero warnings & run all unit, adversarial, physics, and 400-problem tests (debug & release)
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --release

# 3. Run all 400 All-Algorithms, Earth-System Science & Frontier AI use-case problems (or filter by keyword/ID)
cargo run --release -p metml-cli -- --cases
cargo run --release -p metml-cli -- --cases Mamba-2
cargo run --release -p metml-cli -- --cases Rodgers
cargo run --release -p metml-cli -- --cases Shamir
cargo run --release -p metml-cli -- --cases P400

# 4. Build C99 FFI cdylib (libmetml_ffi.so) and verify Python ctypes, C99 ASan/UBSan (gcc), and Fortran 2008 (gfortran) NWP interop
cargo build --release -p metml-ffi && python3 python/metml.py
```

See [docs/USE_CASES_400.md](docs/USE_CASES_400.md) for the full 400-problem catalog across 30 domains and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for PlantUML blueprints.
