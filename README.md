# `rust-metml` (AxiomDL v0.3) — Pure-Rust Local Deep Learning & AI-Weather Framework

Repository: <https://github.com/gonos2k/rust-metml>

**`rust-metml` (AxiomDL v0.3)** is a zero-external-dependency (core) pure-Rust deep learning and meteorological AI framework inspired by [SynOP](https://github.com/synop-rs/SynOP) (`arca.live/b/aihomelab/194080365`), evolved with strict layer containment, **AVX-512F + AVX2+FMA** runtime SIMD dispatch, **0-ULP Double-Double** deterministic numerics, 4-state phantom typestate safety, a unified SSA + `TileSchedule` multi-target compiler, a dedicated **`metml-weather`** operational domain engine (SHT, KIM-compatible Cubed-Sphere remapping, 0-ULP RMSE/ACC/Ensemble CRPS, physics conservation losses, 1D & 3D **Multi-Channel SFNO**, zero-dep **NetCDF-3 Classic** & **WMO GRIB2** binary codecs), and a Panic-Firewalled **C99 / Python `ctypes` / Fortran 2008 `iso_c_binding` FFI** layer.

## Workspace Layout (10 Strictly Layered Crates)

| Layer | Crate | Safety | Responsibility |
| :--- | :--- | :--- | :--- |
| **L0** | `axiom-core` | `#![forbid(unsafe_code)]` | 14 DTypes (`F64`/`F32`/`F16`/`BF16`/`FP8 E4M3`/`FP8 E5M2`/`MXFP4`/`NF4`/`BitPacked1`), `Philox4x32-10` RNG, 0-ULP `DoubleDouble`/`ReproSum`, `MutabilityState`, `PrecisionPolicy` |
| **L0.5** | `axiom-pal` | Isolated OS Firewall | Zero-dep `dlopen`/`dlsym`/`dlclose`, `ForkEpochStamp`, `NumaNodeId`, `HugePagePolicy`, 64B `AlignedBuffer`, CPUID ISA probe |
| **L1** | `axiom-hal` | Isolated SIMD/FFI | **AVX-512F (512-bit)** + AVX2+FMA tiled multi-threaded GEMM, 0-ULP Repro GEMM, live Vulkan (`VkInstance` + physical compute queues) & CUDA/NVRTC `dlopen` bridges, Slab `MemoryPool`, `AmpController`/`GradScaler` |
| **L2** | `axiom-tensor` | `#![forbid(unsafe_code)]` | Zero-copy strided `Tensor<S>`, 4-state typestate (`Unchecked` -> `Finite` -> `MaskSafe` -> `Normalized`), O(nnz) LSD Radix-Sort `CooMatrix -> CsrMatrix`, pure-Rust Safetensors v1 I/O |
| **L3** | `axiom-ir` | `#![forbid(unsafe_code)]` | SSA `IrGraph`, CSE + operator fusion (`FusedMatMulAddSiLU`, `FusedResidualRmsNorm`, `FusedSwiGLU`) + DCE, interval-coloring `MemoryPlan`, unified `TileSchedule` CPU executor + CUDA/WGSL/Metal/HIP codegen |
| **L4** | `axiom-autograd` | `#![forbid(unsafe_code)]` | Reverse-mode `Tape` VJP + Forward-mode `Dual` JVP + 4th-order Richardson `GradientChecker` + Welford `GradHealthMonitor` |
| **L4.5** | `axiom-nn` | `#![forbid(unsafe_code)]` | **Byte-Level BPE Tokenizer**, RoPE+YaRN, `QuantizedLinear` (`FP8`/`MXFP4`/`NF4`), `PagedKvCache` + `RadixPrefixCache`, `AdamW` & `Muon` (Newton-Schulz), `LoRAAdapter`, `GRPO`, trainable/inferable `AxiomLm` |
| **L4.8** | `metml-weather` | `#![forbid(unsafe_code)]` | Gaussian `LatLonGrid`, 0-ULP WMO RMSE/ACC/Ensemble CRPS, KIM 6-face `CubedSphereGrid`, orthonormal Real **SHT**, mass/hydrostatic physics losses, 1D & 3D **`MultiChannelSfno`**, zero-dep **NetCDF-3 Classic (`CDF\x01`)** & **WMO GRIB2** codecs |
| **L5** | `axiom-ffi` | Isolated C99 ABI | Panic-Firewalled `libaxiom_ffi.so` (`0x00000300`), C99 [include/axiom_metml.h](include/axiom_metml.h), Python [python/metml.py](python/metml.py), and Fortran 2008 [fortran/axiom_metml_mod.f90](fortran/axiom_metml_mod.f90) |
| **L5** | `axiom-cli` | `#![forbid(unsafe_code)]` | End-to-end showcase (PAL/HAL, Typestate, Radix Sparse, TileIR, BPE Text AxiomLM, 3D-SFNO + NetCDF/GRIB2 + CRPS, AVX-512F & Quantization Benchmarks) |

## Quick Start

```bash
# 1. Verify strict 10-crate architecture contracts (acyclic layers, zero external deps, unsafe firewall, docs/PlantUML/FFI sync)
python3 scripts/verify_architecture.py

# 2. Lint with zero warnings across all 10 crates
cargo clippy --workspace --all-targets -- -D warnings

# 3. Run all unit, autograd Richardson, NetCDF-3/GRIB2, CRPS, and 3D-SFNO physics tests in release mode
cargo test --workspace --release

# 4. Build C99 FFI cdylib and verify Python ctypes, C99 (gcc), and Fortran 2008 (gfortran) NWP interop
cargo build --release -p axiom-ffi
python3 python/metml.py
gcc -std=c99 -O2 -Wall -Wextra -Werror c_tests/test_c99_bridge.c -Ltarget/release -laxiom_ffi -Wl,-rpath,"$PWD/target/release" -lm -o target/release/test_c99_bridge && ./target/release/test_c99_bridge
gfortran -std=f2008 -O2 -Wall -Werror -Jtarget/release fortran/axiom_metml_mod.f90 fortran/test_kim_bridge.f90 -Ltarget/release -laxiom_ffi -Wl,-rpath,"$PWD/target/release" -o target/release/test_kim_bridge && ./target/release/test_kim_bridge

# 5. Run full end-to-end demo & AVX-512F / Quantization benchmarks
cargo run --release -p axiom-cli
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and `docs/architecture/*.puml` for PlantUML blueprints and the SynOP evolution matrix.
