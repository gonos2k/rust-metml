#![forbid(unsafe_code)]
//! AxiomDL Layer 0 (`axiom-core`):
//! Zero-dependency, `#![forbid(unsafe_code)]` numerical substrate.
//!
//! Provides:
//! - Rich floating-point & sub-byte quantization codecs (`F64`, `F32`, `F16`, `BF16`,
//!   `FP8 E4M3FN`, `FP8 E5M2`, `MXFP4`, `NF4`, `BitPacked1`)
//! - Counter-based parallel `Philox4x32-10` PRNG for thread/accelerator-invariant streams
//! - Deterministic 0-ULP / Double-Double & Neumaier compensated numerics
//! - Mutability & Mixed-Precision policy guards

pub mod dtype;
pub mod philox;
pub mod policy;
pub mod repro;

pub use dtype::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3, f32_to_fp8_e5m2,
    fp8_e4m3_to_f32, fp8_e5m2_to_f32, BitPackedTernary, DType, MxFp4Block, Nf4Block,
};
pub use philox::Philox4x32;
pub use policy::{AxiomError, AxiomResult, MutabilityState, PrecisionPolicy};
pub use repro::{
    repro_dot_f32, repro_sum_f32, repro_sum_f64, DoubleDouble, NeumaierSum, OnlineSoftmaxAcc,
};
