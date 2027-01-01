//! Mutability control, Mixed-Precision policies, and unified AxiomDL error types.

use crate::dtype::DType;
use core::fmt;

/// Tensor/parameter mutability policy (Layer 0 mutability control).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MutabilityState {
    /// Freely writable activation or trainable master weight.
    Mutable,
    /// Read-only view or frozen inference buffer.
    Immutable,
    /// Frozen pretrained parameter (e.g., base weight under LoRA adapter).
    FrozenParam,
    /// Compressed read-only quantized weight (dequantized on-the-fly during GEMM).
    QuantizedReadOnly,
}

impl MutabilityState {
    #[inline]
    pub const fn allows_write(self) -> bool {
        matches!(self, Self::Mutable)
    }
}

/// Layer 0/1 Mixed-Precision policy decoupling storage, forward compute, accumulation, and backward precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrecisionPolicy {
    pub master_weight: DType,
    pub forward_compute: DType,
    pub backward_compute: DType,
    pub accumulator: DType,
    pub deterministic_repro: bool,
}

impl PrecisionPolicy {
    /// Pure FP32 baseline.
    pub const FP32: Self = Self {
        master_weight: DType::F32,
        forward_compute: DType::F32,
        backward_compute: DType::F32,
        accumulator: DType::F32,
        deterministic_repro: false,
    };

    /// Bit-reproducible FP32 with 0-ULP Double-Double reductions.
    pub const FP32_REPRO: Self = Self {
        master_weight: DType::F32,
        forward_compute: DType::F32,
        backward_compute: DType::F32,
        accumulator: DType::F64,
        deterministic_repro: true,
    };

    /// Consumer/local LLM mixed precision: FP8 E4M3 forward + BF16 backward + FP32 master/accum.
    pub const FP8_FWD_BF16_BWD: Self = Self {
        master_weight: DType::F32,
        forward_compute: DType::Fp8E4M3,
        backward_compute: DType::BF16,
        accumulator: DType::F32,
        deterministic_repro: false,
    };

    /// QLoRA / MXFP4 ultra-low-VRAM regime: MXFP4 storage + BF16 compute + FP32 accum.
    pub const MXFP4_QLORA: Self = Self {
        master_weight: DType::MxFp4,
        forward_compute: DType::BF16,
        backward_compute: DType::BF16,
        accumulator: DType::F32,
        deterministic_repro: false,
    };
}

/// Unified error type across all AxiomDL layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AxiomError {
    ShapeMismatch { expected: Vec<usize>, actual: Vec<usize> },
    InvalidRank { expected: usize, actual: usize },
    NonFiniteDetected { index: usize, detail: String },
    InvalidMask { row: usize, detail: String },
    ImmutableMutation(MutabilityState),
    UnsupportedDType(DType),
    PalError(String),
    HalError(String),
    IoError(String),
    IrError(String),
    InvalidArgument(String),
}

impl fmt::Display for AxiomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "shape mismatch: expected {expected:?}, got {actual:?}")
            }
            Self::InvalidRank { expected, actual } => {
                write!(f, "invalid rank: expected {expected}, got {actual}")
            }
            Self::NonFiniteDetected { index, detail } => {
                write!(f, "non-finite value detected at index {index}: {detail}")
            }
            Self::InvalidMask { row, detail } => {
                write!(f, "invalid attention mask at row {row}: {detail}")
            }
            Self::ImmutableMutation(state) => {
                write!(f, "attempted mutation on non-writable state {state:?}")
            }
            Self::UnsupportedDType(dt) => write!(f, "unsupported dtype: {dt}"),
            Self::PalError(s) => write!(f, "PAL error: {s}"),
            Self::HalError(s) => write!(f, "HAL error: {s}"),
            Self::IoError(s) => write!(f, "I/O error: {s}"),
            Self::IrError(s) => write!(f, "IR error: {s}"),
            Self::InvalidArgument(s) => write!(f, "invalid argument: {s}"),
        }
    }
}

impl std::error::Error for AxiomError {}

pub type AxiomResult<T> = Result<T, AxiomError>;
