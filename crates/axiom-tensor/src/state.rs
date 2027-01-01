//! Zero-byte phantom typestate lattice enforcing NaN/Inf & mask safety at compile time.

mod sealed {
    pub trait Sealed {}
}

/// Sealed marker trait for compile-time tensor numerical invariants.
pub trait NumericState: sealed::Sealed + core::fmt::Debug + Clone + Copy {
    const NAME: &'static str;
}

/// Unvalidated tensor (may contain NaN or Inf, e.g., raw external input).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unchecked;

/// Proven finite tensor: zero NaN and zero +/-Inf elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Finite;

/// Proven mask-safe attention tensor: elements are finite or `-inf`,
/// and every softmax row contains at least one finite element (prevents `0/0 = NaN`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskSafe;

/// Proven probability distribution tensor: finite in `[0, 1]` with row sums equal to `1.0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Normalized;

impl sealed::Sealed for Unchecked {}
impl sealed::Sealed for Finite {}
impl sealed::Sealed for MaskSafe {}
impl sealed::Sealed for Normalized {}

impl NumericState for Unchecked {
    const NAME: &'static str = "Unchecked";
}
impl NumericState for Finite {
    const NAME: &'static str = "Finite";
}
impl NumericState for MaskSafe {
    const NAME: &'static str = "MaskSafe";
}
impl NumericState for Normalized {
    const NAME: &'static str = "Normalized";
}
