#![forbid(unsafe_code)]
//! AxiomDL Layer 2 (`metml-tensor`):
//! Zero-copy strided dense tensors with zero-byte phantom typestate numeric safety
//! (`Unchecked`, `Finite`, `MaskSafe`, `Normalized`), O(nnz) LSD Radix-Sort sparse matrices
//! (`CooMatrix`, `CsrMatrix`), and zero-pickle Safetensors v1 I/O.

pub mod io;
pub mod sparse;
pub mod state;
pub mod tensor;

pub use io::{load_safetensors, save_safetensors};
pub use sparse::{CooMatrix, CsrMatrix};
pub use state::{Finite, MaskSafe, Normalized, NumericState, Unchecked};
pub use tensor::{checked_numel, compute_contiguous_strides, Tensor};
