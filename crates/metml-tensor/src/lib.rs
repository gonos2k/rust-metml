#![forbid(unsafe_code)]
//! AxiomDL Layer 2 (`metml-tensor`):
//! Zero-copy strided dense tensors with zero-byte phantom typestate numeric safety
//! (`Unchecked`, `Finite`, `MaskSafe`, `Normalized`), O(nnz) LSD Radix-Sort sparse matrices
//! (`CooMatrix`, `CsrMatrix`), and zero-pickle Safetensors v1 I/O.

pub mod io;
pub mod linalg;
pub mod pde_control_decomp;
pub mod scientific_computing;
pub mod sparse;
pub mod state;
pub mod tensor;

pub use io::{load_safetensors, save_safetensors};
pub use linalg::{
    admm_lasso, cholesky_decompose_f64, cholesky_solve_f64, cholesky_solve_with_factor,
    csr_conjugate_gradient_f64, csr_gmres_f64, csr_preconditioned_cg_f64, dlqr_gain_and_riccati,
    fista_lasso, householder_qr_f64, jacobi_symmetric_eigen_f64, lbfgs_minimize,
    levenberg_marquardt, lu_solve_f64, multigrid_vcycle_poisson_1d, pinv_svd_f64,
    qr_least_squares_f64, simplex_lp_maximize, svd_jacobi_f64, EigenOutcome, KrylovOutcome,
    LbfgsOutcome, LmOutcome, LpOutcome, LqrOutcome, QrOutcome, SvdOutcome,
};
pub use pde_control_decomp::*;
pub use scientific_computing::*;
pub use sparse::{CooMatrix, CsrMatrix};
pub use state::{Finite, MaskSafe, Normalized, NumericState, Unchecked};
pub use tensor::{checked_numel, compute_contiguous_strides, Tensor};
