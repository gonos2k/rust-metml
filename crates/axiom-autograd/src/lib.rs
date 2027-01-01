#![forbid(unsafe_code)]
//! AxiomDL Layer 4 (`axiom-autograd`):
//! Dual-mode automatic differentiation (Reverse-Mode `Tape` VJP + Forward-Mode `Dual` JVP)
//! and Deep Diagnostics (`GradientChecker` with 4th-order Richardson extrapolation,
//! `GradHealthMonitor` with Welford spike & FP8/BF16 headroom alerts).

pub mod diagnostics;
pub mod dual;
pub mod tape;

pub use diagnostics::{GradHealthReport, GradHealthMonitor, GradientCheckReport, GradientChecker};
pub use dual::Dual;
pub use tape::{Tape, VarId};
