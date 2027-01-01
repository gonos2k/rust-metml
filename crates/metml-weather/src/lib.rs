#![forbid(unsafe_code)]
//! `metml-weather` (Layer 4.8 of `rust-metml`):
//! Pure-Rust, `#![forbid(unsafe_code)]`, 0-ULP-reproducible Meteorology & AI-Weather primitives:
//! - Gaussian & Lat-Lon grids, 0-ULP Area-Weighted RMSE & Anomaly Correlation (ACC)
//! - Equiangular Cubed-Sphere (6 faces, KIM-compatible) <-> Lat-Lon remapping
//! - Orthonormal Real Spherical Harmonics Transform (SHT) & Spherical Laplacian
//! - Spherical Stencil operators & Differentiable Mass/Hydrostatic Conservation Losses
//! - Trainable Spherical Fourier Neural Operator (`SfnoForecaster`)

pub mod grid;
pub mod physics;
pub mod sfno;
pub mod sht;

pub use grid::{
    anomaly_correlation_acc_repro, area_weighted_rmse_repro, gauss_legendre_quadrature,
    CubedSphereGrid, LatLonGrid, EARTH_RADIUS_M,
};
pub use physics::{
    hydrostatic_balance_residual, mass_conserving_mse_loss_and_grad, rossby_haurwitz_wave,
    spherical_divergence, spherical_gradient, PhysicsLossReport, RD_DRY_AIR,
};
pub use sfno::{SfnoForecaster, SfnoStepMetrics};
pub use sht::{SpectralField, SphericalHarmonics};
