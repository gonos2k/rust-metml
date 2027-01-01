#![forbid(unsafe_code)]
//! `metml-weather` (Layer 4.8 of `rust-metml`):
//! Pure-Rust, `#![forbid(unsafe_code)]`, 0-ULP-reproducible Meteorology & AI-Weather primitives:
//! - Gaussian & Lat-Lon grids, 0-ULP Area-Weighted RMSE, Anomaly Correlation (ACC), & Ensemble CRPS
//! - Equiangular Cubed-Sphere (6 faces, KIM-compatible) <-> Lat-Lon remapping
//! - Orthonormal Real Spherical Harmonics Transform (SHT) & Spherical Laplacian
//! - Spherical Stencil operators & Differentiable Mass/Hydrostatic Conservation Losses
//! - Trainable Single- & Multi-Channel 3D Spherical Fourier Neural Operators (`SfnoForecaster`, `MultiChannelSfno`)
//! - Zero-dependency NetCDF-3 Classic (`CDF\x01`) & WMO FM-92 GRIB2 binary codecs

pub mod grid;
pub mod io;
pub mod physics;
pub mod sfno;
pub mod sht;

pub use grid::{
    anomaly_correlation_acc_repro, area_weighted_rmse_repro, gauss_legendre_quadrature,
    CubedSphereGrid, LatLonGrid, EARTH_RADIUS_M,
};
pub use io::{
    decode_grib2_message, decode_netcdf3_classic, encode_grib2_message, encode_netcdf3_classic,
    read_netcdf3_file, write_netcdf3_file, Grib2Message, Grib2Packing, NetCdfDataset,
    NetCdfVariable,
};
pub use physics::{
    area_weighted_ensemble_crps_repro, hydrostatic_balance_residual,
    mass_conserving_mse_loss_and_grad, rossby_haurwitz_wave, spherical_divergence,
    spherical_gradient, EnsembleSkillReport, PhysicsLossReport, RD_DRY_AIR,
};
pub use sfno::{MultiChannelSfno, MultiChannelSfnoMetrics, SfnoForecaster, SfnoStepMetrics};
pub use sht::{SpectralField, SphericalHarmonics};
