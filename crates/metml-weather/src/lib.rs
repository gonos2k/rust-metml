#![forbid(unsafe_code)]
//! `metml-weather` (Layer 4.8 of `rust-metml`):
//! Pure-Rust, `#![forbid(unsafe_code)]`, 0-ULP-reproducible Meteorology & AI-Weather primitives:
//! - Gaussian & Lat-Lon grids, 0-ULP Area-Weighted RMSE, Anomaly Correlation (ACC), & Ensemble CRPS
//! - Equiangular Cubed-Sphere (6 faces, KIM-compatible) <-> Lat-Lon remapping
//! - Orthonormal Real Spherical Harmonics Transform (SHT) & Spherical Laplacian
//! - Atmospheric thermodynamics, CAPE/CIN, LCL, Wet-Bulb, Kessler microphysics, EBM, Planck, Radar, Plume
//! - Synoptic dynamics (Coriolis, Geostrophic/Thermal/Gradient wind, Vorticity, Ertel PV, Eady, Ekman, Semi-Lagrangian)
//! - Data Assimilation & WMO Verification (Optimal Interpolation, Kalman/EnKF, Huber QC, Brier/BSS, POD/FAR/CSI/ETS)
//! - Trainable Single- & Multi-Channel 3D Spherical Fourier Neural Operators (`SfnoForecaster`, `MultiChannelSfno`)
//! - Zero-dependency NetCDF-3 Classic (`CDF\x01`) & WMO FM-92 GRIB2 binary codecs

pub mod advanced_atmos;
pub mod assimilation;
pub mod boundary_severe;
pub mod climate_hydro;
pub mod dynamics;
pub mod earth_system;
pub mod grid;
pub mod heuristics_met;
pub mod io;
pub mod physics;
pub mod sfno;
pub mod sht;
pub mod space_climate_energy;
pub mod thermo;

pub use earth_system::*;
pub use space_climate_energy::*;

pub use advanced_atmos::{
    arakawa_jacobian_2d_periodic, crank_nicolson_diffusion_1d, eliassen_palm_flux,
    eof_teleconnection_svd, etkf_ensemble_update, fft_poisson_1d_periodic,
    fractions_skill_score_2d, gravity_wave_dispersion_wavenumber,
    kohler_critical_radius_and_supersat, lorenz63_maximal_lyapunov_exponent,
    lorenz96_4dvar_assimilate, lorenz96_rk4_step, pierson_moskowitz_wave_spectrum,
    qg_omega_vertical_velocity_1d, rusanov_shallow_water_1d,
    stommel_western_boundary_meridional_velocity, talagrand_rank_histogram,
    thomas_tridiagonal_solve, two_stream_radiative_transfer, weno5_periodic_advect_rk3,
    EofOutcome, FourDVarOutcome, Lorenz96FourDVarConfig,
};
pub use assimilation::{
    brier_and_skill_score_repro, contingency_verification, enkf_scalar_update,
    kalman_filter_1d_cycle, optimal_interpolation_1d, quality_control_huber, ContingencyScores,
};
pub use boundary_severe::{
    bergeron_ice_vs_water_vapor_pa, bulk_aerodynamic_fluxes_wm2, bunkers_storm_motion_and_srh,
    chapman_ozone_and_leighton_pss, convective_heuristic_indices,
    ehi_and_significant_tornado_parameter, ellrod_cat_ti1_and_icing_potential,
    fosberg_fire_weather_index, gradient_richardson_number, heat_index_wind_chill_wbgt_c,
    log_wind_profile_and_turbine_kw, marshall_palmer_lwc_and_rain_rate, monin_obukhov_length_m,
    solar_insolation_and_two_stream_temp, VON_KARMAN_K,
};
pub use climate_hydro::{
    adaptive_cfl_timestep_heuristic, barnes_successive_correction_2pass,
    budyko_ice_albedo_hysteresis, dvorak_ir_heuristic_intensity, emanuel_mpi_ms,
    enso_recharge_oscillator_integrate, gaspari_cohn_5th_order, holland_typhoon_profile,
    lorenz63_rk4_twin_divergence, mann_kendall_and_sens_slope, priestley_taylor_et0_mm_day,
    robert_asselin_williams_filter, scs_runoff_and_nse_kge, stommel_amoc_equilibrium,
};
pub use heuristics_met::{
    analog_ensemble_heuristic, detect_cold_front_zones_heuristic,
    detect_typhoon_centers_heuristic, quantile_mapping_bias_correction,
    skill_weighted_superensemble_heuristic, trec_optical_flow_nowcast_heuristic,
    weather_routing_astar_typhoon, TyphoonCenterCandidate,
};
pub use dynamics::{
    coriolis_and_beta, eady_baroclinic_growth_and_deformation_radius, ekman_spiral_and_pumping,
    ertel_potential_vorticity_pvu, geostrophic_wind, gradient_wind_speed,
    kinematic_omega_from_divergence, rossby_phase_speed_and_stationary_k,
    semi_lagrangian_periodic_1d, spherical_relative_vorticity, thermal_wind_shear,
    EARTH_OMEGA_RAD_S,
};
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
pub use thermo::{
    brunt_vaisala_freq_sq, compute_cape_cin_repro, dewpoint_from_vapor_pressure_k,
    equivalent_potential_temperature_k, gaussian_plume_concentration, hypsometric_thickness_m,
    kessler_warm_rain_tendency, lifting_condensation_level, moist_adiabatic_lapse_rate,
    planck_brightness_temperature_k, potential_temperature_k, radar_dbz_to_rain_rate_mmhr,
    saturation_mixing_ratio, saturation_vapor_pressure_pa, virtual_temperature_k,
    wet_bulb_temperature_k, zero_dim_ebm_equilibrium_temp_k, CP_DRY_AIR, DRY_ADIABATIC_LAPSE_RATE,
    EPSILON_RD_RV, GRAVITY_G, LV_VAPORIZATION, P0_REF_PA, RV_WATER_VAPOR, STEFAN_BOLTZMANN,
};
