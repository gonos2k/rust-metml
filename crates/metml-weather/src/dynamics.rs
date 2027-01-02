//! Synoptic & geophysical fluid dynamics on the sphere (`#![forbid(unsafe_code)]`):
//! Coriolis / beta-plane, geostrophic & thermal wind, gradient wind, spherical vorticity,
//! kinematic omega vertical velocity, Ertel Potential Vorticity, Rossby dispersion,
//! Eady baroclinic growth rate, Ekman spiral/pumping, and semi-Lagrangian trajectory tracing.

use crate::grid::{LatLonGrid, EARTH_RADIUS_M};
use crate::physics::{spherical_divergence, spherical_gradient, RD_DRY_AIR};
use crate::thermo::GRAVITY_G;
use metml_core::{AxiomError, AxiomResult};
use core::f64::consts::TAU;

/// Sidereal Earth rotation rate `Omega` in `rad / s`.
pub const EARTH_OMEGA_RAD_S: f64 = 7.292_115_9e-5;

/// Coriolis parameter `f = 2 * Omega * sin(lat)` in `s^-1` and Rossby parameter `beta = (2 * Omega * cos(lat)) / R` in `(m * s)^-1`.
#[inline]
pub fn coriolis_and_beta(lat_rad: f64) -> (f64, f64) {
    let f = 2.0 * EARTH_OMEGA_RAD_S * lat_rad.sin();
    let beta = (2.0 * EARTH_OMEGA_RAD_S * lat_rad.cos()) / EARTH_RADIUS_M;
    (f, beta)
}

/// Geostrophic wind `(u_g, v_g)` in `m/s` on an isobaric surface from geopotential `Phi` (`m^2/s^2`):
/// `u_g = -(1/f) dPhi/dy`, `v_g = (1/f) dPhi/dx` (regularized near the equator `|f| >= f_min`).
pub fn geostrophic_wind(
    grid: &LatLonGrid,
    geopotential: &[f64],
    f_min: f64,
) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    if !f_min.is_finite() || f_min < 0.0 {
        return Err(AxiomError::InvalidArgument(
            "geostrophic_wind requires finite f_min >= 0".to_string(),
        ));
    }
    let (dphi_dx, dphi_dy) = spherical_gradient(grid, geopotential)?;
    let f_floor = f_min.max(1e-5);
    let n_cells = grid.num_cells();
    let mut ug = vec![0.0f64; n_cells];
    let mut vg = vec![0.0f64; n_cells];
    for i in 0..grid.n_lat {
        let (f_raw, _) = coriolis_and_beta(grid.lat_rad[i]);
        let f_reg = if f_raw >= 0.0 {
            f_raw.max(f_floor)
        } else {
            f_raw.min(-f_floor)
        };
        for j in 0..grid.n_lon {
            let idx = i * grid.n_lon + j;
            ug[idx] = -dphi_dy[idx] / f_reg;
            vg[idx] = dphi_dx[idx] / f_reg;
            if !ug[idx].is_finite() || !vg[idx].is_finite() {
                return Err(AxiomError::NonFiniteDetected {
                    index: idx,
                    detail: "geostrophic_wind output".to_string(),
                });
            }
        }
    }
    Ok((ug, vg))
}

/// Thermal wind difference `(Delta u_g, Delta v_g) = v_g(p_top) - v_g(p_bot)` in `m/s`
/// from horizontal virtual-temperature gradient `(dT_dx, dT_dy)` (`K/m`) between `p_bot_pa > p_top_pa`:
/// `Delta u_g = -(R_d / f) * (dT/dy) * ln(p_bot / p_top)`, `Delta v_g = +(R_d / f) * (dT/dx) * ln(p_bot / p_top)`.
pub fn thermal_wind_shear(
    lat_rad: f64,
    dt_dx_km: f64,
    dt_dy_km: f64,
    p_bot_pa: f64,
    p_top_pa: f64,
) -> AxiomResult<(f64, f64)> {
    if !lat_rad.is_finite()
        || !dt_dx_km.is_finite()
        || !dt_dy_km.is_finite()
        || !p_bot_pa.is_finite()
        || !p_top_pa.is_finite()
    {
        return Err(AxiomError::InvalidArgument(
            "thermal_wind_shear inputs must be finite".to_string(),
        ));
    }
    let (f, _) = coriolis_and_beta(lat_rad);
    if !f.is_finite() || f.abs() < 1e-6 || p_bot_pa <= p_top_pa || p_top_pa <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "thermal wind requires |f| >= 1e-6 and p_bot > p_top > 0".to_string(),
        ));
    }
    let lnp = (p_bot_pa / p_top_pa).ln();
    let du = -(RD_DRY_AIR / f) * dt_dy_km * lnp;
    let dv = (RD_DRY_AIR / f) * dt_dx_km * lnp;
    if !du.is_finite() || !dv.is_finite() {
        return Err(AxiomError::InvalidArgument(
            "non-finite thermal wind shear".to_string(),
        ));
    }
    Ok((du, dv))
}

/// Gradient wind speed `V_gr` (`m/s`) for curved flow of signed trajectory radius `signed_radius_m`
/// (`> 0` cyclonic curvature, `< 0` anticyclonic curvature in either hemisphere, `|f| >= 1e-7`)
/// given geostrophic wind speed `vg_ms >= 0`: solves `V^2 / R_cyc + |f| V - |f| V_g = 0`.
pub fn gradient_wind_speed(f_coriolis: f64, vg_ms: f64, signed_radius_m: f64) -> AxiomResult<f64> {
    if !f_coriolis.is_finite() || !vg_ms.is_finite() || !signed_radius_m.is_finite() {
        return Err(AxiomError::InvalidArgument(
            "gradient_wind_speed inputs must be finite".to_string(),
        ));
    }
    let f_abs = f_coriolis.abs();
    if f_abs < 1e-7 || vg_ms < 0.0 || signed_radius_m.abs() < 1.0 {
        return Err(AxiomError::InvalidArgument(
            "requires |f| >= 1e-7, vg >= 0, and |radius| >= 1 m".to_string(),
        ));
    }
    let rad = 1.0 + ((4.0 * vg_ms) / f_abs) / signed_radius_m;
    if !rad.is_finite() || rad < 0.0 {
        return Err(AxiomError::InvalidArgument(
            "super-gradient anticyclonic limit exceeded (no balanced gradient wind)".to_string(),
        ));
    }
    let v_gr = (2.0 * vg_ms) / (1.0 + rad.sqrt());
    if !v_gr.is_finite() || v_gr < 0.0 {
        return Err(AxiomError::InvalidArgument(
            "non-finite gradient wind speed".to_string(),
        ));
    }
    Ok(v_gr)
}

/// Spherical vertical component of relative vorticity `zeta = (1/(R cos phi)) * (dv/dlon - d(u cos phi)/dlat)` in `s^-1`,
/// using 2nd-order non-uniform 3-point Lagrange latitude differentiation on Gaussian grids.
pub fn spherical_relative_vorticity(
    grid: &LatLonGrid,
    u: &[f64],
    v: &[f64],
) -> AxiomResult<Vec<f64>> {
    let n_cells = grid.num_cells();
    if u.len() != n_cells || v.len() != n_cells {
        return Err(AxiomError::ShapeMismatch {
            expected: vec![grid.n_lat, grid.n_lon],
            actual: vec![u.len()],
        });
    }
    if let Some((idx, _)) = u.iter().enumerate().find(|(_, x)| !x.is_finite()) {
        return Err(AxiomError::NonFiniteDetected {
            index: idx,
            detail: "spherical_relative_vorticity u".to_string(),
        });
    }
    if let Some((idx, _)) = v.iter().enumerate().find(|(_, x)| !x.is_finite()) {
        return Err(AxiomError::NonFiniteDetected {
            index: idx,
            detail: "spherical_relative_vorticity v".to_string(),
        });
    }
    let dlon = TAU / (grid.n_lon as f64);
    let mut zeta = vec![0.0f64; n_cells];
    for i in 0..grid.n_lat {
        let cos_lat = grid.lat_rad[i].cos().max(1e-4);
        for j in 0..grid.n_lon {
            let j_prev = (j + grid.n_lon - 1) % grid.n_lon;
            let j_next = (j + 1) % grid.n_lon;
            let dv_dlon = (v[i * grid.n_lon + j_next] - v[i * grid.n_lon + j_prev]) / (2.0 * dlon);

            let ducos_dlat = if grid.n_lat >= 3 && i > 0 && i + 1 < grid.n_lat {
                let hm = (grid.lat_rad[i] - grid.lat_rad[i - 1]).max(1e-12);
                let hp = (grid.lat_rad[i + 1] - grid.lat_rad[i]).max(1e-12);
                let fm = u[(i - 1) * grid.n_lon + j] * grid.lat_rad[i - 1].cos();
                let f0 = u[i * grid.n_lon + j] * grid.lat_rad[i].cos();
                let fp = u[(i + 1) * grid.n_lon + j] * grid.lat_rad[i + 1].cos();
                (-hp / (hm * (hm + hp))) * fm
                    + ((hp - hm) / (hm * hp)) * f0
                    + (hm / (hp * (hm + hp))) * fp
            } else {
                let i_prev = i.saturating_sub(1);
                let i_next = (i + 1).min(grid.n_lat - 1);
                let dlat = (grid.lat_rad[i_next] - grid.lat_rad[i_prev]).max(1e-8);
                (u[i_next * grid.n_lon + j] * grid.lat_rad[i_next].cos()
                    - u[i_prev * grid.n_lon + j] * grid.lat_rad[i_prev].cos())
                    / dlat
            };
            let idx = i * grid.n_lon + j;
            zeta[idx] = (dv_dlon - ducos_dlat) / (EARTH_RADIUS_M * cos_lat);
            if !zeta[idx].is_finite() {
                return Err(AxiomError::NonFiniteDetected {
                    index: idx,
                    detail: "spherical_relative_vorticity output".to_string(),
                });
            }
        }
    }
    Ok(zeta)
}

/// Kinematic pressure vertical velocity `omega(p_bot)` (`Pa/s`) integrated downward from `omega(p_top) = 0`
/// over pressure thickness `dp_pa > 0`: `d(omega)/dp = -div(u, v) => omega_bot = -div * dp_pa`.
pub fn kinematic_omega_from_divergence(
    grid: &LatLonGrid,
    u: &[f64],
    v: &[f64],
    dp_pa: f64,
) -> AxiomResult<Vec<f64>> {
    if !dp_pa.is_finite() || dp_pa <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "kinematic_omega_from_divergence requires finite dp_pa > 0".to_string(),
        ));
    }
    let div = spherical_divergence(grid, u, v)?;
    let mut omega = Vec::with_capacity(div.len());
    for (idx, d) in div.into_iter().enumerate() {
        let om = -d * dp_pa;
        if !om.is_finite() {
            return Err(AxiomError::NonFiniteDetected {
                index: idx,
                detail: "kinematic_omega_from_divergence output".to_string(),
            });
        }
        omega.push(om);
    }
    Ok(omega)
}

/// Isobaric Ertel Potential Vorticity `PV = -g * (zeta_p + f) * (dtheta / dp)` in PVU (`1 PVU = 10^-6 K m^2 kg^-1 s^-1`).
#[inline]
pub fn ertel_potential_vorticity_pvu(
    rel_vorticity_s1: f64,
    lat_rad: f64,
    theta_low_p_k: f64,
    theta_high_p_k: f64,
    p_low_pa: f64,
    p_high_pa: f64,
) -> AxiomResult<f64> {
    if !rel_vorticity_s1.is_finite()
        || !lat_rad.is_finite()
        || !theta_low_p_k.is_finite()
        || !theta_high_p_k.is_finite()
        || !p_low_pa.is_finite()
        || !p_high_pa.is_finite()
        || theta_low_p_k <= 0.0
        || theta_high_p_k <= 0.0
        || p_low_pa <= 0.0
        || p_high_pa <= 0.0
    {
        return Err(AxiomError::InvalidArgument(
            "ertel_potential_vorticity_pvu requires finite vorticity/latitude and positive theta/pressure"
                .to_string(),
        ));
    }
    let dp = p_high_pa - p_low_pa;
    if !dp.is_finite() || dp.abs() < 1.0 {
        return Err(AxiomError::InvalidArgument(
            "pressure levels must be distinct by >= 1 Pa".to_string(),
        ));
    }
    let (f, _) = coriolis_and_beta(lat_rad);
    let dtheta_dp = (theta_high_p_k - theta_low_p_k) / dp;
    let pv_pvu = (-GRAVITY_G * (rel_vorticity_s1 + f) * dtheta_dp) * 1.0e6;
    if !pv_pvu.is_finite() {
        return Err(AxiomError::InvalidArgument(
            "non-finite Ertel potential vorticity".to_string(),
        ));
    }
    Ok(pv_pvu)
}

/// Barotropic Rossby wave phase speed `c_x = U - beta / (k^2 + l^2)` in `m/s` and stationary total wavenumber `K_s = sqrt(beta / U)`.
#[inline]
pub fn rossby_phase_speed_and_stationary_k(
    mean_zonal_wind_ms: f64,
    beta: f64,
    k_wavenumber_m1: f64,
    l_wavenumber_m1: f64,
) -> (f64, Option<f64>) {
    let k2 = (k_wavenumber_m1 * k_wavenumber_m1 + l_wavenumber_m1 * l_wavenumber_m1).max(1e-20);
    let cx = mean_zonal_wind_ms - beta / k2;
    let ks = if mean_zonal_wind_ms > 0.0 && beta > 0.0 {
        Some((beta / mean_zonal_wind_ms).sqrt())
    } else {
        None
    };
    (cx, ks)
}

/// Eady (1949) maximum baroclinic instability growth rate `sigma_BI = 0.3098 * |f| * |du/dz| / N` (`s^-1`)
/// and Rossby deformation radius `L_R = N * H / |f|` (`m`).
#[inline]
pub fn eady_baroclinic_growth_and_deformation_radius(
    f_coriolis: f64,
    du_dz_s1: f64,
    brunt_vaisala_n_s1: f64,
    scale_height_m: f64,
) -> AxiomResult<(f64, f64)> {
    if !f_coriolis.is_finite()
        || !du_dz_s1.is_finite()
        || !brunt_vaisala_n_s1.is_finite()
        || !scale_height_m.is_finite()
        || brunt_vaisala_n_s1 <= 0.0
        || f_coriolis.abs() < 1e-7
        || scale_height_m <= 0.0
    {
        return Err(AxiomError::InvalidArgument(
            "requires finite inputs, N > 0, H > 0, and |f| >= 1e-7".to_string(),
        ));
    }
    let sigma = 0.3098 * f_coriolis.abs() * du_dz_s1.abs() / brunt_vaisala_n_s1;
    let lr = brunt_vaisala_n_s1 * scale_height_m / f_coriolis.abs();
    if !sigma.is_finite() || !lr.is_finite() {
        return Err(AxiomError::InvalidArgument(
            "non-finite Eady growth rate or deformation radius".to_string(),
        ));
    }
    Ok((sigma, lr))
}

/// Ekman boundary-layer wind `(u(z), v(z))` at height `z_m` for geostrophic wind `(ug_ms, 0)`
/// and eddy viscosity `k_m_m2s` (supporting both NH `f > 0` and SH `f < 0`),
/// plus Ekman pumping vertical velocity `w_E = sign(f) * zeta_g * delta_E / 2` (`m/s`).
pub fn ekman_spiral_and_pumping(
    ug_ms: f64,
    f_coriolis: f64,
    eddy_viscosity_m2s: f64,
    z_m: f64,
    geostrophic_vorticity_s1: f64,
) -> AxiomResult<(f64, f64, f64)> {
    if !ug_ms.is_finite()
        || !f_coriolis.is_finite()
        || !eddy_viscosity_m2s.is_finite()
        || !z_m.is_finite()
        || !geostrophic_vorticity_s1.is_finite()
    {
        return Err(AxiomError::InvalidArgument(
            "ekman_spiral_and_pumping inputs must be finite".to_string(),
        ));
    }
    let f_abs = f_coriolis.abs();
    if f_abs < 1e-7 || eddy_viscosity_m2s <= 0.0 || z_m < 0.0 {
        return Err(AxiomError::InvalidArgument(
            "requires |f| >= 1e-7, eddy viscosity K_m > 0, and z_m >= 0".to_string(),
        ));
    }
    let sgn = f_coriolis.signum();
    let delta_e = (2.0 * eddy_viscosity_m2s / f_abs).sqrt();
    if !delta_e.is_finite() || delta_e <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "invalid Ekman depth delta_E".to_string(),
        ));
    }
    let gamma = z_m / delta_e;
    let (u, v) = if gamma > 750.0 {
        (ug_ms, 0.0)
    } else {
        let exp_g = (-gamma).exp();
        (
            ug_ms * (1.0 - exp_g * gamma.cos()),
            sgn * ug_ms * (exp_g * gamma.sin()),
        )
    };
    let w_ekman = 0.5 * sgn * delta_e * geostrophic_vorticity_s1;
    if !u.is_finite() || !v.is_finite() || !w_ekman.is_finite() {
        return Err(AxiomError::InvalidArgument(
            "non-finite Ekman spiral or pumping output".to_string(),
        ));
    }
    Ok((u, v, w_ekman))
}

/// 1D periodic Semi-Lagrangian backward trajectory advection step with cubic/linear interpolation
/// over periodic domain `[0, L)` with `N` uniform grid cells (unconditionally stable for `CFL > 1`).
pub fn semi_lagrangian_periodic_1d(field: &[f64], velocity_u: &[f64], dx: f64, dt: f64) -> Vec<f64> {
    let n = field.len();
    assert_eq!(velocity_u.len(), n);
    let mut next = vec![0.0f64; n];
    let n_f = n as f64;

    let sample_linear = |arr: &[f64], idx_cont: f64| -> f64 {
        let wrapped = idx_cont.rem_euclid(n_f);
        let i0 = wrapped.floor() as usize % n;
        let i1 = (i0 + 1) % n;
        let frac = wrapped - wrapped.floor();
        (1.0 - frac) * arr[i0] + frac * arr[i1]
    };

    for i in 0..n {
        let x_arr = i as f64;
        // 2-iteration midpoint departure-point fixed-point solve: alpha = dt * u(x - alpha/2) / dx
        let mut alpha = dt * velocity_u[i] / dx;
        for _ in 0..2 {
            let u_mid = sample_linear(velocity_u, x_arr - 0.5 * alpha);
            alpha = dt * u_mid / dx;
        }
        next[i] = sample_linear(field, x_arr - alpha);
    }
    next
}
