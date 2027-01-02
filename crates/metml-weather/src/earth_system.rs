//! Earth System Physics, Remote Sensing, Atmospheric Chemistry, Hydrometeorology,
//! Physical Oceanography, Biometeorology, and Zonal Climate Dynamics (`metml-weather::earth_system`).
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]` (enforced at crate root).

use core::f64::consts::PI;
use metml_core::{repro_sum_f64, AxiomError, AxiomResult};

#[inline]
fn inv_arg(msg: &str) -> AxiomError {
    AxiomError::InvalidArgument(msg.to_string())
}

#[inline]
fn ensure_finite_scalar(val: f64, index: usize, ctx: &str) -> AxiomResult<()> {
    if !val.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index,
            detail: ctx.to_string(),
        });
    }
    Ok(())
}

#[inline]
fn ensure_finite_slice(xs: &[f64], ctx: &str) -> AxiomResult<()> {
    if let Some((idx, _)) = xs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(AxiomError::NonFiniteDetected {
            index: idx,
            detail: ctx.to_string(),
        });
    }
    Ok(())
}

#[inline]
fn checked_nonneg(val: f64, index: usize, ctx: &str) -> AxiomResult<f64> {
    ensure_finite_scalar(val, index, ctx)?;
    Ok(if val > 0.0 { val } else { 0.0 })
}

#[inline]
fn checked_clamp(val: f64, lo: f64, hi: f64, index: usize, ctx: &str) -> AxiomResult<f64> {
    ensure_finite_scalar(val, index, ctx)?;
    Ok(if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    })
}

#[inline]
fn checked_mat_len(rows: usize, cols: usize, ctx: &str) -> AxiomResult<usize> {
    rows.checked_mul(cols)
        .filter(|&len| len <= (isize::MAX as usize) / 8)
        .ok_or_else(|| inv_arg(ctx))
}

// ============================================================================
// 1. Weather Radar Dual-Polarization QPE & 1D Itoh Doppler Velocity Dealiasing
// ============================================================================

/// Marshall-Palmer $Z\text{–}R$ ($Z = 200 R^{1.6}$) vs Dual-Polarization Quantitative Precipitation
/// Estimation (Ryzhkov/Bringi $R(K_{DP}, Z_{DR})$ for $K_{DP} \ge 0.3\text{ deg km}^{-1}$, else $R(Z_H, Z_{DR})$).
///
/// Returns `(r_zr_mm_hr, r_dualpol_mm_hr)`.
pub fn radar_zr_and_dualpol_rainrate(
    z_dbz: f64,
    zdr_db: f64,
    kdp_deg_km: f64,
) -> AxiomResult<(f64, f64)> {
    ensure_finite_scalar(z_dbz, 0, "radar_zr_and_dualpol_rainrate z_dbz")?;
    ensure_finite_scalar(zdr_db, 1, "radar_zr_and_dualpol_rainrate zdr_db")?;
    ensure_finite_scalar(kdp_deg_km, 2, "radar_zr_and_dualpol_rainrate kdp_deg_km")?;

    if !(-30.0..=85.0).contains(&z_dbz)
        || !(-2.0..=8.0).contains(&zdr_db)
        || !(0.0..=40.0).contains(&kdp_deg_km)
    {
        return Err(inv_arg(
            "radar_zr_and_dualpol_rainrate requires z_dbz in [-30, 85], zdr_db in [-2, 8], kdp in [0, 40]",
        ));
    }

    let z_lin = 10.0_f64.powf(0.1 * z_dbz);
    let r_zr = (z_lin / 200.0).powf(1.0 / 1.6);
    let r_dp = if kdp_deg_km >= 0.3 {
        44.0 * kdp_deg_km.powf(0.822) * 10.0_f64.powf(-0.077 * zdr_db)
    } else {
        0.0142 * z_lin.powf(0.77) * 10.0_f64.powf(-0.167 * zdr_db)
    };

    ensure_finite_scalar(r_zr, 0, "radar_zr_and_dualpol_rainrate r_zr")?;
    ensure_finite_scalar(r_dp, 1, "radar_zr_and_dualpol_rainrate r_dualpol")?;
    Ok((r_zr, r_dp))
}

/// 1D Itoh Doppler radar radial velocity phase-unwrapping / dealiasing across Nyquist folds.
///
/// Unwraps consecutive differences $|\Delta v| > v_{\text{nyq}}$ by adding integer multiples of $2 v_{\text{nyq}}$.
pub fn doppler_velocity_unwrap_1d(
    folded_vel_ms: &[f64],
    v_nyquist_ms: f64,
) -> AxiomResult<Vec<f64>> {
    if folded_vel_ms.is_empty() {
        return Err(inv_arg("doppler_velocity_unwrap_1d requires non-empty input"));
    }
    ensure_finite_scalar(v_nyquist_ms, 0, "doppler_velocity_unwrap_1d v_nyquist_ms")?;
    if v_nyquist_ms <= 0.0 {
        return Err(inv_arg(
            "doppler_velocity_unwrap_1d requires v_nyquist_ms > 0",
        ));
    }
    ensure_finite_slice(folded_vel_ms, "doppler_velocity_unwrap_1d folded_vel_ms")?;

    let two_v_nyq = 2.0 * v_nyquist_ms;
    ensure_finite_scalar(two_v_nyq, 0, "doppler_velocity_unwrap_1d 2*v_nyquist")?;

    let mut out = Vec::with_capacity(folded_vel_ms.len());
    out.push(folded_vel_ms[0]);
    for i in 1..folded_vel_ms.len() {
        let dv = folded_vel_ms[i] - folded_vel_ms[i - 1];
        ensure_finite_scalar(dv, i, "doppler_velocity_unwrap_1d dv")?;
        let ratio = dv / two_v_nyq;
        if !ratio.is_finite() || ratio.abs() > 4.5e15 {
            return Err(inv_arg(
                "doppler_velocity_unwrap_1d fold count exceeds exact IEEE-754 integer precision",
            ));
        }
        let n_folds = ratio.round();
        let dv_unwrapped = dv - two_v_nyq * n_folds;
        let next_v = out[i - 1] + dv_unwrapped;
        ensure_finite_scalar(next_v, i, "doppler_velocity_unwrap_1d unwrapped")?;
        out.push(next_v);
    }
    Ok(out)
}

// ============================================================================
// 2. Satellite Radiative Transfer (Exact CODATA Planck & NOAA Split-Window SST)
// ============================================================================

/// Exact Planck spectral radiance $B_\lambda(T)$ ($\text{W m}^{-2}\text{ sr}^{-1}\,\mu\text{m}^{-1}$) and
/// inverse brightness temperature $T_b$ ($\text{K}$) at wavelength `wavelength_um` ($\mu\text{m}$).
///
/// - `to_brightness_temp == false`: `val` is $T\text{ [K]} > 0$, returns $B_\lambda(T)$.
/// - `to_brightness_temp == true`: `val` is $I_\lambda > 0$ ($\text{W m}^{-2}\text{ sr}^{-1}\,\mu\text{m}^{-1}$), returns $T_b\text{ [K]}$.
pub fn planck_radiance_and_brightness_temp(
    wavelength_um: f64,
    val: f64,
    to_brightness_temp: bool,
) -> AxiomResult<f64> {
    ensure_finite_scalar(
        wavelength_um,
        0,
        "planck_radiance_and_brightness_temp wavelength_um",
    )?;
    ensure_finite_scalar(val, 1, "planck_radiance_and_brightness_temp val")?;
    if wavelength_um <= 0.0 || val <= 0.0 {
        return Err(inv_arg(
            "planck_radiance_and_brightness_temp requires wavelength_um > 0 and val > 0",
        ));
    }

    const H_PLANCK: f64 = 6.626_070_15e-34;
    const C_LIGHT: f64 = 2.997_924_58e8;
    const K_BOLTZMANN: f64 = 1.380_649e-23;

    let lambda_m = wavelength_um * 1.0e-6;
    if !lambda_m.is_finite() || lambda_m <= 0.0 {
        return Err(inv_arg(
            "planck_radiance_and_brightness_temp wavelength scale underflow/overflow",
        ));
    }
    let lambda_m5 = lambda_m.powi(5);

    let two_hc2_um = 2.0 * H_PLANCK * C_LIGHT * C_LIGHT * 1.0e-6;
    let hc_over_lk = (H_PLANCK * C_LIGHT) / (lambda_m * K_BOLTZMANN);
    if !hc_over_lk.is_finite() || hc_over_lk <= 0.0 {
        return Err(inv_arg(
            "planck_radiance_and_brightness_temp exponent scale overflow",
        ));
    }

    if !to_brightness_temp {
        let exponent = hc_over_lk / val;
        if !exponent.is_finite() || exponent <= 0.0 {
            return Err(inv_arg(
                "planck_radiance_and_brightness_temp invalid exponent",
            ));
        }
        let rad = if exponent <= 705.0
            && lambda_m5.is_finite()
            && lambda_m5 >= f64::MIN_POSITIVE
        {
            let denom_exp = exponent.exp_m1();
            let prod = lambda_m5 * denom_exp;
            if denom_exp.is_finite()
                && denom_exp > 0.0
                && prod.is_finite()
                && prod >= f64::MIN_POSITIVE
            {
                two_hc2_um / prod
            } else {
                let log_denom = if exponent > 40.0 {
                    exponent
                } else {
                    denom_exp.ln()
                };
                (two_hc2_um.ln() - 5.0 * lambda_m.ln() - log_denom).exp()
            }
        } else {
            let log_denom = if exponent > 40.0 {
                exponent
            } else {
                exponent.exp_m1().ln()
            };
            (two_hc2_um.ln() - 5.0 * lambda_m.ln() - log_denom).exp()
        };
        if !rad.is_finite() || rad <= 0.0 {
            return Err(inv_arg(
                "planck_radiance_and_brightness_temp non-positive or non-finite radiance",
            ));
        }
        Ok(rad)
    } else {
        let denom_prod = if lambda_m5.is_finite() && lambda_m5 >= f64::MIN_POSITIVE {
            lambda_m5 * val
        } else {
            0.0
        };
        let ln_term = if denom_prod.is_finite() && denom_prod >= f64::MIN_POSITIVE {
            let ratio = two_hc2_um / denom_prod;
            if ratio.is_finite() && ratio >= f64::MIN_POSITIVE {
                ratio.ln_1p()
            } else {
                let log_ratio = two_hc2_um.ln() - 5.0 * lambda_m.ln() - val.ln();
                if !log_ratio.is_finite() {
                    return Err(inv_arg(
                        "planck_radiance_and_brightness_temp inverse log_ratio overflow",
                    ));
                }
                if log_ratio > 40.0 {
                    log_ratio
                } else if log_ratio < -40.0 {
                    log_ratio.exp()
                } else {
                    log_ratio.exp().ln_1p()
                }
            }
        } else {
            let log_ratio = two_hc2_um.ln() - 5.0 * lambda_m.ln() - val.ln();
            if !log_ratio.is_finite() {
                return Err(inv_arg(
                    "planck_radiance_and_brightness_temp inverse log_ratio overflow",
                ));
            }
            if log_ratio > 40.0 {
                log_ratio
            } else if log_ratio < -40.0 {
                log_ratio.exp()
            } else {
                log_ratio.exp().ln_1p()
            }
        };
        if !ln_term.is_finite() || ln_term <= 0.0 {
            return Err(inv_arg(
                "planck_radiance_and_brightness_temp inverse logarithm degenerate",
            ));
        }
        let tb = hc_over_lk / ln_term;
        if !tb.is_finite() || tb <= 0.0 {
            return Err(inv_arg(
                "planck_radiance_and_brightness_temp non-finite brightness temperature",
            ));
        }
        Ok(tb)
    }
}

/// NOAA Split-Window Infrared Sea Surface Temperature (SST) atmospheric water-vapor correction:
/// $T_{\text{SST}} = T_{11} + 2.15(T_{11} - T_{12}) + 0.52(T_{11} - T_{12})(\sec\theta - 1) + 0.35$.
pub fn split_window_sst_retrieval(
    tb_11um_k: f64,
    tb_12um_k: f64,
    view_zenith_deg: f64,
) -> AxiomResult<f64> {
    ensure_finite_scalar(tb_11um_k, 0, "split_window_sst_retrieval tb_11um_k")?;
    ensure_finite_scalar(tb_12um_k, 1, "split_window_sst_retrieval tb_12um_k")?;
    ensure_finite_scalar(
        view_zenith_deg,
        2,
        "split_window_sst_retrieval view_zenith_deg",
    )?;

    if !(180.0..=340.0).contains(&tb_11um_k)
        || !(180.0..=340.0).contains(&tb_12um_k)
        || !(0.0..=75.0).contains(&view_zenith_deg)
    {
        return Err(inv_arg(
            "split_window_sst_retrieval requires brightness temps in [180, 340] K and zenith in [0, 75] deg",
        ));
    }

    let sec_theta = 1.0 / view_zenith_deg.to_radians().cos();
    let dt = tb_11um_k - tb_12um_k;
    let sst_k = tb_11um_k + 2.15 * dt + 0.52 * dt * (sec_theta - 1.0) + 0.35;
    ensure_finite_scalar(sst_k, 0, "split_window_sst_retrieval output")?;
    Ok(sst_k)
}

// ============================================================================
// 3. Rodgers (2000) Satellite Optimal Estimation Method (OEM) Retrieval
// ============================================================================

/// Outcome of Rodgers (2000) Bayesian Optimal Estimation satellite profile retrieval.
#[derive(Debug, Clone)]
pub struct OemRetrievalOutcome {
    pub x_hat: Vec<f64>,
    pub averaging_kernel: Vec<f64>,
    pub dfs_signal: f64,
    pub posterior_std: Vec<f64>,
}

/// Rodgers (2000) Optimal Estimation Method (OEM) solving
/// $\hat{S}^{-1} = S_a^{-1} + K^T S_\epsilon^{-1} K$, $G = \hat{S} K^T S_\epsilon^{-1}$,
/// $\hat{x} = x_a + G(y - K x_a)$, averaging kernel $A = G K$, and $\text{DFS} = \text{tr}(A)$
/// via sequential Joseph-stabilized Sherman-Morrison-Kalman updates (free of $S_a^{-1} / S_\epsilon^{-1}$ overflow).
pub fn rodgers_optimal_estimation_retrieval(
    n_state: usize,
    m_obs: usize,
    x_prior: &[f64],
    s_a_diag: &[f64],
    k_jac: &[f64],
    s_eps_diag: &[f64],
    y_obs: &[f64],
) -> AxiomResult<OemRetrievalOutcome> {
    if n_state == 0 || m_obs == 0 {
        return Err(inv_arg(
            "rodgers_optimal_estimation_retrieval requires n_state >= 1 and m_obs >= 1",
        ));
    }
    let nn = checked_mat_len(n_state, n_state, "OEM n_state^2 overflow")?;
    let mn = checked_mat_len(m_obs, n_state, "OEM m_obs * n_state overflow")?;

    if x_prior.len() != n_state
        || s_a_diag.len() != n_state
        || k_jac.len() != mn
        || s_eps_diag.len() != m_obs
        || y_obs.len() != m_obs
    {
        return Err(inv_arg(
            "rodgers_optimal_estimation_retrieval dimension mismatch",
        ));
    }

    ensure_finite_slice(x_prior, "OEM x_prior")?;
    ensure_finite_slice(s_a_diag, "OEM s_a_diag")?;
    ensure_finite_slice(k_jac, "OEM k_jac")?;
    ensure_finite_slice(s_eps_diag, "OEM s_eps_diag")?;
    ensure_finite_slice(y_obs, "OEM y_obs")?;

    if s_a_diag.iter().any(|&v| v <= 0.0) || s_eps_diag.iter().any(|&v| v <= 0.0) {
        return Err(inv_arg(
            "rodgers_optimal_estimation_retrieval requires strictly positive variances in s_a_diag and s_eps_diag",
        ));
    }

    let mut x_hat = x_prior.to_vec();
    let mut s_cov = vec![0.0_f64; nn];
    for i in 0..n_state {
        s_cov[i * n_state + i] = s_a_diag[i];
    }
    let mut averaging_kernel = vec![0.0_f64; nn];

    let mut v = vec![0.0_f64; n_state];
    let mut g = vec![0.0_f64; n_state];
    let mut sg = vec![0.0_f64; n_state];
    let mut u_ak = vec![0.0_f64; n_state];
    let mut w_mat = vec![0.0_f64; nn];
    let mut wk = vec![0.0_f64; n_state];
    let mut s_next = vec![0.0_f64; nn];

    for (obs, &se) in s_eps_diag.iter().enumerate() {
        let k_r = &k_jac[obs * n_state..(obs + 1) * n_state];

        let mut kv_raw = 0.0_f64;
        let mut k_diag_scale = 0.0_f64;
        for i in 0..n_state {
            let mut acc = 0.0_f64;
            for j in 0..n_state {
                acc += s_cov[i * n_state + j] * k_r[j];
            }
            ensure_finite_scalar(acc, i, "OEM S * k_r")?;
            v[i] = acc;
            kv_raw += k_r[i] * acc;
            let s_ii = s_cov[i * n_state + i].max(0.0);
            k_diag_scale += (k_r[i] * k_r[i]) * s_ii;
        }
        ensure_finite_scalar(kv_raw, obs, "OEM k_r * S * k_r")?;
        ensure_finite_scalar(k_diag_scale, obs, "OEM k_diag_scale")?;

        let null_tol = (4.0 * f64::EPSILON) * (4.0 * f64::EPSILON) * k_diag_scale;
        if kv_raw <= null_tol {
            continue;
        }

        // Enforce PSD Cauchy-Schwarz bound |v_i| <= sqrt(S_ii * (k_r^T S k_r))
        for i in 0..n_state {
            let s_ii = s_cov[i * n_state + i].max(0.0);
            let cs_bound = (s_ii * kv_raw).sqrt();
            if cs_bound.is_finite() {
                v[i] = v[i].clamp(-cs_bound, cs_bound);
            }
        }

        let denom = kv_raw + se;
        if !denom.is_finite() || denom <= 0.0 {
            return Err(inv_arg("rodgers_optimal_estimation_retrieval invalid innovation variance"));
        }

        let sqrt_se = se.sqrt();
        for i in 0..n_state {
            g[i] = v[i] / denom;
            sg[i] = sqrt_se * g[i];
            ensure_finite_scalar(g[i], i, "OEM Kalman gain")?;
            ensure_finite_scalar(sg[i], i, "OEM scaled Kalman gain")?;
        }

        // State update: x_hat += g * (y_r - k_r . x_hat)
        let mut kx = 0.0_f64;
        for j in 0..n_state {
            kx += k_r[j] * x_hat[j];
        }
        let innov = y_obs[obs] - kx;
        ensure_finite_scalar(innov, obs, "OEM innovation")?;
        for i in 0..n_state {
            x_hat[i] += g[i] * innov;
            ensure_finite_scalar(x_hat[i], i, "OEM x_hat")?;
        }

        // Averaging kernel update: A += g * (k_r^T - k_r^T * A)
        for j in 0..n_state {
            let mut ka_j = 0.0_f64;
            for l in 0..n_state {
                ka_j += k_r[l] * averaging_kernel[l * n_state + j];
            }
            u_ak[j] = k_r[j] - ka_j;
            ensure_finite_scalar(u_ak[j], j, "OEM averaging kernel delta")?;
        }
        for i in 0..n_state {
            for j in 0..n_state {
                averaging_kernel[i * n_state + j] += g[i] * u_ak[j];
            }
        }

        // Factored Joseph covariance update:
        // W = (I - g * k_r^T) * S = S - g * v^T
        // S_next = W * (I - g * k_r^T)^T + se * g * g^T = W - (W * k_r) * g^T + sg * sg^T
        for i in 0..n_state {
            let gi = g[i];
            let mut wk_i = 0.0_f64;
            for j in 0..n_state {
                let wij = s_cov[i * n_state + j] - gi * v[j];
                w_mat[i * n_state + j] = wij;
                wk_i += wij * k_r[j];
            }
            ensure_finite_scalar(wk_i, i, "OEM Joseph W*k")?;
            wk[i] = wk_i;
        }
        for i in 0..n_state {
            for j in 0..n_state {
                s_next[i * n_state + j] = w_mat[i * n_state + j] - wk[i] * g[j] + sg[i] * sg[j];
            }
        }
        for i in 0..n_state {
            let diag = s_next[i * n_state + i];
            ensure_finite_scalar(diag, i, "OEM Joseph diagonal")?;
            s_cov[i * n_state + i] = diag.clamp(0.0, s_a_diag[i]);
            for j in (i + 1)..n_state {
                let sym = 0.5 * (s_next[i * n_state + j] + s_next[j * n_state + i]);
                ensure_finite_scalar(sym, i * n_state + j, "OEM Joseph off-diagonal")?;
                s_cov[i * n_state + j] = sym;
                s_cov[j * n_state + i] = sym;
            }
        }
    }

    ensure_finite_slice(&x_hat, "OEM x_hat")?;
    ensure_finite_slice(&averaging_kernel, "OEM averaging_kernel")?;

    let mut raw_dfs = 0.0_f64;
    for i in 0..n_state {
        raw_dfs += averaging_kernel[i * n_state + i];
    }
    ensure_finite_scalar(raw_dfs, 0, "OEM dfs_signal")?;
    let max_dfs = n_state.min(m_obs) as f64;
    let dfs_signal = raw_dfs.clamp(0.0, max_dfs);

    let mut posterior_std = Vec::with_capacity(n_state);
    for i in 0..n_state {
        let diag = s_cov[i * n_state + i];
        ensure_finite_scalar(diag, i, "OEM posterior variance")?;
        let var_i = diag.clamp(0.0, s_a_diag[i]);
        posterior_std.push(var_i.sqrt());
    }

    Ok(OemRetrievalOutcome {
        x_hat,
        averaging_kernel,
        dfs_signal,
        posterior_std,
    })
}

// ============================================================================
// 4. Atmospheric Photochemistry & Dispersion (Chapman Layer, Leighton, Briggs Plume)
// ============================================================================

/// Parameters for stratospheric Chapman UV photolysis layer profile.
#[derive(Debug, Clone, Copy)]
pub struct ChapmanLayerConfig {
    pub scale_height_km: f64,
    pub surface_n0_cm3: f64,
    pub sigma_abs_cm2: f64,
    pub solar_flux_inf: f64,
    pub zenith_deg: f64,
}

/// Chapman stratospheric photolysis production profile
/// $q(z) = \sigma I_\infty n_0 \exp(-z/H - \sigma n_0 H_{\text{cm}} \sec\chi \, e^{-z/H})$
/// and analytical peak altitude $z_{\max} = \max(0, H \ln(\sigma n_0 H_{\text{cm}} \sec\chi))$.
pub fn chapman_ozone_production_profile(
    altitudes_km: &[f64],
    cfg: ChapmanLayerConfig,
) -> AxiomResult<(Vec<f64>, f64)> {
    if altitudes_km.is_empty() {
        return Err(inv_arg(
            "chapman_ozone_production_profile requires non-empty altitudes_km",
        ));
    }
    ensure_finite_slice(altitudes_km, "chapman altitudes_km")?;
    ensure_finite_scalar(cfg.scale_height_km, 0, "chapman scale_height_km")?;
    ensure_finite_scalar(cfg.surface_n0_cm3, 1, "chapman surface_n0_cm3")?;
    ensure_finite_scalar(cfg.sigma_abs_cm2, 2, "chapman sigma_abs_cm2")?;
    ensure_finite_scalar(cfg.solar_flux_inf, 3, "chapman solar_flux_inf")?;
    ensure_finite_scalar(cfg.zenith_deg, 4, "chapman zenith_deg")?;

    if altitudes_km.iter().any(|&z| z < 0.0)
        || cfg.scale_height_km <= 0.0
        || cfg.surface_n0_cm3 <= 0.0
        || cfg.sigma_abs_cm2 <= 0.0
        || cfg.solar_flux_inf < 0.0
        || !(0.0..85.0).contains(&cfg.zenith_deg)
    {
        return Err(inv_arg(
            "chapman_ozone_production_profile invalid domain parameters",
        ));
    }

    let h_cm = cfg.scale_height_km * 1.0e5;
    let sec_chi = 1.0 / cfg.zenith_deg.to_radians().cos();
    let tau0 = cfg.sigma_abs_cm2 * cfg.surface_n0_cm3 * h_cm * sec_chi;
    let prefactor = cfg.sigma_abs_cm2 * cfg.solar_flux_inf * cfg.surface_n0_cm3;
    if !tau0.is_finite() || tau0 <= 0.0 || !prefactor.is_finite() {
        return Err(inv_arg(
            "chapman_ozone_production_profile optical depth or prefactor overflow",
        ));
    }

    let z_max_km = if cfg.solar_flux_inf == 0.0 || tau0 <= 1.0 {
        0.0
    } else {
        cfg.scale_height_km * tau0.ln()
    };
    ensure_finite_scalar(z_max_km, 0, "chapman z_max_km")?;

    let mut q_profile = Vec::with_capacity(altitudes_km.len());
    for (idx, &z) in altitudes_km.iter().enumerate() {
        let u = -z / cfg.scale_height_km;
        let exp_arg = u - tau0 * u.exp();
        let q = prefactor * exp_arg.exp();
        ensure_finite_scalar(q, idx, "chapman q_profile")?;
        q_profile.push(q);
    }

    Ok((q_profile, z_max_km))
}

/// Unconditionally positive & mass-conserving Backward Euler integrator for stiff tropospheric
/// Leighton $\text{NO}_x\text{–O}_3$ photochemistry ($\text{NO}_2 + h\nu \xrightarrow{j} \text{NO} + \text{O}_3$,
/// $\text{NO} + \text{O}_3 \xrightarrow{k} \text{NO}_2$).
///
/// Solves directly for the cancellation-free incremental reaction extent
/// $\xi = [\text{NO}_2]^{n+1} - [\text{NO}_2]^n \in [-[\text{NO}_2]^n, \min([\text{NO}]^n, [\text{O}_3]^n)]$.
pub fn leighton_nox_o3_implicit_step(
    no_ppb: f64,
    no2_ppb: f64,
    o3_ppb: f64,
    j_no2_s: f64,
    k_no_o3_ppb_s: f64,
    dt_s: f64,
    steps: usize,
) -> AxiomResult<(f64, f64, f64)> {
    ensure_finite_scalar(no_ppb, 0, "leighton no_ppb")?;
    ensure_finite_scalar(no2_ppb, 1, "leighton no2_ppb")?;
    ensure_finite_scalar(o3_ppb, 2, "leighton o3_ppb")?;
    ensure_finite_scalar(j_no2_s, 3, "leighton j_no2_s")?;
    ensure_finite_scalar(k_no_o3_ppb_s, 4, "leighton k_no_o3_ppb_s")?;
    ensure_finite_scalar(dt_s, 5, "leighton dt_s")?;

    if no_ppb < 0.0
        || no2_ppb < 0.0
        || o3_ppb < 0.0
        || j_no2_s < 0.0
        || k_no_o3_ppb_s < 0.0
        || dt_s <= 0.0
    {
        return Err(inv_arg(
            "leighton_nox_o3_implicit_step requires non-negative species/rates and dt_s > 0",
        ));
    }

    if steps == 0 {
        return Ok((no_ppb, no2_ppb, o3_ppb));
    }

    let a = k_no_o3_ppb_s * dt_s;
    let j_dt = j_no2_s * dt_s;
    let u = 1.0 + j_dt;
    ensure_finite_scalar(a, 0, "leighton quadratic a")?;
    ensure_finite_scalar(j_dt, 1, "leighton j*dt")?;
    ensure_finite_scalar(u, 2, "leighton 1 + j*dt")?;

    let mut no = no_ppb;
    let mut no2 = no2_ppb;
    let mut o3 = o3_ppb;

    for step_idx in 0..steps {
        let xi_min = -no2;
        let xi_max = no.min(o3);
        let raw_xi = if a == 0.0 {
            -(j_dt * no2) / u
        } else {
            let sum_no_o3 = no + o3;
            let diff_no_o3 = (no - o3).abs();
            ensure_finite_scalar(sum_no_o3, step_idx, "leighton no + o3")?;
            let b = u + a * sum_no_o3;
            let (hi, lo) = if no >= o3 { (no, o3) } else { (o3, no) };
            let a_no_o3 = if a < 1.0 { (a * hi) * lo } else { hi * (a * lo) };
            let j_no2 = j_dt * no2;
            ensure_finite_scalar(b, step_idx, "leighton quadratic b")?;
            ensure_finite_scalar(a_no_o3, step_idx, "leighton a*no*o3")?;
            ensure_finite_scalar(j_no2, step_idx, "leighton j*dt*no2")?;
            let c = a_no_o3 - j_no2;
            ensure_finite_scalar(c, step_idx, "leighton quadratic c")?;

            let p = u + a * diff_no_o3;
            let q_inner = u * xi_max + j_no2;
            let q = 4.0 * a * q_inner;
            ensure_finite_scalar(p, step_idx, "leighton discriminant p")?;
            ensure_finite_scalar(q, step_idx, "leighton discriminant q")?;
            let sqrt_delta = p.hypot(q.sqrt());
            ensure_finite_scalar(sqrt_delta, step_idx, "leighton sqrt(Delta)")?;
            let denom = b + sqrt_delta;
            ensure_finite_scalar(denom, step_idx, "leighton root denom")?;
            (2.0 * c) / denom
        };

        let xi = checked_clamp(raw_xi, xi_min, xi_max, step_idx, "leighton extent xi")?;
        if xi == 0.0 {
            break;
        }
        no = checked_nonneg(no - xi, 0, "leighton no_out")?;
        no2 = checked_nonneg(no2 + xi, 1, "leighton no2_out")?;
        o3 = checked_nonneg(o3 - xi, 2, "leighton o3_out")?;
    }

    Ok((no, no2, o3))
}

/// Steady-state ground-level ($z = 0$) Gaussian plume concentration ($\mu\text{g m}^{-3}$) with total
/// surface reflection using Briggs (1973) open-country Pasquill-Gifford dispersion classes `'A'..='F'`
/// (case-insensitive `'a'..='f'`).
pub fn gaussian_plume_ground_conc_ug_m3(
    downwind_x_m: f64,
    crosswind_y_m: f64,
    emission_q_gs: f64,
    wind_u_ms: f64,
    eff_stack_h_m: f64,
    stability_class: char,
) -> AxiomResult<f64> {
    ensure_finite_scalar(downwind_x_m, 0, "gaussian_plume downwind_x_m")?;
    ensure_finite_scalar(crosswind_y_m, 1, "gaussian_plume crosswind_y_m")?;
    ensure_finite_scalar(emission_q_gs, 2, "gaussian_plume emission_q_gs")?;
    ensure_finite_scalar(wind_u_ms, 3, "gaussian_plume wind_u_ms")?;
    ensure_finite_scalar(eff_stack_h_m, 4, "gaussian_plume eff_stack_h_m")?;

    if downwind_x_m <= 0.0 || wind_u_ms <= 0.0 || emission_q_gs < 0.0 || eff_stack_h_m < 0.0 {
        return Err(inv_arg(
            "gaussian_plume_ground_conc_ug_m3 requires x > 0, u > 0, Q >= 0, H >= 0",
        ));
    }

    let x = downwind_x_m;
    let tx_y = 0.0001 * x;
    let log_sy_denom = 0.5
        * if tx_y > 1.0e16 {
            tx_y.ln()
        } else {
            tx_y.ln_1p()
        };
    let (cy, cz, log_sz_denom) = match stability_class.to_ascii_uppercase() {
        'A' => (0.22_f64, 0.20_f64, 0.0_f64),
        'B' => (0.16_f64, 0.12_f64, 0.0_f64),
        'C' => {
            let tx = 0.0002 * x;
            (
                0.11_f64,
                0.08_f64,
                0.5 * if tx > 1.0e16 { tx.ln() } else { tx.ln_1p() },
            )
        }
        'D' => {
            let tx = 0.0015 * x;
            (
                0.08_f64,
                0.06_f64,
                0.5 * if tx > 1.0e16 { tx.ln() } else { tx.ln_1p() },
            )
        }
        'E' => {
            let tx = 0.0003 * x;
            (
                0.06_f64,
                0.03_f64,
                if tx > 1.0e16 { tx.ln() } else { tx.ln_1p() },
            )
        }
        'F' => {
            let tx = 0.0003 * x;
            (
                0.04_f64,
                0.016_f64,
                if tx > 1.0e16 { tx.ln() } else { tx.ln_1p() },
            )
        }
        _ => {
            return Err(inv_arg(
                "gaussian_plume_ground_conc_ug_m3 stability_class must be in 'A'..='F'",
            ));
        }
    };

    if emission_q_gs == 0.0 {
        return Ok(0.0);
    }

    let log_x = x.ln();
    let log_sigma_y = cy.ln() + log_x - log_sy_denom;
    let log_sigma_z = cz.ln() + log_x - log_sz_denom;
    let log_pre =
        1.0e6_f64.ln() + emission_q_gs.ln() - PI.ln() - wind_u_ms.ln() - log_sigma_y - log_sigma_z;
    if !log_pre.is_finite() {
        return Err(inv_arg(
            "gaussian_plume_ground_conc_ug_m3 log prefactor overflow",
        ));
    }

    let half_y2 = if crosswind_y_m == 0.0 {
        0.0
    } else {
        let log_yr = crosswind_y_m.abs().ln() - log_sigma_y;
        if log_yr > 20.0 {
            return Ok(0.0);
        }
        0.5 * (2.0 * log_yr).exp()
    };

    let half_h2 = if eff_stack_h_m == 0.0 {
        0.0
    } else {
        let log_hr = eff_stack_h_m.ln() - log_sigma_z;
        if log_hr > 20.0 {
            return Ok(0.0);
        }
        0.5 * (2.0 * log_hr).exp()
    };

    let log_c = log_pre - half_y2 - half_h2;
    if log_c < -745.0 {
        return Ok(0.0);
    }
    if log_c > f64::MAX.ln() {
        return Err(inv_arg(
            "gaussian_plume_ground_conc_ug_m3 concentration overflow",
        ));
    }

    let conc_ug_m3 = log_c.exp();
    ensure_finite_scalar(conc_ug_m3, 0, "gaussian_plume_ground_conc_ug_m3 output")?;
    Ok(conc_ug_m3)
}

// ============================================================================
// 5. Cloud Microphysics & Hydrometeorology (Kessler, FAO-56, Green-Ampt, Muskingum)
// ============================================================================

/// Mass-conserving Kessler (1969) warm-rain microphysics step:
/// (1) instantaneous vapor–cloud saturation adjustment,
/// (2) autoconversion + accretion bounded by available $q_c$,
/// (3) sub-cloud rain evaporation into subsaturated air bounded by $(q_{vs} - q_v)$ and $q_r$.
pub fn kessler_warm_rain_microphysics_step(
    qv: f64,
    qc: f64,
    qr: f64,
    qvs_sat: f64,
    dt_s: f64,
) -> AxiomResult<(f64, f64, f64)> {
    ensure_finite_scalar(qv, 0, "kessler qv")?;
    ensure_finite_scalar(qc, 1, "kessler qc")?;
    ensure_finite_scalar(qr, 2, "kessler qr")?;
    ensure_finite_scalar(qvs_sat, 3, "kessler qvs_sat")?;
    ensure_finite_scalar(dt_s, 4, "kessler dt_s")?;

    if qv < 0.0 || qc < 0.0 || qr < 0.0 || qvs_sat <= 0.0 || dt_s < 0.0 {
        return Err(inv_arg(
            "kessler_warm_rain_microphysics_step requires qv,qc,qr >= 0, qvs_sat > 0, dt_s >= 0",
        ));
    }

    let q_total = repro_sum_f64(&[qv, qc, qr]);
    ensure_finite_scalar(q_total, 0, "kessler q_total")?;

    // (1) Vapor-cloud saturation adjustment conserving qv + qc
    let q_vc = qv + qc;
    ensure_finite_scalar(q_vc, 0, "kessler qv+qc")?;
    let (qv_1, qc_1) = if q_vc > qvs_sat {
        (qvs_sat, q_vc - qvs_sat)
    } else {
        (q_vc, 0.0)
    };

    if dt_s == 0.0 {
        return Ok((qv_1, qc_1, qr));
    }

    // (2) Autoconversion + accretion (qc_1 -> qr)
    let p_auto = if qc_1 > 1.0e-3 {
        1.0e-3 * (qc_1 - 1.0e-3)
    } else {
        0.0
    };
    let p_accr = if qc_1 > 0.0 && qr > 0.0 {
        2.2 * qc_1 * qr.powf(0.875)
    } else {
        0.0
    };
    let conv_rate = p_auto + p_accr;
    ensure_finite_scalar(conv_rate, 1, "kessler conv_rate")?;
    let raw_dq_cr = conv_rate * dt_s;
    let dq_cr = if !raw_dq_cr.is_finite() || raw_dq_cr > qc_1 {
        qc_1
    } else if raw_dq_cr < 0.0 {
        0.0
    } else {
        raw_dq_cr
    };

    let qc_2 = qc_1 - dq_cr;
    let qr_2 = qr + dq_cr;
    ensure_finite_scalar(qr_2, 2, "kessler qr_2")?;

    // (3) Sub-cloud rain evaporation into subsaturated air (qr_2 -> qv)
    let sat_deficit = if qvs_sat > qv_1 { qvs_sat - qv_1 } else { 0.0 };
    let max_evap = if sat_deficit < qr_2 { sat_deficit } else { qr_2 };
    let dq_evap = if max_evap > 0.0 && qr_2 > 0.0 {
        let vent = 1.6 + 30.39 * qr_2.powf(0.2046);
        let p_evap = 3.75e-5 * vent * (sat_deficit / qvs_sat) * qr_2.powf(0.525);
        ensure_finite_scalar(p_evap, 2, "kessler p_evap")?;
        let raw_evap = p_evap * dt_s;
        if !raw_evap.is_finite() || raw_evap > max_evap {
            max_evap
        } else if raw_evap < 0.0 {
            0.0
        } else {
            raw_evap
        }
    } else {
        0.0
    };

    let mut qv_out = qv_1 + dq_evap;
    let mut qc_out = qc_2;
    let mut qr_out = qr_2 - dq_evap;

    // Exact 0-ULP residual closure on dominant phase so qv' + qc' + qr' == qv + qc + qr
    let sum_out = repro_sum_f64(&[qv_out, qc_out, qr_out]);
    let resid = q_total - sum_out;
    if qv_out >= qc_out && qv_out >= qr_out && qv_out + resid >= 0.0 {
        qv_out += resid;
    } else if qr_out >= qc_out && qr_out + resid >= 0.0 {
        qr_out += resid;
    } else if qc_out + resid >= 0.0 {
        qc_out += resid;
    }

    qv_out = checked_nonneg(qv_out, 0, "kessler qv_out")?;
    qc_out = checked_nonneg(qc_out, 1, "kessler qc_out")?;
    qr_out = checked_nonneg(qr_out, 2, "kessler qr_out")?;
    Ok((qv_out, qc_out, qr_out))
}

/// Exact FAO-56 Penman-Monteith daily reference crop evapotranspiration $\text{ET}_0$ ($\text{mm day}^{-1}$).
pub fn penman_monteith_fao56_et0_mm_day(
    net_rad_mj_m2_day: f64,
    soil_flux_mj_m2_day: f64,
    temp_c: f64,
    wind_u2_ms: f64,
    rh_percent: f64,
    pressure_kpa: f64,
) -> AxiomResult<f64> {
    ensure_finite_scalar(net_rad_mj_m2_day, 0, "fao56 net_rad")?;
    ensure_finite_scalar(soil_flux_mj_m2_day, 1, "fao56 soil_flux")?;
    ensure_finite_scalar(temp_c, 2, "fao56 temp_c")?;
    ensure_finite_scalar(wind_u2_ms, 3, "fao56 wind_u2_ms")?;
    ensure_finite_scalar(rh_percent, 4, "fao56 rh_percent")?;
    ensure_finite_scalar(pressure_kpa, 5, "fao56 pressure_kpa")?;

    if !(-100.0..=100.0).contains(&temp_c)
        || !(0.0..=200.0).contains(&wind_u2_ms)
        || !(0.0..=100.0).contains(&rh_percent)
        || !(pressure_kpa > 0.0 && pressure_kpa <= 200.0)
    {
        return Err(inv_arg(
            "penman_monteith_fao56_et0_mm_day invalid meteorological domain",
        ));
    }

    let denom_t = temp_c + 237.3;
    let es = 0.6108 * ((17.27 * temp_c) / denom_t).exp();
    let ea = es * (rh_percent / 100.0);
    let delta = (4098.0 * es) / (denom_t * denom_t);
    let gamma = 0.000665 * pressure_kpa;

    let num = 0.408 * delta * (net_rad_mj_m2_day - soil_flux_mj_m2_day)
        + gamma * (900.0 / (temp_c + 273.0)) * (wind_u2_ms * (es - ea));
    let den = delta + gamma * (1.0 + 0.34 * wind_u2_ms);
    if !num.is_finite() || !den.is_finite() || den <= 0.0 {
        return Err(inv_arg(
            "penman_monteith_fao56_et0_mm_day non-finite flux numerator or denominator",
        ));
    }

    checked_nonneg(num / den, 0, "penman_monteith_fao56_et0_mm_day et0")
}

/// Implicit Green-Ampt (1911) soil infiltration & Hortonian ponding runoff step solved via
/// globally convergent convex Newton-Raphson.
///
/// Returns `(updated_cum_infil_mm, infiltrated_delta_f_mm, surface_runoff_mm)`.
pub fn green_ampt_infiltration_step(
    cum_infil_mm: f64,
    k_sat_mm_hr: f64,
    psi_suction_mm: f64,
    moisture_deficit: f64,
    rainfall_mm: f64,
    dt_hr: f64,
) -> AxiomResult<(f64, f64, f64)> {
    ensure_finite_scalar(cum_infil_mm, 0, "green_ampt cum_infil_mm")?;
    ensure_finite_scalar(k_sat_mm_hr, 1, "green_ampt k_sat_mm_hr")?;
    ensure_finite_scalar(psi_suction_mm, 2, "green_ampt psi_suction_mm")?;
    ensure_finite_scalar(moisture_deficit, 3, "green_ampt moisture_deficit")?;
    ensure_finite_scalar(rainfall_mm, 4, "green_ampt rainfall_mm")?;
    ensure_finite_scalar(dt_hr, 5, "green_ampt dt_hr")?;

    if cum_infil_mm < 0.0
        || k_sat_mm_hr <= 0.0
        || psi_suction_mm <= 0.0
        || !(0.0..=1.0).contains(&moisture_deficit)
        || rainfall_mm < 0.0
        || dt_hr <= 0.0
    {
        return Err(inv_arg("green_ampt_infiltration_step invalid parameters"));
    }

    let k_dt = k_sat_mm_hr * dt_hr;
    let m_suction = psi_suction_mm * moisture_deficit;
    ensure_finite_scalar(k_dt, 0, "green_ampt k_dt")?;
    ensure_finite_scalar(m_suction, 1, "green_ampt m_suction")?;

    // Solve for potential infiltration increment x = F_pot - F_0 > 0:
    // g(x) = (F_0 / (F_0 + M)) * x + M * (r - ln(1 + r)) - K_s * dt = 0, r = x / (F_0 + M)
    let delta_f_pot = if m_suction == 0.0 || k_dt == 0.0 {
        k_dt
    } else {
        let s_base = cum_infil_mm + m_suction;
        let init_rad = 2.0 * m_suction * k_dt;
        ensure_finite_scalar(s_base, 0, "green_ampt s_base")?;
        ensure_finite_scalar(init_rad, 1, "green_ampt init_rad")?;

        // Provable strict upper bound x^(0) = K*dt + sqrt(2*M*K*dt) > x*:
        // convex monotone Newton-Raphson converges quadratically from above!
        let mut x = k_dt + init_rad.sqrt();
        ensure_finite_scalar(x, 0, "green_ampt x0")?;

        if x > 0.0 {
            let f0_frac = cum_infil_mm / s_base;
            for iter in 0..50 {
                let r = x / s_base;
                let r_minus_ln1p = if r < 1.0e-4 {
                    r * r
                        * (0.5
                            - r * ((1.0 / 3.0)
                                - r * (0.25 - r * (0.2 - r * (1.0 / 6.0)))))
                } else {
                    r - r.ln_1p()
                };
                let g = (f0_frac * x + m_suction * r_minus_ln1p) - k_dt;
                let dg = (cum_infil_mm + x) / (s_base + x);
                if !g.is_finite() || !dg.is_finite() || dg <= 0.0 {
                    return Err(inv_arg("green_ampt_infiltration_step Newton derivative failure"));
                }
                let step = g / dg;
                x = if x > step { x - step } else { 0.5 * x };
                ensure_finite_scalar(x, iter, "green_ampt Newton x")?;
                if step.abs() <= 1.0e-13 * x.max(k_dt) {
                    break;
                }
            }
        }
        x
    };

    let delta_f = if rainfall_mm < delta_f_pot {
        rainfall_mm
    } else {
        delta_f_pot
    };
    let runoff_mm = checked_nonneg(rainfall_mm - delta_f, 2, "green_ampt runoff")?;
    let next_cum = cum_infil_mm + delta_f;
    ensure_finite_scalar(next_cum, 0, "green_ampt next_cum")?;
    Ok((next_cum, delta_f, runoff_mm))
}

/// Linear Muskingum river channel flood-wave routing ($S = K [X I + (1 - X) O]$)
/// enforcing physical non-negativity condition $2 K X \le \Delta t \le 2 K (1 - X)$.
pub fn muskingum_channel_routing(
    inflow_m3s: &[f64],
    k_travel_hr: f64,
    x_weight: f64,
    dt_hr: f64,
) -> AxiomResult<Vec<f64>> {
    if inflow_m3s.len() < 2 {
        return Err(inv_arg(
            "muskingum_channel_routing requires inflow_m3s.len() >= 2",
        ));
    }
    ensure_finite_slice(inflow_m3s, "muskingum inflow_m3s")?;
    ensure_finite_scalar(k_travel_hr, 0, "muskingum k_travel_hr")?;
    ensure_finite_scalar(x_weight, 1, "muskingum x_weight")?;
    ensure_finite_scalar(dt_hr, 2, "muskingum dt_hr")?;

    if inflow_m3s.iter().any(|&q| q < 0.0)
        || k_travel_hr <= 0.0
        || !(0.0..=0.5).contains(&x_weight)
        || dt_hr <= 0.0
    {
        return Err(inv_arg(
            "muskingum_channel_routing requires inflow >= 0, K > 0, X in [0, 0.5], dt > 0",
        ));
    }

    let two_kx = 2.0 * k_travel_hr * x_weight;
    let two_k_1mx = 2.0 * k_travel_hr * (1.0 - x_weight);
    let tol = 1.0e-12 * k_travel_hr;
    if dt_hr + tol < two_kx || dt_hr - tol > two_k_1mx {
        return Err(inv_arg(
            "muskingum_channel_routing violates physical routing stability 2*K*X <= dt <= 2*K*(1-X)",
        ));
    }

    let denom = two_k_1mx + dt_hr;
    if !denom.is_finite() || denom <= 0.0 {
        return Err(inv_arg("muskingum_channel_routing invalid denominator"));
    }

    let raw_c0 = (dt_hr - two_kx) / denom;
    let raw_c2 = (two_k_1mx - dt_hr) / denom;
    let c0 = checked_nonneg(raw_c0, 0, "muskingum c0")?;
    let c2 = checked_nonneg(raw_c2, 2, "muskingum c2")?;
    let c1 = checked_nonneg(1.0 - c0 - c2, 1, "muskingum c1")?;

    let mut outflow = Vec::with_capacity(inflow_m3s.len());
    outflow.push(inflow_m3s[0]);
    for t in 1..inflow_m3s.len() {
        let ot = c0 * inflow_m3s[t] + c1 * inflow_m3s[t - 1] + c2 * outflow[t - 1];
        ensure_finite_scalar(ot, t, "muskingum outflow")?;
        outflow.push(ot);
    }
    Ok(outflow)
}

// ============================================================================
// 6. Cryosphere & Oceanography (Snowpack SWE, Stefan Sea Ice, UNESCO EOS-80, Munk Gyre)
// ============================================================================

/// Daily temperature-index (degree-day) snowpack mass balance returning
/// `(swe_mm, melt_plus_rain_runoff_mm)` with exact water budget $\sum P = \text{SWE}_{\text{end}} + \sum Q$.
pub fn degree_day_snowpack_balance(
    temp_c: &[f64],
    precip_mm: &[f64],
    ddf_mm_c_day: f64,
    snow_thresh_c: f64,
) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    if temp_c.is_empty() || temp_c.len() != precip_mm.len() {
        return Err(inv_arg(
            "degree_day_snowpack_balance requires matching non-empty temp_c and precip_mm",
        ));
    }
    ensure_finite_slice(temp_c, "snowpack temp_c")?;
    ensure_finite_slice(precip_mm, "snowpack precip_mm")?;
    ensure_finite_scalar(ddf_mm_c_day, 0, "snowpack ddf_mm_c_day")?;
    ensure_finite_scalar(snow_thresh_c, 1, "snowpack snow_thresh_c")?;

    if precip_mm.iter().any(|&p| p < 0.0) || ddf_mm_c_day <= 0.0 {
        return Err(inv_arg(
            "degree_day_snowpack_balance requires precip_mm >= 0 and ddf_mm_c_day > 0",
        ));
    }

    let n = temp_c.len();
    let mut swe_vec = Vec::with_capacity(n);
    let mut runoff_vec = Vec::with_capacity(n);
    let mut swe = 0.0_f64;

    for i in 0..n {
        let t = temp_c[i];
        let p = precip_mm[i];
        if t <= snow_thresh_c {
            swe += p;
            ensure_finite_scalar(swe, i, "snowpack swe")?;
            swe_vec.push(swe);
            runoff_vec.push(0.0);
        } else {
            let pot_melt = ddf_mm_c_day * (t - snow_thresh_c);
            ensure_finite_scalar(pot_melt, i, "snowpack pot_melt")?;
            let actual_melt = if pot_melt < swe { pot_melt } else { swe };
            swe -= actual_melt;
            let runoff = p + actual_melt;
            ensure_finite_scalar(swe, i, "snowpack swe")?;
            ensure_finite_scalar(runoff, i, "snowpack runoff")?;
            swe_vec.push(swe);
            runoff_vec.push(runoff);
        }
    }

    Ok((swe_vec, runoff_vec))
}

/// Analytical Stefan thermodynamic sea-ice thickness growth
/// $h = \sqrt{h_0^2 + \frac{2 k_{\text{ice}} \cdot 86400 \cdot \text{FDD}}{\rho_{\text{ice}} L_f}}$ ($\text{m}$).
pub fn stefan_sea_ice_thickness_m(
    h0_m: f64,
    freezing_degree_days_c_day: f64,
    k_ice_w_mk: f64,
    rho_ice: f64,
    l_fusion_j_kg: f64,
) -> AxiomResult<f64> {
    ensure_finite_scalar(h0_m, 0, "stefan_sea_ice h0_m")?;
    ensure_finite_scalar(
        freezing_degree_days_c_day,
        1,
        "stefan_sea_ice freezing_degree_days",
    )?;
    ensure_finite_scalar(k_ice_w_mk, 2, "stefan_sea_ice k_ice_w_mk")?;
    ensure_finite_scalar(rho_ice, 3, "stefan_sea_ice rho_ice")?;
    ensure_finite_scalar(l_fusion_j_kg, 4, "stefan_sea_ice l_fusion_j_kg")?;

    if h0_m < 0.0
        || freezing_degree_days_c_day < 0.0
        || k_ice_w_mk <= 0.0
        || rho_ice <= 0.0
        || l_fusion_j_kg <= 0.0
    {
        return Err(inv_arg("stefan_sea_ice_thickness_m invalid parameters"));
    }

    let denom = rho_ice * l_fusion_j_kg;
    let growth_sq = (2.0 * k_ice_w_mk * 86_400.0 * freezing_degree_days_c_day) / denom;
    if !denom.is_finite() || denom <= 0.0 || !growth_sq.is_finite() || growth_sq < 0.0 {
        return Err(inv_arg(
            "stefan_sea_ice_thickness_m thermodynamic term overflow",
        ));
    }

    let h = h0_m.hypot(growth_sq.sqrt());
    ensure_finite_scalar(h, 0, "stefan_sea_ice_thickness_m output")?;
    Ok(h)
}

/// Exact UNESCO 1981 (EOS-80 1-atm Millero & Poisson) seawater density $\rho(S, T)$ ($\text{kg m}^{-3}$)
/// for `salinity_psu in 0.0..=45.0` and `temp_c in -2.0..=40.0`.
pub fn seawater_unesco_density_kg_m3(salinity_psu: f64, temp_c: f64) -> AxiomResult<f64> {
    ensure_finite_scalar(salinity_psu, 0, "unesco_density salinity_psu")?;
    ensure_finite_scalar(temp_c, 1, "unesco_density temp_c")?;

    if !(0.0..=45.0).contains(&salinity_psu) || !(-2.0..=40.0).contains(&temp_c) {
        return Err(inv_arg(
            "seawater_unesco_density_kg_m3 requires salinity in [0, 45] PSU and temp in [-2, 40] C",
        ));
    }

    let t = temp_c;
    let t2 = t * t;
    let t3 = t2 * t;
    let t4 = t2 * t2;
    let t5 = t4 * t;

    // Pure water (SMOW) density polynomial (kg m^-3)
    let rho_w = 999.842_594
        + 6.793_952e-2 * t
        - 9.095_290e-3 * t2
        + 1.001_685e-4 * t3
        - 1.120_083e-6 * t4
        + 6.536_332e-9 * t5;

    let a_t = 8.244_93e-1
        - 4.0899e-3 * t
        + 7.6438e-5 * t2
        - 8.2467e-7 * t3
        + 5.3875e-9 * t4;
    let b_t = -5.724_66e-3 + 1.0227e-4 * t - 1.6546e-6 * t2;
    let c_s2 = 4.8314e-4;

    let s = salinity_psu;
    let rho = rho_w + a_t * s + b_t * s * s.sqrt() + c_s2 * s * s;
    ensure_finite_scalar(rho, 0, "seawater_unesco_density_kg_m3 output")?;
    Ok(rho)
}

/// Munk (1950) lateral-eddy-viscosity western boundary current streamfunction profile
/// $\psi(x) = (1 - x) - e^{-x/(2\delta_M)}\big[\cos(\frac{\sqrt{3}x}{2\delta_M}) + \frac{1}{\sqrt{3}}\sin(\frac{\sqrt{3}x}{2\delta_M})\big]$.
pub fn munk_western_boundary_streamfunction(
    x_norm: &[f64],
    delta_m_norm: f64,
) -> AxiomResult<Vec<f64>> {
    if x_norm.is_empty() {
        return Err(inv_arg(
            "munk_western_boundary_streamfunction requires non-empty x_norm",
        ));
    }
    ensure_finite_slice(x_norm, "munk x_norm")?;
    ensure_finite_scalar(delta_m_norm, 0, "munk delta_m_norm")?;

    if !(1.0e-3..=0.5).contains(&delta_m_norm)
        || x_norm.iter().any(|&x| !(0.0..=1.0).contains(&x))
    {
        return Err(inv_arg(
            "munk_western_boundary_streamfunction requires x_norm in [0, 1] and delta_m_norm in [1e-3, 0.5]",
        ));
    }

    let sqrt3 = 3.0_f64.sqrt();
    let inv_sqrt3 = 1.0 / sqrt3;
    let inv_2delta = 0.5 / delta_m_norm;

    let mut psi = Vec::with_capacity(x_norm.len());
    for (idx, &x) in x_norm.iter().enumerate() {
        let eta = x * inv_2delta;
        let arg = sqrt3 * eta;
        let val = (1.0 - x) - (-eta).exp() * (arg.cos() + inv_sqrt3 * arg.sin());
        ensure_finite_scalar(val, idx, "munk psi")?;
        psi.push(val);
    }
    Ok(psi)
}

// ============================================================================
// 7. Solar Astronomy, Biometeorology (Wind-Chill/WBGT), and Budyko-Sellers 1D EBM
// ============================================================================

/// Daily-mean Top-of-Atmosphere (TOA) solar insolation $Q$ ($\text{W m}^{-2}$) and astronomical
/// daylight duration ($\text{hours} = \frac{24}{\pi} h_0 \in [0, 24]$) for latitude `lat_deg` and `day_of_year`.
///
/// Returns `(daily_mean_insolation_wm2, daylight_hours)`.
pub fn solar_toa_daily_insolation_wm2(
    lat_deg: f64,
    day_of_year: u16,
    solar_const_wm2: f64,
) -> AxiomResult<(f64, f64)> {
    ensure_finite_scalar(lat_deg, 0, "solar_toa lat_deg")?;
    ensure_finite_scalar(solar_const_wm2, 1, "solar_toa solar_const_wm2")?;

    if !(-90.0..=90.0).contains(&lat_deg)
        || !(1..=366).contains(&day_of_year)
        || solar_const_wm2 <= 0.0
    {
        return Err(inv_arg(
            "solar_toa_daily_insolation_wm2 requires lat in [-90, 90], day in 1..=366, S0 > 0",
        ));
    }

    let j = f64::from(day_of_year);
    let gamma_orb = (2.0 * PI / 365.0) * j;
    let d_r = 1.0 + 0.033 * gamma_orb.cos();
    let delta = 0.409 * (gamma_orb - 1.39).sin();

    let phi = lat_deg.to_radians();
    let sin_phi = phi.sin();
    let cos_phi = if lat_deg.abs() == 90.0 {
        0.0
    } else {
        phi.cos()
    };
    let sin_delta = delta.sin();
    let cos_delta = delta.cos();

    let h0 = if cos_phi.abs() <= 1.0e-12 {
        let prod = sin_phi * sin_delta;
        if prod > 0.0 {
            PI
        } else if prod < 0.0 {
            0.0
        } else {
            0.5 * PI
        }
    } else {
        let raw_arg = -(sin_phi * sin_delta) / (cos_phi * cos_delta);
        let clamped = checked_clamp(raw_arg, -1.0, 1.0, 0, "solar_toa sunset cos arg")?;
        clamped.acos()
    };

    let q_raw = (solar_const_wm2 / PI)
        * d_r
        * (h0 * sin_phi * sin_delta + cos_phi * cos_delta * h0.sin());
    let q_wm2 = checked_nonneg(q_raw, 0, "solar_toa q_wm2")?;
    let daylight_hours = (24.0 / PI) * h0;
    ensure_finite_scalar(daylight_hours, 1, "solar_toa daylight_hours")?;
    Ok((q_wm2, daylight_hours))
}

/// NWS / Environment Canada Wind-Chill Index ($^\circ\text{C}$) and Stull/Liljegren-style outdoor
/// Wet-Bulb Globe Temperature ($\text{WBGT} = 0.7 T_{nw} + 0.2 T_g + 0.1 T_a$, $^\circ\text{C}$).
///
/// Returns `(wind_chill_c, outdoor_wbgt_c)`.
pub fn apparent_windchill_and_wbgt(
    temp_c: f64,
    rh_percent: f64,
    wind_10m_kmh: f64,
    solar_wm2: f64,
) -> AxiomResult<(f64, f64)> {
    ensure_finite_scalar(temp_c, 0, "windchill_wbgt temp_c")?;
    ensure_finite_scalar(rh_percent, 1, "windchill_wbgt rh_percent")?;
    ensure_finite_scalar(wind_10m_kmh, 2, "windchill_wbgt wind_10m_kmh")?;
    ensure_finite_scalar(solar_wm2, 3, "windchill_wbgt solar_wm2")?;

    if !(-100.0..=100.0).contains(&temp_c)
        || !(0.0..=100.0).contains(&rh_percent)
        || wind_10m_kmh < 0.0
        || solar_wm2 < 0.0
    {
        return Err(inv_arg(
            "apparent_windchill_and_wbgt invalid biometeorological inputs",
        ));
    }

    let wind_chill_c = if temp_c <= 10.0 && wind_10m_kmh >= 4.8 {
        let v16 = wind_10m_kmh.powf(0.16);
        13.12 + 0.6215 * temp_c - 11.37 * v16 + 0.3965 * temp_c * v16
    } else {
        temp_c
    };
    ensure_finite_scalar(wind_chill_c, 0, "windchill_wbgt wind_chill_c")?;

    // Stull (2011) psychrometric wet-bulb temperature + Liljegren-style radiative-convective globe & wick balance
    let rh = rh_percent;
    let tw_stull = temp_c * (0.151_977 * (rh + 8.313_659).sqrt()).atan()
        + (temp_c + rh).atan()
        - (rh - 1.676_331).atan()
        + 0.003_918_38 * rh.powf(1.5) * (0.023_101 * rh).atan()
        - 4.686_035;
    let tw_psychro = if tw_stull > temp_c { temp_c } else { tw_stull };

    let u2_ms = 0.75 * (wind_10m_kmh / 3.6);
    ensure_finite_scalar(u2_ms, 2, "windchill_wbgt u2_ms")?;
    let t_nw = tw_psychro + (0.003 * solar_wm2) / (1.0 + u2_ms).sqrt();
    let t_globe = temp_c + (0.024 * solar_wm2) / (1.0 + u2_ms).powf(0.58);
    let wbgt_c = 0.7 * t_nw + 0.2 * t_globe + 0.1 * temp_c;
    ensure_finite_scalar(wbgt_c, 1, "windchill_wbgt wbgt_c")?;

    Ok((wind_chill_c, wbgt_c))
}

#[inline]
fn smooth_ice_albedo(temp_c: f64) -> f64 {
    // C^1 smoothstep ramp in [0.30, 0.62] centered at -10 C (transition window [-15 C, -5 C])
    if temp_c <= -15.0 {
        0.62
    } else if temp_c >= -5.0 {
        0.30
    } else {
        let s = (temp_c + 15.0) * 0.1;
        let h = s * s * (3.0 - 2.0 * s);
        0.62 - 0.32 * h
    }
}

/// 1D Latitudinal Budyko-Sellers Energy Balance Model equilibrium solver exhibiting
/// ice-albedo feedback bistability (warm modern Earth vs Snowball Earth hysteresis).
///
/// Returns `(zonal_temps_c, ice_free_area_fraction)`.
pub fn budyko_sellers_ebm_equilibrium(
    n_lat_zones: usize,
    solar_const_wm2: f64,
    transport_gamma: f64,
    init_temp_c: f64,
    max_iters: usize,
) -> AxiomResult<(Vec<f64>, f64)> {
    if n_lat_zones < 4
        || n_lat_zones > (isize::MAX as usize) / 8
        || max_iters == 0
    {
        return Err(inv_arg(
            "budyko_sellers_ebm_equilibrium requires n_lat_zones >= 4 and max_iters >= 1",
        ));
    }
    ensure_finite_scalar(solar_const_wm2, 0, "ebm solar_const_wm2")?;
    ensure_finite_scalar(transport_gamma, 1, "ebm transport_gamma")?;
    ensure_finite_scalar(init_temp_c, 2, "ebm init_temp_c")?;

    if solar_const_wm2 <= 0.0 || transport_gamma < 0.0 {
        return Err(inv_arg(
            "budyko_sellers_ebm_equilibrium requires solar_const_wm2 > 0 and transport_gamma >= 0",
        ));
    }

    const OLR_A: f64 = 203.3;
    const OLR_B: f64 = 2.09;

    let nf = n_lat_zones as f64;
    let q0 = 0.25 * solar_const_wm2;
    let mut weights = Vec::with_capacity(n_lat_zones);
    let mut q_zonal = Vec::with_capacity(n_lat_zones);

    for i in 0..n_lat_zones {
        let phi = -0.5 * PI + (((i as f64) + 0.5) / nf) * PI;
        let sin_phi = phi.sin();
        let p2 = 0.5 * (3.0 * sin_phi * sin_phi - 1.0);
        weights.push(phi.cos());
        q_zonal.push(q0 * (1.0 - 0.482 * p2));
    }

    let w_sum = repro_sum_f64(&weights);
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return Err(inv_arg("budyko_sellers_ebm_equilibrium invalid area weights"));
    }

    let norm_weights: Vec<f64> = weights.iter().map(|&w| w / w_sum).collect();
    let mut temps = vec![init_temp_c; n_lat_zones];
    let mut weighted_abs = vec![0.0_f64; n_lat_zones];
    let w_loc = if transport_gamma > 1.0e300 {
        OLR_B / transport_gamma
    } else {
        OLR_B / (OLR_B + transport_gamma)
    };
    let w_bar = 1.0 - w_loc;

    let mut converged = false;
    let mut last_max_diff = f64::INFINITY;
    for iter in 0..max_iters {
        for i in 0..n_lat_zones {
            let alpha = smooth_ice_albedo(temps[i]);
            weighted_abs[i] = norm_weights[i] * q_zonal[i] * (1.0 - alpha);
        }
        let mean_absorbed = repro_sum_f64(&weighted_abs);
        // Exact implicit rank-1 global energy balance closure for frozen albedo state:
        let t_bar_star = (mean_absorbed - OLR_A) / OLR_B;
        ensure_finite_scalar(t_bar_star, iter, "ebm t_bar_star")?;

        let mut max_diff = 0.0_f64;
        for i in 0..n_lat_zones {
            let alpha = smooth_ice_albedo(temps[i]);
            let t_loc = (q_zonal[i] * (1.0 - alpha) - OLR_A) / OLR_B;
            let t_star = w_loc * t_loc + w_bar * t_bar_star;
            ensure_finite_scalar(t_star, i, "ebm t_star")?;
            let half_diff = (0.5 * t_star - 0.5 * temps[i]).abs();
            ensure_finite_scalar(half_diff, i, "ebm half_diff")?;
            let diff = (2.0 * half_diff).min(f64::MAX);
            if diff > max_diff {
                max_diff = diff;
            }
            temps[i] = 0.5 * temps[i] + 0.5 * t_star;
        }
        last_max_diff = max_diff;
        if max_diff < 1.0e-12 {
            converged = true;
            break;
        }
    }

    if !converged && last_max_diff >= 1.0e-7 {
        return Err(inv_arg(
            "budyko_sellers_ebm_equilibrium failed to converge within max_iters",
        ));
    }

    ensure_finite_slice(&temps, "ebm zonal_temps_c")?;
    let mut ice_free_w = 0.0_f64;
    for i in 0..n_lat_zones {
        if temps[i] > -10.0 {
            ice_free_w += norm_weights[i];
        }
    }
    let ice_free_frac = checked_clamp(ice_free_w, 0.0, 1.0, 0, "ebm ice_free_frac")?;
    Ok((temps, ice_free_frac))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_nan(xs: &[f64]) -> f64 {
        if xs.is_empty() {
            0.0
        } else {
            xs.iter().copied().fold(f64::NEG_INFINITY, |acc, x| {
                if acc.is_nan() || x.is_nan() {
                    f64::NAN
                } else {
                    acc.max(x)
                }
            })
        }
    }

    #[test]
    fn radar_dualpol_suppresses_hail_bias_vs_marshall_palmer_zr() {
        // Hail-contaminated core: extreme Z = 62 dBZ, low Z_DR = 0.4 dB, moderate K_DP = 1.6 deg/km
        let (r_zr_hail, r_dp_hail) = radar_zr_and_dualpol_rainrate(62.0, 0.4, 1.6).unwrap();
        assert!(
            r_zr_hail > 250.0 && r_dp_hail < 70.0 && r_dp_hail > 45.0,
            "K_DP-based dual-pol must reject hail reflectivity bias: ZR={r_zr_hail}, DP={r_dp_hail}"
        );

        // Light-to-moderate oblate rain (K_DP < 0.3 branch): Z = 38 dBZ, Z_DR = 1.1 dB
        let (r_zr_light, r_dp_light) = radar_zr_and_dualpol_rainrate(38.0, 1.1, 0.12).unwrap();
        assert!(r_zr_light > 5.0 && r_zr_light < 15.0);
        assert!(r_dp_light > 4.0 && r_dp_light < 15.0);
    }

    #[test]
    fn doppler_velocity_unwrap_recovers_multi_nyquist_tornado_jet() {
        let v_nyq = 25.0;
        let two_vn = 50.0;
        let true_vel: Vec<f64> = (0..=16).map(|k| -35.0 + (k as f64) * 7.5).collect(); // -35 .. +85 m/s
        // Start from unfolded anchor at index 0 (-10 m/s inside [-25, 25]) so global offset is 0
        let true_anchored: Vec<f64> = (0..=16).map(|k| -10.0 + (k as f64) * 6.0).collect(); // -10 .. +86 m/s
        let folded: Vec<f64> = true_anchored
            .iter()
            .map(|&v| v - two_vn * (v / two_vn).round())
            .collect();
        assert!(folded.iter().all(|&v| v.abs() <= v_nyq + 1e-12));

        let recovered = doppler_velocity_unwrap_1d(&folded, v_nyq).unwrap();
        for (vt, vr) in true_anchored.iter().zip(recovered.iter()) {
            assert!(
                (vt - vr).abs() < 1e-12,
                "expected exact unwrapped velocity {vt}, got {vr}"
            );
        }

        // Also check shifted multi-fold sequence preserves exact differences
        let folded2: Vec<f64> = true_vel
            .iter()
            .map(|&v| v - two_vn * (v / two_vn).round())
            .collect();
        let rec2 = doppler_velocity_unwrap_1d(&folded2, v_nyq).unwrap();
        for i in 1..true_vel.len() {
            let dv_true = true_vel[i] - true_vel[i - 1];
            let dv_rec = rec2[i] - rec2[i - 1];
            assert!((dv_true - dv_rec).abs() < 1e-12);
        }
    }

    #[test]
    fn planck_exact_roundtrip_and_noaa_split_window_sst() {
        for &(wl_um, temp_k) in &[
            (0.1, 205.0),
            (0.55, 5778.0),
            (3.9, 295.0),
            (10.8, 288.15),
            (12.0, 220.0),
            (100.0, 250.0),
        ] {
            let rad = planck_radiance_and_brightness_temp(wl_um, temp_k, false).unwrap();
            assert!(rad > 0.0);
            let tb_back = planck_radiance_and_brightness_temp(wl_um, rad, true).unwrap();
            assert!(
                (tb_back - temp_k).abs() < 1.0e-12,
                "Planck roundtrip error exceeded 1e-12 at wl={wl_um}, T={temp_k}: got {tb_back}"
            );
        }

        // Moist tropical boundary layer absorbs more at 12 um than 11 um (T11 > T12),
        // and slant path (zenith 50 deg > 0 deg) amplifies water-vapor correction!
        let sst_nadir = split_window_sst_retrieval(296.0, 293.8, 0.0).unwrap();
        let sst_slant = split_window_sst_retrieval(296.0, 293.8, 50.0).unwrap();
        assert!(sst_nadir > 300.0 && sst_slant > sst_nadir);
    }

    #[test]
    fn rodgers_oem_reduces_uncertainty_and_bounds_dfs() {
        let n = 3;
        let m = 3;
        let x_prior = [280.0, 260.0, 240.0];
        let s_a_diag = [25.0, 25.0, 25.0]; // prior std = 5 K
        let k_jac = [
            1.0, 0.2, 0.0, //
            0.1, 0.9, 0.2, //
            0.0, 0.1, 0.5, //
        ];
        let s_eps_diag = [1.0, 1.0, 4.0];
        let x_true = [286.0, 255.0, 244.0];
        let mut y_obs = [0.0; 3];
        for r in 0..m {
            for c in 0..n {
                y_obs[r] += k_jac[r * n + c] * x_true[c];
            }
        }

        let oem = rodgers_optimal_estimation_retrieval(
            n,
            m,
            &x_prior,
            &s_a_diag,
            &k_jac,
            &s_eps_diag,
            &y_obs,
        )
        .unwrap();

        assert!(oem.dfs_signal > 2.0 && oem.dfs_signal < 3.0);
        for i in 0..n {
            let prior_std = s_a_diag[i].sqrt();
            assert!(
                oem.posterior_std[i] < prior_std,
                "OEM posterior std {} must shrink below prior std {prior_std}",
                oem.posterior_std[i]
            );
            assert!(
                (oem.x_hat[i] - x_true[i]).abs() < (x_prior[i] - x_true[i]).abs(),
                "OEM retrieval must move closer to truth at level {i}"
            );
        }
    }

    #[test]
    fn chapman_ozone_layer_matches_analytical_peak_altitude() {
        let cfg = ChapmanLayerConfig {
            scale_height_km: 7.5,
            surface_n0_cm3: 5.0e18,
            sigma_abs_cm2: 1.0e-22,
            solar_flux_inf: 1.0e13,
            zenith_deg: 30.0,
        };
        let alts: Vec<f64> = (0..=800).map(|k| (k as f64) * 0.1).collect(); // 0.0 .. 80.0 km
        let (q_prof, z_max) = chapman_ozone_production_profile(&alts, cfg).unwrap();

        let (best_idx, &q_peak) = q_prof
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert!(q_peak > 0.0);
        assert!(
            (alts[best_idx] - z_max).abs() <= 0.1,
            "grid peak {} km must match analytical z_max {z_max} km",
            alts[best_idx]
        );
    }

    #[test]
    fn leighton_implicit_step_conserves_nox_and_ox_at_3600s_stiff_dt() {
        let (no0, no2_0, o3_0) = (8.0, 22.0, 35.0);
        let n0 = no0 + no2_0;
        let ox0 = o3_0 + no2_0;
        let j = 0.012;
        let k = 4.5e-4;

        let (no, no2, o3) =
            leighton_nox_o3_implicit_step(no0, no2_0, o3_0, j, k, 3600.0, 5).unwrap();
        assert!(no >= 0.0 && no2 >= 0.0 && o3 >= 0.0);
        assert!(((no + no2) - n0).abs() < 1.0e-13);
        assert!(((o3 + no2) - ox0).abs() < 1.0e-13);
        // After 5 stiff 1-hr steps, must satisfy Leighton PSS j*[NO2] == k*[NO]*[O3]
        assert!((j * no2 - k * no * o3).abs() < 1.0e-6);
    }

    #[test]
    fn gaussian_plume_pasquill_gifford_stability_a_vs_f() {
        // Elevated stack (H = 60 m) at x = 300 m downwind: unstable Class A mixes plume to ground,
        // whereas strongly stable Class F keeps plume lofted aloft (C_A >> C_F near stack)
        let c_a_near = gaussian_plume_ground_conc_ug_m3(300.0, 0.0, 50.0, 4.0, 60.0, 'A').unwrap();
        let c_f_near = gaussian_plume_ground_conc_ug_m3(300.0, 0.0, 50.0, 4.0, 60.0, 'F').unwrap();
        assert!(c_a_near > 100.0 && c_f_near < 1.0e-6 && c_a_near > c_f_near * 1.0e6);

        // Ground-level release (H = 0 m) at x = 1000 m: stable Class F traps high centerline conc
        let c_a_sfc = gaussian_plume_ground_conc_ug_m3(1000.0, 0.0, 10.0, 3.0, 0.0, 'A').unwrap();
        let c_f_sfc = gaussian_plume_ground_conc_ug_m3(1000.0, 0.0, 10.0, 3.0, 0.0, 'F').unwrap();
        assert!(c_f_sfc > c_a_sfc * 20.0);
    }

    #[test]
    fn kessler_microphysics_conserves_total_water_to_machine_precision() {
        // Case A: Supersaturated condensation + autoconversion + accretion
        let (qv0, qc0, qr0) = (0.016, 0.0015, 0.0005);
        let tot_a = qv0 + qc0 + qr0;
        let (qv1, qc1, qr1) =
            kessler_warm_rain_microphysics_step(qv0, qc0, qr0, 0.013, 30.0).unwrap();
        assert!(qv1 >= 0.0 && qc1 >= 0.0 && qr1 > qr0);
        assert!(
            ((qv1 + qc1 + qr1) - tot_a).abs() < 1.0e-15,
            "mass error = {:e}",
            (qv1 + qc1 + qr1) - tot_a
        );

        // Case B: Sub-cloud dry air rain evaporation
        let (qv_d, qc_d, qr_d) = (0.004, 0.0, 0.002);
        let tot_b = qv_d + qc_d + qr_d;
        let (qv2, qc2, qr2) =
            kessler_warm_rain_microphysics_step(qv_d, qc_d, qr_d, 0.014, 120.0).unwrap();
        assert!(qv2 > qv_d && qc2 == 0.0 && qr2 < qr_d && qr2 >= 0.0);
        assert!(((qv2 + qc2 + qr2) - tot_b).abs() < 1.0e-15);
    }

    #[test]
    fn penman_monteith_fao56_and_green_ampt_and_muskingum_hydrology() {
        // FAO-56 Brussels benchmark (~4.1 mm/day)
        let et0 = penman_monteith_fao56_et0_mm_day(13.28, 0.0, 16.9, 2.078, 63.0, 100.1).unwrap();
        assert!((et0 - 4.10).abs() < 0.15, "unexpected FAO-56 ET0: {et0}");

        // Green-Ampt heavy storm burst exceeding soil capacity -> exact rainfall = delta_F + runoff
        let rain = 35.0;
        let (f_new, df, runoff) =
            green_ampt_infiltration_step(5.0, 10.0, 110.0, 0.25, rain, 0.5).unwrap();
        assert!(df > 0.0 && runoff > 0.0);
        assert!((f_new - (5.0 + df)).abs() < 1.0e-12);
        assert!(((df + runoff) - rain).abs() < 1.0e-12);

        // Muskingum flood wave: peak attenuation & volume conservation
        let mut inflow = vec![10.0; 40];
        let storm = [10.0, 35.0, 95.0, 160.0, 120.0, 65.0, 30.0, 15.0];
        for (i, &q) in storm.iter().enumerate() {
            inflow[i + 1] = q;
        }
        let outflow = muskingum_channel_routing(&inflow, 2.0, 0.2, 1.0).unwrap();
        let peak_in = max_nan(&inflow);
        let peak_out = max_nan(&outflow);
        assert!(peak_out < peak_in && peak_out > 80.0);
        let vol_in: f64 = inflow.iter().sum();
        let vol_out: f64 = outflow.iter().sum();
        assert!((vol_in - vol_out).abs() / vol_in < 1.0e-4);
    }

    #[test]
    fn snowpack_water_budget_and_stefan_sqrt_fdd_scaling() {
        let temps = [-6.0, -3.0, -1.0, 2.0, 5.0, 8.0, -2.0, 4.0];
        let precip = [12.0, 8.0, 5.0, 4.0, 0.0, 10.0, 6.0, 2.0];
        let (swe, runoff) = degree_day_snowpack_balance(&temps, &precip, 3.5, 0.0).unwrap();
        let total_p: f64 = precip.iter().sum();
        let total_q: f64 = runoff.iter().sum();
        let swe_end = *swe.last().unwrap();
        assert!((total_p - (swe_end + total_q)).abs() < 1.0e-12);

        // Stefan sea-ice growth from h0 = 0 scales as sqrt(FDD): 4x FDD -> 2x thickness
        let h1 = stefan_sea_ice_thickness_m(0.0, 250.0, 2.1, 917.0, 3.34e5).unwrap();
        let h2 = stefan_sea_ice_thickness_m(0.0, 1000.0, 2.1, 917.0, 3.34e5).unwrap();
        assert!(h1 > 0.3 && (h2 / h1 - 2.0).abs() < 1.0e-12);
    }

    #[test]
    fn unesco_seawater_density_cabbeling_and_munk_gyre_overshoot() {
        let rho_check = seawater_unesco_density_kg_m3(35.0, 5.0).unwrap();
        assert!(
            (rho_check - 1_027.675_47).abs() < 1.0e-3,
            "UNESCO (35 PSU, 5 C) check failed: {rho_check}"
        );

        // Cabbeling (nonlinear densification upon mixing cold fresh & warm salty parcels)
        let (s1, t1) = (34.0, 1.0);
        let (s2, t2) = (35.5, 14.0);
        let rho1 = seawater_unesco_density_kg_m3(s1, t1).unwrap();
        let rho2 = seawater_unesco_density_kg_m3(s2, t2).unwrap();
        let rho_mix =
            seawater_unesco_density_kg_m3(0.5 * (s1 + s2), 0.5 * (t1 + t2)).unwrap();
        assert!(
            rho_mix > 0.5 * (rho1 + rho2) + 0.1,
            "cabbeling requires mixed density {rho_mix} > linear mean {}",
            0.5 * (rho1 + rho2)
        );

        // Munk western boundary streamfunction exhibits coastal overshoot > 1.0
        let xs: Vec<f64> = (0..=200).map(|i| (i as f64) * 0.005).collect();
        let psi = munk_western_boundary_streamfunction(&xs, 0.02).unwrap();
        assert!(psi[0].abs() < 1.0e-12);
        let psi_max = max_nan(&psi);
        assert!(
            psi_max > 1.08,
            "expected Munk recirculation overshoot > 1.08, got {psi_max}"
        );
    }

    #[test]
    fn solar_toa_polar_day_night_windchill_wbgt_and_ebm_bistability() {
        // June solstice (~day 172): North Pole in 24h polar day, South Pole in 0h polar night
        let (q_np_jun, hrs_np_jun) = solar_toa_daily_insolation_wm2(90.0, 172, 1361.0).unwrap();
        let (q_sp_jun, hrs_sp_jun) = solar_toa_daily_insolation_wm2(-90.0, 172, 1361.0).unwrap();
        assert!(q_np_jun > 500.0 && (hrs_np_jun - 24.0).abs() < 1.0e-12);
        assert!(q_sp_jun == 0.0 && hrs_sp_jun == 0.0);

        // Wind-chill & WBGT physical regimes
        let (wc_cold, _) = apparent_windchill_and_wbgt(-15.0, 60.0, 35.0, 100.0).unwrap();
        let (wc_mild, wbgt_shade) = apparent_windchill_and_wbgt(14.0, 50.0, 20.0, 0.0).unwrap();
        let (_, wbgt_sun) = apparent_windchill_and_wbgt(35.0, 75.0, 6.0, 850.0).unwrap();
        assert!(wc_cold < -25.0 && (wc_mild - 14.0).abs() < 1.0e-12);
        assert!(wbgt_sun > 33.0 && wbgt_sun > wbgt_shade + 15.0);

        // Budyko-Sellers 1D EBM hysteresis at S0 = 1361 W/m^2
        let (t_warm, ice_free_warm) =
            budyko_sellers_ebm_equilibrium(36, 1361.0, 3.74, 15.0, 200).unwrap();
        let (t_snow, ice_free_snow) =
            budyko_sellers_ebm_equilibrium(36, 1361.0, 3.74, -40.0, 200).unwrap();
        assert!(ice_free_warm > 0.85 && ice_free_snow == 0.0);
        assert!(t_warm[18] > 20.0 && t_snow[18] < -25.0);
    }

    #[test]
    fn adversarial_nan_and_domain_guards_reject_invalid_inputs() {
        assert!(radar_zr_and_dualpol_rainrate(f64::NAN, 1.0, 0.5).is_err());
        assert!(radar_zr_and_dualpol_rainrate(95.0, 1.0, 0.5).is_err());
        assert!(radar_zr_and_dualpol_rainrate(40.0, 1.0, 40.5).is_err());
        assert!(doppler_velocity_unwrap_1d(&[], 25.0).is_err());
        assert!(doppler_velocity_unwrap_1d(&[1.0, f64::INFINITY], 25.0).is_err());
        assert!(planck_radiance_and_brightness_temp(0.0, 300.0, false).is_err());
        assert!(split_window_sst_retrieval(295.0, 293.0, 80.0).is_err());
        assert!(rodgers_optimal_estimation_retrieval(
            2,
            2,
            &[1.0, 2.0],
            &[1.0, 0.0],
            &[1.0, 0.0, 0.0, 1.0],
            &[1.0, 1.0],
            &[1.0, 2.0],
        )
        .is_err());
        assert!(chapman_ozone_production_profile(
            &[20.0],
            ChapmanLayerConfig {
                scale_height_km: 7.5,
                surface_n0_cm3: 5e18,
                sigma_abs_cm2: 1e-22,
                solar_flux_inf: 1e13,
                zenith_deg: 86.0,
            }
        )
        .is_err());
        assert!(leighton_nox_o3_implicit_step(1.0, 1.0, 1.0, 0.01, 1e-4, 0.0, 1).is_err());
        assert!(gaussian_plume_ground_conc_ug_m3(100.0, 0.0, 1.0, 2.0, 10.0, 'G').is_err());
        assert!(kessler_warm_rain_microphysics_step(-0.001, 0.0, 0.0, 0.01, 10.0).is_err());
        assert!(penman_monteith_fao56_et0_mm_day(10.0, 0.0, 20.0, 2.0, 105.0, 101.3).is_err());
        assert!(green_ampt_infiltration_step(0.0, 5.0, 100.0, 1.2, 10.0, 1.0).is_err());
        // Violates Muskingum 2*K*X <= dt (2*4*0.4 = 3.2 > dt = 1.0)
        assert!(muskingum_channel_routing(&[10.0, 20.0], 4.0, 0.4, 1.0).is_err());
        assert!(degree_day_snowpack_balance(&[0.0], &[-1.0], 3.0, 0.0).is_err());
        assert!(stefan_sea_ice_thickness_m(0.0, -10.0, 2.1, 917.0, 3.34e5).is_err());
        assert!(seawater_unesco_density_kg_m3(50.0, 10.0).is_err());
        assert!(munk_western_boundary_streamfunction(&[1.2], 0.05).is_err());
        assert!(solar_toa_daily_insolation_wm2(45.0, 367, 1361.0).is_err());
        assert!(apparent_windchill_and_wbgt(f64::NAN, 50.0, 10.0, 0.0).is_err());
        assert!(budyko_sellers_ebm_equilibrium(3, 1361.0, 3.74, 15.0, 100).is_err());
    }

    #[test]
    fn adversarial_domain_iii_earth_system_reproducers() {
        // [III-C02] Leighton dark NOx-O3 titration without catastrophic n_inv = 1e16 + 0.5 cancellation
        let (no, no2, o3) =
            leighton_nox_o3_implicit_step(1.0e16, 0.5, 0.5, 0.0, 1.0e-4, 1.0, 1).unwrap();
        assert!(
            (0.0..1.0e-10).contains(&o3),
            "dark O3 must titrate downward cleanly, never fabricate O3=1.0: got o3={o3}"
        );
        assert!((no2 - 1.0).abs() < 1.0e-10, "NO2 must rise to ~1.0, got {no2}");
        assert!(no.is_finite() && no > 0.0);

        // Pure photolysis (k == 0 => a == 0) branch
        let (no_p, no2_p, o3_p) =
            leighton_nox_o3_implicit_step(2.0, 4.0, 10.0, 1.0, 0.0, 1.0, 1).unwrap();
        assert!((no2_p - 2.0).abs() < 1.0e-13);
        assert!((no_p - 4.0).abs() < 1.0e-13);
        assert!((o3_p - 12.0).abs() < 1.0e-13);

        // [III-C03] Rodgers OEM ultra-low observation noise (2e-16, 1e-17, 1e-308) without precision-matrix overflow
        for &se in &[2.0e-16, 1.0e-17, 1.0e-308] {
            let oem_1d = rodgers_optimal_estimation_retrieval(
                1,
                1,
                &[280.0],
                &[25.0],
                &[1.0],
                &[se],
                &[286.5],
            )
            .unwrap();
            assert!((oem_1d.x_hat[0] - 286.5).abs() < 1.0e-12);
            assert!(oem_1d.dfs_signal <= 1.0 && oem_1d.dfs_signal > 0.999_999_999_999);
            assert!(oem_1d.posterior_std[0].is_finite() && oem_1d.posterior_std[0] <= 5.0);

            let oem_3x1 = rodgers_optimal_estimation_retrieval(
                3,
                1,
                &[280.0, 260.0, 240.0],
                &[25.0, 25.0, 25.0],
                &[0.5, 0.3, 0.2],
                &[se],
                &[270.0],
            )
            .unwrap();
            assert!(
                oem_3x1.dfs_signal <= 1.0 && oem_3x1.dfs_signal > 0.999_999_999,
                "3x1 OEM DFS must stay <= 1.0 at se={se:e}, got {}",
                oem_3x1.dfs_signal
            );
            assert!(oem_3x1.x_hat.iter().all(|v| v.is_finite()));
            assert!(oem_3x1.posterior_std.iter().all(|v| v.is_finite()));
        }

        // [III-H05] Chapman z_max_km clamped to 0.0 when solar_flux_inf == 0.0 or tau0 <= 1.0
        let (_, z_night) = chapman_ozone_production_profile(
            &[0.0, 20.0],
            ChapmanLayerConfig {
                scale_height_km: 7.5,
                surface_n0_cm3: 5.0e18,
                sigma_abs_cm2: 1.0e-22,
                solar_flux_inf: 0.0,
                zenith_deg: 0.0,
            },
        )
        .unwrap();
        assert_eq!(z_night, 0.0);
        let (_, z_thin) = chapman_ozone_production_profile(
            &[0.0, 10.0],
            ChapmanLayerConfig {
                scale_height_km: 7.5,
                surface_n0_cm3: 1.0e12,
                sigma_abs_cm2: 1.0e-22,
                solar_flux_inf: 1.0e13,
                zenith_deg: 0.0,
            },
        )
        .unwrap();
        assert_eq!(z_thin, 0.0);

        // [III-H05] Gaussian plume log-space underflow, zero emission, and lowercase stability class
        assert_eq!(
            gaussian_plume_ground_conc_ug_m3(1.0e-150, 0.0, 10.0, 4.0, 50.0, 'D').unwrap(),
            0.0
        );
        assert_eq!(
            gaussian_plume_ground_conc_ug_m3(1.0e-150, 0.0, 0.0, 4.0, 0.0, 'd').unwrap(),
            0.0
        );
        assert!(gaussian_plume_ground_conc_ug_m3(100.0, 0.0, 0.0, 4.0, 10.0, 'z').is_err());
        let c_upper = gaussian_plume_ground_conc_ug_m3(500.0, 25.0, 15.0, 3.5, 40.0, 'C').unwrap();
        let c_lower = gaussian_plume_ground_conc_ug_m3(500.0, 25.0, 15.0, 3.5, 40.0, 'c').unwrap();
        assert!((c_upper - c_lower).abs() < 1.0e-12);

        // [III-H07] Doppler fold precision limit, FAO-56 bounds, Green-Ampt tiny-r series, Budyko-Sellers guards
        assert!(doppler_velocity_unwrap_1d(&[0.0, 1.0e20], 1.0).is_err());
        assert!(penman_monteith_fao56_et0_mm_day(10.0, 0.0, 20.0, 250.0, 50.0, 101.3).is_err());
        assert!(penman_monteith_fao56_et0_mm_day(10.0, 0.0, 20.0, 2.0, 50.0, 250.0).is_err());
        assert!(penman_monteith_fao56_et0_mm_day(10.0, 0.0, 20.0, 200.0, 100.0, 101.3).is_ok());

        let (_, df_tiny, _) =
            green_ampt_infiltration_step(0.0, 1.0e-8, 100.0, 0.5, 1.0, 1.0e-4).unwrap();
        let expected_tiny = (2.0 * 50.0 * 1.0e-12_f64).sqrt();
        assert!(
            ((df_tiny - expected_tiny) / expected_tiny).abs() < 1.0e-5,
            "Green-Ampt tiny-r Newton failed: got {df_tiny:e}, expected {expected_tiny:e}"
        );

        let (t_iso, _) =
            budyko_sellers_ebm_equilibrium(12, 1361.0, 1.0e308, 15.0, 200).unwrap();
        assert!((t_iso[0] - t_iso[6]).abs() < 1.0e-9);
        assert!(budyko_sellers_ebm_equilibrium(12, 1361.0, 3.74, 250.0, 1).is_err());

        // [III-L12] Kessler dt_s == 0.0 preserves saturation adjustment
        let (qv_s, qc_s, qr_s) =
            kessler_warm_rain_microphysics_step(0.018, 0.001, 0.002, 0.012, 0.0).unwrap();
        assert!((qv_s - 0.012).abs() < 1.0e-15);
        assert!((qc_s - 0.007).abs() < 1.0e-15);
        assert!((qr_s - 0.002).abs() < 1.0e-15);
    }
}
