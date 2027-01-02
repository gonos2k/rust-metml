//! Tropical Cyclones, Ocean-Atmosphere Climate Dynamics, Chaotic Predictability,
//! Hydrometeorology, and Advanced NWP Numerics (`metml-weather::climate_hydro`).

use std::f64::consts::E;

/// Holland (1980) analytical tropical cyclone sea-level pressure (hPa) and gradient wind speed (m/s)
/// at radial distance `r_km` from the storm center.
pub fn holland_typhoon_profile(
    r_km: f64,
    p_center_hpa: f64,
    p_env_hpa: f64,
    r_max_km: f64,
    holland_b: f64,
    f_coriolis_s1: f64,
) -> (f64, f64) {
    let r_m = (r_km.max(0.5)) * 1000.0;
    let rm_m = (r_max_km.max(1.0)) * 1000.0;
    let dp_pa = ((p_env_hpa - p_center_hpa).max(0.0)) * 100.0;
    let b = holland_b.clamp(0.8, 2.5);
    let ratio_b = (rm_m / r_m).powf(b);
    let exp_term = (-ratio_b).exp();
    let p_hpa = p_center_hpa + (p_env_hpa - p_center_hpa) * exp_term;

    let rho_air = 1.15;
    let v_cyclo_sq = (b * dp_pa / rho_air) * ratio_b * exp_term;
    let fr_half = 0.5 * f_coriolis_s1.abs() * r_m;
    let v_grad = (v_cyclo_sq + fr_half * fr_half).sqrt() - fr_half;
    (p_hpa, v_grad.max(0.0))
}

/// Emanuel (1988/1995) Tropical Cyclone Maximum Potential Intensity (MPI) surface wind speed (m/s):
/// $V_{\max} = \sqrt{\frac{C_k}{C_D} \frac{T_s - T_o}{T_o} (k_0^* - k_a)}$.
pub fn emanuel_mpi_ms(
    sst_k: f64,
    t_outflow_k: f64,
    ck_cd_ratio: f64,
    enthalpy_diseq_jkg: f64,
) -> f64 {
    let eff = ((sst_k - t_outflow_k).max(0.0)) / t_outflow_k.max(180.0);
    (ck_cd_ratio.max(0.1) * eff * enthalpy_diseq_jkg.max(0.0)).sqrt()
}

/// Operational Dvorak-inspired infrared satellite heuristic mapping eye brightness temperature `eye_bt_k`
/// and surrounding cold eyewall ring brightness temperature `ring_bt_k` to `(CI_number, Vmax_ms, MSLP_hpa)`.
pub fn dvorak_ir_heuristic_intensity(eye_bt_k: f64, ring_bt_k: f64) -> (f64, f64, f64) {
    // Colder eyewall CDO/ring (e.g. 195 K = -78 C) + warmer eye (e.g. 285 K = +12 C) -> higher CI (1.5..8.0)
    let cold_ring_score = ((245.0 - ring_bt_k) / 11.0).clamp(1.0, 6.2);
    let eye_warmth_bonus = ((eye_bt_k - ring_bt_k - 25.0) / 30.0).clamp(0.0, 1.8);
    let ci = (cold_ring_score + eye_warmth_bonus).clamp(1.5, 8.0);
    // Empirical Dvorak KMA/JTWC-like CI -> 10-min/1-min wind & NW Pacific pressure relationship
    let vmax_ms = 6.3 * ci.powf(1.22);
    let mslp_hpa = (1010.0 - 2.35 * ci.powf(2.05)).clamp(870.0, 1008.0);
    (ci, vmax_ms, mslp_hpa)
}

/// Classic Lorenz-63 chaotic atmospheric convection integrator ($\sigma=10, \rho=28, \beta=8/3$) via RK4,
/// evolving twin perturbed trajectories to measure Lyapunov error growth.
/// Returns `(final_state_a, initial_l2_distance, final_l2_distance)`.
pub fn lorenz63_rk4_twin_divergence(
    init_a: [f64; 3],
    init_b: [f64; 3],
    dt: f64,
    steps: usize,
) -> ([f64; 3], f64, f64) {
    let rhs = |s: [f64; 3]| -> [f64; 3] {
        let (x, y, z) = (s[0], s[1], s[2]);
        [10.0 * (y - x), x * (28.0 - z) - y, x * y - (8.0 / 3.0) * z]
    };
    let rk4 = |s: [f64; 3]| -> [f64; 3] {
        let k1 = rhs(s);
        let k2 = rhs([
            s[0] + 0.5 * dt * k1[0],
            s[1] + 0.5 * dt * k1[1],
            s[2] + 0.5 * dt * k1[2],
        ]);
        let k3 = rhs([
            s[0] + 0.5 * dt * k2[0],
            s[1] + 0.5 * dt * k2[1],
            s[2] + 0.5 * dt * k2[2],
        ]);
        let k4 = rhs([s[0] + dt * k3[0], s[1] + dt * k3[1], s[2] + dt * k3[2]]);
        [
            s[0] + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
            s[1] + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
            s[2] + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
        ]
    };
    let dist = |a: [f64; 3], b: [f64; 3]| -> f64 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };

    let d0 = dist(init_a, init_b);
    let mut a = init_a;
    let mut b = init_b;
    for _ in 0..steps {
        a = rk4(a);
        b = rk4(b);
    }
    (a, d0, dist(a, b))
}

/// Jin (1997) ENSO Recharge-Discharge Oscillator RK4 integration for eastern-Pacific SST anomaly $T$ (K)
/// and western-Pacific thermocline depth anomaly $h$ (10 m units) over `steps` of `dt_months`.
pub fn enso_recharge_oscillator_integrate(
    t0_k: f64,
    h0_unit: f64,
    dt_months: f64,
    steps: usize,
) -> Vec<(f64, f64)> {
    // Weakly damped/self-sustained ~3.8-year (45-month) period coupled with nonlinear cubic saturation
    let r_growth = 0.035; // month^-1 Bjerknes positive feedback
    let gamma = 0.14; // thermocline -> SST coupling
    let alpha = 0.14; // wind-stress -> thermocline discharge
    let eps_damping = 0.015;
    let c_nonlin = 0.012;

    let rhs = |t: f64, h: f64| -> (f64, f64) {
        let dt_val = r_growth * t + gamma * h - c_nonlin * t * t * t;
        let dh_val = -eps_damping * h - alpha * t;
        (dt_val, dh_val)
    };

    let mut out = Vec::with_capacity(steps + 1);
    let (mut t, mut h) = (t0_k, h0_unit);
    out.push((t, h));
    for _ in 0..steps {
        let (k1t, k1h) = rhs(t, h);
        let (k2t, k2h) = rhs(t + 0.5 * dt_months * k1t, h + 0.5 * dt_months * k1h);
        let (k3t, k3h) = rhs(t + 0.5 * dt_months * k2t, h + 0.5 * dt_months * k2h);
        let (k4t, k4h) = rhs(t + dt_months * k3t, h + dt_months * k3h);
        t += (dt_months / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t);
        h += (dt_months / 6.0) * (k1h + 2.0 * k2h + 2.0 * k3h + k4h);
        out.push((t, h));
    }
    out
}

/// Nondimensional Stommel (1961) two-box thermohaline (AMOC) equilibrium solver:
/// evolves salinity gradient $y$ toward steady state under thermal forcing $\mu_T$ and freshwater forcing $F_S$.
/// Flow $q = \mu_T - y$: `q > 0` is the modern thermally driven poleward AMOC; `q < 0` is collapsed/haline-reversed.
pub fn stommel_amoc_equilibrium(
    thermal_forcing: f64,
    freshwater_hosing: f64,
    init_salinity_grad: f64,
) -> (f64, bool) {
    let mut y = init_salinity_grad;
    let dt = 0.01;
    for _ in 0..4000 {
        let q = thermal_forcing - y;
        // dy/dt = F_S - y * (1 + |q|)
        let dydt = freshwater_hosing - y * (1.0 + q.abs());
        y += dt * dydt;
    }
    let q_eq = thermal_forcing - y;
    (q_eq, q_eq > 0.0)
}

/// Budyko-Sellers nonlinear ice-albedo feedback energy-balance model returning
/// `(warm_branch_temp_k, snowball_branch_temp_k)` at solar multiplier `solar_mult` (1.0 = present sun).
pub fn budyko_ice_albedo_hysteresis(solar_mult: f64) -> (f64, f64) {
    let albedo = |t_k: f64| -> f64 {
        if t_k <= 260.0 {
            0.62 // Snowball Earth ice-covered albedo
        } else if t_k >= 285.0 {
            0.29 // Warm ice-free albedo
        } else {
            0.62 - (0.62 - 0.29) * ((t_k - 260.0) / 25.0)
        }
    };
    let solve_from = |mut t: f64| -> f64 {
        let s = 1361.0 * solar_mult;
        let eps_eff = 0.61;
        for _ in 0..400 {
            let absorbed = 0.25 * s * (1.0 - albedo(t));
            let emitted = eps_eff * 5.670_374_419e-8 * t.powi(4);
            t += 0.05 * (absorbed - emitted);
        }
        t
    };
    (solve_from(295.0), solve_from(235.0))
}

/// Non-parametric Mann-Kendall monotonic trend $Z$-statistic (with Kendall 1975 tie-group variance correction)
/// and Sen's median slope estimator for hydro-climatic time series (robust against outliers).
pub fn mann_kendall_and_sens_slope(series: &[f64]) -> (f64, f64) {
    let clean: Vec<f64> = series.iter().copied().filter(|v| v.is_finite()).collect();
    let n = clean.len();
    if n < 3 {
        return (0.0, 0.0);
    }
    let mut s_stat: i64 = 0;
    let mut slopes = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            let diff = clean[j] - clean[i];
            if diff > 1e-12 {
                s_stat += 1;
            } else if diff < -1e-12 {
                s_stat -= 1;
            }
            slopes.push(diff / ((j - i) as f64));
        }
    }

    // Count tied groups within `1e-12` tolerance for Kendall tie-variance correction
    let mut sorted_vals = clean;
    sorted_vals.sort_by(|a, b| a.total_cmp(b));
    let mut tie_term = 0.0f64;
    let mut idx = 0usize;
    while idx < n {
        let mut run = 1usize;
        while idx + run < n && (sorted_vals[idx + run] - sorted_vals[idx]).abs() <= 1e-12 {
            run += 1;
        }
        if run > 1 {
            let tf = run as f64;
            tie_term += tf * (tf - 1.0) * (2.0 * tf + 5.0);
        }
        idx += run;
    }

    let nf = n as f64;
    let var_s = ((nf * (nf - 1.0) * (2.0 * nf + 5.0)) - tie_term) / 18.0;
    if var_s <= 1e-15 {
        return (0.0, 0.0);
    }
    let z = if s_stat > 0 {
        ((s_stat as f64) - 1.0) / var_s.sqrt()
    } else if s_stat < 0 {
        ((s_stat as f64) + 1.0) / var_s.sqrt()
    } else {
        0.0
    };
    slopes.sort_by(|a, b| a.total_cmp(b));
    let mid = slopes.len() / 2;
    let sen = if slopes.len().is_multiple_of(2) {
        0.5 * (slopes[mid - 1] + slopes[mid])
    } else {
        slopes[mid]
    };
    (z, sen)
}

/// Priestley-Taylor radiative reference evapotranspiration $ET_0$ ($\text{mm/day}$), $\alpha_{\text{PT}} = 1.26$.
pub fn priestley_taylor_et0_mm_day(
    net_rad_mj_m2_day: f64,
    temp_c: f64,
    pressure_kpa: f64,
) -> f64 {
    if !net_rad_mj_m2_day.is_finite() || !temp_c.is_finite() || !pressure_kpa.is_finite() {
        return f64::NAN;
    }
    if temp_c <= -237.0 || pressure_kpa <= 0.0 || net_rad_mj_m2_day <= 0.0 {
        return 0.0;
    }
    // Slope of saturation vapor pressure curve Delta (kPa / C) & psychrometric constant gamma (kPa / C)
    let denom_t = temp_c + 237.3;
    let es_kpa = 0.6108 * (17.27 * (temp_c / denom_t)).exp();
    let delta = 4098.0 * es_kpa / (denom_t * denom_t);
    let gamma = 0.000665 * pressure_kpa;
    if !delta.is_finite() || !gamma.is_finite() || (delta + gamma) <= 0.0 {
        return 0.0;
    }
    let lambda_mj_kg = 2.45;
    let alpha_pt = 1.26;
    let et0 = alpha_pt * (delta / (delta + gamma)) * (net_rad_mj_m2_day / lambda_mj_kg);
    if et0.is_finite() && et0 > 0.0 {
        et0
    } else {
        0.0
    }
}

/// USDA SCS Curve Number (CN) direct storm runoff (mm) + hydrological skill metrics `(Runoff_mm, NSE, KGE)`.
pub fn scs_runoff_and_nse_kge(
    rainfall_mm: f64,
    curve_number: f64,
    sim_discharge: &[f64],
    obs_discharge: &[f64],
) -> (f64, f64, f64) {
    let cn = curve_number.clamp(30.0, 99.5);
    let s_retention_mm = 254.0 * (100.0 / cn - 1.0);
    let ia = 0.2 * s_retention_mm;
    let runoff_mm = if rainfall_mm > ia {
        (rainfall_mm - ia).powi(2) / (rainfall_mm - ia + s_retention_mm)
    } else {
        0.0
    };

    let n = sim_discharge.len().min(obs_discharge.len());
    if n == 0 {
        return (runoff_mm, 0.0, 0.0);
    }
    let nf = n as f64;
    let mean_o = obs_discharge[..n].iter().sum::<f64>() / nf;
    let mean_s = sim_discharge[..n].iter().sum::<f64>() / nf;

    let mut num_nse = 0.0;
    let mut den_nse = 0.0;
    let mut cov = 0.0;
    let mut var_s = 0.0;
    for i in 0..n {
        let ds = sim_discharge[i] - mean_s;
        let dobs = obs_discharge[i] - mean_o;
        let err = sim_discharge[i] - obs_discharge[i];
        num_nse += err * err;
        den_nse += dobs * dobs;
        cov += ds * dobs;
        var_s += ds * ds;
    }
    let nse = 1.0 - num_nse / den_nse.max(1e-12);
    let r = cov / (var_s.sqrt() * den_nse.sqrt()).max(1e-12);
    let alpha = (var_s / nf).sqrt() / ((den_nse / nf).sqrt().max(1e-12));
    let beta = mean_s / mean_o.max(1e-12);
    let kge = 1.0 - ((r - 1.0).powi(2) + (alpha - 1.0).powi(2) + (beta - 1.0).powi(2)).sqrt();
    (runoff_mm, nse, kge)
}

/// Adaptive Courant-Friedrichs-Lewy (CFL) NWP time-step heuristic keeping $\text{CFL} = \frac{u_{\max}\Delta t}{\Delta x} \le \text{target}$.
pub fn adaptive_cfl_timestep_heuristic(
    dx_m: f64,
    max_wind_speed_ms: f64,
    target_cfl: f64,
    dt_bounds_s: (f64, f64),
) -> (f64, f64) {
    let raw_dt = (target_cfl * dx_m) / max_wind_speed_ms.max(1e-3);
    let dt = raw_dt.clamp(dt_bounds_s.0, dt_bounds_s.1);
    let actual_cfl = (max_wind_speed_ms * dt) / dx_m.max(1.0);
    (dt, actual_cfl)
}

/// Robert-Asselin-Williams (RAW, Williams 2009) 3-time-level leapfrog filter suppressing computational mode
/// while preserving 3rd-order amplitude accuracy ($\alpha \approx 0.53$).
pub fn robert_asselin_williams_filter(
    x_prev: f64,
    x_curr: f64,
    x_next_unfiltered: f64,
    nu: f64,
    alpha: f64,
) -> (f64, f64) {
    let d = x_prev - 2.0 * x_curr + x_next_unfiltered;
    let x_curr_filt = x_curr + 0.5 * nu * alpha * d;
    let x_next_filt = x_next_unfiltered - 0.5 * nu * (1.0 - alpha) * d;
    (x_curr_filt, x_next_filt)
}

/// Gaspari & Cohn (1999) 5th-order piecewise rational localization heuristic with exact compact support at $r = 2c$.
pub fn gaspari_cohn_5th_order(distance: f64, half_width_c: f64) -> f64 {
    let c = half_width_c.max(1e-9);
    let z = distance.abs() / c;
    if z >= 2.0 {
        0.0
    } else if z <= 1.0 {
        -0.25 * z.powi(5) + 0.5 * z.powi(4) + 0.625 * z.powi(3) - (5.0 / 3.0) * z.powi(2) + 1.0
    } else {
        (1.0 / 12.0) * z.powi(5) - 0.5 * z.powi(4) + 0.625 * z.powi(3) + (5.0 / 3.0) * z.powi(2)
            - 5.0 * z
            + 4.0
            - (2.0 / 3.0) / z
    }
}

/// Barnes 2-pass successive-correction Gaussian objective analysis heuristic at `query_xy`
/// from scattered station tuples `(x, y, value)` with `gamma` ($0.2\text{–}0.4$) second-pass scale sharpening.
pub fn barnes_successive_correction_2pass(
    stations_xyv: &[(f64, f64, f64)],
    query_xy: (f64, f64),
    length_scale: f64,
    gamma: f64,
) -> (f64, f64) {
    assert!(!stations_xyv.is_empty());
    let l2 = (length_scale.max(1e-6)).powi(2);
    let eval_pass1 = |qx: f64, qy: f64| -> f64 {
        let mut num = 0.0;
        let mut den = 0.0;
        for &(sx, sy, sv) in stations_xyv {
            let r2 = (qx - sx).powi(2) + (qy - sy).powi(2);
            let w = E.powf(-r2 / l2);
            num += w * sv;
            den += w;
        }
        num / den.max(1e-15)
    };

    let pass1_q = eval_pass1(query_xy.0, query_xy.1);
    let g_l2 = (gamma.clamp(0.1, 1.0) * l2).max(1e-12);
    let mut corr_num = 0.0;
    let mut corr_den = 0.0;
    for &(sx, sy, sv) in stations_xyv {
        let bg_at_stn = eval_pass1(sx, sy);
        let innov = sv - bg_at_stn;
        let r2 = (query_xy.0 - sx).powi(2) + (query_xy.1 - sy).powi(2);
        let w2 = E.powf(-r2 / g_l2);
        corr_num += w2 * innov;
        corr_den += w2;
    }
    let pass2_q = pass1_q + corr_num / corr_den.max(1e-15);
    (pass1_q, pass2_q)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typhoon_climate_and_localization_heuristics_work() {
        let (_, vmax) = holland_typhoon_profile(35.0, 935.0, 1010.0, 35.0, 1.4, 5e-5);
        let (_, v_outer) = holland_typhoon_profile(200.0, 935.0, 1010.0, 35.0, 1.4, 5e-5);
        assert!(vmax > 50.0 && vmax > v_outer);

        assert!((gaspari_cohn_5th_order(0.0, 500.0) - 1.0).abs() < 1e-12);
        assert_eq!(gaspari_cohn_5th_order(1000.0, 500.0), 0.0);
        assert!(gaspari_cohn_5th_order(500.0, 500.0) > 0.15);

        let (warm, cold) = budyko_ice_albedo_hysteresis(1.0);
        assert!(warm > 285.0 && cold < 250.0);
    }
}
