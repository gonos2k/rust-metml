//! Meteorological data assimilation (OI, scalar/ensemble Kalman filter, Huber QC) and
//! categorical/probabilistic forecast verification (Brier Score, POD/FAR/CSI/ETS) (`#![forbid(unsafe_code)]`).

use metml_core::{repro_sum_f64, AxiomError, AxiomResult};

/// Probabilistic Brier Score `BS = (1/N) sum_i (p_i - o_i)^2` and Brier Skill Score `BSS = 1 - BS / BS_ref`.
pub fn brier_and_skill_score_repro(
    forecast_probs: &[f64],
    observed_binary: &[bool],
) -> AxiomResult<(f64, f64)> {
    let n = forecast_probs.len();
    if n == 0 || observed_binary.len() != n {
        return Err(AxiomError::InvalidArgument(
            "forecast_probs and observed_binary must have equal non-zero length".to_string(),
        ));
    }
    let obs_f: Vec<f64> = observed_binary.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let climo = repro_sum_f64(&obs_f) / (n as f64);
    let bs_terms: Vec<f64> = forecast_probs
        .iter()
        .zip(obs_f.iter())
        .map(|(&p, &o)| (p - o) * (p - o))
        .collect();
    let ref_terms: Vec<f64> = obs_f.iter().map(|&o| (climo - o) * (climo - o)).collect();
    let bs = repro_sum_f64(&bs_terms) / (n as f64);
    let bs_ref = repro_sum_f64(&ref_terms) / (n as f64);
    let bss = if bs_ref > 1e-15 { 1.0 - bs / bs_ref } else { 0.0 };
    Ok((bs, bss))
}

/// Heavy-rain / severe-weather 2x2 contingency verification metrics `(POD, FAR, CSI, ETS)`.
#[derive(Debug, Clone, Copy)]
pub struct ContingencyScores {
    pub pod: f64,
    pub far: f64,
    pub csi: f64,
    pub ets: f64,
}

/// Compute `(POD, FAR, CSI/ThreatScore, EquitableThreatScore)` from `(hits, false_alarms, misses, correct_negatives)`.
pub fn contingency_verification(
    hits: usize,
    false_alarms: usize,
    misses: usize,
    correct_negatives: usize,
) -> AxiomResult<ContingencyScores> {
    let total = (hits + false_alarms + misses + correct_negatives) as f64;
    if total == 0.0 {
        return Err(AxiomError::InvalidArgument("empty contingency table".to_string()));
    }
    let (h, f, m) = (hits as f64, false_alarms as f64, misses as f64);
    let pod = if h + m > 0.0 { h / (h + m) } else { 0.0 };
    let far = if h + f > 0.0 { f / (h + f) } else { 0.0 };
    let csi = if h + f + m > 0.0 { h / (h + f + m) } else { 0.0 };
    let hits_random = ((h + f) * (h + m)) / total;
    let denom_ets = h + f + m - hits_random;
    let ets = if denom_ets > 1e-12 {
        (h - hits_random) / denom_ets
    } else {
        0.0
    };
    Ok(ContingencyScores { pod, far, csi, ets })
}

/// 1D Gaussian-covariance Optimal Interpolation (OI) assimilating point observations `(obs_pos, obs_val)`
/// with observation error variance `sigma_o^2` into background grid `(grid_pos, xb)` with background variance
/// `sigma_b^2` and correlation length scale `length_scale`.
pub fn optimal_interpolation_1d(
    grid_pos: &[f64],
    xb: &[f64],
    obs_pos: &[f64],
    obs_val: &[f64],
    sigma_b_sq: f64,
    sigma_o_sq: f64,
    length_scale: f64,
) -> AxiomResult<Vec<f64>> {
    let n_grid = grid_pos.len();
    let n_obs = obs_pos.len();
    if xb.len() != n_grid || obs_val.len() != n_obs || n_obs == 0 || length_scale <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "invalid dimensions or length_scale for Optimal Interpolation".to_string(),
        ));
    }
    // Build (H B H^T + R) [n_obs x n_obs] and solve via Gaussian elimination with partial pivoting
    let mut a = vec![0.0f64; n_obs * n_obs];
    let mut d = vec![0.0f64; n_obs];
    for p in 0..n_obs {
        // Nearest/linear background interpolation H(x_b) at obs_pos[p]
        let h_xb = interp_1d(grid_pos, xb, obs_pos[p]);
        d[p] = obs_val[p] - h_xb;
        for q in 0..n_obs {
            let dist = (obs_pos[p] - obs_pos[q]) / length_scale;
            a[p * n_obs + q] = sigma_b_sq * (-0.5 * dist * dist).exp();
            if p == q {
                a[p * n_obs + q] += sigma_o_sq;
            }
        }
    }
    let weights = solve_dense_linear(&mut a, &mut d, n_obs)?;

    let mut xa = xb.to_vec();
    for i in 0..n_grid {
        let mut inc = 0.0;
        for p in 0..n_obs {
            let dist = (grid_pos[i] - obs_pos[p]) / length_scale;
            let cov = sigma_b_sq * (-0.5 * dist * dist).exp();
            inc += cov * weights[p];
        }
        xa[i] += inc;
    }
    Ok(xa)
}

fn interp_1d(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[xs.len() - 1] {
        return ys[ys.len() - 1];
    }
    for i in 0..(xs.len() - 1) {
        if x >= xs[i] && x <= xs[i + 1] {
            let t = (x - xs[i]) / (xs[i + 1] - xs[i]).max(1e-12);
            return (1.0 - t) * ys[i] + t * ys[i + 1];
        }
    }
    ys[ys.len() - 1]
}

fn solve_dense_linear(a: &mut [f64], b: &mut [f64], n: usize) -> AxiomResult<Vec<f64>> {
    for k in 0..n {
        let mut piv = k;
        let mut best = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-14 {
            return Err(AxiomError::InvalidArgument(
                "singular covariance matrix in OI solve".to_string(),
            ));
        }
        if piv != k {
            for c in k..n {
                a.swap(k * n + c, piv * n + c);
            }
            b.swap(k, piv);
        }
        let diag = a[k * n + k];
        for r in (k + 1)..n {
            let factor = a[r * n + k] / diag;
            for c in k..n {
                a[r * n + c] -= factor * a[k * n + c];
            }
            b[r] -= factor * b[k];
        }
    }
    let mut x = vec![0.0f64; n];
    for k in (0..n).rev() {
        let mut s = b[k];
        for c in (k + 1)..n {
            s -= a[k * n + c] * x[c];
        }
        x[k] = s / a[k * n + k];
    }
    Ok(x)
}

/// Scalar sequential Kalman Filter update step `(x_a, p_a)` given forecast `(x_f, p_f)`,
/// linear dynamics `x_f = alpha * x_prev` with model noise `q_var`, and observation `(y_obs, r_var)`.
pub fn kalman_filter_1d_cycle(
    mut x_est: f64,
    mut p_var: f64,
    alpha: f64,
    q_var: f64,
    r_var: f64,
    observations: &[f64],
) -> Vec<(f64, f64)> {
    let mut trace = Vec::with_capacity(observations.len());
    for &y in observations {
        // Forecast step
        let xf = alpha * x_est;
        let pf = alpha * alpha * p_var + q_var;
        // Analysis step
        let k_gain = pf / (pf + r_var);
        x_est = xf + k_gain * (y - xf);
        p_var = (1.0 - k_gain) * pf;
        trace.push((x_est, p_var));
    }
    trace
}

/// Ensemble Kalman Filter (EnKF) analysis update for an `M`-member scalar/column ensemble `ens_f`
/// with multiplicative covariance inflation `inflation >= 1.0` and perturbed observations `y_pert`.
///
/// Enforces exact zero sample mean on `obs_perturbations` (Burgers et al. 1998 / Whitaker & Hamill 2002)
/// so finite-ensemble sampling noise never biases the posterior analysis ensemble mean.
pub fn enkf_scalar_update(
    ens_forecast: &[f64],
    obs_y: f64,
    obs_perturbations: &[f64],
    obs_error_var_r: f64,
    inflation: f64,
) -> AxiomResult<Vec<f64>> {
    let m = ens_forecast.len();
    if m < 2
        || obs_perturbations.len() != m
        || !obs_error_var_r.is_finite()
        || obs_error_var_r <= 0.0
        || !inflation.is_finite()
        || inflation <= 0.0
    {
        return Err(AxiomError::InvalidArgument(
            "EnKF requires >= 2 ensemble members, positive finite R, and matching obs perturbations"
                .to_string(),
        ));
    }
    let mean_f = repro_sum_f64(ens_forecast) / (m as f64);
    let mean_eps = repro_sum_f64(obs_perturbations) / (m as f64);
    let inflated: Vec<f64> = ens_forecast
        .iter()
        .map(|&x| mean_f + inflation * (x - mean_f))
        .collect();
    let var_terms: Vec<f64> = inflated.iter().map(|&x| (x - mean_f).powi(2)).collect();
    let var_f = repro_sum_f64(&var_terms) / ((m - 1) as f64);
    let k_gain = var_f / (var_f + obs_error_var_r);
    Ok(inflated
        .iter()
        .zip(obs_perturbations.iter())
        .map(|(&xf, &eps)| xf + k_gain * ((obs_y + (eps - mean_eps)) - xf))
        .collect())
}

/// Background-innovation Gross-Error & Variational Huber Quality Control (QC):
/// Rejects observations with `|y - xb| > gross_sigma * sqrt(sigma_b^2 + sigma_o^2)`, and downweights
/// moderate outliers via Huber weight `w = min(1, huber_c / |norm_innov|)`.
pub fn quality_control_huber(
    obs_y: &[f64],
    bg_hx: &[f64],
    sigma_b: f64,
    sigma_o: f64,
    gross_sigma_cutoff: f64,
    huber_c: f64,
) -> Vec<(bool, f64)> {
    let denom = (sigma_b * sigma_b + sigma_o * sigma_o).sqrt().max(1e-12);
    obs_y
        .iter()
        .zip(bg_hx.iter())
        .map(|(&y, &xb)| {
            let z = (y - xb).abs() / denom;
            if z > gross_sigma_cutoff {
                (false, 0.0)
            } else if z <= huber_c {
                (true, 1.0)
            } else {
                (true, huber_c / z)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enkf_zero_centers_obs_perturbations_for_unbiased_posterior_mean() {
        let ens_f = [289.0, 290.0, 291.0, 292.0]; // mean_f = 290.5, var_f = 5/3
        let biased_perts = [4.7, 5.1, 4.9, 5.3]; // non-zero mean +5.0!
        let obs_y = 293.0;
        let r_var = 1.0;
        let ens_a = enkf_scalar_update(&ens_f, obs_y, &biased_perts, r_var, 1.0).unwrap();
        let mean_a = repro_sum_f64(&ens_a) / 4.0;
        let var_f = 5.0 / 3.0;
        let k_gain = var_f / (var_f + r_var);
        let exact_kf_mean = 290.5 + k_gain * (obs_y - 290.5);
        assert!(
            (mean_a - exact_kf_mean).abs() < 1e-12,
            "EnKF mean {mean_a} != exact KF posterior mean {exact_kf_mean}"
        );
    }
}

