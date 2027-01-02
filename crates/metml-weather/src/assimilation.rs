//! Meteorological data assimilation (OI, scalar/ensemble Kalman filter, Huber QC) and
//! categorical/probabilistic forecast verification (Brier Score, POD/FAR/CSI/ETS) (`#![forbid(unsafe_code)]`).

use metml_core::{repro_sum_f64, AxiomError, AxiomResult};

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
    ensure_finite_slice(forecast_probs, "brier_and_skill_score_repro forecast_probs")?;
    if forecast_probs.iter().any(|&p| !(0.0..=1.0).contains(&p)) {
        return Err(AxiomError::InvalidArgument(
            "brier_and_skill_score_repro forecast_probs must lie in [0, 1]".to_string(),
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
    ensure_finite_scalar(bs, 0, "brier_and_skill_score_repro bs")?;
    ensure_finite_scalar(bss, 1, "brier_and_skill_score_repro bss")?;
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
    let total_u128 = (hits as u128)
        + (false_alarms as u128)
        + (misses as u128)
        + (correct_negatives as u128);
    if total_u128 == 0 {
        return Err(AxiomError::InvalidArgument("empty contingency table".to_string()));
    }
    let total = total_u128 as f64;
    let h = hits as f64;
    let f = false_alarms as f64;
    let hm = ((hits as u128) + (misses as u128)) as f64;
    let hf = ((hits as u128) + (false_alarms as u128)) as f64;
    let hfm = ((hits as u128) + (false_alarms as u128) + (misses as u128)) as f64;
    let pod = if hm > 0.0 { (h / hm).clamp(0.0, 1.0) } else { 0.0 };
    let far = if hf > 0.0 { (f / hf).clamp(0.0, 1.0) } else { 0.0 };
    let csi = if hfm > 0.0 { (h / hfm).clamp(0.0, 1.0) } else { 0.0 };
    let hits_random = (hf * hm) / total;
    let denom_ets = hfm - hits_random;
    let ets = if denom_ets > 1e-12 {
        (h - hits_random) / denom_ets
    } else {
        0.0
    };
    ensure_finite_scalar(pod, 0, "contingency_verification pod")?;
    ensure_finite_scalar(far, 1, "contingency_verification far")?;
    ensure_finite_scalar(csi, 2, "contingency_verification csi")?;
    ensure_finite_scalar(ets, 3, "contingency_verification ets")?;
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
    if n_grid == 0
        || xb.len() != n_grid
        || n_obs == 0
        || obs_val.len() != n_obs
    {
        return Err(AxiomError::InvalidArgument(
            "optimal_interpolation_1d requires non-empty matching grid and observation slices"
                .to_string(),
        ));
    }
    ensure_finite_slice(grid_pos, "optimal_interpolation_1d grid_pos")?;
    ensure_finite_slice(xb, "optimal_interpolation_1d xb")?;
    ensure_finite_slice(obs_pos, "optimal_interpolation_1d obs_pos")?;
    ensure_finite_slice(obs_val, "optimal_interpolation_1d obs_val")?;
    ensure_finite_scalar(sigma_b_sq, 0, "optimal_interpolation_1d sigma_b_sq")?;
    ensure_finite_scalar(sigma_o_sq, 1, "optimal_interpolation_1d sigma_o_sq")?;
    ensure_finite_scalar(length_scale, 2, "optimal_interpolation_1d length_scale")?;

    if length_scale <= 0.0 || sigma_b_sq < 0.0 || sigma_o_sq < 0.0 || (sigma_b_sq + sigma_o_sq) <= 0.0
    {
        return Err(AxiomError::InvalidArgument(
            "invalid variances or length_scale for Optimal Interpolation".to_string(),
        ));
    }
    let nn = n_obs
        .checked_mul(n_obs)
        .filter(|&len| len <= (isize::MAX as usize) / core::mem::size_of::<f64>())
        .ok_or_else(|| {
            AxiomError::InvalidArgument("optimal_interpolation_1d n_obs^2 overflow".to_string())
        })?;

    if sigma_b_sq == 0.0 {
        return Ok(xb.to_vec());
    }

    // Build (H B H^T + R) [n_obs x n_obs] and solve via Gaussian elimination with partial pivoting
    let mut a = vec![0.0f64; nn];
    let mut d = vec![0.0f64; n_obs];
    for p in 0..n_obs {
        // Nearest/linear background interpolation H(x_b) at obs_pos[p]
        let h_xb = interp_1d(grid_pos, xb, obs_pos[p]);
        ensure_finite_scalar(h_xb, p, "optimal_interpolation_1d h_xb")?;
        d[p] = obs_val[p] - h_xb;
        ensure_finite_scalar(d[p], p, "optimal_interpolation_1d innovation")?;
        for q in 0..n_obs {
            let dist = (obs_pos[p] - obs_pos[q]) / length_scale;
            let mut a_pq = sigma_b_sq * (-0.5 * dist * dist).exp();
            if p == q {
                a_pq += sigma_o_sq;
            }
            ensure_finite_scalar(a_pq, p * n_obs + q, "optimal_interpolation_1d cov")?;
            a[p * n_obs + q] = a_pq;
        }
    }
    let weights = solve_dense_linear(&mut a, &mut d, n_obs)?;
    ensure_finite_slice(&weights, "optimal_interpolation_1d weights")?;

    let mut xa = xb.to_vec();
    for i in 0..n_grid {
        let mut inc = 0.0;
        for p in 0..n_obs {
            let dist = (grid_pos[i] - obs_pos[p]) / length_scale;
            let cov = sigma_b_sq * (-0.5 * dist * dist).exp();
            inc += cov * weights[p];
        }
        xa[i] += inc;
        ensure_finite_scalar(xa[i], i, "optimal_interpolation_1d xa")?;
    }
    Ok(xa)
}

fn interp_1d(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    debug_assert!(!xs.is_empty() && xs.len() == ys.len());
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
        if !best.is_finite() || best < 1e-14 {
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
    if m < 2 || obs_perturbations.len() != m {
        return Err(AxiomError::InvalidArgument(
            "EnKF requires >= 2 ensemble members and matching obs perturbations".to_string(),
        ));
    }
    ensure_finite_slice(ens_forecast, "enkf_scalar_update ens_forecast")?;
    ensure_finite_slice(obs_perturbations, "enkf_scalar_update obs_perturbations")?;
    ensure_finite_scalar(obs_y, 0, "enkf_scalar_update obs_y")?;
    ensure_finite_scalar(obs_error_var_r, 1, "enkf_scalar_update obs_error_var_r")?;
    ensure_finite_scalar(inflation, 2, "enkf_scalar_update inflation")?;
    if obs_error_var_r <= 0.0 || inflation <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "EnKF requires positive obs_error_var_r and inflation".to_string(),
        ));
    }

    let mean_f = repro_sum_f64(ens_forecast) / (m as f64);
    let mean_eps = repro_sum_f64(obs_perturbations) / (m as f64);
    ensure_finite_scalar(mean_f, 0, "enkf_scalar_update mean_f")?;
    ensure_finite_scalar(mean_eps, 1, "enkf_scalar_update mean_eps")?;

    let inflated: Vec<f64> = ens_forecast
        .iter()
        .map(|&x| mean_f + inflation * (x - mean_f))
        .collect();
    ensure_finite_slice(&inflated, "enkf_scalar_update inflated")?;

    let var_terms: Vec<f64> = inflated.iter().map(|&x| (x - mean_f).powi(2)).collect();
    ensure_finite_slice(&var_terms, "enkf_scalar_update var_terms")?;
    let var_f = repro_sum_f64(&var_terms) / ((m - 1) as f64);
    ensure_finite_scalar(var_f, 0, "enkf_scalar_update var_f")?;
    let denom = var_f + obs_error_var_r;
    ensure_finite_scalar(denom, 1, "enkf_scalar_update denom")?;
    let k_gain = var_f / denom;
    ensure_finite_scalar(k_gain, 2, "enkf_scalar_update k_gain")?;

    let out: Vec<f64> = inflated
        .iter()
        .zip(obs_perturbations.iter())
        .map(|(&xf, &eps)| xf + k_gain * ((obs_y + (eps - mean_eps)) - xf))
        .collect();
    ensure_finite_slice(&out, "enkf_scalar_update out")?;
    Ok(out)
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
    let denom = sigma_b.hypot(sigma_o).max(1e-12);
    obs_y
        .iter()
        .zip(bg_hx.iter())
        .map(|(&y, &xb)| {
            let z = (y - xb).abs() / denom;
            if !z.is_finite() || z > gross_sigma_cutoff {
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

    #[test]
    fn adversarial_assimilation_empty_grid_overflow_and_nan_guards() {
        // [III-C04] optimal_interpolation_1d empty grid_pos must return Err, never panic in interp_1d
        assert!(optimal_interpolation_1d(&[], &[], &[0.5], &[1.0], 1.0, 0.1, 1.0).is_err());
        assert!(
            optimal_interpolation_1d(&[0.0, 1.0], &[f64::NAN, 1.0], &[0.5], &[1.0], 1.0, 0.1, 1.0)
                .is_err()
        );
        assert!(
            optimal_interpolation_1d(&[0.0, 1.0], &[0.0, 1.0], &[0.5], &[1.0], -1.0, 0.1, 1.0)
                .is_err()
        );

        // [III-C04] contingency_verification sums counts in u128 without usize addition overflow
        let c = contingency_verification(usize::MAX, usize::MAX, usize::MAX, usize::MAX).unwrap();
        assert!((c.pod - 0.5).abs() < 1e-12);
        assert!((c.far - 0.5).abs() < 1e-12);
        assert!((c.csi - (1.0 / 3.0)).abs() < 1e-12);
        assert!(c.ets.abs() < 1e-12);

        // [III-H08] Brier & EnKF finiteness and probability domain checks
        assert!(brier_and_skill_score_repro(&[f64::NAN], &[true]).is_err());
        assert!(brier_and_skill_score_repro(&[1.2], &[true]).is_err());
        assert!(brier_and_skill_score_repro(&[-0.1], &[false]).is_err());

        assert!(enkf_scalar_update(&[290.0, f64::NAN], 291.0, &[0.1, -0.1], 1.0, 1.0).is_err());
        assert!(enkf_scalar_update(&[290.0, 291.0], f64::NAN, &[0.1, -0.1], 1.0, 1.0).is_err());
        assert!(enkf_scalar_update(&[290.0, 291.0], 291.0, &[0.1, f64::INFINITY], 1.0, 1.0).is_err());
    }
}

