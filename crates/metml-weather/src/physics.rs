//! Spherical atmospheric stencil operators & differentiable physics conservation losses.

use crate::grid::{LatLonGrid, EARTH_RADIUS_M};
use metml_core::{repro_sum_f64, AxiomError, AxiomResult};
use core::f64::consts::TAU;

/// Dry air specific gas constant `R_d` in `J / (kg * K)`.
pub const RD_DRY_AIR: f64 = 287.05;

/// Generate a synthetic Rossby-Haurwitz planetary wave field on the sphere at phase `phase_rad`.
/// Classic WMO/Williamson atmospheric dynamics benchmark (wavenumber `m = 4`).
pub fn rossby_haurwitz_wave(grid: &LatLonGrid, phase_rad: f64, wavenumber: usize) -> Vec<f64> {
    let m = wavenumber as f64;
    let mut out = Vec::with_capacity(grid.num_cells());
    for &lat in &grid.lat_rad {
        let cos_l = lat.cos();
        let sin_l = lat.sin();
        // Background zonal jet + Rossby wavenumber-m perturbation
        let bg = 0.5 * (1.0 - sin_l * sin_l);
        let wave_amp = cos_l.powi(wavenumber as i32) * (1.0 + 0.25 * sin_l);
        for &lon in &grid.lon_rad {
            let val = bg + 0.8 * wave_amp * (m * (lon - phase_rad)).cos();
            out.push(val);
        }
    }
    out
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

/// Spherical horizontal gradient `(df/dx, df/dy)` in `1/m` using periodic-longitude central differences
/// and 2nd-order non-uniform 3-point Lagrange latitude differences on Gaussian grids.
pub fn spherical_gradient(grid: &LatLonGrid, field: &[f64]) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    let n_cells = grid.num_cells();
    if field.len() != n_cells {
        return Err(AxiomError::ShapeMismatch {
            expected: vec![grid.n_lat, grid.n_lon],
            actual: vec![field.len()],
        });
    }
    ensure_finite_slice(field, "spherical_gradient field")?;
    let dlon = TAU / (grid.n_lon as f64);
    let mut df_dx = vec![0.0f64; n_cells];
    let mut df_dy = vec![0.0f64; n_cells];
    let inv_r = 1.0 / EARTH_RADIUS_M;

    for i in 0..grid.n_lat {
        let cos_lat = grid.lat_rad[i].cos().max(1e-4);
        let inv_2dx = 1.0 / (2.0 * EARTH_RADIUS_M * cos_lat * dlon);

        for j in 0..grid.n_lon {
            let j_prev = (j + grid.n_lon - 1) % grid.n_lon;
            let j_next = (j + 1) % grid.n_lon;
            let idx = i * grid.n_lon + j;
            df_dx[idx] =
                (field[i * grid.n_lon + j_next] - field[i * grid.n_lon + j_prev]) * inv_2dx;

            let df_dlat = if grid.n_lat >= 3 && i > 0 && i + 1 < grid.n_lat {
                let hm = (grid.lat_rad[i] - grid.lat_rad[i - 1]).max(1e-12);
                let hp = (grid.lat_rad[i + 1] - grid.lat_rad[i]).max(1e-12);
                let fm = field[(i - 1) * grid.n_lon + j];
                let f0 = field[idx];
                let fp = field[(i + 1) * grid.n_lon + j];
                (-hp / (hm * (hm + hp))) * fm
                    + ((hp - hm) / (hm * hp)) * f0
                    + (hm / (hp * (hm + hp))) * fp
            } else {
                let i_prev = i.saturating_sub(1);
                let i_next = (i + 1).min(grid.n_lat - 1);
                let dlat = (grid.lat_rad[i_next] - grid.lat_rad[i_prev]).max(1e-8);
                (field[i_next * grid.n_lon + j] - field[i_prev * grid.n_lon + j]) / dlat
            };
            df_dy[idx] = df_dlat * inv_r;
        }
    }
    ensure_finite_slice(&df_dx, "spherical_gradient df_dx")?;
    ensure_finite_slice(&df_dy, "spherical_gradient df_dy")?;
    Ok((df_dx, df_dy))
}

/// Spherical horizontal divergence `(1/(R cos phi)) * (du/dlon + d(v cos phi)/dlat)`
/// using 2nd-order non-uniform 3-point Lagrange latitude differences on Gaussian grids.
pub fn spherical_divergence(grid: &LatLonGrid, u: &[f64], v: &[f64]) -> AxiomResult<Vec<f64>> {
    let n_cells = grid.num_cells();
    if u.len() != n_cells || v.len() != n_cells {
        return Err(AxiomError::ShapeMismatch {
            expected: vec![grid.n_lat, grid.n_lon],
            actual: vec![u.len()],
        });
    }
    ensure_finite_slice(u, "spherical_divergence u")?;
    ensure_finite_slice(v, "spherical_divergence v")?;
    let dlon = TAU / (grid.n_lon as f64);
    let mut div = vec![0.0f64; n_cells];
    for i in 0..grid.n_lat {
        let cos_lat = grid.lat_rad[i].cos().max(1e-4);
        for j in 0..grid.n_lon {
            let j_prev = (j + grid.n_lon - 1) % grid.n_lon;
            let j_next = (j + 1) % grid.n_lon;
            let du_dlon = (u[i * grid.n_lon + j_next] - u[i * grid.n_lon + j_prev]) / (2.0 * dlon);

            let dvcos_dlat = if grid.n_lat >= 3 && i > 0 && i + 1 < grid.n_lat {
                let hm = (grid.lat_rad[i] - grid.lat_rad[i - 1]).max(1e-12);
                let hp = (grid.lat_rad[i + 1] - grid.lat_rad[i]).max(1e-12);
                let fm = v[(i - 1) * grid.n_lon + j] * grid.lat_rad[i - 1].cos();
                let f0 = v[i * grid.n_lon + j] * grid.lat_rad[i].cos();
                let fp = v[(i + 1) * grid.n_lon + j] * grid.lat_rad[i + 1].cos();
                (-hp / (hm * (hm + hp))) * fm
                    + ((hp - hm) / (hm * hp)) * f0
                    + (hm / (hp * (hm + hp))) * fp
            } else {
                let i_prev = i.saturating_sub(1);
                let i_next = (i + 1).min(grid.n_lat - 1);
                let dlat = (grid.lat_rad[i_next] - grid.lat_rad[i_prev]).max(1e-8);
                (v[i_next * grid.n_lon + j] * grid.lat_rad[i_next].cos()
                    - v[i_prev * grid.n_lon + j] * grid.lat_rad[i_prev].cos())
                    / dlat
            };
            div[i * grid.n_lon + j] = (du_dlon + dvcos_dlat) / (EARTH_RADIUS_M * cos_lat);
        }
    }
    ensure_finite_slice(&div, "spherical_divergence output")?;
    Ok(div)
}

/// Hydrostatic balance residual MSE over vertical pressure levels:
/// `r_k = (Phi_{k+1} - Phi_k) / ln(p_{k+1} / p_k) + R_d * 0.5 * (Tv_{k+1} + Tv_k)`.
pub fn hydrostatic_balance_residual(
    geopotential: &[f64],
    virtual_temp_k: &[f64],
    pressure_pa: &[f64],
) -> AxiomResult<f64> {
    let n = geopotential.len();
    if n < 2 || virtual_temp_k.len() != n || pressure_pa.len() != n {
        return Err(AxiomError::InvalidArgument(
            "hydrostatic profile arrays must have equal length >= 2".to_string(),
        ));
    }
    ensure_finite_slice(geopotential, "hydrostatic_balance_residual geopotential")?;
    ensure_finite_slice(virtual_temp_k, "hydrostatic_balance_residual virtual_temp_k")?;
    ensure_finite_slice(pressure_pa, "hydrostatic_balance_residual pressure_pa")?;
    if pressure_pa.iter().any(|&p| p <= 0.0) || virtual_temp_k.iter().any(|&tv| tv <= 0.0) {
        return Err(AxiomError::InvalidArgument(
            "hydrostatic_balance_residual requires strictly positive pressure_pa and virtual_temp_k"
                .to_string(),
        ));
    }
    if pressure_pa[1] == pressure_pa[0] {
        return Err(AxiomError::InvalidArgument(
            "hydrostatic_balance_residual rejects duplicate pressure levels".to_string(),
        ));
    }
    let decreasing = pressure_pa[1] < pressure_pa[0];
    let mut sq_terms = Vec::with_capacity(n - 1);
    for k in 0..(n - 1) {
        let monotone = if decreasing {
            pressure_pa[k + 1] < pressure_pa[k]
        } else {
            pressure_pa[k + 1] > pressure_pa[k]
        };
        if !monotone {
            return Err(AxiomError::InvalidArgument(
                "hydrostatic_balance_residual requires strictly monotone distinct pressure levels"
                    .to_string(),
            ));
        }
        let d_phi = geopotential[k + 1] - geopotential[k];
        let d_lnp = (pressure_pa[k + 1] / pressure_pa[k]).ln();
        if !d_lnp.is_finite() || d_lnp == 0.0 {
            return Err(AxiomError::InvalidArgument(
                "hydrostatic_balance_residual degenerate log-pressure step".to_string(),
            ));
        }
        let tv_mid = 0.5 * virtual_temp_k[k] + 0.5 * virtual_temp_k[k + 1];
        let res = d_phi / d_lnp + RD_DRY_AIR * tv_mid;
        let sq = res * res;
        if !sq.is_finite() {
            return Err(AxiomError::NonFiniteDetected {
                index: k,
                detail: "hydrostatic_balance_residual sq_term".to_string(),
            });
        }
        sq_terms.push(sq);
    }
    let mse = repro_sum_f64(&sq_terms) / ((n - 1) as f64);
    if !mse.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "hydrostatic_balance_residual mse".to_string(),
        });
    }
    Ok(mse)
}

/// Breakdown of combined data + physics conservation loss.
#[derive(Debug, Clone, Copy)]
pub struct PhysicsLossReport {
    pub total_loss: f64,
    pub area_mse: f64,
    pub mass_drift_abs: f64,
    pub mass_penalty: f64,
}

/// Differentiable Area-Weighted MSE + 0-ULP Global Mass Conservation Penalty.
///
/// `L = sum_k w_k (pred_k - target_k)^2 + lambda_mass * (sum_k w_k (pred_k - init_k))^2`
/// Returns `(PhysicsLossReport, dL/dpred)` for exact gradient backpropagation!
pub fn mass_conserving_mse_loss_and_grad(
    grid: &LatLonGrid,
    pred: &[f64],
    target: &[f64],
    initial_state: &[f64],
    lambda_mass: f64,
) -> AxiomResult<(PhysicsLossReport, Vec<f64>)> {
    let n = grid.num_cells();
    if pred.len() != n
        || target.len() != n
        || initial_state.len() != n
        || grid.cell_weights.len() != n
    {
        return Err(AxiomError::ShapeMismatch {
            expected: vec![grid.n_lat, grid.n_lon],
            actual: vec![pred.len()],
        });
    }
    if !lambda_mass.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "mass_conserving_mse_loss_and_grad lambda_mass".to_string(),
        });
    }
    if lambda_mass < 0.0 {
        return Err(AxiomError::InvalidArgument(
            "mass_conserving_mse_loss_and_grad requires lambda_mass >= 0".to_string(),
        ));
    }
    ensure_finite_slice(pred, "mass_conserving_mse_loss_and_grad pred")?;
    ensure_finite_slice(target, "mass_conserving_mse_loss_and_grad target")?;
    ensure_finite_slice(initial_state, "mass_conserving_mse_loss_and_grad initial_state")?;

    let mut mse_terms = Vec::with_capacity(n);
    let mut mass_terms = Vec::with_capacity(n);
    for i in 0..n {
        let w = grid.cell_weights[i];
        let err = pred[i] - target[i];
        mse_terms.push(w * err * err);
        mass_terms.push(w * (pred[i] - initial_state[i]));
    }
    ensure_finite_slice(&mse_terms, "mass_conserving_mse_loss_and_grad mse_terms")?;
    ensure_finite_slice(&mass_terms, "mass_conserving_mse_loss_and_grad mass_terms")?;
    let area_mse = repro_sum_f64(&mse_terms);
    let mass_drift = repro_sum_f64(&mass_terms);
    let mass_penalty = lambda_mass * mass_drift * mass_drift;
    let total_loss = area_mse + mass_penalty;
    if !area_mse.is_finite()
        || !mass_drift.is_finite()
        || !mass_penalty.is_finite()
        || !total_loss.is_finite()
    {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "mass_conserving_mse_loss_and_grad loss".to_string(),
        });
    }

    let mut grad = Vec::with_capacity(n);
    for i in 0..n {
        let w = grid.cell_weights[i];
        let g = 2.0 * w * (pred[i] - target[i]) + 2.0 * lambda_mass * mass_drift * w;
        grad.push(g);
    }
    ensure_finite_slice(&grad, "mass_conserving_mse_loss_and_grad grad")?;

    Ok((
        PhysicsLossReport {
            total_loss,
            area_mse,
            mass_drift_abs: mass_drift.abs(),
            mass_penalty,
        },
        grad,
    ))
}

/// WMO/ECMWF probabilistic ensemble forecast skill telemetry.
#[derive(Debug, Clone, Copy)]
pub struct EnsembleSkillReport {
    /// 0-ULP Area-Weighted Continuous Ranked Probability Score (lower is better; reduces to MAE for `M = 1`).
    pub crps: f64,
    /// Area-weighted RMSE of the ensemble mean against truth.
    pub ensemble_mean_rmse: f64,
    /// Area-weighted square-root of mean unbiased ensemble variance (`sqrt(mean(s_i^2))`).
    pub ensemble_spread: f64,
    /// Well-calibrated ensemble has `spread_skill_ratio` near `1.0`.
    pub spread_skill_ratio: f64,
}

/// Compute 0-ULP Area-Weighted Ensemble CRPS, Ensemble-Mean RMSE, and Spread-Skill Ratio.
///
/// For `M` ensemble members `x^{(0)}, ..., x^{(M-1)}` sorted as `x_{(0)} <= ... <= x_{(M-1)}` at cell `i`:
/// `CRPS_i = (1/M) * sum_m |x_{(m)} - y_i| - (1/M^2) * sum_{m=0}^{M-1} (2*m + 1 - M) * x_{(m)}`.
pub fn area_weighted_ensemble_crps_repro(
    grid: &LatLonGrid,
    members: &[&[f64]],
    truth: &[f64],
) -> AxiomResult<EnsembleSkillReport> {
    let m_count = members.len();
    if m_count == 0 {
        return Err(AxiomError::InvalidArgument(
            "ensemble verification requires at least 1 member".to_string(),
        ));
    }
    let n = grid.num_cells();
    if truth.len() != n || grid.cell_weights.len() != n || members.iter().any(|m| m.len() != n) {
        return Err(AxiomError::ShapeMismatch {
            expected: vec![m_count, grid.n_lat, grid.n_lon],
            actual: vec![m_count, truth.len()],
        });
    }
    ensure_finite_slice(truth, "area_weighted_ensemble_crps_repro truth")?;
    for member in members {
        ensure_finite_slice(member, "area_weighted_ensemble_crps_repro member")?;
    }

    let inv_m = 1.0 / (m_count as f64);
    let inv_m2 = inv_m * inv_m;
    let mut crps_terms = Vec::with_capacity(n);
    let mut mse_terms = Vec::with_capacity(n);
    let mut var_terms = Vec::with_capacity(n);
    let mut vals = vec![0.0f64; m_count];

    for i in 0..n {
        let w = grid.cell_weights[i];
        let y = truth[i];
        let mut sum_x = 0.0;
        let mut sum_abs_err = 0.0;
        for (m, member) in members.iter().enumerate() {
            let xm = member[i];
            vals[m] = xm;
            sum_x += xm;
            sum_abs_err += (xm - y).abs();
        }
        vals.sort_by(|a, b| a.total_cmp(b));
        let mut gini_half = 0.0;
        for (rank, &x_sorted) in vals.iter().enumerate() {
            let coeff = 2.0 * (rank as f64) + 1.0 - (m_count as f64);
            gini_half += coeff * x_sorted;
        }
        let crps_i = (sum_abs_err * inv_m - gini_half * inv_m2).max(0.0);
        crps_terms.push(w * crps_i);

        let mean_x = sum_x * inv_m;
        let mean_err = mean_x - y;
        mse_terms.push(w * mean_err * mean_err);

        if m_count > 1 {
            let mut sq_dev = 0.0;
            for &xm in &vals {
                let d = xm - mean_x;
                sq_dev += d * d;
            }
            var_terms.push(w * (sq_dev / ((m_count - 1) as f64)));
        }
    }

    ensure_finite_slice(&crps_terms, "area_weighted_ensemble_crps_repro crps_terms")?;
    ensure_finite_slice(&mse_terms, "area_weighted_ensemble_crps_repro mse_terms")?;
    ensure_finite_slice(&var_terms, "area_weighted_ensemble_crps_repro var_terms")?;

    let crps = repro_sum_f64(&crps_terms).max(0.0);
    let ensemble_mean_rmse = repro_sum_f64(&mse_terms).max(0.0).sqrt();
    let ensemble_spread = if m_count > 1 {
        repro_sum_f64(&var_terms).max(0.0).sqrt()
    } else {
        0.0
    };
    let spread_skill_ratio = if ensemble_mean_rmse > 1e-15 {
        ensemble_spread / ensemble_mean_rmse
    } else {
        0.0
    };
    if !crps.is_finite()
        || !ensemble_mean_rmse.is_finite()
        || !ensemble_spread.is_finite()
        || !spread_skill_ratio.is_finite()
    {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "area_weighted_ensemble_crps_repro metrics".to_string(),
        });
    }

    Ok(EnsembleSkillReport {
        crps,
        ensemble_mean_rmse,
        ensemble_spread,
        spread_skill_ratio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hydrostatic_residual_vanishes_for_isothermal_atmosphere() {
        let t0 = 260.0f64;
        let p: [f64; 4] = [100_000.0, 85_000.0, 50_000.0, 20_000.0];
        let tv = [t0; 4];
        // Exact isothermal hydrostatic relation: Phi(p) = -R_d * T0 * ln(p / p0)
        let phi: Vec<f64> = p.iter().map(|&pk| -RD_DRY_AIR * t0 * (pk / p[0]).ln()).collect();
        let res = hydrostatic_balance_residual(&phi, &tv, &p).unwrap();
        assert!(res < 1e-18, "hydrostatic res={res}");
    }

    #[test]
    fn mass_conservation_grad_matches_finite_difference() {
        let grid = LatLonGrid::gaussian(6, 12);
        let init = rossby_haurwitz_wave(&grid, 0.0, 2);
        let target = rossby_haurwitz_wave(&grid, 0.3, 2);
        let mut pred = init.clone();
        pred[5] += 0.25;
        let (_, grad) = mass_conserving_mse_loss_and_grad(&grid, &pred, &target, &init, 5.0).unwrap();

        let h = 1e-6;
        let mut p_plus = pred.clone();
        p_plus[5] += h;
        let mut p_minus = pred.clone();
        p_minus[5] -= h;
        let lp = mass_conserving_mse_loss_and_grad(&grid, &p_plus, &target, &init, 5.0)
            .unwrap()
            .0
            .total_loss;
        let lm = mass_conserving_mse_loss_and_grad(&grid, &p_minus, &target, &init, 5.0)
            .unwrap()
            .0
            .total_loss;
        let fd = (lp - lm) / (2.0 * h);
        assert!((grad[5] - fd).abs() < 1e-7, "ana={} fd={}", grad[5], fd);
    }

    #[test]
    fn ensemble_crps_reduces_to_mae_for_single_member_and_improves_with_ensemble() {
        let grid = LatLonGrid::gaussian(8, 16);
        let truth = rossby_haurwitz_wave(&grid, 0.2, 4);
        let m1: Vec<f64> = truth.iter().map(|&v| v + 0.1).collect();
        let m2: Vec<f64> = truth.iter().map(|&v| v - 0.1).collect();

        let single = area_weighted_ensemble_crps_repro(&grid, &[&m1], &truth).unwrap();
        assert!((single.crps - 0.1).abs() < 1e-12);

        let ens = area_weighted_ensemble_crps_repro(&grid, &[&m1, &m2], &truth).unwrap();
        assert!(ens.crps < single.crps, "2-member bracketed CRPS {} < {}", ens.crps, single.crps);
        assert!(ens.ensemble_mean_rmse < 1e-14);
    }
}
