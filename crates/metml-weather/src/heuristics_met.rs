//! Operational Meteorological Heuristics & Hybrid AI-NWP Decision Systems (`metml-weather::heuristics_met`):
//! - Multi-criteria Tropical Cyclone Center Tracker (`detect_typhoon_centers_heuristic`)
//! - Synoptic Frontogenesis / Cold-Front Thermal-Gradient Locator (`detect_cold_front_zones_heuristic`)
//! - TREC Radar Echo Cross-Correlation Optical-Flow Nowcaster (`trec_optical_flow_nowcast_heuristic`)
//! - Delle Monache Analog Ensemble (`analog_ensemble_heuristic`) & Dynamic Skill-Weighted MOS (`skill_weighted_superensemble_heuristic`)
//! - A* Typhoon Weather-Routing (`weather_routing_astar_typhoon`) & Empirical Quantile Mapping (`quantile_mapping_bias_correction`).

use crate::grid::LatLonGrid;
use crate::physics::spherical_gradient;
use metml_core::{astar_grid_8dir, AStarOutcome};

/// Detected tropical cyclone candidate satisfying MSLP local minimum, cyclonic vorticity, and warm-core criteria.
#[derive(Debug, Clone, Copy)]
pub struct TyphoonCenterCandidate {
    pub lat_idx: usize,
    pub lon_idx: usize,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub min_slp_hpa: f64,
    pub vorticity_s1: f64,
    pub warm_core_anom_k: f64,
}

/// Operational multi-criteria Tropical Cyclone tracker heuristic on a `LatLonGrid`.
/// `thresholds = (max_slp_hpa, min_cyclonic_vort_s1, min_warm_core_k)`.
pub fn detect_typhoon_centers_heuristic(
    grid: &LatLonGrid,
    slp_hpa: &[f64],
    vort_s1: &[f64],
    upper_t_anom_k: &[f64],
    thresholds: (f64, f64, f64),
) -> Vec<TyphoonCenterCandidate> {
    let n = grid.num_cells();
    assert_eq!(slp_hpa.len(), n);
    assert_eq!(vort_s1.len(), n);
    assert_eq!(upper_t_anom_k.len(), n);

    let (max_slp, min_vort, min_warm) = thresholds;
    let mut found = Vec::new();

    for i in 1..(grid.n_lat.saturating_sub(1)) {
        let lat = grid.lat_rad[i];
        for j in 0..grid.n_lon {
            let idx = i * grid.n_lon + j;
            let p = slp_hpa[idx];
            // Cyclonic vorticity is positive in NH (lat > 0) and negative in SH (lat < 0)!
            let cyclonic_vort = if lat > 1e-6 {
                vort_s1[idx]
            } else if lat < -1e-6 {
                -vort_s1[idx]
            } else {
                vort_s1[idx].abs()
            };
            if !p.is_finite()
                || p > max_slp
                || !cyclonic_vort.is_finite()
                || cyclonic_vort < min_vort
                || !upper_t_anom_k[idx].is_finite()
                || upper_t_anom_k[idx] < min_warm
            {
                continue;
            }
            let jm = (j + grid.n_lon - 1) % grid.n_lon;
            let jp = (j + 1) % grid.n_lon;
            let neighbors = [
                (i - 1, jm),
                (i - 1, j),
                (i - 1, jp),
                (i, jm),
                (i, jp),
                (i + 1, jm),
                (i + 1, j),
                (i + 1, jp),
            ];
            let is_local_min = neighbors
                .iter()
                .all(|&(ni, nj)| p < slp_hpa[ni * grid.n_lon + nj]);
            if is_local_min {
                found.push(TyphoonCenterCandidate {
                    lat_idx: i,
                    lon_idx: j,
                    lat_deg: grid.lat_rad[i].to_degrees(),
                    lon_deg: grid.lon_rad[j].to_degrees(),
                    min_slp_hpa: p,
                    vorticity_s1: vort_s1[idx],
                    warm_core_anom_k: upper_t_anom_k[idx],
                });
            }
        }
    }
    found.sort_by(|a, b| a.min_slp_hpa.total_cmp(&b.min_slp_hpa));
    found
}

/// Synoptic frontogenesis / cold-front zone detector heuristic based on horizontal $|\nabla \theta_e|$
/// exceeding `grad_threshold_k_per_100km`. Returns `(lat_idx, lon_idx, grad_k_per_100km)`.
pub fn detect_cold_front_zones_heuristic(
    grid: &LatLonGrid,
    theta_e_k: &[f64],
    grad_threshold_k_per_100km: f64,
) -> Vec<(usize, usize, f64)> {
    let Ok((gx, gy)) = spherical_gradient(grid, theta_e_k) else {
        return Vec::new();
    };
    let mut zones = Vec::new();
    for i in 1..(grid.n_lat.saturating_sub(1)) {
        for j in 0..grid.n_lon {
            let idx = i * grid.n_lon + j;
            let mag_k_per_100km = (gx[idx] * gx[idx] + gy[idx] * gy[idx]).sqrt() * 1.0e5;
            if mag_k_per_100km >= grad_threshold_k_per_100km {
                zones.push((i, j, mag_k_per_100km));
            }
        }
    }
    zones.sort_by(|a, b| b.2.total_cmp(&a.2));
    zones
}

/// TREC (Tracking Radar Echoes by Correlation) precipitation nowcasting heuristic:
/// searches integer displacement `(dr, dc)` within `[-max_shift, max_shift]` maximizing Pearson correlation
/// between `frame_t0` and `frame_t1`, then advects `frame_t1` one lead step forward.
pub fn trec_optical_flow_nowcast_heuristic(
    frame_t0: &[f64],
    frame_t1: &[f64],
    rows: usize,
    cols: usize,
    max_shift: isize,
) -> ((isize, isize), f64, Vec<f64>) {
    assert!(
        (0..isize::MAX).contains(&max_shift),
        "trec_optical_flow_nowcast_heuristic requires 0 <= max_shift < isize::MAX"
    );
    let n_cells = rows
        .checked_mul(cols)
        .filter(|&n| {
            n <= (isize::MAX as usize) / core::mem::size_of::<f64>()
                && rows <= isize::MAX as usize
                && cols <= isize::MAX as usize
        })
        .expect("trec_optical_flow_nowcast_heuristic rows * cols overflow");
    assert_eq!(frame_t0.len(), n_cells);
    assert_eq!(frame_t1.len(), n_cells);

    let rows_i = rows as isize;
    let cols_i = cols as isize;
    let eff_r_shift = max_shift.min(rows_i);
    let eff_c_shift = max_shift.min(cols_i);

    let mut best_shift = (0isize, 0isize);
    let mut best_corr = f64::NEG_INFINITY;

    for dr in -eff_r_shift..=eff_r_shift {
        for dc in -eff_c_shift..=eff_c_shift {
            let mut pairs = Vec::new();
            for r in 0..rows_i {
                let Some(r1) = r.checked_add(dr) else {
                    continue;
                };
                if r1 < 0 || r1 >= rows_i {
                    continue;
                }
                for c in 0..cols_i {
                    let Some(c1) = c.checked_add(dc) else {
                        continue;
                    };
                    if c1 < 0 || c1 >= cols_i {
                        continue;
                    }
                    pairs.push((
                        frame_t0[(r as usize) * cols + (c as usize)],
                        frame_t1[(r1 as usize) * cols + (c1 as usize)],
                    ));
                }
            }
            if pairs.len() < 4 {
                continue;
            }
            let nf = pairs.len() as f64;
            let m0 = pairs.iter().map(|p| p.0).sum::<f64>() / nf;
            let m1 = pairs.iter().map(|p| p.1).sum::<f64>() / nf;
            let mut cov = 0.0;
            let mut v0 = 0.0;
            let mut v1 = 0.0;
            for &(a, b) in &pairs {
                cov += (a - m0) * (b - m1);
                v0 += (a - m0).powi(2);
                v1 += (b - m1).powi(2);
            }
            let corr = cov / (v0.sqrt() * v1.sqrt()).max(1e-12);
            if corr > best_corr {
                best_corr = corr;
                best_shift = (dr, dc);
            }
        }
    }

    let mut forecast_t2 = vec![0.0f64; n_cells];
    for r in 0..rows_i {
        let Some(src_r) = r.checked_sub(best_shift.0) else {
            continue;
        };
        if src_r < 0 || src_r >= rows_i {
            continue;
        }
        for c in 0..cols_i {
            let Some(src_c) = c.checked_sub(best_shift.1) else {
                continue;
            };
            if src_c < 0 || src_c >= cols_i {
                continue;
            }
            forecast_t2[(r as usize) * cols + (c as usize)] =
                frame_t1[(src_r as usize) * cols + (src_c as usize)];
        }
    }
    (best_shift, best_corr, forecast_t2)
}

/// Delle Monache Analog Ensemble (AnEn) nearest-neighbor historical pattern heuristic.
/// Given historical `(feature_vec, observed_outcome)` records, predictor `weights`, and `current_features`,
/// picks the `k_analogs` closest historical states and returns `(analog_mean, analog_std_spread)`.
pub fn analog_ensemble_heuristic(
    history: &[(Vec<f64>, f64)],
    current_features: &[f64],
    feature_weights: &[f64],
    k_analogs: usize,
) -> (f64, f64) {
    assert!(!history.is_empty());
    let mut dists: Vec<(f64, f64)> = history
        .iter()
        .map(|(feat, obs)| {
            let d2: f64 = feat
                .iter()
                .zip(current_features.iter())
                .zip(feature_weights.iter())
                .map(|((&a, &b), &w)| w * (a - b).powi(2))
                .sum();
            (d2.sqrt(), *obs)
        })
        .collect();
    dists.sort_by(|a, b| a.0.total_cmp(&b.0));
    let k = k_analogs.clamp(1, dists.len());
    let mean = dists[..k].iter().map(|p| p.1).sum::<f64>() / (k as f64);
    let var = dists[..k]
        .iter()
        .map(|p| (p.1 - mean).powi(2))
        .sum::<f64>()
        / ((k.saturating_sub(1).max(1)) as f64);
    (mean, var.sqrt())
}

/// Dynamic Skill-Weighted Multi-Model Super-Ensemble (inverse-error-variance MOS heuristic).
/// Returns `(blended_forecast, normalized_model_weights)`.
pub fn skill_weighted_superensemble_heuristic(
    model_forecasts: &[f64],
    recent_ema_rmse: &[f64],
) -> (f64, Vec<f64>) {
    let n = model_forecasts.len().min(recent_ema_rmse.len());
    assert!(n >= 1);
    let mut raw_w: Vec<f64> = recent_ema_rmse[..n]
        .iter()
        .map(|&e| 1.0 / (e.max(1e-4)).powi(2))
        .collect();
    let w_sum: f64 = raw_w.iter().sum();
    for w in &mut raw_w {
        *w /= w_sum;
    }
    let pred: f64 = model_forecasts[..n]
        .iter()
        .zip(raw_w.iter())
        .map(|(&f, &w)| f * w)
        .sum();
    (pred, raw_w)
}

/// A* Maritime / Aviation Typhoon Weather-Routing heuristic:
/// Cells with `wind_ms >= max_safe_wind_ms` are hard-blocked hazard cores; traversable cells incur
/// fuel + wave-resistance cost $1 + 0.35 (V / 10)^3$.
pub fn weather_routing_astar_typhoon(
    rows: usize,
    cols: usize,
    wind_ms_grid: &[f64],
    max_safe_wind_ms: f64,
    start: (usize, usize),
    goal: (usize, usize),
) -> Option<AStarOutcome> {
    let cost_grid: Vec<f64> = wind_ms_grid
        .iter()
        .map(|&v| {
            if !v.is_finite() || v >= max_safe_wind_ms {
                f64::INFINITY
            } else {
                1.0 + 0.35 * (v.max(0.0) / 10.0).powi(3)
            }
        })
        .collect();
    astar_grid_8dir(rows, cols, &cost_grid, start, goal, 1.0)
}

/// Empirical Quantile Mapping (QM) post-processing bias-correction heuristic:
/// maps `raw_forecast` to its percentile rank in `sorted_model_cdf` and projects onto `sorted_obs_cdf`.
pub fn quantile_mapping_bias_correction(
    raw_forecast: f64,
    sorted_model_cdf: &[f64],
    sorted_obs_cdf: &[f64],
) -> f64 {
    assert!(!sorted_model_cdf.is_empty() && sorted_model_cdf.len() == sorted_obs_cdf.len());
    let n = sorted_model_cdf.len();
    if n == 1 || raw_forecast <= sorted_model_cdf[0] {
        return sorted_obs_cdf[0] + (raw_forecast - sorted_model_cdf[0]).min(0.0);
    }
    if raw_forecast >= sorted_model_cdf[n - 1] {
        return sorted_obs_cdf[n - 1] + (raw_forecast - sorted_model_cdf[n - 1]);
    }
    let mut hi = 1usize;
    while hi < n - 1 && sorted_model_cdf[hi] < raw_forecast {
        hi += 1;
    }
    let lo = hi - 1;
    let span = (sorted_model_cdf[hi] - sorted_model_cdf[lo]).max(1e-12);
    let t = ((raw_forecast - sorted_model_cdf[lo]) / span).clamp(0.0, 1.0);
    sorted_obs_cdf[lo] + t * (sorted_obs_cdf[hi] - sorted_obs_cdf[lo])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trec_and_typhoon_routing_heuristics_work() {
        let (rows, cols) = (12, 12);
        let mut f0 = vec![0.0; rows * cols];
        let mut f1 = vec![0.0; rows * cols];
        for r in 2..5 {
            for c in 2..5 {
                f0[r * cols + c] = 25.0;
                f1[(r + 1) * cols + (c + 2)] = 25.0;
            }
        }
        let (shift, corr, f2) = trec_optical_flow_nowcast_heuristic(&f0, &f1, rows, cols, 3);
        assert_eq!(shift, (1, 2));
        assert!(corr > 0.99 && f2[4 * cols + 6] > 20.0);

        let mut wind = vec![6.0; 10 * 10];
        for r in 3..7 {
            for c in 3..7 {
                wind[r * 10 + c] = 35.0; // Typhoon dangerous eyewall
            }
        }
        let route = weather_routing_astar_typhoon(10, 10, &wind, 25.0, (5, 1), (5, 8)).unwrap();
        assert!(route.path.iter().all(|&(r, c)| wind[r * 10 + c] < 25.0));

        // Dual-hemisphere Tropical Cyclone detection: NH (lat > 0, vort > 0) AND SH (lat < 0, vort < 0)
        let grid = LatLonGrid::gaussian(16, 32);
        let n = grid.num_cells();
        let mut slp = vec![1012.0; n];
        let mut vort = vec![0.0; n];
        let mut warm = vec![0.0; n];

        // Southern Hemisphere cyclone at row 4 (lat < 0) with NEGATIVE cyclonic vorticity -1.5e-4
        let sh_idx = 4 * 32 + 8;
        slp[sh_idx] = 965.0;
        vort[sh_idx] = -1.5e-4;
        warm[sh_idx] = 3.5;

        // Northern Hemisphere typhoon at row 11 (lat > 0) with POSITIVE cyclonic vorticity +1.6e-4
        let nh_idx = 11 * 32 + 20;
        slp[nh_idx] = 958.0;
        vort[nh_idx] = 1.6e-4;
        warm[nh_idx] = 4.0;

        let tcs = detect_typhoon_centers_heuristic(&grid, &slp, &vort, &warm, (985.0, 1.0e-4, 2.0));
        assert_eq!(tcs.len(), 2, "must detect both NH and SH tropical cyclones: {tcs:?}");
        assert!(tcs.iter().any(|c| c.lat_deg > 0.0 && c.vorticity_s1 > 0.0));
        assert!(tcs.iter().any(|c| c.lat_deg < 0.0 && c.vorticity_s1 < 0.0));
    }
}
