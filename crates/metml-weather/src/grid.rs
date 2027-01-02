//! Global atmospheric grids: Gaussian Lat-Lon, 0-ULP WMO verification metrics (RMSE/ACC),
//! and KIM-compatible equiangular Cubed-Sphere (6-face) <-> Lat-Lon remapping.

use metml_core::{repro_sum_f64, AxiomError, AxiomResult};
use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// Mean Earth radius in meters (WMO standard).
pub const EARTH_RADIUS_M: f64 = 6_371_229.0;

/// Compute `n`-point Gauss-Legendre quadrature nodes `mu in (-1, 1)` (ascending) and weights `w` (`sum w = 2.0`).
pub fn gauss_legendre_quadrature(n: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(n >= 1, "Gauss-Legendre quadrature requires n >= 1");
    if n == 1 {
        return (vec![0.0f64], vec![2.0f64]);
    }
    let mut nodes = vec![0.0f64; n];
    let mut weights = vec![0.0f64; n];
    let half = n.div_ceil(2);

    for i in 0..half {
        // Initial Chebyshev approximation for root i
        let mut x = (PI * ((i as f64) + 0.75) / ((n as f64) + 0.5)).cos();
        for _ in 0..64 {
            let mut p0 = 1.0f64;
            let mut p1 = x;
            for k in 2..=n {
                let kf = k as f64;
                let pk = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
                p0 = p1;
                p1 = pk;
            }
            let dp = (n as f64) * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1e-15 {
                break;
            }
        }
        let mut p0 = 1.0f64;
        let mut p1 = x;
        for k in 2..=n {
            let kf = k as f64;
            let pk = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
            p0 = p1;
            p1 = pk;
        }
        let dp = (n as f64) * (x * p1 - p0) / (x * x - 1.0);
        let w = 2.0 / ((1.0 - x * x) * dp * dp);

        // Place symmetrically in ascending order (-1 -> +1)
        nodes[n - 1 - i] = x;
        weights[n - 1 - i] = w;
        nodes[i] = -x;
        weights[i] = w;
    }
    (nodes, weights)
}

/// Global Gaussian Latitude-Longitude grid `(n_lat, n_lon)`.
#[derive(Debug, Clone)]
pub struct LatLonGrid {
    pub n_lat: usize,
    pub n_lon: usize,
    /// `mu_i = sin(lat_i)` in ascending order `(-1 -> +1)`.
    pub sin_lat: Vec<f64>,
    /// Latitudes in radians `[-pi/2, +pi/2]`.
    pub lat_rad: Vec<f64>,
    /// Longitudes in radians `[0, 2*pi)`.
    pub lon_rad: Vec<f64>,
    /// Gauss-Legendre weights `w_i` summing to `2.0`.
    pub gauss_weights: Vec<f64>,
    /// Normalized per-cell area weights summing to `1.0` over the entire globe (`n_lat * n_lon`).
    pub cell_weights: Vec<f64>,
}

impl LatLonGrid {
    pub fn gaussian(n_lat: usize, n_lon: usize) -> Self {
        assert!(
            n_lat >= 1 && n_lon >= 1,
            "LatLonGrid::gaussian requires n_lat >= 1 and n_lon >= 1"
        );
        let total_cells = n_lat
            .checked_mul(n_lon)
            .filter(|&c| c <= (isize::MAX as usize) / core::mem::size_of::<f64>())
            .expect("LatLonGrid::gaussian n_lat * n_lon overflow");
        let (sin_lat, gauss_weights) = gauss_legendre_quadrature(n_lat);
        let lat_rad: Vec<f64> = sin_lat.iter().map(|&mu| mu.asin()).collect();
        let lon_rad: Vec<f64> = (0..n_lon)
            .map(|j| TAU * (j as f64) / (n_lon as f64))
            .collect();
        let inv_total = 1.0 / (2.0 * n_lon as f64);
        let mut cell_weights = Vec::with_capacity(total_cells);
        for &w in &gauss_weights {
            let cw = w * inv_total;
            for _ in 0..n_lon {
                cell_weights.push(cw);
            }
        }
        Self {
            n_lat,
            n_lon,
            sin_lat,
            lat_rad,
            lon_rad,
            gauss_weights,
            cell_weights,
        }
    }

    #[inline]
    pub fn num_cells(&self) -> usize {
        self.n_lat
            .checked_mul(self.n_lon)
            .expect("LatLonGrid::num_cells n_lat * n_lon overflow")
    }

    /// Global area-weighted mean evaluated with 0-ULP Double-Double `repro_sum_f64`.
    pub fn global_mean_repro(&self, field: &[f64]) -> AxiomResult<f64> {
        let Some(n_cells) = self.n_lat.checked_mul(self.n_lon) else {
            return Err(AxiomError::InvalidArgument(
                "LatLonGrid::global_mean_repro n_lat * n_lon overflow".to_string(),
            ));
        };
        if n_cells == 0 || field.len() != n_cells || self.cell_weights.len() != n_cells {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![self.n_lat, self.n_lon],
                actual: vec![field.len()],
            });
        }
        ensure_finite_slice(field, "LatLonGrid::global_mean_repro field")?;
        let terms: Vec<f64> = field
            .iter()
            .zip(self.cell_weights.iter())
            .map(|(&v, &w)| v * w)
            .collect();
        let mean = repro_sum_f64(&terms);
        if !mean.is_finite() {
            return Err(AxiomError::NonFiniteDetected {
                index: 0,
                detail: "LatLonGrid::global_mean_repro sum".to_string(),
            });
        }
        Ok(mean)
    }

    /// Sample a global field at arbitrary `(lat_rad, lon_rad)` using periodic-longitude bilinear interpolation.
    pub fn sample_bilinear(&self, field: &[f64], lat: f64, lon: f64) -> f64 {
        assert!(
            self.n_lat >= 1 && self.n_lon >= 1 && field.len() == self.num_cells(),
            "LatLonGrid::sample_bilinear requires valid grid and matching field length"
        );
        if !lat.is_finite() || !lon.is_finite() {
            return f64::NAN;
        }
        let lon_wrap = lon.rem_euclid(TAU);
        let f_lon = lon_wrap / TAU * (self.n_lon as f64);
        let j0 = (f_lon.floor() as usize) % self.n_lon;
        let j1 = (j0 + 1) % self.n_lon;
        let tx = f_lon - f_lon.floor();

        // Locate bracketing latitude indices
        let (i0, i1, ty) = if self.n_lat == 1 || lat <= self.lat_rad[0] {
            (0, 0, 0.0)
        } else if lat >= self.lat_rad[self.n_lat - 1] {
            (self.n_lat - 1, self.n_lat - 1, 0.0)
        } else {
            let pos = self
                .lat_rad
                .partition_point(|&v| v < lat)
                .clamp(1, self.n_lat - 1);
            let i0 = pos - 1;
            let i1 = pos;
            let denom = (self.lat_rad[i1] - self.lat_rad[i0]).max(1e-12);
            (i0, i1, ((lat - self.lat_rad[i0]) / denom).clamp(0.0, 1.0))
        };

        let f00 = field[i0 * self.n_lon + j0];
        let f01 = field[i0 * self.n_lon + j1];
        let f10 = field[i1 * self.n_lon + j0];
        let f11 = field[i1 * self.n_lon + j1];
        let top = f00 * (1.0 - tx) + f01 * tx;
        let bot = f10 * (1.0 - tx) + f11 * tx;
        top * (1.0 - ty) + bot * ty
    }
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

/// 0-ULP Deterministic Latitude-Area-Weighted RMSE (WMO/ECMWF standard forecast metric).
pub fn area_weighted_rmse_repro(
    grid: &LatLonGrid,
    pred: &[f64],
    truth: &[f64],
) -> AxiomResult<f64> {
    let Some(n_cells) = grid.n_lat.checked_mul(grid.n_lon) else {
        return Err(AxiomError::InvalidArgument(
            "area_weighted_rmse_repro grid overflow".to_string(),
        ));
    };
    if n_cells == 0
        || pred.len() != n_cells
        || truth.len() != n_cells
        || grid.cell_weights.len() != n_cells
    {
        return Err(AxiomError::ShapeMismatch {
            expected: vec![grid.n_lat, grid.n_lon],
            actual: vec![pred.len()],
        });
    }
    ensure_finite_slice(pred, "area_weighted_rmse_repro pred")?;
    ensure_finite_slice(truth, "area_weighted_rmse_repro truth")?;
    let terms: Vec<f64> = pred
        .iter()
        .zip(truth.iter().zip(grid.cell_weights.iter()))
        .map(|(&p, (&t, &w))| {
            let d = p - t;
            w * d * d
        })
        .collect();
    ensure_finite_slice(&terms, "area_weighted_rmse_repro sq_err")?;
    let rmse = repro_sum_f64(&terms).max(0.0).sqrt();
    if !rmse.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "area_weighted_rmse_repro output".to_string(),
        });
    }
    Ok(rmse)
}

/// 0-ULP Deterministic Area-Weighted Anomaly Correlation Coefficient (ACC, WMO skill score).
pub fn anomaly_correlation_acc_repro(
    grid: &LatLonGrid,
    pred: &[f64],
    truth: &[f64],
    climatology: &[f64],
) -> AxiomResult<f64> {
    let Some(n_cells) = grid.n_lat.checked_mul(grid.n_lon) else {
        return Err(AxiomError::InvalidArgument(
            "anomaly_correlation_acc_repro grid overflow".to_string(),
        ));
    };
    if n_cells == 0
        || pred.len() != n_cells
        || truth.len() != n_cells
        || climatology.len() != n_cells
        || grid.cell_weights.len() != n_cells
    {
        return Err(AxiomError::ShapeMismatch {
            expected: vec![grid.n_lat, grid.n_lon],
            actual: vec![pred.len()],
        });
    }
    ensure_finite_slice(pred, "anomaly_correlation_acc_repro pred")?;
    ensure_finite_slice(truth, "anomaly_correlation_acc_repro truth")?;
    ensure_finite_slice(climatology, "anomaly_correlation_acc_repro climatology")?;
    let pa: Vec<f64> = pred.iter().zip(climatology.iter()).map(|(p, c)| p - c).collect();
    let ta: Vec<f64> = truth.iter().zip(climatology.iter()).map(|(t, c)| t - c).collect();
    let mean_pa = grid.global_mean_repro(&pa)?;
    let mean_ta = grid.global_mean_repro(&ta)?;

    let mut num_terms = Vec::with_capacity(n_cells);
    let mut den_p_terms = Vec::with_capacity(n_cells);
    let mut den_t_terms = Vec::with_capacity(n_cells);
    for i in 0..n_cells {
        let dp = pa[i] - mean_pa;
        let dt = ta[i] - mean_ta;
        let w = grid.cell_weights[i];
        num_terms.push(w * dp * dt);
        den_p_terms.push(w * dp * dp);
        den_t_terms.push(w * dt * dt);
    }
    ensure_finite_slice(&num_terms, "anomaly_correlation_acc_repro num_terms")?;
    ensure_finite_slice(&den_p_terms, "anomaly_correlation_acc_repro den_p_terms")?;
    ensure_finite_slice(&den_t_terms, "anomaly_correlation_acc_repro den_t_terms")?;
    let num = repro_sum_f64(&num_terms);
    let den_p = repro_sum_f64(&den_p_terms).max(0.0);
    let den_t = repro_sum_f64(&den_t_terms).max(0.0);
    let den = den_p.sqrt() * den_t.sqrt();
    if !num.is_finite() || !den.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "anomaly_correlation_acc_repro accumulator".to_string(),
        });
    }
    if den <= 1e-15 {
        Ok(0.0)
    } else {
        Ok((num / den).clamp(-1.0, 1.0))
    }
}

/// Equiangular Cubed-Sphere Grid (`6` faces x `n x n` cells) compatible with KIM/FV3/RUST-KIM panels.
///
/// Face indexing: `0..3` equatorial (`lon = 0, 90, 180, 270 deg`), `4` South Pole, `5` North Pole.
#[derive(Debug, Clone)]
pub struct CubedSphereGrid {
    pub n: usize,
    pub data: Vec<f64>, // [6 * n * n]
}

#[inline]
fn checked_cubed_sphere_len(n: usize) -> Option<usize> {
    if n == 0 {
        return None;
    }
    6usize
        .checked_mul(n)
        .and_then(|v| v.checked_mul(n))
        .filter(|&len| len <= (isize::MAX as usize) / core::mem::size_of::<f64>())
}

impl CubedSphereGrid {
    pub fn zeros(n: usize) -> Self {
        let len = checked_cubed_sphere_len(n)
            .expect("CubedSphereGrid::zeros requires n >= 1 and non-overflowing 6*n*n");
        Self {
            n,
            data: vec![0.0; len],
        }
    }

    #[inline]
    pub fn index(&self, face: usize, i: usize, j: usize) -> usize {
        assert!(
            face < 6 && i < self.n && j < self.n,
            "CubedSphereGrid::index out of bounds"
        );
        face.checked_mul(self.n)
            .and_then(|v| v.checked_add(i))
            .and_then(|v| v.checked_mul(self.n))
            .and_then(|v| v.checked_add(j))
            .expect("CubedSphereGrid::index overflow")
    }

    /// Map equiangular panel coordinates `(face, alpha, beta)` in `[-pi/4, pi/4]^2` to `(lat, lon)`.
    pub fn panel_to_latlon(face: usize, alpha: f64, beta: f64) -> (f64, f64) {
        let x = alpha.tan();
        let y = beta.tan();
        let (gx, gy, gz) = match face {
            0 => (1.0, x, y),
            1 => (-x, 1.0, y),
            2 => (-1.0, -x, y),
            3 => (x, -1.0, y),
            4 => (y, x, -1.0), // South pole
            _ => (-y, x, 1.0), // North pole
        };
        let r = (gx * gx + gy * gy + gz * gz).sqrt();
        let lat = (gz / r).clamp(-1.0, 1.0).asin();
        let lon = gy.atan2(gx).rem_euclid(TAU);
        (lat, lon)
    }

    /// Map spherical `(lat, lon)` to equiangular cubed-sphere `(face, alpha, beta)`.
    pub fn latlon_to_panel(lat: f64, lon: f64) -> (usize, f64, f64) {
        let cl = lat.cos();
        let gx = cl * lon.cos();
        let gy = cl * lon.sin();
        let gz = lat.sin();
        let (ax, ay, az) = (gx.abs(), gy.abs(), gz.abs());

        let (face, x, y) = if ax >= ay && ax >= az {
            if gx >= 0.0 {
                (0, gy / gx, gz / gx)
            } else {
                (2, gy / gx, -gz / gx)
            }
        } else if ay >= ax && ay >= az {
            if gy >= 0.0 {
                (1, -gx / gy, gz / gy)
            } else {
                (3, -gx / gy, -gz / gy)
            }
        } else if gz < 0.0 {
            (4, -gy / gz, -gx / gz)
        } else {
            (5, gy / gz, -gx / gz)
        };
        (face, x.atan(), y.atan())
    }

    /// Exact equiangular gnomonic Jacobian cell-area weights summing to `1.0` over all `6 * n * n` cells:
    /// $\sqrt{g(\alpha, \beta)} \propto \frac{1 + \tan^2\alpha + \tan^2\beta}{\cos^2\alpha \cos^2\beta (1 + \tan^2\alpha + \tan^2\beta)^{5/2}} = \frac{1}{\cos^2\alpha \cos^2\beta (1 + x^2 + y^2)^{3/2}}$.
    pub fn cell_area_weights(&self) -> Vec<f64> {
        let n = self.n;
        let len = checked_cubed_sphere_len(n)
            .expect("CubedSphereGrid::cell_area_weights requires n >= 1 and non-overflowing 6*n*n");
        let d = FRAC_PI_2 / (n as f64);
        let mut raw = Vec::with_capacity(len);
        for _face in 0..6 {
            for i in 0..n {
                let beta = -FRAC_PI_4 + (i as f64 + 0.5) * d;
                let cb2 = beta.cos().powi(2);
                let y = beta.tan();
                for j in 0..n {
                    let alpha = -FRAC_PI_4 + (j as f64 + 0.5) * d;
                    let ca2 = alpha.cos().powi(2);
                    let x = alpha.tan();
                    let r2 = 1.0 + x * x + y * y;
                    raw.push(1.0 / (ca2 * cb2 * r2 * r2.sqrt()));
                }
            }
        }
        let sum = repro_sum_f64(&raw).max(1e-30);
        raw.into_iter().map(|w| w / sum).collect()
    }

    /// Global metric-Jacobian-weighted mean on the 6-face Cubed-Sphere evaluated via `repro_sum_f64`.
    pub fn global_mean_repro(&self) -> AxiomResult<f64> {
        let Some(expected_len) = checked_cubed_sphere_len(self.n) else {
            return Err(AxiomError::InvalidArgument(
                "CubedSphereGrid::global_mean_repro invalid n".to_string(),
            ));
        };
        if self.data.len() != expected_len {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![6, self.n, self.n],
                actual: vec![self.data.len()],
            });
        }
        ensure_finite_slice(&self.data, "CubedSphereGrid::global_mean_repro data")?;
        let weights = self.cell_area_weights();
        let terms: Vec<f64> = self
            .data
            .iter()
            .zip(weights.iter())
            .map(|(&v, &w)| v * w)
            .collect();
        let mean = repro_sum_f64(&terms);
        if !mean.is_finite() {
            return Err(AxiomError::NonFiniteDetected {
                index: 0,
                detail: "CubedSphereGrid::global_mean_repro sum".to_string(),
            });
        }
        Ok(mean)
    }

    /// Sample a cell `(face, fi, fj)` where `fi` or `fj` may step `-1` or `n` across a cube-panel seam,
    /// resolving ghost coordinates via exact 3D gnomonic-to-neighbor-panel projection instead of clamping!
    fn sample_cell_with_halo(&self, face: usize, fi: isize, fj: isize) -> f64 {
        let n_isize = self.n as isize;
        if (0..n_isize).contains(&fi) && (0..n_isize).contains(&fj) {
            return self.data[self.index(face, fi as usize, fj as usize)];
        }
        let d = FRAC_PI_2 / (self.n as f64);
        let alpha_ghost = -FRAC_PI_4 + (fj as f64 + 0.5) * d;
        let beta_ghost = -FRAC_PI_4 + (fi as f64 + 0.5) * d;
        let (lat, lon) = Self::panel_to_latlon(face, alpha_ghost, beta_ghost);
        let (n_face, n_alpha, n_beta) = Self::latlon_to_panel(lat, lon);
        let scale = (self.n as f64) / FRAC_PI_2;
        let nj = ((n_alpha + FRAC_PI_4) * scale - 0.5)
            .round()
            .clamp(0.0, (self.n - 1) as f64) as usize;
        let ni = ((n_beta + FRAC_PI_4) * scale - 0.5)
            .round()
            .clamp(0.0, (self.n - 1) as f64) as usize;
        self.data[self.index(n_face, ni, nj)]
    }

    /// Remap a `LatLonGrid` field onto this 6-face equiangular Cubed-Sphere grid.
    pub fn from_latlon(n: usize, grid: &LatLonGrid, field: &[f64]) -> Self {
        assert!(n >= 1);
        let mut cs = Self::zeros(n);
        for face in 0..6 {
            for i in 0..n {
                let beta = -FRAC_PI_4 + (i as f64 + 0.5) * (FRAC_PI_2 / n as f64);
                for j in 0..n {
                    let alpha = -FRAC_PI_4 + (j as f64 + 0.5) * (FRAC_PI_2 / n as f64);
                    let (lat, lon) = Self::panel_to_latlon(face, alpha, beta);
                    let idx = cs.index(face, i, j);
                    cs.data[idx] = grid.sample_bilinear(field, lat, lon);
                }
            }
        }
        cs
    }

    /// Remap this 6-face Cubed-Sphere field back to a `LatLonGrid` with cross-seam halo projection
    /// (eliminating panel-edge derivative flattening).
    pub fn to_latlon(&self, grid: &LatLonGrid) -> Vec<f64> {
        let expected_cs = checked_cubed_sphere_len(self.n)
            .expect("CubedSphereGrid::to_latlon requires valid 6*n*n");
        assert_eq!(self.data.len(), expected_cs);
        let mut out = vec![0.0f64; grid.num_cells()];
        let scale = (self.n as f64) / FRAC_PI_2;
        for (i, &lat) in grid.lat_rad.iter().enumerate() {
            for (j, &lon) in grid.lon_rad.iter().enumerate() {
                let (face, alpha, beta) = Self::latlon_to_panel(lat, lon);
                let fj = (alpha + FRAC_PI_4) * scale - 0.5;
                let fi = (beta + FRAC_PI_4) * scale - 0.5;
                let j0 = fj.floor() as isize;
                let i0 = fi.floor() as isize;
                let tx = (fj - (j0 as f64)).clamp(0.0, 1.0);
                let ty = (fi - (i0 as f64)).clamp(0.0, 1.0);

                let v00 = self.sample_cell_with_halo(face, i0, j0);
                let v01 = self.sample_cell_with_halo(face, i0, j0 + 1);
                let v10 = self.sample_cell_with_halo(face, i0 + 1, j0);
                let v11 = self.sample_cell_with_halo(face, i0 + 1, j0 + 1);
                let top = v00 * (1.0 - tx) + v01 * tx;
                let bot = v10 * (1.0 - tx) + v11 * tx;
                out[i * grid.n_lon + j] = top * (1.0 - ty) + bot * ty;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_weights_integrate_sphere_and_cubed_sphere_remaps_smooth_field() {
        let grid = LatLonGrid::gaussian(16, 32);
        let w_sum = repro_sum_f64(&grid.cell_weights);
        assert!((w_sum - 1.0).abs() < 1e-13, "weights sum={w_sum}");

        // Smooth planetary wave f(lat, lon) = cos(lat)^2 * cos(2 * lon)
        let mut field = vec![0.0; grid.num_cells()];
        for i in 0..grid.n_lat {
            let c2 = grid.lat_rad[i].cos().powi(2);
            for j in 0..grid.n_lon {
                field[i * grid.n_lon + j] = c2 * (2.0 * grid.lon_rad[j]).cos();
            }
        }
        let cs = CubedSphereGrid::from_latlon(16, &grid, &field);
        let rec = cs.to_latlon(&grid);
        let rmse = area_weighted_rmse_repro(&grid, &rec, &field).unwrap();
        let climo = vec![0.0; grid.num_cells()];
        let acc = anomaly_correlation_acc_repro(&grid, &rec, &field, &climo).unwrap();
        assert!(rmse < 0.03, "cubed-sphere roundtrip rmse={rmse}");
        assert!(acc > 0.995, "cubed-sphere roundtrip acc={acc}");
    }

    #[test]
    fn adversarial_nan_and_inf_rejected_in_verification_metrics() {
        let grid = LatLonGrid::gaussian(4, 8);
        let n = grid.num_cells();
        let truth = vec![288.0; n];
        let climo = vec![285.0; n];
        let mut nan_pred = vec![288.0; n];
        nan_pred[7] = f64::NAN;
        let mut inf_truth = vec![288.0; n];
        inf_truth[3] = f64::INFINITY;
        let mut nan_climo = vec![285.0; n];
        nan_climo[0] = f64::NEG_INFINITY;

        assert!(matches!(
            grid.global_mean_repro(&nan_pred),
            Err(AxiomError::NonFiniteDetected { index: 7, .. })
        ));
        assert!(matches!(
            area_weighted_rmse_repro(&grid, &nan_pred, &truth),
            Err(AxiomError::NonFiniteDetected { index: 7, .. })
        ));
        assert!(matches!(
            area_weighted_rmse_repro(&grid, &truth, &inf_truth),
            Err(AxiomError::NonFiniteDetected { index: 3, .. })
        ));
        assert!(matches!(
            anomaly_correlation_acc_repro(&grid, &nan_pred, &truth, &climo),
            Err(AxiomError::NonFiniteDetected { index: 7, .. })
        ));
        assert!(matches!(
            anomaly_correlation_acc_repro(&grid, &truth, &truth, &nan_climo),
            Err(AxiomError::NonFiniteDetected { index: 0, .. })
        ));

        let mut cs = CubedSphereGrid::zeros(4);
        cs.data[5] = f64::NAN;
        assert!(matches!(
            cs.global_mean_repro(),
            Err(AxiomError::NonFiniteDetected { index: 5, .. })
        ));
    }
}
