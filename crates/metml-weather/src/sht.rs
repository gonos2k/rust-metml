//! Real Orthonormal Spherical Harmonics Transform (SHT) on Gaussian grids (SFNO / FourCastNet v2 core).

use crate::grid::{LatLonGrid, EARTH_RADIUS_M};
use core::f64::consts::PI;

/// Triangular-truncation real spectral coefficients `(l <= l_max, 0 <= m <= l)`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralField {
    pub l_max: usize,
    /// Cosine (real) mode coefficients indexed by `mode_idx(l, m)`.
    pub cos_coeff: Vec<f64>,
    /// Sine (imaginary) mode coefficients indexed by `mode_idx(l, m)` (`m = 0` is always `0.0`).
    pub sin_coeff: Vec<f64>,
}

impl SpectralField {
    #[inline]
    pub const fn num_modes(l_max: usize) -> usize {
        (l_max + 1) * (l_max + 2) / 2
    }

    #[inline]
    pub const fn mode_idx(l: usize, m: usize) -> usize {
        l * (l + 1) / 2 + m
    }

    pub fn zeros(l_max: usize) -> Self {
        let n = Self::num_modes(l_max);
        Self {
            l_max,
            cos_coeff: vec![0.0; n],
            sin_coeff: vec![0.0; n],
        }
    }

    /// Apply exact spherical Laplacian `-l*(l+1) / R^2` in spectral space.
    pub fn apply_spherical_laplacian(&self) -> Self {
        let inv_r2 = 1.0 / (EARTH_RADIUS_M * EARTH_RADIUS_M);
        let mut out = self.clone();
        for l in 0..=self.l_max {
            let factor = -((l * (l + 1)) as f64) * inv_r2;
            for m in 0..=l {
                let idx = Self::mode_idx(l, m);
                out.cos_coeff[idx] *= factor;
                out.sin_coeff[idx] *= factor;
            }
        }
        out
    }

    /// Spectral energy spectrum `E(l) = sum_{m=0}^l (c_lm^2 + s_lm^2)`.
    pub fn degree_spectrum(&self) -> Vec<f64> {
        let mut e = vec![0.0f64; self.l_max + 1];
        for (l, slot) in e.iter_mut().enumerate() {
            let mut sum = 0.0;
            for m in 0..=l {
                let idx = Self::mode_idx(l, m);
                sum += self.cos_coeff[idx].powi(2) + self.sin_coeff[idx].powi(2);
            }
            *slot = sum;
        }
        e
    }
}

/// Precomputed Associated Legendre Polynomials & Fourier basis for fast Forward/Inverse SHT.
#[derive(Debug, Clone)]
pub struct SphericalHarmonics {
    pub grid: LatLonGrid,
    pub l_max: usize,
    /// Orthonormalized `P_bar[i * num_modes + mode_idx(l, m)]` satisfying
    /// `integral_{-1}^1 P_bar_l^m(mu) P_bar_{l'}^m(mu) dmu = delta_{l, l'}`.
    p_bar: Vec<f64>,
    /// `cos(m * lon_j)` laid out as `[m * n_lon + j]`.
    cos_mlon: Vec<f64>,
    /// `sin(m * lon_j)` laid out as `[m * n_lon + j]`.
    sin_mlon: Vec<f64>,
}

impl SphericalHarmonics {
    pub fn new(grid: LatLonGrid, l_max: usize) -> Self {
        let l_max = l_max.min(grid.n_lat.saturating_sub(1)).min(grid.n_lon / 2);
        let n_modes = SpectralField::num_modes(l_max);
        let mut p_bar = vec![0.0f64; grid.n_lat * n_modes];

        for (i, &mu) in grid.sin_lat.iter().enumerate() {
            let row = &mut p_bar[i * n_modes..(i + 1) * n_modes];
            compute_orthonormal_legendre_row(mu, l_max, row);
        }

        let mut cos_mlon = vec![0.0f64; (l_max + 1) * grid.n_lon];
        let mut sin_mlon = vec![0.0f64; (l_max + 1) * grid.n_lon];
        for m in 0..=l_max {
            for (j, &lon) in grid.lon_rad.iter().enumerate() {
                let ang = (m as f64) * lon;
                cos_mlon[m * grid.n_lon + j] = ang.cos();
                sin_mlon[m * grid.n_lon + j] = ang.sin();
            }
        }

        Self {
            grid,
            l_max,
            p_bar,
            cos_mlon,
            sin_mlon,
        }
    }

    /// Forward SHT (Grid -> Spectral): exact for all spherical harmonics of degree `<= l_max`
    /// when `n_lat > l_max` and `n_lon > 2 * l_max`.
    pub fn forward(&self, field: &[f64]) -> SpectralField {
        let n_lat = self.grid.n_lat;
        let n_lon = self.grid.n_lon;
        assert_eq!(field.len(), n_lat * n_lon);
        let n_modes = SpectralField::num_modes(self.l_max);

        // Step 1: Real Fourier transform along longitude for each latitude row
        let mut f_cos = vec![0.0f64; n_lat * (self.l_max + 1)];
        let mut f_sin = vec![0.0f64; n_lat * (self.l_max + 1)];
        let dlon = 2.0 * PI / (n_lon as f64);

        for i in 0..n_lat {
            let row = &field[i * n_lon..(i + 1) * n_lon];
            for m in 0..=self.l_max {
                let cm = &self.cos_mlon[m * n_lon..(m + 1) * n_lon];
                let sm = &self.sin_mlon[m * n_lon..(m + 1) * n_lon];
                let mut ac = 0.0;
                let mut as_ = 0.0;
                for j in 0..n_lon {
                    ac += row[j] * cm[j];
                    as_ += row[j] * sm[j];
                }
                // Real orthonormal spherical basis normalization:
                // m = 0: 1/sqrt(2*pi), m > 0: 1/sqrt(pi)
                let norm = if m == 0 {
                    dlon / (2.0 * PI).sqrt()
                } else {
                    dlon / PI.sqrt()
                };
                f_cos[i * (self.l_max + 1) + m] = ac * norm;
                f_sin[i * (self.l_max + 1) + m] = if m == 0 { 0.0 } else { as_ * norm };
            }
        }

        // Step 2: Gauss-Legendre quadrature over latitude
        let mut spec = SpectralField::zeros(self.l_max);
        for i in 0..n_lat {
            let w = self.grid.gauss_weights[i];
            let p_row = &self.p_bar[i * n_modes..(i + 1) * n_modes];
            let fc_row = &f_cos[i * (self.l_max + 1)..(i + 1) * (self.l_max + 1)];
            let fs_row = &f_sin[i * (self.l_max + 1)..(i + 1) * (self.l_max + 1)];
            for l in 0..=self.l_max {
                for m in 0..=l {
                    let idx = SpectralField::mode_idx(l, m);
                    let wp = w * p_row[idx];
                    spec.cos_coeff[idx] += wp * fc_row[m];
                    spec.sin_coeff[idx] += wp * fs_row[m];
                }
            }
        }
        spec
    }

    /// Inverse SHT (Spectral -> Grid).
    pub fn inverse(&self, spec: &SpectralField) -> Vec<f64> {
        assert_eq!(spec.l_max, self.l_max);
        let n_lat = self.grid.n_lat;
        let n_lon = self.grid.n_lon;
        let n_modes = SpectralField::num_modes(self.l_max);
        let mut out = vec![0.0f64; n_lat * n_lon];

        let inv_sqrt_2pi = 1.0 / (2.0 * PI).sqrt();
        let inv_sqrt_pi = 1.0 / PI.sqrt();

        for i in 0..n_lat {
            let p_row = &self.p_bar[i * n_modes..(i + 1) * n_modes];
            let mut fc = vec![0.0f64; self.l_max + 1];
            let mut fs = vec![0.0f64; self.l_max + 1];
            for l in 0..=self.l_max {
                for m in 0..=l {
                    let idx = SpectralField::mode_idx(l, m);
                    let p = p_row[idx];
                    fc[m] += p * spec.cos_coeff[idx];
                    fs[m] += p * spec.sin_coeff[idx];
                }
            }
            let out_row = &mut out[i * n_lon..(i + 1) * n_lon];
            for m in 0..=self.l_max {
                let norm = if m == 0 { inv_sqrt_2pi } else { inv_sqrt_pi };
                let c_val = fc[m] * norm;
                let s_val = fs[m] * norm;
                let cm = &self.cos_mlon[m * n_lon..(m + 1) * n_lon];
                let sm = &self.sin_mlon[m * n_lon..(m + 1) * n_lon];
                for j in 0..n_lon {
                    out_row[j] += c_val * cm[j] + s_val * sm[j];
                }
            }
        }
        out
    }
}

/// Stable 3-term recurrence for orthonormal Associated Legendre Polynomials `P_bar_l^m(mu)`:
/// `integral_{-1}^1 [P_bar_l^m(mu)]^2 dmu = 1`.
fn compute_orthonormal_legendre_row(mu: f64, l_max: usize, out: &mut [f64]) {
    let sin_th = (1.0 - mu * mu).max(0.0).sqrt();
    // P_bar_0^0 = 1 / sqrt(2)
    out[SpectralField::mode_idx(0, 0)] = core::f64::consts::FRAC_1_SQRT_2;

    // Sectoral recurrence: P_bar_m^m = sqrt((2m+1)/(2m)) * sin(theta) * P_bar_{m-1}^{m-1}
    for m in 1..=l_max {
        let prev = out[SpectralField::mode_idx(m - 1, m - 1)];
        let fac = ((2.0 * m as f64 + 1.0) / (2.0 * m as f64)).sqrt();
        out[SpectralField::mode_idx(m, m)] = fac * sin_th * prev;
    }

    // Sub-diagonal & upward recurrence for each order m
    for m in 0..=l_max {
        if m < l_max {
            let pmm = out[SpectralField::mode_idx(m, m)];
            let fac = (2.0 * m as f64 + 3.0).sqrt();
            out[SpectralField::mode_idx(m + 1, m)] = fac * mu * pmm;
        }
        for l in (m + 2)..=l_max {
            let lf = l as f64;
            let mf = m as f64;
            let a = ((4.0 * lf * lf - 1.0) / (lf * lf - mf * mf)).sqrt();
            let b = ((2.0 * lf + 1.0) * ((lf - 1.0).powi(2) - mf * mf)
                / ((2.0 * lf - 3.0) * (lf * lf - mf * mf)))
            .sqrt();
            let p_l1 = out[SpectralField::mode_idx(l - 1, m)];
            let p_l2 = out[SpectralField::mode_idx(l - 2, m)];
            out[SpectralField::mode_idx(l, m)] = a * mu * p_l1 - b * p_l2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sht_roundtrips_bandlimited_spherical_harmonic_to_machine_precision() {
        let grid = LatLonGrid::gaussian(16, 32);
        let sht = SphericalHarmonics::new(grid, 10);

        // Synthesize pure band-limited spectral field (l <= 6)
        let mut spec_true = SpectralField::zeros(10);
        spec_true.cos_coeff[SpectralField::mode_idx(0, 0)] = 2.5;
        spec_true.cos_coeff[SpectralField::mode_idx(3, 2)] = -1.2;
        spec_true.sin_coeff[SpectralField::mode_idx(4, 4)] = 0.85;
        spec_true.cos_coeff[SpectralField::mode_idx(6, 1)] = 0.4;

        let phys = sht.inverse(&spec_true);
        let spec_rec = sht.forward(&phys);

        let max_err = spec_true
            .cos_coeff
            .iter()
            .zip(spec_rec.cos_coeff.iter())
            .chain(spec_true.sin_coeff.iter().zip(spec_rec.sin_coeff.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-12, "SHT roundtrip max_err={max_err:.3e}");
    }
}
