//! Real Orthonormal Spherical Harmonics Transform (SHT) on Gaussian grids (SFNO / FourCastNet v2 core).
//!
//! Hardened against:
//! - Nyquist `m = n_lon / 2` cosine aliasing/energy doubling (`l_max <= (n_lon - 1) / 2`)
//! - High-wavenumber ($T170$–$T511+$) Associated Legendre underflow near the poles via
//!   Holmes & Featherstone (2002) $10^{250}$ dynamic exponent rescaling.

use crate::grid::{LatLonGrid, EARTH_RADIUS_M};
use core::f64::consts::PI;

const HF_SCALE_UP: f64 = 1.0e250;
const HF_SCALE_DOWN: f64 = 1.0e-250;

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
        let Some(a) = l_max.checked_add(1) else {
            panic!("SpectralField::num_modes l_max + 1 overflow");
        };
        let Some(b) = l_max.checked_add(2) else {
            panic!("SpectralField::num_modes l_max + 2 overflow");
        };
        let (half_a, other) = if a % 2 == 0 { (a / 2, b) } else { (b / 2, a) };
        let Some(modes) = half_a.checked_mul(other) else {
            panic!("SpectralField::num_modes overflow");
        };
        modes
    }

    #[inline]
    pub const fn mode_idx(l: usize, m: usize) -> usize {
        assert!(m <= l, "SpectralField::mode_idx requires m <= l");
        let Some(lp1) = l.checked_add(1) else {
            panic!("SpectralField::mode_idx l + 1 overflow");
        };
        let (half_a, other) = if l.is_multiple_of(2) { (l / 2, lp1) } else { (lp1 / 2, l) };
        let Some(base) = half_a.checked_mul(other) else {
            panic!("SpectralField::mode_idx base overflow");
        };
        let Some(idx) = base.checked_add(m) else {
            panic!("SpectralField::mode_idx overflow");
        };
        idx
    }

    pub fn zeros(l_max: usize) -> Self {
        let n = Self::num_modes(l_max);
        assert!(
            n <= (isize::MAX as usize) / core::mem::size_of::<f64>(),
            "SpectralField::zeros allocation size overflow"
        );
        Self {
            l_max,
            cos_coeff: vec![0.0; n],
            sin_coeff: vec![0.0; n],
        }
    }

    /// Enforce the exact real-field constraint that all zonal `m = 0` modes have zero imaginary part.
    pub fn enforce_real_m0(&mut self) {
        for l in 0..=self.l_max {
            self.sin_coeff[Self::mode_idx(l, 0)] = 0.0;
        }
    }

    /// Apply exact spherical Laplacian `-l*(l+1) / R^2` in spectral space.
    pub fn apply_spherical_laplacian(&self) -> Self {
        let inv_r2 = 1.0 / (EARTH_RADIUS_M * EARTH_RADIUS_M);
        let mut out = self.clone();
        for l in 0..=self.l_max {
            let factor = -((l as f64) * ((l + 1) as f64)) * inv_r2;
            for m in 0..=l {
                let idx = Self::mode_idx(l, m);
                out.cos_coeff[idx] *= factor;
                out.sin_coeff[idx] = if m == 0 { 0.0 } else { out.sin_coeff[idx] * factor };
            }
        }
        out
    }

    /// Spectral energy spectrum `E(l) = sum_{m=0}^l (c_lm^2 + s_lm^2)`.
    pub fn degree_spectrum(&self) -> Vec<f64> {
        let len = self
            .l_max
            .checked_add(1)
            .expect("SpectralField::degree_spectrum l_max + 1 overflow");
        let mut e = vec![0.0f64; len];
        for (l, slot) in e.iter_mut().enumerate() {
            let mut sum = 0.0;
            for m in 0..=l {
                let idx = Self::mode_idx(l, m);
                let s = if m == 0 { 0.0 } else { self.sin_coeff[idx] };
                sum += self.cos_coeff[idx].powi(2) + s * s;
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
        assert!(
            grid.n_lat >= 1 && grid.n_lon >= 1,
            "SphericalHarmonics requires non-empty LatLonGrid"
        );
        // Strict Nyquist anti-aliasing bound: `2 * l_max + 1 <= n_lon` -> `l_max <= (n_lon - 1) / 2`
        // prevents the `m = n_lon / 2` Nyquist mode where `sin(m * lon_j) == 0` and `cos^2` doubles energy.
        let l_max = l_max
            .min(grid.n_lat.saturating_sub(1))
            .min(grid.n_lon.saturating_sub(1) / 2);
        let n_modes = SpectralField::num_modes(l_max);
        let p_len = grid
            .n_lat
            .checked_mul(n_modes)
            .filter(|&len| len <= (isize::MAX as usize) / core::mem::size_of::<f64>())
            .expect("SphericalHarmonics p_bar size overflow");
        let mut p_bar = vec![0.0f64; p_len];

        for (i, &mu) in grid.sin_lat.iter().enumerate() {
            let row = &mut p_bar[i * n_modes..(i + 1) * n_modes];
            compute_orthonormal_legendre_row(mu, l_max, row);
        }

        let trig_len = l_max
            .checked_add(1)
            .and_then(|m_cnt| m_cnt.checked_mul(grid.n_lon))
            .filter(|&len| len <= (isize::MAX as usize) / core::mem::size_of::<f64>())
            .expect("SphericalHarmonics Fourier table overflow");
        let mut cos_mlon = vec![0.0f64; trig_len];
        let mut sin_mlon = vec![0.0f64; trig_len];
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
        assert_eq!(field.len(), self.grid.num_cells());
        let n_modes = SpectralField::num_modes(self.l_max);

        // Step 1: Real Fourier transform along longitude for each latitude row
        let f_len = self
            .l_max
            .checked_add(1)
            .and_then(|m_cnt| n_lat.checked_mul(m_cnt))
            .expect("SphericalHarmonics::forward Fourier buffer overflow");
        let mut f_cos = vec![0.0f64; f_len];
        let mut f_sin = vec![0.0f64; f_len];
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
                    if m > 0 {
                        spec.sin_coeff[idx] += wp * fs_row[m];
                    }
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
        let mut out = vec![0.0f64; self.grid.num_cells()];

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
                    if m > 0 {
                        fs[m] += p * spec.sin_coeff[idx];
                    }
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

#[inline]
fn unscale_hf(val: f64, scales: u32) -> f64 {
    match scales {
        0 => val,
        1 => val * HF_SCALE_DOWN,
        _ => 0.0,
    }
}

/// Holmes & Featherstone (2002) underflow-protected 3-term recurrence for orthonormal Associated
/// Legendre Polynomials `P_bar_l^m(mu)` satisfying `integral_{-1}^1 [P_bar_l^m(mu)]^2 dmu = 1`
/// even at high spectral truncations ($T170$–$T511+$) near the Gaussian polar rings.
fn compute_orthonormal_legendre_row(mu: f64, l_max: usize, out: &mut [f64]) {
    let sin_th = (1.0 - mu * mu).max(0.0).sqrt();

    let mut pmm_scaled = core::f64::consts::FRAC_1_SQRT_2;
    let mut pmm_scales: u32 = 0;

    for m in 0..=l_max {
        if m > 0 {
            let fac = ((2.0 * m as f64 + 1.0) / (2.0 * m as f64)).sqrt();
            pmm_scaled *= fac * sin_th;
            if pmm_scaled != 0.0 && pmm_scaled.abs() < HF_SCALE_DOWN {
                pmm_scaled *= HF_SCALE_UP;
                pmm_scales += 1;
            }
        }

        let mut cur_scales = pmm_scales;
        let mut p_prev2 = pmm_scaled;
        out[SpectralField::mode_idx(m, m)] = unscale_hf(p_prev2, cur_scales);

        if m < l_max {
            let fac = (2.0 * m as f64 + 3.0).sqrt();
            let mut p_prev1 = fac * mu * p_prev2;
            if cur_scales > 0 && p_prev1.abs() >= HF_SCALE_UP {
                p_prev1 *= HF_SCALE_DOWN;
                p_prev2 *= HF_SCALE_DOWN;
                cur_scales -= 1;
            }
            out[SpectralField::mode_idx(m + 1, m)] = unscale_hf(p_prev1, cur_scales);

            let mf = m as f64;
            for l in (m + 2)..=l_max {
                let lf = l as f64;
                let a = ((4.0 * lf * lf - 1.0) / (lf * lf - mf * mf)).sqrt();
                let b = ((2.0 * lf + 1.0) * ((lf - 1.0).powi(2) - mf * mf)
                    / ((2.0 * lf - 3.0) * (lf * lf - mf * mf)))
                .sqrt();
                let mut p_curr = a * mu * p_prev1 - b * p_prev2;
                if cur_scales > 0 && p_curr.abs() >= HF_SCALE_UP {
                    p_curr *= HF_SCALE_DOWN;
                    p_prev1 *= HF_SCALE_DOWN;
                    cur_scales -= 1;
                }
                out[SpectralField::mode_idx(l, m)] = unscale_hf(p_curr, cur_scales);
                p_prev2 = p_prev1;
                p_prev1 = p_curr;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sht_roundtrips_bandlimited_field_and_guards_nyquist_mode() {
        let grid = LatLonGrid::gaussian(16, 32);
        // Requesting l_max = 16 (= n_lon / 2 Nyquist) must clamp cleanly to 15 = (32 - 1) / 2!
        let sht = SphericalHarmonics::new(grid, 16);
        assert_eq!(sht.l_max, 15);

        let mut spec_true = SpectralField::zeros(sht.l_max);
        spec_true.cos_coeff[SpectralField::mode_idx(0, 0)] = 2.5;
        spec_true.cos_coeff[SpectralField::mode_idx(3, 2)] = -1.2;
        spec_true.sin_coeff[SpectralField::mode_idx(4, 4)] = 0.85;
        spec_true.cos_coeff[SpectralField::mode_idx(15, 15)] = 0.4;
        spec_true.sin_coeff[SpectralField::mode_idx(15, 15)] = -0.3;

        let phys = sht.inverse(&spec_true);
        let spec_rec = sht.forward(&phys);

        let max_err = spec_true
            .cos_coeff
            .iter()
            .zip(spec_rec.cos_coeff.iter())
            .chain(spec_true.sin_coeff.iter().zip(spec_rec.sin_coeff.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, |acc, x| {
                if acc.is_nan() || x.is_nan() {
                    f64::NAN
                } else {
                    acc.max(x)
                }
            });
        assert!(max_err < 1e-12, "SHT roundtrip max_err={max_err:.3e}");
    }

    #[test]
    fn holmes_featherstone_prevents_t220_high_order_legendre_underflow() {
        // At l_max = 220 on a 224-lat Gaussian grid, near-polar sin(theta) ~ 0.01, so sin^200(theta) ~ 1e-400
        // underflows naive IEEE-754 f64 to 0.0. Verify Gauss-Legendre orthonormality integral = 1.0!
        let grid = LatLonGrid::gaussian(224, 16);
        let l_max = 220usize;
        let n_modes = SpectralField::num_modes(l_max);
        let target_idx = SpectralField::mode_idx(220, 200);
        let mut row = vec![0.0f64; n_modes];
        let mut integral = 0.0f64;
        for (i, &mu) in grid.sin_lat.iter().enumerate() {
            compute_orthonormal_legendre_row(mu, l_max, &mut row);
            let p = row[target_idx];
            assert!(p.is_finite());
            integral += grid.gauss_weights[i] * p * p;
        }
        assert!(
            (integral - 1.0).abs() < 1e-10,
            "T220 (l=220, m=200) Legendre norm integral={integral} (expected 1.0)"
        );
    }
}
