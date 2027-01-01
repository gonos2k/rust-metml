//! Trainable Spherical Fourier Neural Operator (`SfnoForecaster`, FourCastNet v2 style)
//! with exact spectral adjoint backpropagation and physics-informed mass conservation.

use crate::grid::{anomaly_correlation_acc_repro, area_weighted_rmse_repro, LatLonGrid};
use crate::physics::{mass_conserving_mse_loss_and_grad, PhysicsLossReport};
use crate::sht::{SpectralField, SphericalHarmonics};
use axiom_core::AxiomResult;

/// Per-step telemetry from `SfnoForecaster::train_step`.
#[derive(Debug, Clone, Copy)]
pub struct SfnoStepMetrics {
    pub loss: PhysicsLossReport,
    pub rmse: f64,
    pub acc: f64,
}

/// Pure-Rust Spherical Fourier Neural Operator for global atmospheric state prediction.
///
/// Learns complex-valued rotational spectral multipliers `(w_re[l,m], w_im[l,m])` per harmonic mode
/// plus a residual skip weight `skip_w`, enabling exact phase propagation & damping on the sphere:
/// `c'_cos = w_re * c_cos - w_im * c_sin`, `c'_sin = w_im * c_cos + w_re * c_sin`.
#[derive(Debug, Clone)]
pub struct SfnoForecaster {
    pub sht: SphericalHarmonics,
    pub w_re: Vec<f64>,
    pub w_im: Vec<f64>,
    pub skip_w: f64,
}

impl SfnoForecaster {
    pub fn new(grid: LatLonGrid, l_max: usize) -> Self {
        let sht = SphericalHarmonics::new(grid, l_max);
        let n_modes = SpectralField::num_modes(sht.l_max);
        Self {
            sht,
            w_re: vec![0.5; n_modes],
            w_im: vec![0.0; n_modes],
            skip_w: 0.5,
        }
    }

    pub fn param_count(&self) -> usize {
        self.w_re.len() + self.w_im.len() + 1
    }

    /// Forward forecast step: `x_{t+dt} = skip_w * x_t + ISHT(W * SHT(x_t))`.
    pub fn forward(&self, x: &[f64]) -> Vec<f64> {
        let spec_in = self.sht.forward(x);
        let mut spec_out = SpectralField::zeros(self.sht.l_max);
        for idx in 0..self.w_re.len() {
            let cr = spec_in.cos_coeff[idx];
            let ci = spec_in.sin_coeff[idx];
            spec_out.cos_coeff[idx] = self.w_re[idx] * cr - self.w_im[idx] * ci;
            spec_out.sin_coeff[idx] = self.w_im[idx] * cr + self.w_re[idx] * ci;
        }
        let spectral_part = self.sht.inverse(&spec_out);
        spectral_part
            .iter()
            .zip(x.iter())
            .map(|(&sp, &xi)| sp + self.skip_w * xi)
            .collect()
    }

    /// One exact adjoint-SHT gradient descent step minimizing `Area-MSE + lambda_mass * MassDrift^2`.
    pub fn train_step(
        &mut self,
        x_t: &[f64],
        y_next: &[f64],
        climatology: &[f64],
        lr: f64,
        lambda_mass: f64,
    ) -> AxiomResult<SfnoStepMetrics> {
        let spec_in = self.sht.forward(x_t);
        let mut spec_out = SpectralField::zeros(self.sht.l_max);
        for idx in 0..self.w_re.len() {
            let cr = spec_in.cos_coeff[idx];
            let ci = spec_in.sin_coeff[idx];
            spec_out.cos_coeff[idx] = self.w_re[idx] * cr - self.w_im[idx] * ci;
            spec_out.sin_coeff[idx] = self.w_im[idx] * cr + self.w_re[idx] * ci;
        }
        let spectral_part = self.sht.inverse(&spec_out);
        let pred: Vec<f64> = spectral_part
            .iter()
            .zip(x_t.iter())
            .map(|(&sp, &xi)| sp + self.skip_w * xi)
            .collect();

        let (loss, grad_pred) =
            mass_conserving_mse_loss_and_grad(&self.sht.grid, &pred, y_next, x_t, lambda_mass)?;
        let rmse = area_weighted_rmse_repro(&self.sht.grid, &pred, y_next)?;
        let acc = anomaly_correlation_acc_repro(&self.sht.grid, &pred, y_next, climatology)?;

        // Convert physical gradient `dL/dpred` to area-normalized spectral adjoint:
        // Since `cell_weight = w_i / (2 * n_lon)` while SHT integrates `w_i * (2*pi / n_lon)`,
        // dividing by `cell_weights` cancels the quadrature weight so `forward(grad_pred / cell_weights)`
        // equals `(4 * pi) * ISHT^T(grad_pred)`!
        let inv_4pi = 1.0 / (4.0 * core::f64::consts::PI);
        let adj_grid: Vec<f64> = grad_pred
            .iter()
            .zip(self.sht.grid.cell_weights.iter())
            .map(|(&g, &cw)| g / cw * inv_4pi)
            .collect();
        let grad_spec = self.sht.forward(&adj_grid);

        let mut x_energy = 0.0;
        let mut grad_skip = 0.0;
        for (&g, &xi) in grad_pred.iter().zip(x_t.iter()) {
            grad_skip += g * xi;
            x_energy += xi * xi;
        }
        let skip_damp = 1.0 + lambda_mass;
        self.skip_w -=
            (lr * 0.25) * grad_skip / ((x_energy / (x_t.len() as f64) + 1e-4) * skip_damp);

        // Spectral energy preconditioning (mirrors Adam/SFNO mode-wise conditioning for l^-3 spectra)
        for idx in 0..self.w_re.len() {
            let cr = spec_in.cos_coeff[idx];
            let ci = spec_in.sin_coeff[idx];
            let mode_power = cr * cr + ci * ci;
            if mode_power < 1e-16 {
                continue;
            }
            let gr = grad_spec.cos_coeff[idx];
            let gi = grad_spec.sin_coeff[idx];
            let d_wre = gr * cr + gi * ci;
            let d_wim = -gr * ci + gi * cr;
            let dc_damp = if idx == 0 { 1.0 + lambda_mass } else { 1.0 };
            let precond = 1.0 / ((mode_power + 1e-6) * dc_damp);
            self.w_re[idx] -= lr * d_wre * precond;
            self.w_im[idx] -= lr * d_wim * precond;
        }

        Ok(SfnoStepMetrics { loss, rmse, acc })
    }
}

/// Telemetry for coupled multi-variable / multi-level 3D `MultiChannelSfno` training.
#[derive(Debug, Clone)]
pub struct MultiChannelSfnoMetrics {
    pub mean_total_loss: f64,
    pub mean_rmse: f64,
    pub mean_acc: f64,
    pub max_mass_drift: f64,
    pub channel_rmse: Vec<f64>,
    pub channel_acc: Vec<f64>,
}

/// Coupled Multi-Channel 3D Spherical Fourier Neural Operator (`[C, n_lat, n_lon]`).
///
/// Models cross-variable & baroclinic vertical coupling (e.g., `[Z500, T850, U850]`):
/// - Complex spectral cross-channel mixing `W[mode, c_out, c_in]` across all harmonic modes `(l, m)`
/// - Physical-space `1x1` cross-channel residual mixing `V_skip[c_out, c_in]`
/// - Multi-step autoregressive trajectory rollout (`rollout`)
#[derive(Debug, Clone)]
pub struct MultiChannelSfno {
    pub sht: SphericalHarmonics,
    pub channels: usize,
    /// Layout: `[mode * C * C + c_out * C + c_in]`.
    pub w_re: Vec<f64>,
    /// Layout: `[mode * C * C + c_out * C + c_in]`.
    pub w_im: Vec<f64>,
    /// Layout: `[c_out * C + c_in]`.
    pub v_skip: Vec<f64>,
}

impl MultiChannelSfno {
    pub fn new(grid: LatLonGrid, channels: usize, l_max: usize) -> AxiomResult<Self> {
        if channels == 0 {
            return Err(axiom_core::AxiomError::InvalidArgument(
                "MultiChannelSfno requires channels >= 1".to_string(),
            ));
        }
        let sht = SphericalHarmonics::new(grid, l_max);
        let n_modes = SpectralField::num_modes(sht.l_max);
        let c2 = channels * channels;
        let mut w_re = vec![0.0f64; n_modes * c2];
        let w_im = vec![0.0f64; n_modes * c2];
        let mut v_skip = vec![0.0f64; c2];
        for c in 0..channels {
            v_skip[c * channels + c] = 0.5;
            for m in 0..n_modes {
                w_re[m * c2 + c * channels + c] = 0.5;
            }
        }
        Ok(Self {
            sht,
            channels,
            w_re,
            w_im,
            v_skip,
        })
    }

    pub fn param_count(&self) -> usize {
        self.w_re.len() + self.w_im.len() + self.v_skip.len()
    }

    /// Forward step mapping `[C, n_lat, n_lon]` at `t` -> `[C, n_lat, n_lon]` at `t + dt`.
    pub fn forward(&self, x: &[f64]) -> AxiomResult<Vec<f64>> {
        let n_cells = self.sht.grid.num_cells();
        if x.len() != self.channels * n_cells {
            return Err(axiom_core::AxiomError::ShapeMismatch {
                expected: vec![self.channels, self.sht.grid.n_lat, self.sht.grid.n_lon],
                actual: vec![x.len()],
            });
        }
        let c = self.channels;
        let c2 = c * c;
        let n_modes = SpectralField::num_modes(self.sht.l_max);

        let specs_in: Vec<SpectralField> = (0..c)
            .map(|ch| self.sht.forward(&x[ch * n_cells..(ch + 1) * n_cells]))
            .collect();

        let mut out = vec![0.0f64; c * n_cells];
        for co in 0..c {
            let mut spec_out = SpectralField::zeros(self.sht.l_max);
            for mode in 0..n_modes {
                let base = mode * c2 + co * c;
                let mut acc_re = 0.0;
                let mut acc_im = 0.0;
                for (ci, sin_c) in specs_in.iter().enumerate() {
                    let wr = self.w_re[base + ci];
                    let wi = self.w_im[base + ci];
                    let xr = sin_c.cos_coeff[mode];
                    let xi = sin_c.sin_coeff[mode];
                    acc_re += wr * xr - wi * xi;
                    acc_im += wi * xr + wr * xi;
                }
                spec_out.cos_coeff[mode] = acc_re;
                spec_out.sin_coeff[mode] = acc_im;
            }
            let spatial_spec = self.sht.inverse(&spec_out);
            let out_slice = &mut out[co * n_cells..(co + 1) * n_cells];
            out_slice.copy_from_slice(&spatial_spec);
            for ci in 0..c {
                let v = self.v_skip[co * c + ci];
                if v != 0.0 {
                    let x_slice = &x[ci * n_cells..(ci + 1) * n_cells];
                    for i in 0..n_cells {
                        out_slice[i] += v * x_slice[i];
                    }
                }
            }
        }
        Ok(out)
    }

    /// Multi-step autoregressive rollout returning `lead_steps` forecast states `[t+1, ..., t+lead_steps]`.
    pub fn rollout(&self, x0: &[f64], lead_steps: usize) -> AxiomResult<Vec<Vec<f64>>> {
        let mut traj = Vec::with_capacity(lead_steps);
        let mut cur = x0.to_vec();
        for _ in 0..lead_steps {
            cur = self.forward(&cur)?;
            traj.push(cur.clone());
        }
        Ok(traj)
    }

    /// Exact coupled multi-channel spectral + spatial adjoint step with per-channel mass conservation.
    pub fn train_step(
        &mut self,
        x_t: &[f64],
        y_next: &[f64],
        climatology: &[f64],
        lr: f64,
        lambda_mass: f64,
    ) -> AxiomResult<MultiChannelSfnoMetrics> {
        let n_cells = self.sht.grid.num_cells();
        let c = self.channels;
        if x_t.len() != c * n_cells || y_next.len() != c * n_cells || climatology.len() != c * n_cells
        {
            return Err(axiom_core::AxiomError::ShapeMismatch {
                expected: vec![c, self.sht.grid.n_lat, self.sht.grid.n_lon],
                actual: vec![x_t.len()],
            });
        }

        let c2 = c * c;
        let n_modes = SpectralField::num_modes(self.sht.l_max);
        let specs_in: Vec<SpectralField> = (0..c)
            .map(|ch| self.sht.forward(&x_t[ch * n_cells..(ch + 1) * n_cells]))
            .collect();
        let pred = self.forward(x_t)?;

        let inv_4pi = 1.0 / (4.0 * core::f64::consts::PI);
        let mut grad_specs_out = Vec::with_capacity(c);
        let mut grad_preds = Vec::with_capacity(c);
        let mut channel_rmse = Vec::with_capacity(c);
        let mut channel_acc = Vec::with_capacity(c);
        let mut sum_loss = 0.0;
        let mut max_mass_drift = 0.0f64;

        for co in 0..c {
            let p_c = &pred[co * n_cells..(co + 1) * n_cells];
            let y_c = &y_next[co * n_cells..(co + 1) * n_cells];
            let x_c = &x_t[co * n_cells..(co + 1) * n_cells];
            let cl_c = &climatology[co * n_cells..(co + 1) * n_cells];
            let (rep, gp) =
                mass_conserving_mse_loss_and_grad(&self.sht.grid, p_c, y_c, x_c, lambda_mass)?;
            let rmse = area_weighted_rmse_repro(&self.sht.grid, p_c, y_c)?;
            let acc = anomaly_correlation_acc_repro(&self.sht.grid, p_c, y_c, cl_c)?;
            sum_loss += rep.total_loss;
            max_mass_drift = max_mass_drift.max(rep.mass_drift_abs);
            channel_rmse.push(rmse);
            channel_acc.push(acc);

            let adj_grid: Vec<f64> = gp
                .iter()
                .zip(self.sht.grid.cell_weights.iter())
                .map(|(&g, &cw)| g / cw * inv_4pi)
                .collect();
            grad_specs_out.push(self.sht.forward(&adj_grid));
            grad_preds.push(gp);
        }

        // Update 1x1 physical-space cross-channel skip matrix V_skip
        let mut chan_energy = vec![0.0f64; c];
        for ci in 0..c {
            let xs = &x_t[ci * n_cells..(ci + 1) * n_cells];
            chan_energy[ci] = xs.iter().map(|v| v * v).sum::<f64>() / (n_cells as f64) + 1e-4;
        }
        let total_spatial_energy: f64 = chan_energy.iter().sum();
        let skip_damp = 1.0 + lambda_mass;
        for co in 0..c {
            let gp = &grad_preds[co];
            for ci in 0..c {
                let xs = &x_t[ci * n_cells..(ci + 1) * n_cells];
                let g_v: f64 = gp.iter().zip(xs.iter()).map(|(&g, &x)| g * x).sum();
                self.v_skip[co * c + ci] -= (lr * 0.2) * g_v / (total_spatial_energy * skip_damp);
            }
        }

        // Update cross-channel complex spectral weights W[mode, co, ci] with total mode-power preconditioning
        for mode in 0..n_modes {
            let total_power: f64 = specs_in
                .iter()
                .map(|s| s.cos_coeff[mode].powi(2) + s.sin_coeff[mode].powi(2))
                .sum();
            if total_power < 1e-16 {
                continue;
            }
            let dc_damp = if mode == 0 { 1.0 + lambda_mass } else { 1.0 };
            let precond = 1.0 / ((total_power + 1e-6) * dc_damp);

            for (co, g_spec) in grad_specs_out.iter().enumerate() {
                let gr = g_spec.cos_coeff[mode];
                let gi = g_spec.sin_coeff[mode];
                let base = mode * c2 + co * c;
                for (ci, x_spec) in specs_in.iter().enumerate() {
                    let xr = x_spec.cos_coeff[mode];
                    let xi = x_spec.sin_coeff[mode];
                    let d_wre = gr * xr + gi * xi;
                    let d_wim = -gr * xi + gi * xr;
                    self.w_re[base + ci] -= lr * d_wre * precond;
                    self.w_im[base + ci] -= lr * d_wim * precond;
                }
            }
        }

        let inv_c = 1.0 / (c as f64);
        Ok(MultiChannelSfnoMetrics {
            mean_total_loss: sum_loss * inv_c,
            mean_rmse: channel_rmse.iter().sum::<f64>() * inv_c,
            mean_acc: channel_acc.iter().sum::<f64>() * inv_c,
            max_mass_drift,
            channel_rmse,
            channel_acc,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::rossby_haurwitz_wave;

    #[test]
    fn sfno_learns_rossby_wave_phase_propagation_with_mass_conservation() {
        let grid = LatLonGrid::gaussian(12, 24);
        let x0 = rossby_haurwitz_wave(&grid, 0.0, 4);
        let y1 = rossby_haurwitz_wave(&grid, 0.25, 4); // Eastward Rossby phase shift
        let climo = vec![0.0; grid.num_cells()];

        let mut sfno = SfnoForecaster::new(grid, 8);
        let first = sfno.train_step(&x0, &y1, &climo, 0.8, 2.0).unwrap();
        let mut last = first;
        for _ in 0..80 {
            last = sfno.train_step(&x0, &y1, &climo, 0.8, 2.0).unwrap();
        }
        assert!(last.rmse < first.rmse * 0.01, "rmse {} -> {}", first.rmse, last.rmse);
        assert!(last.acc > 0.9999, "acc={}", last.acc);
        assert!(last.loss.mass_drift_abs < 1e-5, "mass_drift={}", last.loss.mass_drift_abs);
    }

    #[test]
    fn multichannel_sfno_learns_coupled_3var_baroclinic_evolution_and_rolls_out() {
        let grid = LatLonGrid::gaussian(12, 24);
        let n = grid.num_cells();
        // 3 coupled atmospheric channels: [Z500, T850, U850] with cross-channel baroclinic coupling
        let z0 = rossby_haurwitz_wave(&grid, 0.0, 4);
        let t0 = rossby_haurwitz_wave(&grid, 0.3, 3);
        let u0 = rossby_haurwitz_wave(&grid, -0.2, 2);

        let z1_pure = rossby_haurwitz_wave(&grid, 0.20, 4);
        let t1_pure = rossby_haurwitz_wave(&grid, 0.45, 3);
        let u1_pure = rossby_haurwitz_wave(&grid, -0.05, 2);
        // Inject 15% baroclinic thermal-geopotential cross-coupling
        let z1: Vec<f64> = z1_pure
            .iter()
            .zip(t0.iter())
            .map(|(&z, &t)| 0.85 * z + 0.15 * t)
            .collect();

        let mut x_in = Vec::with_capacity(3 * n);
        x_in.extend_from_slice(&z0);
        x_in.extend_from_slice(&t0);
        x_in.extend_from_slice(&u0);

        let mut y_out = Vec::with_capacity(3 * n);
        y_out.extend_from_slice(&z1);
        y_out.extend_from_slice(&t1_pure);
        y_out.extend_from_slice(&u1_pure);

        let climo = vec![0.0; 3 * n];
        let mut mc_sfno = MultiChannelSfno::new(grid, 3, 8).unwrap();
        let first = mc_sfno.train_step(&x_in, &y_out, &climo, 0.8, 2.0).unwrap();
        let mut last = first.clone();
        for _ in 0..90 {
            last = mc_sfno.train_step(&x_in, &y_out, &climo, 0.8, 2.0).unwrap();
        }
        assert!(
            last.mean_rmse < first.mean_rmse * 0.02,
            "3-channel RMSE {} -> {}",
            first.mean_rmse,
            last.mean_rmse
        );
        assert!(last.mean_acc > 0.9995, "mean_acc={}", last.mean_acc);
        assert!(last.max_mass_drift < 1e-4, "max_mass_drift={}", last.max_mass_drift);

        let rollout = mc_sfno.rollout(&x_in, 4).unwrap();
        assert_eq!(rollout.len(), 4);
        assert!(rollout[3].iter().all(|v| v.is_finite()));
    }
}
