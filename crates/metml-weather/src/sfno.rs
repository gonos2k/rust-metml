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
        self.skip_w -= (lr * 0.25) * grad_skip / (x_energy / (x_t.len() as f64) + 1e-4);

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
}
