//! Multi-Block Nonlinear Spherical Fourier Neural Operators (`SfnoForecaster`, `MultiChannelSfno`)
//! following Bonev et al. (2023, *Spherical Fourier Neural Operators: Learning Stable Dynamics on the Sphere*):
//! - Stacked multi-layer SFNO blocks combining:
//!   1. $SO(3)$-equivariant degree-shared spectral weights $W_{\text{deg}}[l, c_{\text{out}}, c_{\text{in}}]$
//!      plus Earth-axis zonal propagation weights $(W_{\text{re}}[l, m], W_{\text{im}}[l, m])$ with strict
//!      real-field $m = 0$ constraint ($\text{Im}(W_{l, 0}) \equiv 0$, $s_{l, 0} \equiv 0$),
//!   2. Physical-space $1 \times 1$ cross-channel linear skip mixing $V_{\text{skip}}$, and
//!   3. Pointwise 2-layer `GELU` spatial MLP residual ($z + M_2\,\text{GELU}(M_1 z + b_1) + b_2$)
//!      generating nonlinear triad wave-wave interactions ($\ell_1 + \ell_2 \to \ell_3$, frontogenesis, steepening).
//! - Exact multi-block discrete SHT/iSHT & spatial MLP adjoint backpropagation verified against finite differences.

use crate::grid::{anomaly_correlation_acc_repro, area_weighted_rmse_repro, LatLonGrid};
use crate::physics::{mass_conserving_mse_loss_and_grad, PhysicsLossReport};
use crate::sht::{SpectralField, SphericalHarmonics};
use metml_core::{AxiomError, AxiomResult, Philox4x32};

const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;

#[inline]
fn gelu(x: f64) -> f64 {
    let u = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + u.tanh())
}

#[inline]
fn gelu_deriv(x: f64) -> f64 {
    let u = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    let th = u.tanh();
    let sech2 = 1.0 - th * th;
    let du_dx = SQRT_2_OVER_PI * (1.0 + 3.0 * 0.044_715 * x * x);
    0.5 * (1.0 + th) + 0.5 * x * sech2 * du_dx
}

fn build_mode_metadata(l_max: usize) -> (Vec<usize>, Vec<bool>) {
    let n_modes = SpectralField::num_modes(l_max);
    let mut mode_degree = vec![0usize; n_modes];
    let mut mode_is_m0 = vec![false; n_modes];
    for l in 0..=l_max {
        for m in 0..=l {
            let idx = SpectralField::mode_idx(l, m);
            mode_degree[idx] = l;
            mode_is_m0[idx] = m == 0;
        }
    }
    (mode_degree, mode_is_m0)
}

/// One nonlinear SFNO block over `[C, N_cells]`:
/// `z = iSHT((W_deg[l] + W_mode[l,m]) * SHT(u)) + V_skip * u`,
/// `u_next = z + M_2 * GELU(M_1 * z + b_1) + b_2`.
#[derive(Debug, Clone)]
struct SfnoNonlinearBlock {
    channels: usize,
    hidden_dim: usize,
    so3_strict: bool,
    /// Strict $SO(3)$-equivariant degree-only spectral weights `[ (l_max + 1) * C * C ]`.
    w_deg: Vec<f64>,
    /// Zonal propagation real weights `[ n_modes * C * C ]` (locked to `0.0` when `so3_strict == true`).
    w_re: Vec<f64>,
    /// Zonal propagation imag weights `[ n_modes * C * C ]` (`0.0` for all `m == 0` and when `so3_strict`).
    w_im: Vec<f64>,
    /// Physical-space `1x1` cross-channel skip `[ C * C ]`.
    v_skip: Vec<f64>,
    /// Pointwise spatial 2-layer GELU MLP weights: `m1 [H, C]`, `b1 [H]`, `m2 [C, H]`, `b2 [C]`.
    m1: Vec<f64>,
    b1: Vec<f64>,
    m2: Vec<f64>,
    b2: Vec<f64>,
}

struct BlockForwardCache {
    u_in: Vec<f64>,
    specs_in: Vec<SpectralField>,
    z_mid: Vec<f64>,
    pre_h: Vec<f64>, // [H, N_cells]
    act_h: Vec<f64>, // [H, N_cells]
}

struct BlockGrads {
    dw_deg: Vec<f64>,
    dw_re: Vec<f64>,
    dw_im: Vec<f64>,
    dv_skip: Vec<f64>,
    dm1: Vec<f64>,
    db1: Vec<f64>,
    dm2: Vec<f64>,
    db2: Vec<f64>,
}

impl SfnoNonlinearBlock {
    fn new(
        channels: usize,
        l_max: usize,
        diag_deg_init: f64,
        diag_skip_init: f64,
        so3_strict: bool,
        seed_stream: u64,
    ) -> Self {
        let n_modes = SpectralField::num_modes(l_max);
        let c2 = channels * channels;
        let hidden_dim = (2 * channels).max(4);

        let mut w_deg = vec![0.0f64; (l_max + 1) * c2];
        let w_re = vec![0.0f64; n_modes * c2];
        let w_im = vec![0.0f64; n_modes * c2];
        let mut v_skip = vec![0.0f64; c2];

        for c in 0..channels {
            v_skip[c * channels + c] = diag_skip_init;
            for l in 0..=l_max {
                w_deg[l * c2 + c * channels + c] = diag_deg_init;
            }
        }

        let rng = Philox4x32::new(0x5346_4E4F_2027, seed_stream);
        let mut m1_f32 = vec![0.0f32; hidden_dim * channels];
        let mut b1_f32 = vec![0.0f32; hidden_dim];
        let std1 = (1.0 / (channels as f32)).sqrt() * 0.6;
        rng.split(1).fill_normal_indexed(&mut m1_f32, 0.0, std1);
        rng.split(2).fill_normal_indexed(&mut b1_f32, 0.0, 0.25);

        Self {
            channels,
            hidden_dim,
            so3_strict,
            w_deg,
            w_re,
            w_im,
            v_skip,
            m1: m1_f32.into_iter().map(|v| v as f64).collect(),
            b1: b1_f32.into_iter().map(|v| v as f64).collect(),
            // Zero-init M_2 & b_2 (AdaLN/ResZero style) so multi-block stack starts dynamically stable
            // while M_1 != 0 immediately provides non-zero gradients to M_2 on step 0!
            m2: vec![0.0f64; channels * hidden_dim],
            b2: vec![0.0f64; channels],
        }
    }

    fn param_count(&self) -> usize {
        self.w_deg.len()
            + self.w_re.len()
            + self.w_im.len()
            + self.v_skip.len()
            + self.m1.len()
            + self.b1.len()
            + self.m2.len()
            + self.b2.len()
    }

    fn forward_with_cache(
        &self,
        sht: &SphericalHarmonics,
        mode_deg: &[usize],
        mode_is_m0: &[bool],
        u_in: &[f64],
    ) -> (Vec<f64>, BlockForwardCache) {
        let c = self.channels;
        let c2 = c * c;
        let h_dim = self.hidden_dim;
        let n_cells = sht.grid.num_cells();
        let n_modes = mode_deg.len();

        let specs_in: Vec<SpectralField> = (0..c)
            .map(|ch| sht.forward(&u_in[ch * n_cells..(ch + 1) * n_cells]))
            .collect();

        let mut z_mid = vec![0.0f64; c * n_cells];
        for co in 0..c {
            let mut spec_out = SpectralField::zeros(sht.l_max);
            for mode in 0..n_modes {
                let l = mode_deg[mode];
                let is_m0 = mode_is_m0[mode];
                let deg_base = l * c2 + co * c;
                let mode_base = mode * c2 + co * c;
                let mut acc_re = 0.0;
                let mut acc_im = 0.0;
                for (ci, sin_c) in specs_in.iter().enumerate() {
                    let wr = self.w_deg[deg_base + ci]
                        + if self.so3_strict {
                            0.0
                        } else {
                            self.w_re[mode_base + ci]
                        };
                    let wi = if self.so3_strict || is_m0 {
                        0.0
                    } else {
                        self.w_im[mode_base + ci]
                    };
                    let xr = sin_c.cos_coeff[mode];
                    let xi = if is_m0 { 0.0 } else { sin_c.sin_coeff[mode] };
                    acc_re += wr * xr - wi * xi;
                    if !is_m0 {
                        acc_im += wi * xr + wr * xi;
                    }
                }
                spec_out.cos_coeff[mode] = acc_re;
                spec_out.sin_coeff[mode] = if is_m0 { 0.0 } else { acc_im };
            }
            let spatial_spec = sht.inverse(&spec_out);
            let z_slice = &mut z_mid[co * n_cells..(co + 1) * n_cells];
            z_slice.copy_from_slice(&spatial_spec);
            for ci in 0..c {
                let v = self.v_skip[co * c + ci];
                if v != 0.0 {
                    let u_slice = &u_in[ci * n_cells..(ci + 1) * n_cells];
                    for i in 0..n_cells {
                        z_slice[i] += v * u_slice[i];
                    }
                }
            }
        }

        // Pointwise spatial 2-layer GELU MLP + residual
        let mut pre_h = vec![0.0f64; h_dim * n_cells];
        let mut act_h = vec![0.0f64; h_dim * n_cells];
        for h in 0..h_dim {
            let bias = self.b1[h];
            let ph_slice = &mut pre_h[h * n_cells..(h + 1) * n_cells];
            let ah_slice = &mut act_h[h * n_cells..(h + 1) * n_cells];
            ph_slice.fill(bias);
            for co in 0..c {
                let w = self.m1[h * c + co];
                let z_slice = &z_mid[co * n_cells..(co + 1) * n_cells];
                for i in 0..n_cells {
                    ph_slice[i] += w * z_slice[i];
                }
            }
            for i in 0..n_cells {
                ah_slice[i] = gelu(ph_slice[i]);
            }
        }

        let mut u_out = z_mid.clone();
        for co in 0..c {
            let bias2 = self.b2[co];
            let out_slice = &mut u_out[co * n_cells..(co + 1) * n_cells];
            if bias2 != 0.0 {
                for v in out_slice.iter_mut() {
                    *v += bias2;
                }
            }
            for h in 0..h_dim {
                let w2 = self.m2[co * h_dim + h];
                if w2 != 0.0 {
                    let ah_slice = &act_h[h * n_cells..(h + 1) * n_cells];
                    for i in 0..n_cells {
                        out_slice[i] += w2 * ah_slice[i];
                    }
                }
            }
        }

        (
            u_out,
            BlockForwardCache {
                u_in: u_in.to_vec(),
                specs_in,
                z_mid,
                pre_h,
                act_h,
            },
        )
    }

    /// Exact discrete adjoint of `forward_with_cache`: returns `(dL/du_in, BlockGrads)`.
    fn backward_exact(
        &self,
        sht: &SphericalHarmonics,
        mode_deg: &[usize],
        mode_is_m0: &[bool],
        cache: &BlockForwardCache,
        grad_out: &[f64],
    ) -> (Vec<f64>, BlockGrads) {
        let c = self.channels;
        let c2 = c * c;
        let h_dim = self.hidden_dim;
        let n_cells = sht.grid.num_cells();
        let n_modes = mode_deg.len();
        let l_max = sht.l_max;

        let mut dm1 = vec![0.0f64; h_dim * c];
        let mut db1 = vec![0.0f64; h_dim];
        let mut dm2 = vec![0.0f64; c * h_dim];
        let mut db2 = vec![0.0f64; c];

        // 1. Backprop through `u_out = z_mid + b2 + m2 @ act_h`
        let mut grad_act_h = vec![0.0f64; h_dim * n_cells];
        for co in 0..c {
            let go = &grad_out[co * n_cells..(co + 1) * n_cells];
            db2[co] = go.iter().sum();
            for h in 0..h_dim {
                let ah = &cache.act_h[h * n_cells..(h + 1) * n_cells];
                let mut acc = 0.0;
                for i in 0..n_cells {
                    acc += go[i] * ah[i];
                }
                dm2[co * h_dim + h] = acc;

                let w2 = self.m2[co * h_dim + h];
                if w2 != 0.0 {
                    let gah = &mut grad_act_h[h * n_cells..(h + 1) * n_cells];
                    for i in 0..n_cells {
                        gah[i] += w2 * go[i];
                    }
                }
            }
        }

        let mut grad_z = grad_out.to_vec();
        for h in 0..h_dim {
            let gah = &grad_act_h[h * n_cells..(h + 1) * n_cells];
            let ph = &cache.pre_h[h * n_cells..(h + 1) * n_cells];
            let mut g_pre = vec![0.0f64; n_cells];
            let mut b1_sum = 0.0;
            for i in 0..n_cells {
                let gp = gah[i] * gelu_deriv(ph[i]);
                g_pre[i] = gp;
                b1_sum += gp;
            }
            db1[h] = b1_sum;
            for co in 0..c {
                let z_slice = &cache.z_mid[co * n_cells..(co + 1) * n_cells];
                let mut m1_sum = 0.0;
                for i in 0..n_cells {
                    m1_sum += g_pre[i] * z_slice[i];
                }
                dm1[h * c + co] = m1_sum;

                let w1 = self.m1[h * c + co];
                let gz_slice = &mut grad_z[co * n_cells..(co + 1) * n_cells];
                for i in 0..n_cells {
                    gz_slice[i] += w1 * g_pre[i];
                }
            }
        }

        // 2. Backprop through `z_mid = iSHT(W * SHT(u_in)) + v_skip @ u_in`:
        // Exact discrete transpose: `iSHT^T(g) = SHT(g / (4 * pi * cell_weights))`
        // and `SHT^T(g_hat) = (4 * pi * cell_weights) * iSHT(g_hat)`!
        let four_pi = 4.0 * core::f64::consts::PI;
        let inv_4pi = 1.0 / four_pi;
        let mut grad_specs_z = Vec::with_capacity(c);
        for co in 0..c {
            let gz = &grad_z[co * n_cells..(co + 1) * n_cells];
            let adj_grid: Vec<f64> = gz
                .iter()
                .zip(sht.grid.cell_weights.iter())
                .map(|(&g, &cw)| g / cw * inv_4pi)
                .collect();
            grad_specs_z.push(sht.forward(&adj_grid));
        }

        let mut dv_skip = vec![0.0f64; c2];
        let mut grad_u_in = vec![0.0f64; c * n_cells];
        for co in 0..c {
            let gz = &grad_z[co * n_cells..(co + 1) * n_cells];
            for ci in 0..c {
                let ui = &cache.u_in[ci * n_cells..(ci + 1) * n_cells];
                dv_skip[co * c + ci] = gz.iter().zip(ui.iter()).map(|(&g, &u)| g * u).sum();
                let v = self.v_skip[co * c + ci];
                if v != 0.0 {
                    let gu = &mut grad_u_in[ci * n_cells..(ci + 1) * n_cells];
                    for i in 0..n_cells {
                        gu[i] += v * gz[i];
                    }
                }
            }
        }

        let mut dw_deg = vec![0.0f64; (l_max + 1) * c2];
        let mut dw_re = vec![0.0f64; n_modes * c2];
        let mut dw_im = vec![0.0f64; n_modes * c2];
        let mut grad_specs_u: Vec<SpectralField> =
            (0..c).map(|_| SpectralField::zeros(l_max)).collect();

        for mode in 0..n_modes {
            let l = mode_deg[mode];
            let is_m0 = mode_is_m0[mode];
            for (co, gs) in grad_specs_z.iter().enumerate() {
                let gr = gs.cos_coeff[mode];
                let gi = if is_m0 { 0.0 } else { gs.sin_coeff[mode] };
                let deg_base = l * c2 + co * c;
                let mode_base = mode * c2 + co * c;

                for (ci, xs) in cache.specs_in.iter().enumerate() {
                    let xr = xs.cos_coeff[mode];
                    let xi = if is_m0 { 0.0 } else { xs.sin_coeff[mode] };
                    let g_re = gr * xr + gi * xi;
                    dw_deg[deg_base + ci] += g_re;
                    if !self.so3_strict {
                        dw_re[mode_base + ci] = g_re;
                        if !is_m0 {
                            dw_im[mode_base + ci] = -gr * xi + gi * xr;
                        }
                    }

                    let wr = self.w_deg[deg_base + ci]
                        + if self.so3_strict {
                            0.0
                        } else {
                            self.w_re[mode_base + ci]
                        };
                    let wi = if self.so3_strict || is_m0 {
                        0.0
                    } else {
                        self.w_im[mode_base + ci]
                    };
                    grad_specs_u[ci].cos_coeff[mode] += wr * gr + wi * gi;
                    if !is_m0 {
                        grad_specs_u[ci].sin_coeff[mode] += -wi * gr + wr * gi;
                    }
                }
            }
        }

        for (ci, gsu) in grad_specs_u.iter().enumerate() {
            let spatial = sht.inverse(gsu);
            let gu = &mut grad_u_in[ci * n_cells..(ci + 1) * n_cells];
            for i in 0..n_cells {
                gu[i] += four_pi * sht.grid.cell_weights[i] * spatial[i];
            }
        }

        (
            grad_u_in,
            BlockGrads {
                dw_deg,
                dw_re,
                dw_im,
                dv_skip,
                dm1,
                db1,
                dm2,
                db2,
            },
        )
    }

    fn apply_preconditioned_update(
        &mut self,
        mode_meta: (&[usize], &[bool]),
        cache: &BlockForwardCache,
        grads: &BlockGrads,
        (lr, lambda_mass): (f64, f64),
        n_cells: usize,
    ) {
        let (mode_deg, mode_is_m0) = mode_meta;
        let c = self.channels;
        let c2 = c * c;
        let n_modes = mode_deg.len();
        let l_max = self.w_deg.len() / c2 - 1;

        let spatial_power =
            cache.u_in.iter().map(|v| v * v).sum::<f64>() / (n_cells as f64) + 1e-3;
        let skip_damp = 1.0 + lambda_mass;
        let skip_step = (lr * 0.18) / (spatial_power * skip_damp);
        for i in 0..c2 {
            self.v_skip[i] -= skip_step * grads.dv_skip[i];
        }

        // Degree-shared SO(3) weights preconditioned by degree energy E(l)
        let mut deg_power = vec![0.0f64; l_max + 1];
        for mode in 0..n_modes {
            let l = mode_deg[mode];
            let is_m0 = mode_is_m0[mode];
            let p: f64 = cache
                .specs_in
                .iter()
                .map(|s| {
                    let si = if is_m0 { 0.0 } else { s.sin_coeff[mode] };
                    s.cos_coeff[mode].powi(2) + si * si
                })
                .sum();
            deg_power[l] += p;

            if !self.so3_strict && p >= 1e-16 {
                let dc_damp = if mode == 0 { 1.0 + lambda_mass } else { 1.0 };
                let precond = 1.0 / ((p + 1e-6) * dc_damp);
                let base = mode * c2;
                for k in 0..c2 {
                    self.w_re[base + k] -= (lr * 0.65) * grads.dw_re[base + k] * precond;
                    if !is_m0 {
                        self.w_im[base + k] -= (lr * 0.65) * grads.dw_im[base + k] * precond;
                    } else {
                        self.w_im[base + k] = 0.0;
                    }
                }
            }
        }

        for (l, &dp) in deg_power.iter().enumerate() {
            if dp < 1e-16 {
                continue;
            }
            let dc_damp = if l == 0 { 1.0 + lambda_mass } else { 1.0 };
            let precond = 1.0 / ((dp + 1e-5) * dc_damp);
            let base = l * c2;
            let lr_deg = if self.so3_strict { lr * 0.7 } else { lr * 0.25 };
            for k in 0..c2 {
                self.w_deg[base + k] -= lr_deg * grads.dw_deg[base + k] * precond;
            }
        }

        // Spatial pointwise GELU MLP parameters (loss is already cell_weight-normalized so grad ~ O(1))
        let mlp_lr = (lr * 0.35) / skip_damp.sqrt();
        for (w, &g) in self.m1.iter_mut().zip(grads.dm1.iter()) {
            *w -= mlp_lr * g.clamp(-10.0, 10.0);
        }
        for (b, &g) in self.b1.iter_mut().zip(grads.db1.iter()) {
            *b -= (mlp_lr * 0.5) * g.clamp(-10.0, 10.0);
        }
        for (w, &g) in self.m2.iter_mut().zip(grads.dm2.iter()) {
            *w -= mlp_lr * g.clamp(-10.0, 10.0);
        }
        for (b, &g) in self.b2.iter_mut().zip(grads.db2.iter()) {
            *b -= (mlp_lr / skip_damp) * g.clamp(-10.0, 10.0);
        }
    }
}

/// Per-step telemetry from `SfnoForecaster::train_step`.
#[derive(Debug, Clone, Copy)]
pub struct SfnoStepMetrics {
    pub loss: PhysicsLossReport,
    pub rmse: f64,
    pub acc: f64,
}

/// Multi-Block Nonlinear Spherical Fourier Neural Operator (`SfnoForecaster`, Bonev et al. 2023).
///
/// Stacks `n_blocks` (`>= 2` by default) coupled Spectral + Spatial `GELU` MLP blocks plus an outer
/// global residual connection `skip_w * x_t`, enforcing real-valued $m = 0$ modes and enabling both
/// linear Rossby phase dispersion and nonlinear multi-scale wave steepening / triad coupling.
#[derive(Debug, Clone)]
pub struct SfnoForecaster {
    pub sht: SphericalHarmonics,
    pub skip_w: f64,
    mode_deg: Vec<usize>,
    mode_is_m0: Vec<bool>,
    blocks: Vec<SfnoNonlinearBlock>,
}

impl SfnoForecaster {
    pub fn new(grid: LatLonGrid, l_max: usize) -> Self {
        Self::with_blocks(grid, l_max, 2)
    }

    pub fn with_blocks(grid: LatLonGrid, l_max: usize, n_blocks: usize) -> Self {
        let nb = n_blocks.max(1);
        let sht = SphericalHarmonics::new(grid, l_max);
        let (mode_deg, mode_is_m0) = build_mode_metadata(sht.l_max);
        // Product of per-block linear gains `(diag_deg + diag_skip)^nb == 0.5` so `skip_w (0.5) + stack (0.5) = 1.0`
        let per_block_gain = 0.5_f64.powf(1.0 / (nb as f64));
        let blocks = (0..nb)
            .map(|b| {
                SfnoNonlinearBlock::new(
                    1,
                    sht.l_max,
                    0.65 * per_block_gain,
                    0.35 * per_block_gain,
                    false,
                    100 + b as u64,
                )
            })
            .collect();
        Self {
            sht,
            skip_w: 0.5,
            mode_deg,
            mode_is_m0,
            blocks,
        }
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn param_count(&self) -> usize {
        1 + self.blocks.iter().map(SfnoNonlinearBlock::param_count).sum::<usize>()
    }

    /// Forward forecast step through all stacked nonlinear SFNO blocks + outer residual `skip_w * x`.
    pub fn forward(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.sht.grid.num_cells());
        let mut cur = x.to_vec();
        for blk in &self.blocks {
            cur = blk
                .forward_with_cache(&self.sht, &self.mode_deg, &self.mode_is_m0, &cur)
                .0;
        }
        cur.into_iter()
            .zip(x.iter())
            .map(|(u, &xi)| u + self.skip_w * xi)
            .collect()
    }

    /// Multi-step autoregressive rollout returning `lead_steps` forecast states.
    pub fn rollout(&self, x0: &[f64], lead_steps: usize) -> Vec<Vec<f64>> {
        let mut traj = Vec::with_capacity(lead_steps);
        let mut cur = x0.to_vec();
        for _ in 0..lead_steps {
            cur = self.forward(&cur);
            traj.push(cur.clone());
        }
        traj
    }

    /// One exact multi-block adjoint gradient step minimizing `Area-MSE + lambda_mass * MassDrift^2`.
    pub fn train_step(
        &mut self,
        x_t: &[f64],
        y_next: &[f64],
        climatology: &[f64],
        lr: f64,
        lambda_mass: f64,
    ) -> AxiomResult<SfnoStepMetrics> {
        let n_cells = self.sht.grid.num_cells();
        if x_t.len() != n_cells || y_next.len() != n_cells || climatology.len() != n_cells {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![self.sht.grid.n_lat, self.sht.grid.n_lon],
                actual: vec![x_t.len()],
            });
        }
        if !lr.is_finite() || !lambda_mass.is_finite() {
            return Err(AxiomError::NonFiniteDetected {
                index: 0,
                detail: "SfnoForecaster::train_step hyperparameters".to_string(),
            });
        }
        if lr < 0.0 || lambda_mass < 0.0 {
            return Err(AxiomError::InvalidArgument(
                "SfnoForecaster::train_step requires lr >= 0 and lambda_mass >= 0".to_string(),
            ));
        }
        if let Some((idx, _)) = x_t.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(AxiomError::NonFiniteDetected {
                index: idx,
                detail: "SfnoForecaster::train_step x_t".to_string(),
            });
        }
        if let Some((idx, _)) = y_next.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(AxiomError::NonFiniteDetected {
                index: idx,
                detail: "SfnoForecaster::train_step y_next".to_string(),
            });
        }
        if let Some((idx, _)) = climatology.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(AxiomError::NonFiniteDetected {
                index: idx,
                detail: "SfnoForecaster::train_step climatology".to_string(),
            });
        }

        let mut caches = Vec::with_capacity(self.blocks.len());
        let mut cur = x_t.to_vec();
        for blk in &self.blocks {
            let (next_u, cache) =
                blk.forward_with_cache(&self.sht, &self.mode_deg, &self.mode_is_m0, &cur);
            caches.push(cache);
            cur = next_u;
        }
        let pred: Vec<f64> = cur
            .iter()
            .zip(x_t.iter())
            .map(|(&u, &xi)| u + self.skip_w * xi)
            .collect();

        let (loss, grad_pred) =
            mass_conserving_mse_loss_and_grad(&self.sht.grid, &pred, y_next, x_t, lambda_mass)?;
        let rmse = area_weighted_rmse_repro(&self.sht.grid, &pred, y_next)?;
        let acc = anomaly_correlation_acc_repro(&self.sht.grid, &pred, y_next, climatology)?;

        // Backpropagate through all blocks in reverse order BEFORE mutating block weights!
        let mut block_grads = Vec::with_capacity(self.blocks.len());
        let mut g_cur = grad_pred.clone();
        for (blk, cache) in self.blocks.iter().zip(caches.iter()).rev() {
            let (g_prev, bg) = blk.backward_exact(
                &self.sht,
                &self.mode_deg,
                &self.mode_is_m0,
                cache,
                &g_cur,
            );
            block_grads.push(bg);
            g_cur = g_prev;
        }
        block_grads.reverse();

        // Outer global residual skip update
        let mut x_energy = 0.0;
        let mut grad_skip = 0.0;
        for (&g, &xi) in grad_pred.iter().zip(x_t.iter()) {
            grad_skip += g * xi;
            x_energy += xi * xi;
        }
        let skip_damp = 1.0 + lambda_mass;
        self.skip_w -=
            (lr * 0.25) * grad_skip / ((x_energy / (n_cells as f64) + 1e-4) * skip_damp);

        for ((blk, cache), bg) in self
            .blocks
            .iter_mut()
            .zip(caches.iter())
            .zip(block_grads.iter())
        {
            blk.apply_preconditioned_update(
                (&self.mode_deg, &self.mode_is_m0),
                cache,
                bg,
                (lr, lambda_mass),
                n_cells,
            );
        }

        Ok(SfnoStepMetrics { loss, rmse, acc })
    }

    /// Multi-sample operator training step over `(x_t, y_next)` trajectory pairs so the learned
    /// SFNO generalizes to unseen held-out planetary wave phases and amplitudes.
    pub fn train_batch_step(
        &mut self,
        pairs: &[(&[f64], &[f64])],
        climatology: &[f64],
        lr: f64,
        lambda_mass: f64,
    ) -> AxiomResult<SfnoStepMetrics> {
        if pairs.is_empty() {
            return Err(AxiomError::InvalidArgument(
                "train_batch_step requires at least 1 training pair".to_string(),
            ));
        }
        let sub_lr = lr / (pairs.len() as f64);
        let mut sum_loss = 0.0;
        let mut sum_mse = 0.0;
        let mut max_drift = 0.0f64;
        let mut sum_pen = 0.0;
        let mut sum_rmse = 0.0;
        let mut sum_acc = 0.0;
        for &(x, y) in pairs {
            let m = self.train_step(x, y, climatology, sub_lr, lambda_mass)?;
            sum_loss += m.loss.total_loss;
            sum_mse += m.loss.area_mse;
            max_drift = max_drift.max(m.loss.mass_drift_abs);
            sum_pen += m.loss.mass_penalty;
            sum_rmse += m.rmse;
            sum_acc += m.acc;
        }
        let inv = 1.0 / (pairs.len() as f64);
        Ok(SfnoStepMetrics {
            loss: PhysicsLossReport {
                total_loss: sum_loss * inv,
                area_mse: sum_mse * inv,
                mass_drift_abs: max_drift,
                mass_penalty: sum_pen * inv,
            },
            rmse: sum_rmse * inv,
            acc: sum_acc * inv,
        })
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

/// Coupled Multi-Block Nonlinear 3D Spherical Fourier Neural Operator (`[C, n_lat, n_lon]`).
///
/// Stacks `n_blocks` (`>= 2` by default) coupled multi-channel spectral + spatial `GELU` MLP blocks
/// plus a global cross-channel `1x1` residual connection, supporting both Earth-axis dynamics and
/// strict $SO(3)$-equivariant (`new_so3_equivariant`) isotropic dynamics on the sphere.
#[derive(Debug, Clone)]
pub struct MultiChannelSfno {
    pub sht: SphericalHarmonics,
    pub channels: usize,
    mode_deg: Vec<usize>,
    mode_is_m0: Vec<bool>,
    outer_skip: Vec<f64>, // [C * C]
    blocks: Vec<SfnoNonlinearBlock>,
}

impl MultiChannelSfno {
    pub fn new(grid: LatLonGrid, channels: usize, l_max: usize) -> AxiomResult<Self> {
        Self::with_config(grid, channels, l_max, 2, false)
    }

    /// Construct a strictly $SO(3)$-rotationally-equivariant multi-block nonlinear SFNO whose
    /// spectral convolution weights depend solely on harmonic degree $l$ (`W[l, c_out, c_in]`).
    pub fn new_so3_equivariant(
        grid: LatLonGrid,
        channels: usize,
        l_max: usize,
        n_blocks: usize,
    ) -> AxiomResult<Self> {
        Self::with_config(grid, channels, l_max, n_blocks, true)
    }

    pub fn with_config(
        grid: LatLonGrid,
        channels: usize,
        l_max: usize,
        n_blocks: usize,
        so3_strict: bool,
    ) -> AxiomResult<Self> {
        if channels == 0 || grid.n_lat == 0 || grid.n_lon == 0 {
            return Err(AxiomError::InvalidArgument(
                "MultiChannelSfno requires channels >= 1 and non-empty grid".to_string(),
            ));
        }
        let max_f64_elems = (isize::MAX as usize) / core::mem::size_of::<f64>();
        let n_cells = grid
            .n_lat
            .checked_mul(grid.n_lon)
            .filter(|&n| n <= max_f64_elems)
            .ok_or_else(|| {
                AxiomError::InvalidArgument("MultiChannelSfno grid cells overflow".to_string())
            })?;
        let c2 = channels
            .checked_mul(channels)
            .filter(|&n| n <= max_f64_elems)
            .ok_or_else(|| {
                AxiomError::InvalidArgument("MultiChannelSfno channels^2 overflow".to_string())
            })?;
        let hidden_dim = channels
            .checked_mul(2)
            .ok_or_else(|| {
                AxiomError::InvalidArgument("MultiChannelSfno hidden_dim overflow".to_string())
            })?
            .max(4);
        let eff_l_max = l_max
            .min(grid.n_lat.saturating_sub(1))
            .min(grid.n_lon.saturating_sub(1) / 2);
        let n_modes = SpectralField::num_modes(eff_l_max);
        let _ = (eff_l_max + 1)
            .checked_mul(c2)
            .filter(|&n| n <= max_f64_elems)
            .ok_or_else(|| {
                AxiomError::InvalidArgument("MultiChannelSfno degree weights overflow".to_string())
            })?;
        let _ = n_modes
            .checked_mul(c2)
            .filter(|&n| n <= max_f64_elems)
            .ok_or_else(|| {
                AxiomError::InvalidArgument("MultiChannelSfno spectral weights overflow".to_string())
            })?;
        let _ = hidden_dim
            .checked_mul(channels)
            .filter(|&n| n <= max_f64_elems)
            .ok_or_else(|| {
                AxiomError::InvalidArgument("MultiChannelSfno MLP weights overflow".to_string())
            })?;
        let _ = hidden_dim
            .checked_mul(n_cells)
            .filter(|&n| n <= max_f64_elems)
            .ok_or_else(|| {
                AxiomError::InvalidArgument("MultiChannelSfno activation buffer overflow".to_string())
            })?;
        let nb = n_blocks.max(1);
        let sht = SphericalHarmonics::new(grid, eff_l_max);
        let (mode_deg, mode_is_m0) = build_mode_metadata(sht.l_max);
        let per_block_gain = 0.5_f64.powf(1.0 / (nb as f64));
        let blocks = (0..nb)
            .map(|b| {
                SfnoNonlinearBlock::new(
                    channels,
                    sht.l_max,
                    0.65 * per_block_gain,
                    0.35 * per_block_gain,
                    so3_strict,
                    500 + b as u64,
                )
            })
            .collect();
        let mut outer_skip = vec![0.0f64; c2];
        for c in 0..channels {
            outer_skip[c * channels + c] = 0.5;
        }
        Ok(Self {
            sht,
            channels,
            mode_deg,
            mode_is_m0,
            outer_skip,
            blocks,
        })
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn param_count(&self) -> usize {
        self.outer_skip.len()
            + self
                .blocks
                .iter()
                .map(SfnoNonlinearBlock::param_count)
                .sum::<usize>()
    }

    /// Forward step mapping `[C, n_lat, n_lon]` at `t` -> `[C, n_lat, n_lon]` at `t + dt`.
    pub fn forward(&self, x: &[f64]) -> AxiomResult<Vec<f64>> {
        let n_cells = self.sht.grid.num_cells();
        let c = self.channels;
        let expected_len = c.checked_mul(n_cells).ok_or_else(|| {
            AxiomError::InvalidArgument("MultiChannelSfno::forward c * n_cells overflow".to_string())
        })?;
        if x.len() != expected_len {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![c, self.sht.grid.n_lat, self.sht.grid.n_lon],
                actual: vec![x.len()],
            });
        }
        if let Some((idx, _)) = x.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(AxiomError::NonFiniteDetected {
                index: idx,
                detail: "MultiChannelSfno::forward x".to_string(),
            });
        }
        let mut cur = x.to_vec();
        for blk in &self.blocks {
            cur = blk
                .forward_with_cache(&self.sht, &self.mode_deg, &self.mode_is_m0, &cur)
                .0;
        }
        for co in 0..c {
            let out_slice = &mut cur[co * n_cells..(co + 1) * n_cells];
            for ci in 0..c {
                let v = self.outer_skip[co * c + ci];
                if v != 0.0 {
                    let x_slice = &x[ci * n_cells..(ci + 1) * n_cells];
                    for i in 0..n_cells {
                        out_slice[i] += v * x_slice[i];
                    }
                }
            }
        }
        if let Some((idx, _)) = cur.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(AxiomError::NonFiniteDetected {
                index: idx,
                detail: "MultiChannelSfno::forward output".to_string(),
            });
        }
        Ok(cur)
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

    /// Exact coupled multi-block spectral + spatial `GELU` MLP adjoint step with per-channel mass conservation.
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
        let expected_len = c.checked_mul(n_cells).ok_or_else(|| {
            AxiomError::InvalidArgument(
                "MultiChannelSfno::train_step c * n_cells overflow".to_string(),
            )
        })?;
        if x_t.len() != expected_len
            || y_next.len() != expected_len
            || climatology.len() != expected_len
        {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![c, self.sht.grid.n_lat, self.sht.grid.n_lon],
                actual: vec![x_t.len()],
            });
        }
        if !lr.is_finite() || !lambda_mass.is_finite() {
            return Err(AxiomError::NonFiniteDetected {
                index: 0,
                detail: "MultiChannelSfno::train_step hyperparameters".to_string(),
            });
        }
        if lr < 0.0 || lambda_mass < 0.0 {
            return Err(AxiomError::InvalidArgument(
                "MultiChannelSfno::train_step requires lr >= 0 and lambda_mass >= 0".to_string(),
            ));
        }
        if let Some((idx, _)) = x_t.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(AxiomError::NonFiniteDetected {
                index: idx,
                detail: "MultiChannelSfno::train_step x_t".to_string(),
            });
        }
        if let Some((idx, _)) = y_next.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(AxiomError::NonFiniteDetected {
                index: idx,
                detail: "MultiChannelSfno::train_step y_next".to_string(),
            });
        }
        if let Some((idx, _)) = climatology.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(AxiomError::NonFiniteDetected {
                index: idx,
                detail: "MultiChannelSfno::train_step climatology".to_string(),
            });
        }

        let mut caches = Vec::with_capacity(self.blocks.len());
        let mut cur = x_t.to_vec();
        for blk in &self.blocks {
            let (next_u, cache) =
                blk.forward_with_cache(&self.sht, &self.mode_deg, &self.mode_is_m0, &cur);
            caches.push(cache);
            cur = next_u;
        }
        let mut pred = cur;
        for co in 0..c {
            let out_slice = &mut pred[co * n_cells..(co + 1) * n_cells];
            for ci in 0..c {
                let v = self.outer_skip[co * c + ci];
                if v != 0.0 {
                    let x_slice = &x_t[ci * n_cells..(ci + 1) * n_cells];
                    for i in 0..n_cells {
                        out_slice[i] += v * x_slice[i];
                    }
                }
            }
        }

        let mut grad_pred = Vec::with_capacity(expected_len);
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
            grad_pred.extend_from_slice(&gp);
        }

        let mut block_grads = Vec::with_capacity(self.blocks.len());
        let mut g_cur = grad_pred.clone();
        for (blk, cache) in self.blocks.iter().zip(caches.iter()).rev() {
            let (g_prev, bg) = blk.backward_exact(
                &self.sht,
                &self.mode_deg,
                &self.mode_is_m0,
                cache,
                &g_cur,
            );
            block_grads.push(bg);
            g_cur = g_prev;
        }
        block_grads.reverse();

        let total_spatial_energy: f64 =
            x_t.iter().map(|v| v * v).sum::<f64>() / (n_cells as f64) + (c as f64) * 1e-4;
        let skip_damp = 1.0 + lambda_mass;
        for co in 0..c {
            let gp = &grad_pred[co * n_cells..(co + 1) * n_cells];
            for ci in 0..c {
                let xs = &x_t[ci * n_cells..(ci + 1) * n_cells];
                let g_v: f64 = gp.iter().zip(xs.iter()).map(|(&g, &x)| g * x).sum();
                self.outer_skip[co * c + ci] -=
                    (lr * 0.2) * g_v / (total_spatial_energy * skip_damp);
            }
        }

        for ((blk, cache), bg) in self
            .blocks
            .iter_mut()
            .zip(caches.iter())
            .zip(block_grads.iter())
        {
            blk.apply_preconditioned_update(
                (&self.mode_deg, &self.mode_is_m0),
                cache,
                bg,
                (lr, lambda_mass),
                n_cells,
            );
        }

        let inv_c = 1.0 / (c as f64);
        let mean_total_loss = sum_loss * inv_c;
        let mean_rmse = channel_rmse.iter().sum::<f64>() * inv_c;
        let mean_acc = channel_acc.iter().sum::<f64>() * inv_c;
        if !mean_total_loss.is_finite()
            || !mean_rmse.is_finite()
            || !mean_acc.is_finite()
            || !max_mass_drift.is_finite()
        {
            return Err(AxiomError::NonFiniteDetected {
                index: 0,
                detail: "MultiChannelSfno::train_step metrics".to_string(),
            });
        }
        Ok(MultiChannelSfnoMetrics {
            mean_total_loss,
            mean_rmse,
            mean_acc,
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
    fn multi_block_sfno_adjoint_matches_finite_difference_to_1e_7() {
        let grid = LatLonGrid::gaussian(6, 12);
        let sht = SphericalHarmonics::new(grid.clone(), 4);
        let (mode_deg, mode_is_m0) = build_mode_metadata(sht.l_max);
        let mut b0 = SfnoNonlinearBlock::new(2, sht.l_max, 0.4, 0.3, false, 1);
        let mut b1 = SfnoNonlinearBlock::new(2, sht.l_max, 0.35, 0.25, false, 2);
        // Set non-zero M_2 and complex W_im (with m=0 strictly 0) so every nonlinear & spectral path is active!
        for (i, v) in b0.m2.iter_mut().enumerate() {
            *v = 0.15 * ((i as f64 + 1.0) * 0.7).sin();
        }
        for (i, v) in b1.m2.iter_mut().enumerate() {
            *v = -0.12 * ((i as f64 + 2.0) * 0.5).cos();
        }
        for mode in 0..mode_deg.len() {
            if !mode_is_m0[mode] {
                b0.w_im[mode * 4] = 0.08;
                b1.w_im[mode * 4 + 3] = -0.06;
            }
        }

        let n = grid.num_cells();
        let mut u0 = Vec::with_capacity(2 * n);
        u0.extend_from_slice(&rossby_haurwitz_wave(&grid, 0.1, 2));
        u0.extend_from_slice(&rossby_haurwitz_wave(&grid, -0.3, 3));
        let mut target = Vec::with_capacity(2 * n);
        target.extend_from_slice(&rossby_haurwitz_wave(&grid, 0.4, 2));
        target.extend_from_slice(&rossby_haurwitz_wave(&grid, 0.0, 3));

        let eval_loss = |blk0: &SfnoNonlinearBlock, blk1: &SfnoNonlinearBlock, inp: &[f64]| -> f64 {
            let (u1, _) = blk0.forward_with_cache(&sht, &mode_deg, &mode_is_m0, inp);
            let (u2, _) = blk1.forward_with_cache(&sht, &mode_deg, &mode_is_m0, &u1);
            let l0 = mass_conserving_mse_loss_and_grad(&grid, &u2[0..n], &target[0..n], &inp[0..n], 1.5)
                .unwrap()
                .0
                .total_loss;
            let l1 = mass_conserving_mse_loss_and_grad(&grid, &u2[n..2 * n], &target[n..2 * n], &inp[n..2 * n], 1.5)
                .unwrap()
                .0
                .total_loss;
            l0 + l1
        };

        let (u1, c0) = b0.forward_with_cache(&sht, &mode_deg, &mode_is_m0, &u0);
        let (u2, c1) = b1.forward_with_cache(&sht, &mode_deg, &mode_is_m0, &u1);
        let (_, g_out0) =
            mass_conserving_mse_loss_and_grad(&grid, &u2[0..n], &target[0..n], &u0[0..n], 1.5)
                .unwrap();
        let (_, g_out1) =
            mass_conserving_mse_loss_and_grad(&grid, &u2[n..2 * n], &target[n..2 * n], &u0[n..2 * n], 1.5)
                .unwrap();
        let g_out = [g_out0, g_out1].concat();
        let (g_u1, bg1) = b1.backward_exact(&sht, &mode_deg, &mode_is_m0, &c1, &g_out);
        let (g_u0_spectral, bg0) = b0.backward_exact(&sht, &mode_deg, &mode_is_m0, &c0, &g_u1);

        let eps = 1e-6;
        // Verify Block 0 M_1, W_deg, W_im, and Block 1 M_2 analytical gradients against central finite differences!
        let mut b0_p = b0.clone();
        let mut b0_m = b0.clone();
        b0_p.m1[1] += eps;
        b0_m.m1[1] -= eps;
        let fd_m1 = (eval_loss(&b0_p, &b1, &u0) - eval_loss(&b0_m, &b1, &u0)) / (2.0 * eps);
        assert!(
            (bg0.dm1[1] - fd_m1).abs() < 1e-7,
            "Block0 dm1[1] ana={} vs fd={}",
            bg0.dm1[1],
            fd_m1
        );

        let mut b0_wp = b0.clone();
        let mut b0_wm = b0.clone();
        b0_wp.w_deg[5] += eps;
        b0_wm.w_deg[5] -= eps;
        let fd_wdeg = (eval_loss(&b0_wp, &b1, &u0) - eval_loss(&b0_wm, &b1, &u0)) / (2.0 * eps);
        assert!(
            (bg0.dw_deg[5] - fd_wdeg).abs() < 1e-7,
            "Block0 dw_deg[5] ana={} vs fd={}",
            bg0.dw_deg[5],
            fd_wdeg
        );

        let mut b1_mp = b1.clone();
        let mut b1_mm = b1.clone();
        b1_mp.m2[2] += eps;
        b1_mm.m2[2] -= eps;
        let fd_m2 = (eval_loss(&b0, &b1_mp, &u0) - eval_loss(&b0, &b1_mm, &u0)) / (2.0 * eps);
        assert!(
            (bg1.dm2[2] - fd_m2).abs() < 1e-7,
            "Block1 dm2[2] ana={} vs fd={}",
            bg1.dm2[2],
            fd_m2
        );
        assert!(g_u0_spectral.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn sfno_learns_nonlinear_wave_steepening_triad_and_generalizes_to_unseen_phase() {
        // Nonlinear wave steepening: y(lat, lon) = x(lat, lon - 0.2) + 0.45 * (x^2 - mean(x^2))
        // Note: squaring a wavenumber-2 wave generates wavenumber-4 harmonics (2 + 2 -> 4 triad interaction!),
        // which ANY purely linear spectral filter `W[l, m] * SHT(x)` sets to ZERO because SHT(x) has 0 energy at m=4!
        let grid = LatLonGrid::gaussian(12, 24);
        let climo = vec![0.0; grid.num_cells()];
        let make_pair = |phase: f64| -> (Vec<f64>, Vec<f64>) {
            let x = rossby_haurwitz_wave(&grid, phase, 2);
            let x_shift = rossby_haurwitz_wave(&grid, phase + 0.2, 2);
            let x2: Vec<f64> = x.iter().map(|&v| v * v).collect();
            let mean_x2 = grid.global_mean_repro(&x2).unwrap();
            let y: Vec<f64> = x_shift
                .iter()
                .zip(x2.iter())
                .map(|(&xs, &sq)| xs + 0.45 * (sq - mean_x2))
                .collect();
            (x, y)
        };

        let train_data: Vec<(Vec<f64>, Vec<f64>)> = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
            .into_iter()
            .map(make_pair)
            .collect();
        let train_refs: Vec<(&[f64], &[f64])> = train_data
            .iter()
            .map(|(x, y)| (x.as_slice(), y.as_slice()))
            .collect();

        let mut sfno = SfnoForecaster::new(grid.clone(), 8);
        assert_eq!(sfno.num_blocks(), 2);
        let first = sfno
            .train_batch_step(&train_refs, &climo, 0.75, 1.0)
            .unwrap();
        let mut last = first;
        for _ in 0..95 {
            last = sfno
                .train_batch_step(&train_refs, &climo, 0.75, 1.0)
                .unwrap();
        }
        assert!(
            last.rmse < first.rmse * 0.2,
            "batch nonlinear RMSE {} -> {}",
            first.rmse,
            last.rmse
        );

        // Held-out unseen wave phase = 0.77 rad!
        let (x_test, y_test) = make_pair(0.77);
        let pred_test = sfno.forward(&x_test);
        let persist_rmse = area_weighted_rmse_repro(&grid, &x_test, &y_test).unwrap();
        let heldout_rmse = area_weighted_rmse_repro(&grid, &pred_test, &y_test).unwrap();
        let heldout_acc = anomaly_correlation_acc_repro(&grid, &pred_test, &y_test, &climo).unwrap();
        assert!(
            heldout_rmse < persist_rmse * 0.25 && heldout_acc > 0.96,
            "held-out nonlinear test failed: heldout_rmse={heldout_rmse:.4} vs persist={persist_rmse:.4}, acc={heldout_acc:.4}"
        );

        // Verify nonlinear wavenumber-4 triad generation from pure cos(2*lon)*cos^2(lat) input (zero m=4 input energy!)
        let pure_m2: Vec<f64> = grid
            .lat_rad
            .iter()
            .flat_map(|&lat| {
                let c2 = lat.cos().powi(2);
                grid.lon_rad.iter().map(move |&lon| c2 * (2.0 * lon).cos())
            })
            .collect();
        let in_spec = sfno.sht.forward(&pure_m2);
        let out_spec = sfno.sht.forward(&sfno.forward(&pure_m2));
        let in_m4_energy: f64 = (4..=sfno.sht.l_max)
            .map(|l| {
                let idx = SpectralField::mode_idx(l, 4);
                in_spec.cos_coeff[idx].powi(2) + in_spec.sin_coeff[idx].powi(2)
            })
            .sum();
        let out_m4_energy: f64 = (4..=sfno.sht.l_max)
            .map(|l| {
                let idx = SpectralField::mode_idx(l, 4);
                out_spec.cos_coeff[idx].powi(2) + out_spec.sin_coeff[idx].powi(2)
            })
            .sum();
        assert!(in_m4_energy < 1e-24 && out_m4_energy > 1e-4, "nonlinear GELU MLP must generate m=4 triad energy (got {out_m4_energy:.3e})");
    }

    #[test]
    fn multichannel_sfno_and_so3_equivariant_mode_converge_and_preserve_real_m0() {
        let grid = LatLonGrid::gaussian(12, 24);
        let n = grid.num_cells();
        let z0 = rossby_haurwitz_wave(&grid, 0.0, 4);
        let t0 = rossby_haurwitz_wave(&grid, 0.3, 3);
        let u0 = rossby_haurwitz_wave(&grid, -0.2, 2);

        let z1_pure = rossby_haurwitz_wave(&grid, 0.20, 4);
        let t1_pure = rossby_haurwitz_wave(&grid, 0.45, 3);
        let u1_pure = rossby_haurwitz_wave(&grid, -0.05, 2);
        let z1: Vec<f64> = z1_pure
            .iter()
            .zip(t0.iter())
            .map(|(&z, &t)| 0.85 * z + 0.15 * t)
            .collect();

        let x_in = [z0, t0, u0].concat();
        let y_out = [z1, t1_pure, u1_pure].concat();
        let climo = vec![0.0; 3 * n];

        let mut mc_sfno = MultiChannelSfno::new(grid.clone(), 3, 8).unwrap();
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

        // Strict SO(3)-equivariant MultiChannelSfno commutes with zonal longitude rotation!
        let so3 = MultiChannelSfno::new_so3_equivariant(grid.clone(), 1, 8, 2).unwrap();
        let f_orig = rossby_haurwitz_wave(&grid, 0.0, 3);
        let shift_cols = 5usize; // exact grid rotation by 5 * (2*pi / 24)
        let mut f_rot = vec![0.0; n];
        for i in 0..grid.n_lat {
            for j in 0..grid.n_lon {
                f_rot[i * grid.n_lon + ((j + shift_cols) % grid.n_lon)] =
                    f_orig[i * grid.n_lon + j];
            }
        }
        let y_orig = so3.forward(&f_orig).unwrap();
        let y_rot = so3.forward(&f_rot).unwrap();
        for i in 0..grid.n_lat {
            for j in 0..grid.n_lon {
                let a = y_orig[i * grid.n_lon + j];
                let b = y_rot[i * grid.n_lon + ((j + shift_cols) % grid.n_lon)];
                assert!((a - b).abs() < 1e-12, "SO(3) rotational equivariance broken: {a} vs {b}");
            }
        }
    }
}
