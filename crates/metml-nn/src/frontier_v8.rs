//! Frontier v0.8.0 Deep Learning, Scientific ML, Alignment, Model Merging, Quantization & Privacy:
//! - Mamba-2 Structured State Space Duality (`SSD` 1-semiseparable matrix $\leftrightarrow$ linear recurrence)
//! - DeepSeek-V3 Auxiliary-Loss-Free MoE Dynamic Bias Routing
//! - Conditional Optimal-Transport Flow Matching & 1-Step Consistency Distillation
//! - 1D Fourier Neural Operator (`FNO`) Spectral Convolution & Physics-Informed Neural Network (`PINN`) Helmholtz Solver
//! - GraphCast-style Weather Mesh Message-Passing Neural Network (`MPNN`)
//! - Direct Preference Optimization (`DPO`), `Lion` & Sharpness-Aware Minimization (`SAM`)
//! - Clipped Double Q-Learning (`TD3`), `TIES-Merging`, `AWQ` Salient-Channel INT4 Quantization
//! - Matryoshka Representation Learning (`MRL`) Prefix Retrieval & Bonawitz Pairwise-Masked Secure Aggregation (`SecAgg`)
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]` (enforced at crate root).

use core::f64::consts::PI;
use metml_core::{fft_radix2_inplace, AxiomError, AxiomResult, NeumaierSum, Philox4x32};
use metml_tensor::{
    cholesky_decompose_f64, cholesky_solve_f64, cholesky_solve_with_factor, qr_least_squares_f64,
};

#[inline]
fn inv_arg(msg: &str) -> AxiomError {
    AxiomError::InvalidArgument(msg.to_string())
}

#[inline]
fn non_finite(index: usize, msg: &str) -> AxiomError {
    AxiomError::NonFiniteDetected {
        index,
        detail: msg.to_string(),
    }
}

#[inline]
fn ensure_finite(xs: &[f64], ctx: &str) -> AxiomResult<()> {
    if let Some((idx, _)) = xs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(non_finite(idx, ctx));
    }
    Ok(())
}

#[inline]
fn checked_mat_len(rows: usize, cols: usize) -> AxiomResult<usize> {
    rows.checked_mul(cols)
        .filter(|&len| len <= (isize::MAX as usize) / 8)
        .ok_or_else(|| inv_arg("matrix dimensions overflow"))
}

/// Scale-safe Euclidean norm preventing intermediate `x^2` overflow or underflow.
#[inline]
fn norm2_f64(xs: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &v in xs {
        if v.is_nan() {
            return f64::NAN;
        }
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let mut sum_sq = 0.0_f64;
    for &v in xs {
        let s = v / max_abs;
        sum_sq += s * s;
    }
    max_abs * sum_sq.sqrt()
}

#[inline]
fn stable_sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

#[inline]
fn stable_softplus(z: f64) -> f64 {
    z.max(0.0) + (-z.abs()).exp().ln_1p()
}

#[inline]
fn next_open01_from_philox(rng: &mut Philox4x32, buf: &mut [u32; 4], idx: &mut usize) -> f64 {
    if *idx + 1 >= 4 {
        *buf = rng.next_u32x4();
        *idx = 0;
    }
    let lo = buf[*idx] as u64;
    let hi = buf[*idx + 1] as u64;
    *idx += 2;
    let u52 = ((hi << 32) | lo) >> 12;
    ((u52 as f64) + 0.5) * (1.0 / 4_503_599_627_370_496.0)
}

// ============================================================================
// 1. Mamba-2 Structured State Space Duality (SSD): Linear Recurrence <-> 1-Semiseparable Matrix
// ============================================================================

/// Computes both the $O(T N)$ recurrent SSM scan and the dual $O(T^2 N)$ 1-semiseparable
/// Structured State Space Duality (`SSD`) quadratic form, returning `(y_recurrent, y_ssd_quadratic)`.
pub fn mamba2_ssd_dual_forward(
    a_decay: &[f64],
    b_proj: &[f64],
    c_proj: &[f64],
    x_seq: &[f64],
    d_state: usize,
) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    let t_len = x_seq.len();
    if t_len == 0 || d_state == 0 || a_decay.len() != t_len {
        return Err(inv_arg("mamba2_ssd_dual_forward invalid sequence dimensions"));
    }
    let td = checked_mat_len(t_len, d_state)?;
    let _tt = checked_mat_len(t_len, t_len)?;
    if b_proj.len() != td || c_proj.len() != td {
        return Err(inv_arg("mamba2_ssd_dual_forward B/C projection length mismatch"));
    }
    ensure_finite(a_decay, "mamba2 a_decay")?;
    ensure_finite(b_proj, "mamba2 b_proj")?;
    ensure_finite(c_proj, "mamba2 c_proj")?;
    ensure_finite(x_seq, "mamba2 x_seq")?;
    if a_decay.iter().any(|&a| a <= 0.0 || a > 1.0) {
        return Err(inv_arg(
            "mamba2_ssd_dual_forward requires multiplicative decay a_t in (0.0, 1.0]",
        ));
    }

    // 1. Recurrent SSM scan: h_t = a_t * h_{t-1} + B_t * x_t, y_t = C_t^T h_t
    let mut h = vec![0.0_f64; d_state];
    let mut y_rec = vec![0.0_f64; t_len];
    for t in 0..t_len {
        let at = a_decay[t];
        let xt = x_seq[t];
        let b_row = &b_proj[t * d_state..(t + 1) * d_state];
        let c_row = &c_proj[t * d_state..(t + 1) * d_state];
        let mut yt = 0.0_f64;
        for k in 0..d_state {
            h[k] = at * h[k] + b_row[k] * xt;
            yt += c_row[k] * h[k];
        }
        y_rec[t] = yt;
    }

    // 2. SSD 1-semiseparable matrix form: M_{t, s} = (\prod_{k=s+1}^t a_k)(C_t^T B_s) for s <= t
    let mut y_ssd = vec![0.0_f64; t_len];
    for t in 0..t_len {
        let c_row = &c_proj[t * d_state..(t + 1) * d_state];
        let mut decay_prod = 1.0_f64;
        let mut acc = 0.0_f64;
        for s in (0..=t).rev() {
            let b_row = &b_proj[s * d_state..(s + 1) * d_state];
            let dx = decay_prod * x_seq[s];
            for (&ck, &bk) in c_row.iter().zip(b_row.iter()) {
                acc += ck * (bk * dx);
            }
            decay_prod *= a_decay[s];
        }
        y_ssd[t] = acc;
    }

    ensure_finite(&y_rec, "mamba2 y_recurrent")?;
    ensure_finite(&y_ssd, "mamba2 y_ssd_quadratic")?;
    Ok((y_rec, y_ssd))
}

// ============================================================================
// 2. DeepSeek-V3 Auxiliary-Loss-Free MoE Routing & Dynamic Bias Adaptation
// ============================================================================

/// Routes tokens via biased affinity `scores[t*E + e] + biases[e]`, computes normalized gating
/// weights strictly from unbiased `scores`, and adapts `biases` by `±bias_step` toward uniform load.
#[allow(clippy::type_complexity)]
pub fn aux_loss_free_moe_route_and_adapt(
    n_tokens: usize,
    n_experts: usize,
    scores: &[f64],
    biases: &mut [f64],
    top_k: usize,
    bias_step: f64,
) -> AxiomResult<(Vec<Vec<(usize, f64)>>, Vec<usize>)> {
    if n_tokens == 0
        || n_experts == 0
        || top_k == 0
        || top_k > n_experts
        || checked_mat_len(n_tokens, n_experts)? != scores.len()
        || biases.len() != n_experts
        || !bias_step.is_finite()
        || bias_step < 0.0
    {
        return Err(inv_arg("aux_loss_free_moe_route_and_adapt invalid inputs"));
    }
    ensure_finite(scores, "moe scores")?;
    ensure_finite(biases, "moe biases")?;

    let mut routes = Vec::with_capacity(n_tokens);
    let mut loads = vec![0usize; n_experts];

    for t in 0..n_tokens {
        let row = &scores[t * n_experts..(t + 1) * n_experts];
        let mut ranked = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let biased = row[e] + biases[e];
            if !biased.is_finite() {
                return Err(non_finite(t * n_experts + e, "moe biased score overflow"));
            }
            ranked.push((e, biased, row[e]));
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let chosen = &ranked[..top_k];
        let max_unbiased = chosen
            .iter()
            .map(|c| c.2)
            .fold(f64::NEG_INFINITY, f64::max);
        let exp_vals: Vec<f64> = chosen.iter().map(|c| (c.2 - max_unbiased).exp()).collect();
        let sum_exp: f64 = exp_vals.iter().sum();
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            return Err(non_finite(t, "moe gating normalization overflow"));
        }

        let mut tok_weights = Vec::with_capacity(top_k);
        for (&(eid, _, _), &ev) in chosen.iter().zip(exp_vals.iter()) {
            loads[eid] += 1;
            tok_weights.push((eid, ev / sum_exp));
        }
        routes.push(tok_weights);
    }

    let total_assignments = (n_tokens as u128) * (top_k as u128);
    let e_u128 = n_experts as u128;
    let mut next_biases = biases.to_vec();
    for e in 0..n_experts {
        let lhs = (loads[e] as u128) * e_u128;
        if lhs < total_assignments {
            next_biases[e] += bias_step;
        } else if lhs > total_assignments {
            next_biases[e] -= bias_step;
        }
    }
    ensure_finite(&next_biases, "moe updated biases")?;
    biases.copy_from_slice(&next_biases);

    Ok((routes, loads))
}

// ============================================================================
// 3. Conditional OT Flow Matching & 1-Step Consistency Distillation
// ============================================================================

#[inline]
fn cfm_features(x: f64, t: f64) -> [f64; 6] {
    [1.0, x, t, x * t, x.tanh(), (2.0 * t - 1.0).tanh()]
}

#[inline]
fn eval_cfm_velocity(w: &[f64; 6], x: f64, t: f64) -> f64 {
    let f = cfm_features(x, t);
    w[0] * f[0] + w[1] * f[1] + w[2] * f[2] + w[3] * f[3] + w[4] * f[4] + w[5] * f[5]
}

/// 1D Conditional Optimal-Transport Flow Matching training a 6-basis velocity field $v_\theta(x, t)$
/// and integrating `x0_samples` from $t = 0 \to 1$ via RK2 midpoint steps.
/// Returns `(loss_init, loss_final, transported_x1)`.
pub fn conditional_ot_flow_matching_1d(
    x0_samples: &[f64],
    x1_samples: &[f64],
    steps_train: usize,
    lr: f64,
    euler_steps: usize,
    seed: u64,
) -> AxiomResult<(f64, f64, Vec<f64>)> {
    let n = x0_samples.len();
    if n == 0
        || x1_samples.len() != n
        || steps_train == 0
        || euler_steps == 0
        || !lr.is_finite()
        || lr <= 0.0
    {
        return Err(inv_arg("conditional_ot_flow_matching_1d invalid inputs"));
    }
    ensure_finite(x0_samples, "cfm x0_samples")?;
    ensure_finite(x1_samples, "cfm x1_samples")?;

    let mut rng_eval = Philox4x32::new(seed, 0x4346_4D00);
    let mut buf_eval = rng_eval.next_u32x4();
    let mut idx_eval = 0usize;
    let k_eval = 8usize;
    let mut eval_ts = Vec::with_capacity(n * k_eval);
    for _ in 0..(n * k_eval) {
        eval_ts.push(next_open01_from_philox(
            &mut rng_eval,
            &mut buf_eval,
            &mut idx_eval,
        ));
    }

    let eval_cfm_loss = |w: &[f64; 6]| -> AxiomResult<f64> {
        let inv = 1.0 / ((n * k_eval) as f64);
        let mut acc = 0.0_f64;
        for i in 0..n {
            let x0 = x0_samples[i];
            let x1 = x1_samples[i];
            let u_target = x1 - x0;
            if !u_target.is_finite() {
                return Err(non_finite(i, "cfm target velocity overflow"));
            }
            for k in 0..k_eval {
                let t = eval_ts[i * k_eval + k];
                let xt = (1.0 - t) * x0 + t * x1;
                let pred = eval_cfm_velocity(w, xt, t);
                let err = pred - u_target;
                acc += (err * err) * inv;
            }
        }
        if !acc.is_finite() {
            return Err(non_finite(0, "cfm loss overflow"));
        }
        Ok(acc)
    };

    let mut w = [0.0_f64; 6];
    let loss_init = eval_cfm_loss(&w)?;

    let mut rng_tr = Philox4x32::new(seed, 0x4346_4D01);
    let mut buf_tr = rng_tr.next_u32x4();
    let mut idx_tr = 0usize;
    let inv_n = 1.0 / (n as f64);
    let step_rate = lr.min(0.8);

    for _ in 0..steps_train {
        let mut grad = [0.0_f64; 6];
        let mut gram = [0.0_f64; 36];
        for i in 0..n {
            let t = next_open01_from_philox(&mut rng_tr, &mut buf_tr, &mut idx_tr);
            let x0 = x0_samples[i];
            let x1 = x1_samples[i];
            let xt = (1.0 - t) * x0 + t * x1;
            let u_t = x1 - x0;
            let phi = cfm_features(xt, t);
            let pred = w[0] * phi[0]
                + w[1] * phi[1]
                + w[2] * phi[2]
                + w[3] * phi[3]
                + w[4] * phi[4]
                + w[5] * phi[5];
            let err = pred - u_t;
            for j in 0..6 {
                grad[j] += err * phi[j] * inv_n;
                let pj = phi[j] * inv_n;
                for k in j..6 {
                    gram[j * 6 + k] += pj * phi[k];
                }
            }
        }
        let mut diag_max = 0.0_f64;
        for j in 0..6 {
            diag_max = diag_max.max(gram[j * 6 + j]);
        }
        let ridge = (1e-8_f64).max(1e-11 * diag_max);
        for j in 0..6 {
            gram[j * 6 + j] += ridge;
            for k in (j + 1)..6 {
                gram[k * 6 + j] = gram[j * 6 + k];
            }
        }
        ensure_finite(&gram, "cfm gram")?;
        ensure_finite(&grad, "cfm grad")?;
        let delta = cholesky_solve_f64(6, &gram, &grad)?;
        for j in 0..6 {
            w[j] -= step_rate * delta[j];
            if !w[j].is_finite() {
                return Err(non_finite(j, "cfm weight overflow"));
            }
        }
    }

    let loss_final = eval_cfm_loss(&w)?;

    let dt = 1.0 / (euler_steps as f64);
    let mut transported = Vec::with_capacity(n);
    for (idx, &x0) in x0_samples.iter().enumerate() {
        let mut x = x0;
        for s in 0..euler_steps {
            let t = (s as f64) * dt;
            let k1 = eval_cfm_velocity(&w, x, t);
            let x_mid = x + 0.5 * dt * k1;
            if !x_mid.is_finite() {
                return Err(non_finite(idx, "cfm RK2 midpoint overflow"));
            }
            let k2 = eval_cfm_velocity(&w, x_mid, t + 0.5 * dt);
            x += dt * k2;
            if !x.is_finite() {
                return Err(non_finite(idx, "cfm RK2 state overflow"));
            }
        }
        transported.push(x);
    }

    Ok((loss_init, loss_final, transported))
}

#[inline]
fn consistency_features(x: f64) -> [f64; 4] {
    [1.0, x, x.tanh(), x.sin()]
}

/// Distills a multi-step ODE trajectory map $(x_0 \mapsto x_1)$ into a direct 1-step consistency
/// map $f_\phi(x_0) = w_0 + w_1 x_0 + w_2 \tanh(x_0) + w_3 \sin(x_0)$, returning `(final_mse, one_step_preds)`.
pub fn consistency_distill_one_step(
    x0_x1_pairs: &[(f64, f64)],
    steps_train: usize,
    lr: f64,
) -> AxiomResult<(f64, Vec<f64>)> {
    let n = x0_x1_pairs.len();
    if n == 0 || steps_train == 0 || !lr.is_finite() || lr <= 0.0 {
        return Err(inv_arg("consistency_distill_one_step invalid inputs"));
    }
    for (idx, &(x0, x1)) in x0_x1_pairs.iter().enumerate() {
        if !x0.is_finite() || !x1.is_finite() {
            return Err(non_finite(idx, "consistency_distill_one_step pair"));
        }
    }

    let inv_n = 1.0 / (n as f64);
    let mut phis = Vec::with_capacity(n);
    let mut gram = [0.0_f64; 16];
    for &(x0, _) in x0_x1_pairs {
        let p = consistency_features(x0);
        for j in 0..4 {
            let pj = p[j] * inv_n;
            for k in j..4 {
                gram[j * 4 + k] += pj * p[k];
            }
        }
        phis.push(p);
    }
    let mut diag_max = 0.0_f64;
    for j in 0..4 {
        diag_max = diag_max.max(gram[j * 4 + j]);
    }
    let ridge = (1e-10_f64).max(1e-11 * diag_max);
    for j in 0..4 {
        gram[j * 4 + j] += ridge;
        for k in (j + 1)..4 {
            gram[k * 4 + j] = gram[j * 4 + k];
        }
    }
    ensure_finite(&gram, "consistency gram")?;
    let l_gram = cholesky_decompose_f64(4, &gram)?;
    let step_rate = lr.min(1.0);

    let mut w = [0.0_f64; 4];
    for _ in 0..steps_train {
        let mut grad = [0.0_f64; 4];
        for (i, &(_, x1)) in x0_x1_pairs.iter().enumerate() {
            let p = &phis[i];
            let pred = w[0] * p[0] + w[1] * p[1] + w[2] * p[2] + w[3] * p[3];
            let err = pred - x1;
            if !err.is_finite() {
                return Err(non_finite(i, "consistency residual overflow"));
            }
            for j in 0..4 {
                grad[j] += err * p[j] * inv_n;
            }
        }
        ensure_finite(&grad, "consistency grad")?;
        let delta = cholesky_solve_with_factor(4, &l_gram, &grad)?;
        for j in 0..4 {
            w[j] -= step_rate * delta[j];
            if !w[j].is_finite() {
                return Err(non_finite(j, "consistency weight overflow"));
            }
        }
    }

    let mut preds = Vec::with_capacity(n);
    let mut mse = 0.0_f64;
    for (i, &(_, x1)) in x0_x1_pairs.iter().enumerate() {
        let p = &phis[i];
        let pred = w[0] * p[0] + w[1] * p[1] + w[2] * p[2] + w[3] * p[3];
        let err = pred - x1;
        mse += (err * err) * inv_n;
        preds.push(pred);
    }
    ensure_finite(&preds, "consistency preds")?;
    if !mse.is_finite() {
        return Err(non_finite(0, "consistency mse overflow"));
    }
    Ok((mse, preds))
}

// ============================================================================
// 4. 1D Fourier Neural Operator (FNO) Spectral Convolution Layer
// ============================================================================

/// 1D Fourier Neural Operator layer: FFT $\to$ low-mode complex multiplication with Hermitian
/// conjugate symmetry $\to$ zero high modes $\to$ IFFT $+$ pointwise spatial bypass.
pub fn fno_spectral_conv_1d(
    u_in: &[f64],
    modes_keep: usize,
    weight_re: &[f64],
    weight_im: &[f64],
    bypass_scale: f64,
) -> AxiomResult<Vec<f64>> {
    let n = u_in.len();
    if n < 4
        || !n.is_power_of_two()
        || modes_keep == 0
        || modes_keep > n / 2
        || weight_re.len() != modes_keep
        || weight_im.len() != modes_keep
        || !bypass_scale.is_finite()
    {
        return Err(inv_arg("fno_spectral_conv_1d invalid dimensions or modes"));
    }
    ensure_finite(u_in, "fno u_in")?;
    ensure_finite(weight_re, "fno weight_re")?;
    ensure_finite(weight_im, "fno weight_im")?;

    let mut buf: Vec<(f64, f64)> = u_in.iter().map(|&v| (v, 0.0)).collect();
    fft_radix2_inplace(&mut buf, false)?;

    let mut spec = vec![(0.0_f64, 0.0_f64); n];
    // DC component (k = 0): keep strictly real so real-valued symmetry is preserved
    spec[0] = (buf[0].0 * weight_re[0] - buf[0].1 * weight_im[0], 0.0);

    // Positive modes 1..modes_keep (< n/2 when modes_keep <= n/2, strictly disjoint from n - k!)
    for k in 1..modes_keep {
        let (ur, ui) = buf[k];
        let (wr, wi) = (weight_re[k], weight_im[k]);
        let pr = ur * wr - ui * wi;
        let pi = ur * wi + ui * wr;
        if !pr.is_finite() || !pi.is_finite() {
            return Err(non_finite(k, "fno spectral product overflow"));
        }
        spec[k] = (pr, pi);
        spec[n - k] = (pr, -pi);
    }

    fft_radix2_inplace(&mut spec, true)?;

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let val = spec[i].0 + bypass_scale * u_in[i];
        if !val.is_finite() {
            return Err(non_finite(i, "fno output overflow"));
        }
        out.push(val);
    }
    Ok(out)
}

// ============================================================================
// 5. Physics-Informed Neural Network (PINN) 1D Helmholtz / Reaction-Diffusion Collocation
// ============================================================================

/// Configuration for [`pinn_1d_helmholtz_collocation`].
#[derive(Debug, Clone, Copy)]
pub struct PinnHelmholtzConfig {
    pub n_colloc: usize,
    pub n_basis: usize,
    pub lambda: f64,
    pub bc_0: f64,
    pub bc_1: f64,
}

/// Solves $-u''(x) + \lambda u(x) = f(x)$ on $[0, 1]$ with exact Dirichlet boundary lifting
/// $u_\theta(x) = (1 - x)\,\text{bc}_0 + x\,\text{bc}_1 + \sum_{k=1}^{M} \theta_k \sin(k \pi x)$
/// via physics-informed interior collocation, returning `(x_with_endpoints, u_pred_with_endpoints, pde_residual_rmse)`.
pub fn pinn_1d_helmholtz_collocation(
    cfg: PinnHelmholtzConfig,
    rhs_fn: impl Fn(f64) -> f64,
) -> AxiomResult<(Vec<f64>, Vec<f64>, f64)> {
    if cfg.n_basis == 0
        || cfg.n_colloc < cfg.n_basis
        || !cfg.lambda.is_finite()
        || !cfg.bc_0.is_finite()
        || !cfg.bc_1.is_finite()
    {
        return Err(inv_arg("pinn_1d_helmholtz_collocation invalid config"));
    }
    let mat_len = checked_mat_len(cfg.n_colloc, cfg.n_basis)?;
    let mut a_mat = vec![0.0_f64; mat_len];
    let mut b_vec = vec![0.0_f64; cfg.n_colloc];
    let mut xs_int = Vec::with_capacity(cfg.n_colloc);

    for i in 0..cfg.n_colloc {
        let xi = ((i + 1) as f64) / ((cfg.n_colloc + 1) as f64);
        let fx = rhs_fn(xi);
        if !fx.is_finite() {
            return Err(non_finite(i, "pinn rhs_fn callback returned non-finite"));
        }
        let lift = (1.0 - xi) * cfg.bc_0 + xi * cfg.bc_1;
        let rhs_adj = fx - cfg.lambda * lift;
        if !rhs_adj.is_finite() {
            return Err(non_finite(i, "pinn adjusted rhs overflow"));
        }
        b_vec[i] = rhs_adj;
        for k in 1..=cfg.n_basis {
            let k_pi = (k as f64) * PI;
            let coeff = k_pi * k_pi + cfg.lambda;
            if !coeff.is_finite() {
                return Err(non_finite(k - 1, "pinn Helmholtz eigenvalue overflow"));
            }
            a_mat[i * cfg.n_basis + (k - 1)] = coeff * (k_pi * xi).sin();
        }
        xs_int.push(xi);
    }

    let theta = qr_least_squares_f64(cfg.n_colloc, cfg.n_basis, &a_mat, &b_vec)?;

    let mut residuals = Vec::with_capacity(cfg.n_colloc);
    let mut x_all = Vec::with_capacity(cfg.n_colloc + 2);
    let mut u_all = Vec::with_capacity(cfg.n_colloc + 2);
    x_all.push(0.0);
    u_all.push(cfg.bc_0);

    for (i, &xi) in xs_int.iter().enumerate() {
        let mut u_val = (1.0 - xi) * cfg.bc_0 + xi * cfg.bc_1;
        let mut lhs_val = 0.0_f64;
        for k in 1..=cfg.n_basis {
            let s = (k as f64 * PI * xi).sin();
            u_val += theta[k - 1] * s;
            lhs_val += a_mat[i * cfg.n_basis + (k - 1)] * theta[k - 1];
        }
        let r = lhs_val - b_vec[i];
        if !r.is_finite() {
            return Err(non_finite(i, "pinn pde residual overflow"));
        }
        residuals.push(r);
        x_all.push(xi);
        u_all.push(u_val);
    }

    x_all.push(1.0);
    u_all.push(cfg.bc_1);
    ensure_finite(&u_all, "pinn u_pred_with_endpoints")?;
    let rmse = norm2_f64(&residuals) / (cfg.n_colloc as f64).sqrt();
    if !rmse.is_finite() {
        return Err(non_finite(0, "pinn residual rmse overflow"));
    }
    Ok((x_all, u_all, rmse))
}

// ============================================================================
// 6. GraphCast-Style Weather Mesh Message-Passing Neural Network (MPNN) Step
// ============================================================================

/// Directed edge message passing $m_{u\to v} = w_{uv} \tanh(W_{\text{msg}}(h_u - h_v))$ with
/// in-degree mean aggregation and residual node update $h_v' = h_v + W_{\text{upd}} \bar{m}_v$.
pub fn mpnn_weather_mesh_step(
    n_nodes: usize,
    d_feat: usize,
    node_feats: &[f64],
    edges: &[(usize, usize, f64)],
    w_msg: &[f64],
    w_upd: &[f64],
) -> AxiomResult<Vec<f64>> {
    if n_nodes == 0 || d_feat == 0 {
        return Err(inv_arg("mpnn_weather_mesh_step requires positive dimensions"));
    }
    let nd = checked_mat_len(n_nodes, d_feat)?;
    let dd = checked_mat_len(d_feat, d_feat)?;
    if node_feats.len() != nd || w_msg.len() != dd || w_upd.len() != dd {
        return Err(inv_arg("mpnn_weather_mesh_step slice length mismatch"));
    }
    ensure_finite(node_feats, "mpnn node_feats")?;
    ensure_finite(w_msg, "mpnn w_msg")?;
    ensure_finite(w_upd, "mpnn w_upd")?;

    let mut msg_acc = vec![0.0_f64; nd];
    let mut in_deg = vec![0usize; n_nodes];
    let mut diff = vec![0.0_f64; d_feat];

    for (e_idx, &(src, dst, edge_w)) in edges.iter().enumerate() {
        if !edge_w.is_finite() {
            return Err(non_finite(e_idx, "mpnn edge weight"));
        }
        if src >= n_nodes || dst >= n_nodes {
            return Err(inv_arg("mpnn_weather_mesh_step edge endpoint out of bounds"));
        }
        for k in 0..d_feat {
            let d_val = node_feats[src * d_feat + k] - node_feats[dst * d_feat + k];
            if !d_val.is_finite() {
                return Err(non_finite(e_idx, "mpnn node difference overflow"));
            }
            diff[k] = d_val;
        }
        for r in 0..d_feat {
            let row = &w_msg[r * d_feat..(r + 1) * d_feat];
            let z: f64 = row.iter().zip(diff.iter()).map(|(&w, &dv)| w * dv).sum();
            if !z.is_finite() {
                return Err(non_finite(e_idx, "mpnn pre-activation overflow"));
            }
            msg_acc[dst * d_feat + r] += edge_w * z.tanh();
        }
        in_deg[dst] += 1;
    }
    ensure_finite(&msg_acc, "mpnn aggregated messages")?;

    let mut out = node_feats.to_vec();
    for i in 0..n_nodes {
        if in_deg[i] == 0 {
            continue;
        }
        let inv_deg = 1.0 / (in_deg[i] as f64);
        let m_bar = &msg_acc[i * d_feat..(i + 1) * d_feat];
        for r in 0..d_feat {
            let row = &w_upd[r * d_feat..(r + 1) * d_feat];
            let delta: f64 = row
                .iter()
                .zip(m_bar.iter())
                .map(|(&w, &mv)| w * (mv * inv_deg))
                .sum();
            out[i * d_feat + r] += delta;
        }
    }
    ensure_finite(&out, "mpnn updated node features")?;
    Ok(out)
}

// ============================================================================
// 7. Direct Preference Optimization (DPO) Loss, Analytical Gradients & Accuracy
// ============================================================================

/// Rafailov et al. (2023) Direct Preference Optimization (`DPO`) returning
/// `(mean_loss, grad_logp_pi_win, grad_logp_pi_lose, preference_accuracy)`.
pub fn dpo_preference_loss_and_grad(
    logp_pi_win: &[f64],
    logp_pi_lose: &[f64],
    logp_ref_win: &[f64],
    logp_ref_lose: &[f64],
    beta: f64,
) -> AxiomResult<(f64, Vec<f64>, Vec<f64>, f64)> {
    let n = logp_pi_win.len();
    if n == 0
        || logp_pi_lose.len() != n
        || logp_ref_win.len() != n
        || logp_ref_lose.len() != n
        || !beta.is_finite()
        || beta <= 0.0
    {
        return Err(inv_arg("dpo_preference_loss_and_grad invalid inputs"));
    }
    ensure_finite(logp_pi_win, "dpo logp_pi_win")?;
    ensure_finite(logp_pi_lose, "dpo logp_pi_lose")?;
    ensure_finite(logp_ref_win, "dpo logp_ref_win")?;
    ensure_finite(logp_ref_lose, "dpo logp_ref_lose")?;

    let inv_n = 1.0 / (n as f64);
    let scale = beta * inv_n;
    let mut loss_sum = 0.0_f64;
    let mut grad_win = Vec::with_capacity(n);
    let mut grad_lose = Vec::with_capacity(n);
    let mut correct = 0usize;

    for i in 0..n {
        let log_ratio_w = logp_pi_win[i] - logp_ref_win[i];
        let log_ratio_l = logp_pi_lose[i] - logp_ref_lose[i];
        let z = beta * (log_ratio_w - log_ratio_l);
        if !z.is_finite() {
            return Err(non_finite(i, "dpo margin overflow"));
        }
        loss_sum += stable_softplus(-z);
        let sig_neg = stable_sigmoid(-z);
        grad_win.push(-scale * sig_neg);
        grad_lose.push(scale * sig_neg);
        if z > 0.0 {
            correct += 1;
        }
    }

    let mean_loss = loss_sum * inv_n;
    let acc = (correct as f64) * inv_n;
    if !mean_loss.is_finite() {
        return Err(non_finite(0, "dpo mean_loss overflow"));
    }
    ensure_finite(&grad_win, "dpo grad_win")?;
    ensure_finite(&grad_lose, "dpo grad_lose")?;
    Ok((mean_loss, grad_win, grad_lose, acc))
}

// ============================================================================
// 8. Lion (EvoLved Sign Momentum) & Sharpness-Aware Minimization (SAM)
// ============================================================================

/// Hyperparameters for [`lion_optimizer_step`].
#[derive(Debug, Clone, Copy)]
pub struct LionConfig {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub weight_decay: f64,
}

/// Chen et al. (2023) `Lion` optimizer step with decoupled weight decay and exact `sign(0) = 0`.
pub fn lion_optimizer_step(
    params: &mut [f64],
    momentum: &mut [f64],
    grads: &[f64],
    cfg: LionConfig,
) -> AxiomResult<()> {
    let n = params.len();
    if n == 0
        || momentum.len() != n
        || grads.len() != n
        || !cfg.lr.is_finite()
        || cfg.lr <= 0.0
        || !cfg.beta1.is_finite()
        || !(0.0..1.0).contains(&cfg.beta1)
        || !cfg.beta2.is_finite()
        || !(0.0..1.0).contains(&cfg.beta2)
        || !cfg.weight_decay.is_finite()
        || cfg.weight_decay < 0.0
    {
        return Err(inv_arg("lion_optimizer_step invalid arguments or config"));
    }
    ensure_finite(params, "lion params")?;
    ensure_finite(momentum, "lion momentum")?;
    ensure_finite(grads, "lion grads")?;

    let mut next_p = Vec::with_capacity(n);
    let mut next_m = Vec::with_capacity(n);
    for i in 0..n {
        let c = cfg.beta1 * momentum[i] + (1.0 - cfg.beta1) * grads[i];
        if !c.is_finite() {
            return Err(non_finite(i, "lion interpolated momentum overflow"));
        }
        let sgn = if c > 0.0 {
            1.0
        } else if c < 0.0 {
            -1.0
        } else {
            0.0
        };
        next_p.push(params[i] - cfg.lr * (sgn + cfg.weight_decay * params[i]));
        next_m.push(cfg.beta2 * momentum[i] + (1.0 - cfg.beta2) * grads[i]);
    }

    ensure_finite(&next_p, "lion updated params")?;
    ensure_finite(&next_m, "lion updated momentum")?;
    params.copy_from_slice(&next_p);
    momentum.copy_from_slice(&next_m);
    Ok(())
}

/// Foret et al. (2021) Sharpness-Aware Minimization (`SAM`) ascent-perturbation & descent step.
pub fn sam_perturbation_and_step(
    params: &mut [f64],
    grad_base: &[f64],
    rho: f64,
    lr: f64,
    eval_grad_at: impl Fn(&[f64]) -> Vec<f64>,
) -> AxiomResult<Vec<f64>> {
    let n = params.len();
    if n == 0 || grad_base.len() != n || !rho.is_finite() || rho <= 0.0 || !lr.is_finite() || lr <= 0.0 {
        return Err(inv_arg("sam_perturbation_and_step invalid inputs"));
    }
    ensure_finite(params, "sam params")?;
    ensure_finite(grad_base, "sam grad_base")?;

    let g_norm = norm2_f64(grad_base);
    if !g_norm.is_finite() {
        return Err(non_finite(0, "sam grad_base norm overflow"));
    }
    let mut theta_adv = Vec::with_capacity(n);
    for i in 0..n {
        let p_adv = if g_norm > 0.0 {
            params[i] + rho * (grad_base[i] / g_norm)
        } else {
            params[i]
        };
        theta_adv.push(p_adv);
    }
    ensure_finite(&theta_adv, "sam perturbed params")?;

    let g_sam = eval_grad_at(&theta_adv);
    if g_sam.len() != n {
        return Err(inv_arg(
            "sam_perturbation_and_step callback returned wrong gradient length",
        ));
    }
    ensure_finite(&g_sam, "sam callback gradient")?;

    let mut next_p = Vec::with_capacity(n);
    for i in 0..n {
        next_p.push(params[i] - lr * g_sam[i]);
    }
    ensure_finite(&next_p, "sam updated params")?;
    params.copy_from_slice(&next_p);
    Ok(g_sam)
}

// ============================================================================
// 9. Twin-Q Clipped Double Bellman Backup (TD3 Overestimation Bias Mitigation)
// ============================================================================

/// Fujimoto et al. (2018) TD3 Clipped Double Q-learning backup returning `(y_clipped, y_naive)`.
pub fn twin_q_clipped_double_backup(
    q1_next: &[f64],
    q2_next: &[f64],
    reward: f64,
    gamma: f64,
) -> AxiomResult<(f64, f64)> {
    let n_act = q1_next.len();
    if n_act == 0
        || q2_next.len() != n_act
        || !reward.is_finite()
        || !gamma.is_finite()
        || !(0.0..=1.0).contains(&gamma)
    {
        return Err(inv_arg("twin_q_clipped_double_backup invalid inputs"));
    }
    ensure_finite(q1_next, "twin_q q1_next")?;
    ensure_finite(q2_next, "twin_q q2_next")?;

    let mut a_star = 0usize;
    let mut best_q1 = q1_next[0];
    for (a, &q) in q1_next.iter().enumerate().skip(1) {
        if q > best_q1 {
            best_q1 = q;
            a_star = a;
        }
    }

    let y_clipped = reward + gamma * best_q1.min(q2_next[a_star]);
    let y_naive = reward + gamma * best_q1;
    if !y_clipped.is_finite() || !y_naive.is_finite() {
        return Err(non_finite(0, "twin_q backup overflow"));
    }
    Ok((y_clipped, y_naive))
}

// ============================================================================
// 10. TIES-Merging: Trim, Elect Sign & Disjoint Merge of Fine-Tuned Task Vectors
// ============================================================================

/// Yadav et al. (2023) `TIES-Merging` resolving parameter interference across multi-task deltas.
pub fn ties_merge_task_vectors(
    task_deltas: &[Vec<f64>],
    keep_ratio: f64,
) -> AxiomResult<Vec<f64>> {
    let n_tasks = task_deltas.len();
    if n_tasks == 0 || !keep_ratio.is_finite() || keep_ratio <= 0.0 || keep_ratio > 1.0 {
        return Err(inv_arg("ties_merge_task_vectors invalid task count or keep_ratio"));
    }
    let d = task_deltas[0].len();
    if d == 0 {
        return Err(inv_arg("ties_merge_task_vectors empty parameter vector"));
    }
    for vec in task_deltas {
        if vec.len() != d {
            return Err(inv_arg("ties_merge_task_vectors inconsistent task vector lengths"));
        }
        ensure_finite(vec, "ties_merge task_delta")?;
    }

    let raw_keep = keep_ratio * (d as f64);
    let k_keep = if raw_keep <= 1e-12 {
        1
    } else {
        ((raw_keep - 1e-12).ceil() as usize).clamp(1, d)
    };

    // Step 1: Trim each task vector to top-k_keep magnitudes
    let mut trimmed = vec![vec![0.0_f64; d]; n_tasks];
    for (t, delta) in task_deltas.iter().enumerate() {
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&i, &j| {
            delta[j]
                .abs()
                .total_cmp(&delta[i].abs())
                .then_with(|| i.cmp(&j))
        });
        for &idx in &order[..k_keep] {
            trimmed[t][idx] = delta[idx];
        }
    }

    // Steps 2 & 3: Elect dominant sign per coordinate and disjoint-average matching entries
    let mut merged = vec![0.0_f64; d];
    for i in 0..d {
        let mut total_mass = 0.0_f64;
        for row in &trimmed {
            total_mass += row[i];
        }
        if !total_mass.is_finite() {
            return Err(non_finite(i, "ties_merge mass sum overflow"));
        }
        if total_mass == 0.0 {
            continue;
        }
        let pos_elected = total_mass > 0.0;
        let mut sum_agree = 0.0_f64;
        let mut cnt_agree = 0usize;
        for row in &trimmed {
            let v = row[i];
            if (pos_elected && v > 0.0) || (!pos_elected && v < 0.0) {
                sum_agree += v;
                cnt_agree += 1;
            }
        }
        if cnt_agree > 0 {
            merged[i] = sum_agree / (cnt_agree as f64);
        }
    }

    ensure_finite(&merged, "ties_merge output")?;
    Ok(merged)
}

// ============================================================================
// 11. Activation-Aware Weight Quantization (AWQ) Salient-Channel INT4 vs RTN
// ============================================================================

fn quant_dequant_int4_rows(
    rows: usize,
    cols: usize,
    weights: &[f64],
    col_scales: &[f64],
) -> AxiomResult<Vec<f64>> {
    let mut out = vec![0.0_f64; rows * cols];
    let mut scaled_row = vec![0.0_f64; cols];
    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        let mut max_abs = 0.0_f64;
        for c in 0..cols {
            let sv = row[c] * col_scales[c];
            if !sv.is_finite() {
                return Err(non_finite(r * cols + c, "awq scaled weight overflow"));
            }
            scaled_row[c] = sv;
            let av = sv.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        if max_abs == 0.0 {
            continue;
        }
        for c in 0..cols {
            let q = ((scaled_row[c] / max_abs) * 7.0).round().clamp(-7.0, 7.0);
            let deq = ((q / 7.0) * max_abs) / col_scales[c];
            if !deq.is_finite() {
                return Err(non_finite(r * cols + c, "awq dequantized weight overflow"));
            }
            out[r * cols + c] = deq;
        }
    }
    Ok(out)
}

/// Lin et al. (2024) `AWQ` per-channel activation-scaled symmetric INT4 (`[-7, 7]`) quantization
/// returning `(awq_w_hat, rtn_w_hat)`.
pub fn awq_salient_channel_quantize_int4(
    rows: usize,
    cols: usize,
    weights: &[f64],
    act_rms_per_col: &[f64],
    protect_alpha: f64,
) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    if rows == 0
        || cols == 0
        || checked_mat_len(rows, cols)? != weights.len()
        || act_rms_per_col.len() != cols
        || !protect_alpha.is_finite()
        || !(0.0..=1.0).contains(&protect_alpha)
    {
        return Err(inv_arg("awq_salient_channel_quantize_int4 invalid inputs"));
    }
    ensure_finite(weights, "awq weights")?;
    ensure_finite(act_rms_per_col, "awq act_rms_per_col")?;
    if act_rms_per_col.iter().any(|&v| v <= 0.0) {
        return Err(inv_arg(
            "awq_salient_channel_quantize_int4 requires strictly positive act_rms_per_col",
        ));
    }

    let mut scales = Vec::with_capacity(cols);
    for (c, &rms) in act_rms_per_col.iter().enumerate() {
        let s = rms.powf(protect_alpha);
        if !s.is_finite() || s <= 0.0 {
            return Err(non_finite(c, "awq channel scale overflow/underflow"));
        }
        scales.push(s);
    }
    let unit_scales = vec![1.0_f64; cols];

    let awq_w_hat = quant_dequant_int4_rows(rows, cols, weights, &scales)?;
    let rtn_w_hat = quant_dequant_int4_rows(rows, cols, weights, &unit_scales)?;
    Ok((awq_w_hat, rtn_w_hat))
}

// ============================================================================
// 12. Matryoshka Representation Learning (MRL) Multi-Granularity Prefix Cosine Retrieval
// ============================================================================

/// Kusupati et al. (2022) Matryoshka multi-prefix L2-normalized cosine similarity scores
/// returning `[prefix_dims.len()][n_candidates]`.
pub fn matryoshka_prefix_cosine_scores(
    d_full: usize,
    query: &[f64],
    candidates: &[f64],
    prefix_dims: &[usize],
) -> AxiomResult<Vec<Vec<f64>>> {
    if d_full == 0
        || query.len() != d_full
        || candidates.is_empty()
        || !candidates.len().is_multiple_of(d_full)
        || prefix_dims.is_empty()
        || prefix_dims.iter().any(|&m| m == 0 || m > d_full)
    {
        return Err(inv_arg("matryoshka_prefix_cosine_scores invalid dimensions"));
    }
    ensure_finite(query, "matryoshka query")?;
    ensure_finite(candidates, "matryoshka candidates")?;

    let n_cand = candidates.len() / d_full;
    let mut all_scores = Vec::with_capacity(prefix_dims.len());

    for &m in prefix_dims {
        let q_sub = &query[..m];
        let q_norm = norm2_f64(q_sub);
        if !q_norm.is_finite() {
            return Err(non_finite(0, "matryoshka query norm overflow"));
        }
        let mut tier_scores = Vec::with_capacity(n_cand);
        for c in 0..n_cand {
            let c_sub = &candidates[c * d_full..c * d_full + m];
            let c_norm = norm2_f64(c_sub);
            if !c_norm.is_finite() {
                return Err(non_finite(c, "matryoshka candidate norm overflow"));
            }
            let cos = if q_norm == 0.0 || c_norm == 0.0 {
                0.0
            } else {
                let s: f64 = (0..m)
                    .map(|k| (q_sub[k] / q_norm) * (c_sub[k] / c_norm))
                    .sum();
                s.clamp(-1.0, 1.0)
            };
            tier_scores.push(cos);
        }
        all_scores.push(tier_scores);
    }

    Ok(all_scores)
}

// ============================================================================
// 13. Bonawitz et al. (2017) Pairwise-Masked Secure Aggregation Round (SecAgg)
// ============================================================================

/// Pairwise additive PRG masking over `K >= 2` federated clients using `Philox4x32` streams
/// `(base_seed, (i << 32) | j)`, returning `(masked_uploads, server_sum)`.
pub fn bonawitz_secure_aggregation_round(
    client_grads: &[Vec<f64>],
    base_seed: u64,
) -> AxiomResult<(Vec<Vec<f64>>, Vec<f64>)> {
    let k_clients = client_grads.len();
    if k_clients < 2 || k_clients > (u32::MAX as usize) {
        return Err(inv_arg(
            "bonawitz_secure_aggregation_round requires at least 2 clients",
        ));
    }
    let d = client_grads[0].len();
    if d == 0 {
        return Err(inv_arg("bonawitz_secure_aggregation_round empty gradient vector"));
    }
    for g in client_grads {
        if g.len() != d {
            return Err(inv_arg(
                "bonawitz_secure_aggregation_round inconsistent client gradient lengths",
            ));
        }
        ensure_finite(g, "secagg client_grad")?;
    }

    let mut max_abs = 0.0_f64;
    for g in client_grads {
        for &v in g {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
    }
    // Scale the exact power-of-two dyadic mask quantum to the round's exponent bound so masks
    // strongly obfuscate uploads across arbitrary scales (1e-16 to 1e20+) with exact cancellation!
    let mask_scale = if max_abs > 0.0 {
        let exp = (max_abs.log2().floor() as i32).clamp(-990, 980);
        ((exp - 25) as f64).exp2()
    } else {
        (-25.0_f64).exp2()
    };

    let mut uploads: Vec<Vec<f64>> = client_grads.to_vec();
    for i in 0..k_clients {
        for j in (i + 1)..k_clients {
            let pair_stream = ((i as u64) << 32) | (j as u64);
            let mut rng = Philox4x32::new(base_seed, pair_stream);
            let mut c = 0usize;
            while c < d {
                let words = rng.next_u32x4();
                for &w in &words {
                    if c >= d {
                        break;
                    }
                    let mask_val = ((w as i32) as f64) * mask_scale;
                    uploads[i][c] += mask_val;
                    uploads[j][c] -= mask_val;
                    c += 1;
                }
            }
        }
    }

    for u in &uploads {
        ensure_finite(u, "secagg masked upload")?;
    }

    let mut server_sum = Vec::with_capacity(d);
    for c in 0..d {
        let mut acc = NeumaierSum::new();
        for u in &uploads {
            acc.push(u[c]);
        }
        let s = acc.finish();
        if !s.is_finite() {
            return Err(non_finite(c, "secagg server_sum overflow"));
        }
        server_sum.push(s);
    }

    Ok((uploads, server_sum))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mamba2_ssd_recurrent_and_quadratic_duality_match_to_machine_precision() {
        let t_len = 16;
        let d_state = 4;
        let a_decay: Vec<f64> = (0..t_len)
            .map(|t| 0.75 + 0.20 * ((t as f64) * 0.4).sin().abs())
            .collect();
        let b_proj: Vec<f64> = (0..(t_len * d_state))
            .map(|i| ((i as f64) * 0.37).cos() * 0.5)
            .collect();
        let c_proj: Vec<f64> = (0..(t_len * d_state))
            .map(|i| ((i as f64) * 0.29).sin() * 0.6)
            .collect();
        let x_seq: Vec<f64> = (0..t_len).map(|t| ((t as f64) * 0.53).sin()).collect();

        let (y_rec, y_ssd) =
            mamba2_ssd_dual_forward(&a_decay, &b_proj, &c_proj, &x_seq, d_state).unwrap();
        assert_eq!(y_rec.len(), t_len);
        for t in 0..t_len {
            assert!(
                (y_rec[t] - y_ssd[t]).abs() < 1e-13,
                "t={t}: rec={}, ssd={}",
                y_rec[t],
                y_ssd[t]
            );
        }
    }

    #[test]
    fn aux_free_moe_balances_imbalanced_expert_loads_without_distorting_unbiased_gates() {
        let n_tokens = 24;
        let n_experts = 4;
        // Expert 0 initially dominates every token's raw affinity score while tokens have heterogeneous secondary preferences
        let mut scores = Vec::with_capacity(n_tokens * n_experts);
        for t in 0..n_tokens {
            let tf = (t as f64) * 0.65;
            scores.extend_from_slice(&[
                2.0 + 0.25 * tf.cos(),
                0.35 * tf.sin(),
                0.35 * (1.7 * tf).cos(),
                -0.35 * (0.9 * tf).sin(),
            ]);
        }
        let mut biases = vec![0.0; n_experts];
        let (_, loads_init) =
            aux_loss_free_moe_route_and_adapt(n_tokens, n_experts, &scores, &mut biases, 2, 0.08)
                .unwrap();
        assert_eq!(loads_init[0], n_tokens);

        let mut final_loads = loads_init;
        let mut final_routes = Vec::new();
        for _ in 0..32 {
            let (r, l) = aux_loss_free_moe_route_and_adapt(
                n_tokens,
                n_experts,
                &scores,
                &mut biases,
                2,
                0.08,
            )
            .unwrap();
            final_routes = r;
            final_loads = l;
        }
        // Every expert now receives balanced traffic and gates per token still sum to 1.0
        assert!(final_loads.iter().all(|&c| c >= 6), "loads={final_loads:?}");
        for tok in &final_routes {
            let w_sum: f64 = tok.iter().map(|x| x.1).sum();
            assert!((w_sum - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn flow_matching_and_consistency_distillation_transport_1d_distribution() {
        let n = 48;
        let x0: Vec<f64> = (0..n)
            .map(|i| -1.5 + 3.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        let x1: Vec<f64> = x0.iter().map(|&x| 1.6 * x + 2.2).collect();

        let (loss_init, loss_final, x1_hat) =
            conditional_ot_flow_matching_1d(&x0, &x1, 250, 0.15, 32, 42).unwrap();
        assert!(
            loss_final < 0.02 * loss_init,
            "init={loss_init}, final={loss_final}"
        );
        let transport_mae: f64 = x1_hat
            .iter()
            .zip(x1.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum::<f64>()
            / (n as f64);
        assert!(transport_mae < 0.15, "transport_mae={transport_mae}");

        let pairs: Vec<(f64, f64)> = x0
            .iter()
            .map(|&x| (x, 1.5 * x - 0.8 * x.tanh() + 0.5))
            .collect();
        let (mse, preds) = consistency_distill_one_step(&pairs, 250, 0.2).unwrap();
        assert!(mse < 1e-4, "distill mse={mse}");
        assert_eq!(preds.len(), n);
    }

    #[test]
    fn fno_is_resolution_invariant_and_pinn_solves_helmholtz_to_sub_1e10() {
        // Band-limited periodic signal evaluated at N = 16 vs N = 64
        let eval_u = |x: f64| 0.7 + 1.2 * (2.0 * PI * x).cos() - 0.45 * (4.0 * PI * x).sin();
        let u16: Vec<f64> = (0..16).map(|j| eval_u((j as f64) / 16.0)).collect();
        let u64: Vec<f64> = (0..64).map(|j| eval_u((j as f64) / 64.0)).collect();
        let w_re = [1.5, 0.8, -0.4, 0.25];
        let w_im = [0.0, -0.3, 0.6, -0.1];

        let y16 = fno_spectral_conv_1d(&u16, 4, &w_re, &w_im, 0.35).unwrap();
        let y64 = fno_spectral_conv_1d(&u64, 4, &w_re, &w_im, 0.35).unwrap();
        for j in 0..16 {
            assert!(
                (y16[j] - y64[4 * j]).abs() < 1e-12,
                "j={j}: y16={}, y64={}",
                y16[j],
                y64[4 * j]
            );
        }

        // Exact manufactured Helmholtz solution: u(x) = (1 - x)*0.5 + x*1.5 + 0.8*sin(pi*x) - 0.3*sin(2*pi*x)
        let cfg = PinnHelmholtzConfig {
            n_colloc: 24,
            n_basis: 6,
            lambda: 2.5,
            bc_0: 0.5,
            bc_1: 1.5,
        };
        let exact_u = |x: f64| {
            (1.0 - x) * 0.5 + x * 1.5 + 0.8 * (PI * x).sin() - 0.3 * (2.0 * PI * x).sin()
        };
        let rhs_f = |x: f64| {
            let u_xx =
                -0.8 * PI * PI * (PI * x).sin() + 0.3 * 4.0 * PI * PI * (2.0 * PI * x).sin();
            -u_xx + cfg.lambda * exact_u(x)
        };
        let (xs, us, rmse) = pinn_1d_helmholtz_collocation(cfg, rhs_f).unwrap();
        assert!(rmse < 1e-12, "rmse={rmse}");
        assert!((us[0] - cfg.bc_0).abs() < 1e-15);
        assert!((*us.last().unwrap() - cfg.bc_1).abs() < 1e-15);
        for (&x, &u) in xs.iter().zip(us.iter()) {
            assert!((u - exact_u(x)).abs() < 1e-12);
        }
    }

    #[test]
    fn mpnn_dpo_gradcheck_lion_and_sam_succeed() {
        let feats = vec![1.0, -0.5, 0.2, 0.8, -0.4, 1.2];
        let edges = vec![(0, 1, 0.8), (1, 2, 1.1), (2, 0, 0.5), (0, 2, 0.4)];
        let w_msg = vec![0.5, -0.2, 0.3, 0.7];
        let w_upd = vec![0.4, 0.1, -0.3, 0.6];
        let out_mpnn = mpnn_weather_mesh_step(3, 2, &feats, &edges, &w_msg, &w_upd).unwrap();
        assert_eq!(out_mpnn.len(), 6);
        assert!(out_mpnn.iter().zip(feats.iter()).any(|(a, b)| (a - b).abs() > 1e-3));

        // DPO finite-difference gradient check
        let mut pi_w = vec![-1.1, -0.7, -1.8, -0.5];
        let mut pi_l = vec![-1.6, -1.2, -1.4, -1.3];
        let ref_w = vec![-1.3, -0.9, -1.7, -0.8];
        let ref_l = vec![-1.4, -1.0, -1.5, -1.1];
        let beta = 0.25;
        let (loss0, gw, gl, acc) =
            dpo_preference_loss_and_grad(&pi_w, &pi_l, &ref_w, &ref_l, beta).unwrap();
        assert!(loss0 > 0.0 && (acc - 0.75).abs() < 1e-12);
        let eps = 1e-6;
        for i in 0..4 {
            let orig = pi_w[i];
            pi_w[i] = orig + eps;
            let (lp, _, _, _) =
                dpo_preference_loss_and_grad(&pi_w, &pi_l, &ref_w, &ref_l, beta).unwrap();
            pi_w[i] = orig - eps;
            let (lm, _, _, _) =
                dpo_preference_loss_and_grad(&pi_w, &pi_l, &ref_w, &ref_l, beta).unwrap();
            pi_w[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert!((fd - gw[i]).abs() < 1e-9, "gw fd={fd}, ana={}", gw[i]);

            let orig_l = pi_l[i];
            pi_l[i] = orig_l + eps;
            let (lp2, _, _, _) =
                dpo_preference_loss_and_grad(&pi_w, &pi_l, &ref_w, &ref_l, beta).unwrap();
            pi_l[i] = orig_l - eps;
            let (lm2, _, _, _) =
                dpo_preference_loss_and_grad(&pi_w, &pi_l, &ref_w, &ref_l, beta).unwrap();
            pi_l[i] = orig_l;
            let fd_l = (lp2 - lm2) / (2.0 * eps);
            assert!((fd_l - gl[i]).abs() < 1e-9, "gl fd={fd_l}, ana={}", gl[i]);
        }

        // Lion & SAM reduce quadratic objective f(p) = 0.5 * (4*p0^2 + p1^2)
        let mut p_lion = vec![1.5, -1.2];
        let mut m_lion = vec![0.0, 0.0];
        let lcfg = LionConfig {
            lr: 0.015,
            beta1: 0.9,
            beta2: 0.92,
            weight_decay: 0.01,
        };
        for _ in 0..160 {
            let g = [4.0 * p_lion[0], p_lion[1]];
            lion_optimizer_step(&mut p_lion, &mut m_lion, &g, lcfg).unwrap();
        }
        assert!(norm2_f64(&p_lion) < 0.15, "p_lion={p_lion:?}");

        let mut p_sam = vec![1.5, -1.2];
        for _ in 0..30 {
            let g0 = [4.0 * p_sam[0], p_sam[1]];
            let _ = sam_perturbation_and_step(&mut p_sam, &g0, 0.05, 0.1, |th| {
                vec![4.0 * th[0], th[1]]
            })
            .unwrap();
        }
        assert!(norm2_f64(&p_sam) < 0.15, "p_sam={p_sam:?}");
    }

    #[test]
    fn twin_q_ties_awq_matryoshka_and_bonawitz_secagg_succeed() {
        // 1. Twin-Q reduces maximization bias across noisy zero-mean Q estimates
        let q1 = [0.1, 1.4, -0.3, 0.5];
        let q2 = [0.2, 0.6, -0.1, 0.7];
        let (y_clip, y_naive) = twin_q_clipped_double_backup(&q1, &q2, 1.0, 0.99).unwrap();
        assert!(y_clip < y_naive);
        assert!((y_clip - (1.0 + 0.99 * 0.6)).abs() < 1e-12);
        assert!((y_naive - (1.0 + 0.99 * 1.4)).abs() < 1e-12);

        // 2. TIES-Merging trims small noise and resolves sign conflict
        let deltas = vec![
            vec![3.0, -0.05, -2.0, 0.01],
            vec![2.0, 0.04, -4.0, -0.02],
            vec![-1.0, 2.50, 1.0, 0.03],
        ];
        let merged = ties_merge_task_vectors(&deltas, 0.5).unwrap();
        // Top-2 per task:
        // t0: [3.0, 0, -2.0, 0], t1: [2.0, 0, -4.0, 0], t2: [-1.0, 2.5, 0, 0]
        // col 0 sum = 4.0 > 0 -> avg(3.0, 2.0) = 2.5
        // col 1 sum = 2.5 > 0 -> avg(2.5) = 2.5
        // col 2 sum = -6.0 < 0 -> avg(-2.0, -4.0) = -3.0
        // col 3 sum = 0 -> 0.0
        assert!((merged[0] - 2.5).abs() < 1e-12);
        assert!((merged[1] - 2.5).abs() < 1e-12);
        assert!((merged[2] + 3.0).abs() < 1e-12);
        assert!(merged[3].abs() < 1e-12);

        // 3. AWQ reduces activation-weighted quantization MSE vs naive RTN
        let rows = 4;
        let cols = 16;
        let weights: Vec<f64> = (0..(rows * cols))
            .map(|i| ((i as f64) * 0.73).sin() * 0.4)
            .collect();
        let mut act_rms = vec![1.0; cols];
        act_rms[0] = 60.0; // salient outlier activation channel!
        act_rms[7] = 45.0;
        let (awq_w, rtn_w) =
            awq_salient_channel_quantize_int4(rows, cols, &weights, &act_rms, 0.6).unwrap();
        let weighted_mse = |w_hat: &[f64]| -> f64 {
            let mut err = 0.0;
            for r in 0..rows {
                for c in 0..cols {
                    let d = (weights[r * cols + c] - w_hat[r * cols + c]) * act_rms[c];
                    err += d * d;
                }
            }
            err / ((rows * cols) as f64)
        };
        assert!(
            weighted_mse(&awq_w) < 0.40 * weighted_mse(&rtn_w),
            "awq={}, rtn={}",
            weighted_mse(&awq_w),
            weighted_mse(&rtn_w)
        );

        // 4. Matryoshka prefix retrieval ranks matching document #1 highest across all prefix tiers
        let query = vec![1.0, 0.8, -0.5, 0.3, 0.2, -0.1, 0.4, 0.6];
        let mut cands = Vec::new();
        cands.extend_from_slice(&[-1.0, -0.7, 0.4, -0.2, 0.1, 0.3, -0.5, -0.2]);
        cands.extend_from_slice(&[0.95, 0.82, -0.48, 0.29, 0.19, -0.12, 0.39, 0.58]);
        cands.extend_from_slice(&[0.1, -0.9, 0.7, 0.2, -0.4, 0.8, -0.1, 0.0]);
        let m_scores = matryoshka_prefix_cosine_scores(8, &query, &cands, &[2, 4, 8]).unwrap();
        assert_eq!(m_scores.len(), 3);
        for tier in &m_scores {
            assert!(tier[1] > tier[0] && tier[1] > tier[2] && tier[1] > 0.99);
        }

        // 5. Bonawitz SecAgg recovers exact sum (< 1e-12) while individual uploads are masked
        let client_grads = vec![
            vec![0.12, -0.45, 1.05, 0.03, -0.88],
            vec![-0.34, 0.78, -0.22, 0.51, 0.19],
            vec![0.61, 0.11, -0.40, -0.14, 0.42],
            vec![-0.09, -0.24, 0.37, 0.20, -0.13],
        ];
        let (uploads, server_sum) =
            bonawitz_secure_aggregation_round(&client_grads, 202708).unwrap();
        for (u, g) in uploads.iter().zip(client_grads.iter()) {
            let diff: Vec<f64> = u.iter().zip(g.iter()).map(|(a, b)| a - b).collect();
            assert!(norm2_f64(&diff) > 10.0, "upload was not obfuscated!");
        }
        for c in 0..5 {
            let exact: f64 = client_grads.iter().map(|g| g[c]).sum();
            assert!(
                (server_sum[c] - exact).abs() < 1e-12,
                "c={c}: got {}, exact {exact}",
                server_sum[c]
            );
        }
    }

    #[test]
    fn frontier_v8_adversarial_nan_callback_and_bounds_guards() {
        assert!(mamba2_ssd_dual_forward(&[0.0], &[1.0], &[1.0], &[1.0], 1).is_err());
        assert!(mamba2_ssd_dual_forward(&[1.1], &[1.0], &[1.0], &[1.0], 1).is_err());
        assert!(fno_spectral_conv_1d(&[1.0, 2.0, 3.0], 1, &[1.0], &[0.0], 0.0).is_err());
        let pcfg = PinnHelmholtzConfig {
            n_colloc: 4,
            n_basis: 2,
            lambda: 1.0,
            bc_0: 0.0,
            bc_1: 0.0,
        };
        assert!(pinn_1d_helmholtz_collocation(pcfg, |_| f64::NAN).is_err());
        let mut p = [1.0, 2.0];
        assert!(sam_perturbation_and_step(&mut p, &[0.1, 0.2], 0.05, 0.1, |_| {
            vec![f64::INFINITY, 0.0]
        })
        .is_err());
        assert_eq!(p, [1.0, 2.0]); // atomic: unchanged on callback failure!
        assert!(bonawitz_secure_aggregation_round(&[vec![1.0, 2.0]], 1).is_err());
        assert!(ties_merge_task_vectors(&[vec![1.0, f64::NAN]], 0.5).is_err());
        assert!(
            awq_salient_channel_quantize_int4(1, 2, &[1.0, 2.0], &[1.0, 0.0], 0.5).is_err()
        );
    }

    #[test]
    fn adversarial_v9_secagg_dyadic_scale_awq_subnormal_sam_cfm_mamba2_and_pinn() {
        // [II-C03a] Macro-scale [1e20, -1e20, 0.0]: masks every client by ~1e21 and cancels within < 1e-12 * 1e20
        let macro_grads = vec![vec![1e20], vec![-1e20], vec![0.0]];
        let (up_hi, sum_hi) = bonawitz_secure_aggregation_round(&macro_grads, 9001).unwrap();
        for (u, g) in up_hi.iter().zip(macro_grads.iter()) {
            assert!(
                (u[0] - g[0]).abs() > 1e20,
                "macro upload {} was not masked relative to {}",
                u[0],
                g[0]
            );
        }
        assert!(
            sum_hi[0].abs() < 1e-12 * 1e20,
            "macro secagg sum residual too large: {}",
            sum_hi[0]
        );

        // [II-C03b] Micro-scale [1e-16, 1e-16]: masks every client and recovers exact 2e-16
        let micro_grads = vec![vec![1e-16], vec![1e-16]];
        let (up_lo, sum_lo) = bonawitz_secure_aggregation_round(&micro_grads, 9002).unwrap();
        for u in &up_lo {
            assert!((u[0] - 1e-16).abs() > 5e-16, "micro upload not masked: {}", u[0]);
        }
        assert!(
            (sum_lo[0] - 2e-16).abs() < 1e-28,
            "micro secagg sum lost signal: got {}",
            sum_lo[0]
        );

        // [II-H06] Large-scale 1e8 CFM and Consistency Distillation where tanh(x) == 1.0 == const
        let x0_big = [1.0e8, 2.0e8, 3.0e8, 4.0e8];
        let x1_big = [1.5e8, 3.0e8, 4.5e8, 6.0e8];
        let (l0, lf, x_hat) =
            conditional_ot_flow_matching_1d(&x0_big, &x1_big, 80, 0.3, 16, 7).unwrap();
        assert!(lf < l0 && x_hat.iter().all(|v| v.is_finite()));

        let pairs_big: Vec<(f64, f64)> = x0_big.iter().copied().zip(x1_big).collect();
        let (mse_big, preds_big) = consistency_distill_one_step(&pairs_big, 80, 0.5).unwrap();
        assert!(mse_big.is_finite() && preds_big.iter().all(|v| v.is_finite()));

        // [II-H08] Subnormal 5e-324 AWQ INT4 quantization must never underflow step = max_abs / 7 to 0/0 = NaN
        let sub = f64::from_bits(1); // ~5e-324
        let (awq_sub, rtn_sub) =
            awq_salient_channel_quantize_int4(1, 3, &[sub, 0.0, -sub], &[1.0, 2.0, 1.0], 0.5)
                .unwrap();
        assert_eq!(awq_sub[0], sub);
        assert_eq!(awq_sub[1], 0.0);
        assert_eq!(awq_sub[2], -sub);
        assert_eq!(rtn_sub, vec![sub, 0.0, -sub]);

        // [II-M15] SAM with sub-1e-15 gradient norm steps along exact unit direction of radius rho
        let mut p_tiny = [1.0, 2.0];
        let seen_adv = sam_perturbation_and_step(&mut p_tiny, &[3e-300, 4e-300], 0.05, 0.1, |adv| {
            adv.to_vec()
        })
        .unwrap();
        assert!((seen_adv[0] - 1.03).abs() < 1e-12 && (seen_adv[1] - 2.04).abs() < 1e-12);

        let mut p_zero = [1.0, 2.0];
        let _ = sam_perturbation_and_step(&mut p_zero, &[0.0, 0.0], 0.05, 0.1, |adv| {
            assert_eq!(adv, &[1.0, 2.0]);
            vec![0.0, 0.0]
        })
        .unwrap();

        // [II-L17a] Mamba-2 SSD avoids premature ck * bk overflow when x_seq compensates scale
        let (y_rec, y_ssd) =
            mamba2_ssd_dual_forward(&[0.9, 0.8], &[1e200, 1e200], &[1e200, 1e200], &[1e-200, 0.0], 1)
                .unwrap();
        assert!((y_rec[0] - 1e200).abs() < 1e186 && (y_rec[0] - y_ssd[0]).abs() < 1e186);
        assert!((y_rec[1] - y_ssd[1]).abs() < 1e186);

        // [II-L17b] PINN Helmholtz with 1e180 scale avoids sq_res = r * r overflow via norm2_f64
        let pcfg_hi = PinnHelmholtzConfig {
            n_colloc: 8,
            n_basis: 3,
            lambda: 1.0,
            bc_0: 1e180,
            bc_1: 2e180,
        };
        let (_, u_hi, rmse_hi) =
            pinn_1d_helmholtz_collocation(pcfg_hi, |x| (1.0 - x) * 1e180 + x * 2e180).unwrap();
        assert!(rmse_hi.is_finite() && u_hi.iter().all(|v| v.is_finite()));
    }
}
