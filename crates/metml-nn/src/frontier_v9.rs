//! Frontier v0.9.0 Mechanistic Interpretability, Certified Adversarial Robustness,
//! Continual & Meta Fast-Weight Learning, Test-Time Verification, Reference-Free Alignment,
//! Offline/MaxEnt Reinforcement Learning, Geometric Equivariant & Clifford Deep Learning,
//! Neural Audio Codec Quantization, Diffusion Tweedie Denoising, and LLM Watermarking:
//! - Top-K Sparse Autoencoder (`SAE`) & Meng et al. Causal Activation Patching
//! - Interval Bound Propagation (`IBP`) & Cohen Randomized Smoothing Certified $L_2$ Radius
//! - Kirkpatrick Elastic Weight Consolidation (`EWC`), Ha Hypernetworks, & Sun Test-Time Training (`TTT`)
//! - Lightman Process Reward Model (`PRM`) Best-of-$N$ & Hong Monolithic Reference-Free `ORPO`
//! - Soft Actor-Critic (`SAC`) Automatic Temperature & Conservative Q-Learning (`CQL`)
//! - Satorras $E(3)$-Equivariant `EGNN` & 3D Clifford Geometric Algebra $\mathcal{G}(3, 0)$ Rotor Layer
//! - Multi-Stage Residual Vector Quantization (`RVQ`), Efron-Tweedie Score Step, & Kirchenbauer LLM Watermark
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]` (enforced at crate root).

use core::f64::consts::{FRAC_1_SQRT_2, PI, TAU};
use metml_core::{AxiomError, AxiomResult, Philox4x32};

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

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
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

/// Scale-safe Euclidean distance `||a - b||_2`.
#[inline]
fn dist_l2_f64(a: &[f64], b: &[f64]) -> AxiomResult<f64> {
    let mut max_abs = 0.0_f64;
    for (idx, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        let diff = va - vb;
        if !diff.is_finite() {
            return Err(non_finite(idx, "Euclidean distance difference overflow"));
        }
        let ad = diff.abs();
        if ad > max_abs {
            max_abs = ad;
        }
    }
    if max_abs == 0.0 {
        return Ok(0.0);
    }
    let mut sum_sq = 0.0_f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let s = (va - vb) / max_abs;
        sum_sq += s * s;
    }
    let out = max_abs * sum_sq.sqrt();
    if !out.is_finite() {
        return Err(non_finite(0, "Euclidean distance overflow"));
    }
    Ok(out)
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

// ============================================================================
// 1. Mechanistic Interpretability: Top-K Sparse Autoencoder (SAE)
// ============================================================================

fn philox_fill_normals(seed: u64, out: &mut [f64]) {
    let mut rng = Philox4x32::new(seed, 0x5AE0_2027);
    let mut i = 0usize;
    while i < out.len() {
        let w = rng.next_u32x4();
        let u1_raw = (((w[1] as u64) << 32) | (w[0] as u64)) >> 11;
        let u2_raw = (((w[3] as u64) << 32) | (w[2] as u64)) >> 11;
        let u1 = ((u1_raw as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0);
        let u2 = ((u2_raw as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        out[i] = r * theta.cos();
        if i + 1 < out.len() {
            out[i + 1] = r * theta.sin();
        }
        i += 2;
    }
}

/// Makhzani & Frey / Gao et al. (2024) Top-K Sparse Autoencoder (`SAE`) training step loop
/// (`1 <= top_k <= d_dict`, `steps >= 1`, `lr > 0`).
///
/// Trains an encoder and unit-column-normalized dictionary decoder on `acts` (`n_samples x d_in`),
/// returning `(init_mse, final_mse, mean_active_l0)`.
#[allow(clippy::too_many_arguments)]
pub fn sparse_autoencoder_topk_step(
    n_samples: usize,
    d_in: usize,
    d_dict: usize,
    acts: &[f64],
    top_k: usize,
    steps: usize,
    lr: f64,
    seed: u64,
) -> AxiomResult<(f64, f64, f64)> {
    let nd = checked_mat_len(n_samples, d_in)?;
    let md = checked_mat_len(d_dict, d_in)?;
    if n_samples == 0
        || d_in == 0
        || d_dict == 0
        || top_k == 0
        || top_k > d_dict
        || steps == 0
        || acts.len() != nd
        || !lr.is_finite()
        || lr <= 0.0
    {
        return Err(inv_arg("sparse_autoencoder_topk_step invalid parameters"));
    }
    ensure_finite(acts, "sae acts")?;

    // Store decoder columns contiguously: w_dec_t[m * d_in .. (m + 1) * d_in] is unit atom d_m.
    let mut w_dec_t = vec![0.0_f64; md];
    philox_fill_normals(seed, &mut w_dec_t);
    for m in 0..d_dict {
        let col = &mut w_dec_t[m * d_in..(m + 1) * d_in];
        let nrm = norm2_f64(col);
        if nrm > 0.0 {
            for v in col.iter_mut() {
                *v /= nrm;
            }
        } else {
            col[0] = 1.0;
        }
    }

    // Tied initialization W_enc = W_dec^T prevents dead latents at step 0.
    let mut w_enc = w_dec_t.clone();
    let mut b_enc = vec![0.0_f64; d_dict];
    let mut b_pre = vec![0.0_f64; d_in];

    let mut max_sample_norm_sq = 0.0_f64;
    for i in 0..n_samples {
        let ns = norm2_f64(&acts[i * d_in..(i + 1) * d_in]);
        max_sample_norm_sq = max_sample_norm_sq.max(ns * ns);
    }
    if !max_sample_norm_sq.is_finite() {
        return Err(non_finite(0, "sae sample norm squared overflow"));
    }

    let eval_sae = |we: &[f64], be: &[f64], bp: &[f64], wdt: &[f64]| -> AxiomResult<(f64, f64)> {
        let mut sq_err_vec = Vec::with_capacity(nd);
        let mut active_total = 0usize;
        let mut ranked = Vec::with_capacity(d_dict);

        for i in 0..n_samples {
            let x = &acts[i * d_in..(i + 1) * d_in];
            let x_cen: Vec<f64> = x.iter().zip(bp.iter()).map(|(&xi, &bi)| xi - bi).collect();
            ranked.clear();
            for m in 0..d_dict {
                let z = dot_f64(&we[m * d_in..(m + 1) * d_in], &x_cen) + be[m];
                ranked.push((m, z.max(0.0)));
            }
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let mut x_hat = bp.to_vec();
            for &(m, fm) in ranked.iter().take(top_k) {
                if fm > 0.0 {
                    active_total += 1;
                    let dm = &wdt[m * d_in..(m + 1) * d_in];
                    for j in 0..d_in {
                        x_hat[j] += fm * dm[j];
                    }
                }
            }
            for j in 0..d_in {
                sq_err_vec.push(x_hat[j] - x[j]);
            }
        }
        ensure_finite(&sq_err_vec, "sae reconstruction residual")?;
        let rmse = norm2_f64(&sq_err_vec) / (nd as f64).sqrt();
        let mse = rmse * rmse;
        if !mse.is_finite() {
            return Err(non_finite(0, "sae mse overflow"));
        }
        let mean_l0 = (active_total as f64) / (n_samples as f64);
        Ok((mse, mean_l0))
    };

    let (init_mse, _) = eval_sae(&w_enc, &b_enc, &b_pre, &w_dec_t)?;

    let inv_n = 1.0 / (n_samples as f64);
    let mut g_wenc = vec![0.0_f64; md];
    let mut g_benc = vec![0.0_f64; d_dict];
    let mut g_bpre = vec![0.0_f64; d_in];
    let mut g_wdec = vec![0.0_f64; md];
    let mut ranked = Vec::with_capacity(d_dict);

    for _step in 0..steps {
        g_wenc.fill(0.0);
        g_benc.fill(0.0);
        g_bpre.fill(0.0);
        g_wdec.fill(0.0);
        let mut max_f_sq = 0.0_f64;

        for i in 0..n_samples {
            let x = &acts[i * d_in..(i + 1) * d_in];
            let x_cen: Vec<f64> = x
                .iter()
                .zip(b_pre.iter())
                .map(|(&xi, &bi)| xi - bi)
                .collect();
            ranked.clear();
            for m in 0..d_dict {
                let z = dot_f64(&w_enc[m * d_in..(m + 1) * d_in], &x_cen) + b_enc[m];
                ranked.push((m, z.max(0.0)));
            }
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let mut x_hat = b_pre.clone();
            for &(m, fm) in ranked.iter().take(top_k) {
                if fm > 0.0 {
                    max_f_sq = max_f_sq.max(fm * fm);
                    let dm = &w_dec_t[m * d_in..(m + 1) * d_in];
                    for j in 0..d_in {
                        x_hat[j] += fm * dm[j];
                    }
                }
            }

            let err: Vec<f64> = x_hat
                .iter()
                .zip(x.iter())
                .map(|(&xh, &xi)| (xh - xi) * inv_n)
                .collect();
            for j in 0..d_in {
                g_bpre[j] += err[j];
            }

            for &(m, fm) in ranked.iter().take(top_k) {
                if fm > 0.0 {
                    let dm = &w_dec_t[m * d_in..(m + 1) * d_in];
                    let df = dot_f64(dm, &err);
                    g_benc[m] += df;
                    let we_m = &w_enc[m * d_in..(m + 1) * d_in];
                    for j in 0..d_in {
                        g_wenc[m * d_in + j] += df * x_cen[j];
                        g_bpre[j] -= df * we_m[j];
                        g_wdec[m * d_in + j] += fm * err[j];
                    }
                }
            }
        }

        // Lipschitz-guarded step sizes keep large-magnitude activations unconditionally stable
        let lr_enc = lr / (1.0 + lr * max_sample_norm_sq * (top_k as f64));
        let lr_bias = lr / (1.0 + lr * (top_k as f64));
        let lr_dec = lr / (1.0 + lr * max_f_sq);

        for idx in 0..md {
            w_enc[idx] -= lr_enc * g_wenc[idx];
        }
        for m in 0..d_dict {
            b_enc[m] -= lr_bias * g_benc[m];
        }
        for j in 0..d_in {
            b_pre[j] -= lr_bias * g_bpre[j];
        }

        // Riemannian tangent projection + unit-norm retraction on dictionary columns (Gao et al. 2024)
        for m in 0..d_dict {
            let dm = &mut w_dec_t[m * d_in..(m + 1) * d_in];
            let gm = &g_wdec[m * d_in..(m + 1) * d_in];
            let proj = dot_f64(dm, gm);
            for j in 0..d_in {
                dm[j] -= lr_dec * (gm[j] - proj * dm[j]);
            }
            let nrm = norm2_f64(dm);
            if !nrm.is_finite() || nrm <= 0.0 {
                return Err(non_finite(m, "sae decoder column norm"));
            }
            for v in dm.iter_mut() {
                *v /= nrm;
            }
        }
    }

    let (final_mse, mean_active_l0) = eval_sae(&w_enc, &b_enc, &b_pre, &w_dec_t)?;
    if !init_mse.is_finite() || !final_mse.is_finite() || !mean_active_l0.is_finite() {
        return Err(non_finite(0, "sae output"));
    }
    Ok((init_mse, final_mse, mean_active_l0))
}

// ============================================================================
// 2. Meng et al. Causal Tracing / Activation Patching
// ============================================================================

/// Meng et al. (2022) Causal Activation Patching (`clean_acts.len() == corrupt_acts.len() == readout_w.len() >= 1`):
/// patches unit `i` from `corrupt_acts[i]` to `clean_acts[i]` one at a time, computing per-unit
/// indirect effect `IE_i` and dominant circuit unit `argmax_i |IE_i|`.
///
/// Returns `(dominant_idx, indirect_effects)`.
pub fn causal_activation_patching_effect(
    clean_acts: &[f64],
    corrupt_acts: &[f64],
    readout_w: &[f64],
) -> AxiomResult<(usize, Vec<f64>)> {
    let d = clean_acts.len();
    if d == 0 || corrupt_acts.len() != d || readout_w.len() != d {
        return Err(inv_arg("causal_activation_patching_effect length mismatch"));
    }
    ensure_finite(clean_acts, "patching clean_acts")?;
    ensure_finite(corrupt_acts, "patching corrupt_acts")?;
    ensure_finite(readout_w, "patching readout_w")?;

    let mut effects = Vec::with_capacity(d);
    let mut dominant_idx = 0usize;
    let mut best_abs = -1.0_f64;

    for i in 0..d {
        let delta = clean_acts[i] - corrupt_acts[i];
        if !delta.is_finite() {
            return Err(non_finite(i, "patching activation delta overflow"));
        }
        let ie = readout_w[i] * delta;
        if !ie.is_finite() {
            return Err(non_finite(i, "patching indirect effect overflow"));
        }
        let abs_ie = ie.abs();
        if abs_ie > best_abs {
            best_abs = abs_ie;
            dominant_idx = i;
        }
        effects.push(ie);
    }

    Ok((dominant_idx, effects))
}

// ============================================================================
// 3. Gowal et al. Interval Bound Propagation (IBP) Certified L_inf Margin
// ============================================================================

/// Gowal et al. (2018) Interval Bound Propagation (`IBP`) for a 2-layer ReLU MLP
/// `Linear(d_in -> hidden) -> ReLU -> Linear(hidden -> n_classes)` over $[x_0 - \epsilon, x_0 + \epsilon]$
/// (`eps >= 0`, `target_class < n_classes`, `n_classes >= 2`), folding final specification weights
/// $w_{\text{diff}} = W_2[\text{target}] - W_2[c]$ for tighter hidden-layer interval evaluation.
///
/// Returns `(certified_margin, is_certified)`.
#[allow(clippy::too_many_arguments)]
pub fn ibp_certified_linf_margin(
    x0: &[f64],
    eps: f64,
    w1: &[f64],
    b1: &[f64],
    hidden: usize,
    w2: &[f64],
    b2: &[f64],
    target_class: usize,
) -> AxiomResult<(f64, bool)> {
    let d_in = x0.len();
    let n_classes = b2.len();
    if d_in == 0
        || hidden == 0
        || n_classes < 2
        || target_class >= n_classes
        || b1.len() != hidden
        || checked_mat_len(hidden, d_in)? != w1.len()
        || checked_mat_len(n_classes, hidden)? != w2.len()
        || !eps.is_finite()
        || eps < 0.0
    {
        return Err(inv_arg("ibp_certified_linf_margin invalid inputs"));
    }
    ensure_finite(x0, "ibp x0")?;
    ensure_finite(w1, "ibp w1")?;
    ensure_finite(b1, "ibp b1")?;
    ensure_finite(w2, "ibp w2")?;
    ensure_finite(b2, "ibp b2")?;

    let mut h_lo = Vec::with_capacity(hidden);
    let mut h_hi = Vec::with_capacity(hidden);
    for h in 0..hidden {
        let row = &w1[h * d_in..(h + 1) * d_in];
        let mut center = b1[h];
        let mut l1_norm = 0.0_f64;
        for j in 0..d_in {
            center += row[j] * x0[j];
            l1_norm += row[j].abs();
        }
        let rad = eps * l1_norm;
        let lo = center - rad;
        let hi = center + rad;
        if !lo.is_finite() || !hi.is_finite() {
            return Err(non_finite(h, "ibp hidden interval overflow"));
        }
        h_lo.push(lo.max(0.0));
        h_hi.push(hi.max(0.0));
    }

    let mut worst_margin = f64::INFINITY;
    let w2_target = &w2[target_class * hidden..(target_class + 1) * hidden];
    let b2_target = b2[target_class];

    for c in 0..n_classes {
        if c == target_class {
            continue;
        }
        let w2_c = &w2[c * hidden..(c + 1) * hidden];
        let mut margin_c = b2_target - b2[c];
        for h in 0..hidden {
            let dw = w2_target[h] - w2_c[h];
            if !dw.is_finite() {
                return Err(non_finite(h, "ibp weight difference overflow"));
            }
            margin_c += if dw >= 0.0 { dw * h_lo[h] } else { dw * h_hi[h] };
        }
        if !margin_c.is_finite() {
            return Err(non_finite(c, "ibp certified margin overflow"));
        }
        worst_margin = worst_margin.min(margin_c);
    }

    if !worst_margin.is_finite() {
        return Err(non_finite(0, "ibp worst_margin"));
    }
    Ok((worst_margin, worst_margin > 0.0))
}

// ============================================================================
// 4. Cohen et al. Randomized Smoothing Certified L2 Radius
// ============================================================================

/// Positive Kummer series $\operatorname{erf}(t) = \frac{2}{\sqrt{\pi}} e^{-t^2} \sum_{k=0}^\infty \frac{2^k t^{2k+1}}{(2k+1)!!}$
/// for $0 \le t \le 3.0$ (all positive terms, zero cancellation, $< 3\times 10^{-16}$ error).
fn erf_kummer_pos(t: f64) -> f64 {
    let two_t2 = 2.0 * t * t;
    let mut term = t;
    let mut sum = term;
    for k in 1..80 {
        term *= two_t2 / ((2 * k + 1) as f64);
        sum += term;
        if term <= 1e-17 * sum {
            break;
        }
    }
    (2.0 / PI.sqrt()) * (-t * t).exp() * sum
}

/// Laplace continued fraction for $\operatorname{erfc}(t)$ on $t > 3.0$ ($< 3\times 10^{-16}$ error).
fn erfc_laplace_cf(t: f64) -> f64 {
    let mut cf = 0.0_f64;
    for k in (1..=50).rev() {
        cf = (0.5 * (k as f64)) / (t + cf);
    }
    (-t * t).exp() / (PI.sqrt() * (t + cf))
}

/// Acklam rational seed + 2 Halley steps giving $\Phi^{-1}(p)$ to $< 10^{-15}$ on $p \in (0.5, 1.0)$.
fn inv_std_normal_cdf_upper(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];

    let mut z = if p <= 0.975_75 {
        let q = p - 0.5;
        let r = q * q;
        let num = (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q;
        let den = ((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0;
        num / den
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        -num / den
    };

    let inv_sqrt_tau = 1.0 / TAU.sqrt();
    for _ in 0..2 {
        let t = z * FRAC_1_SQRT_2;
        // err = Phi(z) - p
        let err = if t <= 3.0 {
            0.5 * erf_kummer_pos(t) - (p - 0.5)
        } else {
            (1.0 - p) - 0.5 * erfc_laplace_cf(t)
        };
        let pdf = inv_sqrt_tau * (-0.5 * z * z).exp();
        if pdf > 0.0 {
            let u = err / pdf;
            z -= u / (1.0 + 0.5 * z * u);
        }
    }
    z.max(0.0)
}

/// Cohen et al. (2019) Randomized Smoothing certified $L_2$ robustness radius
/// $R = \sigma \Phi^{-1}(\underline{p_A})$ (`p_a_lower in [0.0, 1.0)`, `sigma_noise > 0`;
/// returns `0.0` when `p_a_lower <= 0.5`).
pub fn randomized_smoothing_certified_l2_radius(
    p_a_lower: f64,
    sigma_noise: f64,
) -> AxiomResult<f64> {
    if !p_a_lower.is_finite() || !sigma_noise.is_finite() {
        return Err(non_finite(0, "randomized_smoothing inputs"));
    }
    if !(0.0..1.0).contains(&p_a_lower) || sigma_noise <= 0.0 {
        return Err(inv_arg(
            "randomized_smoothing_certified_l2_radius requires p_a_lower in [0.0, 1.0) and sigma_noise > 0",
        ));
    }
    if p_a_lower <= 0.5 {
        return Ok(0.0);
    }
    let z = inv_std_normal_cdf_upper(p_a_lower);
    let radius = sigma_noise * z;
    if !radius.is_finite() {
        return Err(non_finite(0, "randomized_smoothing radius overflow"));
    }
    Ok(radius)
}

// ============================================================================
// 5. Kirkpatrick et al. Elastic Weight Consolidation (EWC) Continual Learning
// ============================================================================

/// Kirkpatrick et al. (2017) Elastic Weight Consolidation (`EWC`):
/// starts at `w = task_a_target` and optimizes Task B masked quadratic loss with vs without the
/// EWC Fisher penalty $\frac{\lambda}{2} \sum_i F_i (w_i - w_{A,i}^*)^2$.
///
/// Returns `(forgetting_mse_with_ewc, forgetting_mse_naive_sgd)` evaluated on Task A Fisher-weighted MSE.
pub fn ewc_continual_learning_demo(
    task_a_target: &[f64],
    fisher_a_diag: &[f64],
    task_b_target: &[f64],
    task_b_mask: &[f64],
    lambda_ewc: f64,
    steps: usize,
    lr: f64,
) -> AxiomResult<(f64, f64)> {
    let d = task_a_target.len();
    if d == 0
        || fisher_a_diag.len() != d
        || task_b_target.len() != d
        || task_b_mask.len() != d
        || steps == 0
        || !lambda_ewc.is_finite()
        || lambda_ewc < 0.0
        || !lr.is_finite()
        || lr <= 0.0
    {
        return Err(inv_arg("ewc_continual_learning_demo invalid inputs"));
    }
    ensure_finite(task_a_target, "ewc task_a_target")?;
    ensure_finite(fisher_a_diag, "ewc fisher_a_diag")?;
    ensure_finite(task_b_target, "ewc task_b_target")?;
    ensure_finite(task_b_mask, "ewc task_b_mask")?;
    if fisher_a_diag.iter().any(|&f| f < 0.0) || task_b_mask.iter().any(|&m| m < 0.0) {
        return Err(inv_arg(
            "ewc_continual_learning_demo requires non-negative Fisher diagonal and task_b_mask",
        ));
    }

    let mut w_ewc = task_a_target.to_vec();
    let mut w_naive = task_a_target.to_vec();

    // Unconditionally A-stable proximal gradient steps prevent stiffness blowup at arbitrary lambda_ewc
    for _ in 0..steps {
        for i in 0..d {
            let mb = task_b_mask[i];
            let fa = fisher_a_diag[i];
            let lam_fa = lambda_ewc * fa;
            if !lam_fa.is_finite() {
                return Err(non_finite(i, "ewc lambda * fisher overflow"));
            }
            w_ewc[i] = (w_ewc[i] + lr * (mb * task_b_target[i] + lam_fa * task_a_target[i]))
                / (1.0 + lr * (mb + lam_fa));
            w_naive[i] = (w_naive[i] + lr * mb * task_b_target[i]) / (1.0 + lr * mb);
        }
    }
    ensure_finite(&w_ewc, "ewc w_ewc")?;
    ensure_finite(&w_naive, "ewc w_naive")?;

    let inv_d = 1.0 / (d as f64);
    let mut forget_ewc = 0.0_f64;
    let mut forget_naive = 0.0_f64;
    for i in 0..d {
        let de = w_ewc[i] - task_a_target[i];
        let dn = w_naive[i] - task_a_target[i];
        forget_ewc += (fisher_a_diag[i] * inv_d) * (de * de);
        forget_naive += (fisher_a_diag[i] * inv_d) * (dn * dn);
    }

    if !forget_ewc.is_finite() || !forget_naive.is_finite() {
        return Err(non_finite(0, "ewc forgetting MSE overflow"));
    }
    Ok((forget_ewc, forget_naive))
}

// ============================================================================
// 6. Ha et al. Hypernetwork-Conditioned Dynamic Linear Layer
// ============================================================================

/// Ha et al. (2017) Hypernetwork: `hyper_w` of length `(d_out * d_in) * d_ctx` generates
/// dynamic weight matrix $W(c) \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, returning $W(c) x_{\text{in}}$.
pub fn hypernetwork_conditioned_linear(
    context: &[f64],
    d_ctx: usize,
    x_in: &[f64],
    d_in: usize,
    d_out: usize,
    hyper_w: &[f64],
) -> AxiomResult<Vec<f64>> {
    let out_in = checked_mat_len(d_out, d_in)?;
    let total_len = checked_mat_len(out_in, d_ctx)?;
    if d_ctx == 0
        || d_in == 0
        || d_out == 0
        || context.len() != d_ctx
        || x_in.len() != d_in
        || hyper_w.len() != total_len
    {
        return Err(inv_arg("hypernetwork_conditioned_linear dimension mismatch"));
    }
    ensure_finite(context, "hypernetwork context")?;
    ensure_finite(x_in, "hypernetwork x_in")?;
    ensure_finite(hyper_w, "hypernetwork hyper_w")?;

    let mut out = Vec::with_capacity(d_out);
    for o in 0..d_out {
        let mut acc = 0.0_f64;
        for (i, &xi) in x_in.iter().enumerate() {
            let row_idx = o * d_in + i;
            let w_oi = dot_f64(&hyper_w[row_idx * d_ctx..(row_idx + 1) * d_ctx], context);
            if !w_oi.is_finite() {
                return Err(non_finite(row_idx, "hypernetwork generated weight overflow"));
            }
            acc += w_oi * xi;
        }
        out.push(acc);
    }

    ensure_finite(&out, "hypernetwork output")?;
    Ok(out)
}

// ============================================================================
// 7. Sun et al. Test-Time Training (TTT) Fast-Weight Adaptation
// ============================================================================

/// Sun et al. (2020 / 2024) Test-Time Training (`TTT`) fast-weight adaptation:
/// evaluates query MSE before TTT, adapts `w` on support self-supervised targets for `inner_steps`,
/// and evaluates query MSE after TTT, returning `(adapted_w, query_mse_before, query_mse_after)`.
#[allow(clippy::too_many_arguments)]
pub fn test_time_training_fast_weights_adapt(
    support_x: &[f64],
    support_self_y: &[f64],
    query_x: &[f64],
    query_true_y: &[f64],
    n_supp: usize,
    d: usize,
    w_init: &[f64],
    inner_steps: usize,
    inner_lr: f64,
) -> AxiomResult<(Vec<f64>, f64, f64)> {
    let n_query = query_true_y.len();
    if n_supp == 0
        || d == 0
        || n_query == 0
        || inner_steps == 0
        || w_init.len() != d
        || support_self_y.len() != n_supp
        || checked_mat_len(n_supp, d)? != support_x.len()
        || checked_mat_len(n_query, d)? != query_x.len()
        || !inner_lr.is_finite()
        || inner_lr <= 0.0
    {
        return Err(inv_arg(
            "test_time_training_fast_weights_adapt invalid parameters",
        ));
    }
    ensure_finite(support_x, "ttt support_x")?;
    ensure_finite(support_self_y, "ttt support_self_y")?;
    ensure_finite(query_x, "ttt query_x")?;
    ensure_finite(query_true_y, "ttt query_true_y")?;
    ensure_finite(w_init, "ttt w_init")?;

    let eval_query_mse = |w: &[f64]| -> AxiomResult<f64> {
        let mut res = Vec::with_capacity(n_query);
        for q in 0..n_query {
            let pred = dot_f64(&query_x[q * d..(q + 1) * d], w);
            res.push(pred - query_true_y[q]);
        }
        ensure_finite(&res, "ttt query residual")?;
        let rmse = norm2_f64(&res) / (n_query as f64).sqrt();
        let mse = rmse * rmse;
        if !mse.is_finite() {
            return Err(non_finite(0, "ttt query mse overflow"));
        }
        Ok(mse)
    };

    let query_mse_before = eval_query_mse(w_init)?;

    let mut w = w_init.to_vec();
    let inv_ns = 1.0 / (n_supp as f64);
    let mut grad = vec![0.0_f64; d];

    for _ in 0..inner_steps {
        grad.fill(0.0);
        for i in 0..n_supp {
            let row = &support_x[i * d..(i + 1) * d];
            let err = (dot_f64(row, &w) - support_self_y[i]) * inv_ns;
            if !err.is_finite() {
                return Err(non_finite(i, "ttt support error overflow"));
            }
            for j in 0..d {
                grad[j] += err * row[j];
            }
        }
        for j in 0..d {
            w[j] -= inner_lr * grad[j];
        }
        ensure_finite(&w, "ttt adapted fast weights")?;
    }

    let query_mse_after = eval_query_mse(&w)?;
    Ok((w, query_mse_before, query_mse_after))
}

// ============================================================================
// 8. Lightman et al. Process Reward Model (PRM) Best-of-N Step Verification
// ============================================================================

/// Lightman et al. (2023) Process Reward Model (`PRM`) test-time verification:
/// scores each candidate reasoning trace by the geometric mean of step probabilities $p_{i,s} \in (0, 1]$,
/// and computes PRM-weighted answer aggregation across candidates.
///
/// Returns `(best_trace_idx, prm_weighted_best_answer, best_trace_geom_score)`.
pub fn prm_best_of_n_step_verify(
    candidate_step_scores: &[Vec<f64>],
    candidate_answers: &[i32],
) -> AxiomResult<(usize, i32, f64)> {
    let n_cand = candidate_step_scores.len();
    if n_cand == 0 || candidate_answers.len() != n_cand {
        return Err(inv_arg("prm_best_of_n_step_verify invalid candidate counts"));
    }

    let mut best_idx = 0usize;
    let mut best_geom = -1.0_f64;
    let mut answer_weights: Vec<(i32, f64)> = Vec::new();

    for (i, steps) in candidate_step_scores.iter().enumerate() {
        if steps.is_empty() {
            return Err(inv_arg(
                "prm_best_of_n_step_verify requires non-empty step scores per trace",
            ));
        }
        let mut log_sum = 0.0_f64;
        for &p in steps {
            if !p.is_finite() {
                return Err(non_finite(i, "prm step probability"));
            }
            if p <= 0.0 || p > 1.0 {
                return Err(inv_arg(
                    "prm_best_of_n_step_verify requires step probabilities in (0.0, 1.0]",
                ));
            }
            log_sum += p.ln();
        }
        let geom = (log_sum / (steps.len() as f64)).exp();
        if !geom.is_finite() {
            return Err(non_finite(i, "prm geometric score"));
        }
        if geom > best_geom {
            best_geom = geom;
            best_idx = i;
        }

        let ans = candidate_answers[i];
        if let Some(entry) = answer_weights.iter_mut().find(|e| e.0 == ans) {
            entry.1 += geom;
        } else {
            answer_weights.push((ans, geom));
        }
    }

    let mut best_ans = answer_weights[0].0;
    let mut best_ans_w = answer_weights[0].1;
    for &(ans, w) in answer_weights.iter().skip(1) {
        if !w.is_finite() {
            return Err(non_finite(0, "prm aggregated answer weight"));
        }
        if w > best_ans_w {
            best_ans_w = w;
            best_ans = ans;
        }
    }

    Ok((best_idx, best_ans, best_geom))
}

// ============================================================================
// 9. Hong et al. (2024) Monolithic Reference-Free ORPO
// ============================================================================

/// Mächler (2012) `log(1 - exp(lp))` for `lp < 0` with `< 1 ULP` error across $(-\infty, 0)$.
#[inline]
fn log1mexp_neg(lp: f64) -> f64 {
    if lp < -core::f64::consts::LN_2 {
        (-lp.exp()).ln_1p()
    } else {
        (-lp.exp_m1()).ln()
    }
}

/// Hong et al. (2024) Monolithic Reference-Free Odds Ratio Preference Optimization (`ORPO`):
/// for average per-token log-probabilities `lp_w < 0, lp_l < 0` (`lambda_or >= 0`), computes
/// $L = -\text{lp}_w - \lambda_{\text{or}} \log \sigma(\log\text{odds}_w - \log\text{odds}_l)$
/// and exact analytical gradients w.r.t. `avg_logp_win` and `avg_logp_lose`.
///
/// Returns `(mean_loss, grad_lp_win, grad_lp_lose)`.
pub fn orpo_reference_free_loss_and_grad(
    avg_logp_win: &[f64],
    avg_logp_lose: &[f64],
    lambda_or: f64,
) -> AxiomResult<(f64, Vec<f64>, Vec<f64>)> {
    let n = avg_logp_win.len();
    if n == 0 || avg_logp_lose.len() != n || !lambda_or.is_finite() || lambda_or < 0.0 {
        return Err(inv_arg("orpo_reference_free_loss_and_grad invalid inputs"));
    }
    ensure_finite(avg_logp_win, "orpo avg_logp_win")?;
    ensure_finite(avg_logp_lose, "orpo avg_logp_lose")?;
    if avg_logp_win.iter().any(|&v| v >= 0.0) || avg_logp_lose.iter().any(|&v| v >= 0.0) {
        return Err(inv_arg(
            "orpo_reference_free_loss_and_grad requires average log-probabilities strictly < 0.0",
        ));
    }

    let inv_n = 1.0 / (n as f64);
    let mut loss_sum = 0.0_f64;
    let mut grad_w = Vec::with_capacity(n);
    let mut grad_l = Vec::with_capacity(n);

    for i in 0..n {
        let lpw = avg_logp_win[i];
        let lpl = avg_logp_lose[i];
        let one_minus_pw = -lpw.exp_m1();
        let one_minus_pl = -lpl.exp_m1();
        if one_minus_pw <= 0.0 || one_minus_pl <= 0.0 {
            return Err(inv_arg(
                "orpo_reference_free_loss_and_grad log-probability too close to 0.0 (exp(lp) == 1)",
            ));
        }

        let log_odds_w = lpw - log1mexp_neg(lpw);
        let log_odds_l = lpl - log1mexp_neg(lpl);
        let delta = log_odds_w - log_odds_l;
        if !delta.is_finite() {
            return Err(non_finite(i, "orpo log-odds delta overflow"));
        }

        let l_sft = -lpw;
        let l_or = stable_softplus(-delta);
        loss_sum += l_sft + lambda_or * l_or;

        let sig_neg_delta = stable_sigmoid(-delta);
        let d_odds_w = 1.0 / one_minus_pw;
        let d_odds_l = 1.0 / one_minus_pl;

        let gw = (-1.0 - lambda_or * sig_neg_delta * d_odds_w) * inv_n;
        let gl = (lambda_or * sig_neg_delta * d_odds_l) * inv_n;
        grad_w.push(gw);
        grad_l.push(gl);
    }

    let mean_loss = loss_sum * inv_n;
    if !mean_loss.is_finite() {
        return Err(non_finite(0, "orpo mean_loss overflow"));
    }
    ensure_finite(&grad_w, "orpo grad_lp_win")?;
    ensure_finite(&grad_l, "orpo grad_lp_lose")?;
    Ok((mean_loss, grad_w, grad_l))
}

// ============================================================================
// 10. Haarnoja et al. Soft Actor-Critic (SAC) MaxEnt Backup & Temperature Step
// ============================================================================

/// Haarnoja et al. (2018) Soft Actor-Critic (`SAC`):
/// clipped double-Q soft Bellman backup $y = r + \gamma \sum_a \pi(a|s')(\min(Q_1, Q_2) - \alpha \log \pi(a|s'))$,
/// policy Shannon entropy $H(\pi)$ (with $0 \log 0 = 0$), and dual temperature update
/// $\log\alpha' = \log\alpha + \eta_\alpha (H_{\text{target}} - H(\pi))$.
///
/// Returns `(soft_bellman_target, policy_entropy, updated_alpha)`.
#[allow(clippy::too_many_arguments)]
pub fn sac_maxent_backup_and_alpha_step(
    q1_next: &[f64],
    q2_next: &[f64],
    policy_probs: &[f64],
    reward: f64,
    gamma: f64,
    log_alpha: f64,
    target_entropy: f64,
    alpha_lr: f64,
) -> AxiomResult<(f64, f64, f64)> {
    let n_act = policy_probs.len();
    if n_act == 0 || q1_next.len() != n_act || q2_next.len() != n_act {
        return Err(inv_arg("sac_maxent_backup_and_alpha_step action count mismatch"));
    }
    ensure_finite(q1_next, "sac q1_next")?;
    ensure_finite(q2_next, "sac q2_next")?;
    ensure_finite(policy_probs, "sac policy_probs")?;
    if !reward.is_finite()
        || !gamma.is_finite()
        || !log_alpha.is_finite()
        || !target_entropy.is_finite()
        || !alpha_lr.is_finite()
    {
        return Err(non_finite(0, "sac scalar parameter"));
    }
    if !(0.0..=1.0).contains(&gamma) || target_entropy < 0.0 || alpha_lr < 0.0 {
        return Err(inv_arg("sac_maxent_backup_and_alpha_step invalid hyperparameters"));
    }
    if policy_probs.iter().any(|&p| !(0.0..=1.0).contains(&p)) {
        return Err(inv_arg("sac policy_probs must lie in [0.0, 1.0]"));
    }
    let sum_p: f64 = policy_probs.iter().sum();
    if !sum_p.is_finite() || (sum_p - 1.0).abs() > 1e-6 {
        return Err(inv_arg("sac policy_probs must sum to 1.0"));
    }

    let alpha = log_alpha.exp();
    if !alpha.is_finite() {
        return Err(non_finite(0, "sac exp(log_alpha) overflow"));
    }

    let mut min_q_exp = 0.0_f64;
    let mut entropy = 0.0_f64;
    for a in 0..n_act {
        let p = policy_probs[a];
        min_q_exp += p * q1_next[a].min(q2_next[a]);
        if p > 0.0 {
            entropy -= p * p.ln();
        }
    }

    let soft_target = reward + gamma * (min_q_exp + alpha * entropy);
    let log_alpha_new = log_alpha + alpha_lr * (target_entropy - entropy);
    let updated_alpha = log_alpha_new.exp();

    if !soft_target.is_finite() || !entropy.is_finite() || !updated_alpha.is_finite() {
        return Err(non_finite(0, "sac output overflow"));
    }
    Ok((soft_target, entropy, updated_alpha))
}

// ============================================================================
// 11. Kumar et al. Conservative Q-Learning (CQL) Offline RL Loss
// ============================================================================

/// Kumar et al. (2020) Conservative Q-Learning (`CQL`) offline RL objective:
/// $L_{\text{CQL}}(Q) = \alpha_{\text{cql}}(\operatorname{logsumexp}(Q) - Q[a_{\text{data}}]) + \frac{1}{2}(Q[a_{\text{data}}] - y)^2$
/// and exact analytical gradient w.r.t. `q_all_actions`.
///
/// Returns `(loss, grad_q)`.
pub fn cql_conservative_q_loss(
    q_all_actions: &[f64],
    dataset_action: usize,
    bellman_target: f64,
    alpha_cql: f64,
) -> AxiomResult<(f64, Vec<f64>)> {
    let n_act = q_all_actions.len();
    if n_act == 0 || dataset_action >= n_act {
        return Err(inv_arg("cql_conservative_q_loss invalid dataset_action"));
    }
    ensure_finite(q_all_actions, "cql q_all_actions")?;
    if !bellman_target.is_finite() || !alpha_cql.is_finite() {
        return Err(non_finite(0, "cql scalar input"));
    }
    if alpha_cql < 0.0 {
        return Err(inv_arg("cql_conservative_q_loss requires alpha_cql >= 0.0"));
    }

    let q_max = q_all_actions
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = q_all_actions.iter().map(|&q| (q - q_max).exp()).collect();
    let sum_exp: f64 = exps.iter().sum();
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err(non_finite(0, "cql logsumexp normalization"));
    }
    let lse = q_max + sum_exp.ln();
    let q_data = q_all_actions[dataset_action];
    let td = q_data - bellman_target;
    let loss = alpha_cql * (lse - q_data) + 0.5 * td * td;
    if !loss.is_finite() {
        return Err(non_finite(0, "cql loss overflow"));
    }

    let mut grad = Vec::with_capacity(n_act);
    for (a, &ev) in exps.iter().enumerate() {
        let prob = ev / sum_exp;
        let mut g = alpha_cql * prob;
        if a == dataset_action {
            g += -alpha_cql + td;
        }
        grad.push(g);
    }
    ensure_finite(&grad, "cql grad")?;
    Ok((loss, grad))
}

// ============================================================================
// 12. Satorras-Hoogeboom-Welling E(3)-Equivariant Graph Neural Network (EGNN)
// ============================================================================

/// Satorras et al. (2021) $E(3)$-Equivariant Graph Neural Network (`EGNN`) message-passing layer
/// (`coords.len() == scalars.len() >= 2`):
/// strictly equivariant to 3D rotations, reflections, and translations on `coords` and strictly
/// invariant on `scalars`.
///
/// Returns `(updated_coords, updated_scalars)`.
pub fn egnn_equivariant_layer_3d(
    coords: &[[f64; 3]],
    scalars: &[f64],
    phi_e_scale: f64,
    phi_x_scale: f64,
) -> AxiomResult<(Vec<[f64; 3]>, Vec<f64>)> {
    let n = coords.len();
    if n < 2 || scalars.len() != n {
        return Err(inv_arg("egnn_equivariant_layer_3d requires n >= 2 matching nodes"));
    }
    for (i, c) in coords.iter().enumerate() {
        if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() {
            return Err(non_finite(i, "egnn coords"));
        }
    }
    ensure_finite(scalars, "egnn scalars")?;
    if !phi_e_scale.is_finite() || !phi_x_scale.is_finite() {
        return Err(non_finite(0, "egnn scale parameter"));
    }

    let inv_nm1 = 1.0 / ((n - 1) as f64);
    let mut new_coords = Vec::with_capacity(n);
    let mut new_scalars = Vec::with_capacity(n);

    for i in 0..n {
        let mut dx_acc = [0.0_f64; 3];
        let mut h_acc = scalars[i];

        for j in 0..n {
            if i == j {
                continue;
            }
            let diff = [
                coords[i][0] - coords[j][0],
                coords[i][1] - coords[j][1],
                coords[i][2] - coords[j][2],
            ];
            if !diff[0].is_finite() || !diff[1].is_finite() || !diff[2].is_finite() {
                return Err(non_finite(i, "egnn coordinate difference overflow"));
            }
            let dist = norm2_f64(&diff);
            if !dist.is_finite() {
                return Err(non_finite(i, "egnn pairwise distance overflow"));
            }
            let dist_sq = dist * dist;
            let inv_1pd2 = if dist_sq.is_finite() {
                1.0 / (1.0 + dist_sq)
            } else {
                0.0
            };

            let h_sum = scalars[i] + scalars[j];
            if !h_sum.is_finite() {
                return Err(non_finite(i, "egnn scalar sum overflow"));
            }
            let edge_in = phi_e_scale * (h_sum * inv_1pd2);
            if !edge_in.is_finite() {
                return Err(non_finite(i, "egnn edge message pre-activation overflow"));
            }
            let m_ij = edge_in.tanh();

            let step_w = phi_x_scale * m_ij;
            let inv_1pdist = 1.0 / (1.0 + dist);
            for axis in 0..3 {
                dx_acc[axis] += (diff[axis] * inv_1pdist) * step_w;
            }
            h_acc += m_ij;
        }

        let xi_new = [
            coords[i][0] + inv_nm1 * dx_acc[0],
            coords[i][1] + inv_nm1 * dx_acc[1],
            coords[i][2] + inv_nm1 * dx_acc[2],
        ];
        if !xi_new[0].is_finite()
            || !xi_new[1].is_finite()
            || !xi_new[2].is_finite()
            || !h_acc.is_finite()
        {
            return Err(non_finite(i, "egnn output overflow"));
        }
        new_coords.push(xi_new);
        new_scalars.push(h_acc);
    }

    Ok((new_coords, new_scalars))
}

// ============================================================================
// 13. 3D Euclidean Clifford Geometric Algebra G(3, 0) Rotor Sandwich Product
// ============================================================================

#[inline]
fn cmul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[inline]
fn cadd(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 + b.0, a.1 + b.1)
}

#[inline]
fn csub(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 - b.0, a.1 - b.1)
}

/// Exact 8-blade $\mathcal{G}(3, 0)$ geometric product over basis `[1, e1, e2, e3, e23, e31, e12, e123]`
/// via the Pauli/biquaternion isomorphism $e_{23} = e_1 I, e_{31} = e_2 I, e_{12} = e_3 I, I^2 = -1$.
fn ga3_geometric_product(a: &[f64; 8], b: &[f64; 8]) -> [f64; 8] {
    let ca = (a[0], a[7]);
    let cb = (b[0], b[7]);
    let qa = [(a[1], a[4]), (a[2], a[5]), (a[3], a[6])];
    let qb = [(b[1], b[4]), (b[2], b[5]), (b[3], b[6])];

    let mut c_out = cmul(ca, cb);
    for k in 0..3 {
        c_out = cadd(c_out, cmul(qa[k], qb[k]));
    }

    let cross = [
        csub(cmul(qa[1], qb[2]), cmul(qa[2], qb[1])),
        csub(cmul(qa[2], qb[0]), cmul(qa[0], qb[2])),
        csub(cmul(qa[0], qb[1]), cmul(qa[1], qb[0])),
    ];

    let mut q_out = [(0.0, 0.0); 3];
    for k in 0..3 {
        let lin = cadd(cmul(ca, qb[k]), cmul(cb, qa[k]));
        let i_cross = (-cross[k].1, cross[k].0);
        q_out[k] = cadd(lin, i_cross);
    }

    [
        c_out.0,
        q_out[0].0,
        q_out[1].0,
        q_out[2].0,
        q_out[0].1,
        q_out[1].1,
        q_out[2].1,
        c_out.1,
    ]
}

/// 3D Euclidean Clifford Geometric Algebra $\mathcal{G}(3, 0)$ rotor sandwich product
/// $v' = R v \tilde{R}$ where $R = \cos(\theta/2) - \hat{B}\sin(\theta/2)$
/// and $\hat{B} = b_{23} e_2 e_3 + b_{31} e_3 e_1 + b_{12} e_1 e_2$ is normalized to unit norm.
pub fn clifford_ga3_rotor_rotate(
    vec_xyz: [f64; 3],
    plane_bivector_yz_zx_xy: [f64; 3],
    angle_rad: f64,
) -> AxiomResult<[f64; 3]> {
    ensure_finite(&vec_xyz, "clifford_ga3 vec_xyz")?;
    ensure_finite(&plane_bivector_yz_zx_xy, "clifford_ga3 plane_bivector")?;
    if !angle_rad.is_finite() {
        return Err(non_finite(0, "clifford_ga3 angle_rad"));
    }

    let b_norm = norm2_f64(&plane_bivector_yz_zx_xy);
    if !b_norm.is_finite() || b_norm <= 0.0 {
        return Err(inv_arg(
            "clifford_ga3_rotor_rotate requires non-zero plane bivector",
        ));
    }

    let v_scale = norm2_f64(&vec_xyz);
    if !v_scale.is_finite() {
        return Err(non_finite(0, "clifford_ga3 vector norm"));
    }
    if v_scale == 0.0 {
        return Ok([0.0, 0.0, 0.0]);
    }

    let b_hat = [
        plane_bivector_yz_zx_xy[0] / b_norm,
        plane_bivector_yz_zx_xy[1] / b_norm,
        plane_bivector_yz_zx_xy[2] / b_norm,
    ];
    let (sh, ch) = (0.5 * angle_rad).sin_cos();

    let rotor = [
        ch,
        0.0,
        0.0,
        0.0,
        -sh * b_hat[0],
        -sh * b_hat[1],
        -sh * b_hat[2],
        0.0,
    ];
    let rotor_rev = [
        ch,
        0.0,
        0.0,
        0.0,
        sh * b_hat[0],
        sh * b_hat[1],
        sh * b_hat[2],
        0.0,
    ];
    let v_unit_mv = [
        0.0,
        vec_xyz[0] / v_scale,
        vec_xyz[1] / v_scale,
        vec_xyz[2] / v_scale,
        0.0,
        0.0,
        0.0,
        0.0,
    ];

    let rv = ga3_geometric_product(&rotor, &v_unit_mv);
    let rvr = ga3_geometric_product(&rv, &rotor_rev);
    let out = [rvr[1] * v_scale, rvr[2] * v_scale, rvr[3] * v_scale];
    ensure_finite(&out, "clifford_ga3 rotated output")?;
    Ok(out)
}

// ============================================================================
// 14. SoundStream / EnCodec Multi-Stage Residual Vector Quantization (RVQ)
// ============================================================================

/// Multi-stage Residual Vector Quantization (`RVQ`):
/// each `codebooks[s]` has length `k_s * d` (`k_s >= 1`).
///
/// Returns `(codes_per_stage, final_reconstructed, mse_after_each_stage)`.
#[allow(clippy::type_complexity)]
pub fn rvq_residual_vector_quantize(
    n_vecs: usize,
    d: usize,
    inputs: &[f64],
    codebooks: &[Vec<f64>],
) -> AxiomResult<(Vec<Vec<usize>>, Vec<f64>, Vec<f64>)> {
    let nd = checked_mat_len(n_vecs, d)?;
    if n_vecs == 0 || d == 0 || codebooks.is_empty() || inputs.len() != nd {
        return Err(inv_arg("rvq_residual_vector_quantize invalid dimensions"));
    }
    ensure_finite(inputs, "rvq inputs")?;
    for cb in codebooks {
        if cb.is_empty() || !cb.len().is_multiple_of(d) {
            return Err(inv_arg(
                "rvq_residual_vector_quantize codebook must have length k_s * d with k_s >= 1",
            ));
        }
        ensure_finite(cb, "rvq codebook")?;
    }

    let mut codes_per_stage = Vec::with_capacity(codebooks.len());
    let mut reconstructed = vec![0.0_f64; nd];
    let mut residual = inputs.to_vec();
    let mut mse_stages = Vec::with_capacity(codebooks.len());

    for cb in codebooks {
        let k_s = cb.len() / d;
        let mut stage_codes = Vec::with_capacity(n_vecs);

        for i in 0..n_vecs {
            let r_vec = &residual[i * d..(i + 1) * d];
            let mut best_k = 0usize;
            let mut best_dist = f64::INFINITY;
            for k in 0..k_s {
                let c_vec = &cb[k * d..(k + 1) * d];
                let dist = dist_l2_f64(r_vec, c_vec)?;
                if dist < best_dist {
                    best_dist = dist;
                    best_k = k;
                }
            }
            stage_codes.push(best_k);
            let chosen = &cb[best_k * d..(best_k + 1) * d];
            for j in 0..d {
                reconstructed[i * d + j] += chosen[j];
                residual[i * d + j] = inputs[i * d + j] - reconstructed[i * d + j];
            }
        }
        ensure_finite(&reconstructed, "rvq reconstructed")?;
        ensure_finite(&residual, "rvq residual")?;
        let rmse = norm2_f64(&residual) / (nd as f64).sqrt();
        let mse = rmse * rmse;
        if !mse.is_finite() {
            return Err(non_finite(0, "rvq stage mse overflow"));
        }
        codes_per_stage.push(stage_codes);
        mse_stages.push(mse);
    }

    Ok((codes_per_stage, reconstructed, mse_stages))
}

// ============================================================================
// 15. Robbins-Miyasawa-Efron Tweedie Posterior Mean Denoising Step
// ============================================================================

/// Robbins-Miyasawa-Efron Tweedie posterior mean step
/// $\hat{x}_0 = \frac{x_t + (1 - \bar{\alpha}) s_\theta(x_t)}{\sqrt{\bar{\alpha}}}$ for `alpha_bar in (0.0, 1.0]`.
pub fn tweedie_denoising_score_step(
    x_noisy: &[f64],
    alpha_bar: f64,
    score_est: &[f64],
) -> AxiomResult<Vec<f64>> {
    let d = x_noisy.len();
    if d == 0 || score_est.len() != d {
        return Err(inv_arg("tweedie_denoising_score_step length mismatch"));
    }
    ensure_finite(x_noisy, "tweedie x_noisy")?;
    ensure_finite(score_est, "tweedie score_est")?;
    if !alpha_bar.is_finite() {
        return Err(non_finite(0, "tweedie alpha_bar"));
    }
    if alpha_bar <= 0.0 || alpha_bar > 1.0 {
        return Err(inv_arg(
            "tweedie_denoising_score_step requires alpha_bar in (0.0, 1.0]",
        ));
    }

    let inv_sqrt_ab = 1.0 / alpha_bar.sqrt();
    if !inv_sqrt_ab.is_finite() {
        return Err(non_finite(0, "tweedie 1 / sqrt(alpha_bar) overflow"));
    }
    let one_minus_ab = 1.0 - alpha_bar;
    let mut x0_hat = Vec::with_capacity(d);
    for i in 0..d {
        let num = x_noisy[i] + one_minus_ab * score_est[i];
        x0_hat.push(num * inv_sqrt_ab);
    }
    ensure_finite(&x0_hat, "tweedie output")?;
    Ok(x0_hat)
}

// ============================================================================
// 16. Kirchenbauer et al. (2023) LLM Statistical Watermarking
// ============================================================================

#[inline]
fn watermark_token_is_green(secret_key: u64, prev_tok: u32, curr_tok: u32, gamma: f64) -> bool {
    let pair = ((prev_tok as u64) << 32) | (curr_tok as u64);
    let mut rng = Philox4x32::new(secret_key ^ 0x9E37_79B9_7F4A_7C15, pair);
    let words = rng.next_u32x4();
    let u53 = (((words[1] as u64) << 32) | (words[0] as u64)) >> 11;
    let u01 = ((u53 as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0);
    u01 < gamma
}

/// Kirchenbauer et al. (2023) LLM Statistical Watermark detector
/// (`token_ids.len() >= 2`, `vocab_size >= 4`, `gamma_green_frac in (0.0, 1.0)`):
/// scores `T = token_ids.len() - 1` bigram transitions via `Philox4x32` hashing and computes
/// the one-proportion $z$-statistic $z = \frac{|s|_G - \gamma T}{\sqrt{T \gamma (1 - \gamma)}}$.
///
/// Returns `(green_count, z_score)`.
pub fn kirchenbauer_watermark_score(
    token_ids: &[u32],
    vocab_size: u32,
    gamma_green_frac: f64,
    secret_key: u64,
) -> AxiomResult<(usize, f64)> {
    if token_ids.len() < 2 || vocab_size < 4 {
        return Err(inv_arg(
            "kirchenbauer_watermark_score requires token_ids.len() >= 2 and vocab_size >= 4",
        ));
    }
    if !gamma_green_frac.is_finite() {
        return Err(non_finite(0, "kirchenbauer gamma_green_frac"));
    }
    if gamma_green_frac <= 0.0 || gamma_green_frac >= 1.0 {
        return Err(inv_arg(
            "kirchenbauer_watermark_score requires gamma_green_frac in (0.0, 1.0)",
        ));
    }
    if token_ids.iter().any(|&tok| tok >= vocab_size) {
        return Err(inv_arg(
            "kirchenbauer_watermark_score token_id exceeds vocab_size",
        ));
    }

    let t_scored = token_ids.len() - 1;
    let mut green_count = 0usize;
    for w in token_ids.windows(2) {
        if watermark_token_is_green(secret_key, w[0], w[1], gamma_green_frac) {
            green_count += 1;
        }
    }

    let tf = t_scored as f64;
    let std_null = (tf * gamma_green_frac * (1.0 - gamma_green_frac)).sqrt();
    if !std_null.is_finite() || std_null <= 0.0 {
        return Err(inv_arg(
            "kirchenbauer_watermark_score degenerate binomial variance underflow",
        ));
    }
    let z_score = ((green_count as f64) - gamma_green_frac * tf) / std_null;
    if !z_score.is_finite() {
        return Err(non_finite(0, "kirchenbauer z_score overflow"));
    }
    Ok((green_count, z_score))
}

// ============================================================================
// Unit & Adversarial Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sae_patching_ibp_smoothing_ewc_hypernet_and_ttt_succeed() {
        // 1. Top-K SAE reduces reconstruction MSE while enforcing L0 <= top_k
        let n_s = 24usize;
        let d_in = 4usize;
        let mut acts = Vec::with_capacity(n_s * d_in);
        for i in 0..n_s {
            if i % 2 == 0 {
                acts.extend_from_slice(&[2.0, 0.5, 0.0, 0.0]);
            } else {
                acts.extend_from_slice(&[0.0, 0.0, -1.5, 1.0]);
            }
        }
        let (mse0, mse_f, mean_l0) =
            sparse_autoencoder_topk_step(n_s, d_in, 8, &acts, 2, 80, 0.15, 2027).unwrap();
        assert!(mse_f < 0.25 * mse0, "mse0={mse0}, mse_f={mse_f}");
        assert!(mean_l0 <= 2.0 + 1e-12 && mean_l0 > 0.0);

        // 2. Causal Activation Patching identifies dominant circuit unit #2 and sums to clean - corrupt
        let clean = [0.2, -0.5, 3.4, 0.1];
        let corrupt = [0.18, -0.45, -1.6, 0.05];
        let w_read = [0.5, -0.4, 1.8, 0.3];
        let (dom, ies) = causal_activation_patching_effect(&clean, &corrupt, &w_read).unwrap();
        assert_eq!(dom, 2);
        let sum_ie: f64 = ies.iter().sum();
        let total_diff = dot_f64(&clean, &w_read) - dot_f64(&corrupt, &w_read);
        assert!((sum_ie - total_diff).abs() < 1e-13);

        // 3. IBP certifies clean margin at small eps and rejects at huge eps; tighter when weights share columns
        let x0 = [1.0, -1.0];
        let w1 = [1.5, -1.0, -0.5, 1.2, 0.8, 0.8];
        let b1 = [0.2, 0.1, 0.5];
        let w2 = [2.0, -1.5, 3.0, -1.0, 2.0, 3.0]; // hidden unit 1 favors rival class 1; unit 2 cancels identically!
        let b2 = [0.5, -0.5];
        let (m_zero, ok_zero) = ibp_certified_linf_margin(&x0, 0.0, &w1, &b1, 3, &w2, &b2, 0).unwrap();
        let (m_small, ok_small) = ibp_certified_linf_margin(&x0, 0.2, &w1, &b1, 3, &w2, &b2, 0).unwrap();
        let (m_big, ok_big) = ibp_certified_linf_margin(&x0, 5.0, &w1, &b1, 3, &w2, &b2, 0).unwrap();
        assert!(ok_zero && ok_small && m_small < m_zero && !ok_big && m_big < 0.0);

        // 4. Randomized Smoothing inverse normal CDF accurate to < 1e-14
        assert_eq!(randomized_smoothing_certified_l2_radius(0.5, 0.5).unwrap(), 0.0);
        assert_eq!(randomized_smoothing_certified_l2_radius(0.3, 0.5).unwrap(), 0.0);
        // Phi(1.0) = 0.8413447460685429, Phi(3.5) = 0.9997673709209645
        let r1 = randomized_smoothing_certified_l2_radius(0.841_344_746_068_542_9, 2.0).unwrap();
        assert!((r1 - 2.0).abs() < 1e-13, "r1={r1}");
        let r_tail = randomized_smoothing_certified_l2_radius(0.999_767_370_920_964_5, 1.0).unwrap();
        assert!((r_tail - 3.5).abs() < 1e-12, "r_tail={r_tail}");

        // 5. EWC protects high-Fisher Task A weights even at stiff lambda_ewc = 200.0
        let wa = [2.0, -1.5, 0.8, 1.2];
        let fisher_a = [25.0, 20.0, 0.05, 0.02];
        let wb = [-1.0, 2.5, -2.0, -0.5];
        let mask_b = [1.0, 1.0, 1.0, 1.0];
        let (forget_ewc, forget_naive) =
            ewc_continual_learning_demo(&wa, &fisher_a, &wb, &mask_b, 200.0, 60, 0.1).unwrap();
        assert!(forget_ewc < 0.01 * forget_naive, "ewc={forget_ewc}, naive={forget_naive}");

        // 6. Hypernetwork flips linear transformation dynamically with context sign
        let hw = [
            1.0, 0.0, // W[0,0] = c0
            0.0, 1.0, // W[0,1] = c1
            0.0, -1.0, // W[1,0] = -c1
            1.0, 0.0, // W[1,1] = c0
        ]; // 2D scaled rotation matrix generated from context [cos, sin]!
        let y_pos = hypernetwork_conditioned_linear(&[0.0, 1.0], 2, &[3.0, 4.0], 2, 2, &hw).unwrap();
        assert!((y_pos[0] - 4.0).abs() < 1e-12 && (y_pos[1] + 3.0).abs() < 1e-12);

        // 7. Test-Time Training fast weights adapt to shifted test distribution
        let supp_x = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0];
        let supp_y = [3.0, -2.0, 1.0, 8.0]; // shifted rule: y = 3*x0 - 2*x1
        let q_x = [1.5, 0.5, -1.0, 2.0];
        let q_y = [3.5, -7.0];
        let (w_ttt, mse_pre, mse_post) = test_time_training_fast_weights_adapt(
            &supp_x,
            &supp_y,
            &q_x,
            &q_y,
            4,
            2,
            &[0.5, 0.5],
            60,
            0.15,
        )
        .unwrap();
        assert!(mse_post < 1e-4 && mse_pre > 10.0);
        assert!((w_ttt[0] - 3.0).abs() < 1e-2 && (w_ttt[1] + 2.0).abs() < 1e-2);
    }

    #[test]
    fn prm_orpo_sac_cql_egnn_clifford_rvq_tweedie_and_watermark_succeed() {
        // 1. PRM Best-of-N picks consistent multi-step trace and PRM-weighted consensus answer
        let traces = vec![
            vec![0.95, 0.02, 0.90], // flawed step 2 -> low geom mean ~ 0.257, answer 99
            vec![0.82, 0.80, 0.79], // solid trace -> geom mean ~ 0.803, answer 42
            vec![0.75, 0.78, 0.76], // solid trace -> geom mean ~ 0.763, answer 42
        ];
        let answers = [99, 42, 42];
        let (best_idx, weighted_ans, best_g) = prm_best_of_n_step_verify(&traces, &answers).unwrap();
        assert_eq!(best_idx, 1);
        assert_eq!(weighted_ans, 42);
        assert!((best_g - (0.82_f64 * 0.80 * 0.79).cbrt()).abs() < 1e-12);

        // 2. ORPO finite-difference analytical gradient verification (both deep-negative and near-0 logp!)
        let mut lp_w = vec![-1.4, -0.25, -8.5, -1e-4];
        let mut lp_l = vec![-2.1, -0.95, -6.0, -0.02];
        let lam = 0.65;
        let (_loss, gw, gl) = orpo_reference_free_loss_and_grad(&lp_w, &lp_l, lam).unwrap();
        let eps = 1e-7;
        for i in 0..4 {
            let orig_w = lp_w[i];
            lp_w[i] = orig_w + eps;
            let (lp1, _, _) = orpo_reference_free_loss_and_grad(&lp_w, &lp_l, lam).unwrap();
            lp_w[i] = orig_w - eps;
            let (lm1, _, _) = orpo_reference_free_loss_and_grad(&lp_w, &lp_l, lam).unwrap();
            lp_w[i] = orig_w;
            let fd_w = (lp1 - lm1) / (2.0 * eps);
            assert!(
                (fd_w - gw[i]).abs() <= 1e-7 * (1.0 + gw[i].abs()),
                "i={i}: fd_w={fd_w}, gw={}",
                gw[i]
            );

            let orig_l = lp_l[i];
            lp_l[i] = orig_l + eps;
            let (lp2, _, _) = orpo_reference_free_loss_and_grad(&lp_w, &lp_l, lam).unwrap();
            lp_l[i] = orig_l - eps;
            let (lm2, _, _) = orpo_reference_free_loss_and_grad(&lp_w, &lp_l, lam).unwrap();
            lp_l[i] = orig_l;
            let fd_l = (lp2 - lm2) / (2.0 * eps);
            assert!(
                (fd_l - gl[i]).abs() <= 1e-7 * (1.0 + gl[i].abs()),
                "i={i}: fd_l={fd_l}, gl={}",
                gl[i]
            );
        }

        // 3. SAC handles pi(a) == 0 cleanly and increases alpha when H(pi) < target_entropy
        let q1 = [1.0, 2.5, 0.5];
        let q2 = [1.2, 2.0, 0.4];
        let probs_low_ent = [0.95, 0.05, 0.0];
        let (y_sac, ent_low, alpha_up) =
            sac_maxent_backup_and_alpha_step(&q1, &q2, &probs_low_ent, 1.0, 0.99, 0.0, 0.8, 0.1)
                .unwrap();
        assert!(y_sac.is_finite() && ent_low < 0.8 && alpha_up > 1.0);
        let probs_high_ent = [0.34, 0.33, 0.33];
        let (_, ent_hi, alpha_dn) =
            sac_maxent_backup_and_alpha_step(&q1, &q2, &probs_high_ent, 1.0, 0.99, 0.0, 0.5, 0.1)
                .unwrap();
        assert!(ent_hi > 0.5 && alpha_dn < 1.0);

        // 4. CQL pushes OOD Q-values down (positive gradient on OOD actions) and matches finite diff
        let mut qs = [1.2, 4.5, 0.8, 2.1]; // action 1 is inflated OOD action; dataset_action = 0
        let (cql_l, cql_g) = cql_conservative_q_loss(&qs, 0, 1.1, 1.5).unwrap();
        assert!(cql_l > 0.0 && cql_g[1] > 0.5 && cql_g[2] > 0.0 && cql_g[3] > 0.0);
        for a in 0..4 {
            let orig = qs[a];
            qs[a] = orig + 1e-6;
            let (lp, _) = cql_conservative_q_loss(&qs, 0, 1.1, 1.5).unwrap();
            qs[a] = orig - 1e-6;
            let (lm, _) = cql_conservative_q_loss(&qs, 0, 1.1, 1.5).unwrap();
            qs[a] = orig;
            assert!(((lp - lm) / 2e-6 - cql_g[a]).abs() < 1e-9);
        }

        // 5. EGNN strict E(3) roto-reflection + translation equivariance & scalar invariance!
        let coords = [[0.0, 1.0, -0.5], [1.2, -0.3, 0.8], [-0.7, 0.4, 1.5]];
        let scalars = [0.6, -0.2, 1.1];
        let (c_out, h_out) = egnn_equivariant_layer_3d(&coords, &scalars, 0.7, 0.4).unwrap();
        // Apply improper orthogonal transformation R (90-deg XY rotation + Z reflection, det = -1) + shift t
        let shift = [10.0, -5.0, 3.5];
        let transform = |p: [f64; 3]| -> [f64; 3] { [-p[1] + shift[0], p[0] + shift[1], -p[2] + shift[2]] };
        let coords_tf: Vec<[f64; 3]> = coords.iter().map(|&p| transform(p)).collect();
        let (c_tf_out, h_tf_out) =
            egnn_equivariant_layer_3d(&coords_tf, &scalars, 0.7, 0.4).unwrap();
        for i in 0..3 {
            assert!((h_out[i] - h_tf_out[i]).abs() < 1e-13);
            let expected_c = transform(c_out[i]);
            for axis in 0..3 {
                assert!(
                    (c_tf_out[i][axis] - expected_c[axis]).abs() < 1e-12,
                    "equivariance mismatch"
                );
            }
        }

        // 6. Clifford G(3,0) rotor preserves norm to machine precision and rotates e1 -> e2 by pi/2 in e12 plane
        let r_xy = clifford_ga3_rotor_rotate([1.0, 0.0, 0.0], [0.0, 0.0, 2.5], 0.5 * PI).unwrap();
        assert!(r_xy[0].abs() < 1e-15 && (r_xy[1] - 1.0).abs() < 1e-15 && r_xy[2].abs() < 1e-15);
        let v_orig = [3.7, -2.1, 5.4];
        let v_rot = clifford_ga3_rotor_rotate(v_orig, [1.2, -0.9, 2.3], 1.2345).unwrap();
        assert!((norm2_f64(&v_orig) - norm2_f64(&v_rot)).abs() < 1e-14);

        // 7. Multi-stage RVQ monotonically reduces quantization MSE and matches codebook sum
        let inputs = [1.35, -0.82, -1.15, 0.94, 0.48, -0.33];
        let cb1 = vec![1.0, -1.0, -1.0, 1.0, 0.5, -0.5, 0.0, 0.0];
        let cb2 = vec![0.3, 0.2, -0.2, -0.1, 0.0, 0.2, 0.0, 0.0];
        let cb3 = vec![0.05, -0.02, 0.05, 0.04, -0.02, -0.03, 0.0, 0.0];
        let (codes, rec, mses) =
            rvq_residual_vector_quantize(3, 2, &inputs, &[cb1, cb2, cb3]).unwrap();
        assert_eq!(codes.len(), 3);
        assert_eq!(rec.len(), 6);
        assert!(mses[1] <= mses[0] && mses[2] <= mses[1] && mses[2] < 1e-3, "mses={mses:?}");

        // 8. Tweedie posterior mean recovers exact x0 for Gaussian point-mass score s(x_t) = -(x_t - sqrt(ab)*x0)/(1 - ab)
        let x0_true = [2.0, -3.5, 1.25];
        let ab = 0.36_f64; // sqrt(ab) = 0.6
        let xt = [1.5, -1.8, 0.9];
        let score: Vec<f64> = xt
            .iter()
            .zip(x0_true.iter())
            .map(|(&x, &x0)| -(x - ab.sqrt() * x0) / (1.0 - ab))
            .collect();
        let x0_est = tweedie_denoising_score_step(&xt, ab, &score).unwrap();
        for i in 0..3 {
            assert!((x0_est[i] - x0_true[i]).abs() < 1e-14);
        }

        // 9. Kirchenbauer LLM Watermark detects green-biased token stream with z > 6 while wrong key gives |z| < 2.5
        let key = 0xCAFE_BABE_2027_0009;
        let vocab = 128u32;
        let gamma = 0.25;
        let mut wm_tokens = Vec::with_capacity(121);
        wm_tokens.push(7u32);
        for step in 0..120u32 {
            let prev = *wm_tokens.last().unwrap();
            let chosen = (0..vocab)
                .map(|c| (step.wrapping_mul(17).wrapping_add(c)) % vocab)
                .find(|&cand| watermark_token_is_green(key, prev, cand, gamma))
                .unwrap_or(0);
            wm_tokens.push(chosen);
        }
        let (gc_true, z_true) = kirchenbauer_watermark_score(&wm_tokens, vocab, gamma, key).unwrap();
        let (_gc_wrong, z_wrong) =
            kirchenbauer_watermark_score(&wm_tokens, vocab, gamma, key ^ 0xDEAD_BEEF).unwrap();
        assert_eq!(gc_true, 120);
        assert!(z_true > 15.0 && z_wrong.abs() < 3.0, "z_true={z_true}, z_wrong={z_wrong}");
    }

    #[test]
    fn frontier_v9_adversarial_nan_scale_and_domain_guards() {
        assert!(sparse_autoencoder_topk_step(2, 2, 2, &[1.0; 4], 3, 5, 0.1, 1).is_err());
        // Macro-scale 1e6 SAE remains stable and finite without gradient explosion
        let big_acts = [1e6, -2e6, 1.5e6, -0.5e6];
        let (m0, mf, l0) =
            sparse_autoencoder_topk_step(2, 2, 4, &big_acts, 2, 10, 0.1, 99).unwrap();
        assert!(m0.is_finite() && mf.is_finite() && l0.is_finite() && mf <= m0);

        assert!(causal_activation_patching_effect(&[], &[], &[]).is_err());
        assert!(ibp_certified_linf_margin(&[1.0], -0.1, &[1.0], &[0.0], 1, &[1.0, -1.0], &[0.0, 0.0], 0).is_err());
        assert!(randomized_smoothing_certified_l2_radius(1.0, 0.5).is_err());
        assert!(randomized_smoothing_certified_l2_radius(-0.01, 0.5).is_err());
        assert!(randomized_smoothing_certified_l2_radius(0.8, 0.0).is_err());
        assert!(ewc_continual_learning_demo(&[1.0], &[-0.1], &[0.0], &[1.0], 1.0, 5, 0.1).is_err());
        assert!(hypernetwork_conditioned_linear(&[1.0], 1, &[1.0], 1, 1, &[f64::NAN]).is_err());
        assert!(prm_best_of_n_step_verify(&[vec![0.0]], &[1]).is_err());
        assert!(prm_best_of_n_step_verify(&[vec![1.01]], &[1]).is_err());
        assert!(orpo_reference_free_loss_and_grad(&[0.0], &[-1.0], 0.5).is_err());
        assert!(sac_maxent_backup_and_alpha_step(&[1.0, 2.0], &[1.0, 2.0], &[0.6, 0.6], 0.0, 0.9, 0.0, 0.5, 0.1).is_err());
        assert!(cql_conservative_q_loss(&[1.0, 2.0], 2, 1.0, 0.5).is_err());
        assert!(egnn_equivariant_layer_3d(&[[0.0, 0.0, 0.0]], &[1.0], 1.0, 1.0).is_err());
        assert!(clifford_ga3_rotor_rotate([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], 1.0).is_err());
        // Macro-scale 1e305 Clifford rotor rotation never overflows intermediate squares
        let rot_macro = clifford_ga3_rotor_rotate([1e305, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5 * PI).unwrap();
        assert!(rot_macro[0].abs() < 1e290 && (rot_macro[1] - 1e305).abs() < 1e291);
        assert!(rvq_residual_vector_quantize(1, 2, &[1.0, 2.0], &[vec![1.0]]).is_err());
        assert!(tweedie_denoising_score_step(&[1.0], 0.0, &[0.1]).is_err());
        assert!(tweedie_denoising_score_step(&[1.0], 1.01, &[0.1]).is_err());
        assert!(kirchenbauer_watermark_score(&[0, 5], 5, 0.5, 42).is_err()); // token_id 5 >= vocab_size 5
        assert!(kirchenbauer_watermark_score(&[0, 1], 3, 0.5, 42).is_err()); // vocab_size < 4

        // Single-query (query_true_y len == 1, query_x len == d) TTT fast-weight adaptation
        let (w_1q, pre_1q, post_1q) = test_time_training_fast_weights_adapt(
            &[1.0, 0.0, 0.0, 1.0],
            &[2.0, -3.0],
            &[1.0, 1.0],
            &[-1.0],
            2,
            2,
            &[0.0, 0.0],
            65,
            0.3,
        )
        .unwrap();
        assert!(post_1q < 1e-6 && pre_1q > 0.5 && (w_1q[0] - 2.0).abs() < 1e-3);

        // Deep-tail Randomized Smoothing p_a_lower = 1 - 1e-12 (~7.0344838 sigma) roundtrips erfc to < 1e-13
        let p_deep = 1.0 - 1e-12;
        let z_deep = randomized_smoothing_certified_l2_radius(p_deep, 1.0).unwrap();
        let tail_check = 0.5 * erfc_laplace_cf(z_deep * FRAC_1_SQRT_2);
        assert!((tail_check - (1.0 - p_deep)).abs() < 1e-25, "z_deep={z_deep}, tail={tail_check}");
    }
}
