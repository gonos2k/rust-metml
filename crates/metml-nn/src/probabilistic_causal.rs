//! Bayesian & Non-Parametric Probabilistic Machine Learning, Contextual & Multi-Armed Bandits,
//! Robust M-Estimation (`Huber IRLS`, `RANSAC`), Quantile & Conformalized Quantile Regression (`CQR`),
//! Anomaly Detection (`Isolation Forest`, `LOF`), Causal Inference (`Pearl Backdoor ATE`, `Granger`),
//! Survival Analysis (`Kaplan-Meier`), and Spatial Geostatistics (`Ordinary Kriging`).
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]` (enforced at crate root).

use core::f64::consts::TAU;
use metml_core::{AxiomError, AxiomResult, Philox4x32};
use metml_tensor::{
    cholesky_decompose_f64, cholesky_solve_f64, cholesky_solve_with_factor, lu_solve_f64,
    qr_least_squares_f64,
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

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Scale-safe L2 norm preventing intermediate `x^2` overflow or underflow.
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

/// Deterministic `f64` stream wrapper around `Philox4x32`.
#[derive(Debug, Clone)]
struct PhiloxStream64 {
    rng: Philox4x32,
    buf: [u32; 4],
    idx: usize,
    spare_normal: Option<f64>,
}

impl PhiloxStream64 {
    #[inline]
    fn new(seed: u64, stream: u64) -> Self {
        let mut rng = Philox4x32::new(seed, stream);
        let buf = rng.next_u32x4();
        Self {
            rng,
            buf,
            idx: 0,
            spare_normal: None,
        }
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        if self.idx >= 4 {
            self.buf = self.rng.next_u32x4();
            self.idx = 0;
        }
        let w = self.buf[self.idx];
        self.idx += 1;
        w
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let lo = self.next_u32() as u64;
        let hi = self.next_u32() as u64;
        (hi << 32) | lo
    }

    /// Exact open-interval `(0.0, 1.0)` uniform `f64` (`[2^-53, 1 - 2^-53]`).
    #[inline]
    fn next_open01(&mut self) -> f64 {
        let u52 = self.next_u64() >> 12;
        ((u52 as f64) + 0.5) * (1.0 / 4_503_599_627_370_496.0)
    }

    /// Unbiased integer in `0..bound` (`bound > 0`) via Lemire/rejection modulo.
    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let b = bound as u64;
        let zone = u64::MAX - (u64::MAX % b);
        loop {
            let x = self.next_u64();
            if x < zone {
                return (x % b) as usize;
            }
        }
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    #[inline]
    fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_open01();
        let u2 = self.next_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Marsaglia & Tsang (2000) exact `Gamma(alpha, 1)` sampler (`alpha > 0`).
    fn sample_gamma(&mut self, alpha: f64) -> f64 {
        if alpha < 1.0 {
            let g = self.sample_gamma(alpha + 1.0);
            let u = self.next_open01();
            return g * u.powf(1.0 / alpha);
        }
        let d = alpha - (1.0 / 3.0);
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let z = self.next_normal();
            let one_plus_cz = 1.0 + c * z;
            if one_plus_cz <= 0.0 {
                continue;
            }
            let v = one_plus_cz * one_plus_cz * one_plus_cz;
            let u = self.next_open01();
            let z2 = z * z;
            if u < 1.0 - 0.0331 * (z2 * z2) {
                return d * v;
            }
            if u.ln() < 0.5 * z2 + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }
}

// ============================================================================
// 1. Exact Cholesky Gaussian Process Regression (RBF Kernel)
// ============================================================================

/// Hyperparameters for [`gaussian_process_rbf_predict`].
#[derive(Debug, Clone, Copy)]
pub struct GprRbfConfig {
    pub length_scale: f64,
    pub signal_var: f64,
    pub noise_var: f64,
}

/// Posterior predictions and marginal likelihood of [`gaussian_process_rbf_predict`].
#[derive(Debug, Clone)]
pub struct GprOutcome {
    pub mean: Vec<f64>,
    pub variance: Vec<f64>,
    pub log_marginal_likelihood: f64,
}

#[inline]
fn rbf_kernel(x1: &[f64], x2: &[f64], ell: f64, sig_var: f64) -> f64 {
    let mut half_sq = 0.0_f64;
    for (&a, &b) in x1.iter().zip(x2.iter()) {
        let raw = a - b;
        let z = if raw.is_finite() {
            raw / ell
        } else {
            (a / ell) - (b / ell)
        };
        half_sq += 0.5 * z * z;
    }
    sig_var * (-half_sq).exp()
}

/// Exact Cholesky Gaussian Process Regression with squared-exponential (RBF) covariance.
pub fn gaussian_process_rbf_predict(
    n_train: usize,
    d: usize,
    x_train: &[f64],
    y_train: &[f64],
    n_test: usize,
    x_test: &[f64],
    cfg: GprRbfConfig,
) -> AxiomResult<GprOutcome> {
    if n_train == 0
        || d == 0
        || n_test == 0
        || checked_mat_len(n_train, d)? != x_train.len()
        || y_train.len() != n_train
        || checked_mat_len(n_test, d)? != x_test.len()
    {
        return Err(inv_arg("gaussian_process_rbf_predict dimension mismatch"));
    }
    let nn = checked_mat_len(n_train, n_train)?;
    ensure_finite(x_train, "gpr x_train")?;
    ensure_finite(y_train, "gpr y_train")?;
    ensure_finite(x_test, "gpr x_test")?;
    if !cfg.length_scale.is_finite()
        || cfg.length_scale <= 0.0
        || !cfg.signal_var.is_finite()
        || cfg.signal_var <= 0.0
        || !cfg.noise_var.is_finite()
        || cfg.noise_var < 0.0
    {
        return Err(inv_arg(
            "gaussian_process_rbf_predict invalid kernel hyperparameters",
        ));
    }

    let diag_val = cfg.signal_var + cfg.noise_var;
    if !diag_val.is_finite() {
        return Err(non_finite(0, "gpr diagonal variance overflow"));
    }

    let mut k_mat = vec![0.0; nn];
    for i in 0..n_train {
        k_mat[i * n_train + i] = diag_val;
        let xi = &x_train[i * d..(i + 1) * d];
        for j in (i + 1)..n_train {
            let xj = &x_train[j * d..(j + 1) * d];
            let kv = rbf_kernel(xi, xj, cfg.length_scale, cfg.signal_var);
            k_mat[i * n_train + j] = kv;
            k_mat[j * n_train + i] = kv;
        }
    }

    let l = cholesky_decompose_f64(n_train, &k_mat)?;
    let alpha = cholesky_solve_with_factor(n_train, &l, y_train)?;

    let mut mean = vec![0.0; n_test];
    let mut variance = vec![0.0; n_test];
    let mut k_star = vec![0.0; n_train];
    let mut v = vec![0.0; n_train];

    for m in 0..n_test {
        let xs = &x_test[m * d..(m + 1) * d];
        for i in 0..n_train {
            let xi = &x_train[i * d..(i + 1) * d];
            k_star[i] = rbf_kernel(xi, xs, cfg.length_scale, cfg.signal_var);
        }
        mean[m] = dot_f64(&k_star, &alpha);
        for i in 0..n_train {
            let mut s = k_star[i];
            for k in 0..i {
                s -= l[i * n_train + k] * v[k];
            }
            v[i] = s / l[i * n_train + i];
        }
        let v_norm = norm2_f64(&v);
        let v_sq = v_norm * v_norm;
        if !v_sq.is_finite() {
            return Err(non_finite(m, "gpr predictive variance overflow"));
        }
        variance[m] = (cfg.signal_var - v_sq).max(0.0);
    }

    let data_fit = dot_f64(y_train, &alpha);
    let log_det_half: f64 = (0..n_train).map(|i| l[i * n_train + i].ln()).sum();
    let log_marginal_likelihood =
        -0.5 * data_fit - log_det_half - 0.5 * (n_train as f64) * TAU.ln();

    ensure_finite(&mean, "gpr mean")?;
    ensure_finite(&variance, "gpr variance")?;
    if !log_marginal_likelihood.is_finite() {
        return Err(non_finite(0, "gpr log_marginal_likelihood overflow"));
    }

    Ok(GprOutcome {
        mean,
        variance,
        log_marginal_likelihood,
    })
}

// ============================================================================
// 2. Stochastic Multi-Armed Bandits: UCB1 & Exact Marsaglia-Tsang Thompson Sampling
// ============================================================================

/// Simulation diagnostics returned by [`ucb1_bandit_simulate`] and [`thompson_bernoulli_bandit_simulate`].
#[derive(Debug, Clone)]
pub struct BanditOutcome {
    pub pull_counts: Vec<usize>,
    pub cumulative_regret: f64,
    pub best_arm_share: f64,
}

/// Upper Confidence Bound (`UCB1`) bandit simulation with Gaussian reward noise ($\sigma = 0.25$).
pub fn ucb1_bandit_simulate(
    true_means: &[f64],
    horizon: usize,
    c_explore: f64,
    seed: u64,
) -> AxiomResult<BanditOutcome> {
    let k_arms = true_means.len();
    if k_arms == 0 || horizon < k_arms || !c_explore.is_finite() || c_explore < 0.0 {
        return Err(inv_arg("ucb1_bandit_simulate invalid inputs"));
    }
    ensure_finite(true_means, "ucb1 true_means")?;

    let mu_star = true_means.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut rng = PhiloxStream64::new(seed, 0x5543_4231);
    let mut pull_counts = vec![0usize; k_arms];
    let mut reward_sums = vec![0.0_f64; k_arms];
    let mut cumulative_regret = 0.0_f64;

    for t_idx in 0..horizon {
        let arm = if t_idx < k_arms {
            t_idx
        } else {
            let ln_t = ((t_idx + 1) as f64).ln();
            let mut best_a = 0usize;
            let mut best_ucb = f64::NEG_INFINITY;
            for a in 0..k_arms {
                let emp_mean = reward_sums[a] / (pull_counts[a] as f64);
                let bonus = c_explore * (ln_t / (pull_counts[a] as f64)).sqrt();
                let ucb = emp_mean + bonus;
                if !ucb.is_finite() {
                    return Err(non_finite(a, "ucb1 score overflow"));
                }
                if ucb > best_ucb {
                    best_ucb = ucb;
                    best_a = a;
                }
            }
            best_a
        };

        let r = true_means[arm] + 0.25 * rng.next_normal();
        if !r.is_finite() {
            return Err(non_finite(t_idx, "ucb1 reward overflow"));
        }
        pull_counts[arm] += 1;
        reward_sums[arm] += r;
        if !reward_sums[arm].is_finite() {
            return Err(non_finite(arm, "ucb1 reward sum overflow"));
        }
        let inst_regret = (mu_star - true_means[arm]).max(0.0);
        cumulative_regret += inst_regret;
    }

    if !cumulative_regret.is_finite() {
        return Err(non_finite(0, "ucb1 cumulative_regret overflow"));
    }
    let best_pulls: usize = (0..k_arms)
        .filter(|&a| true_means[a] == mu_star)
        .map(|a| pull_counts[a])
        .sum();
    let best_arm_share = (best_pulls as f64) / (horizon as f64);

    Ok(BanditOutcome {
        pull_counts,
        cumulative_regret,
        best_arm_share,
    })
}

/// Bernoulli Thompson Sampling using exact Marsaglia-Tsang Gamma-ratio `Beta(alpha, beta)` draws.
pub fn thompson_bernoulli_bandit_simulate(
    true_probs: &[f64],
    horizon: usize,
    seed: u64,
) -> AxiomResult<BanditOutcome> {
    let k_arms = true_probs.len();
    if k_arms == 0 || horizon == 0 {
        return Err(inv_arg("thompson_bernoulli_bandit_simulate invalid inputs"));
    }
    ensure_finite(true_probs, "thompson true_probs")?;
    if true_probs.iter().any(|&p| !(0.0..=1.0).contains(&p)) {
        return Err(inv_arg(
            "thompson_bernoulli_bandit_simulate requires probabilities in [0, 1]",
        ));
    }

    let p_star = true_probs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut rng = PhiloxStream64::new(seed, 0x5448_4F4D);
    let mut alphas = vec![1.0_f64; k_arms];
    let mut betas = vec![1.0_f64; k_arms];
    let mut pull_counts = vec![0usize; k_arms];
    let mut cumulative_regret = 0.0_f64;

    for _ in 0..horizon {
        let mut best_arm = 0usize;
        let mut best_theta = f64::NEG_INFINITY;
        for a in 0..k_arms {
            let ga = rng.sample_gamma(alphas[a]);
            let gb = rng.sample_gamma(betas[a]);
            let denom = ga + gb;
            let theta = if denom > 0.0 && denom.is_finite() {
                ga / denom
            } else {
                0.5
            };
            if theta > best_theta {
                best_theta = theta;
                best_arm = a;
            }
        }

        let win = rng.next_open01() < true_probs[best_arm];
        if win {
            alphas[best_arm] += 1.0;
        } else {
            betas[best_arm] += 1.0;
        }
        pull_counts[best_arm] += 1;
        cumulative_regret += (p_star - true_probs[best_arm]).max(0.0);
    }

    if !cumulative_regret.is_finite() {
        return Err(non_finite(0, "thompson cumulative_regret overflow"));
    }
    let best_pulls: usize = (0..k_arms)
        .filter(|&a| true_probs[a] == p_star)
        .map(|a| pull_counts[a])
        .sum();
    let best_arm_share = (best_pulls as f64) / (horizon as f64);

    Ok(BanditOutcome {
        pull_counts,
        cumulative_regret,
        best_arm_share,
    })
}

// ============================================================================
// 3. Disjoint LinUCB Contextual Bandit & Sherman-Morrison Rank-1 Inverse Update
// ============================================================================

fn validate_linucb_spd_and_quad(
    d: usize,
    a_inv: &[f64],
    x: &[f64],
    err_idx: usize,
) -> AxiomResult<(Vec<f64>, f64)> {
    for i in 0..d {
        if a_inv[i * d + i] <= 0.0 {
            return Err(inv_arg(
                "linucb a_inv must be SPD (non-positive diagonal entry)",
            ));
        }
    }
    for i in 0..d {
        let dii = a_inv[i * d + i];
        for j in (i + 1)..d {
            let djj = a_inv[j * d + j];
            let aij = a_inv[i * d + j];
            let aji = a_inv[j * d + i];
            let sym_scale = dii.max(djj).max(aij.abs()).max(aji.abs());
            if (aij - aji).abs() > 1e-9 * sym_scale {
                return Err(inv_arg("linucb a_inv must be symmetric"));
            }
            let sym_ij = 0.5 * aij + 0.5 * aji;
            if (sym_ij.abs() / dii.sqrt()) / djj.sqrt() >= 1.0 + 1e-9 {
                return Err(inv_arg("linucb a_inv is not SPD (2x2 minor violation)"));
            }
        }
    }
    let mut u = vec![0.0_f64; d];
    let mut quad = 0.0_f64;
    let mut abs_quad = 0.0_f64;
    for i in 0..d {
        let row = &a_inv[i * d..(i + 1) * d];
        let mut ui = 0.0_f64;
        let mut abs_ui = 0.0_f64;
        for j in 0..d {
            ui += row[j] * x[j];
            abs_ui += row[j].abs() * x[j].abs();
        }
        u[i] = ui;
        quad += x[i] * ui;
        abs_quad += x[i].abs() * abs_ui;
    }
    if !quad.is_finite() {
        return Err(non_finite(err_idx, "linucb score overflow"));
    }
    let quad_tol = if abs_quad.is_finite() {
        1e-10 * abs_quad
    } else {
        0.0
    };
    if quad < -quad_tol {
        return Err(inv_arg(
            "linucb a_inv is not SPD (negative quadratic form)",
        ));
    }
    Ok((u, quad))
}

/// Select the highest-UCB contextual arm $\arg\max_a \big(x_a^T \hat{\theta}_a + \alpha \sqrt{x_a^T A_a^{-1} x_a}\big)$.
pub fn linucb_select_arm(
    d: usize,
    a_inv_per_arm: &[Vec<f64>],
    b_per_arm: &[Vec<f64>],
    arm_contexts: &[f64],
    alpha: f64,
) -> AxiomResult<(usize, Vec<f64>)> {
    let n_arms = a_inv_per_arm.len();
    if d == 0
        || n_arms == 0
        || b_per_arm.len() != n_arms
        || checked_mat_len(n_arms, d)? != arm_contexts.len()
        || !alpha.is_finite()
        || alpha < 0.0
    {
        return Err(inv_arg("linucb_select_arm invalid dimensions or alpha"));
    }
    let dd = checked_mat_len(d, d)?;
    ensure_finite(arm_contexts, "linucb arm_contexts")?;

    let mut ucb_scores = Vec::with_capacity(n_arms);
    let mut chosen_arm = 0usize;
    let mut best_score = f64::NEG_INFINITY;

    for a in 0..n_arms {
        let a_inv = &a_inv_per_arm[a];
        let b_vec = &b_per_arm[a];
        if a_inv.len() != dd || b_vec.len() != d {
            return Err(inv_arg("linucb_select_arm per-arm matrix/vector mismatch"));
        }
        ensure_finite(a_inv, "linucb a_inv")?;
        ensure_finite(b_vec, "linucb b_vec")?;

        let x_a = &arm_contexts[a * d..(a + 1) * d];
        let (_, quad) = validate_linucb_spd_and_quad(d, a_inv, x_a, a)?;
        let mut mean_pred = 0.0_f64;
        for i in 0..d {
            let row = &a_inv[i * d..(i + 1) * d];
            let theta_i = dot_f64(row, b_vec);
            mean_pred += x_a[i] * theta_i;
        }
        if !mean_pred.is_finite() {
            return Err(non_finite(a, "linucb score overflow"));
        }
        let ucb = mean_pred + alpha * quad.max(0.0).sqrt();
        if !ucb.is_finite() {
            return Err(non_finite(a, "linucb ucb overflow"));
        }
        if ucb > best_score {
            best_score = ucb;
            chosen_arm = a;
        }
        ucb_scores.push(ucb);
    }

    Ok((chosen_arm, ucb_scores))
}

/// Exact rank-1 Sherman-Morrison inverse update $(A + x x^T)^{-1} = A^{-1} - \frac{(A^{-1} x)(x^T A^{-1})}{1 + x^T A^{-1} x}$.
pub fn linucb_sherman_morrison_update(
    d: usize,
    a_inv: &mut [f64],
    b_vec: &mut [f64],
    x_chosen: &[f64],
    reward: f64,
) -> AxiomResult<()> {
    let dd = checked_mat_len(d, d)?;
    if d == 0 || a_inv.len() != dd || b_vec.len() != d || x_chosen.len() != d {
        return Err(inv_arg("linucb_sherman_morrison_update dimension mismatch"));
    }
    ensure_finite(a_inv, "sherman_morrison a_inv")?;
    ensure_finite(b_vec, "sherman_morrison b_vec")?;
    ensure_finite(x_chosen, "sherman_morrison x_chosen")?;
    if !reward.is_finite() {
        return Err(non_finite(0, "sherman_morrison reward"));
    }

    let (u, quad) = validate_linucb_spd_and_quad(d, a_inv, x_chosen, 0)?;
    let mut v = vec![0.0_f64; d];
    for i in 0..d {
        let mut s_col = 0.0_f64;
        for j in 0..d {
            s_col += x_chosen[j] * a_inv[j * d + i];
        }
        v[i] = s_col;
    }
    ensure_finite(&u, "sherman_morrison A_inv x")?;
    ensure_finite(&v, "sherman_morrison x^T A_inv")?;

    let denom = 1.0 + quad;
    if !denom.is_finite() || denom <= 1e-12 {
        return Err(inv_arg(
            "linucb_sherman_morrison_update singular rank-1 denominator",
        ));
    }

    let mut next_a = a_inv.to_vec();
    for i in 0..d {
        for j in 0..d {
            next_a[i * d + j] -= (u[i] * v[j]) / denom;
        }
    }
    for i in 0..d {
        for j in (i + 1)..d {
            let sym = 0.5 * next_a[i * d + j] + 0.5 * next_a[j * d + i];
            next_a[i * d + j] = sym;
            next_a[j * d + i] = sym;
        }
    }
    let mut next_b = b_vec.to_vec();
    for i in 0..d {
        next_b[i] += reward * x_chosen[i];
    }

    ensure_finite(&next_a, "sherman_morrison updated a_inv")?;
    ensure_finite(&next_b, "sherman_morrison updated b_vec")?;
    a_inv.copy_from_slice(&next_a);
    b_vec.copy_from_slice(&next_b);
    Ok(())
}

// ============================================================================
// 4. Huber M-Estimator via Iteratively Reweighted Least Squares (IRLS)
// ============================================================================

/// Robust Huber linear regression via IRLS solving $(X^T W X + \lambda_{\text{ridge}} I)\beta = X^T W y$.
pub fn huber_irls_linear_regression(
    n: usize,
    d: usize,
    x: &[f64],
    y: &[f64],
    delta: f64,
    max_iters: usize,
) -> AxiomResult<Vec<f64>> {
    if n == 0
        || d == 0
        || n < d
        || max_iters == 0
        || checked_mat_len(n, d)? != x.len()
        || y.len() != n
        || !delta.is_finite()
        || delta <= 0.0
    {
        return Err(inv_arg("huber_irls_linear_regression invalid inputs"));
    }
    let dd = checked_mat_len(d, d)?;
    ensure_finite(x, "huber_irls x")?;
    ensure_finite(y, "huber_irls y")?;

    let mut weights = vec![1.0_f64; n];
    let mut beta = vec![0.0_f64; d];
    let mut xtwx = vec![0.0_f64; dd];
    let mut xtwy = vec![0.0_f64; d];

    for iter in 0..max_iters {
        xtwx.fill(0.0);
        xtwy.fill(0.0);
        for i in 0..n {
            let wi = weights[i];
            let row = &x[i * d..(i + 1) * d];
            let wy = wi * y[i];
            for j in 0..d {
                xtwy[j] += row[j] * wy;
                let w_xj = wi * row[j];
                for k in j..d {
                    xtwx[j * d + k] += w_xj * row[k];
                }
            }
        }
        let mut diag_max = 0.0_f64;
        for j in 0..d {
            diag_max = diag_max.max(xtwx[j * d + j]);
        }
        let ridge = (1e-10_f64).max(1e-12 * diag_max);
        for j in 0..d {
            xtwx[j * d + j] += ridge;
            for k in (j + 1)..d {
                xtwx[k * d + j] = xtwx[j * d + k];
            }
        }
        ensure_finite(&xtwx, "huber_irls xtwx")?;
        ensure_finite(&xtwy, "huber_irls xtwy")?;

        let beta_new = cholesky_solve_f64(d, &xtwx, &xtwy)?;
        let step_diff: Vec<f64> = beta_new
            .iter()
            .zip(beta.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let converged = iter >= 1 && norm2_f64(&step_diff) <= 1e-10 * (1.0 + norm2_f64(&beta_new));
        beta = beta_new;
        if converged {
            break;
        }

        for i in 0..n {
            let row = &x[i * d..(i + 1) * d];
            let r_abs = (y[i] - dot_f64(row, &beta)).abs();
            if !r_abs.is_finite() {
                return Err(non_finite(i, "huber_irls residual overflow"));
            }
            weights[i] = if r_abs <= delta { 1.0 } else { delta / r_abs };
        }
    }

    ensure_finite(&beta, "huber_irls beta")?;
    Ok(beta)
}

// ============================================================================
// 5. Binary L2-Regularized Logistic Regression via Damped Newton-Raphson IRLS
// ============================================================================

/// Binary (`y01` in `{0.0, 1.0}`) L2-regularized Newton-Raphson IRLS returning `(weights, final_mean_nll)`.
pub fn logistic_regression_newton(
    n: usize,
    d: usize,
    x: &[f64],
    y01: &[f64],
    l2_reg: f64,
    max_iters: usize,
) -> AxiomResult<(Vec<f64>, f64)> {
    if n == 0
        || d == 0
        || max_iters == 0
        || checked_mat_len(n, d)? != x.len()
        || y01.len() != n
        || !l2_reg.is_finite()
        || l2_reg < 0.0
    {
        return Err(inv_arg("logistic_regression_newton invalid inputs"));
    }
    let dd = checked_mat_len(d, d)?;
    ensure_finite(x, "logistic x")?;
    ensure_finite(y01, "logistic y01")?;
    if y01.iter().any(|&yi| yi != 0.0 && yi != 1.0) {
        return Err(inv_arg(
            "logistic_regression_newton requires binary targets in {0.0, 1.0}",
        ));
    }

    let eval_obj = |w_cand: &[f64]| -> AxiomResult<(f64, f64)> {
        let mut nll_sum = 0.0_f64;
        for i in 0..n {
            let z = dot_f64(&x[i * d..(i + 1) * d], w_cand);
            if !z.is_finite() {
                return Err(non_finite(i, "logistic logit overflow"));
            }
            nll_sum += stable_softplus(z) - y01[i] * z;
        }
        let wn = norm2_f64(w_cand);
        let reg_term = 0.5 * l2_reg * wn * wn;
        let total = nll_sum + reg_term;
        let mean_nll = nll_sum / (n as f64);
        if !total.is_finite() || !mean_nll.is_finite() {
            return Err(non_finite(0, "logistic objective overflow"));
        }
        Ok((total, mean_nll))
    };

    let mut w = vec![0.0_f64; d];
    let (mut cur_obj, mut cur_mean_nll) = eval_obj(&w)?;
    let mut hess = vec![0.0_f64; dd];
    let mut grad = vec![0.0_f64; d];
    let diag_floor = l2_reg.max(1e-12);

    for _ in 0..max_iters {
        hess.fill(0.0);
        for j in 0..d {
            grad[j] = l2_reg * w[j];
        }

        for i in 0..n {
            let row = &x[i * d..(i + 1) * d];
            let z = dot_f64(row, &w);
            let p = stable_sigmoid(z);
            let diff = p - y01[i];
            let wi = (p * (1.0 - p)).max(1e-12);
            for j in 0..d {
                grad[j] += row[j] * diff;
                let wxj = wi * row[j];
                for k in j..d {
                    hess[j * d + k] += wxj * row[k];
                }
            }
        }
        let mut diag_max = 0.0_f64;
        for j in 0..d {
            diag_max = diag_max.max(hess[j * d + j]);
        }
        let ridge = diag_floor.max(1e-12 * diag_max);
        for j in 0..d {
            hess[j * d + j] += ridge;
            for k in (j + 1)..d {
                hess[k * d + j] = hess[j * d + k];
            }
        }
        ensure_finite(&hess, "logistic hessian")?;
        ensure_finite(&grad, "logistic grad")?;

        if norm2_f64(&grad) <= 1e-10 {
            break;
        }

        let step_dir = cholesky_solve_f64(d, &hess, &grad)?;
        let dir_dot_g = dot_f64(&step_dir, &grad);

        let mut step_scale = 1.0_f64;
        let mut accepted = false;
        let mut cand = vec![0.0_f64; d];
        for _ in 0..25 {
            for j in 0..d {
                cand[j] = w[j] - step_scale * step_dir[j];
            }
            if let Ok((cand_obj, cand_nll)) = eval_obj(&cand) {
                if cand_obj <= cur_obj - 1e-4 * step_scale * dir_dot_g.max(0.0) {
                    let delta_norm = step_scale * norm2_f64(&step_dir);
                    w.copy_from_slice(&cand);
                    cur_obj = cand_obj;
                    cur_mean_nll = cand_nll;
                    accepted = true;
                    if delta_norm <= 1e-10 * (1.0 + norm2_f64(&w)) {
                        return Ok((w, cur_mean_nll));
                    }
                    break;
                }
            }
            step_scale *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    ensure_finite(&w, "logistic weights")?;
    Ok((w, cur_mean_nll))
}

// ============================================================================
// 6. RANSAC Robust 2D Line Fitting with Consensus OLS Refit
// ============================================================================

fn ols_fit_subset_2d(xs: &[f64], ys: &[f64], mask: &[bool]) -> Option<(f64, f64)> {
    let count = mask.iter().filter(|&&b| b).count();
    if count < 2 {
        return None;
    }
    let inv_c = 1.0 / (count as f64);
    let mut mx = 0.0_f64;
    let mut my = 0.0_f64;
    let mut max_abs_x = 0.0_f64;
    for i in 0..xs.len() {
        if mask[i] {
            mx += xs[i] * inv_c;
            my += ys[i] * inv_c;
            max_abs_x = max_abs_x.max(xs[i].abs());
        }
    }
    if !mx.is_finite() || !my.is_finite() {
        return None;
    }
    let mut max_dx = 0.0_f64;
    let mut max_dy = 0.0_f64;
    for i in 0..xs.len() {
        if mask[i] {
            let dx = xs[i] - mx;
            let dy = ys[i] - my;
            if !dx.is_finite() || !dy.is_finite() {
                return None;
            }
            max_dx = max_dx.max(dx.abs());
            max_dy = max_dy.max(dy.abs());
        }
    }
    if max_dx == 0.0 || max_dx <= 1e-12 * max_abs_x {
        return None;
    }
    if max_dy == 0.0 {
        return Some((0.0, my));
    }
    let mut sxx_norm = 0.0_f64;
    let mut sxy_norm = 0.0_f64;
    for i in 0..xs.len() {
        if mask[i] {
            let ux = (xs[i] - mx) / max_dx;
            let uy = (ys[i] - my) / max_dy;
            sxx_norm += ux * ux;
            sxy_norm += ux * uy;
        }
    }
    if !sxx_norm.is_finite() || sxx_norm <= 0.0 || !sxy_norm.is_finite() {
        return None;
    }
    let ratio_corr = sxy_norm / sxx_norm;
    let scale_ratio = max_dy / max_dx;
    let slope = if scale_ratio.is_finite() {
        ratio_corr * scale_ratio
    } else {
        (ratio_corr * max_dy) / max_dx
    };
    let intercept = my - slope * mx;
    if slope.is_finite() && intercept.is_finite() {
        Some((slope, intercept))
    } else {
        None
    }
}

/// RANSAC robust 2D line estimator returning `(slope, intercept, inlier_mask)`.
pub fn ransac_line_fit_2d(
    xs: &[f64],
    ys: &[f64],
    inlier_thresh: f64,
    trials: usize,
    seed: u64,
) -> AxiomResult<(f64, f64, Vec<bool>)> {
    let n = xs.len();
    if n < 2 || ys.len() != n || trials == 0 || !inlier_thresh.is_finite() || inlier_thresh <= 0.0 {
        return Err(inv_arg("ransac_line_fit_2d invalid inputs"));
    }
    ensure_finite(xs, "ransac xs")?;
    ensure_finite(ys, "ransac ys")?;

    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    for &xv in xs {
        if xv < x_min {
            x_min = xv;
        }
        if xv > x_max {
            x_max = xv;
        }
    }
    if x_max <= x_min || (x_max - x_min) <= 1e-12 * x_min.abs().max(x_max.abs()) {
        return Err(inv_arg("ransac_line_fit_2d degenerate vertical x values"));
    }

    let mut rng = PhiloxStream64::new(seed, 0x5241_4E53);
    let mut best_count = 0usize;
    let mut best_err_sum = f64::INFINITY;
    let mut best_mask = vec![false; n];
    let mut best_line = (0.0_f64, 0.0_f64);

    for _ in 0..trials {
        let i = rng.next_usize(n);
        let j_raw = rng.next_usize(n - 1);
        let j = if j_raw >= i { j_raw + 1 } else { j_raw };
        let dx = xs[j] - xs[i];
        if !dx.is_finite() || dx.abs() <= 1e-12 * xs[i].abs().max(xs[j].abs()) {
            continue;
        }
        let dy = ys[j] - ys[i];
        if !dy.is_finite() {
            continue;
        }
        let a = dy / dx;
        let b = ys[i] - a * xs[i];
        if !a.is_finite() || !b.is_finite() {
            continue;
        }

        let mut count = 0usize;
        let mut err_sum = 0.0_f64;
        let mut mask = vec![false; n];
        for k in 0..n {
            let res = (ys[k] - (a * xs[k] + b)).abs();
            if res.is_finite() && res <= inlier_thresh {
                mask[k] = true;
                count += 1;
                err_sum += res;
            }
        }
        if count > best_count || (count == best_count && err_sum < best_err_sum) {
            best_count = count;
            best_err_sum = err_sum;
            best_mask = mask;
            best_line = (a, b);
        }
    }

    // Fallback if random pairs hit duplicate x coordinates
    if best_count < 2 {
        let all_true = vec![true; n];
        let (a, b) = ols_fit_subset_2d(xs, ys, &all_true)
            .ok_or_else(|| inv_arg("ransac_line_fit_2d OLS fallback failed"))?;
        let mask: Vec<bool> = (0..n)
            .map(|k| {
                let res = (ys[k] - (a * xs[k] + b)).abs();
                res.is_finite() && res <= inlier_thresh
            })
            .collect();
        return Ok((a, b, mask));
    }

    let (mut slope, mut intercept) = ols_fit_subset_2d(xs, ys, &best_mask).unwrap_or(best_line);
    let recomputed_mask: Vec<bool> = (0..n)
        .map(|k| {
            let res = (ys[k] - (slope * xs[k] + intercept)).abs();
            res.is_finite() && res <= inlier_thresh
        })
        .collect();
    let recomputed_count = recomputed_mask.iter().filter(|&&b| b).count();
    if recomputed_count >= best_count {
        if let Some((s2, i2)) = ols_fit_subset_2d(xs, ys, &recomputed_mask) {
            slope = s2;
            intercept = i2;
            best_mask = recomputed_mask;
        }
    }

    if !slope.is_finite() || !intercept.is_finite() {
        return Err(non_finite(0, "ransac refitted line overflow"));
    }
    Ok((slope, intercept, best_mask))
}

// ============================================================================
// 7. Pinball Quantile Linear Regression & Conformalized Quantile Regression (CQR)
// ============================================================================

/// Fits 1D conditional quantile line $q_\tau(x) = a x + b$ minimizing pinball loss $\rho_\tau(u)$.
pub fn quantile_pinball_linear_fit(
    xs: &[f64],
    ys: &[f64],
    tau_quantile: f64,
    lr: f64,
    iters: usize,
) -> AxiomResult<(f64, f64)> {
    let n = xs.len();
    if n < 2
        || ys.len() != n
        || iters == 0
        || !tau_quantile.is_finite()
        || !(0.0..1.0).contains(&tau_quantile)
        || !lr.is_finite()
        || lr <= 0.0
    {
        return Err(inv_arg("quantile_pinball_linear_fit invalid inputs"));
    }
    ensure_finite(xs, "pinball xs")?;
    ensure_finite(ys, "pinball ys")?;

    let inv_n = 1.0 / (n as f64);
    let mx: f64 = xs.iter().map(|&v| v * inv_n).sum();
    let my: f64 = ys.iter().map(|&v| v * inv_n).sum();
    if !mx.is_finite() || !my.is_finite() {
        return Err(non_finite(0, "pinball mean overflow"));
    }

    let dx_vec: Vec<f64> = xs.iter().map(|&v| v - mx).collect();
    let dy_vec: Vec<f64> = ys.iter().map(|&v| v - my).collect();
    ensure_finite(&dx_vec, "pinball centered x")?;
    ensure_finite(&dy_vec, "pinball centered y")?;

    let sx = norm2_f64(&dx_vec) * inv_n.sqrt();
    let sy = norm2_f64(&dy_vec) * inv_n.sqrt();
    if !sx.is_finite() || !sy.is_finite() {
        return Err(non_finite(0, "pinball scale overflow"));
    }
    if sy == 0.0 {
        return Ok((0.0, my));
    }

    let has_x_spread = sx > 0.0 && sx > 1e-12 * mx.abs();
    let x_std: Vec<f64> = if has_x_spread {
        dx_vec.iter().map(|&d| d / sx).collect()
    } else {
        vec![0.0; n]
    };
    let y_std: Vec<f64> = dy_vec.iter().map(|&d| d / sy).collect();

    let exact_pinball = |a_s: f64, b_s: f64| -> f64 {
        let mut loss = 0.0_f64;
        for i in 0..n {
            let u = y_std[i] - (a_s * x_std[i] + b_s);
            let p = (tau_quantile * u).max((tau_quantile - 1.0) * u);
            loss += p * inv_n;
        }
        loss
    };

    let mut a_s = 0.0_f64;
    let mut b_s = 0.0_f64;
    let mut best_a = 0.0_f64;
    let mut best_b = 0.0_f64;
    let mut best_loss = exact_pinball(0.0, 0.0);
    let base_lr = lr.min(1.0);

    for t in 0..iters {
        let eps = 2e-3 / (1.0 + 0.05 * (t as f64));
        let step_lr = base_lr / (1.0 + 0.015 * (t as f64)).sqrt();
        let mut ga = 0.0_f64;
        let mut gb = 0.0_f64;
        for i in 0..n {
            let u = y_std[i] - (a_s * x_std[i] + b_s);
            let d_yhat = if u > eps {
                -tau_quantile
            } else if u < -eps {
                1.0 - tau_quantile
            } else {
                -tau_quantile + (eps - u) / (2.0 * eps)
            };
            ga += d_yhat * x_std[i] * inv_n;
            gb += d_yhat * inv_n;
        }
        if has_x_spread {
            a_s -= step_lr * ga;
        }
        b_s -= step_lr * gb;
        let cur_loss = exact_pinball(a_s, b_s);
        if cur_loss.is_finite() && cur_loss < best_loss {
            best_loss = cur_loss;
            best_a = a_s;
            best_b = b_s;
        }
    }

    let slope = if has_x_spread {
        let ratio = sy / sx;
        if ratio.is_finite() {
            best_a * ratio
        } else {
            (best_a * sy) / sx
        }
    } else {
        0.0
    };
    let intercept = my + best_b * sy - slope * mx;
    if !slope.is_finite() || !intercept.is_finite() {
        return Err(non_finite(0, "quantile_pinball_linear_fit output overflow"));
    }
    Ok((slope, intercept))
}

/// Romano, Patterson & Candès (2019) Conformalized Quantile Regression (`CQR`).
pub fn conformalized_quantile_regression_cqr(
    cal_lo: &[f64],
    cal_hi: &[f64],
    cal_y: &[f64],
    test_lo: &[f64],
    test_hi: &[f64],
    alpha: f64,
) -> AxiomResult<(f64, Vec<(f64, f64)>)> {
    let n_cal = cal_y.len();
    let n_test = test_lo.len();
    if n_cal == 0
        || cal_lo.len() != n_cal
        || cal_hi.len() != n_cal
        || n_test == 0
        || test_hi.len() != n_test
        || !alpha.is_finite()
        || !(0.0..1.0).contains(&alpha)
    {
        return Err(inv_arg(
            "conformalized_quantile_regression_cqr invalid inputs",
        ));
    }
    ensure_finite(cal_lo, "cqr cal_lo")?;
    ensure_finite(cal_hi, "cqr cal_hi")?;
    ensure_finite(cal_y, "cqr cal_y")?;
    ensure_finite(test_lo, "cqr test_lo")?;
    ensure_finite(test_hi, "cqr test_hi")?;

    for i in 0..n_cal {
        if cal_lo[i] > cal_hi[i] {
            return Err(inv_arg(
                "conformalized_quantile_regression_cqr crossed calibration quantiles cal_lo > cal_hi",
            ));
        }
    }
    for j in 0..n_test {
        if test_lo[j] > test_hi[j] {
            return Err(inv_arg(
                "conformalized_quantile_regression_cqr crossed test quantiles test_lo > test_hi",
            ));
        }
    }

    let raw = ((n_cal + 1) as f64) * (1.0 - alpha);
    let rank_1based = if raw <= 1e-12 {
        0
    } else {
        (raw - 1e-12).ceil() as usize
    };
    if rank_1based == 0 || rank_1based > n_cal {
        return Err(inv_arg(
            "conformalized_quantile_regression_cqr requires 1 <= ceil((n + 1)(1 - alpha)) <= n",
        ));
    }

    let mut scores = Vec::with_capacity(n_cal);
    for i in 0..n_cal {
        let e = (cal_lo[i] - cal_y[i]).max(cal_y[i] - cal_hi[i]);
        if !e.is_finite() {
            return Err(non_finite(i, "cqr conformity score overflow"));
        }
        scores.push(e);
    }
    scores.sort_by(|a, b| a.total_cmp(b));
    let q_hat = scores[rank_1based - 1];

    let mut intervals = Vec::with_capacity(n_test);
    for j in 0..n_test {
        let mid = 0.5 * test_lo[j] + 0.5 * test_hi[j];
        let raw_lo = test_lo[j] - q_hat;
        let raw_hi = test_hi[j] + q_hat;
        if !mid.is_finite() || !raw_lo.is_finite() || !raw_hi.is_finite() {
            return Err(non_finite(j, "cqr calibrated interval overflow"));
        }
        let (lo, hi) = if raw_lo <= raw_hi {
            (raw_lo, raw_hi)
        } else {
            (mid, mid)
        };
        intervals.push((lo, hi));
    }
    Ok((q_hat, intervals))
}

// ============================================================================
// 8. Fisher Linear Discriminant Analysis (LDA) & 1D Gaussian KDE
// ============================================================================

/// Binary Fisher LDA returning unit projection vector `w` and midpoint threshold $0.5 w^T(\mu_0 + \mu_1)$.
pub fn fisher_lda_binary_fit(
    n0: usize,
    x0: &[f64],
    n1: usize,
    x1: &[f64],
    d: usize,
    reg: f64,
) -> AxiomResult<(Vec<f64>, f64)> {
    if n0 == 0
        || n1 == 0
        || d == 0
        || checked_mat_len(n0, d)? != x0.len()
        || checked_mat_len(n1, d)? != x1.len()
        || !reg.is_finite()
        || reg < 0.0
    {
        return Err(inv_arg("fisher_lda_binary_fit invalid inputs"));
    }
    let dd = checked_mat_len(d, d)?;
    ensure_finite(x0, "fisher_lda x0")?;
    ensure_finite(x1, "fisher_lda x1")?;

    let mut mu0 = vec![0.0_f64; d];
    let mut mu1 = vec![0.0_f64; d];
    let inv0 = 1.0 / (n0 as f64);
    let inv1 = 1.0 / (n1 as f64);
    for i in 0..n0 {
        for j in 0..d {
            mu0[j] += x0[i * d + j] * inv0;
        }
    }
    for i in 0..n1 {
        for j in 0..d {
            mu1[j] += x1[i * d + j] * inv1;
        }
    }
    ensure_finite(&mu0, "fisher_lda mu0")?;
    ensure_finite(&mu1, "fisher_lda mu1")?;

    let mut sw = vec![0.0_f64; dd];
    for i in 0..n0 {
        let row = &x0[i * d..(i + 1) * d];
        for r in 0..d {
            let dr = row[r] - mu0[r];
            for c in r..d {
                sw[r * d + c] += dr * (row[c] - mu0[c]);
            }
        }
    }
    for i in 0..n1 {
        let row = &x1[i * d..(i + 1) * d];
        for r in 0..d {
            let dr = row[r] - mu1[r];
            for c in r..d {
                sw[r * d + c] += dr * (row[c] - mu1[c]);
            }
        }
    }
    for r in 0..d {
        sw[r * d + r] += reg;
        for c in (r + 1)..d {
            sw[c * d + r] = sw[r * d + c];
        }
    }
    ensure_finite(&sw, "fisher_lda scatter")?;

    let diff_mu: Vec<f64> = (0..d).map(|j| mu1[j] - mu0[j]).collect();
    ensure_finite(&diff_mu, "fisher_lda diff_mu")?;
    let w_raw = cholesky_solve_f64(d, &sw, &diff_mu)?;
    let w_norm = norm2_f64(&w_raw);
    if !w_norm.is_finite() || w_norm <= 0.0 {
        return Err(inv_arg("fisher_lda_binary_fit identical class means"));
    }

    let w: Vec<f64> = w_raw.iter().map(|&v| v / w_norm).collect();
    let threshold = 0.5
        * (0..d)
            .map(|j| w[j] * (mu0[j] + mu1[j]))
            .sum::<f64>();
    ensure_finite(&w, "fisher_lda w")?;
    if !threshold.is_finite() {
        return Err(non_finite(0, "fisher_lda threshold overflow"));
    }
    Ok((w, threshold))
}

/// 1D Gaussian Kernel Density Estimator with optional Silverman rule-of-thumb bandwidth.
pub fn kde_gaussian_1d(
    samples: &[f64],
    grid: &[f64],
    bandwidth: Option<f64>,
) -> AxiomResult<(f64, Vec<f64>)> {
    let n = samples.len();
    if n == 0 || grid.is_empty() {
        return Err(inv_arg("kde_gaussian_1d empty samples or grid"));
    }
    ensure_finite(samples, "kde samples")?;
    ensure_finite(grid, "kde grid")?;

    let h = match bandwidth {
        Some(bw) => {
            if !bw.is_finite() || bw <= 0.0 {
                return Err(inv_arg("kde_gaussian_1d requires positive finite bandwidth"));
            }
            bw
        }
        None => {
            if n < 2 {
                return Err(inv_arg(
                    "kde_gaussian_1d Silverman bandwidth requires at least 2 samples",
                ));
            }
            let inv_n = 1.0 / (n as f64);
            let mean: f64 = samples.iter().map(|&x| x * inv_n).sum();
            let centered: Vec<f64> = samples.iter().map(|&x| x - mean).collect();
            ensure_finite(&centered, "kde centered")?;
            let std_hat = norm2_f64(&centered) / ((n - 1) as f64).sqrt();
            let bw = 1.06 * std_hat * (n as f64).powf(-0.2);
            if !bw.is_finite() || bw <= 0.0 {
                return Err(inv_arg(
                    "kde_gaussian_1d zero sample variance for Silverman bandwidth",
                ));
            }
            bw
        }
    };

    let inv_norm = 1.0 / ((n as f64) * h * TAU.sqrt());
    if !inv_norm.is_finite() || inv_norm <= 0.0 {
        return Err(inv_arg("kde_gaussian_1d degenerate normalization constant"));
    }

    let mut density = Vec::with_capacity(grid.len());
    for (idx, &g) in grid.iter().enumerate() {
        let mut acc = 0.0_f64;
        for &s in samples {
            let raw = g - s;
            let z = if raw.is_finite() {
                raw / h
            } else {
                (g / h) - (s / h)
            };
            acc += (-0.5 * z * z).exp();
        }
        let val = acc * inv_norm;
        if !val.is_finite() {
            return Err(non_finite(idx, "kde density overflow"));
        }
        density.push(val);
    }

    Ok((h, density))
}

// ============================================================================
// 9. Anomaly Detection: Isolation Forest & Local Outlier Factor (LOF)
// ============================================================================

#[derive(Debug, Clone)]
enum ITreeNode {
    Leaf { size: usize },
    Split {
        feat: usize,
        thresh: f64,
        use_strict_lt: bool,
        left: Box<ITreeNode>,
        right: Box<ITreeNode>,
    },
}

#[inline]
fn bst_avg_path_len(m: usize) -> f64 {
    if m <= 1 {
        return 0.0;
    }
    if m == 2 {
        return 1.0;
    }
    let k = m - 1;
    let harmonic = if k <= 512 {
        (1..=k).map(|i| 1.0 / (i as f64)).sum::<f64>()
    } else {
        let kf = k as f64;
        kf.ln() + 0.577_215_664_901_532_9 + 0.5 / kf
    };
    2.0 * harmonic - (2.0 * (k as f64)) / (m as f64)
}

fn build_itree(
    indices: &[usize],
    d: usize,
    data: &[f64],
    depth: usize,
    max_depth: usize,
    rng: &mut PhiloxStream64,
) -> ITreeNode {
    if indices.len() <= 1 || depth >= max_depth {
        return ITreeNode::Leaf {
            size: indices.len(),
        };
    }

    let mut eligible = Vec::new();
    for f in 0..d {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &idx in indices {
            let v = data[idx * d + f];
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        if hi > lo {
            eligible.push((f, lo, hi));
        }
    }
    if eligible.is_empty() {
        return ITreeNode::Leaf {
            size: indices.len(),
        };
    }

    let &(feat, lo, hi) = &eligible[rng.next_usize(eligible.len())];
    let u = rng.next_open01();
    let span = hi - lo;
    let mut thresh = if span.is_finite() {
        lo + u * span
    } else {
        (1.0 - u) * lo + u * hi
    };
    if !thresh.is_finite() {
        thresh = 0.5 * lo + 0.5 * hi;
    }

    let mut left_idx = Vec::new();
    let mut right_idx = Vec::new();
    let mut use_strict_lt = false;
    for &idx in indices {
        if data[idx * d + feat] <= thresh {
            left_idx.push(idx);
        } else {
            right_idx.push(idx);
        }
    }

    if left_idx.is_empty() || right_idx.is_empty() {
        left_idx.clear();
        right_idx.clear();
        thresh = hi;
        use_strict_lt = true;
        for &idx in indices {
            if data[idx * d + feat] < thresh {
                left_idx.push(idx);
            } else {
                right_idx.push(idx);
            }
        }
    }

    ITreeNode::Split {
        feat,
        thresh,
        use_strict_lt,
        left: Box::new(build_itree(&left_idx, d, data, depth + 1, max_depth, rng)),
        right: Box::new(build_itree(&right_idx, d, data, depth + 1, max_depth, rng)),
    }
}

fn eval_itree_depth(node: &ITreeNode, point: &[f64], depth: usize) -> f64 {
    match node {
        ITreeNode::Leaf { size } => (depth as f64) + bst_avg_path_len(*size),
        ITreeNode::Split {
            feat,
            thresh,
            use_strict_lt,
            left,
            right,
        } => {
            let v = point[*feat];
            let go_left = if *use_strict_lt {
                v < *thresh
            } else {
                v <= *thresh
            };
            if go_left {
                eval_itree_depth(left, point, depth + 1)
            } else {
                eval_itree_depth(right, point, depth + 1)
            }
        }
    }
}

/// Liu, Ting & Zhou (2008) Isolation Forest returning anomaly scores $s(x) = 2^{-E[h(x)] / c(\psi)} \in (0, 1]$.
pub fn isolation_forest_anomaly_scores(
    n: usize,
    d: usize,
    data: &[f64],
    n_trees: usize,
    max_depth: usize,
    seed: u64,
) -> AxiomResult<Vec<f64>> {
    if n < 2
        || d == 0
        || n_trees == 0
        || max_depth == 0
        || checked_mat_len(n, d)? != data.len()
    {
        return Err(inv_arg("isolation_forest_anomaly_scores invalid inputs"));
    }
    ensure_finite(data, "isolation_forest data")?;

    let psi = n.min(256);
    let c_norm = bst_avg_path_len(psi).max(1e-12);
    let mut rng = PhiloxStream64::new(seed, 0x4946_4F52);
    let mut pool: Vec<usize> = (0..n).collect();
    let mut trees = Vec::with_capacity(n_trees);

    for _ in 0..n_trees {
        let sub_indices: Vec<usize> = if n <= psi {
            (0..n).collect()
        } else {
            for i in 0..psi {
                let pick = i + rng.next_usize(n - i);
                pool.swap(i, pick);
            }
            pool[..psi].to_vec()
        };
        trees.push(build_itree(&sub_indices, d, data, 0, max_depth, &mut rng));
    }

    let inv_trees = 1.0 / (n_trees as f64);
    let mut scores = Vec::with_capacity(n);
    for i in 0..n {
        let pt = &data[i * d..(i + 1) * d];
        let mean_h: f64 = trees
            .iter()
            .map(|t| eval_itree_depth(t, pt, 0) * inv_trees)
            .sum();
        let s = (-mean_h / c_norm).exp2();
        if !s.is_finite() {
            return Err(non_finite(i, "isolation_forest score overflow"));
        }
        scores.push(s);
    }

    Ok(scores)
}

/// Breunig et al. (2000) Local Outlier Factor (`LOF`) density-ratio anomaly scores (`1 <= k_neighbors < n`).
pub fn local_outlier_factor_lof(
    n: usize,
    d: usize,
    data: &[f64],
    k_neighbors: usize,
) -> AxiomResult<Vec<f64>> {
    if n < 2
        || d == 0
        || k_neighbors == 0
        || k_neighbors >= n
        || checked_mat_len(n, d)? != data.len()
    {
        return Err(inv_arg("local_outlier_factor_lof invalid inputs"));
    }
    let nn = checked_mat_len(n, n)?;
    ensure_finite(data, "lof data")?;

    let mut dists = vec![0.0_f64; nn];
    for i in 0..n {
        let xi = &data[i * d..(i + 1) * d];
        for j in (i + 1)..n {
            let xj = &data[j * d..(j + 1) * d];
            let dij = dist_l2_f64(xi, xj)?;
            dists[i * n + j] = dij;
            dists[j * n + i] = dij;
        }
    }

    let mut k_dist = vec![0.0_f64; n];
    let mut neighborhoods: Vec<Vec<usize>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut row: Vec<(f64, usize)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| (dists[i * n + j], j))
            .collect();
        row.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let kd = row[k_neighbors - 1].0;
        k_dist[i] = kd;
        let nbrs: Vec<usize> = row
            .into_iter()
            .filter(|&(dist_ij, _)| dist_ij <= kd)
            .map(|(_, j)| j)
            .collect();
        neighborhoods.push(nbrs);
    }

    let mut avg_reach = vec![0.0_f64; n];
    for i in 0..n {
        let nbrs = &neighborhoods[i];
        let inv_k = 1.0 / (nbrs.len() as f64);
        let mut mean_r = 0.0_f64;
        for &o in nbrs {
            mean_r += k_dist[o].max(dists[i * n + o]) * inv_k;
        }
        if !mean_r.is_finite() {
            return Err(non_finite(i, "lof reachability distance overflow"));
        }
        avg_reach[i] = mean_r;
    }

    let mut lof = Vec::with_capacity(n);
    for i in 0..n {
        let nbrs = &neighborhoods[i];
        let ri = avg_reach[i];
        let inv_k = 1.0 / (nbrs.len() as f64);
        let mut score = 0.0_f64;
        for &o in nbrs {
            let ro = avg_reach[o];
            let ratio = if ri == 0.0 {
                if ro == 0.0 { 1.0 } else { 0.0 }
            } else {
                ri / ro.max(1e-15 * ri)
            };
            score += ratio * inv_k;
        }
        if !score.is_finite() {
            return Err(non_finite(i, "lof score overflow"));
        }
        lof.push(score);
    }

    Ok(lof)
}

// ============================================================================
// 10. Causal Inference: Pearl Discrete Backdoor ATE & Granger Causality F-Test
// ============================================================================

/// Pearl's Backdoor Adjustment Formula $\sum_z P(Z=z)\big(E[Y|T=1,Z=z]-E[Y|T=0,Z=z]\big)$ vs naive difference.
pub fn pearl_backdoor_ate_discrete(
    z_stratum: &[usize],
    treatment_t: &[u8],
    outcome_y: &[f64],
    n_strata: usize,
) -> AxiomResult<(f64, f64)> {
    let n = outcome_y.len();
    if n == 0 || n_strata == 0 || z_stratum.len() != n || treatment_t.len() != n {
        return Err(inv_arg("pearl_backdoor_ate_discrete invalid lengths"));
    }
    ensure_finite(outcome_y, "pearl outcome_y")?;
    if z_stratum.iter().any(|&z| z >= n_strata) {
        return Err(inv_arg("pearl_backdoor_ate_discrete stratum out of bounds"));
    }
    if treatment_t.iter().any(|&t| t > 1) {
        return Err(inv_arg(
            "pearl_backdoor_ate_discrete requires binary treatment in {0, 1}",
        ));
    }

    let mut cnt0 = vec![0usize; n_strata];
    let mut cnt1 = vec![0usize; n_strata];
    let mut sum0 = vec![0.0_f64; n_strata];
    let mut sum1 = vec![0.0_f64; n_strata];
    let mut tot0 = 0usize;
    let mut tot1 = 0usize;
    let mut gsum0 = 0.0_f64;
    let mut gsum1 = 0.0_f64;

    for i in 0..n {
        let z = z_stratum[i];
        let y = outcome_y[i];
        if treatment_t[i] == 1 {
            cnt1[z] += 1;
            sum1[z] += y;
            tot1 += 1;
            gsum1 += y;
        } else {
            cnt0[z] += 1;
            sum0[z] += y;
            tot0 += 1;
            gsum0 += y;
        }
    }

    if tot0 == 0 || tot1 == 0 {
        return Err(inv_arg(
            "pearl_backdoor_ate_discrete requires both treated and control units",
        ));
    }

    let mut ate_backdoor = 0.0_f64;
    for z in 0..n_strata {
        let nz = cnt0[z] + cnt1[z];
        if nz == 0 {
            continue;
        }
        if cnt0[z] == 0 || cnt1[z] == 0 {
            return Err(inv_arg(
                "pearl_backdoor_ate_discrete positivity violated in populated stratum",
            ));
        }
        let pz = (nz as f64) / (n as f64);
        let ey1 = sum1[z] / (cnt1[z] as f64);
        let ey0 = sum0[z] / (cnt0[z] as f64);
        ate_backdoor += pz * (ey1 - ey0);
    }

    let naive_diff = (gsum1 / (tot1 as f64)) - (gsum0 / (tot0 as f64));
    if !ate_backdoor.is_finite() || !naive_diff.is_finite() {
        return Err(non_finite(0, "pearl_backdoor_ate_discrete overflow"));
    }
    Ok((ate_backdoor, naive_diff))
}

/// Bivariate Granger causality F-test comparing restricted `AR(p)` vs unrestricted `VARX(p)`.
/// Returns `(rss_restricted, rss_unrestricted, f_stat)`.
pub fn granger_causality_f_stat(
    x_cause: &[f64],
    y_effect: &[f64],
    lag_p: usize,
) -> AxiomResult<(f64, f64, f64)> {
    let t_len = y_effect.len();
    let min_t = lag_p
        .checked_mul(3)
        .and_then(|v| v.checked_add(1))
        .and_then(|v| {
            lag_p
                .checked_mul(2)
                .and_then(|u| u.checked_add(2))
                .map(|u| v.max(u))
        })
        .ok_or_else(|| inv_arg("granger_causality_f_stat lag overflow"))?;
    if lag_p == 0 || x_cause.len() != t_len || t_len <= min_t {
        return Err(inv_arg(
            "granger_causality_f_stat requires lag_p >= 1 and T > max(2*p + 2, 3*p + 1)",
        ));
    }
    ensure_finite(x_cause, "granger x_cause")?;
    ensure_finite(y_effect, "granger y_effect")?;

    let n_eff = t_len - lag_p;
    let cols_r = lag_p + 1;
    let cols_u = 2 * lag_p + 1;
    let mut mat_r = Vec::with_capacity(checked_mat_len(n_eff, cols_r)?);
    let mut mat_u = Vec::with_capacity(checked_mat_len(n_eff, cols_u)?);
    let mut target = Vec::with_capacity(n_eff);

    for t in lag_p..t_len {
        target.push(y_effect[t]);
        mat_r.push(1.0);
        mat_u.push(1.0);
        for k in 1..=lag_p {
            let y_lag = y_effect[t - k];
            mat_r.push(y_lag);
            mat_u.push(y_lag);
        }
        for k in 1..=lag_p {
            mat_u.push(x_cause[t - k]);
        }
    }

    let inv_neff = 1.0 / (n_eff as f64);
    let mean_y: f64 = target.iter().map(|&v| v * inv_neff).sum();
    if !mean_y.is_finite() {
        return Err(non_finite(0, "granger target mean overflow"));
    }
    let mut centered_y = Vec::with_capacity(n_eff);
    for (idx, &v) in target.iter().enumerate() {
        let cy = v - mean_y;
        if !cy.is_finite() {
            return Err(non_finite(idx, "granger centered target overflow"));
        }
        centered_y.push(cy);
    }
    let tss_norm = norm2_f64(&centered_y);
    if !tss_norm.is_finite() {
        return Err(non_finite(0, "granger TSS norm overflow"));
    }

    let beta_r = qr_least_squares_f64(n_eff, cols_r, &mat_r, &target)?;
    let beta_u = qr_least_squares_f64(n_eff, cols_u, &mat_u, &target)?;

    let mut res_r = Vec::with_capacity(n_eff);
    let mut res_u = Vec::with_capacity(n_eff);
    for i in 0..n_eff {
        let pred_r = dot_f64(&mat_r[i * cols_r..(i + 1) * cols_r], &beta_r);
        let pred_u = dot_f64(&mat_u[i * cols_u..(i + 1) * cols_u], &beta_u);
        let er = target[i] - pred_r;
        let eu = target[i] - pred_u;
        if !er.is_finite() || !eu.is_finite() {
            return Err(non_finite(i, "granger residual overflow"));
        }
        res_r.push(er);
        res_u.push(eu);
    }
    let res_r_norm = norm2_f64(&res_r);
    let res_u_norm = norm2_f64(&res_u);
    if !res_r_norm.is_finite() || !res_u_norm.is_finite() {
        return Err(non_finite(0, "granger residual norm overflow"));
    }
    if tss_norm == 0.0 || res_u_norm <= 1e-11 * tss_norm {
        return Err(inv_arg(
            "granger_causality_f_stat degenerate zero unrestricted residual variance",
        ));
    }

    let rss_r = res_r_norm * res_r_norm;
    let rss_u = res_u_norm * res_u_norm;
    if !rss_r.is_finite() || !rss_u.is_finite() {
        return Err(non_finite(0, "granger RSS overflow"));
    }

    let df2 = (n_eff - cols_u) as f64;
    let ratio = res_r_norm / res_u_norm;
    let rel_improve = ((ratio - 1.0) * (ratio + 1.0)).max(0.0);
    let f_stat = rel_improve * (df2 / (lag_p as f64));
    if !f_stat.is_finite() {
        return Err(non_finite(0, "granger f_stat overflow"));
    }
    Ok((rss_r, rss_u, f_stat))
}

// ============================================================================
// 11. Kaplan-Meier Survival Estimator & 2D Spherical Ordinary Kriging
// ============================================================================

/// Non-parametric Kaplan-Meier product-limit survival curve $\hat{S}(t) = \prod_{t_i \le t}(1 - d_i / n_i)$
/// evaluated at distinct sorted event times.
pub fn kaplan_meier_survival(
    times: &[f64],
    event_observed: &[bool],
) -> AxiomResult<Vec<(f64, f64)>> {
    let n = times.len();
    if n == 0 || event_observed.len() != n {
        return Err(inv_arg("kaplan_meier_survival invalid lengths"));
    }
    ensure_finite(times, "kaplan_meier times")?;
    if times.iter().any(|&t| t < 0.0) {
        return Err(inv_arg(
            "kaplan_meier_survival requires non-negative times >= 0.0",
        ));
    }

    let mut obs: Vec<(f64, bool)> = times
        .iter()
        .copied()
        .zip(event_observed.iter().copied())
        .collect();
    obs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut curve = Vec::new();
    let mut n_at_risk = n;
    let mut s_hat = 1.0_f64;
    let mut idx = 0usize;

    while idx < n {
        let t_cur = obs[idx].0;
        let mut d_events = 0usize;
        let mut c_censored = 0usize;
        while idx < n && obs[idx].0 == t_cur {
            if obs[idx].1 {
                d_events += 1;
            } else {
                c_censored += 1;
            }
            idx += 1;
        }
        if d_events > 0 {
            s_hat *= 1.0 - (d_events as f64) / (n_at_risk as f64);
            curve.push((t_cur, s_hat.clamp(0.0, 1.0)));
        }
        n_at_risk -= d_events + c_censored;
    }

    Ok(curve)
}

/// Isotropic spherical variogram parameters for [`ordinary_kriging_spherical_2d`].
#[derive(Debug, Clone, Copy)]
pub struct SphericalVariogram {
    pub nugget: f64,
    pub sill: f64,
    pub range: f64,
}

#[inline]
fn spherical_covariance_norm(h: f64, vario: SphericalVariogram) -> f64 {
    if h == 0.0 {
        return 1.0;
    }
    if h >= vario.range {
        return 0.0;
    }
    let hr = h / vario.range;
    let structural_ratio = (1.0 - vario.nugget / vario.sill).clamp(0.0, 1.0);
    structural_ratio * (1.0 - 1.5 * hr + 0.5 * hr * hr * hr)
}

/// 2D Ordinary Kriging with isotropic Spherical Variogram solving the $(N+1)\times(N+1)$ unbiasedness system.
/// Returns `(kriging_pred, kriging_variance)`.
pub fn ordinary_kriging_spherical_2d(
    sites: &[(f64, f64)],
    values: &[f64],
    vario: SphericalVariogram,
    query: (f64, f64),
) -> AxiomResult<(f64, f64)> {
    let n = sites.len();
    if n == 0 || values.len() != n {
        return Err(inv_arg("ordinary_kriging_spherical_2d invalid lengths"));
    }
    ensure_finite(values, "kriging values")?;
    for (idx, &(sx, sy)) in sites.iter().enumerate() {
        if !sx.is_finite() || !sy.is_finite() {
            return Err(non_finite(idx, "kriging site coordinate"));
        }
    }
    if !query.0.is_finite() || !query.1.is_finite() {
        return Err(non_finite(0, "kriging query coordinate"));
    }
    if !vario.nugget.is_finite()
        || vario.nugget < 0.0
        || !vario.sill.is_finite()
        || vario.sill <= vario.nugget
        || !vario.range.is_finite()
        || vario.range <= 0.0
    {
        return Err(inv_arg(
            "ordinary_kriging_spherical_2d requires 0 <= nugget < sill and range > 0",
        ));
    }

    let m = n
        .checked_add(1)
        .ok_or_else(|| inv_arg("kriging system dimension overflow"))?;
    let mm = checked_mat_len(m, m)?;
    let mut sys = vec![0.0_f64; mm];
    let mut rhs = vec![0.0_f64; m];

    for i in 0..n {
        sys[i * m + i] = 1.0;
        sys[i * m + n] = 1.0;
        sys[n * m + i] = 1.0;
        for j in (i + 1)..n {
            let h = dist_l2_f64(&[sites[i].0, sites[i].1], &[sites[j].0, sites[j].1])?;
            if h == 0.0 {
                return Err(inv_arg(
                    "ordinary_kriging_spherical_2d duplicate site coordinates",
                ));
            }
            let cov_norm = spherical_covariance_norm(h, vario);
            sys[i * m + j] = cov_norm;
            sys[j * m + i] = cov_norm;
        }
        let h_q = dist_l2_f64(&[sites[i].0, sites[i].1], &[query.0, query.1])?;
        rhs[i] = spherical_covariance_norm(h_q, vario);
    }
    sys[n * m + n] = 0.0;
    rhs[n] = 1.0;

    let (sol, _) = lu_solve_f64(m, &sys, &rhs)?;
    let weights = &sol[..n];
    let lagrange_norm = sol[n];

    let pred = dot_f64(weights, values);
    let cov_dot_norm = dot_f64(weights, &rhs[..n]);
    let variance = (vario.sill * (1.0 - cov_dot_norm - lagrange_norm)).max(0.0);
    if !pred.is_finite() || !variance.is_finite() {
        return Err(non_finite(0, "kriging output overflow"));
    }
    Ok((pred, variance))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpr_uncertainty_collapses_at_training_points_and_grows_away() {
        let x_train = vec![-2.0_f64, -1.0, 0.0, 1.0, 2.0];
        let y_train: Vec<f64> = x_train.iter().map(|&x| (1.3 * x).sin()).collect();
        let x_test = vec![-1.0, 0.0, 1.0, 0.5, 6.0];
        let cfg = GprRbfConfig {
            length_scale: 0.9,
            signal_var: 1.0,
            noise_var: 1e-10,
        };
        let out =
            gaussian_process_rbf_predict(5, 1, &x_train, &y_train, 5, &x_test, cfg).unwrap();
        for (idx, &xt) in [-1.0_f64, 0.0, 1.0].iter().enumerate() {
            assert!((out.mean[idx] - (1.3 * xt).sin()).abs() < 1e-6);
            assert!(out.variance[idx] < 1e-8, "var={}", out.variance[idx]);
        }
        assert!(out.variance[3] > 1e-4);
        assert!(out.variance[4] > 0.95);
        assert!(out.log_marginal_likelihood.is_finite());
    }

    #[test]
    fn ucb1_and_thompson_bandits_achieve_sublinear_regret_and_high_best_share() {
        let means = [0.2, 0.45, 0.95, 0.3];
        let ucb = ucb1_bandit_simulate(&means, 2000, 0.8, 42).unwrap();
        assert_eq!(ucb.pull_counts.iter().sum::<usize>(), 2000);
        assert!(ucb.best_arm_share > 0.80, "share={}", ucb.best_arm_share);
        assert!(ucb.cumulative_regret < 250.0, "reg={}", ucb.cumulative_regret);

        let probs = [0.15, 0.85, 0.35, 0.25];
        let ts = thompson_bernoulli_bandit_simulate(&probs, 2000, 77).unwrap();
        assert_eq!(ts.pull_counts.iter().sum::<usize>(), 2000);
        assert!(ts.best_arm_share > 0.85, "share={}", ts.best_arm_share);
        assert!(ts.cumulative_regret < 160.0, "reg={}", ts.cumulative_regret);
    }

    #[test]
    fn linucb_sherman_morrison_matches_exact_cholesky_inverse() {
        let d = 3;
        let mut a = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut a_inv = a.clone();
        let mut b = vec![0.0; d];
        let updates = [
            ([0.7, -0.4, 1.1], 1.5),
            ([-0.3, 0.9, 0.2], -0.4),
            ([1.2, 0.5, -0.8], 2.1),
            ([0.1, -1.3, 0.6], 0.8),
        ];
        for (x, r) in updates {
            for i in 0..d {
                for j in 0..d {
                    a[i * d + j] += x[i] * x[j];
                }
            }
            linucb_sherman_morrison_update(d, &mut a_inv, &mut b, &x, r).unwrap();
        }
        // Check A * A_inv == I
        for i in 0..d {
            for j in 0..d {
                let mut s = 0.0;
                for k in 0..d {
                    s += a[i * d + k] * a_inv[k * d + j];
                }
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((s - target).abs() < 1e-12, "s={s}, target={target}");
            }
        }
        let contexts = vec![1.0, 0.0, 0.0, 0.7, -0.4, 1.1];
        let (arm, scores) =
            linucb_select_arm(d, &[a_inv.clone(), a_inv], &[vec![0.0; d], b], &contexts, 0.5)
                .unwrap();
        assert_eq!(arm, 1);
        assert_eq!(scores.len(), 2);
    }

    #[test]
    fn huber_irls_ransac_and_logistic_newton_resist_outliers_and_converge() {
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut xs = Vec::new();
        for i in 0..30 {
            let xv = (i as f64) * 0.2 - 3.0;
            x.push(1.0);
            x.push(xv);
            xs.push(xv);
            let mut yv = 1.5 + 2.5 * xv;
            if i == 5 || i == 19 || i == 27 {
                yv += if i % 2 == 0 { -80.0 } else { 95.0 };
            }
            y.push(yv);
        }
        let beta = huber_irls_linear_regression(30, 2, &x, &y, 0.5, 60).unwrap();
        assert!((beta[0] - 1.5).abs() < 0.15, "b0={}", beta[0]);
        assert!((beta[1] - 2.5).abs() < 0.10, "b1={}", beta[1]);

        let (slope, intercept, mask) = ransac_line_fit_2d(&xs, &y, 0.2, 200, 123).unwrap();
        assert!((slope - 2.5).abs() < 1e-9);
        assert!((intercept - 1.5).abs() < 1e-9);
        assert_eq!(mask.iter().filter(|&&m| m).count(), 27);
        assert!(!mask[5] && !mask[19] && !mask[27]);

        // Logistic Newton
        let mut lx = Vec::new();
        let mut ly = Vec::new();
        for i in 0..40 {
            let v = (i as f64) * 0.2 - 4.0;
            lx.push(1.0);
            lx.push(v);
            ly.push(if v > 0.3 { 1.0 } else { 0.0 });
        }
        let (w, nll) = logistic_regression_newton(40, 2, &lx, &ly, 0.1, 40).unwrap();
        assert!(w[1] > 2.0, "w1={}", w[1]);
        assert!(nll < 0.18, "nll={nll}");
    }

    #[test]
    fn pinball_and_cqr_achieve_target_finite_sample_coverage() {
        let mut rng = PhiloxStream64::new(99, 1);
        let n_train = 200;
        let mut x_tr = Vec::with_capacity(n_train);
        let mut y_tr = Vec::with_capacity(n_train);
        for _ in 0..n_train {
            let x = rng.next_open01() * 4.0 - 2.0;
            let y = 2.0 * x - 1.0 + 0.8 * rng.next_normal();
            x_tr.push(x);
            y_tr.push(y);
        }
        let (a_lo, b_lo) = quantile_pinball_linear_fit(&x_tr, &y_tr, 0.1, 0.2, 800).unwrap();
        let (a_hi, b_hi) = quantile_pinball_linear_fit(&x_tr, &y_tr, 0.9, 0.2, 800).unwrap();
        assert!(b_hi > b_lo + 1.0, "b_lo={b_lo}, b_hi={b_hi}");
        assert!((a_lo - 2.0).abs() < 0.35 && (a_hi - 2.0).abs() < 0.35);

        let n_cal = 199;
        let mut cal_lo = Vec::with_capacity(n_cal);
        let mut cal_hi = Vec::with_capacity(n_cal);
        let mut cal_y = Vec::with_capacity(n_cal);
        for _ in 0..n_cal {
            let x = rng.next_open01() * 4.0 - 2.0;
            let y = 2.0 * x - 1.0 + 0.8 * rng.next_normal();
            cal_lo.push(a_lo * x + b_lo);
            cal_hi.push(a_hi * x + b_hi);
            cal_y.push(y);
        }

        let n_test = 400;
        let mut test_lo = Vec::with_capacity(n_test);
        let mut test_hi = Vec::with_capacity(n_test);
        let mut test_y = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let x = rng.next_open01() * 4.0 - 2.0;
            let y = 2.0 * x - 1.0 + 0.8 * rng.next_normal();
            test_lo.push(a_lo * x + b_lo);
            test_hi.push(a_hi * x + b_hi);
            test_y.push(y);
        }

        let (q_hat, intervals) =
            conformalized_quantile_regression_cqr(&cal_lo, &cal_hi, &cal_y, &test_lo, &test_hi, 0.1)
                .unwrap();
        assert!(q_hat.is_finite());
        let covered = intervals
            .iter()
            .zip(test_y.iter())
            .filter(|(&intv, &y)| y >= intv.0 && y <= intv.1)
            .count();
        let cov_rate = (covered as f64) / (n_test as f64);
        assert!(cov_rate >= 0.85, "cov_rate={cov_rate}");
    }

    #[test]
    fn fisher_lda_separates_gaussians_and_kde_integrates_to_one() {
        let mut rng = PhiloxStream64::new(314, 2);
        let mut x0 = Vec::new();
        let mut x1 = Vec::new();
        for _ in 0..40 {
            x0.push(-2.0 + 0.3 * rng.next_normal());
            x0.push(-1.0 + 0.3 * rng.next_normal());
            x1.push(2.0 + 0.3 * rng.next_normal());
            x1.push(1.5 + 0.3 * rng.next_normal());
        }
        let (w, thresh) = fisher_lda_binary_fit(40, &x0, 40, &x1, 2, 1e-4).unwrap();
        assert!((norm2_f64(&w) - 1.0).abs() < 1e-12);
        for i in 0..40 {
            assert!(dot_f64(&x0[i * 2..(i + 1) * 2], &w) < thresh);
            assert!(dot_f64(&x1[i * 2..(i + 1) * 2], &w) > thresh);
        }

        let samples: Vec<f64> = (0..120).map(|_| rng.next_normal()).collect();
        let m = 401;
        let dx = 12.0 / ((m - 1) as f64);
        let grid: Vec<f64> = (0..m).map(|i| -6.0 + (i as f64) * dx).collect();
        let (h, dens) = kde_gaussian_1d(&samples, &grid, None).unwrap();
        assert!(h > 0.1 && h < 1.0);
        let integral: f64 = dens
            .windows(2)
            .map(|w2| 0.5 * (w2[0] + w2[1]) * dx)
            .sum();
        assert!((integral - 1.0).abs() < 1e-3, "integral={integral}");
    }

    #[test]
    fn isolation_forest_and_lof_rank_outliers_strictly_above_cluster_core() {
        let mut rng = PhiloxStream64::new(2027, 3);
        let mut data = Vec::new();
        for _ in 0..60 {
            data.push(0.15 * rng.next_normal());
            data.push(0.15 * rng.next_normal());
        }
        // Two distant outliers at indices 60 and 61
        data.extend_from_slice(&[9.5, -9.0, -10.0, 8.5]);
        let n = 62;

        let if_scores = isolation_forest_anomaly_scores(n, 2, &data, 128, 10, 55).unwrap();
        let core_mean: f64 = if_scores[..60].iter().sum::<f64>() / 60.0;
        assert!(core_mean < 0.55, "core_mean={core_mean}");
        assert!(if_scores[60] > 0.65 && if_scores[61] > 0.65);

        let lof_scores = local_outlier_factor_lof(n, 2, &data, 8).unwrap();
        let max_core = lof_scores[..60].iter().copied().fold(0.0_f64, f64::max);
        assert!(lof_scores[60] > 5.0 * max_core);
        assert!(lof_scores[61] > 5.0 * max_core);
    }

    #[test]
    fn pearl_backdoor_reverses_simpsons_paradox_and_granger_detects_lagged_driver() {
        // Classic Simpson's paradox: Z=0 (mild cases, mostly T=0, high Y), Z=1 (severe cases, mostly T=1, low Y)
        // Within BOTH Z=0 and Z=1, T=1 improves Y by +0.20, yet unadjusted naive difference is negative!
        let mut z = Vec::new();
        let mut t = Vec::new();
        let mut y = Vec::new();
        // Z=0: 80 control with Y=0.70, 20 treated with Y=0.90
        for _ in 0..80 {
            z.push(0);
            t.push(0);
            y.push(0.70);
        }
        for _ in 0..20 {
            z.push(0);
            t.push(1);
            y.push(0.90);
        }
        // Z=1: 20 control with Y=0.10, 80 treated with Y=0.30
        for _ in 0..20 {
            z.push(1);
            t.push(0);
            y.push(0.10);
        }
        for _ in 0..80 {
            z.push(1);
            t.push(1);
            y.push(0.30);
        }

        let (ate_backdoor, naive_diff) = pearl_backdoor_ate_discrete(&z, &t, &y, 2).unwrap();
        assert!((ate_backdoor - 0.20).abs() < 1e-12, "ate={ate_backdoor}");
        assert!(naive_diff < -0.10, "naive={naive_diff}");

        // Granger causality: X -> Y at lag 1, but Y -/-> X
        let mut rng = PhiloxStream64::new(88, 9);
        let t_len = 160;
        let mut x = vec![0.0; t_len];
        let mut y_ts = vec![0.0; t_len];
        let mut z_indep = vec![0.0; t_len];
        for i in 1..t_len {
            x[i] = 0.5 * x[i - 1] + rng.next_normal();
            y_ts[i] = 0.3 * y_ts[i - 1] + 0.75 * x[i - 1] + 0.4 * rng.next_normal();
            z_indep[i] = 0.4 * z_indep[i - 1] + rng.next_normal();
        }
        let (rss_r, rss_u, f_true) = granger_causality_f_stat(&x, &y_ts, 2).unwrap();
        let (_, _, f_null) = granger_causality_f_stat(&z_indep, &y_ts, 2).unwrap();
        assert!(rss_u < rss_r);
        assert!(f_true > 50.0, "f_true={f_true}");
        assert!(f_null < 6.0, "f_null={f_null}");
    }

    #[test]
    fn kaplan_meier_and_ordinary_kriging_are_exact() {
        let times = [1.0, 2.0, 3.0, 4.0];
        let events = [true, false, true, true];
        let km = kaplan_meier_survival(&times, &events).unwrap();
        assert_eq!(km.len(), 3);
        assert!((km[0].0 - 1.0).abs() < 1e-12 && (km[0].1 - 0.75).abs() < 1e-12);
        assert!((km[1].0 - 3.0).abs() < 1e-12 && (km[1].1 - 0.375).abs() < 1e-12);
        assert!((km[2].0 - 4.0).abs() < 1e-12 && km[2].1.abs() < 1e-12);

        let sites = [(0.0, 0.0), (2.0, 0.0), (0.0, 2.0), (2.0, 2.0)];
        let vals = [10.0, 20.0, 30.0, 40.0];
        let vario = SphericalVariogram {
            nugget: 0.0,
            sill: 1.5,
            range: 4.0,
        };
        for (&site, &v) in sites.iter().zip(vals.iter()) {
            let (pred, var) = ordinary_kriging_spherical_2d(&sites, &vals, vario, site).unwrap();
            assert!((pred - v).abs() < 1e-11, "pred={pred}, v={v}");
            assert!(var < 1e-12, "var={var}");
        }
        let (center_pred, center_var) =
            ordinary_kriging_spherical_2d(&sites, &vals, vario, (1.0, 1.0)).unwrap();
        assert!((center_pred - 25.0).abs() < 1e-11);
        assert!(center_var > 0.05);
    }

    #[test]
    fn probabilistic_causal_adversarial_nan_and_overflow_guards() {
        let cfg = GprRbfConfig {
            length_scale: 1.0,
            signal_var: 1.0,
            noise_var: 1e-3,
        };
        assert!(gaussian_process_rbf_predict(1, 1, &[f64::NAN], &[1.0], 1, &[0.0], cfg).is_err());
        assert!(
            gaussian_process_rbf_predict(usize::MAX, 4, &[1.0], &[1.0], 1, &[0.0], cfg).is_err()
        );
        assert!(ucb1_bandit_simulate(&[1.0, f64::INFINITY], 10, 1.0, 1).is_err());
        assert!(thompson_bernoulli_bandit_simulate(&[0.5, 1.2], 10, 1).is_err());
        assert!(logistic_regression_newton(2, 1, &[1.0, 2.0], &[0.0, 0.5], 0.1, 10).is_err());
        assert!(kaplan_meier_survival(&[-0.1, 1.0], &[true, true]).is_err());
        assert!(granger_causality_f_stat(&[1.0; 7], &[2.0; 7], 2).is_err());
        assert!(local_outlier_factor_lof(3, 1, &[0.0, 1.0, 2.0], 3).is_err());
    }

    #[test]
    fn adversarial_v9_ransac_kriging_lof_cqr_linucb_bandits_granger_and_pinball() {
        // [II-C01a] RANSAC resists 1e308 gross y outlier without pre-trial full-dataset OLS overflow
        let xs_out: Vec<f64> = (0..20).map(|i| (i as f64) * 0.5).collect();
        let mut ys_out: Vec<f64> = xs_out.iter().map(|&x| 2.5 * x + 1.5).collect();
        ys_out[5] = 1e308;
        let (sl_out, ic_out, mask_out) =
            ransac_line_fit_2d(&xs_out, &ys_out, 0.05, 150, 42).unwrap();
        assert!((sl_out - 2.5).abs() < 1e-9);
        assert!((ic_out - 1.5).abs() < 1e-9);
        assert!(!mask_out[5] && mask_out.iter().filter(|&&b| b).count() == 19);

        // [II-C01b] RANSAC fits 1e-13 micro-scale line with outlier
        let xs_micro: Vec<f64> = (0..12).map(|i| (i as f64) * 1e-13).collect();
        let mut ys_micro: Vec<f64> = xs_micro.iter().map(|&x| 2.5 * x + 1e-13).collect();
        ys_micro[3] = 1e-9;
        let (sl_m, ic_m, mask_m) =
            ransac_line_fit_2d(&xs_micro, &ys_micro, 1e-15, 150, 77).unwrap();
        assert!((sl_m - 2.5).abs() < 1e-8, "sl_m={sl_m}");
        assert!((ic_m - 1e-13).abs() < 1e-21, "ic_m={ic_m}");
        assert!(!mask_m[3] && mask_m.iter().filter(|&&b| b).count() == 11);

        // [II-C02] Ordinary Kriging rejects duplicate sites and solves both sill=2e7 and sill=1e-15
        let dup_sites = [(0.0, 0.0), (0.0, 0.0), (1.0, 1.0)];
        let vario_unit = SphericalVariogram {
            nugget: 0.0,
            sill: 1.0,
            range: 4.0,
        };
        assert!(ordinary_kriging_spherical_2d(&dup_sites, &[1.0, 2.0, 3.0], vario_unit, (0.5, 0.5)).is_err());

        let sites = [(0.0, 0.0), (2.0, 0.0), (0.0, 2.0), (2.0, 2.0)];
        let vals = [10.0, 20.0, 30.0, 40.0];
        let (p_hi, v_hi) = ordinary_kriging_spherical_2d(
            &sites,
            &vals,
            SphericalVariogram {
                nugget: 0.0,
                sill: 2e7,
                range: 4.0,
            },
            (1.0, 1.0),
        )
        .unwrap();
        let (p_lo, v_lo) = ordinary_kriging_spherical_2d(
            &sites,
            &vals,
            SphericalVariogram {
                nugget: 0.0,
                sill: 1e-15,
                range: 4.0,
            },
            (1.0, 1.0),
        )
        .unwrap();
        assert!((p_hi - 25.0).abs() < 1e-10 && (p_lo - 25.0).abs() < 1e-10);
        assert!(v_hi > 1e6 && v_lo > 1e-17 && ((v_hi / 2e7) - (v_lo / 1e-15)).abs() < 1e-11);

        // [II-H05] LOF is 100% scale-invariant across 1e-18 to 1e20
        let base_pts = vec![
            0.0, 0.0, 0.1, 0.0, 0.0, 0.1, -0.1, 0.0, 0.0, -0.1, 5.0, 5.0,
        ];
        let lof_u = local_outlier_factor_lof(6, 2, &base_pts, 3).unwrap();
        let pts_micro: Vec<f64> = base_pts.iter().map(|&v| v * 1e-18).collect();
        let pts_macro: Vec<f64> = base_pts.iter().map(|&v| v * 1e20).collect();
        let lof_micro = local_outlier_factor_lof(6, 2, &pts_micro, 3).unwrap();
        let lof_macro = local_outlier_factor_lof(6, 2, &pts_macro, 3).unwrap();
        for i in 0..6 {
            assert!((lof_u[i] - lof_micro[i]).abs() < 1e-10);
            assert!((lof_u[i] - lof_macro[i]).abs() < 1e-10);
        }
        assert!(lof_micro[5] > 10.0);

        // [II-H07] Huber IRLS & Logistic Newton with 1e9-scale collinear features
        let x_col = vec![
            1.0, 1e9, 1e9, 1.0, 2e9, 2e9, 1.0, 3e9, 3e9, 1.0, 4e9, 4e9,
        ];
        let y_col = vec![2.0, 4.0, 6.0, 8.0];
        let beta_col = huber_irls_linear_regression(4, 3, &x_col, &y_col, 1.0, 20).unwrap();
        assert!(beta_col.iter().all(|v| v.is_finite()));
        let (w_log, nll_log) =
            logistic_regression_newton(4, 3, &x_col, &[0.0, 0.0, 1.0, 1.0], 0.0, 20).unwrap();
        assert!(nll_log.is_finite() && w_log.iter().all(|v| v.is_finite()));

        // [II-H09] CQR rejects crossed base quantiles and clamps negative-q_hat shrinkage at midpoint
        assert!(
            conformalized_quantile_regression_cqr(&[2.0], &[1.0], &[1.5], &[0.0], &[1.0], 0.2)
                .is_err()
        );
        assert!(
            conformalized_quantile_regression_cqr(&[0.0], &[2.0], &[1.0], &[3.0], &[2.0], 0.2)
                .is_err()
        );
        let cal_lo = vec![0.0; 9];
        let cal_hi = vec![10.0; 9];
        let cal_y = vec![5.0; 9];
        let (qh, intvs) = conformalized_quantile_regression_cqr(
            &cal_lo,
            &cal_hi,
            &cal_y,
            &[4.0, 0.0],
            &[6.0, 20.0],
            0.2,
        )
        .unwrap();
        assert!((qh + 5.0).abs() < 1e-12);
        assert_eq!(intvs[0], (5.0, 5.0)); // clamped at midpoint so lo <= hi!
        assert_eq!(intvs[1], (5.0, 15.0));

        // [II-H10] LinUCB rejects non-SPD / asymmetric a_inv and symmetrizes update
        assert!(linucb_select_arm(2, &[vec![-1.0, 0.0, 0.0, 1.0]], &[vec![0.0; 2]], &[1.0, 1.0], 0.5).is_err());
        assert!(linucb_select_arm(2, &[vec![1.0, 0.5, -0.5, 1.0]], &[vec![0.0; 2]], &[1.0, 1.0], 0.5).is_err());
        assert!(linucb_select_arm(2, &[vec![1.0, 2.0, 2.0, 1.0]], &[vec![0.0; 2]], &[1.0, 0.0], 0.5).is_err());
        let indef_3x3 = vec![1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0];
        assert!(
            linucb_select_arm(
                3,
                std::slice::from_ref(&indef_3x3),
                &[vec![0.0; 3]],
                &[-1.0, 0.7, 0.7],
                0.5,
            )
            .is_err()
        );
        let mut bad_a = indef_3x3;
        let mut bad_b = vec![0.0; 3];
        assert!(linucb_sherman_morrison_update(3, &mut bad_a, &mut bad_b, &[-1.0, 0.7, 0.7], 1.0).is_err());

        // [II-M13] UCB1 non-finite ucb guard & exact mu_star / p_star best_arm_share on micro-gaps
        assert!(matches!(
            ucb1_bandit_simulate(&[1e308, 0.0], 4, 1e308, 1),
            Err(AxiomError::NonFiniteDetected { .. })
        ));
        let ucb_gap = ucb1_bandit_simulate(&[0.0, 5e-13], 20, 0.5, 7).unwrap();
        assert!((ucb_gap.best_arm_share - (ucb_gap.pull_counts[1] as f64) / 20.0).abs() < 1e-15);
        assert!(ucb_gap.best_arm_share < 1.0);
        let ts_gap = thompson_bernoulli_bandit_simulate(&[0.5, 0.5 + 5e-13], 20, 7).unwrap();
        assert!((ts_gap.best_arm_share - (ts_gap.pull_counts[1] as f64) / 20.0).abs() < 1e-15);

        // [II-M14] Granger scale-relative residual guard: micro 1e-12 succeeds, macro deterministic fails
        let mut rng = PhiloxStream64::new(55, 11);
        let mut gx = vec![0.0; 40];
        let mut gy = vec![0.0; 40];
        for i in 1..40 {
            gx[i] = 0.4 * gx[i - 1] + 1e-12 * rng.next_normal();
            gy[i] = 0.3 * gy[i - 1] + 0.8 * gx[i - 1] + 0.3e-12 * rng.next_normal();
        }
        let (_, _, f_micro) = granger_causality_f_stat(&gx, &gy, 1).unwrap();
        assert!(f_micro > 10.0);

        let gx_det: Vec<f64> = (0..20).map(|i| ((i as f64) * 0.7).sin() * 1e8).collect();
        let mut gy_det = vec![0.0; 20];
        for i in 1..20 {
            gy_det[i] = 0.5 * gy_det[i - 1] + 2.0 * gx_det[i - 1];
        }
        assert!(granger_causality_f_stat(&gx_det, &gy_det, 1).is_err());

        // [II-L17c] Pinball linear fit recovers slope on micro-scale 1e-18 x spread
        let px = [-2e-18, -1e-18, 0.0, 1e-18, 2e-18];
        let py: Vec<f64> = px.iter().map(|&x| 3.0 * x + 1e-18).collect();
        let (p_slope, p_ic) = quantile_pinball_linear_fit(&px, &py, 0.5, 0.3, 600).unwrap();
        assert!((p_slope - 3.0).abs() < 0.05, "p_slope={p_slope}");
        assert!((p_ic - 1e-18).abs() < 1e-19, "p_ic={p_ic}");
    }
}
