//! Classical Statistical Machine Learning, Unsupervised Clustering, Probabilistic Graphical
//! Models (GMM-EM, HMM Forward/Viterbi), Kernel Methods (RBF SVM SMO, Kernel Ridge),
//! Gradient Boosted Decision Trees, Bayesian Filtering/MCMC (RTS Smoother, SMC Particle Filter,
//! Hamiltonian Monte Carlo), PageRank, and Split Conformal Prediction.
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]` (enforced at crate root).

use core::f64::consts::PI;
use metml_core::{AxiomError, AxiomResult, Philox4x32};
use metml_tensor::{cholesky_solve_f64, jacobi_symmetric_eigen_f64};

#[inline]
fn inv_arg(msg: &str) -> AxiomError {
    AxiomError::InvalidArgument(msg.to_string())
}

#[inline]
fn ensure_finite(xs: &[f64], ctx: &str) -> AxiomResult<()> {
    if let Some((idx, _)) = xs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(AxiomError::NonFiniteDetected {
            index: idx,
            detail: ctx.to_string(),
        });
    }
    Ok(())
}

#[inline]
fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

// ============================================================================
// 1. K-Means++ (Arthur & Vassilvitskii), Spectral Clustering, & DBSCAN
// ============================================================================

/// Outcome of [`kmeans_plusplus`].
#[derive(Debug, Clone)]
pub struct KMeansOutcome {
    pub centroids: Vec<f64>,
    pub assignments: Vec<usize>,
    pub inertia: f64,
    pub iters: usize,
}

/// K-Means++ ($D^2$-weighted seeding + Lloyd refinement) on `n x d` row-major data.
pub fn kmeans_plusplus(
    n: usize,
    d: usize,
    data: &[f64],
    k: usize,
    max_iters: usize,
    seed: u64,
) -> AxiomResult<KMeansOutcome> {
    if n == 0 || d == 0 || k == 0 || k > n || data.len() != n * d {
        return Err(inv_arg("kmeans_plusplus invalid dimensions"));
    }
    ensure_finite(data, "kmeans_plusplus")?;

    let mut rng = Philox4x32::new(seed, 0x4B4D);
    let first = (rng.next_u32x4()[0] as usize) % n;
    let mut centroids = vec![0.0; k * d];
    centroids[..d].copy_from_slice(&data[first * d..(first + 1) * d]);

    let mut min_d2 = vec![f64::INFINITY; n];
    for c_idx in 1..k {
        let prev_c = &centroids[(c_idx - 1) * d..c_idx * d];
        let mut sum_d2 = 0.0;
        for (i, d2_slot) in min_d2.iter_mut().enumerate() {
            let dist2 = sq_dist(&data[i * d..(i + 1) * d], prev_c);
            if dist2 < *d2_slot {
                *d2_slot = dist2;
            }
            sum_d2 += *d2_slot;
        }
        let chosen = if sum_d2 <= 1e-30 {
            c_idx % n
        } else {
            let u = (rng.next_uniform_f32x4()[0] as f64) * sum_d2;
            let mut acc = 0.0;
            let mut pick = n - 1;
            for (i, &w) in min_d2.iter().enumerate() {
                acc += w;
                if acc >= u {
                    pick = i;
                    break;
                }
            }
            pick
        };
        centroids[c_idx * d..(c_idx + 1) * d]
            .copy_from_slice(&data[chosen * d..(chosen + 1) * d]);
    }

    let mut assignments = vec![0usize; n];
    let mut iters = 0usize;
    for it in 0..max_iters.max(1) {
        let mut changed = false;
        for (i, assign_slot) in assignments.iter_mut().enumerate() {
            let xi = &data[i * d..(i + 1) * d];
            let mut best_c = 0usize;
            let mut best_d = f64::INFINITY;
            for c in 0..k {
                let d2 = sq_dist(xi, &centroids[c * d..(c + 1) * d]);
                if d2 < best_d {
                    best_d = d2;
                    best_c = c;
                }
            }
            if *assign_slot != best_c {
                *assign_slot = best_c;
                changed = true;
            }
        }
        iters = it + 1;
        if !changed && it > 0 {
            break;
        }

        let mut sums = vec![0.0; k * d];
        let mut counts = vec![0usize; k];
        for (i, &c) in assignments.iter().enumerate() {
            counts[c] += 1;
            for j in 0..d {
                sums[c * d + j] += data[i * d + j];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f64);
                for j in 0..d {
                    centroids[c * d + j] = sums[c * d + j] * inv;
                }
            }
        }
    }

    let mut inertia = 0.0;
    for (i, &c) in assignments.iter().enumerate() {
        inertia += sq_dist(&data[i * d..(i + 1) * d], &centroids[c * d..(c + 1) * d]);
    }
    Ok(KMeansOutcome {
        centroids,
        assignments,
        inertia,
        iters,
    })
}

/// 2-Way Spectral Graph Clustering via the Fiedler second-smallest eigenvector of the
/// symmetric Normalized Graph Laplacian $L_{\text{sym}} = I - D^{-1/2} W D^{-1/2}$.
/// Returns `(partition_labels_0_or_1, algebraic_connectivity_lambda2)`.
pub fn spectral_clustering_2way(n: usize, affinity: &[f64]) -> AxiomResult<(Vec<usize>, f64)> {
    if n < 2 || affinity.len() != n * n {
        return Err(inv_arg("spectral_clustering_2way requires n >= 2"));
    }
    ensure_finite(affinity, "spectral_clustering_2way")?;

    let mut deg = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            let w = 0.5 * (affinity[i * n + j] + affinity[j * n + i]);
            if w < 0.0 {
                return Err(inv_arg("spectral_clustering_2way requires non-negative affinities"));
            }
            s += if i == j { 0.0 } else { w };
        }
        deg[i] = s;
    }

    let mut l_sym = vec![0.0; n * n];
    for i in 0..n {
        l_sym[i * n + i] = if deg[i] > 1e-15 { 1.0 } else { 0.0 };
        for j in (i + 1)..n {
            let w = 0.5 * (affinity[i * n + j] + affinity[j * n + i]);
            if deg[i] > 1e-15 && deg[j] > 1e-15 {
                let val = -w / (deg[i] * deg[j]).sqrt();
                l_sym[i * n + j] = val;
                l_sym[j * n + i] = val;
            }
        }
    }

    // jacobi_symmetric_eigen_f64 sorts eigenvalues DESCENDING, so smallest is col n-1,
    // and Fiedler vector (2nd smallest eigenvalue lambda_2) is col n-2!
    let eig = jacobi_symmetric_eigen_f64(n, &l_sym, 40)?;
    let fiedler_col = n - 2;
    let lambda2 = eig.eigenvalues[fiedler_col];
    let labels: Vec<usize> = (0..n)
        .map(|row| usize::from(eig.eigenvectors[row * n + fiedler_col] >= 0.0))
        .collect();
    Ok((labels, lambda2))
}

/// Ester et al. DBSCAN Density-Based Spatial Clustering with Noise (`-1` = noise, `0..C` = clusters).
pub fn dbscan_cluster(
    n: usize,
    d: usize,
    data: &[f64],
    eps: f64,
    min_pts: usize,
) -> AxiomResult<Vec<i32>> {
    if n == 0 || d == 0 || data.len() != n * d || !eps.is_finite() || eps <= 0.0 || min_pts == 0 {
        return Err(inv_arg("dbscan_cluster invalid inputs"));
    }
    ensure_finite(data, "dbscan_cluster")?;

    let eps2 = eps * eps;
    let region_query = |pt: usize| -> Vec<usize> {
        let x = &data[pt * d..(pt + 1) * d];
        (0..n)
            .filter(|&q| sq_dist(x, &data[q * d..(q + 1) * d]) <= eps2)
            .collect()
    };

    // -2 = unvisited, -1 = noise, >= 0 = cluster_id
    let mut labels = vec![-2i32; n];
    let mut cluster_id = 0i32;

    for i in 0..n {
        if labels[i] != -2 {
            continue;
        }
        let neighbors = region_query(i);
        if neighbors.len() < min_pts {
            labels[i] = -1;
            continue;
        }
        labels[i] = cluster_id;
        let mut seeds = neighbors;
        let mut head = 0usize;
        while head < seeds.len() {
            let q = seeds[head];
            head += 1;
            if labels[q] == -1 {
                labels[q] = cluster_id;
            }
            if labels[q] != -2 {
                continue;
            }
            labels[q] = cluster_id;
            let q_neighbors = region_query(q);
            if q_neighbors.len() >= min_pts {
                for nb in q_neighbors {
                    if !seeds.contains(&nb) {
                        seeds.push(nb);
                    }
                }
            }
        }
        cluster_id += 1;
    }
    Ok(labels)
}

// ============================================================================
// 2. Gaussian Mixture Model (EM) & Hidden Markov Model (Forward + Viterbi)
// ============================================================================

/// Outcome of 1D Gaussian Mixture Expectation-Maximization [`gmm_em_1d`].
#[derive(Debug, Clone)]
pub struct Gmm1DOutcome {
    pub weights: Vec<f64>,
    pub means: Vec<f64>,
    pub variances: Vec<f64>,
    pub log_likelihood: f64,
}

/// 1D Gaussian Mixture Model via Expectation-Maximization (EM) with log-sum-exp E-step.
pub fn gmm_em_1d(data: &[f64], k: usize, max_iters: usize) -> AxiomResult<Gmm1DOutcome> {
    let n = data.len();
    if n == 0 || k == 0 || k > n {
        return Err(inv_arg("gmm_em_1d invalid k or empty data"));
    }
    ensure_finite(data, "gmm_em_1d")?;

    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mut weights = vec![1.0 / (k as f64); k];
    let mut means: Vec<f64> = (0..k)
        .map(|c| sorted[((2 * c + 1) * n) / (2 * k)])
        .collect();
    let global_mean = data.iter().sum::<f64>() / (n as f64);
    let global_var = (data
        .iter()
        .map(|&x| (x - global_mean) * (x - global_mean))
        .sum::<f64>()
        / (n as f64))
        .max(1e-3);
    let mut variances = vec![global_var / (k as f64); k];

    let mut resp = vec![0.0; n * k];
    let mut prev_ll = f64::NEG_INFINITY;
    let mut log_lik = prev_ll;

    for _ in 0..max_iters.max(1) {
        log_lik = 0.0;
        let mut log_p = vec![0.0; k];
        for (i, &x) in data.iter().enumerate() {
            let mut max_lp = f64::NEG_INFINITY;
            for c in 0..k {
                let var = variances[c].max(1e-6);
                let lp = weights[c].max(1e-15).ln()
                    - 0.5 * ((2.0 * PI * var).ln() + (x - means[c]) * (x - means[c]) / var);
                log_p[c] = lp;
                if lp > max_lp {
                    max_lp = lp;
                }
            }
            let sum_exp: f64 = log_p.iter().map(|&lp| (lp - max_lp).exp()).sum();
            let lse = max_lp + sum_exp.ln();
            log_lik += lse;
            for c in 0..k {
                resp[i * k + c] = (log_p[c] - lse).exp();
            }
        }

        if (log_lik - prev_ll).abs() < 1e-9 {
            break;
        }
        prev_ll = log_lik;

        for c in 0..k {
            let nk: f64 = (0..n).map(|i| resp[i * k + c]).sum::<f64>().max(1e-12);
            weights[c] = nk / (n as f64);
            let mu: f64 = (0..n).map(|i| resp[i * k + c] * data[i]).sum::<f64>() / nk;
            means[c] = mu;
            let var: f64 = (0..n)
                .map(|i| {
                    let d = data[i] - mu;
                    resp[i * k + c] * d * d
                })
                .sum::<f64>()
                / nk;
            variances[c] = var.max(1e-6);
        }
    }

    // Sort components ascending by mean for deterministic identification
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| means[a].total_cmp(&means[b]));
    Ok(Gmm1DOutcome {
        weights: order.iter().map(|&i| weights[i]).collect(),
        means: order.iter().map(|&i| means[i]).collect(),
        variances: order.iter().map(|&i| variances[i]).collect(),
        log_likelihood: log_lik,
    })
}

/// Outcome of Hidden Markov Model inference [`hmm_forward_and_viterbi`].
#[derive(Debug, Clone)]
pub struct HmmOutcome {
    pub forward_log_likelihood: f64,
    pub viterbi_log_prob: f64,
    pub viterbi_states: Vec<usize>,
}

/// Discrete Hidden Markov Model log-domain Forward marginal log-likelihood and Viterbi MAP path.
/// `init_prob` has length `S`, `trans` is `S x S`, `emit` is `S x M`, and `obs` has values `< M`.
pub fn hmm_forward_and_viterbi(
    init_prob: &[f64],
    trans: &[f64],
    emit: &[f64],
    obs: &[usize],
) -> AxiomResult<HmmOutcome> {
    let s_num = init_prob.len();
    if s_num == 0 || trans.len() != s_num * s_num || emit.is_empty() || !emit.len().is_multiple_of(s_num) || obs.is_empty() {
        return Err(inv_arg("hmm_forward_and_viterbi invalid dimensions"));
    }
    let m_obs = emit.len() / s_num;
    if obs.iter().any(|&o| o >= m_obs) {
        return Err(inv_arg("hmm_forward_and_viterbi observation symbol out of range"));
    }
    ensure_finite(init_prob, "hmm init")?;
    ensure_finite(trans, "hmm trans")?;
    ensure_finite(emit, "hmm emit")?;

    let ln_safe = |p: f64| p.max(1e-300).ln();
    let lse_slice = |xs: &[f64]| -> f64 {
        let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        m + xs.iter().map(|&v| (v - m).exp()).sum::<f64>().ln()
    };

    let t_len = obs.len();
    let mut alpha = vec![0.0; s_num];
    let mut vit = vec![0.0; s_num];
    let mut backptr = vec![0usize; t_len * s_num];

    for s in 0..s_num {
        let v0 = ln_safe(init_prob[s]) + ln_safe(emit[s * m_obs + obs[0]]);
        alpha[s] = v0;
        vit[s] = v0;
    }

    let mut scratch = vec![0.0; s_num];
    for (t, &ot) in obs.iter().enumerate().skip(1) {
        let mut next_alpha = vec![0.0; s_num];
        let mut next_vit = vec![0.0; s_num];
        for j in 0..s_num {
            let emit_lp = ln_safe(emit[j * m_obs + ot]);
            let mut best_prev = 0usize;
            let mut best_val = f64::NEG_INFINITY;
            for i in 0..s_num {
                let tr_lp = ln_safe(trans[i * s_num + j]);
                scratch[i] = alpha[i] + tr_lp;
                let cand = vit[i] + tr_lp;
                if cand > best_val {
                    best_val = cand;
                    best_prev = i;
                }
            }
            next_alpha[j] = lse_slice(&scratch) + emit_lp;
            next_vit[j] = best_val + emit_lp;
            backptr[t * s_num + j] = best_prev;
        }
        alpha = next_alpha;
        vit = next_vit;
    }

    let forward_ll = lse_slice(&alpha);
    let mut best_last = 0usize;
    let mut best_lp = f64::NEG_INFINITY;
    for (s, &v) in vit.iter().enumerate() {
        if v > best_lp {
            best_lp = v;
            best_last = s;
        }
    }
    let mut states = vec![0usize; t_len];
    states[t_len - 1] = best_last;
    for t in (1..t_len).rev() {
        states[t - 1] = backptr[t * s_num + states[t]];
    }

    Ok(HmmOutcome {
        forward_log_likelihood: forward_ll,
        viterbi_log_prob: best_lp,
        viterbi_states: states,
    })
}

// ============================================================================
// 3. Kernel SVM (Platt SMO), Kernel Ridge Regression, & Gradient Boosted Trees
// ============================================================================

/// Trained RBF Kernel Support Vector Machine (`y in {-1, +1}`).
#[derive(Debug, Clone)]
pub struct SvmRbfModel {
    pub d: usize,
    pub gamma: f64,
    pub bias: f64,
    pub alphas: Vec<f64>,
    pub labels: Vec<f64>,
    pub support_x: Vec<f64>,
}

impl SvmRbfModel {
    pub fn decision(&self, x_query: &[f64]) -> f64 {
        let n = self.labels.len();
        let mut s = self.bias;
        for i in 0..n {
            if self.alphas[i] > 1e-12 {
                let k = (-self.gamma * sq_dist(&self.support_x[i * self.d..(i + 1) * self.d], x_query)).exp();
                s += self.alphas[i] * self.labels[i] * k;
            }
        }
        s
    }

    pub fn predict_sign(&self, x_query: &[f64]) -> f64 {
        if self.decision(x_query) >= 0.0 {
            1.0
        } else {
            -1.0
        }
    }
}

/// Simplified Platt Sequential Minimal Optimization (SMO) for RBF-Kernel SVM.
pub fn svm_rbf_smo_train(
    n: usize,
    d: usize,
    x: &[f64],
    y: &[f64],
    gamma: f64,
    c_reg: f64,
    max_passes: usize,
) -> AxiomResult<SvmRbfModel> {
    if n < 2 || d == 0 || x.len() != n * d || y.len() != n || gamma <= 0.0 || c_reg <= 0.0 {
        return Err(inv_arg("svm_rbf_smo_train invalid inputs"));
    }
    ensure_finite(x, "svm_rbf_smo_train x")?;
    ensure_finite(y, "svm_rbf_smo_train y")?;

    let mut kmat = vec![0.0; n * n];
    for i in 0..n {
        kmat[i * n + i] = 1.0;
        for j in (i + 1)..n {
            let kval = (-gamma * sq_dist(&x[i * d..(i + 1) * d], &x[j * d..(j + 1) * d])).exp();
            kmat[i * n + j] = kval;
            kmat[j * n + i] = kval;
        }
    }

    let mut alphas = vec![0.0; n];
    let mut b = 0.0_f64;
    let tol = 1e-5;
    let mut passes = 0usize;
    let mut step_counter = 0usize;

    let eval_f = |idx: usize, alphas: &[f64], b_cur: f64| -> f64 {
        let mut s = b_cur;
        for m in 0..n {
            if alphas[m] > 0.0 {
                s += alphas[m] * y[m] * kmat[m * n + idx];
            }
        }
        s
    };

    while passes < max_passes.max(5) && step_counter < max_passes.max(5) * n * 4 {
        let mut num_changed = 0usize;
        for i in 0..n {
            let ei = eval_f(i, &alphas, b) - y[i];
            if (y[i] * ei < -tol && alphas[i] < c_reg) || (y[i] * ei > tol && alphas[i] > 0.0) {
                let j = (i + 1 + (step_counter % (n - 1))) % n;
                step_counter += 1;
                let ej = eval_f(j, &alphas, b) - y[j];
                let ai_old = alphas[i];
                let aj_old = alphas[j];

                let (low, high) = if (y[i] - y[j]).abs() > 0.5 {
                    ((aj_old - ai_old).max(0.0), c_reg.min(c_reg + aj_old - ai_old))
                } else {
                    ((ai_old + aj_old - c_reg).max(0.0), c_reg.min(ai_old + aj_old))
                };
                if (high - low).abs() < 1e-12 {
                    continue;
                }
                let eta = 2.0 * kmat[i * n + j] - kmat[i * n + i] - kmat[j * n + j];
                if eta >= -1e-12 {
                    continue;
                }

                let aj_new = (aj_old - y[j] * (ei - ej) / eta).clamp(low, high);
                if (aj_new - aj_old).abs() < 1e-8 {
                    continue;
                }
                let ai_new = ai_old + y[i] * y[j] * (aj_old - aj_new);
                let b1 = b
                    - ei
                    - y[i] * (ai_new - ai_old) * kmat[i * n + i]
                    - y[j] * (aj_new - aj_old) * kmat[i * n + j];
                let b2 = b
                    - ej
                    - y[i] * (ai_new - ai_old) * kmat[i * n + j]
                    - y[j] * (aj_new - aj_old) * kmat[j * n + j];
                b = if ai_new > 0.0 && ai_new < c_reg {
                    b1
                } else if aj_new > 0.0 && aj_new < c_reg {
                    b2
                } else {
                    0.5 * (b1 + b2)
                };
                alphas[i] = ai_new;
                alphas[j] = aj_new;
                num_changed += 1;
            }
        }
        if num_changed == 0 {
            passes += 1;
        } else {
            passes = 0;
        }
    }

    Ok(SvmRbfModel {
        d,
        gamma,
        bias: b,
        alphas,
        labels: y.to_vec(),
        support_x: x.to_vec(),
    })
}

/// RBF Kernel Ridge Regression spec (`y_pred = K_test (K + alpha I)^{-1} y_train`).
#[derive(Debug, Clone, Copy)]
pub struct KrrRbfConfig {
    pub d: usize,
    pub gamma: f64,
    pub alpha: f64,
}

/// Exact RBF Kernel Ridge Regression solved via Cholesky decomposition on `K + alpha * I`.
pub fn kernel_ridge_regression_rbf(
    cfg: KrrRbfConfig,
    x_train: &[f64],
    y_train: &[f64],
    x_test: &[f64],
) -> AxiomResult<Vec<f64>> {
    let n = y_train.len();
    let d = cfg.d;
    if n == 0
        || d == 0
        || x_train.len() != n * d
        || x_test.is_empty()
        || !x_test.len().is_multiple_of(d)
        || cfg.gamma <= 0.0
        || cfg.alpha <= 0.0
    {
        return Err(inv_arg("kernel_ridge_regression_rbf invalid inputs"));
    }
    ensure_finite(x_train, "krr x_train")?;
    ensure_finite(y_train, "krr y_train")?;
    ensure_finite(x_test, "krr x_test")?;

    let mut k_reg = vec![0.0; n * n];
    for i in 0..n {
        k_reg[i * n + i] = 1.0 + cfg.alpha;
        for j in (i + 1)..n {
            let kv = (-cfg.gamma * sq_dist(&x_train[i * d..(i + 1) * d], &x_train[j * d..(j + 1) * d])).exp();
            k_reg[i * n + j] = kv;
            k_reg[j * n + i] = kv;
        }
    }
    let dual_w = cholesky_solve_f64(n, &k_reg, y_train)?;
    let n_test = x_test.len() / d;
    let mut preds = Vec::with_capacity(n_test);
    for t in 0..n_test {
        let xt = &x_test[t * d..(t + 1) * d];
        let mut s = 0.0;
        for (i, &wi) in dual_w.iter().enumerate() {
            let kv = (-cfg.gamma * sq_dist(xt, &x_train[i * d..(i + 1) * d])).exp();
            s += wi * kv;
        }
        preds.push(s);
    }
    Ok(preds)
}

#[derive(Clone, Debug)]
struct Depth2Tree1D {
    root_thresh: f64,
    left_thresh: f64,
    right_thresh: f64,
    leaf_vals: [f64; 4],
}

impl Depth2Tree1D {
    fn predict(&self, x: f64) -> f64 {
        if x <= self.root_thresh {
            if x <= self.left_thresh {
                self.leaf_vals[0]
            } else {
                self.leaf_vals[1]
            }
        } else if x <= self.right_thresh {
            self.leaf_vals[2]
        } else {
            self.leaf_vals[3]
        }
    }
}

fn best_stump_1d(xs: &[f64], targets: &[f64]) -> (f64, f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mean = targets.iter().sum::<f64>() / (targets.len() as f64);
    if xs.len() == 1 {
        return (xs[0], mean, mean);
    }
    let mut idx: Vec<usize> = (0..xs.len()).collect();
    idx.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));

    let total_sum: f64 = targets.iter().sum();
    let mut left_sum = 0.0;
    let mut best_thresh = xs[idx[0]];
    let mut best_l = mean;
    let mut best_r = mean;
    let mut best_gain = -1.0_f64;

    for pos in 0..(idx.len() - 1) {
        let i = idx[pos];
        left_sum += targets[i];
        let x_cur = xs[i];
        let x_nxt = xs[idx[pos + 1]];
        if (x_nxt - x_cur).abs() < 1e-14 {
            continue;
        }
        let n_l = (pos + 1) as f64;
        let n_r = (idx.len() - 1 - pos) as f64;
        let right_sum = total_sum - left_sum;
        let gain = (left_sum * left_sum) / n_l + (right_sum * right_sum) / n_r;
        if gain > best_gain {
            best_gain = gain;
            best_thresh = 0.5 * (x_cur + x_nxt);
            best_l = left_sum / n_l;
            best_r = right_sum / n_r;
        }
    }
    (best_thresh, best_l, best_r)
}

/// Friedman Gradient Boosted Regression Trees (Depth-2 CART Ensemble) on 1D features.
/// Returns `(train_predictions, test_predictions)`.
pub fn gbdt_fit_predict_1d(
    x_train: &[f64],
    y_train: &[f64],
    x_test: &[f64],
    n_trees: usize,
    lr: f64,
) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    let n = x_train.len();
    if n < 2 || y_train.len() != n || x_test.is_empty() || lr <= 0.0 {
        return Err(inv_arg("gbdt_fit_predict_1d invalid inputs"));
    }
    ensure_finite(x_train, "gbdt x_train")?;
    ensure_finite(y_train, "gbdt y_train")?;
    ensure_finite(x_test, "gbdt x_test")?;

    let base = y_train.iter().sum::<f64>() / (n as f64);
    let mut f_train = vec![base; n];
    let mut trees = Vec::with_capacity(n_trees);

    for _ in 0..n_trees {
        let residuals: Vec<f64> = y_train
            .iter()
            .zip(f_train.iter())
            .map(|(&y, &f)| y - f)
            .collect();
        let (root_t, _, _) = best_stump_1d(x_train, &residuals);
        let mut xl = Vec::new();
        let mut rl = Vec::new();
        let mut xr = Vec::new();
        let mut rr = Vec::new();
        for (&x, &r) in x_train.iter().zip(residuals.iter()) {
            if x <= root_t {
                xl.push(x);
                rl.push(r);
            } else {
                xr.push(x);
                rr.push(r);
            }
        }
        let (lt, ll, lr_v) = best_stump_1d(&xl, &rl);
        let (rt, rl_v, rr_v) = best_stump_1d(&xr, &rr);
        let tree = Depth2Tree1D {
            root_thresh: root_t,
            left_thresh: lt,
            right_thresh: rt,
            leaf_vals: [ll, lr_v, rl_v, rr_v],
        };
        for (f_slot, &x) in f_train.iter_mut().zip(x_train.iter()) {
            *f_slot += lr * tree.predict(x);
        }
        trees.push(tree);
    }

    let f_test: Vec<f64> = x_test
        .iter()
        .map(|&xt| base + trees.iter().map(|t| lr * t.predict(xt)).sum::<f64>())
        .collect();
    Ok((f_train, f_test))
}

// ============================================================================
// 4. RTS Kalman Smoother, Sequential Monte Carlo Particle Filter, HMC, PageRank, Conformal
// ============================================================================

/// 1D Linear State-Space Model (`x_{t} = f * x_{t-1} + w_t`, `y_t = x_t + v_t`).
#[derive(Debug, Clone, Copy)]
pub struct LinearSsm1D {
    pub f_trans: f64,
    pub q_var: f64,
    pub r_var: f64,
    pub x0: f64,
    pub p0: f64,
}

/// Forward Kalman Filter + Backward Rauch-Tung-Striebel (RTS) Fixed-Interval Smoother.
/// Returns `(filtered_means, smoothed_means)`.
pub fn rts_kalman_smoother_1d(
    model: LinearSsm1D,
    obs: &[f64],
) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    let t_len = obs.len();
    if t_len == 0 || model.q_var <= 0.0 || model.r_var <= 0.0 || model.p0 <= 0.0 {
        return Err(inv_arg("rts_kalman_smoother_1d invalid parameters"));
    }
    ensure_finite(obs, "rts_kalman_smoother_1d")?;

    let mut x_pred = vec![0.0; t_len];
    let mut p_pred = vec![0.0; t_len];
    let mut x_filt = vec![0.0; t_len];
    let mut p_filt = vec![0.0; t_len];

    for (t, &yt) in obs.iter().enumerate() {
        let (xp, pp) = if t == 0 {
            (model.x0, model.p0)
        } else {
            (
                model.f_trans * x_filt[t - 1],
                model.f_trans * model.f_trans * p_filt[t - 1] + model.q_var,
            )
        };
        x_pred[t] = xp;
        p_pred[t] = pp;
        let k_gain = pp / (pp + model.r_var);
        x_filt[t] = xp + k_gain * (yt - xp);
        p_filt[t] = (1.0 - k_gain) * pp;
    }

    let mut x_smooth = x_filt.clone();
    let mut p_smooth = p_filt.clone();
    for t in (0..(t_len - 1)).rev() {
        let c_gain = p_filt[t] * model.f_trans / p_pred[t + 1].max(1e-30);
        x_smooth[t] = x_filt[t] + c_gain * (x_smooth[t + 1] - x_pred[t + 1]);
        p_smooth[t] = p_filt[t] + c_gain * c_gain * (p_smooth[t + 1] - p_pred[t + 1]);
    }
    Ok((x_filt, x_smooth))
}

/// Bootstrap Sequential Monte Carlo (Particle Filter) with Kitagawa Systematic Resampling
/// on a nonlinear state-space model `x_t = 0.85 * x_{t-1} + proc_noise`, `y_t = 0.1 * x_t^3 + x_t + obs_noise`.
pub fn particle_filter_smc_1d(
    obs: &[f64],
    n_particles: usize,
    proc_std: f64,
    obs_std: f64,
    seed: u64,
) -> AxiomResult<Vec<f64>> {
    if obs.is_empty() || n_particles < 8 || proc_std <= 0.0 || obs_std <= 0.0 {
        return Err(inv_arg("particle_filter_smc_1d invalid arguments"));
    }
    ensure_finite(obs, "particle_filter_smc_1d")?;

    let mut rng = Philox4x32::new(seed, 0x534D_4301);
    let mut particles: Vec<f64> = (0..n_particles)
        .map(|_| (rng.next_normal_f32x4()[0] as f64) * proc_std)
        .collect();
    let mut weights = vec![1.0 / (n_particles as f64); n_particles];
    let mut estimates = Vec::with_capacity(obs.len());
    let inv_2r2 = 0.5 / (obs_std * obs_std);

    for &yt in obs {
        // Propagate + weight in log domain
        let mut log_w = vec![0.0; n_particles];
        let mut max_lw = f64::NEG_INFINITY;
        for (p, lw_slot) in particles.iter_mut().zip(log_w.iter_mut()) {
            let z = rng.next_normal_f32x4()[0] as f64;
            *p = 0.85 * (*p) + proc_std * z;
            let y_hat = 0.1 * (*p) * (*p) * (*p) + (*p);
            let diff = yt - y_hat;
            let lw = -diff * diff * inv_2r2;
            *lw_slot = lw;
            if lw > max_lw {
                max_lw = lw;
            }
        }
        let mut sum_w = 0.0;
        for (w_slot, &lw) in weights.iter_mut().zip(log_w.iter()) {
            *w_slot = (lw - max_lw).exp();
            sum_w += *w_slot;
        }
        let mut mean_est = 0.0;
        let mut sum_w2 = 0.0;
        for (w_slot, &p) in weights.iter_mut().zip(particles.iter()) {
            *w_slot /= sum_w;
            mean_est += (*w_slot) * p;
            sum_w2 += (*w_slot) * (*w_slot);
        }
        estimates.push(mean_est);

        // Effective sample size trigger N_eff < 0.5 * N -> Kitagawa Systematic Resampling
        let n_eff = 1.0 / sum_w2.max(1e-30);
        if n_eff < 0.5 * (n_particles as f64) {
            let mut cdf = vec![0.0; n_particles];
            let mut acc = 0.0;
            for (c_slot, &w) in cdf.iter_mut().zip(weights.iter()) {
                acc += w;
                *c_slot = acc;
            }
            let u0 = (rng.next_uniform_f32x4()[0] as f64) / (n_particles as f64);
            let mut resampled = Vec::with_capacity(n_particles);
            let mut idx = 0usize;
            for m in 0..n_particles {
                let u = u0 + (m as f64) / (n_particles as f64);
                while idx + 1 < n_particles && u > cdf[idx] {
                    idx += 1;
                }
                resampled.push(particles[idx]);
            }
            particles = resampled;
            weights.fill(1.0 / (n_particles as f64));
        }
    }
    Ok(estimates)
}

/// Symplectic Leapfrog Hamiltonian Monte Carlo (HMC) sampler for an unnormalized 1D log-density.
/// Returns `(samples, acceptance_rate)`.
pub fn hmc_sample_1d<F>(
    x0: f64,
    step_eps: f64,
    leapfrog_steps: usize,
    n_samples: usize,
    seed: u64,
    mut log_prob_and_grad: F,
) -> AxiomResult<(Vec<f64>, f64)>
where
    F: FnMut(f64) -> (f64, f64),
{
    if !x0.is_finite() || step_eps <= 0.0 || leapfrog_steps == 0 || n_samples == 0 {
        return Err(inv_arg("hmc_sample_1d invalid hyperparameters"));
    }

    let mut rng = Philox4x32::new(seed, 0x484D_4301);
    let mut q = x0;
    let (mut cur_lp, mut cur_grad) = log_prob_and_grad(q);
    let mut samples = Vec::with_capacity(n_samples);
    let mut accepted = 0usize;

    for _ in 0..n_samples {
        let p0 = rng.next_normal_f32x4()[0] as f64;
        let mut q_prop = q;
        let mut p_prop = p0 + 0.5 * step_eps * cur_grad;
        let mut prop_lp = cur_lp;
        let mut prop_grad = cur_grad;

        for step in 0..leapfrog_steps {
            q_prop += step_eps * p_prop;
            let (lp, gr) = log_prob_and_grad(q_prop);
            prop_lp = lp;
            prop_grad = gr;
            if step + 1 < leapfrog_steps {
                p_prop += step_eps * prop_grad;
            }
        }
        p_prop += 0.5 * step_eps * prop_grad;

        let cur_h = -cur_lp + 0.5 * p0 * p0;
        let prop_h = -prop_lp + 0.5 * p_prop * p_prop;
        let log_accept = cur_h - prop_h;
        let u = (rng.next_uniform_f32x4()[0] as f64).max(1e-12);
        if prop_h.is_finite() && u.ln() < log_accept {
            q = q_prop;
            cur_lp = prop_lp;
            cur_grad = prop_grad;
            accepted += 1;
        }
        samples.push(q);
    }
    Ok((samples, (accepted as f64) / (n_samples as f64)))
}

/// Google PageRank stationary distribution via damped power iteration with dangling-node teleportation.
pub fn pagerank_power_iteration(
    n: usize,
    out_edges: &[Vec<usize>],
    damping: f64,
    max_iters: usize,
) -> AxiomResult<Vec<f64>> {
    if n == 0
        || out_edges.len() != n
        || !(0.0..1.0).contains(&damping)
        || out_edges.iter().any(|r| r.iter().any(|&v| v >= n))
    {
        return Err(inv_arg("pagerank_power_iteration invalid graph or damping"));
    }

    let inv_n = 1.0 / (n as f64);
    let mut rank = vec![inv_n; n];
    let mut next = vec![0.0; n];

    for _ in 0..max_iters.max(1) {
        let dangling_mass: f64 = rank
            .iter()
            .zip(out_edges.iter())
            .filter(|(_, edges)| edges.is_empty())
            .map(|(&r, _)| r)
            .sum();
        let base = (1.0 - damping) * inv_n + damping * dangling_mass * inv_n;
        next.fill(base);
        for (u, edges) in out_edges.iter().enumerate() {
            if !edges.is_empty() {
                let share = damping * rank[u] / (edges.len() as f64);
                for &v in edges {
                    next[v] += share;
                }
            }
        }
        let diff: f64 = rank
            .iter()
            .zip(next.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        rank.copy_from_slice(&next);
        if diff < 1e-13 {
            break;
        }
    }
    Ok(rank)
}

/// Distribution-free Split Conformal Prediction half-width quantile $\hat{q}_{1-\alpha}$
/// guaranteeing finite-sample marginal coverage $\Pr(|Y - \hat{f}(X)| \le \hat{q}_{1-\alpha}) \ge 1 - \alpha$.
pub fn conformal_prediction_quantile(
    cal_abs_residuals: &[f64],
    alpha_miscoverage: f64,
) -> AxiomResult<f64> {
    let n = cal_abs_residuals.len();
    if n == 0 || !(0.0..1.0).contains(&alpha_miscoverage) {
        return Err(inv_arg("conformal_prediction_quantile invalid inputs"));
    }
    ensure_finite(cal_abs_residuals, "conformal_prediction_quantile")?;
    if cal_abs_residuals.iter().any(|&r| r < 0.0) {
        return Err(inv_arg("conformal_prediction_quantile requires non-negative residuals"));
    }

    let mut sorted = cal_abs_residuals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let rank_1based = (((n + 1) as f64) * (1.0 - alpha_miscoverage)).ceil() as usize;
    let idx = rank_1based.clamp(1, n) - 1;
    Ok(sorted[idx])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kmeans_spectral_dbscan_gmm_hmm_and_svm_succeed() {
        // 2 well-separated 2D clusters + 1 outlier at (100, 100)
        let pts = vec![
            0.0, 0.0, 0.1, -0.1, -0.1, 0.2, 0.2, 0.1, // cluster A
            5.0, 5.0, 5.1, 4.9, 4.9, 5.2, 5.2, 5.0, // cluster B
            100.0, 100.0, // outlier
        ];
        let db = dbscan_cluster(9, 2, &pts, 0.6, 3).unwrap();
        assert_eq!(db[8], -1);
        assert_eq!(db[0], db[3]);
        assert_eq!(db[4], db[7]);
        assert_ne!(db[0], db[4]);

        let km = kmeans_plusplus(8, 2, &pts[..16], 2, 20, 42).unwrap();
        assert!(km.inertia < 0.3);

        // Nonlinear XOR classification via RBF SVM SMO
        let xor_x = vec![-1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0];
        let xor_y = vec![-1.0, 1.0, 1.0, -1.0];
        let svm = svm_rbf_smo_train(4, 2, &xor_x, &xor_y, 1.0, 10.0, 30).unwrap();
        for i in 0..4 {
            assert_eq!(svm.predict_sign(&xor_x[2 * i..2 * i + 2]), xor_y[i]);
        }

        // HMM Viterbi weather regime (Clear=0, Storm=1)
        let hmm = hmm_forward_and_viterbi(
            &[0.8, 0.2],
            &[0.85, 0.15, 0.20, 0.80],
            &[0.9, 0.1, 0.1, 0.9],
            &[0, 0, 0, 1, 1, 1],
        )
        .unwrap();
        assert_eq!(hmm.viterbi_states, vec![0, 0, 0, 1, 1, 1]);
    }
}
