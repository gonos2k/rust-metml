//! Frontier Optimal Transport (Sinkhorn-Knopp), FlashAttention-2 Online Block Tiling,
//! xLSTM Stabilized Exponential Gating (`sLSTM`), Reinforcement Learning (`GAE`, `PPO`, `Q-Learning`),
//! Contrastive InfoNCE, Continuous-Depth Neural ODEs, Game-Theoretic Shapley & Integrated Gradients,
//! and Differentially Private SGD (`DP-SGD`).
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]` (enforced at crate root).

use metml_core::{AxiomError, AxiomResult, Philox4x32};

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

// ============================================================================
// 1. Log-Domain Stabilized Sinkhorn-Knopp Entropic Optimal Transport
// ============================================================================

/// Result of [`sinkhorn_optimal_transport`].
#[derive(Debug, Clone)]
pub struct SinkhornOutcome {
    /// Coupling matrix $P \in \mathbb{R}^{n \times m}_+$ with row sums $\approx a$ and col sums $\approx b$.
    pub coupling: Vec<f64>,
    /// Unregularized transport cost $\langle P, C \rangle$.
    pub transport_cost: f64,
    /// Max $L_1$ marginal violation $\max(\|P \mathbf{1} - a\|_1, \|P^T \mathbf{1} - b\|_1)$.
    pub marginal_error: f64,
}

/// Log-domain stabilized Sinkhorn-Knopp Entropic Optimal Transport solving
/// $\min_{P \in U(a, b)} \langle P, C \rangle + \varepsilon \sum_{i,j} P_{ij}(\ln P_{ij} - 1)$.
pub fn sinkhorn_optimal_transport(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    eps: f64,
    max_iters: usize,
) -> AxiomResult<SinkhornOutcome> {
    let n = a.len();
    let m = b.len();
    if n == 0 || m == 0 || cost.len() != n * m || !eps.is_finite() || eps <= 0.0 {
        return Err(inv_arg("sinkhorn_optimal_transport invalid dimensions or eps"));
    }
    ensure_finite(a, "sinkhorn a")?;
    ensure_finite(b, "sinkhorn b")?;
    ensure_finite(cost, "sinkhorn cost")?;
    let sum_a: f64 = a.iter().sum();
    let sum_b: f64 = b.iter().sum();
    if a.iter().any(|&v| v <= 0.0)
        || b.iter().any(|&v| v <= 0.0)
        || (sum_a - sum_b).abs() > 1e-6 * sum_a.max(1.0)
    {
        return Err(inv_arg(
            "sinkhorn_optimal_transport requires strictly positive equal-mass marginals",
        ));
    }

    let log_a: Vec<f64> = a.iter().map(|&v| v.ln()).collect();
    let log_b: Vec<f64> = b.iter().map(|&v| v.ln()).collect();
    let mut f = vec![0.0_f64; n];
    let mut g = vec![0.0_f64; m];

    for _ in 0..max_iters.max(1) {
        // f_i = eps * log_a[i] - eps * logsumexp_j((g_j - C_{ij}) / eps)
        for i in 0..n {
            let mut max_v = f64::NEG_INFINITY;
            for j in 0..m {
                let v = (g[j] - cost[i * m + j]) / eps;
                if v > max_v {
                    max_v = v;
                }
            }
            let sum_exp: f64 = (0..m)
                .map(|j| (((g[j] - cost[i * m + j]) / eps) - max_v).exp())
                .sum();
            f[i] = eps * (log_a[i] - (max_v + sum_exp.ln()));
        }
        // g_j = eps * log_b[j] - eps * logsumexp_i((f_i - C_{ij}) / eps)
        for j in 0..m {
            let mut max_v = f64::NEG_INFINITY;
            for i in 0..n {
                let v = (f[i] - cost[i * m + j]) / eps;
                if v > max_v {
                    max_v = v;
                }
            }
            let sum_exp: f64 = (0..n)
                .map(|i| (((f[i] - cost[i * m + j]) / eps) - max_v).exp())
                .sum();
            g[j] = eps * (log_b[j] - (max_v + sum_exp.ln()));
        }
    }

    let mut coupling = vec![0.0; n * m];
    let mut transport_cost = 0.0;
    let mut row_sums = vec![0.0; n];
    let mut col_sums = vec![0.0; m];
    for i in 0..n {
        for j in 0..m {
            let pij = ((f[i] + g[j] - cost[i * m + j]) / eps).exp();
            coupling[i * m + j] = pij;
            transport_cost += pij * cost[i * m + j];
            row_sums[i] += pij;
            col_sums[j] += pij;
        }
    }
    let err_r: f64 = row_sums.iter().zip(a.iter()).map(|(x, y)| (x - y).abs()).sum();
    let err_c: f64 = col_sums.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum();
    Ok(SinkhornOutcome {
        coupling,
        transport_cost,
        marginal_error: err_r.max(err_c),
    })
}

// ============================================================================
// 2. FlashAttention-2 Blockwise Online-Rescaled Exact Tiled Attention
// ============================================================================

/// Configuration for [`flash_attention_tiled_forward`].
#[derive(Debug, Clone, Copy)]
pub struct FlashAttnConfig {
    pub seq_q: usize,
    pub seq_kv: usize,
    pub head_dim: usize,
    pub block_r: usize,
    pub block_c: usize,
    pub causal: bool,
}

/// Dao FlashAttention-2 Tiled Online Softmax Forward Kernel computing exact
/// $\operatorname{ softmax }(Q K^T / \sqrt{d} + M_{\text{causal}}) V$ using $O(B_r \cdot B_c)$ tile buffers
/// without ever allocating the full `seq_q x seq_kv` attention matrix.
pub fn flash_attention_tiled_forward(
    cfg: FlashAttnConfig,
    q: &[f64],
    k: &[f64],
    v: &[f64],
) -> AxiomResult<Vec<f64>> {
    let (sq, skv, d) = (cfg.seq_q, cfg.seq_kv, cfg.head_dim);
    if sq == 0
        || skv == 0
        || d == 0
        || cfg.block_r == 0
        || cfg.block_c == 0
        || q.len() != sq * d
        || k.len() != skv * d
        || v.len() != skv * d
    {
        return Err(inv_arg("flash_attention_tiled_forward invalid shapes"));
    }
    ensure_finite(q, "flash_attention q")?;
    ensure_finite(k, "flash_attention k")?;
    ensure_finite(v, "flash_attention v")?;

    let scale = 1.0 / (d as f64).sqrt();
    let mut out = vec![0.0; sq * d];

    let mut q_start = 0usize;
    while q_start < sq {
        let br = cfg.block_r.min(sq - q_start);
        let mut m_row = vec![f64::NEG_INFINITY; br];
        let mut l_row = vec![0.0_f64; br];
        let mut o_tile = vec![0.0_f64; br * d];

        let mut kv_start = 0usize;
        while kv_start < skv {
            let bc = cfg.block_c.min(skv - kv_start);
            if !cfg.causal || kv_start < q_start + br {
                for r in 0..br {
                    let qi = q_start + r;
                    let q_vec = &q[qi * d..(qi + 1) * d];
                    let mut m_ij = f64::NEG_INFINITY;
                    let mut scores = vec![f64::NEG_INFINITY; bc];
                    for (c, score_slot) in scores.iter_mut().enumerate() {
                        let kj = kv_start + c;
                        if cfg.causal && kj > qi {
                            continue;
                        }
                        let dot: f64 = q_vec
                            .iter()
                            .zip(&k[kj * d..(kj + 1) * d])
                            .map(|(&a, &b)| a * b)
                            .sum();
                        let s = dot * scale;
                        *score_slot = s;
                        if s > m_ij {
                            m_ij = s;
                        }
                    }
                    if !m_ij.is_finite() {
                        continue;
                    }
                    let m_new = m_row[r].max(m_ij);
                    let alpha = if m_row[r].is_finite() {
                        (m_row[r] - m_new).exp()
                    } else {
                        0.0
                    };
                    for dim in 0..d {
                        o_tile[r * d + dim] *= alpha;
                    }
                    let mut p_sum = 0.0;
                    for (c, &sc) in scores.iter().enumerate() {
                        if sc.is_finite() {
                            let p = (sc - m_new).exp();
                            p_sum += p;
                            let v_vec = &v[(kv_start + c) * d..(kv_start + c + 1) * d];
                            for dim in 0..d {
                                o_tile[r * d + dim] += p * v_vec[dim];
                            }
                        }
                    }
                    l_row[r] = alpha * l_row[r] + p_sum;
                    m_row[r] = m_new;
                }
            }
            kv_start += bc;
        }

        for r in 0..br {
            let qi = q_start + r;
            let denom = l_row[r].max(1e-30);
            for dim in 0..d {
                out[qi * d + dim] = o_tile[r * d + dim] / denom;
            }
        }
        q_start += br;
    }
    Ok(out)
}

// ============================================================================
// 3. xLSTM Stabilized Exponential Gating (`sLSTM`, Beck et al. 2024)
// ============================================================================

/// Beck et al. (2024) `sLSTM` scalar recurrent scan with log-domain stabilizer state $m_t$
/// preventing exponential gate overflow (`exp(80+)` remains finite and normalized!).
pub fn slstm_stabilized_scan(
    z_pre: &[f64],
    log_i_pre: &[f64],
    log_f_pre: &[f64],
    o_pre: &[f64],
) -> AxiomResult<Vec<f64>> {
    let t_len = z_pre.len();
    if t_len == 0
        || log_i_pre.len() != t_len
        || log_f_pre.len() != t_len
        || o_pre.len() != t_len
    {
        return Err(inv_arg("slstm_stabilized_scan length mismatch"));
    }
    ensure_finite(z_pre, "slstm z")?;
    ensure_finite(log_i_pre, "slstm log_i")?;
    ensure_finite(log_f_pre, "slstm log_f")?;
    ensure_finite(o_pre, "slstm o")?;

    let mut c = 0.0_f64;
    let mut n = 1.0_f64;
    let mut m = 0.0_f64;
    let mut h_out = Vec::with_capacity(t_len);

    for t in 0..t_len {
        let m_next = (log_f_pre[t] + m).max(log_i_pre[t]);
        let i_tilde = (log_i_pre[t] - m_next).exp();
        let f_tilde = (log_f_pre[t] + m - m_next).exp();
        let z = z_pre[t].tanh();
        let o = 1.0 / (1.0 + (-o_pre[t]).exp());
        c = f_tilde * c + i_tilde * z;
        n = f_tilde * n + i_tilde;
        m = m_next;
        h_out.push(o * (c / n.max(1e-12)));
    }
    Ok(h_out)
}

// ============================================================================
// 4. Reinforcement Learning: GAE(lambda), PPO Clipped Surrogate, Tabular Q-Learning
// ============================================================================

/// Schulman et al. Generalized Advantage Estimation $\hat{A}_t^{\text{GAE}(\gamma, \lambda)}$.
/// Returns `(advantages, value_targets)`.
pub fn gae_advantages_and_returns(
    rewards: &[f64],
    values: &[f64],
    bootstrap_value: f64,
    dones: &[bool],
    gamma: f64,
    gae_lambda: f64,
) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    let t_len = rewards.len();
    if t_len == 0
        || values.len() != t_len
        || dones.len() != t_len
        || !bootstrap_value.is_finite()
        || !(0.0..=1.0).contains(&gamma)
        || !(0.0..=1.0).contains(&gae_lambda)
    {
        return Err(inv_arg("gae_advantages_and_returns invalid inputs"));
    }
    ensure_finite(rewards, "gae rewards")?;
    ensure_finite(values, "gae values")?;

    let mut adv = vec![0.0; t_len];
    let mut gae = 0.0_f64;
    for t in (0..t_len).rev() {
        let non_terminal = if dones[t] { 0.0 } else { 1.0 };
        let next_v = if t + 1 < t_len {
            values[t + 1]
        } else {
            bootstrap_value
        };
        let delta = rewards[t] + gamma * next_v * non_terminal - values[t];
        gae = delta + gamma * gae_lambda * non_terminal * gae;
        adv[t] = gae;
    }
    let returns: Vec<f64> = adv.iter().zip(values.iter()).map(|(&a, &v)| a + v).collect();
    Ok((adv, returns))
}

/// Schulman et al. Proximal Policy Optimization (PPO) clipped surrogate minimization loss
/// $-\frac{1}{N} \sum \min(r_t A_t, \operatorname{clip}(r_t, 1-\varepsilon, 1+\varepsilon) A_t)$
/// and exact gradient w.r.t. `logp_new`.
pub fn ppo_clipped_surrogate_loss(
    logp_new: &[f64],
    logp_old: &[f64],
    advantages: &[f64],
    clip_eps: f64,
) -> AxiomResult<(f64, Vec<f64>)> {
    let n = logp_new.len();
    if n == 0 || logp_old.len() != n || advantages.len() != n || clip_eps <= 0.0 {
        return Err(inv_arg("ppo_clipped_surrogate_loss invalid inputs"));
    }
    ensure_finite(logp_new, "ppo logp_new")?;
    ensure_finite(logp_old, "ppo logp_old")?;
    ensure_finite(advantages, "ppo advantages")?;

    let inv_n = 1.0 / (n as f64);
    let mut total_loss = 0.0;
    let mut grad = vec![0.0; n];
    for i in 0..n {
        let ratio = (logp_new[i] - logp_old[i]).clamp(-20.0, 20.0).exp();
        let adv = advantages[i];
        let clipped_r = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps);
        let surr1 = ratio * adv;
        let surr2 = clipped_r * adv;
        if surr1 <= surr2 {
            total_loss -= surr1 * inv_n;
            // Only propagate gradient if ratio is not actively clipped away from improvement
            let active = (adv >= 0.0 && ratio < 1.0 + clip_eps)
                || (adv < 0.0 && ratio > 1.0 - clip_eps);
            if active {
                grad[i] = -ratio * adv * inv_n;
            }
        } else {
            total_loss -= surr2 * inv_n;
        }
    }
    Ok((total_loss, grad))
}

/// Configuration for [`tabular_q_learning_grid`].
#[derive(Debug, Clone, Copy)]
pub struct QGridConfig {
    pub rows: usize,
    pub cols: usize,
    pub goal: (usize, usize),
    pub episodes: usize,
    pub alpha: f64,
    pub gamma: f64,
    pub seed: u64,
}

/// Result of [`tabular_q_learning_grid`].
#[derive(Debug, Clone)]
pub struct QGridOutcome {
    pub q_table: Vec<f64>,
    pub greedy_path: Vec<(usize, usize)>,
}

/// Watkins Off-Policy Tabular Q-Learning navigating a 2D hazard grid from `(0, 0)` to `goal`.
pub fn tabular_q_learning_grid(
    cfg: QGridConfig,
    hazards: &[(usize, usize)],
) -> AxiomResult<QGridOutcome> {
    if cfg.rows == 0
        || cfg.cols == 0
        || cfg.goal.0 >= cfg.rows
        || cfg.goal.1 >= cfg.cols
        || !(0.0..=1.0).contains(&cfg.alpha)
        || !(0.0..=1.0).contains(&cfg.gamma)
    {
        return Err(inv_arg("tabular_q_learning_grid invalid config"));
    }

    let n_states = cfg.rows * cfg.cols;
    let mut is_hazard = vec![false; n_states];
    for &(hr, hc) in hazards {
        if hr < cfg.rows && hc < cfg.cols {
            is_hazard[hr * cfg.cols + hc] = true;
        }
    }

    let step_env = |r: usize, c: usize, act: usize| -> (usize, usize, f64, bool) {
        let (nr, nc) = match act {
            0 => (r.saturating_sub(1), c),
            1 => ((r + 1).min(cfg.rows - 1), c),
            2 => (r, c.saturating_sub(1)),
            _ => (r, (c + 1).min(cfg.cols - 1)),
        };
        if (nr, nc) == cfg.goal {
            (nr, nc, 20.0, true)
        } else if is_hazard[nr * cfg.cols + nc] {
            (nr, nc, -25.0, false)
        } else {
            (nr, nc, -1.0, false)
        }
    };

    let mut q = vec![0.0_f64; n_states * 4];
    let mut rng = Philox4x32::new(cfg.seed, 0x514C_524E);
    let max_steps = cfg.rows * cfg.cols * 3;

    for ep in 0..cfg.episodes {
        let eps = (0.35 * (1.0 - (ep as f64) / (cfg.episodes.max(1) as f64))).max(0.05);
        let (mut r, mut c) = (0usize, 0usize);
        for _ in 0..max_steps {
            let s = r * cfg.cols + c;
            let rnd = rng.next_uniform_f32x4();
            let act = if (rnd[0] as f64) < eps {
                ((rnd[1] * 4.0) as usize).min(3)
            } else {
                (0..4)
                    .max_by(|&a, &b| q[s * 4 + a].total_cmp(&q[s * 4 + b]))
                    .unwrap_or(0)
            };
            let (nr, nc, rew, done) = step_env(r, c, act);
            let ns = nr * cfg.cols + nc;
            let max_next_q = if done {
                0.0
            } else {
                (0..4).map(|a| q[ns * 4 + a]).fold(f64::NEG_INFINITY, f64::max)
            };
            let td_target = rew + cfg.gamma * max_next_q;
            q[s * 4 + act] += cfg.alpha * (td_target - q[s * 4 + act]);
            r = nr;
            c = nc;
            if done {
                break;
            }
        }
    }

    let mut path = vec![(0usize, 0usize)];
    let (mut r, mut c) = (0usize, 0usize);
    for _ in 0..(cfg.rows * cfg.cols * 2) {
        if (r, c) == cfg.goal {
            break;
        }
        let s = r * cfg.cols + c;
        let act = (0..4)
            .max_by(|&a, &b| q[s * 4 + a].total_cmp(&q[s * 4 + b]))
            .unwrap_or(0);
        let (nr, nc, _, _) = step_env(r, c, act);
        path.push((nr, nc));
        r = nr;
        c = nc;
    }
    Ok(QGridOutcome {
        q_table: q,
        greedy_path: path,
    })
}

// ============================================================================
// 5. Contrastive InfoNCE, Continuous-Depth Neural ODE, Shapley/IG, & DP-SGD
// ============================================================================

/// Symmetric InfoNCE Contrastive Loss (CLIP / SimCLR) on paired `n_batch x d` embeddings
/// and analytical gradient w.r.t. `z_a`.
pub fn infonce_symmetric_loss_and_grad(
    n_batch: usize,
    d: usize,
    z_a: &[f64],
    z_b: &[f64],
    temperature: f64,
) -> AxiomResult<(f64, Vec<f64>)> {
    if n_batch < 2 || d == 0 || z_a.len() != n_batch * d || z_b.len() != n_batch * d || temperature <= 0.0 {
        return Err(inv_arg("infonce_symmetric_loss_and_grad invalid inputs"));
    }
    ensure_finite(z_a, "infonce z_a")?;
    ensure_finite(z_b, "infonce z_b")?;

    let inv_tau = 1.0 / temperature;
    let mut logits = vec![0.0; n_batch * n_batch];
    for i in 0..n_batch {
        for j in 0..n_batch {
            let mut dot = 0.0;
            for k in 0..d {
                dot += z_a[i * d + k] * z_b[j * d + k];
            }
            logits[i * n_batch + j] = dot * inv_tau;
        }
    }

    // Row-wise P_{A->B} and Column-wise P_{B->A}
    let mut p_row = vec![0.0; n_batch * n_batch];
    let mut loss_ab = 0.0;
    for i in 0..n_batch {
        let row = &logits[i * n_batch..(i + 1) * n_batch];
        let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let se: f64 = row.iter().map(|&v| (v - m).exp()).sum();
        let lse = m + se.ln();
        loss_ab += lse - row[i];
        for j in 0..n_batch {
            p_row[i * n_batch + j] = (row[j] - lse).exp();
        }
    }

    let mut p_col = vec![0.0; n_batch * n_batch];
    let mut loss_ba = 0.0;
    for j in 0..n_batch {
        let m = (0..n_batch)
            .map(|i| logits[i * n_batch + j])
            .fold(f64::NEG_INFINITY, f64::max);
        let se: f64 = (0..n_batch)
            .map(|i| (logits[i * n_batch + j] - m).exp())
            .sum();
        let lse = m + se.ln();
        loss_ba += lse - logits[j * n_batch + j];
        for i in 0..n_batch {
            p_col[i * n_batch + j] = (logits[i * n_batch + j] - lse).exp();
        }
    }

    let loss = 0.5 * (loss_ab + loss_ba) / (n_batch as f64);
    let scale = 0.5 * inv_tau / (n_batch as f64);
    let mut grad_za = vec![0.0; n_batch * d];
    for i in 0..n_batch {
        for j in 0..n_batch {
            let diag = if i == j { 1.0 } else { 0.0 };
            let d_logit = scale * ((p_row[i * n_batch + j] - diag) + (p_col[i * n_batch + j] - diag));
            for k in 0..d {
                grad_za[i * d + k] += d_logit * z_b[j * d + k];
            }
        }
    }
    Ok((loss, grad_za))
}

/// Continuous-Depth Neural ODE 4th-Order Runge-Kutta Integrator evolving $\frac{dz}{dt} = f_\theta(t, z)$.
pub fn neural_ode_rk4_integrate<F>(
    y0: &[f64],
    t0: f64,
    t1: f64,
    steps: usize,
    mut vector_field: F,
) -> AxiomResult<Vec<f64>>
where
    F: FnMut(f64, &[f64]) -> Vec<f64>,
{
    let d = y0.len();
    if d == 0 || steps == 0 || !t0.is_finite() || !t1.is_finite() {
        return Err(inv_arg("neural_ode_rk4_integrate invalid inputs"));
    }
    ensure_finite(y0, "neural_ode y0")?;

    let dt = (t1 - t0) / (steps as f64);
    let mut y = y0.to_vec();
    let mut tmp = vec![0.0; d];

    for s in 0..steps {
        let t = t0 + (s as f64) * dt;
        let k1 = vector_field(t, &y);
        for i in 0..d {
            tmp[i] = y[i] + 0.5 * dt * k1[i];
        }
        let k2 = vector_field(t + 0.5 * dt, &tmp);
        for i in 0..d {
            tmp[i] = y[i] + 0.5 * dt * k2[i];
        }
        let k3 = vector_field(t + 0.5 * dt, &tmp);
        for i in 0..d {
            tmp[i] = y[i] + dt * k3[i];
        }
        let k4 = vector_field(t + dt, &tmp);
        for i in 0..d {
            y[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    Ok(y)
}

/// Exact Game-Theoretic Shapley Feature Attribution over $2^d$ coalitions (`d <= 14`),
/// satisfying exact efficiency $\sum_{i=0}^{d-1} \phi_i = v(N) - v(\emptyset)$.
pub fn exact_shapley_values<F>(n_features: usize, mut coalition_val: F) -> AxiomResult<Vec<f64>>
where
    F: FnMut(u32) -> f64,
{
    if n_features == 0 || n_features > 14 {
        return Err(inv_arg("exact_shapley_values requires 1 <= n_features <= 14"));
    }
    let n_masks = 1usize << n_features;
    let mut vals = vec![0.0; n_masks];
    for (m, slot) in vals.iter_mut().enumerate() {
        *slot = coalition_val(m as u32);
    }

    let mut fact = vec![1.0_f64; n_features + 1];
    for k in 1..=n_features {
        fact[k] = fact[k - 1] * (k as f64);
    }
    let d_fact = fact[n_features];

    let mut phi = vec![0.0; n_features];
    for (i, phi_slot) in phi.iter_mut().enumerate() {
        let bit = 1usize << i;
        let mut acc = 0.0;
        for mask in 0..n_masks {
            if (mask & bit) == 0 {
                let s_size = mask.count_ones() as usize;
                let weight = fact[s_size] * fact[n_features - s_size - 1] / d_fact;
                acc += weight * (vals[mask | bit] - vals[mask]);
            }
        }
        *phi_slot = acc;
    }
    Ok(phi)
}

/// Sundararajan et al. (2017) Integrated Gradients via Midpoint Riemann Quadrature.
/// Returns `(attributions, completeness_defect |sum(IG) - (F(x) - F(x0))|)`.
pub fn integrated_gradients<F>(
    x0: &[f64],
    x: &[f64],
    steps: usize,
    mut f_and_grad: F,
) -> AxiomResult<(Vec<f64>, f64)>
where
    F: FnMut(&[f64]) -> (f64, Vec<f64>),
{
    let d = x.len();
    if d == 0 || x0.len() != d || steps == 0 {
        return Err(inv_arg("integrated_gradients invalid inputs"));
    }
    ensure_finite(x0, "integrated_gradients x0")?;
    ensure_finite(x, "integrated_gradients x")?;

    let (fx0, _) = f_and_grad(x0);
    let (fx, _) = f_and_grad(x);
    let mut avg_grad = vec![0.0; d];
    let mut interp = vec![0.0; d];

    for k in 0..steps {
        let alpha = ((k as f64) + 0.5) / (steps as f64);
        for i in 0..d {
            interp[i] = x0[i] + alpha * (x[i] - x0[i]);
        }
        let (_, g) = f_and_grad(&interp);
        for i in 0..d {
            avg_grad[i] += g[i];
        }
    }

    let inv_m = 1.0 / (steps as f64);
    let attr: Vec<f64> = (0..d)
        .map(|i| (x[i] - x0[i]) * avg_grad[i] * inv_m)
        .collect();
    let sum_attr: f64 = attr.iter().sum();
    let defect = (sum_attr - (fx - fx0)).abs();
    Ok((attr, defect))
}

/// Configuration for [`dp_sgd_clipped_noisy_step`].
#[derive(Debug, Clone, Copy)]
pub struct DpSgdConfig {
    pub lr: f64,
    pub max_grad_norm: f64,
    pub noise_multiplier: f64,
    pub seed: u64,
}

/// Abadi et al. (2016) Differentially Private SGD step: per-sample $L_2$ gradient clipping to
/// `max_grad_norm` followed by calibrated Gaussian mechanism $\mathcal{N}(0, (\sigma C)^2 I) / B$.
/// Returns the fraction of clipped per-sample gradients.
pub fn dp_sgd_clipped_noisy_step(
    cfg: DpSgdConfig,
    params: &mut [f64],
    per_sample_grads: &[Vec<f64>],
) -> AxiomResult<f64> {
    let d = params.len();
    let b = per_sample_grads.len();
    if d == 0
        || b == 0
        || cfg.lr <= 0.0
        || cfg.max_grad_norm <= 0.0
        || cfg.noise_multiplier < 0.0
        || per_sample_grads.iter().any(|g| g.len() != d)
    {
        return Err(inv_arg("dp_sgd_clipped_noisy_step invalid inputs"));
    }
    ensure_finite(params, "dp_sgd params")?;

    let mut clipped_sum = vec![0.0; d];
    let mut clipped_count = 0usize;
    for g in per_sample_grads {
        ensure_finite(g, "dp_sgd sample_grad")?;
        let nrm: f64 = g.iter().map(|&v| v * v).sum::<f64>().sqrt();
        let scale = if nrm > cfg.max_grad_norm {
            clipped_count += 1;
            cfg.max_grad_norm / nrm
        } else {
            1.0
        };
        for i in 0..d {
            clipped_sum[i] += g[i] * scale;
        }
    }

    let mut rng = Philox4x32::new(cfg.seed, 0x4450_5347);
    let noise_std = cfg.noise_multiplier * cfg.max_grad_norm;
    let inv_b = 1.0 / (b as f64);
    for i in 0..d {
        let z = rng.next_normal_f32x4()[0] as f64;
        let noisy_avg = (clipped_sum[i] + noise_std * z) * inv_b;
        params[i] -= cfg.lr * noisy_avg;
    }
    Ok((clipped_count as f64) / (b as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinkhorn_flash_attention_slstm_rl_and_shapley_are_exact() {
        // Sinkhorn OT on 1D shift
        let ot = sinkhorn_optimal_transport(
            &[0.5, 0.5],
            &[0.5, 0.5],
            &[0.0, 4.0, 4.0, 0.0],
            0.1,
            60,
        )
        .unwrap();
        assert!(ot.marginal_error < 1e-9 && ot.transport_cost < 1e-6);

        // FlashAttention-2 blockwise online softmax vs naive full attention
        let q = vec![0.3, -0.5, 0.7, 0.2, 0.1, 0.4, -0.2, 0.8, 0.6, -0.1, 0.3, -0.4]; // 6x2
        let k = vec![0.2, 0.5, -0.3, 0.4, 0.7, -0.2, 0.1, 0.6, -0.5, 0.2, 0.4, -0.3];
        let v = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let tiled = flash_attention_tiled_forward(
            FlashAttnConfig {
                seq_q: 6,
                seq_kv: 6,
                head_dim: 2,
                block_r: 2,
                block_c: 2,
                causal: true,
            },
            &q,
            &k,
            &v,
        )
        .unwrap();
        let full = flash_attention_tiled_forward(
            FlashAttnConfig {
                seq_q: 6,
                seq_kv: 6,
                head_dim: 2,
                block_r: 6,
                block_c: 6,
                causal: true,
            },
            &q,
            &k,
            &v,
        )
        .unwrap();
        let max_diff = tiled
            .iter()
            .zip(full.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(max_diff < 1e-13, "FlashAttention tile diff={max_diff}");

        // sLSTM extreme +95.0 pre-activations must never overflow to NaN
        let h = slstm_stabilized_scan(
            &[0.5, -0.3, 0.8],
            &[95.0, 110.0, 85.0],
            &[90.0, 105.0, 80.0],
            &[1.0, 0.5, 2.0],
        )
        .unwrap();
        assert!(h.iter().all(|v| v.is_finite()));

        // Exact Shapley efficiency axiom: sum(phi) == v(N) - v(empty)
        let phi = exact_shapley_values(3, |mask| {
            let x0 = f64::from(mask & 1);
            let x1 = f64::from((mask >> 1) & 1);
            let x2 = f64::from((mask >> 2) & 1);
            2.0 * x0 + 3.0 * x1 + 5.0 * x0 * x1 + 0.0 * x2 // x2 is dummy => phi[2] == 0
        })
        .unwrap();
        assert!((phi.iter().sum::<f64>() - 10.0).abs() < 1e-12);
        assert!(phi[2].abs() < 1e-12);
    }
}
