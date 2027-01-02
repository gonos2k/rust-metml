//! Optimizers (`AdamW`, `Muon` via tall/wide-adaptive Newton-Schulz), Cosine LR schedule,
//! LoRA, and GRPO post-training.

use metml_core::{AxiomResult, Philox4x32};
use metml_hal::matmul_f32;
use metml_tensor::{Finite, Tensor};

/// Cosine learning-rate schedule with linear warmup.
pub fn cosine_lr(step: usize, warmup: usize, total: usize, max_lr: f32, min_lr: f32) -> f32 {
    if step < warmup {
        return max_lr * ((step + 1) as f32) / (warmup.max(1) as f32);
    }
    let progress =
        ((step - warmup) as f32 / (total.saturating_sub(warmup).max(1) as f32)).clamp(0.0, 1.0);
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (core::f32::consts::PI * progress).cos())
}

/// Global L2 gradient norm clipping; returns the pre-clip L2 norm.
pub fn clip_grad_norm(grads: &mut [&mut [f32]], max_norm: f32) -> f32 {
    let mut sq = 0.0f64;
    for g in grads.iter() {
        for &v in g.iter() {
            if !v.is_finite() {
                return f32::NAN;
            }
            sq += (v as f64) * (v as f64);
        }
    }
    let norm64 = sq.sqrt();
    if max_norm.is_finite() && max_norm > 0.0 && norm64 > (max_norm as f64) {
        let scale = (max_norm as f64) / norm64;
        for g in grads.iter_mut() {
            for v in g.iter_mut() {
                *v = ((*v as f64) * scale) as f32;
            }
        }
    }
    norm64.min(f32::MAX as f64) as f32
}

/// Decoupled AdamW optimizer.
#[derive(Debug, Clone)]
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    step_count: u32,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl AdamW {
    pub fn new(param_sizes: &[usize], lr: f32, weight_decay: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay,
            step_count: 0,
            m: param_sizes.iter().map(|&n| vec![0.0; n]).collect(),
            v: param_sizes.iter().map(|&n| vec![0.0; n]).collect(),
        }
    }

    pub fn step(&mut self, params: &mut [&mut [f32]], grads: &[&[f32]], lr_override: Option<f32>) {
        assert_eq!(params.len(), self.m.len(), "AdamW parameter group count mismatch");
        assert_eq!(grads.len(), self.m.len(), "AdamW gradient group count mismatch");
        for (idx, (p_slice, g_slice)) in params.iter().zip(grads.iter()).enumerate() {
            assert_eq!(p_slice.len(), self.m[idx].len(), "AdamW param[{idx}] length mismatch");
            assert_eq!(g_slice.len(), p_slice.len(), "AdamW grad[{idx}] length mismatch");
            if g_slice.iter().any(|g| !g.is_finite()) {
                // Skip entire step cleanly without corrupting running moments if any grad overflowed
                return;
            }
        }

        self.step_count = self.step_count.saturating_add(1);
        let lr = lr_override.unwrap_or(self.lr);
        let bc1 = (1.0 - self.beta1.powi(self.step_count as i32)).max(1e-12);
        let bc2 = (1.0 - self.beta2.powi(self.step_count as i32)).max(1e-12);

        for (idx, (p_slice, g_slice)) in params.iter_mut().zip(grads.iter()).enumerate() {
            let m = &mut self.m[idx];
            let v = &mut self.v[idx];
            for i in 0..p_slice.len() {
                let g = g_slice[i];
                m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * g;
                v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * g * g;
                let m_hat = m[i] / bc1;
                let v_hat = v[i] / bc2;
                p_slice[i] -=
                    lr * (m_hat / (v_hat.sqrt() + self.eps) + self.weight_decay * p_slice[i]);
            }
        }
    }
}

/// Muon Optimizer: Momentum Orthogonalized by 5-step Newton-Schulz iteration for 2D weight matrices.
///
/// Automatically chooses the smaller Gram dimension (`min(rows, cols) x min(rows, cols)`) inside
/// Newton-Schulz so tall matrices (`rows >> cols`, e.g. `[vocab, d_model]`) require only $O(\text{cols}^2)$
/// scratch memory instead of $O(\text{rows}^2)$ (`[H-DL-04]` fix).
#[derive(Debug, Clone)]
pub struct Muon {
    pub lr: f32,
    pub momentum: f32,
    pub ns_steps: usize,
    pub nesterov: bool,
    pub weight_decay: f32,
    rows: usize,
    cols: usize,
    buf: Vec<f32>,
}

impl Muon {
    pub fn new(rows: usize, cols: usize, lr: f32) -> Self {
        assert!(
            rows > 0 && cols > 0,
            "Muon requires non-empty 2D matrix dimensions (got {rows}x{cols})"
        );
        let n = rows.checked_mul(cols).expect("Muon matrix size overflow");
        Self {
            lr,
            momentum: 0.95,
            ns_steps: 5,
            nesterov: true,
            weight_decay: 0.0,
            rows,
            cols,
            buf: vec![0.0; n],
        }
    }

    /// Apply one orthogonalized Muon update to a 2D weight matrix `[rows, cols]`.
    pub fn step_2d(&mut self, param: &mut [f32], grad: &[f32], rows: usize, cols: usize) {
        assert_eq!(rows, self.rows, "Muon rows mismatch");
        assert_eq!(cols, self.cols, "Muon cols mismatch");
        let n = rows * cols;
        assert_eq!(param.len(), n, "Muon param slice length mismatch");
        assert_eq!(grad.len(), n, "Muon grad slice length mismatch");
        if grad.iter().any(|g| !g.is_finite()) {
            return;
        }

        let mut g_eff = vec![0.0f32; n];
        for i in 0..n {
            self.buf[i] = self.momentum * self.buf[i] + grad[i];
            g_eff[i] = if self.nesterov {
                grad[i] + self.momentum * self.buf[i]
            } else {
                self.buf[i]
            };
        }
        let ortho = newton_schulz_orthogonalize(&g_eff, rows, cols, self.ns_steps);
        let scale = self.lr * ((rows.max(cols) as f32) / (rows.min(cols).max(1) as f32)).sqrt();
        let wd = self.lr * self.weight_decay;
        for i in 0..n {
            param[i] = param[i] * (1.0 - wd) - scale * ortho[i];
        }
    }
}

/// Quintic Newton-Schulz polar-factor iteration using the smaller Gram matrix:
/// - When `rows <= cols`: `A = X X^T` (`[rows, rows]`), `X_{k+1} = a X + (b A + c A^2) X`
/// - When `rows > cols` : `A = X^T X` (`[cols, cols]`), `X_{k+1} = a X + X (b A + c A^2)`
fn newton_schulz_orthogonalize(g: &[f32], rows: usize, cols: usize, steps: usize) -> Vec<f32> {
    let norm = g
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt() as f32;
    if !norm.is_finite() || norm < 1e-12 {
        return vec![0.0; g.len()];
    }
    let mut x: Vec<f32> = g.iter().map(|&v| v / norm).collect();
    // Standard Muon quintic coefficients (Jordan et al.)
    const A_C: f32 = 3.4445;
    const B_C: f32 = -4.7750;
    const C_C: f32 = 2.0315;

    let mut xt = vec![0.0f32; cols * rows];
    let min_d = rows.min(cols);
    let mut a = vec![0.0f32; min_d * min_d];
    let mut a2 = vec![0.0f32; min_d * min_d];
    let mut b_mat = vec![0.0f32; min_d * min_d];
    let mut prod = vec![0.0f32; rows * cols];

    for _ in 0..steps {
        for r in 0..rows {
            for c in 0..cols {
                xt[c * rows + r] = x[r * cols + c];
            }
        }
        if rows <= cols {
            // Wide / square: A = X @ X^T ([rows, rows])
            matmul_f32(&x, &xt, &mut a, rows, cols, rows);
            matmul_f32(&a, &a, &mut a2, rows, rows, rows);
            for i in 0..rows * rows {
                b_mat[i] = B_C * a[i] + C_C * a2[i];
            }
            matmul_f32(&b_mat, &x, &mut prod, rows, rows, cols);
        } else {
            // Tall: A = X^T @ X ([cols, cols]) -> avoids O(rows^2) allocation!
            matmul_f32(&xt, &x, &mut a, cols, rows, cols);
            matmul_f32(&a, &a, &mut a2, cols, cols, cols);
            for i in 0..cols * cols {
                b_mat[i] = B_C * a[i] + C_C * a2[i];
            }
            matmul_f32(&x, &b_mat, &mut prod, rows, cols, cols);
        }
        for i in 0..x.len() {
            x[i] = A_C * x[i] + prod[i];
        }
    }
    x
}

/// Low-Rank Adaptation (`LoRA`) adapter: `delta_y = (alpha / rank) * (x @ A) @ B`.
#[derive(Debug, Clone)]
pub struct LoRAAdapter {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub alpha: f32,
    pub a: Tensor<Finite>, // [in_dim, rank]
    pub b: Tensor<Finite>, // [rank, out_dim] initialized to 0 so delta = 0 at step 0
}

impl LoRAAdapter {
    pub fn new(in_dim: usize, out_dim: usize, rank: usize, alpha: f32, rng: &Philox4x32) -> Self {
        assert!(
            in_dim > 0 && out_dim > 0 && rank > 0,
            "LoRAAdapter requires positive in_dim, out_dim, and rank"
        );
        let a = Tensor::randn(vec![in_dim, rank], 0.0, (1.0 / rank as f32).sqrt(), rng);
        let b = Tensor::zeros(vec![rank, out_dim]);
        Self {
            in_dim,
            out_dim,
            rank,
            alpha,
            a,
            b,
        }
    }

    pub fn forward_delta(&self, x: &Tensor<Finite>) -> AxiomResult<Tensor<Finite>> {
        let h = x.matmul(&self.a)?;
        let out = h.matmul(&self.b)?;
        out.scale(self.alpha / self.rank as f32)
    }
}

/// Group Relative Policy Optimization (GRPO) configuration for local-LLM RL post-training.
#[derive(Debug, Clone, Copy)]
pub struct GrpoConfig {
    pub clip_eps: f32,
    pub kl_beta: f32,
}

impl Default for GrpoConfig {
    fn default() -> Self {
        Self {
            clip_eps: 0.2,
            kl_beta: 0.04,
        }
    }
}

/// Output of a GRPO group objective evaluation.
#[derive(Debug, Clone)]
pub struct GrpoOutcome {
    pub loss: f32,
    pub mean_kl: f32,
    pub advantages: Vec<f32>,
    pub clipped_fraction: f32,
}

/// Compute GRPO group-normalized advantages, clipped policy surrogate loss, and Schulman unbiased KL.
pub fn grpo_step(
    policy_logprobs: &[f32],
    old_logprobs: &[f32],
    ref_logprobs: &[f32],
    rewards: &[f32],
    cfg: GrpoConfig,
) -> GrpoOutcome {
    assert_eq!(policy_logprobs.len(), rewards.len());
    assert_eq!(old_logprobs.len(), rewards.len());
    assert_eq!(ref_logprobs.len(), rewards.len());
    if rewards.is_empty() {
        return GrpoOutcome {
            loss: 0.0,
            mean_kl: 0.0,
            advantages: Vec::new(),
            clipped_fraction: 0.0,
        };
    }

    let g = rewards.len();
    let mean_r = rewards.iter().sum::<f32>() / g as f32;
    let var_r = rewards
        .iter()
        .map(|&r| (r - mean_r) * (r - mean_r))
        .sum::<f32>()
        / g as f32;
    let std_r = var_r.sqrt().max(1e-6);
    let advantages: Vec<f32> = rewards.iter().map(|&r| (r - mean_r) / std_r).collect();

    let eps = if cfg.clip_eps.is_finite() {
        cfg.clip_eps.max(0.0)
    } else {
        0.0
    };
    let mut loss_acc = 0.0f32;
    let mut kl_acc = 0.0f32;
    let mut clipped = 0usize;

    for i in 0..rewards.len() {
        let ratio = (policy_logprobs[i] - old_logprobs[i]).clamp(-20.0, 20.0).exp();
        let clipped_ratio = ratio.clamp(1.0 - eps, 1.0 + eps);
        if (ratio - clipped_ratio).abs() > 1e-7 {
            clipped += 1;
        }
        let adv = advantages[i];
        let surr = (ratio * adv).min(clipped_ratio * adv);
        // Unbiased non-negative KL estimator: exp(ref - pi) - (ref - pi) - 1
        let log_diff = (ref_logprobs[i] - policy_logprobs[i]).clamp(-20.0, 20.0);
        let kl = log_diff.exp() - log_diff - 1.0;
        kl_acc += kl;
        loss_acc += -(surr - cfg.kl_beta * kl);
    }

    GrpoOutcome {
        loss: loss_acc / g as f32,
        mean_kl: kl_acc / g as f32,
        advantages,
        clipped_fraction: clipped as f32 / g as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muon_tall_and_wide_transpose_equivalence_and_grpo() {
        // Verify tall [8, 3] Newton-Schulz equals transposed wide [3, 8] Newton-Schulz!
        let g_tall: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.37).sin()).collect();
        let mut g_wide = vec![0.0f32; 24];
        for r in 0..8 {
            for c in 0..3 {
                g_wide[c * 8 + r] = g_tall[r * 3 + c];
            }
        }
        let o_tall = newton_schulz_orthogonalize(&g_tall, 8, 3, 5);
        let o_wide = newton_schulz_orthogonalize(&g_wide, 3, 8, 5);
        for r in 0..8 {
            for c in 0..3 {
                assert!(
                    (o_tall[r * 3 + c] - o_wide[c * 8 + r]).abs() < 1e-5,
                    "tall vs wide Newton-Schulz mismatch at ({r}, {c})"
                );
            }
        }

        // Also test a very tall [4096, 4] matrix (would allocate 67 MB * 3 under O(rows^2), now 64 bytes!)
        let mut muon_tall = Muon::new(4096, 4, 0.05);
        let mut w_tall = vec![0.01f32; 4096 * 4];
        let g_big: Vec<f32> = (0..4096 * 4).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
        muon_tall.step_2d(&mut w_tall, &g_big, 4096, 4);
        assert!(w_tall.iter().all(|v| v.is_finite()));

        let res = grpo_step(
            &[-1.0, -1.2, -0.8, -1.5],
            &[-1.05, -1.15, -0.85, -1.4],
            &[-1.0, -1.1, -0.9, -1.3],
            &[1.0, 0.0, 1.0, 0.0],
            GrpoConfig::default(),
        );
        assert!(res.loss.is_finite());
        assert!(res.mean_kl >= 0.0);
        assert!(res.advantages[0] > 0.0 && res.advantages[1] < 0.0);
    }

    #[test]
    fn adversarial_clip_grad_norm_f32_overflow_and_grpo_nan_clip_eps() {
        // [II-M04] L2 norm of [3e38_f32; 20] is ~1.34e39 > f32::MAX, must still clip to max_norm = 1.0
        let mut g_huge = [3e38_f32; 20];
        let pre_norm = clip_grad_norm(&mut [&mut g_huge[..]], 1.0);
        assert!(pre_norm.is_finite() && pre_norm > 1.0);
        let post_norm = g_huge
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        assert!(
            (post_norm - 1.0).abs() < 1e-5,
            "post-clip norm must be ~1.0, got {post_norm}"
        );

        // [II-C05] grpo_step must never panic on NaN, negative, or Infinite clip_eps
        for bad_eps in [f32::NAN, -0.25, f32::INFINITY] {
            let out = grpo_step(
                &[-0.8, -1.4],
                &[-1.0, -1.2],
                &[-0.9, -1.3],
                &[1.0, 0.0],
                GrpoConfig {
                    clip_eps: bad_eps,
                    kl_beta: 0.04,
                },
            );
            assert!(out.loss.is_finite());
        }
    }
}
