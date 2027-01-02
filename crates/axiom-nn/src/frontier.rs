//! Frontier 2025-2027 Deep Learning & Scientific AI building blocks (`#![forbid(unsafe_code)]`):
//! - **Multi-Head Latent Attention (`MlaAttention`)**: DeepSeek-V2/V3 low-rank joint KV cache compression
//! - **Aux-Loss-Free Mixture-of-Experts (`AuxFreeMoE`)**: DeepSeek-V3 dynamic bias-balanced sparse routing
//! - **Selective State-Space Model (`SelectiveSsm`)**: Mamba-2 input-selective linear recurrence
//! - **Gated DeltaNet (`GatedDeltaNet`)**: Fast-weight gated delta-rule linear attention
//! - **Differential Attention (`DiffAttention`)**: Dual-softmax common-mode attention noise cancellation
//! - **Titans Test-Time Neural Memory (`TitansNeuralMemory`)**: Surprise-driven online inference-time memorization
//! - **Rectified Flow Matcher (`RectifiedFlowMatcher`)**: Optimal-Transport straight-path Flow Matching + Heun ODE sampler
//! - **DiT AdaLN-Zero Block (`DiTBlockAdaLnZero`)**: Identity-initialized adaptive conditioning block for diffusion/flow models
//! - **Kolmogorov-Arnold Spline Layer (`KanSplineLayer`)**: Learnable edge basis functions for scientific law discovery
//! - **GraphCast-Style Mesh GNN (`GraphMeshLayer`)** & **2D Patch ViT Tokenizer (`PatchEmbed2D`)**
//! - **Speculative Decoding Verifier (`speculative_verify_step`)** & **DPO / SimPO Alignment Losses**

use axiom_core::{AxiomError, AxiomResult, Philox4x32};
use axiom_hal::{matmul_f32, softmax_row_f32};

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn init_normal(len: usize, fan_in: usize, rng: &Philox4x32, stream: u64) -> Vec<f32> {
    let mut v = vec![0.0f32; len];
    let std = (1.0 / (fan_in.max(1) as f32)).sqrt() * 0.5;
    rng.split(stream).fill_normal_indexed(&mut v, 0.0, std);
    v
}

/// DeepSeek-V2/V3 style Multi-Head Latent Attention (MLA) compressing KV states into `d_latent << 2 * d_model`.
#[derive(Debug, Clone)]
pub struct MlaAttention {
    pub d_model: usize,
    pub n_heads: usize,
    pub d_latent: usize,
    wq: Vec<f32>,   // [d_model, d_model]
    w_dkv: Vec<f32>, // [d_model, d_latent] (compressed KV cache representation!)
    w_uk: Vec<f32>, // [d_latent, d_model]
    w_uv: Vec<f32>, // [d_latent, d_model]
    wo: Vec<f32>,   // [d_model, d_model]
}

impl MlaAttention {
    pub fn new(d_model: usize, n_heads: usize, d_latent: usize, seed: u64) -> AxiomResult<Self> {
        if d_model == 0 || n_heads == 0 || !d_model.is_multiple_of(n_heads) || d_latent == 0 {
            return Err(AxiomError::InvalidArgument(
                "MlaAttention requires d_model divisible by n_heads and d_latent > 0".to_string(),
            ));
        }
        let rng = Philox4x32::new(seed, 0);
        Ok(Self {
            d_model,
            n_heads,
            d_latent,
            wq: init_normal(d_model * d_model, d_model, &rng, 1),
            w_dkv: init_normal(d_model * d_latent, d_model, &rng, 2),
            w_uk: init_normal(d_latent * d_model, d_latent, &rng, 3),
            w_uv: init_normal(d_latent * d_model, d_latent, &rng, 4),
            wo: init_normal(d_model * d_model, d_model, &rng, 5),
        })
    }

    /// Ratio of standard full MHA KV cache (`2 * d_model`) to compressed MLA latent cache (`d_latent`).
    pub fn kv_cache_compression_ratio(&self) -> f32 {
        (2 * self.d_model) as f32 / (self.d_latent as f32)
    }

    /// Compress sequence `[seq_len, d_model]` into latent KV cache `[seq_len, d_latent]` and compute causal MLA output.
    pub fn forward_causal(&self, x: &[f32], seq_len: usize) -> AxiomResult<(Vec<f32>, Vec<f32>)> {
        if x.len() != seq_len * self.d_model {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![seq_len, self.d_model],
                actual: vec![x.len()],
            });
        }
        let d = self.d_model;
        let dl = self.d_latent;
        let hd = d / self.n_heads;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut q = vec![0.0f32; seq_len * d];
        let mut c_kv = vec![0.0f32; seq_len * dl];
        let mut k = vec![0.0f32; seq_len * d];
        let mut v = vec![0.0f32; seq_len * d];
        matmul_f32(x, &self.wq, &mut q, seq_len, d, d);
        matmul_f32(x, &self.w_dkv, &mut c_kv, seq_len, d, dl);
        matmul_f32(&c_kv, &self.w_uk, &mut k, seq_len, dl, d);
        matmul_f32(&c_kv, &self.w_uv, &mut v, seq_len, dl, d);

        let mut ctx = vec![0.0f32; seq_len * d];
        for h in 0..self.n_heads {
            let h_off = h * hd;
            for t in 0..seq_len {
                let mut scores = vec![f32::NEG_INFINITY; seq_len];
                for s in 0..=t {
                    let mut dot = 0.0f32;
                    for j in 0..hd {
                        dot += q[t * d + h_off + j] * k[s * d + h_off + j];
                    }
                    scores[s] = dot * scale;
                }
                let mut probs = vec![0.0f32; seq_len];
                softmax_row_f32(&scores, &mut probs);
                for s in 0..=t {
                    let p = probs[s];
                    for j in 0..hd {
                        ctx[t * d + h_off + j] += p * v[s * d + h_off + j];
                    }
                }
            }
        }

        let mut out = vec![0.0f32; seq_len * d];
        matmul_f32(&ctx, &self.wo, &mut out, seq_len, d, d);
        Ok((out, c_kv))
    }
}

/// DeepSeek-V3 style Auxiliary-Loss-Free Mixture-of-Experts with dynamic routing bias balancing.
#[derive(Debug, Clone)]
pub struct AuxFreeMoE {
    pub d_model: usize,
    pub d_expert: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub router_w: Vec<f32>,     // [d_model, n_experts]
    pub routing_bias: Vec<f32>, // [n_experts] adjusted without aux loss!
    shared_w1: Vec<f32>,        // [d_model, d_expert]
    shared_w2: Vec<f32>,        // [d_expert, d_model]
    experts_w1: Vec<Vec<f32>>,
    experts_w2: Vec<Vec<f32>>,
}

impl AuxFreeMoE {
    pub fn new(
        d_model: usize,
        d_expert: usize,
        n_experts: usize,
        top_k: usize,
        seed: u64,
    ) -> AxiomResult<Self> {
        if d_model == 0 || d_expert == 0 || n_experts == 0 || top_k == 0 || top_k > n_experts {
            return Err(AxiomError::InvalidArgument(
                "invalid AuxFreeMoE configuration".to_string(),
            ));
        }
        let rng = Philox4x32::new(seed, 0);
        let mut experts_w1 = Vec::with_capacity(n_experts);
        let mut experts_w2 = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let s = 10 + (e as u64) * 2;
            experts_w1.push(init_normal(d_model * d_expert, d_model, &rng, s));
            experts_w2.push(init_normal(d_expert * d_model, d_expert, &rng, s + 1));
        }
        Ok(Self {
            d_model,
            d_expert,
            n_experts,
            top_k,
            router_w: init_normal(d_model * n_experts, d_model, &rng, 1),
            routing_bias: vec![0.0; n_experts],
            shared_w1: init_normal(d_model * d_expert, d_model, &rng, 2),
            shared_w2: init_normal(d_expert * d_model, d_expert, &rng, 3),
            experts_w1,
            experts_w2,
        })
    }

    fn run_mlp(x_tok: &[f32], w1: &[f32], w2: &[f32], d_in: usize, d_hid: usize) -> Vec<f32> {
        let mut h = vec![0.0f32; d_hid];
        matmul_f32(x_tok, w1, &mut h, 1, d_in, d_hid);
        for v in &mut h {
            *v = silu(*v);
        }
        let mut y = vec![0.0f32; d_in];
        matmul_f32(&h, w2, &mut y, 1, d_hid, d_in);
        y
    }

    /// Forward tokens `[n_tokens, d_model]`, returning `(outputs, per_expert_token_counts)`.
    pub fn forward(&self, x: &[f32], n_tokens: usize) -> AxiomResult<(Vec<f32>, Vec<usize>)> {
        if x.len() != n_tokens * self.d_model {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![n_tokens, self.d_model],
                actual: vec![x.len()],
            });
        }
        let mut logits = vec![0.0f32; n_tokens * self.n_experts];
        matmul_f32(x, &self.router_w, &mut logits, n_tokens, self.d_model, self.n_experts);

        let mut out = vec![0.0f32; x.len()];
        let mut counts = vec![0usize; self.n_experts];

        for t in 0..n_tokens {
            let x_tok = &x[t * self.d_model..(t + 1) * self.d_model];
            let l_tok = &logits[t * self.n_experts..(t + 1) * self.n_experts];

            // Selection uses affinity + dynamic load-balancing bias; gating weight uses pure affinity!
            let mut ranked: Vec<(usize, f32, f32)> = (0..self.n_experts)
                .map(|e| {
                    let aff = sigmoid(l_tok[e]);
                    (e, aff + self.routing_bias[e], aff)
                })
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

            let chosen = &ranked[..self.top_k];
            let gate_sum: f32 = chosen.iter().map(|c| c.2).sum::<f32>().max(1e-8);

            let mut y_tok = Self::run_mlp(
                x_tok,
                &self.shared_w1,
                &self.shared_w2,
                self.d_model,
                self.d_expert,
            );
            for &(eid, _, aff) in chosen {
                counts[eid] += 1;
                let weight = aff / gate_sum;
                let ey = Self::run_mlp(
                    x_tok,
                    &self.experts_w1[eid],
                    &self.experts_w2[eid],
                    self.d_model,
                    self.d_expert,
                );
                for j in 0..self.d_model {
                    y_tok[j] += weight * ey[j];
                }
            }
            out[t * self.d_model..(t + 1) * self.d_model].copy_from_slice(&y_tok);
        }
        Ok((out, counts))
    }

    /// Aux-loss-free bias update: nudge under-utilized experts up and over-utilized experts down.
    pub fn update_load_balance_bias(&mut self, counts: &[usize], bias_lr: f32) {
        let total: usize = counts.iter().sum();
        let target = (total as f32) / (self.n_experts as f32);
        for (b, &c) in self.routing_bias.iter_mut().zip(counts.iter()) {
            let diff = target - (c as f32);
            if diff > 0.0 {
                *b += bias_lr;
            } else if diff < 0.0 {
                *b -= bias_lr;
            }
        }
    }
}

/// Mamba-2 style Selective State-Space Model (`SelectiveSsm`) for `O(L)` sequence modeling.
#[derive(Debug, Clone)]
pub struct SelectiveSsm {
    pub d_model: usize,
    pub d_state: usize,
    w_dt: Vec<f32>,   // [d_model]
    b_dt: f32,
    a_log: Vec<f32>,  // [d_state] -> A_n = -exp(a_log[n]) < 0
    w_b: Vec<f32>,    // [d_model, d_state]
    w_c: Vec<f32>,    // [d_model, d_state]
    d_skip: Vec<f32>, // [d_model]
}

impl SelectiveSsm {
    pub fn new(d_model: usize, d_state: usize, seed: u64) -> Self {
        let rng = Philox4x32::new(seed, 0);
        Self {
            d_model,
            d_state,
            w_dt: init_normal(d_model, d_model, &rng, 1),
            b_dt: -1.0,
            a_log: (0..d_state).map(|n| ((n + 1) as f32).ln()).collect(),
            w_b: init_normal(d_model * d_state, d_model, &rng, 2),
            w_c: init_normal(d_model * d_state, d_model, &rng, 3),
            d_skip: vec![1.0; d_model],
        }
    }

    /// Run `O(L * d_model * d_state)` selective scan over `[seq_len, d_model]`.
    pub fn forward(&self, x: &[f32], seq_len: usize) -> AxiomResult<Vec<f32>> {
        if x.len() != seq_len * self.d_model {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![seq_len, self.d_model],
                actual: vec![x.len()],
            });
        }
        let mut h = vec![0.0f32; self.d_model * self.d_state];
        let mut out = vec![0.0f32; seq_len * self.d_model];
        let a_neg: Vec<f32> = self.a_log.iter().map(|v| -v.exp()).collect();

        for t in 0..seq_len {
            let xt = &x[t * self.d_model..(t + 1) * self.d_model];
            let dt_raw: f32 = xt
                .iter()
                .zip(self.w_dt.iter())
                .map(|(a, b)| a * b)
                .sum::<f32>()
                + self.b_dt;
            let dt = softplus(dt_raw).clamp(1e-4, 2.0);

            let mut bt = vec![0.0f32; self.d_state];
            let mut ct = vec![0.0f32; self.d_state];
            matmul_f32(xt, &self.w_b, &mut bt, 1, self.d_model, self.d_state);
            matmul_f32(xt, &self.w_c, &mut ct, 1, self.d_model, self.d_state);

            for d in 0..self.d_model {
                let mut yd = self.d_skip[d] * xt[d];
                for n in 0..self.d_state {
                    let decay = (dt * a_neg[n]).exp();
                    let idx = d * self.d_state + n;
                    h[idx] = decay * h[idx] + (dt * bt[n]) * xt[d];
                    yd += ct[n] * h[idx];
                }
                out[t * self.d_model + d] = yd;
            }
        }
        Ok(out)
    }
}

/// Gated DeltaNet Linear Attention (`S_t = alpha_t S_{t-1}(I - beta_t k_t k_t^T) + beta_t v_t k_t^T`).
#[derive(Debug, Clone)]
pub struct GatedDeltaNet {
    pub dim: usize,
    state: Vec<f32>, // [dim, dim] fast-weight associative matrix
}

impl GatedDeltaNet {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            state: vec![0.0; dim * dim],
        }
    }

    pub fn reset(&mut self) {
        self.state.fill(0.0);
    }

    fn normalize_key(k: &[f32]) -> Vec<f32> {
        let norm = k.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
        k.iter().map(|x| x / norm).collect()
    }

    /// Write/update `(key, value)` with forget factor `alpha in (0, 1]` and delta rate `beta in (0, 1]`,
    /// then query `q` from the updated fast-weight memory `S_t`.
    pub fn step(&mut self, q: &[f32], k: &[f32], v: &[f32], alpha: f32, beta: f32) -> Vec<f32> {
        let d = self.dim;
        assert_eq!(q.len(), d);
        assert_eq!(k.len(), d);
        assert_eq!(v.len(), d);
        let kn = Self::normalize_key(k);

        // Compute recalled `r = alpha * S_{t-1} * k_hat`
        let mut recalled = vec![0.0f32; d];
        for i in 0..d {
            let mut s = 0.0;
            for j in 0..d {
                self.state[i * d + j] *= alpha;
                s += self.state[i * d + j] * kn[j];
            }
            recalled[i] = s;
        }
        // Delta rule update: S_t = alpha * S_{t-1} + beta * (v - recalled) * k_hat^T
        for i in 0..d {
            let err = v[i] - recalled[i];
            for j in 0..d {
                self.state[i * d + j] += beta * err * kn[j];
            }
        }
        self.query(q)
    }

    /// Query current fast-weight associative state `o = S * q_hat`.
    pub fn query(&self, q: &[f32]) -> Vec<f32> {
        let d = self.dim;
        let qn = Self::normalize_key(q);
        let mut out = vec![0.0f32; d];
        for i in 0..d {
            let mut acc = 0.0;
            for j in 0..d {
                acc += self.state[i * d + j] * qn[j];
            }
            out[i] = acc;
        }
        out
    }
}

/// Differential Transformer Attention (`DiffAttn = (softmax(Q1 K1^T / sqrt(d)) - lambda * softmax(Q2 K2^T / sqrt(d))) V`).
pub fn differential_attention(
    qk1: (&[f32], &[f32]),
    qk2: (&[f32], &[f32]),
    v: &[f32],
    seq_len: usize,
    head_dim: usize,
    lambda_cancel: f32,
) -> AxiomResult<(Vec<f32>, Vec<f32>)> {
    let (q1, k1) = qk1;
    let (q2, k2) = qk2;
    let expected = seq_len * head_dim;
    if q1.len() != expected
        || k1.len() != expected
        || q2.len() != expected
        || k2.len() != expected
        || v.len() != expected
    {
        return Err(AxiomError::ShapeMismatch {
            expected: vec![seq_len, head_dim],
            actual: vec![q1.len()],
        });
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; expected];
    let mut diff_weights = vec![0.0f32; seq_len * seq_len];

    for t in 0..seq_len {
        let mut s1 = vec![0.0f32; seq_len];
        let mut s2 = vec![0.0f32; seq_len];
        for s in 0..seq_len {
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            for j in 0..head_dim {
                d1 += q1[t * head_dim + j] * k1[s * head_dim + j];
                d2 += q2[t * head_dim + j] * k2[s * head_dim + j];
            }
            s1[s] = d1 * scale;
            s2[s] = d2 * scale;
        }
        let mut p1 = vec![0.0f32; seq_len];
        let mut p2 = vec![0.0f32; seq_len];
        softmax_row_f32(&s1, &mut p1);
        softmax_row_f32(&s2, &mut p2);

        for s in 0..seq_len {
            let w = p1[s] - lambda_cancel * p2[s];
            diff_weights[t * seq_len + s] = w;
            for j in 0..head_dim {
                out[t * head_dim + j] += w * v[s * head_dim + j];
            }
        }
    }
    Ok((out, diff_weights))
}

/// Titans Test-Time Memorization Module updating neural memory `M_t` via surprise momentum at inference time.
#[derive(Debug, Clone)]
pub struct TitansNeuralMemory {
    pub dim: usize,
    pub memory: Vec<f32>,   // [dim, dim]
    pub surprise: Vec<f32>, // [dim, dim] momentum of gradient surprise
}

impl TitansNeuralMemory {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            memory: vec![0.0; dim * dim],
            surprise: vec![0.0; dim * dim],
        }
    }

    /// Perform one inference-time surprise memorization update on `(key, value)` and return scalar surprise `||M k - v||^2`.
    pub fn memorize_step(
        &mut self,
        key: &[f32],
        value: &[f32],
        forget_alpha: f32,
        momentum_eta: f32,
        surprise_lr: f32,
    ) -> f32 {
        let d = self.dim;
        let pred = self.retrieve(key);
        let mut loss = 0.0f32;
        for i in 0..d {
            let err = pred[i] - value[i];
            loss += err * err;
            for (j, &kj) in key.iter().enumerate().take(d) {
                let grad_ij = 2.0 * err * kj;
                let idx = i * d + j;
                self.surprise[idx] = momentum_eta * self.surprise[idx] - surprise_lr * grad_ij;
                self.memory[idx] = (1.0 - forget_alpha) * self.memory[idx] + self.surprise[idx];
            }
        }
        loss
    }

    pub fn retrieve(&self, query: &[f32]) -> Vec<f32> {
        let d = self.dim;
        let mut out = vec![0.0f32; d];
        for i in 0..d {
            let mut acc = 0.0;
            for j in 0..d {
                acc += self.memory[i * d + j] * query[j];
            }
            out[i] = acc;
        }
        out
    }
}

/// Rectified Flow / Optimal-Transport Flow Matching (`dx/dt = v_theta(x_t, t)`) for generative weather & ML.
#[derive(Debug, Clone)]
pub struct RectifiedFlowMatcher {
    pub dim: usize,
    // Conditional affine+residual time velocity network: v(x, t) = W_x x + w_t * t + b
    w_x: Vec<f32>, // [dim, dim]
    w_t: Vec<f32>, // [dim]
    bias: Vec<f32>,
}

impl RectifiedFlowMatcher {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            w_x: vec![0.0; dim * dim],
            w_t: vec![0.0; dim],
            bias: vec![0.0; dim],
        }
    }

    pub fn velocity(&self, x_t: &[f32], t: f32) -> Vec<f32> {
        let d = self.dim;
        let mut v = vec![0.0f32; d];
        for i in 0..d {
            let mut acc = self.bias[i] + self.w_t[i] * t;
            for j in 0..d {
                acc += self.w_x[i * d + j] * x_t[j];
            }
            v[i] = acc;
        }
        v
    }

    /// One analytical gradient descent step on straight OT path `x_t = (1 - t) * x0 + t * x1`,
    /// target velocity `u_target = x1 - x0`, returning MSE loss `||v_theta(x_t, t) - (x1 - x0)||^2 / dim`.
    pub fn train_step(&mut self, x0: &[f32], x1: &[f32], t: f32, lr: f32) -> f32 {
        let d = self.dim;
        let xt: Vec<f32> = x0
            .iter()
            .zip(x1.iter())
            .map(|(&a, &b)| (1.0 - t) * a + t * b)
            .collect();
        let pred_v = self.velocity(&xt, t);
        let scale = 2.0 / (d as f32);
        let mut loss = 0.0f32;
        for i in 0..d {
            let target_vi = x1[i] - x0[i];
            let err = pred_v[i] - target_vi;
            loss += err * err;
            let g = scale * err;
            self.bias[i] -= lr * g;
            self.w_t[i] -= lr * g * t;
            for j in 0..d {
                self.w_x[i * d + j] -= lr * g * xt[j];
            }
        }
        loss / (d as f32)
    }

    /// 2nd-order Heun (predictor-corrector) ODE integration from `t = 0` (`x0`) to `t = 1` in `n_steps`.
    pub fn sample_heun(&self, x0: &[f32], n_steps: usize) -> Vec<f32> {
        let steps = n_steps.max(1);
        let dt = 1.0 / (steps as f32);
        let mut x = x0.to_vec();
        for s in 0..steps {
            let t0 = (s as f32) * dt;
            let t1 = t0 + dt;
            let v0 = self.velocity(&x, t0);
            let x_euler: Vec<f32> = x.iter().zip(v0.iter()).map(|(&xi, &vi)| xi + dt * vi).collect();
            let v1 = self.velocity(&x_euler, t1);
            for i in 0..self.dim {
                x[i] += 0.5 * dt * (v0[i] + v1[i]);
            }
        }
        x
    }
}

/// Diffusion Transformer (DiT) Block with AdaLN-Zero Conditioning (initialized as exact identity!).
#[derive(Debug, Clone)]
pub struct DiTBlockAdaLnZero {
    pub dim: usize,
    pub cond_dim: usize,
    /// Projects condition `c` -> `[gamma (dim), beta (dim), alpha_gate (dim)]`; zero-initialized per Peebles & Xie!
    pub w_adaln: Vec<f32>,
    w_mlp1: Vec<f32>,
    w_mlp2: Vec<f32>,
}

impl DiTBlockAdaLnZero {
    pub fn new(dim: usize, cond_dim: usize, seed: u64) -> Self {
        let rng = Philox4x32::new(seed, 0);
        Self {
            dim,
            cond_dim,
            w_adaln: vec![0.0; cond_dim * (3 * dim)],
            w_mlp1: init_normal(dim * (2 * dim), dim, &rng, 1),
            w_mlp2: init_normal((2 * dim) * dim, 2 * dim, &rng, 2),
        }
    }

    pub fn forward(&self, x: &[f32], cond: &[f32]) -> AxiomResult<Vec<f32>> {
        if x.len() != self.dim || cond.len() != self.cond_dim {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![self.dim, self.cond_dim],
                actual: vec![x.len(), cond.len()],
            });
        }
        let d = self.dim;
        let mut mod_params = vec![0.0f32; 3 * d];
        matmul_f32(cond, &self.w_adaln, &mut mod_params, 1, self.cond_dim, 3 * d);
        let (gamma, rest) = mod_params.split_at(d);
        let (beta, alpha) = rest.split_at(d);

        let mean = x.iter().sum::<f32>() / (d as f32);
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        let inv_std = 1.0 / (var + 1e-5).sqrt();
        let normed: Vec<f32> = (0..d)
            .map(|i| ((x[i] - mean) * inv_std) * (1.0 + gamma[i]) + beta[i])
            .collect();

        let mut h = vec![0.0f32; 2 * d];
        matmul_f32(&normed, &self.w_mlp1, &mut h, 1, d, 2 * d);
        for v in &mut h {
            *v = silu(*v);
        }
        let mut delta = vec![0.0f32; d];
        matmul_f32(&h, &self.w_mlp2, &mut delta, 1, 2 * d, d);

        Ok((0..d).map(|i| x[i] + alpha[i] * delta[i]).collect())
    }
}

/// Kolmogorov-Arnold Network (KAN) Layer with learnable Gaussian RBF / spline edge basis functions.
#[derive(Debug, Clone)]
pub struct KanSplineLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub num_knots: usize,
    knots: Vec<f32>,
    inv_2sigma2: f32,
    w_base: Vec<f32>,   // [out_dim, in_dim]
    c_spline: Vec<f32>, // [out_dim, in_dim, num_knots]
}

impl KanSplineLayer {
    pub fn new(in_dim: usize, out_dim: usize, num_knots: usize, grid_min: f32, grid_max: f32) -> Self {
        let k = num_knots.max(2);
        let step = (grid_max - grid_min) / ((k - 1) as f32);
        let knots: Vec<f32> = (0..k).map(|g| grid_min + (g as f32) * step).collect();
        let inv_2sigma2 = 1.0 / (2.0 * step * step).max(1e-6);
        Self {
            in_dim,
            out_dim,
            num_knots: k,
            knots,
            inv_2sigma2,
            w_base: vec![0.1; out_dim * in_dim],
            c_spline: vec![0.0; out_dim * in_dim * k],
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.in_dim);
        let mut out = vec![0.0f32; self.out_dim];
        for (j, out_j) in out.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for (i, &xi) in x.iter().enumerate() {
                sum += self.w_base[j * self.in_dim + i] * silu(xi);
                let base_idx = (j * self.in_dim + i) * self.num_knots;
                for (g, &mu) in self.knots.iter().enumerate() {
                    let diff = xi - mu;
                    let basis = (-diff * diff * self.inv_2sigma2).exp();
                    sum += self.c_spline[base_idx + g] * basis;
                }
            }
            *out_j = sum;
        }
        out
    }

    /// One analytical gradient descent step fitting `y_target`, returning MSE.
    pub fn train_step(&mut self, x: &[f32], y_target: &[f32], lr: f32) -> f32 {
        let pred = self.forward(x);
        let mut mse = 0.0f32;
        let scale = 2.0 / (self.out_dim as f32);
        for j in 0..self.out_dim {
            let err = pred[j] - y_target[j];
            mse += err * err;
            let gj = scale * err;
            for (i, &xi) in x.iter().enumerate() {
                let s_xi = silu(xi);
                self.w_base[j * self.in_dim + i] -= lr * gj * s_xi;
                let base_idx = (j * self.in_dim + i) * self.num_knots;
                for (g, &mu) in self.knots.iter().enumerate() {
                    let diff = xi - mu;
                    let basis = (-diff * diff * self.inv_2sigma2).exp();
                    self.c_spline[base_idx + g] -= lr * gj * basis;
                }
            }
        }
        mse / (self.out_dim as f32)
    }

    /// Soft-threshold L1 sparsity heuristic on base and spline edge weights for symbolic discovery.
    pub fn shrink_l1(&mut self, lambda_l1: f32) {
        let shrink = |v: &mut f32| {
            if *v > lambda_l1 {
                *v -= lambda_l1;
            } else if *v < -lambda_l1 {
                *v += lambda_l1;
            } else {
                *v = 0.0;
            }
        };
        for w in &mut self.w_base {
            shrink(w);
        }
        for c in &mut self.c_spline {
            shrink(c);
        }
    }

    /// Total L1 norm of all spline & base edges connected to input feature `in_idx`.
    pub fn input_edge_l1_norm(&self, in_idx: usize) -> f32 {
        assert!(in_idx < self.in_dim);
        let mut norm = 0.0f32;
        for j in 0..self.out_dim {
            norm += self.w_base[j * self.in_dim + in_idx].abs();
            let base_idx = (j * self.in_dim + in_idx) * self.num_knots;
            norm += self.c_spline[base_idx..(base_idx + self.num_knots)]
                .iter()
                .map(|v| v.abs())
                .sum::<f32>();
        }
        norm
    }
}

/// GraphCast / AIFS style Message-Passing Mesh Graph Neural Network Layer.
#[derive(Debug, Clone)]
pub struct GraphMeshLayer {
    pub node_dim: usize,
    pub edge_dim: usize,
    w_edge: Vec<f32>, // [(2 * node_dim + edge_dim), edge_dim]
    w_node: Vec<f32>, // [(node_dim + edge_dim), node_dim]
}

impl GraphMeshLayer {
    pub fn new(node_dim: usize, edge_dim: usize, seed: u64) -> Self {
        let rng = Philox4x32::new(seed, 0);
        let e_in = 2 * node_dim + edge_dim;
        let n_in = node_dim + edge_dim;
        Self {
            node_dim,
            edge_dim,
            w_edge: init_normal(e_in * edge_dim, e_in, &rng, 1),
            w_node: init_normal(n_in * node_dim, n_in, &rng, 2),
        }
    }

    /// Perform one residual edge-update + node-aggregation message-passing step on `n_nodes` and directed `edges`.
    pub fn forward(
        &self,
        nodes: &[f32],
        n_nodes: usize,
        edges: &[(usize, usize)],
        edge_attr: &[f32],
    ) -> AxiomResult<(Vec<f32>, Vec<f32>)> {
        if nodes.len() != n_nodes * self.node_dim || edge_attr.len() != edges.len() * self.edge_dim {
            return Err(AxiomError::InvalidArgument(
                "GraphMeshLayer node or edge feature buffer length mismatch".to_string(),
            ));
        }
        let nd = self.node_dim;
        let ed = self.edge_dim;
        let e_in = 2 * nd + ed;
        let mut updated_edges = vec![0.0f32; edges.len() * ed];
        let mut agg = vec![0.0f32; n_nodes * ed];

        for (e_idx, &(src, dst)) in edges.iter().enumerate() {
            let mut cat = Vec::with_capacity(e_in);
            cat.extend_from_slice(&nodes[src * nd..(src + 1) * nd]);
            cat.extend_from_slice(&nodes[dst * nd..(dst + 1) * nd]);
            cat.extend_from_slice(&edge_attr[e_idx * ed..(e_idx + 1) * ed]);
            let mut msg = vec![0.0f32; ed];
            matmul_f32(&cat, &self.w_edge, &mut msg, 1, e_in, ed);
            for k in 0..ed {
                let m = silu(msg[k]);
                updated_edges[e_idx * ed + k] = edge_attr[e_idx * ed + k] + m;
                agg[dst * ed + k] += updated_edges[e_idx * ed + k];
            }
        }

        let n_in = nd + ed;
        let mut updated_nodes = nodes.to_vec();
        for v in 0..n_nodes {
            let mut cat = Vec::with_capacity(n_in);
            cat.extend_from_slice(&nodes[v * nd..(v + 1) * nd]);
            cat.extend_from_slice(&agg[v * ed..(v + 1) * ed]);
            let mut delta = vec![0.0f32; nd];
            matmul_f32(&cat, &self.w_node, &mut delta, 1, n_in, nd);
            for k in 0..nd {
                updated_nodes[v * nd + k] += delta[k];
            }
        }
        Ok((updated_nodes, updated_edges))
    }
}

/// Aurora / ClimaX / ViT style 2D Spatiotemporal Patch Tokenizer (`[C, H, W] -> [N_patches, d_embed]`).
#[derive(Debug, Clone)]
pub struct PatchEmbed2D {
    pub channels: usize,
    pub patch_h: usize,
    pub patch_w: usize,
    pub d_embed: usize,
    w_proj: Vec<f32>, // [channels * patch_h * patch_w, d_embed]
}

impl PatchEmbed2D {
    pub fn new(channels: usize, patch_h: usize, patch_w: usize, d_embed: usize, seed: u64) -> Self {
        let patch_dim = channels * patch_h * patch_w;
        let rng = Philox4x32::new(seed, 0);
        Self {
            channels,
            patch_h,
            patch_w,
            d_embed,
            w_proj: init_normal(patch_dim * d_embed, patch_dim, &rng, 1),
        }
    }

    pub fn forward(&self, grid: &[f32], height: usize, width: usize) -> AxiomResult<(Vec<f32>, usize)> {
        if !height.is_multiple_of(self.patch_h)
            || !width.is_multiple_of(self.patch_w)
            || grid.len() != self.channels * height * width
        {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![self.channels, height, width],
                actual: vec![grid.len()],
            });
        }
        let gh = height / self.patch_h;
        let gw = width / self.patch_w;
        let n_patches = gh * gw;
        let patch_dim = self.channels * self.patch_h * self.patch_w;
        let mut patches = Vec::with_capacity(n_patches * patch_dim);

        for py in 0..gh {
            for px in 0..gw {
                for c in 0..self.channels {
                    for dy in 0..self.patch_h {
                        let y = py * self.patch_h + dy;
                        let row_start = (c * height + y) * width + px * self.patch_w;
                        patches.extend_from_slice(&grid[row_start..row_start + self.patch_w]);
                    }
                }
            }
        }

        let mut tokens = vec![0.0f32; n_patches * self.d_embed];
        matmul_f32(&patches, &self.w_proj, &mut tokens, n_patches, patch_dim, self.d_embed);
        // Add 2D sinusoidal positional encoding
        for p in 0..n_patches {
            let py = (p / gw) as f32;
            let px = (p % gw) as f32;
            for d in 0..self.d_embed {
                let freq = 1.0 / 10000.0f32.powf((d / 2 * 2) as f32 / (self.d_embed.max(2) as f32));
                let pos_val = if d % 2 == 0 {
                    (py * freq).sin()
                } else {
                    (px * freq).cos()
                };
                tokens[p * self.d_embed + d] += 0.1 * pos_val;
            }
        }
        Ok((tokens, n_patches))
    }
}

/// Lossless Speculative Decoding draft-token verification step (`p_accept = min(1, p_target / p_draft)`),
/// returning `(accepted_prefix_count, bonus_or_resampled_token)` using deterministic uniform coins `u_coins in [0, 1)`.
pub fn speculative_verify_step(
    draft_tokens: &[usize],
    draft_probs: &[Vec<f32>],
    target_probs: &[Vec<f32>],
    u_coins: &[f32],
) -> AxiomResult<(usize, usize)> {
    let k = draft_tokens.len();
    if draft_probs.len() != k || target_probs.len() < k || u_coins.len() < k + 1 {
        return Err(AxiomError::InvalidArgument(
            "speculative_verify_step requires k draft probs, >=k target probs, and >=k+1 uniform coins".to_string(),
        ));
    }

    for step in 0..k {
        let tok = draft_tokens[step];
        let q = draft_probs[step][tok].max(1e-12);
        let p = target_probs[step][tok];
        let accept_prob = (p / q).min(1.0);
        if u_coins[step] > accept_prob {
            // Reject at `step` and sample from residual distribution norm(max(0, p - q))
            let vocab = target_probs[step].len();
            let mut residual: Vec<f32> = (0..vocab)
                .map(|v| (target_probs[step][v] - draft_probs[step][v]).max(0.0))
                .collect();
            let sum: f32 = residual.iter().sum();
            if sum > 1e-12 {
                for r in &mut residual {
                    *r /= sum;
                }
            } else {
                residual.clone_from(&target_probs[step]);
            }
            let coin = u_coins[k];
            let mut cdf = 0.0f32;
            let mut chosen = vocab - 1;
            for (v, &pr) in residual.iter().enumerate() {
                cdf += pr;
                if coin <= cdf {
                    chosen = v;
                    break;
                }
            }
            return Ok((step, chosen));
        }
    }

    // All K draft tokens accepted! Sample 1 bonus token if target_probs has K+1 distributions, else argmax last.
    let bonus_dist = if target_probs.len() > k {
        &target_probs[k]
    } else {
        &target_probs[k - 1]
    };
    let mut cdf = 0.0f32;
    let mut bonus = bonus_dist.len() - 1;
    for (v, &pr) in bonus_dist.iter().enumerate() {
        cdf += pr;
        if u_coins[k] <= cdf {
            bonus = v;
            break;
        }
    }
    Ok((k, bonus))
}

/// Direct Preference Optimization (DPO) loss and implicit reward margin `(loss, reward_margin, dL/d_chosen_logp, dL/d_rejected_logp)`.
pub fn dpo_loss_and_grad(
    policy_chosen_logp: f32,
    policy_rejected_logp: f32,
    ref_chosen_logp: f32,
    ref_rejected_logp: f32,
    beta: f32,
) -> (f32, f32, f32, f32) {
    let chosen_reward = beta * (policy_chosen_logp - ref_chosen_logp);
    let rejected_reward = beta * (policy_rejected_logp - ref_rejected_logp);
    let margin = chosen_reward - rejected_reward;
    let loss = softplus(-margin);
    let sig_neg = sigmoid(-margin);
    let grad_chosen = -beta * sig_neg;
    let grad_rejected = beta * sig_neg;
    (loss, margin, grad_chosen, grad_rejected)
}

/// Reference-free Simple Preference Optimization (SimPO) loss with length normalization and target margin `gamma`.
pub fn simpo_loss(
    chosen_sum_logp: f32,
    chosen_len: usize,
    rejected_sum_logp: f32,
    rejected_len: usize,
    beta: f32,
    gamma_margin: f32,
) -> f32 {
    let r_w = chosen_sum_logp / (chosen_len.max(1) as f32);
    let r_l = rejected_sum_logp / (rejected_len.max(1) as f32);
    let logit = beta * (r_w - r_l) - gamma_margin;
    softplus(-logit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mla_and_aux_free_moe_and_gated_deltanet_work() {
        let mla = MlaAttention::new(16, 4, 4, 42).unwrap();
        assert!((mla.kv_cache_compression_ratio() - 8.0).abs() < 1e-6);
        let x = vec![0.25f32; 6 * 16];
        let (out, c_kv) = mla.forward_causal(&x, 6).unwrap();
        assert_eq!(out.len(), 6 * 16);
        assert_eq!(c_kv.len(), 6 * 4);

        let mut moe = AuxFreeMoE::new(16, 24, 4, 2, 7).unwrap();
        let (_, counts0) = moe.forward(&x, 6).unwrap();
        moe.update_load_balance_bias(&counts0, 0.05);
        assert_eq!(counts0.iter().sum::<usize>(), 6 * 2);

        let mut gdn = GatedDeltaNet::new(4);
        let k1 = [1.0, 0.0, 0.0, 0.0];
        let v1 = [3.5, -1.0, 2.0, 0.5];
        let _ = gdn.step(&k1, &k1, &v1, 1.0, 1.0);
        let recalled = gdn.query(&k1);
        assert!((recalled[0] - 3.5).abs() < 1e-5);
    }

    #[test]
    fn rectified_flow_and_kan_and_dit_adaln_zero_converge() {
        let dit = DiTBlockAdaLnZero::new(8, 4, 99);
        let x = [0.5f32, -0.2, 1.1, 0.0, -0.7, 0.3, 0.9, -0.4];
        let c = [1.0f32, 0.0, -1.0, 0.5];
        let y = dit.forward(&x, &c).unwrap();
        assert_eq!(y, x, "AdaLN-Zero must start as exact identity");

        let mut rf = RectifiedFlowMatcher::new(2);
        let x0 = [0.0f32, 0.0];
        let x1 = [2.0f32, -1.5];
        for step in 0..120 {
            let t = ((step % 10) as f32 + 0.5) / 10.0;
            let _ = rf.train_step(&x0, &x1, t, 0.15);
        }
        let gen = rf.sample_heun(&x0, 8);
        assert!((gen[0] - 2.0).abs() < 0.05 && (gen[1] + 1.5).abs() < 0.05);

        let mut kan = KanSplineLayer::new(1, 1, 8, -1.0, 1.0);
        let mut last_mse = 1.0;
        for _ in 0..80 {
            let mut sum = 0.0;
            for &xv in &[-0.8f32, -0.4, 0.0, 0.4, 0.8] {
                let target = (core::f32::consts::PI * xv).sin();
                sum += kan.train_step(&[xv], &[target], 0.12);
            }
            last_mse = sum / 5.0;
        }
        assert!(last_mse < 1e-3, "KAN MSE={last_mse}");
    }
}
