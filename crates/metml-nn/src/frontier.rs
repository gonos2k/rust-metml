//! Frontier 2025-2027 Deep Learning & Scientific AI building blocks (`#![forbid(unsafe_code)]`):
//! - **Multi-Head Latent Attention (`MlaAttention`)**: DeepSeek-V2/V3 low-rank joint KV compression + Decoupled RoPE + `Tape` autograd
//! - **Aux-Loss-Free Mixture-of-Experts (`AuxFreeMoE`)**: DeepSeek-V3 dynamic bias-balanced sparse routing
//! - **Selective State-Space Model (`SelectiveSsm`)**: Mamba-2 input-selective linear recurrence
//! - **Gated DeltaNet (`GatedDeltaNet`)**: Fast-weight gated delta-rule linear attention
//! - **Differential Attention (`differential_attention`)**: Dual-softmax common-mode attention noise cancellation
//! - **Titans Test-Time Neural Memory (`TitansNeuralMemory`)**: Surprise-driven online inference-time memorization
//! - **Rectified Flow Matcher (`RectifiedFlowMatcher`)**: Nonlinear 2-layer SiLU MLP + skip Optimal-Transport Flow Matching + Heun ODE
//! - **DiT AdaLN-Zero Block (`DiTBlockAdaLnZero`)**: Identity-initialized adaptive conditioning block + `Tape` autograd
//! - **Kolmogorov-Arnold Spline Layer (`KanSplineLayer`)**: Learnable edge basis functions for scientific law discovery
//! - **GraphCast-Style Mesh GNN (`GraphMeshLayer`)** & **2D Patch ViT Tokenizer (`PatchEmbed2D`)**
//! - **Speculative Decoding Verifier (`speculative_verify_step`)** & **DPO / SimPO Alignment Losses**

use crate::rope::{RopeConfig, RopeTable};
use metml_autograd::{Tape, VarId};
use metml_core::{AxiomError, AxiomResult, Philox4x32};
use metml_hal::{matmul_f32, softmax_row_f32};

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_deriv(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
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

/// DeepSeek-V2/V3 style Multi-Head Latent Attention (MLA) with Decoupled RoPE.
///
/// Splits the `d_latent` KV-cache budget per token into:
/// - `d_kv_comp = d_latent - d_rope`: joint low-rank content latent $c_t^{KV} = x_t W^{DKV}$
/// - `d_rope` (`2` when `d_latent >= 4` and `head_dim >= 2`, else `0`): shared single-head rotary key $k_t^R = \text{RoPE}(x_t W^{KR})$
///
/// Total cached floats per token is strictly `d_kv_comp + d_rope == d_latent`, preserving exact
/// `(2 * d_model) / d_latent` KV-cache compression while breaking position permutation symmetry.
#[derive(Debug, Clone)]
pub struct MlaAttention {
    pub d_model: usize,
    pub n_heads: usize,
    pub d_latent: usize,
    pub d_rope: usize,
    wq: Vec<f32>,    // [d_model, d_model]
    w_dkv: Vec<f32>, // [d_model, d_c]
    w_uk: Vec<f32>,  // [d_c, d_model]
    w_uv: Vec<f32>,  // [d_c, d_model]
    w_qr: Vec<f32>,  // [d_model, n_heads * d_rope]
    w_kr: Vec<f32>,  // [d_model, d_rope]
    wo: Vec<f32>,    // [d_model, d_model]
    rope: Option<RopeTable>,
}

impl MlaAttention {
    pub fn new(d_model: usize, n_heads: usize, d_latent: usize, seed: u64) -> AxiomResult<Self> {
        if d_model == 0 || n_heads == 0 || !d_model.is_multiple_of(n_heads) || d_latent == 0 {
            return Err(AxiomError::InvalidArgument(
                "MlaAttention requires d_model divisible by n_heads and d_latent > 0".to_string(),
            ));
        }
        let hd = d_model / n_heads;
        let d_rope = if d_latent >= 4 && hd >= 2 { 2 } else { 0 };
        let d_c = d_latent - d_rope;
        let rng = Philox4x32::new(seed, 0);
        let rope = if d_rope > 0 {
            Some(RopeTable::new(RopeConfig::standard(d_rope), 256))
        } else {
            None
        };
        Ok(Self {
            d_model,
            n_heads,
            d_latent,
            d_rope,
            wq: init_normal(d_model * d_model, d_model, &rng, 1),
            w_dkv: init_normal(d_model * d_c, d_model, &rng, 2),
            w_uk: init_normal(d_c * d_model, d_c, &rng, 3),
            w_uv: init_normal(d_c * d_model, d_c, &rng, 4),
            w_qr: if d_rope > 0 {
                init_normal(d_model * (n_heads * d_rope), d_model, &rng, 6)
            } else {
                Vec::new()
            },
            w_kr: if d_rope > 0 {
                init_normal(d_model * d_rope, d_model, &rng, 7)
            } else {
                Vec::new()
            },
            wo: init_normal(d_model * d_model, d_model, &rng, 5),
            rope,
        })
    }

    /// Ratio of standard full MHA KV cache (`2 * d_model`) to compressed MLA latent+decoupled-RoPE cache (`d_latent`).
    pub fn kv_cache_compression_ratio(&self) -> f32 {
        (2 * self.d_model) as f32 / (self.d_latent as f32)
    }

    /// Compress sequence `[seq_len, d_model]` into latent KV cache `[seq_len, d_latent]`
    /// (`[c_kv | k_rope]`) and compute causal Decoupled-RoPE MLA output `[seq_len, d_model]`.
    pub fn forward_causal(&self, x: &[f32], seq_len: usize) -> AxiomResult<(Vec<f32>, Vec<f32>)> {
        if seq_len == 0 || x.len() != seq_len * self.d_model {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![seq_len, self.d_model],
                actual: vec![x.len()],
            });
        }
        let d = self.d_model;
        let dr = self.d_rope;
        let dc = self.d_latent - dr;
        let hd = d / self.n_heads;
        let scale = 1.0 / ((hd + dr) as f32).sqrt();

        let mut q_c = vec![0.0f32; seq_len * d];
        let mut c_kv = vec![0.0f32; seq_len * dc];
        let mut k_c = vec![0.0f32; seq_len * d];
        let mut v = vec![0.0f32; seq_len * d];
        matmul_f32(x, &self.wq, &mut q_c, seq_len, d, d);
        matmul_f32(x, &self.w_dkv, &mut c_kv, seq_len, d, dc);
        matmul_f32(&c_kv, &self.w_uk, &mut k_c, seq_len, dc, d);
        matmul_f32(&c_kv, &self.w_uv, &mut v, seq_len, dc, d);

        let mut q_r = vec![0.0f32; seq_len * self.n_heads * dr];
        let mut k_r = vec![0.0f32; seq_len * dr];
        if let Some(rope) = &self.rope {
            matmul_f32(x, &self.w_qr, &mut q_r, seq_len, d, self.n_heads * dr);
            matmul_f32(x, &self.w_kr, &mut k_r, seq_len, d, dr);
            let q_r_stride = self.n_heads * dr;
            for t in 0..seq_len {
                rope.apply_token_inplace(&mut q_r[t * q_r_stride..(t + 1) * q_r_stride], self.n_heads, t);
                rope.apply_token_inplace(&mut k_r[t * dr..(t + 1) * dr], 1, t);
            }
        }

        // Pack `[c_kv (dc) | k_r (dr)]` per token into `[seq_len, d_latent]`
        let mut latent_cache = Vec::with_capacity(seq_len * self.d_latent);
        for t in 0..seq_len {
            latent_cache.extend_from_slice(&c_kv[t * dc..(t + 1) * dc]);
            if dr > 0 {
                latent_cache.extend_from_slice(&k_r[t * dr..(t + 1) * dr]);
            }
        }

        let mut ctx = vec![0.0f32; seq_len * d];
        for h in 0..self.n_heads {
            let h_off = h * hd;
            let qr_off = h * dr;
            for t in 0..seq_len {
                let mut scores = vec![f32::NEG_INFINITY; seq_len];
                for (s, score_slot) in scores.iter_mut().enumerate().take(t + 1) {
                    let mut dot = 0.0f32;
                    for j in 0..hd {
                        dot += q_c[t * d + h_off + j] * k_c[s * d + h_off + j];
                    }
                    for j in 0..dr {
                        dot += q_r[t * self.n_heads * dr + qr_off + j] * k_r[s * dr + j];
                    }
                    *score_slot = dot * scale;
                }
                let mut probs = vec![0.0f32; seq_len];
                softmax_row_f32(&scores, &mut probs);
                for (s, &p) in probs.iter().enumerate().take(t + 1) {
                    for j in 0..hd {
                        ctx[t * d + h_off + j] += p * v[s * d + h_off + j];
                    }
                }
            }
        }

        let mut out = vec![0.0f32; seq_len * d];
        matmul_f32(&ctx, &self.wo, &mut out, seq_len, d, d);
        Ok((out, latent_cache))
    }

    /// Differentiable Decoupled-RoPE MLA forward pass recorded directly onto `metml_autograd::Tape`.
    /// Returns `(output_var [seq_len, d_model], latent_cache_var [seq_len, d_latent])`.
    pub fn forward_on_tape(&self, tape: &mut Tape, x: VarId) -> AxiomResult<(VarId, VarId)> {
        let sx = tape.shape(x).to_vec();
        if sx.len() != 2 || sx[0] == 0 || sx[1] != self.d_model {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![sx.first().copied().unwrap_or(1), self.d_model],
                actual: sx,
            });
        }
        let seq_len = sx[0];
        let d = self.d_model;
        let dr = self.d_rope;
        let dc = self.d_latent - dr;
        let hd = d / self.n_heads;

        let v_wq = tape.leaf_vec(self.wq.clone(), vec![d, d]);
        let v_wdkv = tape.leaf_vec(self.w_dkv.clone(), vec![d, dc]);
        let v_wuk = tape.leaf_vec(self.w_uk.clone(), vec![dc, d]);
        let v_wuv = tape.leaf_vec(self.w_uv.clone(), vec![dc, d]);
        let v_wo = tape.leaf_vec(self.wo.clone(), vec![d, d]);

        let q_c = tape.matmul(x, v_wq)?;
        let c_kv = tape.matmul(x, v_wdkv)?;
        let k_c = tape.matmul(c_kv, v_wuk)?;
        let v_c = tape.matmul(c_kv, v_wuv)?;

        if let Some(rope) = &self.rope {
            let (cos_t, sin_t) = rope.cos_sin_tables(seq_len);
            let v_wqr = tape.leaf_vec(self.w_qr.clone(), vec![d, self.n_heads * dr]);
            let v_wkr = tape.leaf_vec(self.w_kr.clone(), vec![d, dr]);
            let q_r_raw = tape.matmul(x, v_wqr)?;
            let k_r_raw = tape.matmul(x, v_wkr)?;
            let q_r = tape.rope(q_r_raw, &cos_t, &sin_t, self.n_heads, dr, 0)?;
            let k_r = tape.rope(k_r_raw, &cos_t, &sin_t, 1, dr, 0)?;
            let latent_cache = tape.concat_cols(c_kv, k_r)?;
            let z_pad = tape.leaf_vec(vec![0.0; seq_len * dr], vec![seq_len, dr]);

            let mut ctx_acc: Option<VarId> = None;
            for h in 0..self.n_heads {
                let q_ch = tape.slice_cols(q_c, h * hd, (h + 1) * hd)?;
                let q_rh = tape.slice_cols(q_r, h * dr, (h + 1) * dr)?;
                let q_h = tape.concat_cols(q_ch, q_rh)?;

                let k_ch = tape.slice_cols(k_c, h * hd, (h + 1) * hd)?;
                let k_h = tape.concat_cols(k_ch, k_r)?;

                let v_ch = tape.slice_cols(v_c, h * hd, (h + 1) * hd)?;
                let v_h = tape.concat_cols(v_ch, z_pad)?;

                let ctx_h_pad = tape.causal_gqa_attention(q_h, k_h, v_h, 1, 1, hd + dr)?;
                let ctx_h = tape.slice_cols(ctx_h_pad, 0, hd)?;
                ctx_acc = Some(match ctx_acc {
                    None => ctx_h,
                    Some(prev) => tape.concat_cols(prev, ctx_h)?,
                });
            }
            let out = tape.matmul(ctx_acc.unwrap(), v_wo)?;
            Ok((out, latent_cache))
        } else {
            let ctx = tape.causal_gqa_attention(q_c, k_c, v_c, self.n_heads, self.n_heads, hd)?;
            let out = tape.matmul(ctx, v_wo)?;
            Ok((out, c_kv))
        }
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
        matmul_f32(
            x,
            &self.router_w,
            &mut logits,
            n_tokens,
            self.d_model,
            self.n_experts,
        );

        let mut out = vec![0.0f32; x.len()];
        let mut counts = vec![0usize; self.n_experts];

        for t in 0..n_tokens {
            let x_tok = &x[t * self.d_model..(t + 1) * self.d_model];
            let l_tok = &logits[t * self.n_experts..(t + 1) * self.n_experts];

            // Selection uses affinity + dynamic load-balancing bias; gating weight uses pure affinity!
            let mut ranked: Vec<(usize, f32, f32)> = (0..self.n_experts)
                .map(|e| {
                    let aff = sigmoid(l_tok[e]);
                    let score = if (aff + self.routing_bias[e]).is_finite() {
                        aff + self.routing_bias[e]
                    } else {
                        f32::NEG_INFINITY
                    };
                    (e, score, aff)
                })
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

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
        assert_eq!(counts.len(), self.n_experts);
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
    w_dt: Vec<f32>, // [d_model]
    b_dt: f32,
    a_log: Vec<f32>,  // [d_state] -> A_n = -exp(a_log[n]) < 0
    w_b: Vec<f32>,    // [d_model, d_state]
    w_c: Vec<f32>,    // [d_model, d_state]
    d_skip: Vec<f32>, // [d_model]
}

impl SelectiveSsm {
    pub fn new(d_model: usize, d_state: usize, seed: u64) -> Self {
        assert!(d_model > 0 && d_state > 0);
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
        assert!(dim > 0);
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

        let mut recalled = vec![0.0f32; d];
        for (i, rec_i) in recalled.iter_mut().enumerate() {
            let mut s = 0.0;
            for j in 0..d {
                self.state[i * d + j] *= alpha;
                s += self.state[i * d + j] * kn[j];
            }
            *rec_i = s;
        }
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
        assert_eq!(q.len(), d);
        let qn = Self::normalize_key(q);
        let mut out = vec![0.0f32; d];
        for (i, out_i) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for j in 0..d {
                acc += self.state[i * d + j] * qn[j];
            }
            *out_i = acc;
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
    if seq_len == 0 || head_dim == 0 {
        return Err(AxiomError::InvalidArgument(
            "differential_attention requires seq_len > 0 and head_dim > 0".to_string(),
        ));
    }
    let (q1, k1) = qk1;
    let (q2, k2) = qk2;
    let expected = seq_len
        .checked_mul(head_dim)
        .ok_or_else(|| AxiomError::InvalidArgument("differential_attention overflow".to_string()))?;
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
        assert!(dim > 0);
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
        assert_eq!(key.len(), d);
        assert_eq!(value.len(), d);
        let pred = self.retrieve(key);
        let mut loss = 0.0f32;
        for i in 0..d {
            let err = pred[i] - value[i];
            loss += err * err;
            for (j, &kj) in key.iter().enumerate() {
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
        assert_eq!(query.len(), d);
        let mut out = vec![0.0f32; d];
        for (i, out_i) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (j, &qj) in query.iter().enumerate() {
                acc += self.memory[i * d + j] * qj;
            }
            *out_i = acc;
        }
        out
    }
}

/// Rectified Flow / Optimal-Transport Flow Matching (`dx/dt = v_theta(x_t, t)`) for generative weather & ML.
///
/// Parameterized by a nonlinear 2-layer `SiLU` MLP + linear skip residual:
/// `v_theta(x, t) = W_skip x + w_t_skip t + b_2 + W_2 SiLU(W_1 x + w_t1 t + b_1)`,
/// zero-initialized on the output heads (`W_skip = 0, W_2 = 0`) so `v_theta(x, t) == 0` at step 0
/// while maintaining full universal-approximation capacity for curved nonlinear flows.
#[derive(Debug, Clone)]
pub struct RectifiedFlowMatcher {
    pub dim: usize,
    hidden_dim: usize,
    w_skip: Vec<f32>,   // [dim, dim]
    w_t_skip: Vec<f32>, // [dim]
    b2: Vec<f32>,       // [dim]
    w1: Vec<f32>,       // [hidden_dim, dim]
    w_t1: Vec<f32>,     // [hidden_dim]
    b1: Vec<f32>,       // [hidden_dim]
    w2: Vec<f32>,       // [dim, hidden_dim]
}

impl RectifiedFlowMatcher {
    pub fn new(dim: usize) -> Self {
        assert!(dim > 0);
        let hidden_dim = (4 * dim).max(16);
        let rng = Philox4x32::new(0x5246_4C4F_5732, dim as u64);
        let std1 = (1.5 / (dim as f32)).sqrt();
        let mut w1 = vec![0.0f32; hidden_dim * dim];
        let mut w_t1 = vec![0.0f32; hidden_dim];
        let mut b1 = vec![0.0f32; hidden_dim];
        rng.split(1).fill_normal_indexed(&mut w1, 0.0, std1);
        rng.split(2).fill_normal_indexed(&mut w_t1, 0.0, 1.0);
        rng.split(3).fill_normal_indexed(&mut b1, 0.0, 0.5);
        Self {
            dim,
            hidden_dim,
            w_skip: vec![0.0; dim * dim],
            w_t_skip: vec![0.0; dim],
            b2: vec![0.0; dim],
            w1,
            w_t1,
            b1,
            w2: vec![0.0; dim * hidden_dim],
        }
    }

    fn forward_with_hidden(&self, x_t: &[f32], t: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let d = self.dim;
        let h_dim = self.hidden_dim;
        assert_eq!(x_t.len(), d);
        let mut h_pre = vec![0.0f32; h_dim];
        let mut h_act = vec![0.0f32; h_dim];
        for k in 0..h_dim {
            let mut z = self.b1[k] + self.w_t1[k] * t;
            for j in 0..d {
                z += self.w1[k * d + j] * x_t[j];
            }
            h_pre[k] = z;
            h_act[k] = silu(z);
        }

        let mut v = vec![0.0f32; d];
        for i in 0..d {
            let mut acc = self.b2[i] + self.w_t_skip[i] * t;
            for j in 0..d {
                acc += self.w_skip[i * d + j] * x_t[j];
            }
            for k in 0..h_dim {
                acc += self.w2[i * h_dim + k] * h_act[k];
            }
            v[i] = acc;
        }
        (v, h_pre, h_act)
    }

    pub fn velocity(&self, x_t: &[f32], t: f32) -> Vec<f32> {
        self.forward_with_hidden(x_t, t).0
    }

    /// One analytical gradient descent step on straight OT path `x_t = (1 - t) * x0 + t * x1`,
    /// target velocity `u_target = x1 - x0`, returning MSE loss `||v_theta(x_t, t) - (x1 - x0)||^2 / dim`.
    pub fn train_step(&mut self, x0: &[f32], x1: &[f32], t: f32, lr: f32) -> f32 {
        let d = self.dim;
        let h_dim = self.hidden_dim;
        assert_eq!(x0.len(), d);
        assert_eq!(x1.len(), d);
        let xt: Vec<f32> = x0
            .iter()
            .zip(x1.iter())
            .map(|(&a, &b)| (1.0 - t) * a + t * b)
            .collect();
        let (pred_v, h_pre, h_act) = self.forward_with_hidden(&xt, t);
        let scale = 2.0 / (d as f32);

        let mut loss = 0.0f32;
        let mut g_out = vec![0.0f32; d];
        for i in 0..d {
            let target_vi = x1[i] - x0[i];
            let err = pred_v[i] - target_vi;
            loss += err * err;
            g_out[i] = (scale * err).clamp(-50.0, 50.0);
        }

        // Backpropagate into hidden layer BEFORE mutating `self.w2`
        let mut dz = vec![0.0f32; h_dim];
        for k in 0..h_dim {
            let mut dh = 0.0f32;
            for i in 0..d {
                dh += self.w2[i * h_dim + k] * g_out[i];
            }
            dz[k] = dh * silu_deriv(h_pre[k]);
        }

        for i in 0..d {
            let g = g_out[i];
            self.b2[i] -= lr * g;
            self.w_t_skip[i] -= lr * g * t;
            for j in 0..d {
                self.w_skip[i * d + j] -= lr * g * xt[j];
            }
            for k in 0..h_dim {
                self.w2[i * h_dim + k] -= lr * g * h_act[k];
            }
        }
        for k in 0..h_dim {
            let gk = dz[k];
            self.b1[k] -= lr * gk;
            self.w_t1[k] -= lr * gk * t;
            for j in 0..d {
                self.w1[k * d + j] -= lr * gk * xt[j];
            }
        }

        loss / (d as f32)
    }

    /// 2nd-order Heun (predictor-corrector) ODE integration from `t = 0` (`x0`) to `t = 1` in `n_steps`.
    pub fn sample_heun(&self, x0: &[f32], n_steps: usize) -> Vec<f32> {
        assert_eq!(x0.len(), self.dim);
        let steps = n_steps.max(1);
        let dt = 1.0 / (steps as f32);
        let mut x = x0.to_vec();
        for s in 0..steps {
            let t0 = (s as f32) * dt;
            let t1 = t0 + dt;
            let v0 = self.velocity(&x, t0);
            let x_euler: Vec<f32> = x
                .iter()
                .zip(v0.iter())
                .map(|(&xi, &vi)| xi + dt * vi)
                .collect();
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
        assert!(dim > 0 && cond_dim > 0);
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
        matmul_f32(
            cond,
            &self.w_adaln,
            &mut mod_params,
            1,
            self.cond_dim,
            3 * d,
        );
        let (gamma, rest) = mod_params.split_at(d);
        let (beta, alpha) = rest.split_at(d);

        let mean_sq =
            (x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (d as f64)) as f32;
        let inv_rms = 1.0 / (mean_sq + 1e-5).sqrt();
        let normed: Vec<f32> = (0..d)
            .map(|i| (x[i] * inv_rms) * (1.0 + gamma[i]) + beta[i])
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

    /// Differentiable AdaLN-Zero DiT forward pass on `metml_autograd::Tape` (`x: [B, dim]`, `cond: [B, cond_dim]`).
    pub fn forward_on_tape(&self, tape: &mut Tape, x: VarId, cond: VarId) -> AxiomResult<VarId> {
        let sx = tape.shape(x).to_vec();
        let sc = tape.shape(cond).to_vec();
        if sx.len() != 2 || sc.len() != 2 || sx[0] != sc[0] || sx[1] != self.dim || sc[1] != self.cond_dim {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![sx.first().copied().unwrap_or(1), self.dim],
                actual: sx,
            });
        }
        let batch = sx[0];
        let d = self.dim;
        let v_wadaln = tape.leaf_vec(self.w_adaln.clone(), vec![self.cond_dim, 3 * d]);
        let v_w1 = tape.leaf_vec(self.w_mlp1.clone(), vec![d, 2 * d]);
        let v_w2 = tape.leaf_vec(self.w_mlp2.clone(), vec![2 * d, d]);
        let v_unit = tape.leaf_vec(vec![1.0; d], vec![d]);
        let v_ones = tape.leaf_vec(vec![1.0; batch * d], vec![batch, d]);

        let mod_p = tape.matmul(cond, v_wadaln)?;
        let gamma = tape.slice_cols(mod_p, 0, d)?;
        let beta = tape.slice_cols(mod_p, d, 2 * d)?;
        let alpha = tape.slice_cols(mod_p, 2 * d, 3 * d)?;

        let normed = tape.rmsnorm(x, v_unit, 1e-5)?;
        let scale = tape.add(v_ones, gamma)?;
        let mod_x_mul = tape.mul(normed, scale)?;
        let mod_x = tape.add(mod_x_mul, beta)?;

        let h_pre = tape.matmul(mod_x, v_w1)?;
        let h_ones = tape.leaf_vec(vec![1.0; batch * 2 * d], vec![batch, 2 * d]);
        let h = tape.swiglu(h_pre, h_ones)?;
        let delta = tape.matmul(h, v_w2)?;
        let gated = tape.mul(alpha, delta)?;
        tape.add(x, gated)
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
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        num_knots: usize,
        grid_min: f32,
        grid_max: f32,
    ) -> Self {
        assert!(in_dim > 0 && out_dim > 0);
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
        assert_eq!(x.len(), self.in_dim);
        assert_eq!(y_target.len(), self.out_dim);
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
        assert!(node_dim > 0 && edge_dim > 0);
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
        if nodes.len() != n_nodes.saturating_mul(self.node_dim)
            || edge_attr.len() != edges.len().saturating_mul(self.edge_dim)
        {
            return Err(AxiomError::InvalidArgument(
                "GraphMeshLayer node or edge feature buffer length mismatch".to_string(),
            ));
        }
        for &(src, dst) in edges {
            if src >= n_nodes || dst >= n_nodes {
                return Err(AxiomError::InvalidArgument(format!(
                    "GraphMeshLayer edge ({src} -> {dst}) exceeds n_nodes ({n_nodes})"
                )));
            }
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
    pub fn new(
        channels: usize,
        patch_h: usize,
        patch_w: usize,
        d_embed: usize,
        seed: u64,
    ) -> Self {
        assert!(channels > 0 && patch_h > 0 && patch_w > 0 && d_embed > 0);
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

    pub fn forward(
        &self,
        grid: &[f32],
        height: usize,
        width: usize,
    ) -> AxiomResult<(Vec<f32>, usize)> {
        if height == 0
            || width == 0
            || !height.is_multiple_of(self.patch_h)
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
        matmul_f32(
            &patches,
            &self.w_proj,
            &mut tokens,
            n_patches,
            patch_dim,
            self.d_embed,
        );
        // Add 2D sinusoidal positional encoding
        for p in 0..n_patches {
            let py = (p / gw) as f32;
            let px = (p % gw) as f32;
            for d in 0..self.d_embed {
                let freq =
                    1.0 / 10000.0f32.powf((d / 2 * 2) as f32 / (self.d_embed.max(2) as f32));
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

fn sample_categorical_strict(dist: &[f32], coin: f32) -> AxiomResult<usize> {
    if dist.is_empty() {
        return Err(AxiomError::InvalidArgument(
            "categorical distribution must not be empty".to_string(),
        ));
    }
    let u = coin.clamp(0.0, 1.0 - f32::EPSILON);
    let mut cdf = 0.0f32;
    let mut last_positive: Option<usize> = None;
    for (v, &pr) in dist.iter().enumerate() {
        if !pr.is_finite() || pr <= 0.0 {
            continue;
        }
        last_positive = Some(v);
        cdf += pr;
        if u < cdf {
            return Ok(v);
        }
    }
    last_positive.ok_or_else(|| {
        AxiomError::InvalidArgument(
            "categorical distribution has zero positive probability mass".to_string(),
        )
    })
}

/// Lossless Speculative Decoding draft-token verification step (`p_accept = min(1, p_target / p_draft)`),
/// returning `(accepted_prefix_count, bonus_or_resampled_token)` using deterministic uniform coins `u_coins in [0, 1)`.
///
/// Strictly skips zero-probability support entries (`pr <= 0.0`) so `u_coin == 0.0` can never
/// resample a rejected zero-residual token (`[H-DL-01]` fix).
pub fn speculative_verify_step(
    draft_tokens: &[usize],
    draft_probs: &[Vec<f32>],
    target_probs: &[Vec<f32>],
    u_coins: &[f32],
) -> AxiomResult<(usize, usize)> {
    let k = draft_tokens.len();
    if draft_probs.len() != k || target_probs.len() < k || u_coins.len() < k + 1 {
        return Err(AxiomError::InvalidArgument(
            "speculative_verify_step requires k draft probs, >=k target probs, and >=k+1 uniform coins"
                .to_string(),
        ));
    }
    if target_probs.is_empty() {
        return Err(AxiomError::InvalidArgument(
            "speculative_verify_step requires at least one target probability distribution"
                .to_string(),
        ));
    }
    let vocab = target_probs[0].len();
    if vocab == 0 {
        return Err(AxiomError::InvalidArgument(
            "speculative_verify_step vocabulary size must be > 0".to_string(),
        ));
    }
    for step in 0..k {
        if draft_probs[step].len() != vocab || target_probs[step].len() != vocab {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![vocab],
                actual: vec![draft_probs[step].len()],
            });
        }
        if draft_tokens[step] >= vocab {
            return Err(AxiomError::InvalidArgument(format!(
                "draft_tokens[{step}] = {} >= vocab ({vocab})",
                draft_tokens[step]
            )));
        }
    }
    if target_probs.len() > k && target_probs[k].len() != vocab {
        return Err(AxiomError::ShapeMismatch {
            expected: vec![vocab],
            actual: vec![target_probs[k].len()],
        });
    }

    for step in 0..k {
        let tok = draft_tokens[step];
        let q = draft_probs[step][tok].max(0.0);
        let p = target_probs[step][tok].max(0.0);
        let accept_prob = if q <= 0.0 {
            if p > 0.0 {
                1.0
            } else {
                0.0
            }
        } else {
            (p / q).min(1.0)
        };
        let coin_step = u_coins[step].clamp(0.0, 1.0);
        if accept_prob == 0.0 || coin_step > accept_prob {
            // Reject at `step` and sample from residual distribution norm(max(0, p - q))
            let mut residual: Vec<f32> = (0..vocab)
                .map(|v| (target_probs[step][v] - draft_probs[step][v]).max(0.0))
                .collect();
            let sum: f32 = residual.iter().sum();
            if sum > 1e-12 && sum.is_finite() {
                for r in &mut residual {
                    *r /= sum;
                }
            } else {
                residual.clone_from(&target_probs[step]);
            }
            let chosen = sample_categorical_strict(&residual, u_coins[k])?;
            return Ok((step, chosen));
        }
    }

    // All K draft tokens accepted! Sample 1 bonus token if target_probs has K+1 distributions, else sample from last.
    let bonus_dist = if target_probs.len() > k {
        &target_probs[k]
    } else {
        &target_probs[k - 1]
    };
    let bonus = sample_categorical_strict(bonus_dist, u_coins[k])?;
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
    use metml_autograd::GradientChecker;

    #[test]
    fn mla_decoupled_rope_matches_tape_and_passes_gradcheck() {
        let mla = MlaAttention::new(8, 2, 4, 42).unwrap();
        assert!((mla.kv_cache_compression_ratio() - 4.0).abs() < 1e-6);
        let x: Vec<f32> = (0..3 * 8).map(|i| ((i as f32) * 0.23).sin() * 0.5).collect();
        let (out_eager, c_kv_eager) = mla.forward_causal(&x, 3).unwrap();
        assert_eq!(out_eager.len(), 3 * 8);
        assert_eq!(c_kv_eager.len(), 3 * 4);

        let mut tape = Tape::new();
        let vx = tape.leaf_vec(x.clone(), vec![3, 8]);
        let (v_out, v_ckv) = mla.forward_on_tape(&mut tape, vx).unwrap();
        for (a, b) in out_eager.iter().zip(tape.value(v_out).iter()) {
            assert!((a - b).abs() < 1e-5, "MLA eager vs tape mismatch: {a} vs {b}");
        }
        for (a, b) in c_kv_eager.iter().zip(tape.value(v_ckv).iter()) {
            assert!((a - b).abs() < 1e-5);
        }

        // Verify Decoupled RoPE makes MLA position-sensitive!
        let mut x_perm = x.clone();
        x_perm.swap_with_slice(&mut {
            let mut s = x.clone();
            s[0..8].copy_from_slice(&x[8..16]);
            s[8..16].copy_from_slice(&x[0..8]);
            s
        });
        let (out_perm, _) = mla.forward_causal(&x_perm, 3).unwrap();
        let diff_last: f32 = out_eager[16..24]
            .iter()
            .zip(out_perm[16..24].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(diff_last > 1e-4, "Decoupled RoPE must distinguish token order");

        // 4th-order Richardson GradientChecker on MlaAttention::forward_on_tape
        let target = vec![0.1f32; 3 * 8];
        let loss_var = tape.mse_loss(v_out, &target).unwrap();
        let ana_grads = tape.backward(loss_var);
        let checker = GradientChecker {
            eps: 1e-3,
            tol: 2e-3,
        };
        let report = checker.check(&x, &ana_grads[vx.0], |inp| {
            let mut t = Tape::new();
            let lx = t.leaf_vec(inp.to_vec(), vec![3, 8]);
            let (lo, _) = mla.forward_on_tape(&mut t, lx).unwrap();
            let loss = t.mse_loss(lo, &target).unwrap();
            t.value(loss)[0] as f64
        });
        assert!(report.passed, "MLA Tape gradcheck failed: {report:?}");

        let mut moe = AuxFreeMoE::new(16, 24, 4, 2, 7).unwrap();
        let xm = vec![0.25f32; 6 * 16];
        let (_, counts0) = moe.forward(&xm, 6).unwrap();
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
    fn speculative_verify_never_resamples_zero_prob_rejected_token_at_zero_coin() {
        // Token 0 is proposed by draft with 0.90, but target gives 0.05 -> rejected!
        // Residual mass on token 0 is max(0, 0.05 - 0.90) = 0.0!
        // Even when u_coins[1] == 0.0, token 0 MUST NOT be resampled!
        let draft_toks = [0usize];
        let draft_p = vec![vec![0.90, 0.05, 0.05]];
        let target_p = vec![vec![0.05, 0.25, 0.70]];
        let coins = [0.5f32, 0.0];
        let (accepted, resampled) =
            speculative_verify_step(&draft_toks, &draft_p, &target_p, &coins).unwrap();
        assert_eq!(accepted, 0);
        assert_eq!(resampled, 1, "u_coin=0.0 must select first POSITIVE residual token (1), never 0");
    }

    #[test]
    fn rectified_flow_learns_both_linear_and_nonlinear_transport_and_dit_kan_work() {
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
        assert!(
            (gen[0] - 2.0).abs() < 0.05 && (gen[1] + 1.5).abs() < 0.05,
            "gen={gen:?}"
        );

        // Nonlinear parabolic transport: (u, 0) -> (u, u^2 - 0.5) for u in {-1, 0, +1}
        // Any affine map `A x + b` is forced to give the midpoint `0.5 * (y(-1) + y(+1)) = +0.5` at u=0,
        // whereas the true nonlinear target at u=0 is `-0.5`!
        let mut rf_nl = RectifiedFlowMatcher::new(2);
        let pairs = [
            ([-1.0f32, 0.0], [-1.0f32, 0.5]),
            ([0.0f32, 0.0], [0.0f32, -0.5]),
            ([1.0f32, 0.0], [1.0f32, 0.5]),
        ];
        for epoch in 0..260 {
            let t = ((epoch % 8) as f32 + 0.5) / 8.0;
            for (src, dst) in &pairs {
                let _ = rf_nl.train_step(src, dst, t, 0.08);
            }
        }
        let s_neg = rf_nl.sample_heun(&[-1.0, 0.0], 10);
        let s_zero = rf_nl.sample_heun(&[0.0, 0.0], 10);
        let s_pos = rf_nl.sample_heun(&[1.0, 0.0], 10);
        assert!(
            s_neg[1] > 0.25 && s_pos[1] > 0.25 && s_zero[1] < -0.25,
            "nonlinear flow failed: neg={s_neg:?}, zero={s_zero:?}, pos={s_pos:?}"
        );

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

    #[test]
    fn adversarial_dit_adaln_forward_matches_forward_on_tape_rmsnorm() {
        let mut dit = DiTBlockAdaLnZero::new(8, 4, 2027);
        for (i, w) in dit.w_adaln.iter_mut().enumerate() {
            *w = ((i as f32) * 0.37).sin() * 0.4;
        }
        // Non-zero mean input so RMSNorm vs mean-subtracting LayerNorm would diverge if inconsistent
        let x = [1.5f32, 2.2, 0.8, 3.1, 1.9, 2.7, 1.2, 2.4];
        let c = [0.6f32, -0.4, 0.9, 0.25];
        let y_eager = dit.forward(&x, &c).unwrap();

        let mut tape = Tape::new();
        let vx = tape.leaf_vec(x.to_vec(), vec![1, 8]);
        let vc = tape.leaf_vec(c.to_vec(), vec![1, 4]);
        let vy = dit.forward_on_tape(&mut tape, vx, vc).unwrap();
        let y_tape = tape.value(vy);
        for (a, b) in y_eager.iter().zip(y_tape.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "DiT eager vs Tape RMSNorm mismatch: {a} vs {b}"
            );
        }
    }
}
