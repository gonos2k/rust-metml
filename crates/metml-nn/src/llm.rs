//! Complete trainable & inferable Decoder-Only Transformer (`MetLm`) with GQA, RoPE/YaRN,
//! RMSNorm, SwiGLU, verified Safetensors checkpointing, and $O(T)$ incremental Paged-KV decoding.

use crate::kv_cache::{KvBlockId, PagedKvCache};
use crate::optim::{clip_grad_norm, AdamW};
use crate::rope::{RopeConfig, RopeTable};
use metml_autograd::{GradHealthMonitor, GradHealthReport, Tape};
use metml_core::{AxiomError, AxiomResult, Philox4x32};
use metml_hal::{matmul_f32, softmax_row_f32};
use metml_tensor::{load_safetensors, save_safetensors, Finite, Tensor};
use std::collections::BTreeMap;
use std::path::Path;

/// Architecture hyperparameters for `MetLm` (Meteorological & Scientific Local Language Model).
#[derive(Debug, Clone, Copy)]
pub struct MetLmConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ffn_dim: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
}

/// Backward-compatible alias for `MetLmConfig`.
pub type AxiomLmConfig = MetLmConfig;

#[derive(Debug, Clone)]
struct BlockParams {
    norm_attn: Vec<f32>, // [d_model]
    wq: Vec<f32>,        // [d_model, d_model]
    wk: Vec<f32>,        // [d_model, kv_dim]
    wv: Vec<f32>,        // [d_model, kv_dim]
    wo: Vec<f32>,        // [d_model, d_model]
    norm_ffn: Vec<f32>,  // [d_model]
    w_gate: Vec<f32>,    // [d_model, ffn_dim]
    w_up: Vec<f32>,      // [d_model, ffn_dim]
    w_down: Vec<f32>,    // [ffn_dim, d_model]
}

/// Complete Pure-Rust Decoder-Only Language Model (`MetLm`: Pre-RMSNorm + GQA + RoPE/YaRN + SwiGLU).
#[derive(Debug, Clone)]
pub struct MetLm {
    pub cfg: MetLmConfig,
    tok_emb: Vec<f32>, // [vocab_size, d_model]
    blocks: Vec<BlockParams>,
    final_norm: Vec<f32>, // [d_model]
    lm_head: Vec<f32>,    // [d_model, vocab_size]
    rope: RopeTable,
}

/// Backward-compatible alias for `MetLm`.
pub type AxiomLm = MetLm;

#[inline]
fn silu_scalar(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn rmsnorm_1d(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let d = x.len();
    let mean_sq = x
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        / (d.max(1) as f64);
    let inv_rms = (1.0 / (mean_sq + eps as f64).sqrt()) as f32;
    x.iter()
        .zip(weight.iter())
        .map(|(&xi, &wi)| xi * inv_rms * wi)
        .collect()
}

impl MetLm {
    pub fn new(cfg: MetLmConfig, seed: u64) -> Self {
        assert!(cfg.vocab_size > 0, "MetLmConfig::vocab_size must be > 0");
        assert!(cfg.d_model > 0, "MetLmConfig::d_model must be > 0");
        assert!(cfg.n_layers > 0, "MetLmConfig::n_layers must be > 0");
        assert!(cfg.n_heads > 0, "MetLmConfig::n_heads must be > 0");
        assert!(cfg.n_kv_heads > 0, "MetLmConfig::n_kv_heads must be > 0");
        assert!(cfg.ffn_dim > 0, "MetLmConfig::ffn_dim must be > 0");
        assert!(
            cfg.rms_eps.is_finite() && cfg.rms_eps > 0.0,
            "MetLmConfig::rms_eps must be finite and > 0"
        );
        assert_eq!(cfg.d_model % cfg.n_heads, 0);
        assert_eq!(cfg.n_heads % cfg.n_kv_heads, 0);
        let head_dim = cfg.d_model / cfg.n_heads;
        assert!(
            head_dim.is_multiple_of(2),
            "MetLm head_dim ({head_dim}) must be even for RoPE"
        );
        let kv_dim = cfg.n_kv_heads * head_dim;
        let rng = Philox4x32::new(seed, 0);

        let init = |len: usize, fan_in: usize, stream: u64| -> Vec<f32> {
            let mut v = vec![0.0f32; len];
            let std = (1.0 / (fan_in.max(1) as f32)).sqrt() * 0.5;
            rng.split(stream).fill_normal_indexed(&mut v, 0.0, std);
            v
        };

        let tok_emb = init(cfg.vocab_size * cfg.d_model, cfg.d_model, 1);
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let s = 100 + (l as u64) * 16;
            blocks.push(BlockParams {
                norm_attn: vec![1.0; cfg.d_model],
                wq: init(cfg.d_model * cfg.d_model, cfg.d_model, s + 1),
                wk: init(cfg.d_model * kv_dim, cfg.d_model, s + 2),
                wv: init(cfg.d_model * kv_dim, cfg.d_model, s + 3),
                wo: init(cfg.d_model * cfg.d_model, cfg.d_model, s + 4),
                norm_ffn: vec![1.0; cfg.d_model],
                w_gate: init(cfg.d_model * cfg.ffn_dim, cfg.d_model, s + 5),
                w_up: init(cfg.d_model * cfg.ffn_dim, cfg.d_model, s + 6),
                w_down: init(cfg.ffn_dim * cfg.d_model, cfg.ffn_dim, s + 7),
            });
        }
        let final_norm = vec![1.0; cfg.d_model];
        let lm_head = init(cfg.d_model * cfg.vocab_size, cfg.d_model, 999);
        let rope = RopeTable::new(RopeConfig::standard(head_dim), cfg.max_seq_len.max(1));

        Self {
            cfg,
            tok_emb,
            blocks,
            final_norm,
            lm_head,
            rope,
        }
    }

    pub fn param_count(&self) -> usize {
        self.param_sizes().iter().sum()
    }

    pub fn param_sizes(&self) -> Vec<usize> {
        let mut sizes = vec![self.tok_emb.len()];
        for b in &self.blocks {
            sizes.extend_from_slice(&[
                b.norm_attn.len(),
                b.wq.len(),
                b.wk.len(),
                b.wv.len(),
                b.wo.len(),
                b.norm_ffn.len(),
                b.w_gate.len(),
                b.w_up.len(),
                b.w_down.len(),
            ]);
        }
        sizes.push(self.final_norm.len());
        sizes.push(self.lm_head.len());
        sizes
    }

    fn validate_tokens(&self, tokens: &[usize]) -> AxiomResult<()> {
        if tokens.is_empty() {
            return Err(AxiomError::InvalidArgument(
                "MetLm token sequence must not be empty".to_string(),
            ));
        }
        for &tok in tokens {
            if tok >= self.cfg.vocab_size {
                return Err(AxiomError::InvalidArgument(format!(
                    "token id {tok} >= vocab_size {}",
                    self.cfg.vocab_size
                )));
            }
        }
        Ok(())
    }

    /// Execute one full forward (with RoPE on every layer's Q & K) + reverse-mode Tape backward + AdamW update step.
    pub fn train_step(
        &mut self,
        input_tokens: &[usize],
        target_tokens: &[usize],
        optim: &mut AdamW,
        monitor: &mut GradHealthMonitor,
        lr: f32,
        max_grad_norm: f32,
    ) -> AxiomResult<(f32, GradHealthReport)> {
        self.validate_tokens(input_tokens)?;
        self.validate_tokens(target_tokens)?;
        if input_tokens.len() != target_tokens.len() {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![input_tokens.len()],
                actual: vec![target_tokens.len()],
            });
        }

        let head_dim = self.cfg.d_model / self.cfg.n_heads;
        let kv_dim = self.cfg.n_kv_heads * head_dim;
        let (cos_tbl, sin_tbl) = self.rope.cos_sin_tables(input_tokens.len());

        let mut tape = Tape::new();
        let mut param_vars = Vec::new();

        let v_emb = tape.leaf_vec(
            self.tok_emb.clone(),
            vec![self.cfg.vocab_size, self.cfg.d_model],
        );
        param_vars.push(v_emb);
        let mut h = tape.embedding(v_emb, input_tokens)?;

        for b in &self.blocks {
            let v_na = tape.leaf_vec(b.norm_attn.clone(), vec![self.cfg.d_model]);
            let v_wq = tape.leaf_vec(b.wq.clone(), vec![self.cfg.d_model, self.cfg.d_model]);
            let v_wk = tape.leaf_vec(b.wk.clone(), vec![self.cfg.d_model, kv_dim]);
            let v_wv = tape.leaf_vec(b.wv.clone(), vec![self.cfg.d_model, kv_dim]);
            let v_wo = tape.leaf_vec(b.wo.clone(), vec![self.cfg.d_model, self.cfg.d_model]);
            let v_nf = tape.leaf_vec(b.norm_ffn.clone(), vec![self.cfg.d_model]);
            let v_wg = tape.leaf_vec(b.w_gate.clone(), vec![self.cfg.d_model, self.cfg.ffn_dim]);
            let v_wu = tape.leaf_vec(b.w_up.clone(), vec![self.cfg.d_model, self.cfg.ffn_dim]);
            let v_wd = tape.leaf_vec(b.w_down.clone(), vec![self.cfg.ffn_dim, self.cfg.d_model]);
            param_vars.extend_from_slice(&[v_na, v_wq, v_wk, v_wv, v_wo, v_nf, v_wg, v_wu, v_wd]);

            let h_norm = tape.rmsnorm(h, v_na, self.cfg.rms_eps)?;
            let q_raw = tape.matmul(h_norm, v_wq)?;
            let k_raw = tape.matmul(h_norm, v_wk)?;
            let q = tape.rope(q_raw, &cos_tbl, &sin_tbl, self.cfg.n_heads, head_dim, 0)?;
            let k = tape.rope(k_raw, &cos_tbl, &sin_tbl, self.cfg.n_kv_heads, head_dim, 0)?;
            let v = tape.matmul(h_norm, v_wv)?;
            let attn = tape.causal_gqa_attention(
                q,
                k,
                v,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                head_dim,
            )?;
            let attn_proj = tape.matmul(attn, v_wo)?;
            h = tape.add(h, attn_proj)?;

            let ffn_norm = tape.rmsnorm(h, v_nf, self.cfg.rms_eps)?;
            let gate = tape.matmul(ffn_norm, v_wg)?;
            let up = tape.matmul(ffn_norm, v_wu)?;
            let glu = tape.swiglu(gate, up)?;
            let down = tape.matmul(glu, v_wd)?;
            h = tape.add(h, down)?;
        }

        let v_fn = tape.leaf_vec(self.final_norm.clone(), vec![self.cfg.d_model]);
        let v_lm = tape.leaf_vec(
            self.lm_head.clone(),
            vec![self.cfg.d_model, self.cfg.vocab_size],
        );
        param_vars.push(v_fn);
        param_vars.push(v_lm);

        let h_final = tape.rmsnorm(h, v_fn, self.cfg.rms_eps)?;
        let logits = tape.matmul(h_final, v_lm)?;
        let loss_var = tape.cross_entropy(logits, target_tokens)?;
        let loss_val = tape.value(loss_var)[0];

        let all_grads = tape.backward(loss_var);
        let mut p_grads: Vec<Vec<f32>> =
            param_vars.iter().map(|v| all_grads[v.0].clone()).collect();
        let mut grad_refs_mut: Vec<&mut [f32]> =
            p_grads.iter_mut().map(Vec::as_mut_slice).collect();
        let _pre_norm = clip_grad_norm(&mut grad_refs_mut, max_grad_norm);
        let grad_refs: Vec<&[f32]> = grad_refs_mut.iter().map(|s| &**s).collect();
        let health = monitor.inspect(&grad_refs);

        let mut param_refs: Vec<&mut [f32]> = Vec::with_capacity(param_vars.len());
        param_refs.push(&mut self.tok_emb);
        for b in &mut self.blocks {
            param_refs.push(&mut b.norm_attn);
            param_refs.push(&mut b.wq);
            param_refs.push(&mut b.wk);
            param_refs.push(&mut b.wv);
            param_refs.push(&mut b.wo);
            param_refs.push(&mut b.norm_ffn);
            param_refs.push(&mut b.w_gate);
            param_refs.push(&mut b.w_up);
            param_refs.push(&mut b.w_down);
        }
        param_refs.push(&mut self.final_norm);
        param_refs.push(&mut self.lm_head);

        optim.step(&mut param_refs, &grad_refs, Some(lr));
        Ok((loss_val, health))
    }

    /// Full-sequence forward logits `[seq_len, vocab_size]` with RoPE on every layer's Q & K.
    pub fn forward_logits(&self, tokens: &[usize]) -> AxiomResult<Vec<f32>> {
        self.validate_tokens(tokens)?;
        let head_dim = self.cfg.d_model / self.cfg.n_heads;
        let kv_dim = self.cfg.n_kv_heads * head_dim;
        let (cos_tbl, sin_tbl) = self.rope.cos_sin_tables(tokens.len());

        let mut tape = Tape::new();
        let v_emb = tape.leaf_vec(
            self.tok_emb.clone(),
            vec![self.cfg.vocab_size, self.cfg.d_model],
        );
        let mut h = tape.embedding(v_emb, tokens)?;
        for b in &self.blocks {
            let v_na = tape.leaf_vec(b.norm_attn.clone(), vec![self.cfg.d_model]);
            let v_wq = tape.leaf_vec(b.wq.clone(), vec![self.cfg.d_model, self.cfg.d_model]);
            let v_wk = tape.leaf_vec(b.wk.clone(), vec![self.cfg.d_model, kv_dim]);
            let v_wv = tape.leaf_vec(b.wv.clone(), vec![self.cfg.d_model, kv_dim]);
            let v_wo = tape.leaf_vec(b.wo.clone(), vec![self.cfg.d_model, self.cfg.d_model]);
            let v_nf = tape.leaf_vec(b.norm_ffn.clone(), vec![self.cfg.d_model]);
            let v_wg = tape.leaf_vec(b.w_gate.clone(), vec![self.cfg.d_model, self.cfg.ffn_dim]);
            let v_wu = tape.leaf_vec(b.w_up.clone(), vec![self.cfg.d_model, self.cfg.ffn_dim]);
            let v_wd = tape.leaf_vec(b.w_down.clone(), vec![self.cfg.ffn_dim, self.cfg.d_model]);

            let h_norm = tape.rmsnorm(h, v_na, self.cfg.rms_eps)?;
            let q_raw = tape.matmul(h_norm, v_wq)?;
            let k_raw = tape.matmul(h_norm, v_wk)?;
            let q = tape.rope(q_raw, &cos_tbl, &sin_tbl, self.cfg.n_heads, head_dim, 0)?;
            let k = tape.rope(k_raw, &cos_tbl, &sin_tbl, self.cfg.n_kv_heads, head_dim, 0)?;
            let v = tape.matmul(h_norm, v_wv)?;
            let attn = tape.causal_gqa_attention(
                q,
                k,
                v,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                head_dim,
            )?;
            let attn_proj = tape.matmul(attn, v_wo)?;
            h = tape.add(h, attn_proj)?;

            let ffn_norm = tape.rmsnorm(h, v_nf, self.cfg.rms_eps)?;
            let gate = tape.matmul(ffn_norm, v_wg)?;
            let up = tape.matmul(ffn_norm, v_wu)?;
            let glu = tape.swiglu(gate, up)?;
            let down = tape.matmul(glu, v_wd)?;
            h = tape.add(h, down)?;
        }
        let v_fn = tape.leaf_vec(self.final_norm.clone(), vec![self.cfg.d_model]);
        let v_lm = tape.leaf_vec(
            self.lm_head.clone(),
            vec![self.cfg.d_model, self.cfg.vocab_size],
        );
        let h_final = tape.rmsnorm(h, v_fn, self.cfg.rms_eps)?;
        let logits = tape.matmul(h_final, v_lm)?;
        Ok(tape.value(logits).to_vec())
    }

    /// Tape-free $O(1)$-projection / $O(T)$-paged-attention incremental single-token decode step:
    /// computes exact rotary-encoded multi-layer K/V for `token_id` at position `pos`, appends
    /// them into `kv_cache` / `page_table`, attends over cached `[0..=pos]` K/V per layer, and
    /// returns next-token logits `[vocab_size]`.
    pub fn forward_decode_token(
        &self,
        token_id: usize,
        pos: usize,
        kv_cache: &mut PagedKvCache,
        page_table: &mut Vec<KvBlockId>,
    ) -> AxiomResult<Vec<f32>> {
        if token_id >= self.cfg.vocab_size {
            return Err(AxiomError::InvalidArgument(format!(
                "token_id {token_id} >= vocab_size {}",
                self.cfg.vocab_size
            )));
        }
        let d = self.cfg.d_model;
        let head_dim = d / self.cfg.n_heads;
        let kv_dim = self.cfg.n_kv_heads * head_dim;
        if kv_cache.kv_dim != kv_dim {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![kv_dim],
                actual: vec![kv_cache.kv_dim],
            });
        }
        kv_cache.ensure_layers(self.cfg.n_layers);
        let cached_len = kv_cache.sequence_len(page_table);
        if cached_len != pos {
            return Err(AxiomError::InvalidArgument(format!(
                "forward_decode_token pos ({pos}) != cached KV length ({cached_len})"
            )));
        }

        let (bid, slot) = kv_cache.reserve_token_slot(page_table)?;
        let mut h = self.tok_emb[token_id * d..(token_id + 1) * d].to_vec();

        let group = self.cfg.n_heads / self.cfg.n_kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut q = vec![0.0f32; d];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; d];
        let mut attn_proj = vec![0.0f32; d];
        let mut gate = vec![0.0f32; self.cfg.ffn_dim];
        let mut up = vec![0.0f32; self.cfg.ffn_dim];
        let mut glu = vec![0.0f32; self.cfg.ffn_dim];
        let mut down = vec![0.0f32; d];
        let mut scores = vec![0.0f32; pos + 1];
        let mut probs = vec![0.0f32; pos + 1];

        for (layer_idx, b) in self.blocks.iter().enumerate() {
            let h_norm = rmsnorm_1d(&h, &b.norm_attn, self.cfg.rms_eps);
            matmul_f32(&h_norm, &b.wq, &mut q, 1, d, d);
            matmul_f32(&h_norm, &b.wk, &mut k, 1, d, kv_dim);
            matmul_f32(&h_norm, &b.wv, &mut v, 1, d, kv_dim);

            self.rope
                .apply_token_inplace(&mut q, self.cfg.n_heads, pos);
            self.rope
                .apply_token_inplace(&mut k, self.cfg.n_kv_heads, pos);
            kv_cache.write_layer_slot(bid, slot, layer_idx, &k, &v)?;

            attn_out.fill(0.0);
            for qh in 0..self.cfg.n_heads {
                let kvh = qh / group;
                let q_slice = &q[qh * head_dim..(qh + 1) * head_dim];
                let kv_off = kvh * head_dim;

                for (s, score_slot) in scores.iter_mut().enumerate() {
                    let (k_s, _) = kv_cache.read_sequence_layer_kv(page_table, s, layer_idx)?;
                    let mut dot = 0.0f32;
                    for j in 0..head_dim {
                        dot += q_slice[j] * k_s[kv_off + j];
                    }
                    *score_slot = dot * scale;
                }
                softmax_row_f32(&scores, &mut probs);

                let out_slice = &mut attn_out[qh * head_dim..(qh + 1) * head_dim];
                for (s, &p) in probs.iter().enumerate() {
                    let (_, v_s) = kv_cache.read_sequence_layer_kv(page_table, s, layer_idx)?;
                    for j in 0..head_dim {
                        out_slice[j] += p * v_s[kv_off + j];
                    }
                }
            }

            matmul_f32(&attn_out, &b.wo, &mut attn_proj, 1, d, d);
            for i in 0..d {
                h[i] += attn_proj[i];
            }

            let ffn_norm = rmsnorm_1d(&h, &b.norm_ffn, self.cfg.rms_eps);
            matmul_f32(&ffn_norm, &b.w_gate, &mut gate, 1, d, self.cfg.ffn_dim);
            matmul_f32(&ffn_norm, &b.w_up, &mut up, 1, d, self.cfg.ffn_dim);
            for i in 0..self.cfg.ffn_dim {
                glu[i] = silu_scalar(gate[i]) * up[i];
            }
            matmul_f32(&glu, &b.w_down, &mut down, 1, self.cfg.ffn_dim, d);
            for i in 0..d {
                h[i] += down[i];
            }
        }

        let h_final = rmsnorm_1d(&h, &self.final_norm, self.cfg.rms_eps);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        matmul_f32(&h_final, &self.lm_head, &mut logits, 1, d, self.cfg.vocab_size);
        Ok(logits)
    }

    /// True incremental greedy autoregressive generation backed by `PagedKvCache` & `RopeTable`.
    ///
    /// Supports both fresh empty `page_table`s and pre-populated prefix `page_table`s returned by
    /// `RadixPrefixCache::match_prefix_retained` (`cached_len < prompt.len()`).
    pub fn generate_greedy(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        kv_cache: &mut PagedKvCache,
        page_table: &mut Vec<KvBlockId>,
    ) -> AxiomResult<Vec<usize>> {
        self.validate_tokens(prompt)?;
        kv_cache.ensure_layers(self.cfg.n_layers);

        let mut cached_len = kv_cache.sequence_len(page_table);
        if cached_len > prompt.len() {
            return Err(AxiomError::InvalidArgument(format!(
                "pre-populated page_table length ({cached_len}) exceeds prompt length ({})",
                prompt.len()
            )));
        }
        // If all prompt tokens were pre-matched in full blocks, drop the final block so we recompute
        // exact logits at `prompt.len() - 1` cleanly.
        if cached_len == prompt.len() {
            if let Some(last_blk) = page_table.pop() {
                kv_cache.release_block(last_blk);
            }
            cached_len = kv_cache.sequence_len(page_table);
        }

        let mut seq = prompt.to_vec();
        let mut last_logits = Vec::new();
        for (offset, &tok) in prompt[cached_len..].iter().enumerate() {
            let pos = cached_len + offset;
            last_logits = self.forward_decode_token(tok, pos, kv_cache, page_table)?;
        }

        for step in 0..max_new_tokens {
            if seq.len() >= self.cfg.max_seq_len {
                break;
            }
            let next_tok = last_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let next_pos = seq.len();
            seq.push(next_tok);

            let need_more = step + 1 < max_new_tokens && seq.len() < self.cfg.max_seq_len;
            let tail_has_slot = page_table.last().is_some_and(|&id| {
                kv_cache.block_filled(id) < kv_cache.block_size
                    && kv_cache.block_ref_count(id) == 1
            });
            if need_more {
                last_logits =
                    self.forward_decode_token(next_tok, next_pos, kv_cache, page_table)?;
            } else if tail_has_slot || kv_cache.free_blocks() > 0 {
                // Populate the final generated token's KV so `page_table` covers the full sequence
                // for immediate `RadixPrefixCache` registration or multi-turn continuation.
                let _ = self.forward_decode_token(next_tok, next_pos, kv_cache, page_table)?;
            }
        }
        Ok(seq)
    }

    /// Export all model parameters to a standard Safetensors v1 file.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> AxiomResult<()> {
        let head_dim = self.cfg.d_model / self.cfg.n_heads;
        let kv_dim = self.cfg.n_kv_heads * head_dim;
        let mut map = BTreeMap::new();
        map.insert(
            "tok_emb".to_string(),
            Tensor::<Finite>::from_vec(
                self.tok_emb.clone(),
                vec![self.cfg.vocab_size, self.cfg.d_model],
            )?,
        );
        for (l, b) in self.blocks.iter().enumerate() {
            map.insert(
                format!("layers.{l}.norm_attn"),
                Tensor::from_vec(b.norm_attn.clone(), vec![self.cfg.d_model])?,
            );
            map.insert(
                format!("layers.{l}.wq"),
                Tensor::from_vec(b.wq.clone(), vec![self.cfg.d_model, self.cfg.d_model])?,
            );
            map.insert(
                format!("layers.{l}.wk"),
                Tensor::from_vec(b.wk.clone(), vec![self.cfg.d_model, kv_dim])?,
            );
            map.insert(
                format!("layers.{l}.wv"),
                Tensor::from_vec(b.wv.clone(), vec![self.cfg.d_model, kv_dim])?,
            );
            map.insert(
                format!("layers.{l}.wo"),
                Tensor::from_vec(b.wo.clone(), vec![self.cfg.d_model, self.cfg.d_model])?,
            );
            map.insert(
                format!("layers.{l}.norm_ffn"),
                Tensor::from_vec(b.norm_ffn.clone(), vec![self.cfg.d_model])?,
            );
            map.insert(
                format!("layers.{l}.w_gate"),
                Tensor::from_vec(b.w_gate.clone(), vec![self.cfg.d_model, self.cfg.ffn_dim])?,
            );
            map.insert(
                format!("layers.{l}.w_up"),
                Tensor::from_vec(b.w_up.clone(), vec![self.cfg.d_model, self.cfg.ffn_dim])?,
            );
            map.insert(
                format!("layers.{l}.w_down"),
                Tensor::from_vec(b.w_down.clone(), vec![self.cfg.ffn_dim, self.cfg.d_model])?,
            );
        }
        map.insert(
            "final_norm".to_string(),
            Tensor::from_vec(self.final_norm.clone(), vec![self.cfg.d_model])?,
        );
        map.insert(
            "lm_head".to_string(),
            Tensor::from_vec(
                self.lm_head.clone(),
                vec![self.cfg.d_model, self.cfg.vocab_size],
            )?,
        );
        save_safetensors(path, &map)
    }

    /// Reload weights from a verified zero-pickle Safetensors v1 checkpoint, validating
    /// presence and exact shape of every tensor before mutating `self`.
    pub fn load_checkpoint(&mut self, path: impl AsRef<Path>) -> AxiomResult<()> {
        let map = load_safetensors(path)?;
        let get_checked = |name: &str, expected_shape: &[usize]| -> AxiomResult<Vec<f32>> {
            let t = map.get(name).ok_or_else(|| {
                AxiomError::IoError(format!("Safetensors checkpoint missing tensor '{name}'"))
            })?;
            if t.shape() != expected_shape {
                return Err(AxiomError::ShapeMismatch {
                    expected: expected_shape.to_vec(),
                    actual: t.shape().to_vec(),
                });
            }
            Ok(t.to_vec_f32())
        };

        let d = self.cfg.d_model;
        let head_dim = d / self.cfg.n_heads;
        let kv_dim = self.cfg.n_kv_heads * head_dim;

        let new_tok_emb = get_checked("tok_emb", &[self.cfg.vocab_size, d])?;
        let mut new_blocks = Vec::with_capacity(self.blocks.len());
        for l in 0..self.blocks.len() {
            new_blocks.push(BlockParams {
                norm_attn: get_checked(&format!("layers.{l}.norm_attn"), &[d])?,
                wq: get_checked(&format!("layers.{l}.wq"), &[d, d])?,
                wk: get_checked(&format!("layers.{l}.wk"), &[d, kv_dim])?,
                wv: get_checked(&format!("layers.{l}.wv"), &[d, kv_dim])?,
                wo: get_checked(&format!("layers.{l}.wo"), &[d, d])?,
                norm_ffn: get_checked(&format!("layers.{l}.norm_ffn"), &[d])?,
                w_gate: get_checked(&format!("layers.{l}.w_gate"), &[d, self.cfg.ffn_dim])?,
                w_up: get_checked(&format!("layers.{l}.w_up"), &[d, self.cfg.ffn_dim])?,
                w_down: get_checked(&format!("layers.{l}.w_down"), &[self.cfg.ffn_dim, d])?,
            });
        }
        let new_final_norm = get_checked("final_norm", &[d])?;
        let new_lm_head = get_checked("lm_head", &[d, self.cfg.vocab_size])?;

        self.tok_emb = new_tok_emb;
        self.blocks = new_blocks;
        self.final_norm = new_final_norm;
        self.lm_head = new_lm_head;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::RadixPrefixCache;

    #[test]
    fn axiom_lm_converges_and_rope_distinguishes_token_order() {
        let cfg = MetLmConfig {
            vocab_size: 16,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rms_eps: 1e-5,
        };
        let mut model = MetLm::new(cfg, 2027);

        // Prove RoPE makes final-position logits sensitive to historical token order `[1, 2, 3]` vs `[2, 1, 3]`!
        // Without RoPE, causal self-attention at position 2 (`tok = 3`) is permutation-invariant over `{1, 2}`!
        let logits_a = model.forward_logits(&[1, 2, 3]).unwrap();
        let logits_b = model.forward_logits(&[2, 1, 3]).unwrap();
        let last_a = &logits_a[2 * 16..3 * 16];
        let last_b = &logits_b[2 * 16..3 * 16];
        let max_order_diff = last_a
            .iter()
            .zip(last_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_order_diff > 1e-3,
            "RoPE must break permutation symmetry at final query token (diff={max_order_diff})"
        );

        let mut optim = AdamW::new(&model.param_sizes(), 2e-2, 0.01);
        let mut mon = GradHealthMonitor::new();
        let inp = [1, 2, 3, 4, 5, 6, 7];
        let tgt = [2, 3, 4, 5, 6, 7, 8];

        let (first_loss, _) = model
            .train_step(&inp, &tgt, &mut optim, &mut mon, 2e-2, 1.0)
            .unwrap();
        let mut last_loss = first_loss;
        for _ in 0..35 {
            let (l, health) = model
                .train_step(&inp, &tgt, &mut optim, &mut mon, 2e-2, 1.0)
                .unwrap();
            assert!(health.all_finite);
            last_loss = l;
        }
        assert!(
            last_loss < first_loss * 0.25,
            "model did not converge: first={first_loss:.4}, last={last_loss:.4}"
        );

        // Prove incremental PagedKvCache decode matches full-sequence `forward_logits` numerically and token-for-token!
        let kv_dim = cfg.n_kv_heads * (cfg.d_model / cfg.n_heads);
        let mut kv_cache = PagedKvCache::new(16, 2, kv_dim);
        let mut page_table = Vec::new();
        let prompt = [1usize, 2, 3];
        let gen = model
            .generate_greedy(&prompt, 4, &mut kv_cache, &mut page_table)
            .unwrap();
        assert_eq!(gen.len(), 7);
        assert_eq!(kv_cache.sequence_len(&page_table), 7);

        let full_logits = model.forward_logits(&gen[..6]).unwrap();
        for pos in 2..6 {
            let row = &full_logits[pos * cfg.vocab_size..(pos + 1) * cfg.vocab_size];
            let expected_tok = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(gen[pos + 1], expected_tok, "mismatch at decode pos {pos}");
        }

        // Also verify RadixPrefixCache retained reuse produces the exact same continuation!
        let mut radix = RadixPrefixCache::new(2);
        radix
            .insert_prefix_retained(&gen, &page_table, &mut kv_cache)
            .unwrap();
        let (matched, mut reused_pages) = radix.match_prefix_retained(&prompt, &mut kv_cache);
        assert_eq!(matched, 2);
        let gen_reused = model
            .generate_greedy(&prompt, 4, &mut kv_cache, &mut reused_pages)
            .unwrap();
        assert_eq!(gen_reused, gen);
    }

    #[test]
    fn load_checkpoint_rejects_missing_or_mismatched_tensors_cleanly() {
        let cfg = MetLmConfig {
            vocab_size: 8,
            d_model: 8,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            ffn_dim: 16,
            max_seq_len: 16,
            rms_eps: 1e-5,
        };
        let mut model = MetLm::new(cfg, 1);
        let bad_path = std::env::temp_dir().join("metlm_incomplete_test.safetensors");
        let mut incomplete = BTreeMap::new();
        incomplete.insert(
            "tok_emb".to_string(),
            Tensor::<Finite>::zeros(vec![8, 8]),
        );
        save_safetensors(&bad_path, &incomplete).unwrap();
        assert!(model.load_checkpoint(&bad_path).is_err());
        let _ = std::fs::remove_file(&bad_path);
    }
}
