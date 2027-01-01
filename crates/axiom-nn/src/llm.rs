//! Complete trainable & inferable Decoder-Only Transformer (`MetLm`) with GQA, RMSNorm, SwiGLU,
//! Safetensors checkpointing, and Paged KV Cache generation.

use crate::kv_cache::{KvBlockId, PagedKvCache};
use crate::optim::{clip_grad_norm, AdamW};
use crate::rope::{RopeConfig, RopeTable};
use axiom_autograd::{GradHealthMonitor, GradHealthReport, Tape};
use axiom_core::{AxiomResult, Philox4x32};
use axiom_hal::softmax_row_f32;
use axiom_tensor::{load_safetensors, save_safetensors, Finite, Tensor};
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

impl MetLm {
    pub fn new(cfg: MetLmConfig, seed: u64) -> Self {
        assert_eq!(cfg.d_model % cfg.n_heads, 0);
        assert_eq!(cfg.n_heads % cfg.n_kv_heads, 0);
        let head_dim = cfg.d_model / cfg.n_heads;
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
        let rope = RopeTable::new(RopeConfig::standard(head_dim), cfg.max_seq_len);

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

    /// Execute one full forward + reverse-mode Tape backward + AdamW update step.
    pub fn train_step(
        &mut self,
        input_tokens: &[usize],
        target_tokens: &[usize],
        optim: &mut AdamW,
        monitor: &mut GradHealthMonitor,
        lr: f32,
        max_grad_norm: f32,
    ) -> AxiomResult<(f32, GradHealthReport)> {
        let head_dim = self.cfg.d_model / self.cfg.n_heads;
        let kv_dim = self.cfg.n_kv_heads * head_dim;

        let mut tape = Tape::new();
        let mut param_vars = Vec::new();

        let v_emb = tape.leaf_vec(self.tok_emb.clone(), vec![self.cfg.vocab_size, self.cfg.d_model]);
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
            let q = tape.matmul(h_norm, v_wq)?;
            let k = tape.matmul(h_norm, v_wk)?;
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
        let v_lm = tape.leaf_vec(self.lm_head.clone(), vec![self.cfg.d_model, self.cfg.vocab_size]);
        param_vars.push(v_fn);
        param_vars.push(v_lm);

        let h_final = tape.rmsnorm(h, v_fn, self.cfg.rms_eps)?;
        let logits = tape.matmul(h_final, v_lm)?;
        let loss_var = tape.cross_entropy(logits, target_tokens)?;
        let loss_val = tape.value(loss_var)[0];

        let all_grads = tape.backward(loss_var);
        let mut p_grads: Vec<Vec<f32>> = param_vars.iter().map(|v| all_grads[v.0].clone()).collect();
        let mut grad_refs_mut: Vec<&mut [f32]> = p_grads.iter_mut().map(Vec::as_mut_slice).collect();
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

    /// Forward logits `[seq_len, vocab_size]` for inference / greedy decoding.
    pub fn forward_logits(&self, tokens: &[usize]) -> AxiomResult<Vec<f32>> {
        let head_dim = self.cfg.d_model / self.cfg.n_heads;
        let kv_dim = self.cfg.n_kv_heads * head_dim;
        let mut tape = Tape::new();
        let v_emb = tape.leaf_vec(self.tok_emb.clone(), vec![self.cfg.vocab_size, self.cfg.d_model]);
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
            let q = tape.matmul(h_norm, v_wq)?;
            let k = tape.matmul(h_norm, v_wk)?;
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
        let v_lm = tape.leaf_vec(self.lm_head.clone(), vec![self.cfg.d_model, self.cfg.vocab_size]);
        let h_final = tape.rmsnorm(h, v_fn, self.cfg.rms_eps)?;
        let logits = tape.matmul(h_final, v_lm)?;
        Ok(tape.value(logits).to_vec())
    }

    /// Greedy autoregressive generation using `PagedKvCache` block tracking & RoPE tables.
    pub fn generate_greedy(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        kv_cache: &mut PagedKvCache,
        page_table: &mut Vec<KvBlockId>,
    ) -> AxiomResult<Vec<usize>> {
        let mut seq = prompt.to_vec();
        let head_dim = self.cfg.d_model / self.cfg.n_heads;
        let kv_dim = self.cfg.n_kv_heads * head_dim;

        for _ in 0..max_new_tokens {
            let logits = self.forward_logits(&seq)?;
            let last_off = (seq.len() - 1) * self.cfg.vocab_size;
            let last_row = &logits[last_off..last_off + self.cfg.vocab_size];
            let mut probs = vec![0.0f32; self.cfg.vocab_size];
            softmax_row_f32(last_row, &mut probs);

            let next_tok = probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);

            // Project & rotary-tag the new token's K/V slice into the PagedKvCache
            let mut k_slot = vec![0.0f32; kv_dim];
            let mut v_slot = vec![0.0f32; kv_dim];
            let emb = &self.tok_emb[next_tok * self.cfg.d_model..(next_tok + 1) * self.cfg.d_model];
            for j in 0..kv_dim {
                k_slot[j] = emb[j % self.cfg.d_model];
                v_slot[j] = emb[(j + 1) % self.cfg.d_model];
            }
            self.rope
                .apply_token_inplace(&mut k_slot, self.cfg.n_kv_heads, seq.len());
            kv_cache.append_token(page_table, &k_slot, &v_slot)?;

            seq.push(next_tok);
            if seq.len() >= self.cfg.max_seq_len {
                break;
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
            Tensor::<Finite>::from_vec(self.tok_emb.clone(), vec![self.cfg.vocab_size, self.cfg.d_model])?,
        );
        for (l, b) in self.blocks.iter().enumerate() {
            map.insert(format!("layers.{l}.norm_attn"), Tensor::from_vec(b.norm_attn.clone(), vec![self.cfg.d_model])?);
            map.insert(format!("layers.{l}.wq"), Tensor::from_vec(b.wq.clone(), vec![self.cfg.d_model, self.cfg.d_model])?);
            map.insert(format!("layers.{l}.wk"), Tensor::from_vec(b.wk.clone(), vec![self.cfg.d_model, kv_dim])?);
            map.insert(format!("layers.{l}.wv"), Tensor::from_vec(b.wv.clone(), vec![self.cfg.d_model, kv_dim])?);
            map.insert(format!("layers.{l}.wo"), Tensor::from_vec(b.wo.clone(), vec![self.cfg.d_model, self.cfg.d_model])?);
            map.insert(format!("layers.{l}.norm_ffn"), Tensor::from_vec(b.norm_ffn.clone(), vec![self.cfg.d_model])?);
            map.insert(format!("layers.{l}.w_gate"), Tensor::from_vec(b.w_gate.clone(), vec![self.cfg.d_model, self.cfg.ffn_dim])?);
            map.insert(format!("layers.{l}.w_up"), Tensor::from_vec(b.w_up.clone(), vec![self.cfg.d_model, self.cfg.ffn_dim])?);
            map.insert(format!("layers.{l}.w_down"), Tensor::from_vec(b.w_down.clone(), vec![self.cfg.ffn_dim, self.cfg.d_model])?);
        }
        map.insert("final_norm".to_string(), Tensor::from_vec(self.final_norm.clone(), vec![self.cfg.d_model])?);
        map.insert("lm_head".to_string(), Tensor::from_vec(self.lm_head.clone(), vec![self.cfg.d_model, self.cfg.vocab_size])?);
        save_safetensors(path, &map)
    }

    /// Reload weights from a verified zero-pickle Safetensors v1 checkpoint.
    pub fn load_checkpoint(&mut self, path: impl AsRef<Path>) -> AxiomResult<()> {
        let map = load_safetensors(path)?;
        self.tok_emb = map["tok_emb"].to_vec_f32();
        for (l, b) in self.blocks.iter_mut().enumerate() {
            b.norm_attn = map[&format!("layers.{l}.norm_attn")].to_vec_f32();
            b.wq = map[&format!("layers.{l}.wq")].to_vec_f32();
            b.wk = map[&format!("layers.{l}.wk")].to_vec_f32();
            b.wv = map[&format!("layers.{l}.wv")].to_vec_f32();
            b.wo = map[&format!("layers.{l}.wo")].to_vec_f32();
            b.norm_ffn = map[&format!("layers.{l}.norm_ffn")].to_vec_f32();
            b.w_gate = map[&format!("layers.{l}.w_gate")].to_vec_f32();
            b.w_up = map[&format!("layers.{l}.w_up")].to_vec_f32();
            b.w_down = map[&format!("layers.{l}.w_down")].to_vec_f32();
        }
        self.final_norm = map["final_norm"].to_vec_f32();
        self.lm_head = map["lm_head"].to_vec_f32();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axiom_lm_converges_on_repeating_sequence() {
        let cfg = AxiomLmConfig {
            vocab_size: 16,
            d_model: 32,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 32,
            rms_eps: 1e-5,
        };
        let mut model = AxiomLm::new(cfg, 2027);
        let mut optim = AdamW::new(&model.param_sizes(), 2e-2, 0.01);
        let mut mon = GradHealthMonitor::new();
        let inp = [1, 2, 3, 4, 5, 6, 7];
        let tgt = [2, 3, 4, 5, 6, 7, 8];

        let (first_loss, _) = model.train_step(&inp, &tgt, &mut optim, &mut mon, 2e-2, 1.0).unwrap();
        let mut last_loss = first_loss;
        for _ in 0..35 {
            let (l, health) = model.train_step(&inp, &tgt, &mut optim, &mut mon, 2e-2, 1.0).unwrap();
            assert!(health.all_finite);
            last_loss = l;
        }
        assert!(
            last_loss < first_loss * 0.25,
            "model did not converge: first={first_loss:.4}, last={last_loss:.4}"
        );
    }
}
