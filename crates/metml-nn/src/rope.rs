//! Rotary Position Embeddings (RoPE) with YaRN NTK-by-parts long-context scaling.
//!
//! Uses interleaved 2D rotary pairs `(2*i, 2*i + 1)` identical to `metml_autograd::Tape::rope`,
//! supports zero-size caches (`max_seq == 0`), and dynamically computes exact rotary angles
//! on the fly whenever `pos >= max_seq` (never clamping extrapolated positions to `max_seq - 1`).

use std::borrow::Cow;

/// Configuration for RoPE + optional YaRN context extension.
#[derive(Debug, Clone, Copy)]
pub struct RopeConfig {
    pub head_dim: usize,
    pub base_theta: f64,
    pub original_max_pos: usize,
    /// YaRN context extension factor (`1.0` = standard RoPE, `>1.0` = YaRN NTK-by-parts).
    pub yarn_scale: f64,
}

impl RopeConfig {
    pub const fn standard(head_dim: usize) -> Self {
        Self {
            head_dim,
            base_theta: 10_000.0,
            original_max_pos: 2048,
            yarn_scale: 1.0,
        }
    }
}

/// Precomputed cos/sin cache for fast rotary application with dynamic overflow extrapolation.
#[derive(Debug, Clone)]
pub struct RopeTable {
    pub head_dim: usize,
    pub max_seq: usize,
    pub mscale: f32,
    inv_freq: Vec<f64>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeTable {
    pub fn new(cfg: RopeConfig, max_seq: usize) -> Self {
        assert!(
            cfg.head_dim > 0 && cfg.head_dim.is_multiple_of(2),
            "RopeConfig::head_dim must be a positive even integer"
        );
        assert!(
            cfg.base_theta.is_finite() && cfg.base_theta > 1.0,
            "RopeConfig::base_theta must be finite and > 1.0"
        );
        assert!(
            cfg.yarn_scale.is_finite() && cfg.yarn_scale > 0.0,
            "RopeConfig::yarn_scale must be finite and > 0.0"
        );
        let half = cfg.head_dim / 2;
        let mscale = if cfg.yarn_scale > 1.0 {
            (0.1 * cfg.yarn_scale.ln() + 1.0) as f32
        } else {
            1.0
        };

        // YaRN NTK-by-parts ramp between beta_fast=32 and beta_slow=1
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            let base_freq = cfg.base_theta.powf(-2.0 * (i as f64) / (cfg.head_dim as f64));
            let freq = if cfg.yarn_scale > 1.0 {
                let wavelength = core::f64::consts::TAU / base_freq;
                let r = (cfg.original_max_pos as f64) / wavelength;
                let ramp = ((r - 1.0) / (32.0 - 1.0)).clamp(0.0, 1.0);
                // High-frequency dims stay unscaled (ramp=1); low-frequency dims interpolate by 1/yarn_scale
                base_freq * (ramp + (1.0 - ramp) / cfg.yarn_scale)
            } else {
                base_freq
            };
            inv_freq.push(freq);
        }

        let cap = max_seq.checked_mul(half).expect("RopeTable size overflow");
        let mut cos = Vec::with_capacity(cap);
        let mut sin = Vec::with_capacity(cap);
        for pos in 0..max_seq {
            for &freq in &inv_freq {
                let angle = (pos as f64) * freq;
                cos.push((angle.cos() as f32) * mscale);
                sin.push((angle.sin() as f32) * mscale);
            }
        }
        Self {
            head_dim: cfg.head_dim,
            max_seq,
            mscale,
            inv_freq,
            cos,
            sin,
        }
    }

    /// Return `(cos, sin)` tables of shape `[end_pos, head_dim / 2]` suitable for `Tape::rope`.
    /// Borrows zero-copy when `end_pos <= self.max_seq` and dynamically extrapolates beyond `max_seq`.
    pub fn cos_sin_tables(&self, end_pos: usize) -> (Cow<'_, [f32]>, Cow<'_, [f32]>) {
        let half = self.head_dim / 2;
        if end_pos <= self.max_seq {
            let len = end_pos * half;
            return (
                Cow::Borrowed(&self.cos[..len]),
                Cow::Borrowed(&self.sin[..len]),
            );
        }
        let total = end_pos
            .checked_mul(half)
            .expect("RopeTable dynamic extrapolation overflow");
        let mut cos_ext = Vec::with_capacity(total);
        let mut sin_ext = Vec::with_capacity(total);
        cos_ext.extend_from_slice(&self.cos);
        sin_ext.extend_from_slice(&self.sin);
        for pos in self.max_seq..end_pos {
            for &freq in &self.inv_freq {
                let angle = (pos as f64) * freq;
                cos_ext.push((angle.cos() as f32) * self.mscale);
                sin_ext.push((angle.sin() as f32) * self.mscale);
            }
        }
        (Cow::Owned(cos_ext), Cow::Owned(sin_ext))
    }

    /// Apply interleaved rotary embedding `(2*i, 2*i + 1)` in-place to a `[n_heads * head_dim]`
    /// token vector at exact position `pos` (dynamically computing angles if `pos >= self.max_seq`).
    pub fn apply_token_inplace(&self, vec: &mut [f32], n_heads: usize, pos: usize) {
        let total_dim = n_heads
            .checked_mul(self.head_dim)
            .expect("apply_token_inplace head dimension overflow");
        assert!(
            vec.len() >= total_dim,
            "apply_token_inplace buffer len {} < required {}",
            vec.len(),
            total_dim
        );
        let half = self.head_dim / 2;
        if pos < self.max_seq {
            let c_row = &self.cos[pos * half..(pos + 1) * half];
            let s_row = &self.sin[pos * half..(pos + 1) * half];
            for h in 0..n_heads {
                let base = h * self.head_dim;
                for i in 0..half {
                    let x0 = vec[base + 2 * i];
                    let x1 = vec[base + 2 * i + 1];
                    vec[base + 2 * i] = x0 * c_row[i] - x1 * s_row[i];
                    vec[base + 2 * i + 1] = x0 * s_row[i] + x1 * c_row[i];
                }
            }
        } else {
            for i in 0..half {
                let angle = (pos as f64) * self.inv_freq[i];
                let c = (angle.cos() as f32) * self.mscale;
                let s = (angle.sin() as f32) * self.mscale;
                for h in 0..n_heads {
                    let base = h * self.head_dim;
                    let x0 = vec[base + 2 * i];
                    let x1 = vec[base + 2 * i + 1];
                    vec[base + 2 * i] = x0 * c - x1 * s;
                    vec[base + 2 * i + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metml_autograd::Tape;

    #[test]
    fn rope_preserves_vector_norm_and_extrapolates_past_max_seq() {
        let rope = RopeTable::new(RopeConfig::standard(8), 4);
        let v_orig = vec![1.0f32, -2.0, 0.5, 1.5, -0.3, 0.7, 2.0, -1.0];
        let norm_before: f32 = v_orig.iter().map(|x| x * x).sum::<f32>().sqrt();

        let mut v13 = v_orig.clone();
        let mut v14 = v_orig.clone();
        rope.apply_token_inplace(&mut v13, 1, 13);
        rope.apply_token_inplace(&mut v14, 1, 14);
        let norm_after: f32 = v13.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm_before - norm_after).abs() < 1e-5);
        assert_ne!(
            v13, v14,
            "positions past max_seq must extrapolate dynamically instead of clamping"
        );

        // Zero-cache table (`max_seq == 0`) must not underflow
        let zero_cache = RopeTable::new(RopeConfig::standard(8), 0);
        let mut v_dyn = v_orig.clone();
        zero_cache.apply_token_inplace(&mut v_dyn, 1, 13);
        assert_eq!(v_dyn, v13);
    }

    #[test]
    fn rope_table_matches_autograd_tape_rope_bit_for_bit() {
        let rope = RopeTable::new(RopeConfig::standard(4), 8);
        let raw = vec![0.4f32, -0.7, 1.2, 0.3, -0.5, 0.9, 0.1, -1.1];
        let (cos_t, sin_t) = rope.cos_sin_tables(2);

        let mut tape = Tape::new();
        let x = tape.leaf_vec(raw.clone(), vec![2, 4]);
        let y = tape.rope(x, &cos_t, &sin_t, 1, 4, 0).unwrap();
        let tape_out = tape.value(y).to_vec();

        let mut manual = raw;
        rope.apply_token_inplace(&mut manual[0..4], 1, 0);
        rope.apply_token_inplace(&mut manual[4..8], 1, 1);
        assert_eq!(tape_out, manual);
    }

    #[test]
    #[should_panic(expected = "RopeConfig::yarn_scale must be finite and > 0.0")]
    fn rope_rejects_non_finite_yarn_scale() {
        let mut cfg = RopeConfig::standard(8);
        cfg.yarn_scale = f64::INFINITY;
        let _ = RopeTable::new(cfg, 4);
    }
}
