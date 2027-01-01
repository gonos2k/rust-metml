//! Rotary Position Embeddings (RoPE) with YaRN NTK-by-parts long-context scaling.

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

/// Precomputed cos/sin cache for fast rotary application.
#[derive(Debug, Clone)]
pub struct RopeTable {
    pub head_dim: usize,
    pub max_seq: usize,
    pub mscale: f32,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeTable {
    pub fn new(cfg: RopeConfig, max_seq: usize) -> Self {
        assert!(cfg.head_dim.is_multiple_of(2) && cfg.head_dim > 0);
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

        let mut cos = Vec::with_capacity(max_seq * half);
        let mut sin = Vec::with_capacity(max_seq * half);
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
            cos,
            sin,
        }
    }

    /// Apply rotary embedding in-place to a `[n_heads * head_dim]` token vector at position `pos`.
    pub fn apply_token_inplace(&self, vec: &mut [f32], n_heads: usize, pos: usize) {
        let half = self.head_dim / 2;
        let p = pos.min(self.max_seq - 1);
        let c_row = &self.cos[p * half..(p + 1) * half];
        let s_row = &self.sin[p * half..(p + 1) * half];
        for h in 0..n_heads {
            let base = h * self.head_dim;
            for i in 0..half {
                let x0 = vec[base + i];
                let x1 = vec[base + i + half];
                vec[base + i] = x0 * c_row[i] - x1 * s_row[i];
                vec[base + i + half] = x0 * s_row[i] + x1 * c_row[i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_preserves_vector_norm_under_standard_config() {
        let rope = RopeTable::new(RopeConfig::standard(8), 64);
        let mut v = vec![1.0f32, -2.0, 0.5, 1.5, -0.3, 0.7, 2.0, -1.0];
        let norm_before: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        rope.apply_token_inplace(&mut v, 1, 13);
        let norm_after: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm_before - norm_after).abs() < 1e-5);
    }
}
