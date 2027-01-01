//! Automatic Mixed Precision (`AmpController`) and dynamic loss scaling (`GradScaler`).

use axiom_core::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3, fp8_e4m3_to_f32, DType,
    PrecisionPolicy,
};

/// Result of unscaling & inspecting gradients on an AMP optimizer step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmpStepOutcome {
    /// All gradients finite; optimizer step applied.
    Applied,
    /// Non-finite gradient detected; optimizer step skipped and scale backed off.
    SkippedOverflow,
}

/// Dynamic Loss Scaler preventing FP16/FP8 gradient underflow while guarding against NaN/Inf.
#[derive(Debug, Clone)]
pub struct GradScaler {
    scale: f32,
    growth_factor: f32,
    backoff_factor: f32,
    growth_interval: u32,
    consecutive_good_steps: u32,
    skipped_steps: u64,
}

impl GradScaler {
    pub fn new(init_scale: f32) -> Self {
        Self {
            scale: init_scale.max(1.0),
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 200,
            consecutive_good_steps: 0,
            skipped_steps: 0,
        }
    }

    #[inline]
    pub fn scale(&self) -> f32 {
        self.scale
    }

    #[inline]
    pub fn skipped_steps(&self) -> u64 {
        self.skipped_steps
    }

    /// Scale a scalar loss before backward pass.
    #[inline]
    pub fn scale_loss(&self, loss: f32) -> f32 {
        loss * self.scale
    }

    /// Unscale gradients in-place and detect overflow/NaN; adjusts dynamic scale automatically.
    pub fn unscale_and_check(&mut self, grads: &mut [&mut [f32]]) -> AmpStepOutcome {
        let inv = 1.0 / self.scale;
        let mut found_non_finite = false;
        for g_slice in grads.iter_mut() {
            for g in g_slice.iter_mut() {
                let u = *g * inv;
                if !u.is_finite() {
                    found_non_finite = true;
                }
                *g = u;
            }
        }
        if found_non_finite {
            self.scale = (self.scale * self.backoff_factor).max(1.0);
            self.consecutive_good_steps = 0;
            self.skipped_steps += 1;
            AmpStepOutcome::SkippedOverflow
        } else {
            self.consecutive_good_steps += 1;
            if self.consecutive_good_steps >= self.growth_interval {
                self.scale = (self.scale * self.growth_factor).min(65536.0);
                self.consecutive_good_steps = 0;
            }
            AmpStepOutcome::Applied
        }
    }
}

/// Layer 1 AMP controller applying low-precision forward simulation/casting per `PrecisionPolicy`.
#[derive(Debug, Clone)]
pub struct AmpController {
    pub policy: PrecisionPolicy,
    pub scaler: GradScaler,
}

impl AmpController {
    pub fn new(policy: PrecisionPolicy) -> Self {
        let init_scale = match policy.forward_compute {
            DType::Fp8E4M3 | DType::Fp8E5M2 | DType::F16 => 1024.0,
            _ => 1.0,
        };
        Self {
            policy,
            scaler: GradScaler::new(init_scale),
        }
    }

    /// Simulate/apply forward compute precision quantization (e.g. FP8 E4M3 or BF16 cast) on activations/weights.
    pub fn cast_for_forward(&self, src: &[f32]) -> Vec<f32> {
        match self.policy.forward_compute {
            DType::F32 | DType::F64 => src.to_vec(),
            DType::BF16 => src.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect(),
            DType::F16 => src.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect(),
            DType::Fp8E4M3 => {
                // Per-tensor delayed/absmax scaling into E4M3 dynamic range (max 448.0)
                let absmax = src.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-6);
                let scale = 224.0 / absmax;
                let inv = 1.0 / scale;
                src.iter()
                    .map(|&v| fp8_e4m3_to_f32(f32_to_fp8_e4m3(v * scale)) * inv)
                    .collect()
            }
            _ => src.to_vec(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grad_scaler_skips_inf_and_backs_off() {
        let mut scaler = GradScaler::new(1024.0);
        let mut g = [1024.0f32, f32::INFINITY];
        let outcome = scaler.unscale_and_check(&mut [&mut g[..]]);
        assert_eq!(outcome, AmpStepOutcome::SkippedOverflow);
        assert_eq!(scaler.scale(), 512.0);
        assert_eq!(scaler.skipped_steps(), 1);

        let mut g2 = [512.0f32, -256.0];
        let outcome2 = scaler.unscale_and_check(&mut [&mut g2[..]]);
        assert_eq!(outcome2, AmpStepOutcome::Applied);
        assert!((g2[0] - 1.0).abs() < 1e-6);
        assert!((g2[1] + 0.5).abs() < 1e-6);
    }
}
