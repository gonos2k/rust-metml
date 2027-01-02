//! Automatic Mixed Precision (`AmpController`) and dynamic loss scaling (`GradScaler`).

use metml_core::{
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
        let safe_scale = if init_scale.is_finite() {
            init_scale.clamp(1.0, 65536.0)
        } else {
            1.0
        };
        Self {
            scale: safe_scale,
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
        if !self.scale.is_finite() || self.scale <= 0.0 {
            self.scale = 1.0;
            self.consecutive_good_steps = 0;
            self.skipped_steps += 1;
            return AmpStepOutcome::SkippedOverflow;
        }
        let inv = 1.0 / self.scale;
        let mut found_non_finite = false;
        for g_slice in grads.iter_mut() {
            for g in g_slice.iter_mut() {
                if !g.is_finite() {
                    found_non_finite = true;
                    *g = f32::NAN;
                    continue;
                }
                let u = *g * inv;
                if !u.is_finite() {
                    found_non_finite = true;
                }
                *g = u;
            }
        }
        if found_non_finite {
            self.scale = (self.scale * self.backoff_factor).clamp(1.0, 65536.0);
            self.consecutive_good_steps = 0;
            self.skipped_steps += 1;
            AmpStepOutcome::SkippedOverflow
        } else {
            self.consecutive_good_steps += 1;
            if self.consecutive_good_steps >= self.growth_interval {
                self.scale = (self.scale * self.growth_factor).clamp(1.0, 65536.0);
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
                // Per-tensor delayed/absmax scaling into full E4M3 dynamic range ([-448.0, 448.0]).
                // Ignore non-finite values during absmax estimation so a single Inf/NaN does not collapse finite entries to NaN.
                let absmax = src
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .fold(0.0f32, |m, v| m.max(v.abs()))
                    .max(1e-6);
                let scale = 448.0 / absmax;
                let inv = 1.0 / scale;
                src.iter()
                    .map(|&v| {
                        if v.is_finite() {
                            fp8_e4m3_to_f32(f32_to_fp8_e4m3(v * scale)) * inv
                        } else {
                            f32::NAN
                        }
                    })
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

    #[test]
    fn grad_scaler_and_fp8_amp_sanitize_non_finite_init_and_outliers() {
        let s_inf = GradScaler::new(f32::INFINITY);
        assert_eq!(s_inf.scale(), 1.0);
        let s_nan = GradScaler::new(f32::NAN);
        assert_eq!(s_nan.scale(), 1.0);

        let amp = AmpController::new(PrecisionPolicy::FP8_FWD_BF16_BWD);
        let out = amp.cast_for_forward(&[2.0, -4.0, f32::INFINITY]);
        assert!(out[0].is_finite() && (out[0] - 2.0).abs() < 0.25);
        assert!(out[1].is_finite() && (out[1] + 4.0).abs() < 0.25);
        assert!(out[2].is_nan());
    }
}
