//! Deep Diagnostics Suite: 4th-order Richardson `GradientChecker` and `GradHealthMonitor`.

/// Verification report from numerical vs. analytical gradient checking.
#[derive(Debug, Clone)]
pub struct GradientCheckReport {
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub passed: bool,
}

/// 4th-order Richardson-extrapolated finite-difference gradient checker.
#[derive(Debug, Clone, Copy)]
pub struct GradientChecker {
    pub eps: f64,
    pub tol: f64,
}

impl Default for GradientChecker {
    fn default() -> Self {
        Self {
            eps: 1e-3,
            tol: 1e-3,
        }
    }
}

impl GradientChecker {
    /// Compare analytical gradient `grad` against 4th-order Richardson finite differences of `f(params)`.
    pub fn check(
        &self,
        params: &[f32],
        analytical_grad: &[f32],
        mut f: impl FnMut(&[f32]) -> f64,
    ) -> GradientCheckReport {
        assert_eq!(params.len(), analytical_grad.len());
        let mut work = params.to_vec();
        let h = self.eps as f32;
        let h2 = 0.5 * h;
        let mut max_abs_err = 0.0f64;
        let mut max_rel_err = 0.0f64;

        for i in 0..params.len() {
            let orig = work[i];
            work[i] = orig + h;
            let fp1 = f(&work);
            work[i] = orig - h;
            let fm1 = f(&work);
            work[i] = orig + h2;
            let fp2 = f(&work);
            work[i] = orig - h2;
            let fm2 = f(&work);
            work[i] = orig;

            let d1 = (fp1 - fm1) / (2.0 * h as f64);
            let d2 = (fp2 - fm2) / (2.0 * h2 as f64);
            // Richardson 4th-order extrapolation: (4*D(h/2) - D(h)) / 3
            let num_g = (4.0 * d2 - d1) / 3.0;
            let ana_g = analytical_grad[i] as f64;
            let abs_err = (ana_g - num_g).abs();
            let rel_err = abs_err / ana_g.abs().max(num_g.abs()).max(1e-6);
            max_abs_err = max_abs_err.max(abs_err);
            max_rel_err = max_rel_err.max(rel_err);
        }

        GradientCheckReport {
            max_abs_err,
            max_rel_err,
            passed: max_abs_err <= self.tol || max_rel_err <= self.tol,
        }
    }
}

/// Per-step gradient health snapshot (L2/L-inf norms, FP8 headroom, spike alert).
#[derive(Debug, Clone)]
pub struct GradHealthReport {
    pub l2_norm: f64,
    pub linf_norm: f64,
    pub all_finite: bool,
    /// Bits of headroom remaining below FP8 E4M3 saturation (448.0).
    pub fp8_headroom_bits: f64,
    pub spike_detected: bool,
}

/// Online Welford running statistics monitor detecting gradient spikes, vanishing, or FP8 overflow risk.
#[derive(Debug, Clone, Default)]
pub struct GradHealthMonitor {
    count: u64,
    mean_norm: f64,
    m2_norm: f64,
}

impl GradHealthMonitor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn inspect(&mut self, grads: &[&[f32]]) -> GradHealthReport {
        let mut sq_sum = 0.0f64;
        let mut linf = 0.0f64;
        let mut all_finite = true;
        for slice in grads {
            for &v in *slice {
                if !v.is_finite() {
                    all_finite = false;
                } else {
                    let a = (v as f64).abs();
                    sq_sum += a * a;
                    linf = linf.max(a);
                }
            }
        }
        let l2 = sq_sum.sqrt();
        let fp8_headroom_bits = if linf <= 1e-12 {
            16.0
        } else {
            (448.0 / linf).log2()
        };

        let spike_detected = if self.count >= 5 {
            let std = (self.m2_norm / (self.count - 1) as f64).sqrt().max(1e-6);
            l2 > self.mean_norm + 4.0 * std
        } else {
            false
        };

        self.count += 1;
        let delta = l2 - self.mean_norm;
        self.mean_norm += delta / (self.count as f64);
        let delta2 = l2 - self.mean_norm;
        self.m2_norm += delta * delta2;

        GradHealthReport {
            l2_norm: l2,
            linf_norm: linf,
            all_finite,
            fp8_headroom_bits,
            spike_detected,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tape::Tape;

    #[test]
    fn analytical_vjp_passes_richardson_gradcheck_for_rmsnorm_swiglu_and_attention() {
        let x = vec![0.3f32, -0.5, 0.8, -0.2, 0.4, 0.1, -0.6, 0.7];
        let w = vec![1.1f32, 0.9, 1.05, 0.95];

        let eval = |xv: &[f32]| -> (f64, Vec<f32>) {
            let mut tape = Tape::new();
            let vx = tape.leaf_vec(xv.to_vec(), vec![2, 4]);
            let vw = tape.leaf_vec(w.clone(), vec![4]);
            let norm = tape.rmsnorm(vx, vw, 1e-5).unwrap();
            let attn = tape.causal_gqa_attention(norm, norm, norm, 2, 1, 2).unwrap();
            let glu = tape.swiglu(attn, norm).unwrap();
            let loss = tape.mean(glu);
            let grads = tape.backward(loss);
            (tape.value(loss)[0] as f64, grads[vx.0].clone())
        };

        let (_, ana) = eval(&x);
        let report = GradientChecker::default().check(&x, &ana, |p| eval(p).0);
        assert!(
            report.passed,
            "gradcheck failed: abs={:.3e}, rel={:.3e}",
            report.max_abs_err, report.max_rel_err
        );
    }
}
