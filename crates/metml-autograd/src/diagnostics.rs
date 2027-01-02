//! Deep Diagnostics Suite: NaN-proof 4th-order Richardson `GradientChecker` and `GradHealthMonitor`.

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
    /// Compare analytical gradient `analytical_grad` against 4th-order Richardson finite differences of `f(params)`.
    ///
    /// Fails immediately (`passed = false`, propagating `NaN`/`Inf` into `max_abs_err` / `max_rel_err`)
    /// if any function evaluation or analytical gradient is non-finite, and enforces the combined
    /// per-coordinate tolerance `|ana_i - num_i| <= tol * (1 + max(|ana_i|, |num_i|))` across every parameter.
    pub fn check(
        &self,
        params: &[f32],
        analytical_grad: &[f32],
        mut f: impl FnMut(&[f32]) -> f64,
    ) -> GradientCheckReport {
        assert_eq!(params.len(), analytical_grad.len());
        if !self.eps.is_finite() || self.eps <= 0.0 || !self.tol.is_finite() || self.tol < 0.0 {
            return GradientCheckReport {
                max_abs_err: f64::NAN,
                max_rel_err: f64::NAN,
                passed: false,
            };
        }
        let mut work = params.to_vec();
        let h = self.eps as f32;
        let h2 = 0.5 * h;
        let mut max_abs_err = 0.0f64;
        let mut max_rel_err = 0.0f64;
        let mut all_coords_ok = true;
        let mut any_non_finite = false;

        for i in 0..params.len() {
            let orig = work[i];
            let ana_g = analytical_grad[i] as f64;
            if !orig.is_finite() || !ana_g.is_finite() {
                any_non_finite = true;
                all_coords_ok = false;
                continue;
            }
            work[i] = orig + h;
            let fp1 = f(&work);
            work[i] = orig - h;
            let fm1 = f(&work);
            work[i] = orig + h2;
            let fp2 = f(&work);
            work[i] = orig - h2;
            let fm2 = f(&work);
            work[i] = orig;

            if !fp1.is_finite() || !fm1.is_finite() || !fp2.is_finite() || !fm2.is_finite() {
                any_non_finite = true;
                all_coords_ok = false;
                continue;
            }

            let d1 = (fp1 - fm1) / (2.0 * h as f64);
            let d2 = (fp2 - fm2) / (2.0 * h2 as f64);
            // Richardson 4th-order extrapolation: (4*D(h/2) - D(h)) / 3
            let num_g = (4.0 * d2 - d1) / 3.0;
            if !num_g.is_finite() {
                any_non_finite = true;
                all_coords_ok = false;
                continue;
            }

            let abs_err = (ana_g - num_g).abs();
            let scale = ana_g.abs().max(num_g.abs());
            let rel_err = abs_err / scale.max(1e-6);
            if abs_err > max_abs_err {
                max_abs_err = abs_err;
            }
            if rel_err > max_rel_err {
                max_rel_err = rel_err;
            }
            // Standard per-coordinate `atol + rtol * max(|ana|, |num|)` check:
            // prevents all-zero `[0.0; N]` gradients or mixed-scale coordinates from slipping through!
            let coord_limit = self.tol * (1.0 + scale);
            if abs_err > coord_limit {
                all_coords_ok = false;
            }
        }

        if any_non_finite {
            return GradientCheckReport {
                max_abs_err: f64::NAN,
                max_rel_err: f64::NAN,
                passed: false,
            };
        }

        GradientCheckReport {
            max_abs_err,
            max_rel_err,
            passed: all_coords_ok,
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

/// Online Welford running statistics monitor detecting gradient spikes, non-finite explosions, or FP8 overflow risk.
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
        let mut has_nan = false;
        let mut has_inf = false;
        for slice in grads {
            for &v in *slice {
                if v.is_nan() {
                    has_nan = true;
                } else if v.is_infinite() {
                    has_inf = true;
                } else {
                    let a = (v as f64).abs();
                    sq_sum += a * a;
                    linf = linf.max(a);
                }
            }
        }

        if has_nan || has_inf {
            let bad_norm = if has_nan { f64::NAN } else { f64::INFINITY };
            // Do NOT pollute Welford running statistics (`count`, `mean_norm`, `m2_norm`) on non-finite explosions,
            // and unconditionally trigger `spike_detected = true`!
            return GradHealthReport {
                l2_norm: bad_norm,
                linf_norm: bad_norm,
                all_finite: false,
                fp8_headroom_bits: f64::NEG_INFINITY,
                spike_detected: true,
            };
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
            all_finite: true,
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
    fn analytical_vjp_passes_richardson_gradcheck_for_rmsnorm_rope_swiglu_and_attention() {
        let x = vec![0.3f32, -0.5, 0.8, -0.2, 0.4, 0.1, -0.6, 0.7];
        let w = vec![1.1f32, 0.9, 1.05, 0.95];
        let cos_tbl = vec![1.0f32, 0.87758255, 0.5403023]; // 3 positions * (head_dim=2 / 2 = 1)
        let sin_tbl = vec![0.0f32, 0.47942555, 0.84147096];

        let eval = |xv: &[f32]| -> (f64, Vec<f32>) {
            let mut tape = Tape::new();
            let vx = tape.leaf_vec(xv.to_vec(), vec![2, 4]);
            let vw = tape.leaf_vec(w.clone(), vec![4]);
            let norm = tape.rmsnorm(vx, vw, 1e-5).unwrap();
            let roped = tape.rope(norm, &cos_tbl, &sin_tbl, 2, 2, 1).unwrap();
            let k_head = tape.slice_cols(roped, 0, 2).unwrap();
            let v_head = tape.slice_cols(norm, 2, 4).unwrap();
            let attn = tape
                .causal_gqa_attention(roped, k_head, v_head, 2, 1, 2)
                .unwrap();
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

    #[test]
    fn adversarial_nan_gradients_and_inf_spikes_never_pass_silently() {
        let checker = GradientChecker::default();
        // C-AD-05 regression: all-NaN analytical gradients previously returned `passed: true` via `0.0_f64.max(NaN) == 0.0`!
        let nan_rep = checker.check(&[1.0, 2.0], &[f32::NAN, f32::NAN], |p| {
            (p[0] * p[0] + p[1] * p[1]) as f64
        });
        assert!(!nan_rep.passed && nan_rep.max_abs_err.is_nan());

        // C-AD-05 regression: NaN objective evaluation MUST also fail!
        let nan_fn_rep = checker.check(&[1.0, 2.0], &[2.0, 4.0], |_| f64::NAN);
        assert!(!nan_fn_rep.passed);

        // Wrong coordinate gradient mixed with an exact coordinate MUST fail per-coordinate check!
        let wrong_rep = checker.check(&[1.0, 2.0], &[2.0, 0.0], |p| {
            (p[0] * p[0] + p[1] * p[1]) as f64
        });
        assert!(!wrong_rep.passed);

        // MED-01 regression: non-finite gradient tensor MUST report `spike_detected: true` and `l2_norm = Inf / NaN`!
        let mut mon = GradHealthMonitor::new();
        for _ in 0..6 {
            let ok = mon.inspect(&[&[0.1, -0.2]]);
            assert!(ok.all_finite && !ok.spike_detected);
        }
        let inf_rep = mon.inspect(&[&[f32::INFINITY, 0.0]]);
        assert!(!inf_rep.all_finite && inf_rep.spike_detected && inf_rep.l2_norm.is_infinite());
        let nan_mon = mon.inspect(&[&[f32::NAN]]);
        assert!(!nan_mon.all_finite && nan_mon.spike_detected && nan_mon.l2_norm.is_nan());
    }
}
