//! Forward-mode automatic differentiation (`Dual` numbers for exact directional JVP).

use core::ops::{Add, Div, Mul, Neg, Sub};

/// Dual number `val + dot * eps` (where `eps^2 = 0`) computing exact JVP in a single forward pass.
///
/// Short-circuits zero tangents (`dot == 0.0`) so exact constants never generate spurious `0.0 * Inf = NaN`
/// derivatives at non-differentiable domain boundaries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dual {
    pub val: f64,
    pub dot: f64,
}

impl Dual {
    #[inline]
    pub const fn constant(val: f64) -> Self {
        Self { val, dot: 0.0 }
    }

    #[inline]
    pub const fn variable(val: f64, tangent: f64) -> Self {
        Self { val, dot: tangent }
    }

    #[inline]
    pub fn exp(self) -> Self {
        let e = self.val.exp();
        Self {
            val: e,
            dot: if self.dot == 0.0 { 0.0 } else { e * self.dot },
        }
    }

    #[inline]
    pub fn ln(self) -> Self {
        Self {
            val: self.val.ln(),
            dot: if self.dot == 0.0 {
                0.0
            } else if self.val < 0.0 || self.val.is_nan() {
                f64::NAN
            } else {
                self.dot / self.val
            },
        }
    }

    #[inline]
    pub fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        Self {
            val: s,
            dot: if self.dot == 0.0 {
                0.0
            } else {
                0.5 * self.dot / s
            },
        }
    }

    #[inline]
    pub fn silu(self) -> Self {
        let sig = if self.val >= 0.0 {
            1.0 / (1.0 + (-self.val).exp())
        } else {
            let ez = self.val.exp();
            ez / (1.0 + ez)
        };
        let val = if self.val == f64::NEG_INFINITY {
            0.0
        } else {
            self.val * sig
        };
        let dot = if self.dot == 0.0 {
            0.0
        } else if self.val.is_nan() {
            f64::NAN
        } else if self.val.is_infinite() {
            if self.val.is_sign_negative() {
                0.0
            } else {
                self.dot
            }
        } else {
            let deriv = sig * (1.0 + self.val * (1.0 - sig));
            deriv * self.dot
        };
        Self { val, dot }
    }
}

impl Add for Dual {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            val: self.val + rhs.val,
            dot: self.dot + rhs.dot,
        }
    }
}

impl Sub for Dual {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            val: self.val - rhs.val,
            dot: self.dot - rhs.dot,
        }
    }
}

impl Mul for Dual {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let t1 = if self.dot == 0.0 {
            0.0
        } else {
            self.dot * rhs.val
        };
        let t2 = if rhs.dot == 0.0 {
            0.0
        } else {
            self.val * rhs.dot
        };
        Self {
            val: self.val * rhs.val,
            dot: t1 + t2,
        }
    }
}

impl Div for Dual {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let q = self.val / rhs.val;
        let dot = if self.dot == 0.0 && rhs.dot == 0.0 {
            0.0
        } else if rhs.dot == 0.0 {
            self.dot / rhs.val
        } else if self.dot == 0.0 {
            -(q * rhs.dot) / rhs.val
        } else {
            (self.dot - q * rhs.dot) / rhs.val
        };
        Self { val: q, dot }
    }
}

impl Neg for Dual {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            val: -self.val,
            dot: -self.dot,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_silu_matches_finite_difference_and_guards_zero_tangent() {
        let x = 1.25_f64;
        let h = 1e-6;
        let d = Dual::variable(x, 1.0).silu();
        let fd = (Dual::constant(x + h).silu().val - Dual::constant(x - h).silu().val) / (2.0 * h);
        assert!((d.dot - fd).abs() < 1e-9);

        // Zero tangent at singular point `sqrt(0)` and `0 * Inf` must stay `0.0`, not `NaN`
        assert_eq!(Dual::constant(0.0).sqrt().dot, 0.0);
        assert_eq!((Dual::constant(0.0) * Dual::constant(f64::INFINITY)).dot, 0.0);
        assert_eq!(Dual::variable(f64::NEG_INFINITY, 1.0).silu().val, 0.0);
    }

    #[test]
    fn adversarial_dual_silu_nan_ln_negative_and_div_extreme_scale() {
        // [II-H04a] Dual::silu on NaN with non-zero tangent must propagate NaN in both val and dot
        let nan_silu = Dual::variable(f64::NAN, 1.0).silu();
        assert!(nan_silu.val.is_nan());
        assert!(nan_silu.dot.is_nan());
        let neg_nan_silu = Dual::variable(-f64::NAN, 1.0).silu();
        assert!(neg_nan_silu.dot.is_nan());
        assert_eq!(Dual::variable(f64::INFINITY, 2.5).silu().dot, 2.5);
        assert_eq!(Dual::variable(f64::NEG_INFINITY, 2.5).silu().dot, 0.0);

        // [II-H04b] Dual::ln on negative or NaN values with non-zero tangent must return NaN dot
        let neg_ln = Dual::variable(-2.0, 1.0).ln();
        assert!(neg_ln.val.is_nan());
        assert!(neg_ln.dot.is_nan());
        assert!(Dual::variable(f64::NAN, 1.0).ln().dot.is_nan());
        assert_eq!(Dual::constant(-2.0).ln().dot, 0.0);

        // [II-H04c] Dual::div at 1e200 / 1e200 and 1e-200 / 1e-200 must never overflow/underflow rhs.val^2
        let q_hi = Dual::variable(1e200, 3.0) / Dual::variable(1e200, 1.0);
        assert!((q_hi.val - 1.0).abs() < 1e-15);
        assert!((q_hi.dot - 2e-200).abs() < 1e-214, "q_hi.dot={}", q_hi.dot);

        let q_lo = Dual::variable(1e-200, 0.0) / Dual::variable(1e-200, 1.0);
        assert!((q_lo.val - 1.0).abs() < 1e-15);
        assert!((q_lo.dot + 1e200).abs() < 1e186, "q_lo.dot={}", q_lo.dot);

        assert_eq!((Dual::constant(0.0) / Dual::constant(0.0)).dot, 0.0);
    }
}
