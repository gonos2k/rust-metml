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
        } else if !self.val.is_finite() {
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
        let num_a = if self.dot == 0.0 {
            0.0
        } else {
            self.dot * rhs.val
        };
        let num_b = if rhs.dot == 0.0 {
            0.0
        } else {
            self.val * rhs.dot
        };
        let dot = if self.dot == 0.0 && rhs.dot == 0.0 {
            0.0
        } else {
            (num_a - num_b) / (rhs.val * rhs.val)
        };
        Self {
            val: self.val / rhs.val,
            dot,
        }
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
}
