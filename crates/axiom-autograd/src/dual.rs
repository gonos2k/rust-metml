//! Forward-mode automatic differentiation (`Dual` numbers for exact directional JVP).

use core::ops::{Add, Div, Mul, Neg, Sub};

/// Dual number `val + dot * eps` (where `eps^2 = 0`) computing exact JVP in a single forward pass.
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
            dot: e * self.dot,
        }
    }

    #[inline]
    pub fn ln(self) -> Self {
        Self {
            val: self.val.ln(),
            dot: self.dot / self.val,
        }
    }

    #[inline]
    pub fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        Self {
            val: s,
            dot: 0.5 * self.dot / s,
        }
    }

    #[inline]
    pub fn silu(self) -> Self {
        let sig = 1.0 / (1.0 + (-self.val).exp());
        let val = self.val * sig;
        let deriv = sig * (1.0 + self.val * (1.0 - sig));
        Self {
            val,
            dot: deriv * self.dot,
        }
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
        Self {
            val: self.val * rhs.val,
            dot: self.dot * rhs.val + self.val * rhs.dot,
        }
    }
}

impl Div for Dual {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        Self {
            val: self.val / rhs.val,
            dot: (self.dot * rhs.val - self.val * rhs.dot) / (rhs.val * rhs.val),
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
    fn dual_silu_matches_finite_difference() {
        let x = 1.25_f64;
        let h = 1e-6;
        let d = Dual::variable(x, 1.0).silu();
        let fd = (Dual::constant(x + h).silu().val - Dual::constant(x - h).silu().val) / (2.0 * h);
        assert!((d.dot - fd).abs() < 1e-9);
    }
}
