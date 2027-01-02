//! Deterministic Compensated Numerics (`DoubleDouble`, Neumaier, fixed-tree `ReproSum`).
//!
//! Uses ~106-bit `DoubleDouble` error-free transformations in a fixed 64-leaf binary reduction tree,
//! guaranteeing 0-ULP thread-count and accelerator scheduling invariance (eliminating floating-point
//! non-associativity drift across CPU thread counts and parallel tiles).

/// Error-free transformation `TwoSum`: returns `(s, e)` with `s + e == a + b` for finite non-overflowing inputs.
#[inline]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    if !s.is_finite() {
        return (s, 0.0);
    }
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, if e.is_finite() { e } else { 0.0 })
}

/// Error-free transformation `TwoProd` via hardware FMA: returns `(p, e)` with `p + e == a * b`
/// while preserving `+/-Inf` on overflow instead of generating `Inf - Inf = NaN`.
#[inline]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    if !p.is_finite() {
        return (p, 0.0);
    }
    let e = a.mul_add(b, -p);
    (p, if e.is_finite() { e } else { 0.0 })
}

/// Double-Double (~106-bit significand, ~31 decimal digits) compensated accumulator.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DoubleDouble {
    pub hi: f64,
    pub lo: f64,
}

impl DoubleDouble {
    pub const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    #[inline]
    pub const fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    #[inline]
    pub fn add_f64(self, rhs: f64) -> Self {
        let (s, e) = two_sum(self.hi, rhs);
        if !s.is_finite() {
            return Self { hi: s, lo: 0.0 };
        }
        let (hi, lo) = two_sum(s, self.lo + e);
        Self { hi, lo }
    }

    #[inline]
    pub fn add_dd(self, rhs: Self) -> Self {
        let (s, e) = two_sum(self.hi, rhs.hi);
        if !s.is_finite() {
            return Self { hi: s, lo: 0.0 };
        }
        let (t, f) = two_sum(self.lo, rhs.lo);
        let c = e + t;
        let (vh, vl) = two_sum(s, c);
        let (hi, lo) = two_sum(vh, vl + f);
        Self { hi, lo }
    }

    #[inline]
    pub fn fma_f64(self, a: f64, b: f64) -> Self {
        let (p, e) = two_prod(a, b);
        self.add_dd(Self { hi: p, lo: e })
    }

    #[inline]
    pub fn to_f64(self) -> f64 {
        if !self.hi.is_finite() {
            self.hi
        } else {
            self.hi + self.lo
        }
    }

    /// Convert ~106-bit `DoubleDouble` directly to `f32` without `f64 -> f32` midpoint double-rounding.
    #[inline]
    pub fn to_f32(self) -> f32 {
        if !self.hi.is_finite() {
            return self.hi as f32;
        }
        let (hi, lo) = two_sum(self.hi, self.lo);
        if !hi.is_finite() || lo == 0.0 {
            return hi as f32;
        }
        let bits = hi.to_bits();
        // `f64` has 52 fraction bits; `f32` has 23 fraction bits -> lower 29 bits are rounded off.
        // An exact `f32` normal midpoint in `f64` has lower 29 bits == `0x1000_0000`.
        if (bits & 0x1FFF_FFFF) == 0x1000_0000 {
            let adjusted = if hi.is_sign_positive() == lo.is_sign_positive() {
                // True magnitude is strictly greater than midpoint -> nudge away from zero.
                f64::from_bits(bits | 1)
            } else {
                // True magnitude is strictly smaller than midpoint -> nudge toward zero.
                f64::from_bits(bits - 1)
            };
            return adjusted as f32;
        }
        hi as f32
    }
}

impl core::ops::Add for DoubleDouble {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.add_dd(rhs)
    }
}

/// Neumaier improved Kahan-Babuška compensated sum.
#[derive(Debug, Clone, Copy, Default)]
pub struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    #[inline]
    pub fn push(&mut self, x: f64) {
        let t = self.sum + x;
        if !t.is_finite() {
            self.sum = t;
            self.comp = 0.0;
            return;
        }
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    pub fn finish(self) -> f64 {
        if !self.sum.is_finite() {
            self.sum
        } else {
            self.sum + self.comp
        }
    }
}

/// Fixed-chunk binary-tree ~106-bit Double-Double sum: bit-identical regardless of thread scheduling.
pub fn repro_sum_f64(xs: &[f64]) -> f64 {
    const LEAF: usize = 64;
    if xs.is_empty() {
        return 0.0;
    }
    let mut level: Vec<DoubleDouble> = xs
        .chunks(LEAF)
        .map(|chunk| {
            let mut acc = DoubleDouble::ZERO;
            for &x in chunk {
                acc = acc.add_f64(x);
            }
            acc
        })
        .collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for pair in level.chunks(2) {
            if pair.len() == 2 {
                next.push(pair[0].add_dd(pair[1]));
            } else {
                next.push(pair[0]);
            }
        }
        level = next;
    }
    level[0].to_f64()
}

/// Deterministic `f32` sum evaluated in fixed-tree ~106-bit Double-Double arithmetic with double-rounding avoidance.
pub fn repro_sum_f32(xs: &[f32]) -> f32 {
    const LEAF: usize = 64;
    if xs.is_empty() {
        return 0.0;
    }
    let mut level: Vec<DoubleDouble> = xs
        .chunks(LEAF)
        .map(|chunk| {
            let mut acc = DoubleDouble::ZERO;
            for &x in chunk {
                acc = acc.add_f64(x as f64);
            }
            acc
        })
        .collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for pair in level.chunks(2) {
            if pair.len() == 2 {
                next.push(pair[0].add_dd(pair[1]));
            } else {
                next.push(pair[0]);
            }
        }
        level = next;
    }
    level[0].to_f32()
}

/// Deterministic dot product in fixed-tree ~106-bit Double-Double arithmetic with unconditional length check.
pub fn repro_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "repro_dot_f32 slice lengths must match: {} != {}",
        a.len(),
        b.len()
    );
    const LEAF: usize = 64;
    if a.is_empty() {
        return 0.0;
    }
    let mut level: Vec<DoubleDouble> = a
        .chunks(LEAF)
        .zip(b.chunks(LEAF))
        .map(|(ca, cb)| {
            let mut acc = DoubleDouble::ZERO;
            for (&x, &y) in ca.iter().zip(cb.iter()) {
                acc = acc.fma_f64(x as f64, y as f64);
            }
            acc
        })
        .collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for pair in level.chunks(2) {
            if pair.len() == 2 {
                next.push(pair[0].add_dd(pair[1]));
            } else {
                next.push(pair[0]);
            }
        }
        level = next;
    }
    level[0].to_f32()
}

/// Numerically stable Online Softmax / LogSumExp accumulator (Milakov & Gimelshein / FlashAttention).
#[derive(Debug, Clone, Copy)]
pub struct OnlineSoftmaxAcc {
    pub max_val: f32,
    pub sum_exp: f64,
}

impl Default for OnlineSoftmaxAcc {
    fn default() -> Self {
        Self::new()
    }
}

impl OnlineSoftmaxAcc {
    #[inline]
    pub const fn new() -> Self {
        Self {
            max_val: f32::NEG_INFINITY,
            sum_exp: 0.0,
        }
    }

    #[inline]
    pub fn update(&mut self, x: f32) {
        if self.max_val.is_nan() {
            return;
        }
        if x.is_nan() {
            self.max_val = f32::NAN;
            self.sum_exp = f64::NAN;
            return;
        }
        if x == f32::NEG_INFINITY {
            return;
        }
        if x == f32::INFINITY {
            if self.max_val == f32::INFINITY {
                self.sum_exp += 1.0;
            } else {
                self.max_val = f32::INFINITY;
                self.sum_exp = 1.0;
            }
            return;
        }
        if self.max_val == f32::INFINITY {
            return;
        }
        if x > self.max_val {
            if self.max_val.is_finite() {
                self.sum_exp *= ((self.max_val as f64) - (x as f64)).exp();
            }
            self.max_val = x;
            self.sum_exp += 1.0;
        } else {
            self.sum_exp += ((x as f64) - (self.max_val as f64)).exp();
        }
    }

    #[inline]
    pub fn log_sum_exp(self) -> f32 {
        if self.max_val.is_nan() {
            f32::NAN
        } else if self.max_val == f32::INFINITY {
            f32::INFINITY
        } else if self.sum_exp <= 0.0 || !self.max_val.is_finite() {
            f32::NEG_INFINITY
        } else {
            ((self.max_val as f64) + self.sum_exp.ln()) as f32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_double_beats_catastrophic_cancellation_and_avoids_double_rounding() {
        let data = [1e16_f64, 1.0, 1.0, -1e16_f64];
        let naive: f64 = data.iter().sum();
        let exact = repro_sum_f64(&data);
        assert_eq!(naive, 0.0);
        assert_eq!(exact, 2.0);

        // Overflow preserves +Inf instead of turning into Inf - Inf = NaN
        let inf_sum = repro_sum_f64(&[1e308, 1e308]);
        assert!(inf_sum.is_infinite() && inf_sum.is_sign_positive());
        let (p_inf, e_inf) = two_prod(1e200, 1e200);
        assert!(p_inf.is_infinite() && e_inf == 0.0);

        // Midpoint double-rounding regression test:
        // `1.0 + 3 * 2^-24` is halfway between odd `1.0 + 2^-23` and even `1.0 + 2^-22`.
        // Subtracting `2^-60` makes the true sum strictly below the midpoint, so single-rounding MUST yield `1.0 + 2^-23`,
        // whereas `(hi + lo) as f64 as f32` double-rounds UP to `1.0 + 2^-22`!
        let mid = 1.0_f64 + 3.0 * 2.0_f64.powi(-24);
        let tiny_neg = -2.0_f64.powi(-60);
        let dd = DoubleDouble::from_f64(mid).add_f64(tiny_neg);
        assert_eq!(dd.to_f32(), 1.0_f32 + 2.0_f32.powi(-23));
    }

    #[test]
    fn online_softmax_handles_neg_inf_pos_inf_nan_and_extreme_span() {
        let mut acc = OnlineSoftmaxAcc::new();
        acc.update(1000.0);
        acc.update(f32::NEG_INFINITY);
        acc.update(1000.0);
        let lse = acc.log_sum_exp();
        assert!((lse - (1000.0 + 2.0f32.ln())).abs() < 1e-4);

        let mut span = OnlineSoftmaxAcc::new();
        span.update(-1.0e38);
        span.update(1.0e38);
        assert!(span.log_sum_exp().is_finite());

        let mut inf_acc = OnlineSoftmaxAcc::new();
        inf_acc.update(1.0);
        inf_acc.update(f32::INFINITY);
        assert_eq!(inf_acc.log_sum_exp(), f32::INFINITY);

        let mut nan_acc = OnlineSoftmaxAcc::new();
        nan_acc.update(1.0);
        nan_acc.update(f32::NAN);
        assert!(nan_acc.log_sum_exp().is_nan());
    }
}
