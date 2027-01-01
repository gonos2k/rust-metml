//! Deterministic 0-ULP / Compensated Numerics (`DoubleDouble`, Neumaier, fixed-tree `ReproSum`).
//!
//! Eliminates floating-point non-associativity drift across thread counts and accelerators
//! (key evolution beyond standard DL frameworks for reproducible training and scientific ML).

/// Error-free transformation `TwoSum`: returns `(s, e)` with `s + e == a + b` exactly.
#[inline]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

/// Error-free transformation `TwoProd` via hardware FMA: returns `(p, e)` with `p + e == a * b` exactly.
#[inline]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

/// Double-Double (~106-bit significand, ~31 decimal digits) compensated number.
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
        let (hi, lo) = two_sum(s, self.lo + e);
        Self { hi, lo }
    }

    #[inline]
    pub fn add_dd(self, rhs: Self) -> Self {
        let (s, e) = two_sum(self.hi, rhs.hi);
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
        self.hi + self.lo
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
        Self { sum: 0.0, comp: 0.0 }
    }

    #[inline]
    pub fn push(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    pub fn finish(self) -> f64 {
        self.sum + self.comp
    }
}

/// Fixed-chunk binary-tree Double-Double sum: bit-identical regardless of thread scheduling.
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

/// Deterministic 0-ULP f32 sum evaluated in fixed-tree Double-Double arithmetic.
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
    level[0].to_f64() as f32
}

/// Deterministic 0-ULP dot product in fixed-tree Double-Double arithmetic.
pub fn repro_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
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
    level[0].to_f64() as f32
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
        if x == f32::NEG_INFINITY {
            return;
        }
        if x > self.max_val {
            if self.max_val.is_finite() {
                self.sum_exp *= ((self.max_val - x) as f64).exp();
            }
            self.max_val = x;
            self.sum_exp += 1.0;
        } else {
            self.sum_exp += ((x - self.max_val) as f64).exp();
        }
    }

    #[inline]
    pub fn log_sum_exp(self) -> f32 {
        if self.sum_exp <= 0.0 || !self.max_val.is_finite() {
            f32::NEG_INFINITY
        } else {
            self.max_val + (self.sum_exp.ln() as f32)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_double_beats_catastrophic_cancellation() {
        // 1e16 + 1.0 + 1.0 - 1e16 = 2.0 (naive f64 loses the +1.0 terms completely!)
        let data = [1e16_f64, 1.0, 1.0, -1e16_f64];
        let naive: f64 = data.iter().sum();
        let exact = repro_sum_f64(&data);
        assert_eq!(naive, 0.0);
        assert_eq!(exact, 2.0);
    }

    #[test]
    fn online_softmax_handles_neg_inf_masks() {
        let mut acc = OnlineSoftmaxAcc::new();
        acc.update(1000.0);
        acc.update(f32::NEG_INFINITY);
        acc.update(1000.0);
        let lse = acc.log_sum_exp();
        assert!((lse - (1000.0 + 2.0f32.ln())).abs() < 1e-4);
    }
}
