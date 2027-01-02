//! Counter-based parallel Philox4x32-10 PRNG (Salmon et al., SC11).
//!
//! Stateless `(key, counter)` generation guarantees bit-identical random numbers across
//! CPU threads, SIMD lanes, and GPU warps without mutable global state.

const PHILOX_M4X32_0: u32 = 0xD251_1F53;
const PHILOX_M4X32_1: u32 = 0xCD9E_8D57;
const PHILOX_W32_0: u32 = 0x9E37_79B9;
const PHILOX_W32_1: u32 = 0xBB67_AE85;

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Stateless counter-based `Philox4x32-10` random number generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Philox4x32 {
    key: [u32; 2],
    counter: [u32; 4],
}

impl Philox4x32 {
    /// Create a generator from a 64-bit seed and 64-bit subsequence/stream id.
    #[inline]
    pub const fn new(seed: u64, stream: u64) -> Self {
        Self {
            key: [seed as u32, (seed >> 32) as u32],
            counter: [0, 0, stream as u32, (stream >> 32) as u32],
        }
    }

    /// Deterministically derive an independent child stream via SplitMix64 key diffusion.
    #[inline]
    pub const fn split(self, child_id: u64) -> Self {
        let mixed = splitmix64(child_id);
        let k0 = self.key[0].wrapping_add(PHILOX_W32_0) ^ (mixed as u32);
        let k1 = self.key[1].wrapping_add(PHILOX_W32_1) ^ ((mixed >> 32) as u32);
        let hi_stream = (((self.counter[3] as u64) << 32) | (self.counter[2] as u64))
            .wrapping_add(1)
            ^ splitmix64(child_id ^ 0xA5A5_5A5A_F0F0_0F0F);
        Self {
            key: [k0, k1],
            counter: [0, 0, hi_stream as u32, (hi_stream >> 32) as u32],
        }
    }

    /// Evaluate 10 rounds of Philox4x32 at an explicit `(key, counter)` without mutating state.
    #[inline]
    pub fn sample_at(key: [u32; 2], counter: [u32; 4]) -> [u32; 4] {
        let mut ctr = counter;
        let mut k = key;
        for _ in 0..10 {
            let p0 = (PHILOX_M4X32_0 as u64) * (ctr[0] as u64);
            let p1 = (PHILOX_M4X32_1 as u64) * (ctr[2] as u64);
            let hi0 = (p0 >> 32) as u32;
            let lo0 = p0 as u32;
            let hi1 = (p1 >> 32) as u32;
            let lo1 = p1 as u32;
            ctr = [hi1 ^ ctr[1] ^ k[0], lo1, hi0 ^ ctr[3] ^ k[1], lo0];
            k[0] = k[0].wrapping_add(PHILOX_W32_0);
            k[1] = k[1].wrapping_add(PHILOX_W32_1);
        }
        ctr
    }

    #[inline]
    fn offset_counter(&self, chunk_idx: u64) -> [u32; 4] {
        let base_lo = ((self.counter[1] as u64) << 32) | (self.counter[0] as u64);
        let (next_lo, carry) = base_lo.overflowing_add(chunk_idx);
        let base_hi = ((self.counter[3] as u64) << 32) | (self.counter[2] as u64);
        let next_hi = if carry {
            base_hi.wrapping_add(1)
        } else {
            base_hi
        };
        [
            next_lo as u32,
            (next_lo >> 32) as u32,
            next_hi as u32,
            (next_hi >> 32) as u32,
        ]
    }

    /// Generate the next 4 `u32` words and advance the full 128-bit counter.
    #[inline]
    pub fn next_u32x4(&mut self) -> [u32; 4] {
        let out = Self::sample_at(self.key, self.counter);
        self.counter = self.offset_counter(1);
        out
    }

    /// Generate 4 open-interval uniform `f32` values strictly in `(0, 1)` (safe for both `ln(u)` and `< p`).
    #[inline]
    pub fn next_uniform_f32x4(&mut self) -> [f32; 4] {
        let w = self.next_u32x4();
        [
            u32_to_open_unit_f32(w[0]),
            u32_to_open_unit_f32(w[1]),
            u32_to_open_unit_f32(w[2]),
            u32_to_open_unit_f32(w[3]),
        ]
    }

    /// Generate 4 standard normal `N(0, 1)` `f32` values via Box-Muller transform.
    #[inline]
    pub fn next_normal_f32x4(&mut self) -> [f32; 4] {
        let u = self.next_uniform_f32x4();
        let r0 = (-2.0 * u[0].ln()).sqrt();
        let th0 = core::f32::consts::TAU * u[1];
        let r1 = (-2.0 * u[2].ln()).sqrt();
        let th1 = core::f32::consts::TAU * u[3];
        [
            r0 * th0.cos(),
            r0 * th0.sin(),
            r1 * th1.cos(),
            r1 * th1.sin(),
        ]
    }

    /// Fill a slice with `N(mean, std^2)` deterministically by element index (64-bit carry safe!).
    pub fn fill_normal_indexed(&self, out: &mut [f32], mean: f32, std: f32) {
        for (chunk_idx, chunk) in out.chunks_mut(4).enumerate() {
            let ctr = self.offset_counter(chunk_idx as u64);
            let w = Self::sample_at(self.key, ctr);
            let u = [
                u32_to_open_unit_f32(w[0]),
                u32_to_open_unit_f32(w[1]),
                u32_to_open_unit_f32(w[2]),
                u32_to_open_unit_f32(w[3]),
            ];
            let r0 = (-2.0 * u[0].ln()).sqrt();
            let th0 = core::f32::consts::TAU * u[1];
            let r1 = (-2.0 * u[2].ln()).sqrt();
            let th1 = core::f32::consts::TAU * u[3];
            let vals = [
                r0 * th0.cos(),
                r0 * th0.sin(),
                r1 * th1.cos(),
                r1 * th1.sin(),
            ];
            for (dst, &val) in chunk.iter_mut().zip(vals.iter()) {
                *dst = mean + std * val;
            }
        }
    }

    /// Fill a slice with Kaiming/He normal initialization `std = sqrt(2 / fan_in)` (or Xavier).
    pub fn fill_kaiming_normal(&self, out: &mut [f32], fan_in: usize) {
        let std = (2.0 / (fan_in.max(1) as f32)).sqrt();
        self.fill_normal_indexed(out, 0.0, std);
    }

    /// Generate inverted-dropout mask (`0.0` with prob `drop_p`, `1/(1-drop_p)` otherwise).
    /// Explicitly handles `drop_p <= 0.0` (`1.0` everywhere) and `drop_p >= 1.0` (`0.0` everywhere).
    pub fn fill_dropout_mask(&self, out: &mut [f32], drop_p: f32) {
        if !drop_p.is_finite() || drop_p >= 1.0 {
            out.fill(0.0);
            return;
        }
        if drop_p <= 0.0 {
            out.fill(1.0);
            return;
        }
        let scale = 1.0 / (1.0 - drop_p);
        for (chunk_idx, chunk) in out.chunks_mut(4).enumerate() {
            let ctr = self.offset_counter(chunk_idx as u64);
            let w = Self::sample_at(self.key, ctr);
            for (dst, &word) in chunk.iter_mut().zip(w.iter()) {
                let u = u32_to_open_unit_f32(word);
                *dst = if u < drop_p { 0.0 } else { scale };
            }
        }
    }
}

/// Map `u32` uniformly to open `(0.0, 1.0)` using 24-bit exact `f32` mantissa (`((w >> 9) + 0.5) * 2^-23`),
/// so `0 -> 2^-24 > 0.0` and `u32::MAX -> 1.0 - 2^-24 < 1.0` with zero `f32` midpoint rounding to `1.0`.
#[inline]
fn u32_to_open_unit_f32(w: u32) -> f32 {
    (((w >> 9) as f32) + 0.5) * (1.0 / 8_388_608.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_is_deterministic_carries_64bit_and_guards_dropout_extremes() {
        let rng = Philox4x32::new(42, 0);
        let mut a = vec![0.0f32; 4096];
        let mut b = vec![0.0f32; 4096];
        rng.fill_normal_indexed(&mut a, 0.0, 1.0);
        rng.fill_normal_indexed(&mut b, 0.0, 1.0);
        assert_eq!(a, b);

        let mean = a.iter().map(|&x| x as f64).sum::<f64>() / a.len() as f64;
        let var = a
            .iter()
            .map(|&x| {
                let d = x as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / a.len() as f64;
        assert!(mean.abs() < 0.06, "mean={mean}");
        assert!((var - 1.0).abs() < 0.08, "var={var}");

        // Verify open interval `(0, 1)` even at `u32::MAX` and `0`
        assert!(u32_to_open_unit_f32(0) > 0.0);
        assert!(u32_to_open_unit_f32(u32::MAX) < 1.0);

        // Verify 64-bit counter carry across `u32::MAX` boundary
        let mut near_wrap = Philox4x32::new(7, 0);
        near_wrap.counter[0] = u32::MAX;
        let c_carried = near_wrap.offset_counter(2);
        assert_eq!(c_carried[0], 1);
        assert_eq!(c_carried[1], 1);

        // Verify `drop_p = 1.0` never emits a `1e6` spike
        let mut mask = [1.0f32; 16];
        rng.fill_dropout_mask(&mut mask, 1.0);
        assert!(mask.iter().all(|&v| v == 0.0));
        rng.fill_dropout_mask(&mut mask, 0.0);
        assert!(mask.iter().all(|&v| v == 1.0));
    }
}
