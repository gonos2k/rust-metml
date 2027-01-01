//! Counter-based parallel Philox4x32-10 PRNG (Salmon et al., SC11).
//!
//! Stateless `(key, counter)` generation guarantees bit-identical random numbers across
//! CPU threads, SIMD lanes, and GPU warps without mutable global state.

const PHILOX_M4X32_0: u32 = 0xD251_1F53;
const PHILOX_M4X32_1: u32 = 0xCD9E_8D57;
const PHILOX_W32_0: u32 = 0x9E37_79B9;
const PHILOX_W32_1: u32 = 0xBB67_AE85;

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

    /// Deterministically derive an independent child stream (fork-safe, order-independent).
    #[inline]
    pub const fn split(self, child_id: u64) -> Self {
        let k0 = self.key[0].wrapping_add(PHILOX_W32_0) ^ (child_id as u32);
        let k1 = self.key[1].wrapping_add(PHILOX_W32_1) ^ ((child_id >> 32) as u32);
        Self {
            key: [k0, k1],
            counter: [0, 0, self.counter[2], self.counter[3].wrapping_add(1)],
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

    /// Generate the next 4 `u32` words and advance the 64-bit low counter.
    #[inline]
    pub fn next_u32x4(&mut self) -> [u32; 4] {
        let out = Self::sample_at(self.key, self.counter);
        let (c0, carry) = self.counter[0].overflowing_add(1);
        self.counter[0] = c0;
        if carry {
            self.counter[1] = self.counter[1].wrapping_add(1);
        }
        out
    }

    /// Generate 4 uniform `f32` values in `(0, 1]` (safe for `ln()`).
    #[inline]
    pub fn next_uniform_f32x4(&mut self) -> [f32; 4] {
        let w = self.next_u32x4();
        const SCALE: f32 = 1.0 / 4_294_967_296.0;
        [
            ((w[0] as f32) + 0.5) * SCALE,
            ((w[1] as f32) + 0.5) * SCALE,
            ((w[2] as f32) + 0.5) * SCALE,
            ((w[3] as f32) + 0.5) * SCALE,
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
        [r0 * th0.cos(), r0 * th0.sin(), r1 * th1.cos(), r1 * th1.sin()]
    }

    /// Fill a slice with `N(mean, std^2)` deterministically by element index (parallel-invariant!).
    pub fn fill_normal_indexed(&self, out: &mut [f32], mean: f32, std: f32) {
        for (chunk_idx, chunk) in out.chunks_mut(4).enumerate() {
            let mut ctr = self.counter;
            ctr[0] = ctr[0].wrapping_add(chunk_idx as u32);
            let w = Self::sample_at(self.key, ctr);
            const SCALE: f32 = 1.0 / 4_294_967_296.0;
            let u = [
                ((w[0] as f32) + 0.5) * SCALE,
                ((w[1] as f32) + 0.5) * SCALE,
                ((w[2] as f32) + 0.5) * SCALE,
                ((w[3] as f32) + 0.5) * SCALE,
            ];
            let r0 = (-2.0 * u[0].ln()).sqrt();
            let th0 = core::f32::consts::TAU * u[1];
            let r1 = (-2.0 * u[2].ln()).sqrt();
            let th1 = core::f32::consts::TAU * u[3];
            let vals = [r0 * th0.cos(), r0 * th0.sin(), r1 * th1.cos(), r1 * th1.sin()];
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
    pub fn fill_dropout_mask(&self, out: &mut [f32], drop_p: f32) {
        let keep_p = (1.0 - drop_p).clamp(1e-6, 1.0);
        let scale = 1.0 / keep_p;
        for (chunk_idx, chunk) in out.chunks_mut(4).enumerate() {
            let mut ctr = self.counter;
            ctr[0] = ctr[0].wrapping_add(chunk_idx as u32);
            let w = Self::sample_at(self.key, ctr);
            const U_SCALE: f32 = 1.0 / 4_294_967_296.0;
            for (dst, &word) in chunk.iter_mut().zip(w.iter()) {
                let u = ((word as f32) + 0.5) * U_SCALE;
                *dst = if u < drop_p { 0.0 } else { scale };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_is_deterministic_and_normal_moments_match() {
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

        let c0 = rng.split(1);
        let c1 = rng.split(2);
        assert_ne!(
            Philox4x32::sample_at(c0.key, c0.counter),
            Philox4x32::sample_at(c1.key, c1.counter)
        );
    }
}
