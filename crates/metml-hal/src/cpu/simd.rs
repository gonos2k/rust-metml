//! Runtime-dispatched x86_64 AVX-512F (512-bit) and AVX2+FMA (256-bit) SIMD micro-kernels.
//!
//! Strictly whitelisted `unsafe` firewall file inside `metml-hal`.

/// Report the active runtime-dispatched SIMD ISA tier.
pub fn active_simd_isa() -> &'static str {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return "AVX-512F (512-bit, 16x f32)";
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return "AVX2+FMA (256-bit, 8x f32)";
        }
    }
    "Portable Scalar"
}

/// Runtime-dispatched fused multiply-add: `y[i] += a * x[i]` (AVX-512F -> AVX2+FMA -> Scalar).
#[inline]
pub fn axpy_f32_dispatch(a: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(
        x.len(),
        y.len(),
        "axpy_f32_dispatch length mismatch: x.len()={} != y.len()={}",
        x.len(),
        y.len()
    );
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: CPUID confirmed AVX-512F support and unconditional `assert_eq!` proved `x.len() == y.len()`.
            unsafe {
                axpy_f32_avx512(a, x, y);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPUID confirmed AVX2 + FMA support and unconditional `assert_eq!` proved `x.len() == y.len()`.
            unsafe {
                axpy_f32_avx2_fma(a, x, y);
            }
            return;
        }
    }
    axpy_f32_scalar(a, x, y);
}

/// Runtime-dispatched dot product: `sum_i a[i] * b[i]` (AVX-512F -> AVX2+FMA -> Scalar).
#[inline]
pub fn dot_f32_dispatch(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "dot_f32_dispatch length mismatch: a.len()={} != b.len()={}",
        a.len(),
        b.len()
    );
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: CPUID confirmed AVX-512F support and unconditional `assert_eq!` proved `a.len() == b.len()`.
            return unsafe { dot_f32_avx512(a, b) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPUID confirmed AVX2 + FMA support and unconditional `assert_eq!` proved `a.len() == b.len()`.
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

#[inline]
fn axpy_f32_scalar(a: f32, x: &[f32], y: &mut [f32]) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi = a.mul_add(xi, *yi);
    }
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = x.mul_add(y, acc);
    }
    acc
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn axpy_f32_avx512(a: f32, x: &[f32], y: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let n = x.len();
    let va = _mm512_set1_ps(a);
    let mut i = 0;

    // 4x unrolled (64 f32s per iteration = 256 bytes/iter)
    while i + 64 <= n {
        let xp = x.as_ptr().add(i);
        let yp = y.as_mut_ptr().add(i);

        let y0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(xp), _mm512_loadu_ps(yp));
        let y1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(xp.add(16)), _mm512_loadu_ps(yp.add(16)));
        let y2 = _mm512_fmadd_ps(va, _mm512_loadu_ps(xp.add(32)), _mm512_loadu_ps(yp.add(32)));
        let y3 = _mm512_fmadd_ps(va, _mm512_loadu_ps(xp.add(48)), _mm512_loadu_ps(yp.add(48)));

        _mm512_storeu_ps(yp, y0);
        _mm512_storeu_ps(yp.add(16), y1);
        _mm512_storeu_ps(yp.add(32), y2);
        _mm512_storeu_ps(yp.add(48), y3);
        i += 64;
    }

    while i + 16 <= n {
        let xp = x.as_ptr().add(i);
        let yp = y.as_mut_ptr().add(i);
        let res = _mm512_fmadd_ps(va, _mm512_loadu_ps(xp), _mm512_loadu_ps(yp));
        _mm512_storeu_ps(yp, res);
        i += 16;
    }

    while i < n {
        *y.get_unchecked_mut(i) = a.mul_add(*x.get_unchecked(i), *y.get_unchecked(i));
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let n = a.len();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0;

    while i + 32 <= n {
        let ap = a.as_ptr().add(i);
        let bp = b.as_ptr().add(i);
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap), _mm512_loadu_ps(bp), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(16)), _mm512_loadu_ps(bp.add(16)), acc1);
        i += 32;
    }
    acc0 = _mm512_add_ps(acc0, acc1);

    while i + 16 <= n {
        let ap = a.as_ptr().add(i);
        let bp = b.as_ptr().add(i);
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap), _mm512_loadu_ps(bp), acc0);
        i += 16;
    }

    let mut total = _mm512_reduce_add_ps(acc0);
    while i < n {
        total = a.get_unchecked(i).mul_add(*b.get_unchecked(i), total);
        i += 1;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2_fma(a: f32, x: &[f32], y: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let n = x.len();
    let va = _mm256_set1_ps(a);
    let mut i = 0;

    while i + 32 <= n {
        let xp = x.as_ptr().add(i);
        let yp = y.as_mut_ptr().add(i);

        let y0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(xp), _mm256_loadu_ps(yp));
        let y1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(xp.add(8)), _mm256_loadu_ps(yp.add(8)));
        let y2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(xp.add(16)), _mm256_loadu_ps(yp.add(16)));
        let y3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(xp.add(24)), _mm256_loadu_ps(yp.add(24)));

        _mm256_storeu_ps(yp, y0);
        _mm256_storeu_ps(yp.add(8), y1);
        _mm256_storeu_ps(yp.add(16), y2);
        _mm256_storeu_ps(yp.add(24), y3);
        i += 32;
    }

    while i + 8 <= n {
        let xp = x.as_ptr().add(i);
        let yp = y.as_mut_ptr().add(i);
        let res = _mm256_fmadd_ps(va, _mm256_loadu_ps(xp), _mm256_loadu_ps(yp));
        _mm256_storeu_ps(yp, res);
        i += 8;
    }

    while i < n {
        *y.get_unchecked_mut(i) = a.mul_add(*x.get_unchecked(i), *y.get_unchecked(i));
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;

    while i + 16 <= n {
        let ap = a.as_ptr().add(i);
        let bp = b.as_ptr().add(i);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap), _mm256_loadu_ps(bp), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(8)), _mm256_loadu_ps(bp.add(8)), acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);

    while i + 8 <= n {
        let ap = a.as_ptr().add(i);
        let bp = b.as_ptr().add(i);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap), _mm256_loadu_ps(bp), acc0);
        i += 8;
    }

    let hi = _mm256_extractf128_ps(acc0, 1);
    let lo = _mm256_castps256_ps128(acc0);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));

    while i < n {
        total = a.get_unchecked(i).mul_add(*b.get_unchecked(i), total);
        i += 1;
    }
    total
}
