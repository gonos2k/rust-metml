//! CPU compute backend with runtime AVX2+FMA SIMD dispatch, cache-blocked tiling,
//! scoped multi-threading, and 0-ULP deterministic Double-Double GEMM.

pub mod simd;

pub use simd::active_simd_isa;
use axiom_core::{repro_dot_f32, OnlineSoftmaxAcc};

/// Execution mode for CPU kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelDispatchMode {
    /// Fastest available hardware path (AVX2+FMA tiled + multi-threaded).
    FastSimd,
    /// Portable scalar baseline (for benchmarking & verification).
    PortableScalar,
    /// 0-ULP deterministic Double-Double accumulation (bit-identical across threads).
    DeterministicRepro,
}

/// Fast SIMD dot product of two equal-length `f32` slices.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    simd::dot_f32_dispatch(a, b)
}

/// Portable scalar reference GEMM `C[m, n] = A[m, k] * B[k, n]` (row-major).
pub fn matmul_f32_scalar(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    c.fill(0.0);
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let av = a_row[p];
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                c_row[j] += av * b_row[j];
            }
        }
    }
}

/// Deterministic 0-ULP GEMM using fixed-tree Double-Double dot products (bit-identical across threads).
pub fn matmul_f32_repro(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    // Transpose B once for contiguous inner slices
    let mut bt = vec![0.0f32; n * k];
    for p in 0..k {
        for j in 0..n {
            bt[j * k + p] = b[p * n + j];
        }
    }
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(m.max(1));

    if threads <= 1 || m * n * k < 32_768 {
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            for j in 0..n {
                let b_col = &bt[j * k..(j + 1) * k];
                c[i * n + j] = repro_dot_f32(a_row, b_col);
            }
        }
        return;
    }

    let rows_per_chunk = m.div_ceil(threads);
    std::thread::scope(|s| {
        for (chunk_idx, c_chunk) in c.chunks_mut(rows_per_chunk * n).enumerate() {
            let row_start = chunk_idx * rows_per_chunk;
            let row_count = c_chunk.len() / n;
            let bt_ref = &bt;
            s.spawn(move || {
                for local_i in 0..row_count {
                    let i = row_start + local_i;
                    let a_row = &a[i * k..(i + 1) * k];
                    for j in 0..n {
                        let b_col = &bt_ref[j * k..(j + 1) * k];
                        c_chunk[local_i * n + j] = repro_dot_f32(a_row, b_col);
                    }
                }
            });
        }
    });
}

/// High-performance tiled AVX2+FMA multi-threaded GEMM `C[m, n] = A[m, k] * B[k, n]`.
pub fn matmul_f32(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    assert_eq!(c.len(), m * n);
    c.fill(0.0);

    if m == 0 || k == 0 || n == 0 {
        return;
    }

    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(m);

    // Parallelize across row strips when work exceeds thread-spawn amortization threshold
    if threads <= 1 || m * k * n < 65_536 {
        matmul_rows_tiled(a, b, c, 0, m, k, n);
        return;
    }

    let rows_per_chunk = m.div_ceil(threads);
    std::thread::scope(|s| {
        for (chunk_idx, c_chunk) in c.chunks_mut(rows_per_chunk * n).enumerate() {
            let row_start = chunk_idx * rows_per_chunk;
            let row_count = c_chunk.len() / n;
            let a_slice = &a[row_start * k..(row_start + row_count) * k];
            s.spawn(move || {
                matmul_rows_tiled(a_slice, b, c_chunk, 0, row_count, k, n);
            });
        }
    });
}

/// L1/L2 cache-blocked outer-product GEMM using runtime-dispatched AVX2+FMA `axpy`.
fn matmul_rows_tiled(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    row_offset: usize,
    m: usize,
    k: usize,
    n: usize,
) {
    const BM: usize = 32;
    const BK: usize = 64;
    const BN: usize = 128;

    let mut i0 = row_offset;
    while i0 < row_offset + m {
        let i_end = (i0 + BM).min(row_offset + m);
        let mut p0 = 0;
        while p0 < k {
            let p_end = (p0 + BK).min(k);
            let mut j0 = 0;
            while j0 < n {
                let j_end = (j0 + BN).min(n);
                for i in i0..i_end {
                    let c_seg = &mut c[i * n + j0..i * n + j_end];
                    for p in p0..p_end {
                        let av = a[i * k + p];
                        let b_seg = &b[p * n + j0..p * n + j_end];
                        simd::axpy_f32_dispatch(av, b_seg, c_seg);
                    }
                }
                j0 = j_end;
            }
            p0 = p_end;
        }
        i0 = i_end;
    }
}

/// RMSNorm over a contiguous last-dimension slice: `out[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]`.
pub fn rmsnorm_f32(x: &[f32], weight: &[f32], out: &mut [f32], eps: f32) {
    assert_eq!(x.len(), weight.len());
    assert_eq!(x.len(), out.len());
    let sq_sum = simd::dot_f32_dispatch(x, x) as f64;
    let inv_rms = 1.0 / ((sq_sum / (x.len().max(1) as f64)) + (eps as f64)).sqrt();
    let inv_rms_f32 = inv_rms as f32;
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms_f32 * weight[i];
    }
}

/// SiLU (Swish) activation: `out[i] = x[i] / (1 + exp(-x[i]))`.
pub fn silu_f32(x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), out.len());
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = v / (1.0 + (-v).exp());
    }
}

/// Numerically stable row softmax using online max-subtract; preserves `-inf` mask positions as `0.0`.
pub fn softmax_row_f32(x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), out.len());
    let mut acc = OnlineSoftmaxAcc::new();
    for &v in x {
        acc.update(v);
    }
    let inv_sum = if acc.sum_exp > 0.0 {
        1.0 / acc.sum_exp
    } else {
        0.0
    };
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        if v == f32::NEG_INFINITY || !acc.max_val.is_finite() {
            *o = 0.0;
        } else {
            *o = (((v - acc.max_val) as f64).exp() * inv_sum) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_gemm_matches_scalar_and_repro() {
        let (m, k, n) = (37, 53, 41);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let mut c_scalar = vec![0.0f32; m * n];
        let mut c_simd = vec![0.0f32; m * n];
        let mut c_repro = vec![0.0f32; m * n];

        matmul_f32_scalar(&a, &b, &mut c_scalar, m, k, n);
        matmul_f32(&a, &b, &mut c_simd, m, k, n);
        matmul_f32_repro(&a, &b, &mut c_repro, m, k, n);

        for i in 0..m * n {
            assert!((c_scalar[i] - c_simd[i]).abs() < 1e-4, "mismatch at {i}");
            assert!((c_repro[i] - c_simd[i]).abs() < 1e-4, "repro mismatch at {i}");
        }
    }
}
