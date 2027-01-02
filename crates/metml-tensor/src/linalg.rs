//! Numerical Linear Algebra, Sparse Krylov/Multigrid PDE Solvers,
//! Second-Order & Nonsmooth Convex Optimization, Linear Programming, and LQR Optimal Control.
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]` (enforced at crate root).

use crate::sparse::CsrMatrix;
use metml_core::philox::Philox4x32;
use metml_core::{AxiomError, AxiomResult};

#[inline]
fn inv_arg(msg: &str) -> AxiomError {
    AxiomError::InvalidArgument(msg.to_string())
}

#[inline]
fn ensure_finite(xs: &[f64], ctx: &str) -> AxiomResult<()> {
    if let Some((idx, _)) = xs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(AxiomError::NonFiniteDetected {
            index: idx,
            detail: ctx.to_string(),
        });
    }
    Ok(())
}

#[inline]
fn checked_mat_len(rows: usize, cols: usize) -> AxiomResult<usize> {
    rows.checked_mul(cols)
        .filter(|&len| len <= (isize::MAX as usize) / 8)
        .ok_or_else(|| inv_arg("matrix dimensions overflow"))
}

#[inline]
fn dot64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn norm2(a: &[f64]) -> f64 {
    let mut m = 0.0_f64;
    for &v in a {
        if v.is_nan() {
            return f64::NAN;
        }
        let av = v.abs();
        if av > m {
            m = av;
        }
    }
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    let mut sum_sq = 0.0_f64;
    for &v in a {
        let s = v / m;
        sum_sq += s * s;
    }
    m * sum_sq.sqrt()
}

fn matmul_f64(m: usize, k: usize, n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            for j in 0..n {
                c[i * n + j] += aip * b[p * n + j];
            }
        }
    }
    c
}

fn transpose_f64(m: usize, n: usize, a: &[f64]) -> Vec<f64> {
    let mut t = vec![0.0; n * m];
    for i in 0..m {
        for j in 0..n {
            t[j * m + i] = a[i * n + j];
        }
    }
    t
}

// ============================================================================
// 1. Dense Matrix Decompositions: LU, Cholesky, Householder QR, Jacobi Eigen, SVD
// ============================================================================

/// Row-equilibrated scaled partial-pivoting Gaussian Elimination (`PA = LU`) solving `A x = b`.
/// Returns `(solution_x, det_a)`.
pub fn lu_solve_f64(n: usize, a: &[f64], b: &[f64]) -> AxiomResult<(Vec<f64>, f64)> {
    let nn = checked_mat_len(n, n)?;
    if n == 0 || a.len() != nn || b.len() != n {
        return Err(inv_arg("lu_solve_f64 dimension mismatch"));
    }
    ensure_finite(a, "lu_solve_f64 A")?;
    ensure_finite(b, "lu_solve_f64 b")?;

    let mut lu = a.to_vec();
    let mut rhs = b.to_vec();
    let mut row_max = vec![0.0_f64; n];
    for r in 0..n {
        let mut rm = 0.0_f64;
        for c in 0..n {
            rm = rm.max(lu[r * n + c].abs());
        }
        if !rm.is_finite() || rm == 0.0 {
            return Err(inv_arg("lu_solve_f64 singular or near-singular matrix"));
        }
        row_max[r] = rm;
    }

    let mut det_sign = 1.0_f64;

    for col in 0..n {
        let mut piv = col;
        let mut best_ratio = -1.0_f64;
        for r in col..n {
            let entry = lu[r * n + col];
            if !entry.is_finite() {
                return Err(AxiomError::NonFiniteDetected {
                    index: r * n + col,
                    detail: "lu_solve_f64 elimination overflow".to_string(),
                });
            }
            let ratio = entry.abs() / row_max[r];
            if !ratio.is_finite() {
                return Err(AxiomError::NonFiniteDetected {
                    index: r * n + col,
                    detail: "lu_solve_f64 scaled pivot ratio overflow".to_string(),
                });
            }
            if ratio > best_ratio {
                best_ratio = ratio;
                piv = r;
            }
        }
        if lu[piv * n + col].abs() < 1e-14 * row_max[piv] {
            return Err(inv_arg("lu_solve_f64 singular or near-singular matrix"));
        }
        if piv != col {
            for c in 0..n {
                lu.swap(col * n + c, piv * n + c);
            }
            rhs.swap(col, piv);
            row_max.swap(col, piv);
            det_sign = -det_sign;
        }
        let piv_val = lu[col * n + col];
        for i in (col + 1)..n {
            let factor = lu[i * n + col] / piv_val;
            if !factor.is_finite() {
                return Err(AxiomError::NonFiniteDetected {
                    index: i * n + col,
                    detail: "lu_solve_f64 multiplier overflow".to_string(),
                });
            }
            lu[i * n + col] = factor;
            for j in (col + 1)..n {
                lu[i * n + j] -= factor * lu[col * n + j];
            }
            rhs[i] -= factor * rhs[col];
            if !rhs[i].is_finite() {
                return Err(AxiomError::NonFiniteDetected {
                    index: i,
                    detail: "lu_solve_f64 rhs elimination overflow".to_string(),
                });
            }
        }
    }

    let mut det = det_sign;
    for i in 0..n {
        det *= lu[i * n + i];
    }
    if !det.is_finite() || det == 0.0 {
        // Recover exact finite determinant on multi-scale matrices (e.g. diag(1e200, 1e200, 1e-300))
        // when intermediate partial products overflow or underflow.
        let mut m_prod = det_sign;
        let mut exp_sum: i64 = 0;
        for i in 0..n {
            let d = lu[i * n + i];
            let bits = d.to_bits();
            let sign = if (bits >> 63) != 0 { -1.0 } else { 1.0 };
            let raw_exp = ((bits >> 52) & 0x7FF) as i32;
            let (m_i, e_i) = if raw_exp == 0 {
                let norm = d.abs() * 18_446_744_073_709_551_616.0;
                let nb = norm.to_bits();
                let ne = ((nb >> 52) & 0x7FF) as i32 - 64;
                (
                    sign * f64::from_bits(0x3FE0_0000_0000_0000 | (nb & 0x000F_FFFF_FFFF_FFFF)),
                    ne - 1022,
                )
            } else {
                (
                    sign * f64::from_bits(0x3FE0_0000_0000_0000 | (bits & 0x000F_FFFF_FFFF_FFFF)),
                    raw_exp - 1022,
                )
            };
            m_prod *= m_i;
            exp_sum += e_i as i64;
            if m_prod.abs() < 0.5 && m_prod != 0.0 {
                m_prod *= 2.0;
                exp_sum -= 1;
            }
        }
        if (-1075..=1024).contains(&exp_sum) {
            let mut scaled = m_prod;
            let mut rem = exp_sum as i32;
            while rem != 0 {
                let step = rem.clamp(-512, 512);
                scaled *= f64::from_bits(((1023 + step) as u64) << 52);
                rem -= step;
            }
            det = scaled;
        }
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut acc = rhs[i];
        for j in (i + 1)..n {
            acc -= lu[i * n + j] * x[j];
        }
        x[i] = acc / lu[i * n + i];
    }
    ensure_finite(&x, "lu_solve_f64 output")?;
    Ok((x, det))
}

/// Cholesky decomposition $A = L L^T$ for symmetric positive-definite `n x n` matrix.
pub fn cholesky_decompose_f64(n: usize, a: &[f64]) -> AxiomResult<Vec<f64>> {
    let nn = checked_mat_len(n, n)?;
    if n == 0 || a.len() != nn {
        return Err(inv_arg("cholesky_decompose_f64 dimension mismatch"));
    }
    ensure_finite(a, "cholesky_decompose_f64")?;

    for k in 0..n {
        if !a[k * n + k].is_finite() || a[k * n + k] <= 0.0 {
            return Err(inv_arg(
                "cholesky_decompose_f64 matrix is not positive definite",
            ));
        }
    }

    let mut l = vec![0.0; nn];
    for i in 0..n {
        let aii = a[i * n + i];
        for j in 0..=i {
            let aij = a[i * n + j];
            let aji = a[j * n + i];
            if (aij - aji).abs() > 1e-10 * aij.abs().max(aji.abs()) {
                return Err(inv_arg("cholesky_decompose_f64 requires symmetric matrix"));
            }
            let mut sum = aij;
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || !aii.is_finite() || aii <= 0.0 || sum <= 1e-15 * aii {
                    return Err(inv_arg(
                        "cholesky_decompose_f64 matrix is not positive definite",
                    ));
                }
                let lii = sum.sqrt();
                if !lii.is_finite() || lii <= 0.0 {
                    return Err(inv_arg(
                        "cholesky_decompose_f64 matrix is not positive definite",
                    ));
                }
                l[i * n + i] = lii;
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    ensure_finite(&l, "cholesky_decompose_f64 output")?;
    Ok(l)
}

/// Solve `A x = b` given lower-triangular Cholesky factor `L` (`A = L L^T`).
pub fn cholesky_solve_with_factor(n: usize, l: &[f64], b: &[f64]) -> AxiomResult<Vec<f64>> {
    let nn = checked_mat_len(n, n)?;
    if n == 0 || l.len() != nn || b.len() != n {
        return Err(inv_arg("cholesky_solve_with_factor dimension mismatch"));
    }
    ensure_finite(l, "cholesky_solve_with_factor L")?;
    ensure_finite(b, "cholesky_solve_with_factor b")?;
    for i in 0..n {
        if l[i * n + i] <= 0.0 {
            return Err(inv_arg(
                "cholesky_solve_with_factor requires positive diagonal in L",
            ));
        }
    }

    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * y[k];
        }
        y[i] = s / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    ensure_finite(&x, "cholesky_solve_with_factor output")?;
    Ok(x)
}

/// Solve symmetric positive-definite system `A x = b` via Cholesky factorization.
pub fn cholesky_solve_f64(n: usize, a: &[f64], b: &[f64]) -> AxiomResult<Vec<f64>> {
    let nn = checked_mat_len(n, n)?;
    if n == 0 || a.len() != nn || b.len() != n {
        return Err(inv_arg("cholesky_solve_f64 dimension mismatch"));
    }
    ensure_finite(b, "cholesky_solve_f64 b")?;
    let l = cholesky_decompose_f64(n, a)?;
    cholesky_solve_with_factor(n, &l, b)
}

/// Output of [`householder_qr_f64`].
#[derive(Debug, Clone)]
pub struct QrOutcome {
    /// Orthonormal `m x m` matrix $Q$.
    pub q: Vec<f64>,
    /// Upper-triangular `m x n` matrix $R$.
    pub r: Vec<f64>,
}

/// Full Householder QR Decomposition $A = Q R$ for `m x n` matrix (`m >= n > 0`).
pub fn householder_qr_f64(m: usize, n: usize, a: &[f64]) -> AxiomResult<QrOutcome> {
    let mn = checked_mat_len(m, n)?;
    let mm = checked_mat_len(m, m)?;
    if m == 0 || n == 0 || m < n || a.len() != mn {
        return Err(inv_arg("householder_qr_f64 requires m >= n > 0"));
    }
    ensure_finite(a, "householder_qr_f64")?;

    let mut r = a.to_vec();
    let mut q = vec![0.0; mm];
    for i in 0..m {
        q[i * m + i] = 1.0;
    }

    for k in 0..n {
        let len = m - k;
        let mut x = vec![0.0; len];
        for i in 0..len {
            x[i] = r[(k + i) * n + k];
        }
        let norm_x = norm2(&x);
        if !norm_x.is_finite() || norm_x <= 0.0 {
            continue;
        }
        for xi in &mut x {
            *xi /= norm_x;
        }
        let sign = if x[0] >= 0.0 { 1.0 } else { -1.0 };
        x[0] += sign;
        let norm_v = norm2(&x);
        if !norm_v.is_finite() || norm_v <= 0.0 {
            continue;
        }
        for xi in &mut x {
            *xi /= norm_v;
        }

        // R[k.., k..] -= 2 v (v^T R[k.., k..])
        for col in k..n {
            let mut vt_r = 0.0;
            for i in 0..len {
                vt_r += x[i] * r[(k + i) * n + col];
            }
            for i in 0..len {
                r[(k + i) * n + col] -= 2.0 * x[i] * vt_r;
            }
        }

        // Q[.., k..] -= 2 (Q[.., k..] v) v^T
        for row in 0..m {
            let mut q_v = 0.0;
            for i in 0..len {
                q_v += q[row * m + (k + i)] * x[i];
            }
            for i in 0..len {
                q[row * m + (k + i)] -= 2.0 * q_v * x[i];
            }
        }
    }
    ensure_finite(&q, "householder_qr_f64 Q")?;
    ensure_finite(&r, "householder_qr_f64 R")?;
    Ok(QrOutcome { q, r })
}

/// Overdetermined least-squares solver $\min_x \|A x - b\|_2$ via Householder QR.
pub fn qr_least_squares_f64(m: usize, n: usize, a: &[f64], b: &[f64]) -> AxiomResult<Vec<f64>> {
    let mn = checked_mat_len(m, n)?;
    if m == 0 || n == 0 || m < n || a.len() != mn || b.len() != m {
        return Err(inv_arg("qr_least_squares_f64 dimension mismatch"));
    }
    ensure_finite(a, "qr_least_squares_f64 A")?;
    ensure_finite(b, "qr_least_squares_f64 b")?;
    let a_max = a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if !a_max.is_finite() || a_max <= 0.0 {
        return Err(inv_arg("qr_least_squares_f64 rank-deficient R"));
    }

    let qr = householder_qr_f64(m, n, a)?;
    // y = Q^T b (first n rows)
    let mut y = vec![0.0; n];
    for j in 0..n {
        let mut s = 0.0;
        for i in 0..m {
            s += qr.q[i * m + j] * b[i];
        }
        y[j] = s;
    }
    let diag_thresh = 1e-14 * a_max;
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let diag = qr.r[i * n + i];
        if !diag.is_finite() || diag.abs() < diag_thresh {
            return Err(inv_arg("qr_least_squares_f64 rank-deficient R"));
        }
        let mut s = y[i];
        for j in (i + 1)..n {
            s -= qr.r[i * n + j] * x[j];
        }
        x[i] = s / diag;
    }
    ensure_finite(&x, "qr_least_squares_f64 output")?;
    Ok(x)
}

/// Output of [`jacobi_symmetric_eigen_f64`].
#[derive(Debug, Clone)]
pub struct EigenOutcome {
    /// Eigenvalues sorted descending.
    pub eigenvalues: Vec<f64>,
    /// Row-major `n x n` matrix whose column `k` is the unit eigenvector for `eigenvalues[k]`.
    pub eigenvectors: Vec<f64>,
}

/// Cyclic Jacobi Orthogonal Similarity Eigendecomposition for symmetric `n x n` matrices.
pub fn jacobi_symmetric_eigen_f64(
    n: usize,
    a: &[f64],
    max_sweeps: usize,
) -> AxiomResult<EigenOutcome> {
    let nn = checked_mat_len(n, n)?;
    if n == 0 || a.len() != nn {
        return Err(inv_arg("jacobi_symmetric_eigen_f64 dimension mismatch"));
    }
    if max_sweeps == 0 {
        return Err(inv_arg(
            "jacobi_symmetric_eigen_f64 requires max_sweeps >= 1",
        ));
    }
    ensure_finite(a, "jacobi_symmetric_eigen_f64")?;

    for i in 0..n {
        for j in 0..i {
            let aij = a[i * n + j];
            let aji = a[j * n + i];
            if (aij - aji).abs() > 1e-10 * aij.abs().max(aji.abs()) {
                return Err(inv_arg(
                    "jacobi_symmetric_eigen_f64 requires symmetric matrix",
                ));
            }
        }
    }

    let mut v = vec![0.0; nn];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let scale = a.iter().map(|val| val.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(EigenOutcome {
            eigenvalues: vec![0.0; n],
            eigenvectors: v,
        });
    }

    let mut d: Vec<f64> = a.iter().map(|&val| val / scale).collect();
    let off_tol = 1e-13 * (n as f64).sqrt();
    let mut converged = false;
    for _ in 0..max_sweeps {
        let mut off_norm = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                off_norm += d[p * n + q] * d[p * n + q];
            }
        }
        if off_norm.sqrt() <= off_tol {
            converged = true;
            break;
        }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[p * n + q];
                if apq.abs() < 1e-18 {
                    continue;
                }
                let app = d[p * n + p];
                let aqq = d[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + 1.0_f64.hypot(tau))
                } else {
                    -1.0 / (-tau + 1.0_f64.hypot(tau))
                };
                let c = 1.0 / 1.0_f64.hypot(t);
                let s = t * c;

                d[p * n + p] = app - t * apq;
                d[q * n + q] = aqq + t * apq;
                d[p * n + q] = 0.0;
                d[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = d[r * n + p];
                        let arq = d[r * n + q];
                        d[r * n + p] = c * arp - s * arq;
                        d[p * n + r] = d[r * n + p];
                        d[r * n + q] = s * arp + c * arq;
                        d[q * n + r] = d[r * n + q];
                    }
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    if !converged {
        let mut off_norm = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                off_norm += d[p * n + q] * d[p * n + q];
            }
        }
        if !off_norm.is_finite() || off_norm.sqrt() > off_tol {
            return Err(inv_arg(
                "jacobi_symmetric_eigen_f64 failed to converge within max_sweeps",
            ));
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[j * n + j].total_cmp(&d[i * n + i]));
    let mut eigenvalues = Vec::with_capacity(n);
    let mut eigenvectors = vec![0.0; nn];
    for (new_col, &old_col) in order.iter().enumerate() {
        eigenvalues.push(d[old_col * n + old_col] * scale);
        for row in 0..n {
            eigenvectors[row * n + new_col] = v[row * n + old_col];
        }
    }
    ensure_finite(&eigenvalues, "jacobi_symmetric_eigen_f64 eigenvalues")?;
    ensure_finite(&eigenvectors, "jacobi_symmetric_eigen_f64 eigenvectors")?;
    Ok(EigenOutcome {
        eigenvalues,
        eigenvectors,
    })
}

/// Thin Singular Value Decomposition $A = U \operatorname{diag}(S) V^T$ (`r = min(m, n)`).
#[derive(Debug, Clone)]
pub struct SvdOutcome {
    /// `m x r` column-orthonormal left singular vectors.
    pub u: Vec<f64>,
    /// `r` singular values sorted descending (`s[0] >= s[1] >= ... >= 0`).
    pub s: Vec<f64>,
    /// `r x n` row-orthonormal transposed right singular vectors.
    pub vt: Vec<f64>,
}

/// One-Sided Hestenes-Jacobi Thin SVD (`A = U diag(S) V^T`) accurate to machine precision.
pub fn svd_jacobi_f64(m: usize, n: usize, a: &[f64]) -> AxiomResult<SvdOutcome> {
    let mn = checked_mat_len(m, n)?;
    if m == 0 || n == 0 || a.len() != mn {
        return Err(inv_arg("svd_jacobi_f64 dimension mismatch"));
    }
    ensure_finite(a, "svd_jacobi_f64")?;

    let scale = a.iter().map(|val| val.abs()).fold(0.0_f64, f64::max);
    let r = m.min(n);
    if scale == 0.0 {
        let mut u = vec![0.0; m * r];
        let mut vt = vec![0.0; r * n];
        for k in 0..r {
            u[k * r + k] = 1.0;
            vt[k * n + k] = 1.0;
        }
        return Ok(SvdOutcome {
            u,
            s: vec![0.0; r],
            vt,
        });
    }

    if m < n {
        let at = transpose_f64(m, n, a);
        let svd_t = svd_jacobi_f64(n, m, &at)?;
        // A^T = U_t S V_t^T => A = V_t S U_t^T
        let u = transpose_f64(m, m, &svd_t.vt);
        let vt = transpose_f64(n, m, &svd_t.u);
        return Ok(SvdOutcome {
            u,
            s: svd_t.s,
            vt,
        });
    }

    // Now m >= n, r = n. Orthogonalize columns of W = (A / scale) * V via Jacobi rotations.
    let mut w: Vec<f64> = a.iter().map(|&val| val / scale).collect();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _sweep in 0..50 {
        let mut converged = true;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut alpha = 0.0;
                let mut beta = 0.0;
                let mut gamma = 0.0;
                for row in 0..m {
                    let wp = w[row * n + p];
                    let wq = w[row * n + q];
                    alpha += wp * wp;
                    beta += wq * wq;
                    gamma += wp * wq;
                }
                if gamma.abs() <= 1e-15 * (alpha * beta).sqrt() {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + 1.0_f64.hypot(zeta))
                } else {
                    -1.0 / (-zeta + 1.0_f64.hypot(zeta))
                };
                let c = 1.0 / 1.0_f64.hypot(t);
                let s = t * c;

                for row in 0..m {
                    let wp = w[row * n + p];
                    let wq = w[row * n + q];
                    w[row * n + p] = c * wp - s * wq;
                    w[row * n + q] = s * wp + c * wq;
                }
                for row in 0..n {
                    let vp = v[row * n + p];
                    let vq = v[row * n + q];
                    v[row * n + p] = c * vp - s * vq;
                    v[row * n + q] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut sing = vec![0.0; n];
    for col in 0..n {
        let mut col_buf = vec![0.0; m];
        for row in 0..m {
            col_buf[row] = w[row * n + col];
        }
        sing[col] = norm2(&col_buf);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| sing[j].total_cmp(&sing[i]));

    let mut u = vec![0.0; m * n];
    let mut s_sorted = Vec::with_capacity(n);
    let mut vt = vec![0.0; n * n];
    let mut col_vec = vec![0.0; m];

    for (new_k, &old_k) in order.iter().enumerate() {
        let sk = sing[old_k];
        s_sorted.push(sk * scale);

        let mut filled = false;
        if sk > 1e-15 {
            for row in 0..m {
                col_vec[row] = w[row * n + old_k] / sk;
            }
            for _pass in 0..2 {
                for prev in 0..new_k {
                    let mut dot = 0.0;
                    for row in 0..m {
                        dot += u[row * n + prev] * col_vec[row];
                    }
                    for row in 0..m {
                        col_vec[row] -= dot * u[row * n + prev];
                    }
                }
            }
            let nrm = norm2(&col_vec);
            if nrm > 0.5 {
                for row in 0..m {
                    u[row * n + new_k] = col_vec[row] / nrm;
                }
                filled = true;
            }
        }

        if !filled {
            // Complete nullspace column via minimum-projection standard basis vector + two-pass MGS
            let mut best_row = 0usize;
            let mut min_proj_sq = f64::INFINITY;
            for row in 0..m {
                let mut proj_sq = 0.0;
                for prev in 0..new_k {
                    let u_rp = u[row * n + prev];
                    proj_sq += u_rp * u_rp;
                }
                if proj_sq < min_proj_sq {
                    min_proj_sq = proj_sq;
                    best_row = row;
                }
            }
            col_vec.fill(0.0);
            col_vec[best_row] = 1.0;
            for _pass in 0..2 {
                for prev in 0..new_k {
                    let mut dot = 0.0;
                    for row in 0..m {
                        dot += u[row * n + prev] * col_vec[row];
                    }
                    for row in 0..m {
                        col_vec[row] -= dot * u[row * n + prev];
                    }
                }
            }
            let nrm = norm2(&col_vec);
            for row in 0..m {
                u[row * n + new_k] = col_vec[row] / nrm;
            }
        }

        for col in 0..n {
            vt[new_k * n + col] = v[col * n + old_k];
        }
    }

    ensure_finite(&u, "svd_jacobi_f64 U")?;
    ensure_finite(&s_sorted, "svd_jacobi_f64 S")?;
    ensure_finite(&vt, "svd_jacobi_f64 Vt")?;
    Ok(SvdOutcome {
        u,
        s: s_sorted,
        vt,
    })
}

/// Moore-Penrose Pseudoinverse $A^+ = V \Sigma^+ U^T$ (`n x m`) using [`svd_jacobi_f64`].
pub fn pinv_svd_f64(m: usize, n: usize, a: &[f64], rcond: f64) -> AxiomResult<Vec<f64>> {
    let mn = checked_mat_len(m, n)?;
    if m == 0 || n == 0 || a.len() != mn {
        return Err(inv_arg("pinv_svd_f64 dimension mismatch"));
    }
    if !rcond.is_finite() || rcond < 0.0 {
        return Err(inv_arg("pinv_svd_f64 requires finite non-negative rcond"));
    }
    let svd = svd_jacobi_f64(m, n, a)?;
    let r = m.min(n);
    let s_max = svd.s.first().copied().unwrap_or(0.0);
    let thresh = (rcond * s_max).max(f64::EPSILON * s_max);
    let mut pinv = vec![0.0; mn];
    if s_max > 0.0 {
        for k in 0..r {
            if svd.s[k] > thresh {
                let inv_s = 1.0 / svd.s[k];
                for i in 0..n {
                    let vik = svd.vt[k * n + i];
                    for j in 0..m {
                        pinv[i * m + j] += vik * inv_s * svd.u[j * r + k];
                    }
                }
            }
        }
    }
    ensure_finite(&pinv, "pinv_svd_f64 output")?;
    Ok(pinv)
}

// ============================================================================
// 2. Iterative Krylov & Geometric Multigrid Solvers: CG, PCG, GMRES, V-Cycle
// ============================================================================

/// Convergence summary of an iterative Krylov linear solver.
#[derive(Debug, Clone)]
pub struct KrylovOutcome {
    pub x: Vec<f64>,
    pub iters: usize,
    pub residual_norm: f64,
}

fn ensure_csr_finite(a: &CsrMatrix, ctx: &str) -> AxiomResult<()> {
    if let Some((idx, _)) = a.values().iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(AxiomError::NonFiniteDetected {
            index: idx,
            detail: ctx.to_string(),
        });
    }
    Ok(())
}

fn csr_spmv_f64(a: &CsrMatrix, x: &[f64], y: &mut [f64]) {
    let rp = a.row_ptr();
    let ci = a.col_idx();
    let vals = a.values();
    for (r, slot) in y.iter_mut().enumerate().take(a.nrows()) {
        let mut acc = 0.0_f64;
        for k in rp[r]..rp[r + 1] {
            acc = (vals[k] as f64).mul_add(x[ci[k] as usize], acc);
        }
        *slot = acc;
    }
}

/// Hestenes-Stiefel Conjugate Gradient (CG) solver for SPD sparse `CsrMatrix`.
pub fn csr_conjugate_gradient_f64(
    a: &CsrMatrix,
    b: &[f64],
    tol: f64,
    max_iters: usize,
) -> AxiomResult<KrylovOutcome> {
    let n = a.nrows();
    if n == 0 || a.ncols() != n || b.len() != n {
        return Err(inv_arg("csr_conjugate_gradient_f64 dimension mismatch"));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(inv_arg(
            "csr_conjugate_gradient_f64 requires finite non-negative tol",
        ));
    }
    ensure_csr_finite(a, "csr_conjugate_gradient_f64 A")?;
    ensure_finite(b, "csr_conjugate_gradient_f64 b")?;

    let mut x = vec![0.0; n];
    let init_norm = norm2(b);
    if init_norm <= tol {
        return Ok(KrylovOutcome {
            x,
            iters: 0,
            residual_norm: init_norm,
        });
    }

    let b_scale = b.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let mut r: Vec<f64> = b.iter().map(|&bi| bi / b_scale).collect();
    let mut p = r.clone();
    let mut ap = vec![0.0; n];
    let mut rs_old = dot64(&r, &r);
    let mut iters = 0usize;

    for k in 0..max_iters {
        if !(rs_old > 0.0 && rs_old.is_finite()) {
            return Err(inv_arg(
                "CG/PCG breakdown: operator or preconditioner is not SPD",
            ));
        }
        csr_spmv_f64(a, &p, &mut ap);
        let p_ap = dot64(&p, &ap);
        if !(p_ap > 0.0 && p_ap.is_finite()) {
            return Err(inv_arg(
                "CG/PCG breakdown: operator or preconditioner is not SPD",
            ));
        }
        let alpha = rs_old / p_ap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rs_new = dot64(&r, &r);
        if !rs_new.is_finite() {
            return Err(AxiomError::NonFiniteDetected {
                index: 0,
                detail: "csr_conjugate_gradient_f64 residual overflow".to_string(),
            });
        }
        iters = k + 1;
        if norm2(&r) * b_scale <= tol {
            break;
        }
        let beta = rs_new / rs_old;
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
    }

    for xi in &mut x {
        *xi *= b_scale;
    }
    ensure_finite(&x, "csr_conjugate_gradient_f64 output")?;
    csr_spmv_f64(a, &x, &mut ap);
    let exact_r: Vec<f64> = b.iter().zip(ap.iter()).map(|(&bi, &axi)| bi - axi).collect();
    let res_norm = norm2(&exact_r);
    if !res_norm.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "csr_conjugate_gradient_f64 residual norm overflow".to_string(),
        });
    }

    Ok(KrylovOutcome {
        x,
        iters,
        residual_norm: res_norm,
    })
}

/// Jacobi Diagonal-Preconditioned Conjugate Gradient (PCG) for ill-conditioned SPD `CsrMatrix`.
pub fn csr_preconditioned_cg_f64(
    a: &CsrMatrix,
    b: &[f64],
    tol: f64,
    max_iters: usize,
) -> AxiomResult<KrylovOutcome> {
    let n = a.nrows();
    if n == 0 || a.ncols() != n || b.len() != n {
        return Err(inv_arg("csr_preconditioned_cg_f64 dimension mismatch"));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(inv_arg(
            "csr_preconditioned_cg_f64 requires finite non-negative tol",
        ));
    }
    ensure_csr_finite(a, "csr_preconditioned_cg_f64 A")?;
    ensure_finite(b, "csr_preconditioned_cg_f64 b")?;

    let rp = a.row_ptr();
    let ci = a.col_idx();
    let vals = a.values();
    let mut diag = vec![0.0_f64; n];
    for (r, d_slot) in diag.iter_mut().enumerate() {
        for k in rp[r]..rp[r + 1] {
            if ci[k] as usize == r {
                *d_slot += vals[k] as f64;
            }
        }
    }
    let diag_max = diag.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
    if !diag_max.is_finite() || diag_max <= 0.0 {
        return Err(inv_arg(
            "CG/PCG breakdown: operator or preconditioner is not SPD",
        ));
    }
    let mut inv_diag = vec![0.0_f64; n];
    for r in 0..n {
        if !diag[r].is_finite() || diag[r] <= 1e-15 * diag_max {
            return Err(inv_arg(
                "CG/PCG breakdown: operator or preconditioner is not SPD",
            ));
        }
        inv_diag[r] = 1.0 / diag[r];
    }

    let mut x = vec![0.0; n];
    let init_norm = norm2(b);
    if init_norm <= tol {
        return Ok(KrylovOutcome {
            x,
            iters: 0,
            residual_norm: init_norm,
        });
    }

    let b_scale = b.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let mut r: Vec<f64> = b.iter().map(|&bi| bi / b_scale).collect();
    let mut z: Vec<f64> = r
        .iter()
        .zip(inv_diag.iter())
        .map(|(&ri, &mi)| ri * mi)
        .collect();
    let mut p = z.clone();
    let mut ap = vec![0.0; n];
    let mut rz_old = dot64(&r, &z);
    let mut iters = 0usize;

    for k in 0..max_iters {
        if !(rz_old > 0.0 && rz_old.is_finite()) {
            return Err(inv_arg(
                "CG/PCG breakdown: operator or preconditioner is not SPD",
            ));
        }
        csr_spmv_f64(a, &p, &mut ap);
        let p_ap = dot64(&p, &ap);
        if !(p_ap > 0.0 && p_ap.is_finite()) {
            return Err(inv_arg(
                "CG/PCG breakdown: operator or preconditioner is not SPD",
            ));
        }
        let alpha = rz_old / p_ap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        iters = k + 1;
        if norm2(&r) * b_scale <= tol {
            break;
        }
        for i in 0..n {
            z[i] = r[i] * inv_diag[i];
        }
        let rz_new = dot64(&r, &z);
        if !(rz_new > 0.0 && rz_new.is_finite()) {
            return Err(inv_arg(
                "CG/PCG breakdown: operator or preconditioner is not SPD",
            ));
        }
        let beta = rz_new / rz_old;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz_old = rz_new;
    }

    for xi in &mut x {
        *xi *= b_scale;
    }
    ensure_finite(&x, "csr_preconditioned_cg_f64 output")?;
    csr_spmv_f64(a, &x, &mut ap);
    let exact_r: Vec<f64> = b.iter().zip(ap.iter()).map(|(&bi, &axi)| bi - axi).collect();
    let res_norm = norm2(&exact_r);
    if !res_norm.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "csr_preconditioned_cg_f64 residual norm overflow".to_string(),
        });
    }

    Ok(KrylovOutcome {
        x,
        iters,
        residual_norm: res_norm,
    })
}

/// Saad-Schultz Restarted GMRES(`restart_m`) using Arnoldi Modified Gram-Schmidt + Givens Rotations
/// for general non-symmetric sparse systems `A x = b`.
pub fn csr_gmres_f64(
    a: &CsrMatrix,
    b: &[f64],
    restart_m: usize,
    tol: f64,
    max_restarts: usize,
) -> AxiomResult<KrylovOutcome> {
    let n = a.nrows();
    if n == 0 || a.ncols() != n || b.len() != n {
        return Err(inv_arg("csr_gmres_f64 dimension mismatch"));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(inv_arg("csr_gmres_f64 requires finite non-negative tol"));
    }
    ensure_csr_finite(a, "csr_gmres_f64 A")?;
    ensure_finite(b, "csr_gmres_f64 b")?;

    let m = restart_m.clamp(1, n);
    let mut x = vec![0.0; n];
    let mut ax = vec![0.0; n];
    let mut total_iters = 0usize;
    let mut res_norm = norm2(b);
    if res_norm <= tol {
        return Ok(KrylovOutcome {
            x,
            iters: 0,
            residual_norm: res_norm,
        });
    }

    let a_scale = a
        .values()
        .iter()
        .map(|v| v.abs() as f64)
        .fold(0.0_f64, f64::max);
    let h_tol = 1e-15 * a_scale;

    for _cycle in 0..max_restarts.max(1) {
        csr_spmv_f64(a, &x, &mut ax);
        let r0: Vec<f64> = b.iter().zip(ax.iter()).map(|(&bi, &axi)| bi - axi).collect();
        let beta = norm2(&r0);
        if !beta.is_finite() {
            return Err(AxiomError::NonFiniteDetected {
                index: 0,
                detail: "csr_gmres_f64 residual overflow".to_string(),
            });
        }
        res_norm = beta;
        if beta <= tol {
            break;
        }

        let mut v_basis: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
        v_basis.push(r0.iter().map(|&ri| ri / beta).collect());
        let mut h = vec![0.0; (m + 1) * m];
        let mut cs = vec![0.0; m];
        let mut sn = vec![0.0; m];
        let mut g = vec![0.0; m + 1];
        g[0] = beta;

        let mut k_eff = 0usize;
        for j in 0..m {
            let mut w = vec![0.0; n];
            csr_spmv_f64(a, &v_basis[j], &mut w);
            for i in 0..=j {
                let hij = dot64(&w, &v_basis[i]);
                h[i * m + j] = hij;
                for idx in 0..n {
                    w[idx] -= hij * v_basis[i][idx];
                }
            }
            let h_next = norm2(&w);
            if !h_next.is_finite() {
                return Err(AxiomError::NonFiniteDetected {
                    index: j,
                    detail: "csr_gmres_f64 Arnoldi overflow".to_string(),
                });
            }
            if h_next > h_tol {
                h[(j + 1) * m + j] = h_next;
                v_basis.push(w.iter().map(|&wi| wi / h_next).collect());
            } else {
                h[(j + 1) * m + j] = 0.0;
                v_basis.push(vec![0.0; n]);
            }

            // Apply previous Givens rotations to column j of H
            for i in 0..j {
                let tmp = cs[i] * h[i * m + j] + sn[i] * h[(i + 1) * m + j];
                h[(i + 1) * m + j] = -sn[i] * h[i * m + j] + cs[i] * h[(i + 1) * m + j];
                h[i * m + j] = tmp;
            }

            // Compute j-th Givens rotation eliminating H[j+1, j]
            let a_val = h[j * m + j];
            let b_val = h[(j + 1) * m + j];
            if b_val == 0.0 {
                if !a_val.is_finite() || a_val.abs() <= h_tol {
                    break;
                }
                cs[j] = 1.0;
                sn[j] = 0.0;
            } else {
                let denom = a_val.hypot(b_val);
                if !denom.is_finite() || denom <= 0.0 {
                    break;
                }
                cs[j] = a_val / denom;
                sn[j] = b_val / denom;
            }
            h[j * m + j] = cs[j] * a_val + sn[j] * b_val;
            h[(j + 1) * m + j] = 0.0;

            let g_next = -sn[j] * g[j];
            g[j] *= cs[j];
            g[j + 1] = g_next;

            total_iters += 1;
            k_eff = j + 1;
            if g[j + 1].abs() <= tol {
                break;
            }
        }

        // Back-substitute upper-triangular H[0..k_eff, 0..k_eff] * y = g[0..k_eff]
        let mut y = vec![0.0; k_eff];
        for i in (0..k_eff).rev() {
            let mut s = g[i];
            for col in (i + 1)..k_eff {
                s -= h[i * m + col] * y[col];
            }
            let diag = h[i * m + i];
            if diag.abs() > h_tol {
                y[i] = s / diag;
            }
        }
        for col in 0..k_eff {
            for idx in 0..n {
                x[idx] += v_basis[col][idx] * y[col];
            }
        }
        ensure_finite(&x, "csr_gmres_f64 output")?;

        // Recompute exact residual ||b - A x||_2
        csr_spmv_f64(a, &x, &mut ax);
        let exact_r: Vec<f64> = b.iter().zip(ax.iter()).map(|(&bi, &axi)| bi - axi).collect();
        res_norm = norm2(&exact_r);
        if !res_norm.is_finite() {
            return Err(AxiomError::NonFiniteDetected {
                index: 0,
                detail: "csr_gmres_f64 residual norm overflow".to_string(),
            });
        }
        if res_norm <= tol || k_eff == 0 {
            break;
        }
    }

    ensure_finite(&x, "csr_gmres_f64 output")?;
    Ok(KrylovOutcome {
        x,
        iters: total_iters,
        residual_norm: res_norm,
    })
}

/// Geometric V-Cycle Multigrid solver for 1D Dirichlet Poisson `-u''(x) = rhs(x)`
/// on `n = 2^k - 1` interior grid points with spacing `h`. Returns `(u, residual_l2)`.
pub fn multigrid_vcycle_poisson_1d(
    rhs: &[f64],
    h: f64,
    n_cycles: usize,
) -> AxiomResult<(Vec<f64>, f64)> {
    let n = rhs.len();
    let Some(np1) = n.checked_add(1) else {
        return Err(inv_arg("multigrid_vcycle_poisson_1d dimension overflow"));
    };
    if n == 0
        || !np1.is_power_of_two()
        || !h.is_finite()
        || h <= 0.0
        || (h * h) <= f64::MIN_POSITIVE
        || !((np1 as f64 * h).powi(2).is_finite())
    {
        return Err(inv_arg(
            "multigrid_vcycle_poisson_1d requires len = 2^k - 1 and valid finite h",
        ));
    }
    ensure_finite(rhs, "multigrid_vcycle_poisson_1d")?;

    fn weighted_jacobi(u: &mut [f64], f: &[f64], h2: f64, sweeps: usize) {
        let n = u.len();
        let omega = 2.0 / 3.0;
        let mut next = u.to_vec();
        for _ in 0..sweeps {
            for i in 0..n {
                let left = if i > 0 { u[i - 1] } else { 0.0 };
                let right = if i + 1 < n { u[i + 1] } else { 0.0 };
                let u_jac = 0.5 * (left + right + h2 * f[i]);
                next[i] = (1.0 - omega) * u[i] + omega * u_jac;
            }
            u.copy_from_slice(&next);
        }
    }

    fn residual_1d(u: &[f64], f: &[f64], h2: f64) -> Vec<f64> {
        let n = u.len();
        let inv_h2 = 1.0 / h2;
        let mut r = vec![0.0; n];
        for i in 0..n {
            let left = if i > 0 { u[i - 1] } else { 0.0 };
            let right = if i + 1 < n { u[i + 1] } else { 0.0 };
            let au = (2.0 * u[i] - left - right) * inv_h2;
            r[i] = f[i] - au;
        }
        r
    }

    fn vcycle(u: &mut [f64], f: &[f64], h: f64) {
        let n = u.len();
        let h2 = h * h;
        if n == 1 {
            u[0] = 0.5 * h2 * f[0];
            return;
        }
        weighted_jacobi(u, f, h2, 3);
        let r = residual_1d(u, f, h2);

        // Full-weighting restriction to n_c = (n - 1) / 2
        let n_c = (n - 1) / 2;
        let mut r_c = vec![0.0; n_c];
        for (ic, rc_slot) in r_c.iter_mut().enumerate() {
            let ifine = 2 * ic + 1;
            *rc_slot = 0.25 * (r[ifine - 1] + 2.0 * r[ifine] + r[ifine + 1]);
        }

        let mut e_c = vec![0.0; n_c];
        vcycle(&mut e_c, &r_c, 2.0 * h);

        // Linear prolongation and coarse-grid correction
        for (ic, &ec_val) in e_c.iter().enumerate() {
            let ifine = 2 * ic + 1;
            u[ifine] += ec_val;
            u[ifine - 1] += 0.5 * ec_val;
            u[ifine + 1] += 0.5 * ec_val;
        }
        weighted_jacobi(u, f, h2, 3);
    }

    let mut u = vec![0.0; n];
    for _ in 0..n_cycles.max(1) {
        vcycle(&mut u, rhs, h);
    }
    ensure_finite(&u, "multigrid_vcycle_poisson_1d u")?;
    let res = residual_1d(&u, rhs, h * h);
    ensure_finite(&res, "multigrid_vcycle_poisson_1d residual")?;
    let res_norm = norm2(&res);
    if !res_norm.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "multigrid_vcycle_poisson_1d residual norm overflow".to_string(),
        });
    }
    Ok((u, res_norm))
}

// ============================================================================
// 3. L-BFGS, Levenberg-Marquardt, FISTA/ADMM LASSO, Simplex LP, & Discrete LQR
// ============================================================================

/// Result of [`lbfgs_minimize`].
#[derive(Debug, Clone)]
pub struct LbfgsOutcome {
    pub x: Vec<f64>,
    pub f_val: f64,
    pub grad_norm: f64,
    pub iters: usize,
}

/// Nocedal Two-Loop L-BFGS Quasi-Newton Minimizer with Armijo Backtracking Line Search.
pub fn lbfgs_minimize<F>(
    x0: &[f64],
    history_m: usize,
    max_iters: usize,
    tol: f64,
    mut eval_fg: F,
) -> AxiomResult<LbfgsOutcome>
where
    F: FnMut(&[f64]) -> (f64, Vec<f64>),
{
    let n = x0.len();
    if n == 0 {
        return Err(inv_arg("lbfgs_minimize requires non-empty x0"));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(inv_arg("lbfgs_minimize requires finite non-negative tol"));
    }
    ensure_finite(x0, "lbfgs_minimize x0")?;

    let m = history_m.max(2);
    let mut x = x0.to_vec();
    let (mut fx, mut g) = eval_fg(&x);
    if g.len() != n {
        return Err(inv_arg("lbfgs_minimize gradient length mismatch"));
    }
    if !fx.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "lbfgs_minimize non-finite initial objective".to_string(),
        });
    }
    ensure_finite(&g, "lbfgs_minimize initial gradient")?;

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(m);
    let mut iters = 0usize;

    for k in 0..max_iters {
        let g_norm = norm2(&g);
        if !g_norm.is_finite() {
            return Err(AxiomError::NonFiniteDetected {
                index: 0,
                detail: "lbfgs_minimize gradient norm overflow".to_string(),
            });
        }
        if g_norm <= tol {
            break;
        }
        iters = k + 1;

        // Two-loop recursion computing search direction d = -H_k * g
        let mut q = g.clone();
        let h_len = s_hist.len();
        let mut alphas = vec![0.0; h_len];
        for i in (0..h_len).rev() {
            alphas[i] = rho_hist[i] * dot64(&s_hist[i], &q);
            for j in 0..n {
                q[j] -= alphas[i] * y_hist[i][j];
            }
        }
        let gamma = if let (Some(s_last), Some(y_last)) = (s_hist.last(), y_hist.last()) {
            let yy = dot64(y_last, y_last);
            if yy > 1e-30 && yy.is_finite() {
                let g_cand = dot64(s_last, y_last) / yy;
                if g_cand.is_finite() && g_cand > 0.0 {
                    g_cand
                } else {
                    1.0
                }
            } else {
                1.0
            }
        } else {
            1.0 / g_norm.max(1.0)
        };
        let mut r: Vec<f64> = q.iter().map(|&qi| qi * gamma).collect();
        for i in 0..h_len {
            let beta = rho_hist[i] * dot64(&y_hist[i], &r);
            for j in 0..n {
                r[j] += s_hist[i][j] * (alphas[i] - beta);
            }
        }
        let mut dir: Vec<f64> = r.iter().map(|&ri| -ri).collect();
        let mut dg = dot64(&dir, &g);
        if !dir.iter().all(|v| v.is_finite()) || !dg.is_finite() || dg >= -1e-16 {
            for j in 0..n {
                dir[j] = -g[j];
            }
            dg = -dot64(&g, &g);
        }

        // Armijo backtracking line search
        let mut step = 1.0_f64;
        let mut x_next = vec![0.0; n];
        let mut f_next = fx;
        let mut g_next = g.clone();
        let mut accepted = false;
        for _ls in 0..32 {
            for j in 0..n {
                x_next[j] = x[j] + step * dir[j];
            }
            if !x_next.iter().all(|v| v.is_finite()) {
                step *= 0.5;
                continue;
            }
            let (fn_try, gn_try) = eval_fg(&x_next);
            if gn_try.len() != n {
                return Err(inv_arg("lbfgs_minimize gradient length mismatch"));
            }
            if fn_try.is_finite()
                && gn_try.iter().all(|v| v.is_finite())
                && fn_try <= fx + 1e-4 * step * dg
            {
                f_next = fn_try;
                g_next = gn_try;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }

        let s_vec: Vec<f64> = x_next.iter().zip(x.iter()).map(|(&a, &b)| a - b).collect();
        let y_vec: Vec<f64> = g_next.iter().zip(g.iter()).map(|(&a, &b)| a - b).collect();
        let sy = dot64(&s_vec, &y_vec);
        if sy.is_finite() && sy > 1e-14 * norm2(&s_vec) * norm2(&y_vec) {
            let rho = 1.0 / sy;
            if rho.is_finite() {
                if s_hist.len() == m {
                    s_hist.remove(0);
                    y_hist.remove(0);
                    rho_hist.remove(0);
                }
                s_hist.push(s_vec);
                y_hist.push(y_vec);
                rho_hist.push(rho);
            }
        }
        x = x_next;
        fx = f_next;
        g = g_next;
    }

    ensure_finite(&x, "lbfgs_minimize output x")?;
    ensure_finite(&g, "lbfgs_minimize output gradient")?;
    let final_gnorm = norm2(&g);
    if !final_gnorm.is_finite() || !fx.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "lbfgs_minimize output overflow".to_string(),
        });
    }
    Ok(LbfgsOutcome {
        grad_norm: final_gnorm,
        x,
        f_val: fx,
        iters,
    })
}

/// Result of [`levenberg_marquardt`].
#[derive(Debug, Clone)]
pub struct LmOutcome {
    pub params: Vec<f64>,
    pub cost: f64,
    pub iters: usize,
}

/// Levenberg-Marquardt damped Gauss-Newton solver minimizing $\frac{1}{2} \|r(p)\|_2^2$.
/// `eval_rj(p)` returns `(residuals [m], row_major_jacobian [m * n])`.
pub fn levenberg_marquardt<R>(
    p0: &[f64],
    max_iters: usize,
    tol: f64,
    mut eval_rj: R,
) -> AxiomResult<LmOutcome>
where
    R: FnMut(&[f64]) -> (Vec<f64>, Vec<f64>),
{
    let n = p0.len();
    if n == 0 {
        return Err(inv_arg("levenberg_marquardt requires non-empty p0"));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(inv_arg(
            "levenberg_marquardt requires finite non-negative tol",
        ));
    }
    ensure_finite(p0, "levenberg_marquardt p0")?;

    let mut p = p0.to_vec();
    let (mut res, mut jac) = eval_rj(&p);
    let m = res.len();
    let mn = checked_mat_len(m, n)?;
    let _nn = checked_mat_len(n, n)?;
    if m == 0 || jac.len() != mn {
        return Err(inv_arg("levenberg_marquardt residual/jacobian shape mismatch"));
    }
    ensure_finite(&res, "levenberg_marquardt initial residuals")?;
    ensure_finite(&jac, "levenberg_marquardt initial jacobian")?;
    let mut cost = 0.5 * dot64(&res, &res);
    if !cost.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "levenberg_marquardt initial cost overflow".to_string(),
        });
    }
    let mut lambda = 1e-3_f64;
    let mut iters = 0usize;

    for k in 0..max_iters {
        // grad = J^T r, H = J^T J
        let jt = transpose_f64(m, n, &jac);
        let jtj = matmul_f64(n, m, n, &jt, &jac);
        ensure_finite(&jtj, "levenberg_marquardt J^T J")?;
        let mut neg_g = vec![0.0; n];
        for i in 0..n {
            let mut s = 0.0;
            for r_idx in 0..m {
                s += jt[i * m + r_idx] * res[r_idx];
            }
            neg_g[i] = -s;
        }
        ensure_finite(&neg_g, "levenberg_marquardt gradient")?;
        let g_norm = norm2(&neg_g);
        if !g_norm.is_finite() {
            return Err(AxiomError::NonFiniteDetected {
                index: 0,
                detail: "levenberg_marquardt gradient norm overflow".to_string(),
            });
        }
        if g_norm <= tol {
            break;
        }
        iters = k + 1;

        let mut step_accepted = false;
        for _ in 0..15 {
            let mut damped = jtj.clone();
            for i in 0..n {
                damped[i * n + i] += lambda * (1.0 + jtj[i * n + i]);
            }
            if let Ok((delta, _)) = lu_solve_f64(n, &damped, &neg_g) {
                if norm2(&delta) <= tol * (norm2(&p) + tol) {
                    step_accepted = true;
                    break;
                }
                let p_try: Vec<f64> = p.iter().zip(delta.iter()).map(|(&a, &d)| a + d).collect();
                if p_try.iter().all(|v| v.is_finite()) {
                    let (r_try, j_try) = eval_rj(&p_try);
                    if r_try.len() != m || j_try.len() != mn {
                        return Err(inv_arg(
                            "levenberg_marquardt trial residual/jacobian shape mismatch",
                        ));
                    }
                    if r_try.iter().all(|v| v.is_finite()) && j_try.iter().all(|v| v.is_finite()) {
                        let c_try = 0.5 * dot64(&r_try, &r_try);
                        if c_try.is_finite() && c_try < cost {
                            p = p_try;
                            res = r_try;
                            jac = j_try;
                            cost = c_try;
                            lambda = (lambda * 0.3).max(1e-12);
                            step_accepted = true;
                            break;
                        }
                    }
                }
            }
            lambda = (lambda * 4.0).min(1e12);
        }
        if !step_accepted {
            break;
        }
    }

    ensure_finite(&p, "levenberg_marquardt output params")?;
    Ok(LmOutcome {
        params: p,
        cost,
        iters,
    })
}

#[inline]
fn soft_threshold(v: f64, thresh: f64) -> f64 {
    if v.is_nan() {
        f64::NAN
    } else if v > thresh {
        v - thresh
    } else if v < -thresh {
        v + thresh
    } else {
        0.0
    }
}

/// Beck-Teboulle FISTA ($O(1/k^2)$ Accelerated Proximal Gradient) solving
/// $\min_x \frac{1}{2}\|A x - b\|_2^2 + \lambda \|x\|_1$.
pub fn fista_lasso(
    m: usize,
    n: usize,
    a: &[f64],
    b: &[f64],
    lambda: f64,
    max_iters: usize,
) -> AxiomResult<Vec<f64>> {
    let mn = checked_mat_len(m, n)?;
    if m == 0 || n == 0 || a.len() != mn || b.len() != m || !lambda.is_finite() || lambda < 0.0 {
        return Err(inv_arg("fista_lasso invalid dimensions or lambda"));
    }
    ensure_finite(a, "fista_lasso A")?;
    ensure_finite(b, "fista_lasso b")?;

    let max_a = a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if max_a == 0.0 {
        return Ok(vec![0.0; n]);
    }

    let at = transpose_f64(m, n, a);
    // Estimate Lipschitz constant L = ||A^T A||_2 on normalized A / max_a with broken-symmetry Philox vector
    let a_scaled: Vec<f64> = a.iter().map(|&val| val / max_a).collect();
    let at_scaled = transpose_f64(m, n, &a_scaled);
    let mut rng = Philox4x32::new(0xF157_A001, 1);
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        for word in rng.next_u32x4() {
            if v.len() < n {
                let u = ((word as f64) + 0.5) / ((u32::MAX as f64) + 1.0);
                v.push(2.0 * u - 1.0);
            }
        }
    }
    let v_nrm = norm2(&v);
    for vi in &mut v {
        *vi /= v_nrm;
    }
    if norm2(&matmul_f64(m, n, 1, &a_scaled, &v)) < 1e-12 {
        // Fallback to row of a_scaled containing max_a (guaranteed non-orthogonal to rowspace(A))
        let (max_idx, _) = a
            .iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| x.abs().total_cmp(&y.abs()))
            .unwrap();
        let row_idx = max_idx / n;
        for j in 0..n {
            v[j] = a_scaled[row_idx * n + j];
        }
        let rn = norm2(&v);
        for vi in &mut v {
            *vi /= rn;
        }
    }

    let mut lip_scaled = 1.0_f64;
    for _ in 0..30 {
        let av = matmul_f64(m, n, 1, &a_scaled, &v);
        let atav = matmul_f64(n, m, 1, &at_scaled, &av);
        let nrm = norm2(&atav);
        if nrm <= 0.0 {
            break;
        }
        lip_scaled = nrm;
        for i in 0..n {
            v[i] = atav[i] / nrm;
        }
    }
    let mut lip = (lip_scaled * max_a * max_a * 1.05).max(f64::MIN_POSITIVE);
    if !lip.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "fista_lasso Lipschitz constant overflow".to_string(),
        });
    }

    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut t = 1.0_f64;

    for _ in 0..max_iters {
        let ay = matmul_f64(m, n, 1, a, &y);
        let res: Vec<f64> = ay.iter().zip(b.iter()).map(|(&u, &bi)| u - bi).collect();
        let f_y = 0.5 * dot64(&res, &res);
        if !f_y.is_finite() {
            return Err(AxiomError::NonFiniteDetected {
                index: 0,
                detail: "fista_lasso smooth objective overflow".to_string(),
            });
        }
        let grad = matmul_f64(n, m, 1, &at, &res);
        ensure_finite(&grad, "fista_lasso gradient")?;

        // Beck-Teboulle quadratic upper-bound backtracking
        let mut x_next = vec![0.0; n];
        let mut bt_ok = false;
        for _bt in 0..64 {
            let step = 1.0 / lip;
            for j in 0..n {
                x_next[j] = soft_threshold(y[j] - step * grad[j], step * lambda);
            }
            if x_next.iter().all(|v| v.is_finite()) {
                let ax_next = matmul_f64(m, n, 1, a, &x_next);
                let res_next: Vec<f64> =
                    ax_next.iter().zip(b.iter()).map(|(&u, &bi)| u - bi).collect();
                let f_x = 0.5 * dot64(&res_next, &res_next);
                let mut diff_grad = 0.0;
                let mut diff_norm2 = 0.0;
                for j in 0..n {
                    let d = x_next[j] - y[j];
                    diff_grad += grad[j] * d;
                    diff_norm2 += d * d;
                }
                let q_bound = f_y + diff_grad + 0.5 * lip * diff_norm2;
                let tol_bt = 64.0 * f64::EPSILON * f_y.abs().max(f_x.abs());
                if f_x.is_finite() && q_bound.is_finite() && f_x <= q_bound + tol_bt {
                    bt_ok = true;
                    break;
                }
            }
            lip *= 2.0;
            if !lip.is_finite() {
                return Err(AxiomError::NonFiniteDetected {
                    index: 0,
                    detail: "fista_lasso backtracking Lipschitz overflow".to_string(),
                });
            }
        }
        if !bt_ok {
            ensure_finite(&x_next, "fista_lasso backtracking")?;
        }

        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
        let mom = (t - 1.0) / t_next;
        for j in 0..n {
            y[j] = x_next[j] + mom * (x_next[j] - x[j]);
        }
        x = x_next;
        t = t_next;
    }
    ensure_finite(&x, "fista_lasso output")?;
    Ok(x)
}

/// Alternating Direction Method of Multipliers (ADMM) solving LASSO
/// $\min_{x, z} \frac{1}{2}\|A x - b\|_2^2 + \lambda \|z\|_1$ subject to $x - z = 0$.
pub fn admm_lasso(
    m: usize,
    n: usize,
    a: &[f64],
    b: &[f64],
    lambda: f64,
    rho: f64,
    max_iters: usize,
) -> AxiomResult<Vec<f64>> {
    let mn = checked_mat_len(m, n)?;
    let _nn = checked_mat_len(n, n)?;
    if m == 0
        || n == 0
        || a.len() != mn
        || b.len() != m
        || !lambda.is_finite()
        || lambda < 0.0
        || !rho.is_finite()
        || rho <= 0.0
    {
        return Err(inv_arg("admm_lasso invalid inputs"));
    }
    ensure_finite(a, "admm_lasso A")?;
    ensure_finite(b, "admm_lasso b")?;

    let at = transpose_f64(m, n, a);
    let mut ata_rho = matmul_f64(n, m, n, &at, a);
    for i in 0..n {
        ata_rho[i * n + i] += rho;
    }
    let chol = cholesky_decompose_f64(n, &ata_rho)?;
    let atb = matmul_f64(n, m, 1, &at, b);
    ensure_finite(&atb, "admm_lasso A^T b")?;

    let mut z = vec![0.0; n];
    let mut u = vec![0.0; n];
    let mut x;
    for _ in 0..max_iters {
        let rhs: Vec<f64> = (0..n).map(|j| atb[j] + rho * (z[j] - u[j])).collect();
        x = cholesky_solve_with_factor(n, &chol, &rhs)?;
        for j in 0..n {
            z[j] = soft_threshold(x[j] + u[j], lambda / rho);
            u[j] += x[j] - z[j];
        }
    }
    ensure_finite(&z, "admm_lasso output")?;
    Ok(z)
}

/// Output of [`simplex_lp_maximize`].
#[derive(Debug, Clone)]
pub struct LpOutcome {
    pub objective: f64,
    pub x: Vec<f64>,
    pub pivots: usize,
}

/// Dantzig Tableau Simplex with Bland's Anti-Cycling Rule solving Standard-Form LP:
/// $\max c^T x$ subject to $A x \le b,\ x \ge 0$ (`b >= 0`).
pub fn simplex_lp_maximize(
    m: usize,
    n: usize,
    a: &[f64],
    b: &[f64],
    c: &[f64],
) -> AxiomResult<LpOutcome> {
    let mn = checked_mat_len(m, n)?;
    if m == 0 || n == 0 || a.len() != mn || b.len() != m || c.len() != n {
        return Err(inv_arg("simplex_lp_maximize dimension mismatch"));
    }
    let cols = n
        .checked_add(m)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| inv_arg("simplex_lp_maximize tableau dimension overflow"))?;
    let rows = m
        .checked_add(1)
        .ok_or_else(|| inv_arg("simplex_lp_maximize tableau dimension overflow"))?;
    let tab_len = checked_mat_len(rows, cols)?;

    ensure_finite(a, "simplex_lp_maximize A")?;
    ensure_finite(b, "simplex_lp_maximize b")?;
    ensure_finite(c, "simplex_lp_maximize c")?;

    let max_abs_a = a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let max_abs_b = b.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let max_abs_c = c.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if b.iter().any(|&bi| bi < -1e-12 * max_abs_b.min(1.0)) {
        return Err(inv_arg("simplex_lp_maximize requires b >= 0"));
    }

    let c_tol = 1e-12 * max_abs_c.max(1e-300);
    let a_tol = 1e-12 * max_abs_a.max(1e-300);
    let b_scale = max_abs_b.max(1e-300);

    let mut tab = vec![0.0; tab_len];
    let mut basis: Vec<usize> = (n..(n + m)).collect();

    for i in 0..m {
        for j in 0..n {
            tab[i * cols + j] = a[i * n + j];
        }
        tab[i * cols + (n + i)] = 1.0;
        tab[i * cols + (cols - 1)] = b[i].max(0.0);
    }
    for j in 0..n {
        tab[m * cols + j] = -c[j];
    }

    let mut pivots = 0usize;
    let max_pivots = 20usize
        .saturating_mul(m.saturating_add(n))
        .saturating_add(4096);
    loop {
        // Bland's rule: first column with negative reduced cost
        let mut enter = None;
        for j in 0..(n + m) {
            if tab[m * cols + j] < -c_tol {
                enter = Some(j);
                break;
            }
        }
        let Some(p_col) = enter else {
            break;
        };
        if pivots >= max_pivots {
            return Err(inv_arg("simplex_lp_maximize pivot limit exceeded"));
        }

        let mut leave: Option<usize> = None;
        let mut best_ratio = f64::INFINITY;
        for i in 0..m {
            let a_ij = tab[i * cols + p_col];
            if a_ij > a_tol {
                let ratio = tab[i * cols + (cols - 1)] / a_ij;
                if !ratio.is_finite() {
                    return Err(AxiomError::NonFiniteDetected {
                        index: i,
                        detail: "simplex_lp_maximize ratio overflow".to_string(),
                    });
                }
                if !best_ratio.is_finite() {
                    best_ratio = ratio;
                    leave = Some(i);
                } else {
                    let tie_tol = 1e-12 * best_ratio.abs().max(ratio.abs());
                    if ratio < best_ratio - tie_tol {
                        best_ratio = ratio;
                        leave = Some(i);
                    } else if (ratio - best_ratio).abs() <= tie_tol
                        && leave.is_some_and(|prev| basis[i] < basis[prev])
                    {
                        best_ratio = best_ratio.min(ratio);
                        leave = Some(i);
                    }
                }
            }
        }
        let Some(p_row) = leave else {
            return Err(inv_arg("simplex_lp_maximize unbounded linear program"));
        };

        let piv = tab[p_row * cols + p_col];
        for col in 0..cols {
            tab[p_row * cols + col] /= piv;
        }
        tab[p_row * cols + p_col] = 1.0;
        let p_rhs = tab[p_row * cols + (cols - 1)];
        if p_rhs < 0.0 && p_rhs >= -1e-12 * b_scale {
            tab[p_row * cols + (cols - 1)] = 0.0;
        }

        for row in 0..=m {
            if row != p_row {
                let factor = tab[row * cols + p_col];
                if factor != 0.0 {
                    for col in 0..cols {
                        tab[row * cols + col] -= factor * tab[p_row * cols + col];
                    }
                    tab[row * cols + p_col] = 0.0;
                }
                if row < m {
                    let rhs_idx = row * cols + (cols - 1);
                    if tab[rhs_idx] < 0.0 && tab[rhs_idx] >= -1e-12 * b_scale {
                        tab[rhs_idx] = 0.0;
                    }
                }
            }
        }
        ensure_finite(&tab, "simplex_lp_maximize tableau")?;
        basis[p_row] = p_col;
        pivots += 1;
    }

    let mut x = vec![0.0; n];
    for i in 0..m {
        if basis[i] < n {
            x[basis[i]] = tab[i * cols + (cols - 1)].max(0.0);
        }
    }
    ensure_finite(&x, "simplex_lp_maximize x")?;
    let objective = tab[m * cols + (cols - 1)];
    if !objective.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: tab_len - 1,
            detail: "simplex_lp_maximize objective overflow".to_string(),
        });
    }
    Ok(LpOutcome {
        objective,
        x,
        pivots,
    })
}

/// Output of [`dlqr_gain_and_riccati`].
#[derive(Debug, Clone)]
pub struct LqrOutcome {
    /// Optimal state-feedback gain `K` (`n_ctrl x n_state`, where $u_t = -K x_t$).
    pub k_gain: Vec<f64>,
    /// Steady-state Discrete Algebraic Riccati Matrix `P` (`n_state x n_state`).
    pub p_riccati: Vec<f64>,
    pub iters: usize,
}

/// Discrete-Time Linear-Quadratic Regulator (DLQR) & Algebraic Riccati Equation (DARE) solver.
pub fn dlqr_gain_and_riccati(
    n_state: usize,
    n_ctrl: usize,
    a: &[f64],
    b: &[f64],
    q: &[f64],
    r: &[f64],
    max_iters: usize,
) -> AxiomResult<LqrOutcome> {
    let ss = checked_mat_len(n_state, n_state)?;
    let sc = checked_mat_len(n_state, n_ctrl)?;
    let cc = checked_mat_len(n_ctrl, n_ctrl)?;
    if n_state == 0
        || n_ctrl == 0
        || a.len() != ss
        || b.len() != sc
        || q.len() != ss
        || r.len() != cc
    {
        return Err(inv_arg("dlqr_gain_and_riccati dimension mismatch"));
    }
    ensure_finite(a, "dlqr A")?;
    ensure_finite(b, "dlqr B")?;
    ensure_finite(q, "dlqr Q")?;
    ensure_finite(r, "dlqr R")?;

    // Validate R is symmetric positive-definite and Q is symmetric positive-semidefinite
    cholesky_decompose_f64(n_ctrl, r)?;
    let q_max = q.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let q_eig = jacobi_symmetric_eigen_f64(n_state, q, 60)?;
    if !q_eig.eigenvalues.iter().all(|&ev| ev >= -1e-10 * q_max) {
        return Err(inv_arg("dlqr_gain_and_riccati requires symmetric PSD Q"));
    }

    let at = transpose_f64(n_state, n_state, a);
    let bt = transpose_f64(n_state, n_ctrl, b);
    let mut p = q.to_vec();
    let mut k_gain = vec![0.0; sc];
    let mut iters = 0usize;
    let mut converged = false;

    for iter in 0..max_iters {
        let pa = matmul_f64(n_state, n_state, n_state, &p, a);
        let at_pa = matmul_f64(n_state, n_state, n_state, &at, &pa);
        let pb = matmul_f64(n_state, n_state, n_ctrl, &p, b);
        let bt_pb = matmul_f64(n_ctrl, n_state, n_ctrl, &bt, &pb);
        let mut s_mat = r.to_vec();
        for idx in 0..cc {
            s_mat[idx] += bt_pb[idx];
        }
        let bt_pa = matmul_f64(n_ctrl, n_state, n_state, &bt, &pa);

        // Solve S * K = B^T P A column-by-column using Cholesky on SPD S = R + B^T P B
        let chol_s = cholesky_decompose_f64(n_ctrl, &s_mat)?;
        for col in 0..n_state {
            let mut rhs_col = vec![0.0; n_ctrl];
            for row in 0..n_ctrl {
                rhs_col[row] = bt_pa[row * n_state + col];
            }
            let k_col = cholesky_solve_with_factor(n_ctrl, &chol_s, &rhs_col)?;
            for row in 0..n_ctrl {
                k_gain[row * n_state + col] = k_col[row];
            }
        }
        ensure_finite(&k_gain, "dlqr K_gain")?;

        // P_next = Q + A^T P A - (A^T P B) K
        let at_pb = transpose_f64(n_ctrl, n_state, &bt_pa);
        let corr = matmul_f64(n_state, n_ctrl, n_state, &at_pb, &k_gain);
        let mut p_next = vec![0.0; ss];
        for i in 0..n_state {
            for j in 0..n_state {
                let idx = i * n_state + j;
                p_next[idx] = q[idx] + at_pa[idx] - corr[idx];
            }
        }
        // Enforce exact symmetry of Riccati iterate
        for i in 0..n_state {
            for j in (i + 1)..n_state {
                let sym = 0.5 * (p_next[i * n_state + j] + p_next[j * n_state + i]);
                p_next[i * n_state + j] = sym;
                p_next[j * n_state + i] = sym;
            }
        }
        ensure_finite(&p_next, "dlqr P_next")?;

        let mut max_diff = 0.0_f64;
        let mut p_norm = 0.0_f64;
        for idx in 0..ss {
            let d = (p_next[idx] - p[idx]).abs();
            if !d.is_finite() {
                return Err(AxiomError::NonFiniteDetected {
                    index: idx,
                    detail: "dlqr Riccati difference overflow".to_string(),
                });
            }
            max_diff = max_diff.max(d);
            p_norm = p_norm.max(p_next[idx].abs());
        }
        p = p_next;
        iters = iter + 1;
        if max_diff <= 1e-11 * (1.0 + p_norm) {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(inv_arg("dlqr_gain_and_riccati failed to converge"));
    }

    Ok(LqrOutcome {
        k_gain,
        p_riccati: p,
        iters,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::CooMatrix;

    #[test]
    fn lu_cholesky_qr_eigen_and_svd_reconstruct_to_machine_precision() {
        let a = vec![
            4.0, 1.0, -1.0, //
            1.0, 5.0, 2.0, //
            -1.0, 2.0, 6.0,
        ];
        let b = vec![3.0, 17.0, 21.0]; // exact x = [1, 2, 3]
        let (x_lu, det) = lu_solve_f64(3, &a, &b).unwrap();
        let x_chol = cholesky_solve_f64(3, &a, &b).unwrap();
        assert!((det - 89.0).abs() < 1e-11);
        for i in 0..3 {
            assert!((x_lu[i] - (i + 1) as f64).abs() < 1e-12);
            assert!((x_chol[i] - (i + 1) as f64).abs() < 1e-12);
        }

        let eig = jacobi_symmetric_eigen_f64(3, &a, 30).unwrap();
        let trace_eig: f64 = eig.eigenvalues.iter().sum();
        assert!((trace_eig - 15.0).abs() < 1e-12);

        let rect = vec![
            1.0, 2.0, 3.0, //
            4.0, 5.0, 6.0, //
            7.0, 8.0, 10.0, //
            2.0, -1.0, 4.0,
        ];
        let qr = householder_qr_f64(4, 3, &rect).unwrap();
        let qr_rec = matmul_f64(4, 4, 3, &qr.q, &qr.r);
        for idx in 0..12 {
            assert!((qr_rec[idx] - rect[idx]).abs() < 1e-12);
        }

        let svd = svd_jacobi_f64(4, 3, &rect).unwrap();
        let mut us = vec![0.0; 12];
        for r in 0..4 {
            for k in 0..3 {
                us[r * 3 + k] = svd.u[r * 3 + k] * svd.s[k];
            }
        }
        let svd_rec = matmul_f64(4, 3, 3, &us, &svd.vt);
        for idx in 0..12 {
            assert!((svd_rec[idx] - rect[idx]).abs() < 1e-11);
        }
    }

    #[test]
    fn krylov_cg_pcg_gmres_multigrid_lbfgs_lasso_lp_and_lqr_converge() {
        // Non-symmetric convection-diffusion sparse matrix solved by GMRES
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..16u32 {
            rows.push(i);
            cols.push(i);
            vals.push(4.0);
            if i > 0 {
                rows.push(i);
                cols.push(i - 1);
                vals.push(-1.8);
            }
            if i + 1 < 16 {
                rows.push(i);
                cols.push(i + 1);
                vals.push(-0.4);
            }
        }
        let coo = CooMatrix::new(16, 16, rows, cols, vals).unwrap();
        let csr = coo.to_csr_radix();
        let rhs = vec![1.0; 16];
        let gmres = csr_gmres_f64(&csr, &rhs, 8, 1e-11, 5).unwrap();
        assert!(gmres.residual_norm < 1e-10);

        // L-BFGS on 2D Rosenbrock f(x, y) = (1 - x)^2 + 100 (y - x^2)^2
        let res = lbfgs_minimize(&[-1.2, 1.0], 6, 80, 1e-9, |x| {
            let dx = x[0] - 1.0;
            let dy = x[1] - x[0] * x[0];
            let f = dx * dx + 100.0 * dy * dy;
            let g0 = 2.0 * dx - 400.0 * x[0] * dy;
            let g1 = 200.0 * dy;
            (f, vec![g0, g1])
        })
        .unwrap();
        assert!((res.x[0] - 1.0).abs() < 1e-6 && (res.x[1] - 1.0).abs() < 1e-6);

        // Simplex LP: max 3 x0 + 5 x1 s.t. x0 <= 4, 2 x1 <= 12, 3 x0 + 2 x1 <= 18 => x=(2, 6), obj=36
        let lp = simplex_lp_maximize(
            3,
            2,
            &[1.0, 0.0, 0.0, 2.0, 3.0, 2.0],
            &[4.0, 12.0, 18.0],
            &[3.0, 5.0],
        )
        .unwrap();
        assert!((lp.objective - 36.0).abs() < 1e-9);

        // Discrete LQR double integrator stabilization
        let lqr = dlqr_gain_and_riccati(
            2,
            1,
            &[1.0, 0.1, 0.0, 1.0],
            &[0.005, 0.1],
            &[1.0, 0.0, 0.0, 1.0],
            &[0.1],
            200,
        )
        .unwrap();
        assert!(lqr.k_gain[0] > 0.5 && lqr.k_gain[1] > 0.5);
    }

    #[test]
    fn adversarial_dimension_overflow_and_callback_length_guards() {
        assert!(lu_solve_f64(usize::MAX, &[1.0], &[1.0]).is_err());
        assert!(cholesky_decompose_f64(1 << 32, &[1.0]).is_err());
        assert!(householder_qr_f64(usize::MAX, 1, &[1.0]).is_err());
        assert!(svd_jacobi_f64(1 << 32, 1 << 32, &[1.0]).is_err());
        assert!(simplex_lp_maximize(usize::MAX, 1, &[1.0], &[1.0], &[1.0]).is_err());
        assert!(dlqr_gain_and_riccati(1 << 32, 1, &[1.0], &[1.0], &[1.0], &[1.0], 10).is_err());

        // L-BFGS initial and line-search gradient length mismatch & NaN rejection
        assert!(lbfgs_minimize(&[1.0, 2.0], 4, 10, 1e-6, |_| (1.0, vec![1.0])).is_err());
        let mut call_idx = 0usize;
        let bad_ls = lbfgs_minimize(&[1.0, 2.0], 4, 10, 1e-6, |_| {
            call_idx += 1;
            if call_idx == 1 {
                (1.0, vec![1.0, 1.0])
            } else {
                (0.5, vec![1.0])
            }
        });
        assert!(bad_ls.is_err());
        assert!(lbfgs_minimize(&[1.0], 4, 10, -1.0, |_| (0.0, vec![0.0])).is_err());

        // Levenberg-Marquardt trial Jacobian shape mismatch & NaN tol
        let mut lm_calls = 0usize;
        let bad_lm = levenberg_marquardt(&[1.0, 2.0], 10, 1e-6, |_| {
            lm_calls += 1;
            if lm_calls == 1 {
                (vec![1.0, 2.0], vec![1.0, 0.0, 0.0, 1.0])
            } else {
                (vec![0.5, 0.5], vec![1.0])
            }
        });
        assert!(bad_lm.is_err());
        assert!(levenberg_marquardt(&[1.0], 10, f64::NAN, |_| (vec![0.0], vec![1.0])).is_err());
    }

    #[test]
    fn adversarial_svd_orthonormality_and_extreme_scale_decompositions() {
        assert!(soft_threshold(f64::NAN, 1.0).is_nan());

        // Rank-deficient tall (4x3, rank 1) and wide (3x4, rank 1) matrices must have U^T U = I_r, Vt Vt^T = I_r
        let rank1_tall = [
            0.0, 0.0, 0.0, //
            1.0, 2.0, -1.0, //
            0.0, 0.0, 0.0, //
            2.0, 4.0, -2.0,
        ];
        for &(m, n, data) in &[
            (4usize, 3usize, &rank1_tall[..]),
            (3usize, 4usize, &rank1_tall[..]),
            (3usize, 3usize, &[0.0; 9][..]),
        ] {
            let r = m.min(n);
            let svd = svd_jacobi_f64(m, n, data).unwrap();
            let ut = transpose_f64(m, r, &svd.u);
            let utu = matmul_f64(r, m, r, &ut, &svd.u);
            let vtt = transpose_f64(r, n, &svd.vt);
            let vtvt = matmul_f64(r, n, r, &svd.vt, &vtt);
            for i in 0..r {
                for j in 0..r {
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!((utu[i * r + j] - expected).abs() < 1e-13);
                    assert!((vtvt[i * r + j] - expected).abs() < 1e-13);
                }
            }
        }

        // Extreme 1e200 and 1e-20 scale LU, QR, Eigen, SVD, and pinv
        let a_big = [3e200, 0.0, 0.0, 4e200];
        let b_big = [6e200, 12e200];
        let (x_lu, _) = lu_solve_f64(2, &a_big, &b_big).unwrap();
        assert!((x_lu[0] - 2.0).abs() < 1e-12 && (x_lu[1] - 3.0).abs() < 1e-12);
        let x_qr = qr_least_squares_f64(2, 2, &a_big, &b_big).unwrap();
        assert!((x_qr[0] - 2.0).abs() < 1e-12 && (x_qr[1] - 3.0).abs() < 1e-12);

        // Rank-deficient 1e200 matrix must be rejected by LU and QR least squares
        let sing_big = [1e200, 1e200, 1e200, 1e200];
        assert!(lu_solve_f64(2, &sing_big, &b_big).is_err());
        assert!(qr_least_squares_f64(2, 2, &sing_big, &b_big).is_err());

        // Small scale 1e-20 SPD Cholesky & pinv, and extreme eigen
        let a_tiny = [4e-20, 0.0, 0.0, 9e-20];
        let x_chol = cholesky_solve_f64(2, &a_tiny, &[8e-20, 27e-20]).unwrap();
        assert!((x_chol[0] - 2.0).abs() < 1e-11 && (x_chol[1] - 3.0).abs() < 1e-11);
        let pinv_tiny = pinv_svd_f64(1, 1, &[2e-20], 1e-12).unwrap();
        assert!((pinv_tiny[0] - 5e19).abs() / 5e19 < 1e-12);
        assert!(pinv_svd_f64(1, 1, &[1.0], -0.1).is_err());

        let eig_big = jacobi_symmetric_eigen_f64(2, &[3e200, 1e200, 1e200, 3e200], 30).unwrap();
        assert!((eig_big.eigenvalues[0] - 4e200).abs() / 4e200 < 1e-12);
        assert!((eig_big.eigenvalues[1] - 2e200).abs() / 2e200 < 1e-12);
        assert!(jacobi_symmetric_eigen_f64(2, &[1.0, 5.0, 0.0, 1.0], 20).is_err());
    }

    #[test]
    fn adversarial_fista_dlqr_krylov_multigrid_and_simplex() {
        // FISTA broken-symmetry Lipschitz on [1000.0, -1000.0] (where [1, 1] is in nullspace!)
        let x_fista = fista_lasso(1, 2, &[1000.0, -1000.0], &[500.0], 1.0, 400).unwrap();
        assert!(x_fista.iter().all(|v| v.is_finite()));
        let pred = 1000.0 * x_fista[0] - 1000.0 * x_fista[1];
        assert!((pred - 499.999).abs() < 1e-2, "pred={pred}");
        assert_eq!(fista_lasso(1, 2, &[0.0, 0.0], &[5.0], 1.0, 20).unwrap(), vec![0.0, 0.0]);

        // DLQR: [1e160] overflow (no fake convergence via 0.0.max(NaN)), negative R, indefinite Q, non-convergent system
        assert!(dlqr_gain_and_riccati(1, 1, &[1e160], &[1.0], &[1.0], &[1.0], 50).is_err());
        assert!(dlqr_gain_and_riccati(1, 1, &[1.0], &[1.0], &[1.0], &[-1.0], 50).is_err());
        assert!(dlqr_gain_and_riccati(1, 1, &[1.0], &[1.0], &[-1.0], &[1.0], 50).is_err());
        assert!(dlqr_gain_and_riccati(1, 1, &[2.0], &[0.0], &[1.0], &[1.0], 100).is_err());

        // GMRES on zero matrix must report true residual ||b|| = 1.0 rather than fake 0.0
        let zero_csr = CooMatrix::new(2, 2, vec![], vec![], vec![])
            .unwrap()
            .to_csr_radix();
        let gmres_zero = csr_gmres_f64(&zero_csr, &[1.0, 0.0], 2, 1e-9, 2).unwrap();
        assert!((gmres_zero.residual_norm - 1.0).abs() < 1e-12);

        // PCG and CG on indefinite matrix [[1, 3], [3, 1]] must return breakdown Err
        let indef_csr = CooMatrix::new(
            2,
            2,
            vec![0, 0, 1, 1],
            vec![0, 1, 0, 1],
            vec![1.0, 3.0, 3.0, 1.0],
        )
        .unwrap()
        .to_csr_radix();
        assert!(csr_preconditioned_cg_f64(&indef_csr, &[1.0, -1.0], 1e-9, 20).is_err());
        assert!(csr_conjugate_gradient_f64(&indef_csr, &[1.0, -1.0], 1e-9, 20).is_err());

        // Multigrid extreme h underflow/overflow guards
        assert!(multigrid_vcycle_poisson_1d(&[1.0; 7], 1e-200, 2).is_err());
        assert!(multigrid_vcycle_poisson_1d(&[1.0; 7], 1e200, 2).is_err());

        // Simplex LP at 1e-12 scale
        let lp_tiny =
            simplex_lp_maximize(2, 2, &[1e-12, 0.0, 0.0, 1e-12], &[1e-12, 2e-12], &[1e-12, 1e-12])
                .unwrap();
        assert!((lp_tiny.x[0] - 1.0).abs() < 1e-9 && (lp_tiny.x[1] - 2.0).abs() < 1e-9);
        assert!((lp_tiny.objective - 3e-12).abs() < 1e-21);
    }

    #[test]
    fn adversarial_v09_domain_i_multiscale_pivoting_cholesky_symmetry_and_jacobi() {
        // [I-H10] Scale-homogeneous symmetry rejection at 1e-12 scale (previously masked by `1.0 +`)
        let tiny_asym = [1e-12, 5e-12, 0.0, 1e-12];
        assert!(cholesky_decompose_f64(2, &tiny_asym).is_err());
        assert!(jacobi_symmetric_eigen_f64(2, &tiny_asym, 30).is_err());
        assert!(dlqr_gain_and_riccati(1, 1, &[0.5], &[1.0], &[-1e-14], &[1.0], 50).is_err());

        // [I-H10] Multi-scale SPD Cholesky diag(1e20, 1.0, 1e-20) succeeds; rank-deficient fails
        let ms_spd = [
            1e20, 0.0, 0.0, //
            0.0, 1.0, 0.0, //
            0.0, 0.0, 1e-20,
        ];
        let x_ms_chol = cholesky_solve_f64(3, &ms_spd, &[2e20, 3.0, 4e-20]).unwrap();
        assert!((x_ms_chol[0] - 2.0).abs() < 1e-12);
        assert!((x_ms_chol[1] - 3.0).abs() < 1e-12);
        assert!((x_ms_chol[2] - 4.0).abs() < 1e-12);
        assert!(cholesky_decompose_f64(2, &[1e20, 1e10, 1e10, 1.0]).is_err());

        // [I-H10] Row-equilibrated scaled partial pivoting in lu_solve_f64
        // Without row equilibration, |a[0,0]| == |a[1,0]| == 1.0 fails to swap rows and loses x[0]!
        let ill_scaled = [1.0, 1e20, 1.0, 1.0];
        let (x_eq, det_eq) = lu_solve_f64(2, &ill_scaled, &[1e20, 2.0]).unwrap();
        assert!((x_eq[0] - 1.0).abs() < 1e-12, "x_eq={x_eq:?}");
        assert!((x_eq[1] - 1.0).abs() < 1e-12, "x_eq={x_eq:?}");
        assert!((det_eq + 1e20).abs() / 1e20 < 1e-12, "det_eq={det_eq}");

        let ms_diag = [
            1e200, 0.0, 0.0, //
            0.0, -2.0, 0.0, //
            0.0, 0.0, 1e-200,
        ];
        let (x_ms_lu, det_ms) = lu_solve_f64(3, &ms_diag, &[5e200, -6.0, 7e-200]).unwrap();
        assert!((x_ms_lu[0] - 5.0).abs() < 1e-12);
        assert!((x_ms_lu[1] - 3.0).abs() < 1e-12);
        assert!((x_ms_lu[2] - 7.0).abs() < 1e-12);
        assert!((det_ms + 2.0).abs() < 1e-12, "det_ms={det_ms}");

        assert!(lu_solve_f64(2, &[1e20, 1e20, 1e-20, 1e-20], &[1.0, 1.0]).is_err());
        assert!(lu_solve_f64(2, &[1.0, 2.0, 0.0, 0.0], &[1.0, 0.0]).is_err());

        // [I-M14] Jacobi symmetric eigensolver enforces max_sweeps >= 1 and post-sweep convergence
        let sym4 = [
            4.0, 1.0, 0.5, 0.25, //
            1.0, 3.0, 0.75, 0.5, //
            0.5, 0.75, 2.0, 1.0, //
            0.25, 0.5, 1.0, 1.0,
        ];
        assert!(jacobi_symmetric_eigen_f64(4, &sym4, 0).is_err());
        assert!(jacobi_symmetric_eigen_f64(4, &sym4, 1).is_err());
        assert!(jacobi_symmetric_eigen_f64(4, &sym4, 30).is_ok());

        // [I-L15] Overflowing coalesced COO duplicates propagate Inf to CSR and trigger NonFiniteDetected
        let overflow_csr = CooMatrix::new(1, 1, vec![0, 0], vec![0, 0], vec![f32::MAX, f32::MAX])
            .unwrap()
            .to_csr_radix();
        assert!(csr_conjugate_gradient_f64(&overflow_csr, &[1.0], 1e-8, 10).is_err());
        assert!(csr_gmres_f64(&overflow_csr, &[1.0], 1, 1e-8, 2).is_err());
    }
}
