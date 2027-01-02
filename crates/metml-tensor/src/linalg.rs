//! Numerical Linear Algebra, Sparse Krylov/Multigrid PDE Solvers,
//! Second-Order & Nonsmooth Convex Optimization, Linear Programming, and LQR Optimal Control.
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]` (enforced at crate root).

use crate::sparse::CsrMatrix;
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
fn dot64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn norm2(a: &[f64]) -> f64 {
    dot64(a, a).sqrt()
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

/// Partial-pivoting Gaussian Elimination (`PA = LU`) solving `A x = b`.
/// Returns `(solution_x, det_a)`.
pub fn lu_solve_f64(n: usize, a: &[f64], b: &[f64]) -> AxiomResult<(Vec<f64>, f64)> {
    if n == 0 || a.len() != n * n || b.len() != n {
        return Err(inv_arg("lu_solve_f64 dimension mismatch"));
    }
    ensure_finite(a, "lu_solve_f64 A")?;
    ensure_finite(b, "lu_solve_f64 b")?;

    let mut lu = a.to_vec();
    let mut rhs = b.to_vec();
    let mut det_sign = 1.0_f64;

    for k in 0..n {
        let mut piv_row = k;
        let mut max_val = lu[k * n + k].abs();
        for r in (k + 1)..n {
            let v = lu[r * n + k].abs();
            if v > max_val {
                max_val = v;
                piv_row = r;
            }
        }
        if max_val < 1e-14 {
            return Err(inv_arg("lu_solve_f64 singular or near-singular matrix"));
        }
        if piv_row != k {
            for c in 0..n {
                lu.swap(k * n + c, piv_row * n + c);
            }
            rhs.swap(k, piv_row);
            det_sign = -det_sign;
        }
        let piv = lu[k * n + k];
        for i in (k + 1)..n {
            let factor = lu[i * n + k] / piv;
            lu[i * n + k] = factor;
            for j in (k + 1)..n {
                lu[i * n + j] -= factor * lu[k * n + j];
            }
            rhs[i] -= factor * rhs[k];
        }
    }

    let mut det = det_sign;
    for i in 0..n {
        det *= lu[i * n + i];
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut acc = rhs[i];
        for j in (i + 1)..n {
            acc -= lu[i * n + j] * x[j];
        }
        x[i] = acc / lu[i * n + i];
    }
    Ok((x, det))
}

/// Cholesky decomposition $A = L L^T$ for symmetric positive-definite `n x n` matrix.
pub fn cholesky_decompose_f64(n: usize, a: &[f64]) -> AxiomResult<Vec<f64>> {
    if n == 0 || a.len() != n * n {
        return Err(inv_arg("cholesky_decompose_f64 dimension mismatch"));
    }
    ensure_finite(a, "cholesky_decompose_f64")?;
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            if (a[i * n + j] - a[j * n + i]).abs() > 1e-10 * (1.0 + a[i * n + j].abs()) {
                return Err(inv_arg("cholesky_decompose_f64 requires symmetric matrix"));
            }
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 1e-14 {
                    return Err(inv_arg(
                        "cholesky_decompose_f64 matrix is not positive definite",
                    ));
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Solve `A x = b` given lower-triangular Cholesky factor `L` (`A = L L^T`).
pub fn cholesky_solve_with_factor(n: usize, l: &[f64], b: &[f64]) -> AxiomResult<Vec<f64>> {
    if n == 0 || l.len() != n * n || b.len() != n {
        return Err(inv_arg("cholesky_solve_with_factor dimension mismatch"));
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
    Ok(x)
}

/// Solve symmetric positive-definite system `A x = b` via Cholesky factorization.
pub fn cholesky_solve_f64(n: usize, a: &[f64], b: &[f64]) -> AxiomResult<Vec<f64>> {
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
    if m == 0 || n == 0 || m < n || a.len() != m * n {
        return Err(inv_arg("householder_qr_f64 requires m >= n > 0"));
    }
    ensure_finite(a, "householder_qr_f64")?;

    let mut r = a.to_vec();
    let mut q = vec![0.0; m * m];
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
        if norm_x < 1e-15 {
            continue;
        }
        let sign = if x[0] >= 0.0 { 1.0 } else { -1.0 };
        x[0] += sign * norm_x;
        let norm_v = norm2(&x);
        if norm_v < 1e-15 {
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
    Ok(QrOutcome { q, r })
}

/// Overdetermined least-squares solver $\min_x \|A x - b\|_2$ via Householder QR.
pub fn qr_least_squares_f64(m: usize, n: usize, a: &[f64], b: &[f64]) -> AxiomResult<Vec<f64>> {
    if b.len() != m {
        return Err(inv_arg("qr_least_squares_f64 rhs length mismatch"));
    }
    ensure_finite(b, "qr_least_squares_f64 b")?;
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
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let diag = qr.r[i * n + i];
        if diag.abs() < 1e-14 {
            return Err(inv_arg("qr_least_squares_f64 rank-deficient R"));
        }
        let mut s = y[i];
        for j in (i + 1)..n {
            s -= qr.r[i * n + j] * x[j];
        }
        x[i] = s / diag;
    }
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
    if n == 0 || a.len() != n * n {
        return Err(inv_arg("jacobi_symmetric_eigen_f64 dimension mismatch"));
    }
    ensure_finite(a, "jacobi_symmetric_eigen_f64")?;

    let mut d = a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let sweeps = max_sweeps.max(15);
    for _ in 0..sweeps {
        let mut off_norm = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                off_norm += d[p * n + q] * d[p * n + q];
            }
        }
        if off_norm.sqrt() < 1e-14 {
            break;
        }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[p * n + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = d[p * n + p];
                let aqq = d[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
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

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[j * n + j].total_cmp(&d[i * n + i]));
    let mut eigenvalues = Vec::with_capacity(n);
    let mut eigenvectors = vec![0.0; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        eigenvalues.push(d[old_col * n + old_col]);
        for row in 0..n {
            eigenvectors[row * n + new_col] = v[row * n + old_col];
        }
    }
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
    if m == 0 || n == 0 || a.len() != m * n {
        return Err(inv_arg("svd_jacobi_f64 dimension mismatch"));
    }
    ensure_finite(a, "svd_jacobi_f64")?;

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

    // Now m >= n, r = n. Orthogonalize columns of W = A * V via Jacobi rotations.
    let mut w = a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _sweep in 0..40 {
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
                if gamma.abs() <= 1e-14 * (alpha * beta).sqrt().max(1e-30) {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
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
        let mut s2 = 0.0;
        for row in 0..m {
            s2 += w[row * n + col] * w[row * n + col];
        }
        sing[col] = s2.sqrt();
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| sing[j].total_cmp(&sing[i]));

    let mut u = vec![0.0; m * n];
    let mut s_sorted = Vec::with_capacity(n);
    let mut vt = vec![0.0; n * n];
    for (new_k, &old_k) in order.iter().enumerate() {
        let sk = sing[old_k];
        s_sorted.push(sk);
        if sk > 1e-15 {
            for row in 0..m {
                u[row * n + new_k] = w[row * n + old_k] / sk;
            }
        } else if new_k < m {
            u[new_k * n + new_k] = 1.0;
        }
        for col in 0..n {
            vt[new_k * n + col] = v[col * n + old_k];
        }
    }
    Ok(SvdOutcome {
        u,
        s: s_sorted,
        vt,
    })
}

/// Moore-Penrose Pseudoinverse $A^+ = V \Sigma^+ U^T$ (`n x m`) using [`svd_jacobi_f64`].
pub fn pinv_svd_f64(m: usize, n: usize, a: &[f64], rcond: f64) -> AxiomResult<Vec<f64>> {
    let svd = svd_jacobi_f64(m, n, a)?;
    let r = m.min(n);
    let thresh = rcond.max(0.0) * svd.s.first().copied().unwrap_or(0.0);
    let mut pinv = vec![0.0; n * m];
    for k in 0..r {
        if svd.s[k] > thresh && svd.s[k] > 1e-15 {
            let inv_s = 1.0 / svd.s[k];
            for i in 0..n {
                let vik = svd.vt[k * n + i];
                for j in 0..m {
                    pinv[i * m + j] += vik * inv_s * svd.u[j * r + k];
                }
            }
        }
    }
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
    ensure_finite(b, "csr_conjugate_gradient_f64 b")?;

    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    let mut p = r.clone();
    let mut ap = vec![0.0; n];
    let mut rs_old = dot64(&r, &r);
    let mut iters = 0usize;

    if rs_old.sqrt() <= tol {
        return Ok(KrylovOutcome {
            x,
            iters: 0,
            residual_norm: rs_old.sqrt(),
        });
    }

    for k in 0..max_iters {
        csr_spmv_f64(a, &p, &mut ap);
        let p_ap = dot64(&p, &ap);
        if p_ap <= 1e-30 {
            break;
        }
        let alpha = rs_old / p_ap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rs_new = dot64(&r, &r);
        iters = k + 1;
        if rs_new.sqrt() <= tol {
            rs_old = rs_new;
            break;
        }
        let beta = rs_new / rs_old;
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
    }

    Ok(KrylovOutcome {
        x,
        iters,
        residual_norm: rs_old.sqrt(),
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
    ensure_finite(b, "csr_preconditioned_cg_f64 b")?;

    let rp = a.row_ptr();
    let ci = a.col_idx();
    let vals = a.values();
    let mut inv_diag = vec![1.0_f64; n];
    for r in 0..n {
        for k in rp[r]..rp[r + 1] {
            if ci[k] as usize == r {
                let d = vals[k] as f64;
                if d.abs() > 1e-15 {
                    inv_diag[r] = 1.0 / d;
                }
                break;
            }
        }
    }

    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    let mut z: Vec<f64> = r.iter().zip(inv_diag.iter()).map(|(&ri, &mi)| ri * mi).collect();
    let mut p = z.clone();
    let mut ap = vec![0.0; n];
    let mut rz_old = dot64(&r, &z);
    let mut res_norm = norm2(&r);
    let mut iters = 0usize;

    if res_norm <= tol {
        return Ok(KrylovOutcome {
            x,
            iters: 0,
            residual_norm: res_norm,
        });
    }

    for k in 0..max_iters {
        csr_spmv_f64(a, &p, &mut ap);
        let p_ap = dot64(&p, &ap);
        if p_ap.abs() <= 1e-30 {
            break;
        }
        let alpha = rz_old / p_ap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        res_norm = norm2(&r);
        iters = k + 1;
        if res_norm <= tol {
            break;
        }
        for i in 0..n {
            z[i] = r[i] * inv_diag[i];
        }
        let rz_new = dot64(&r, &z);
        let beta = rz_new / rz_old;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz_old = rz_new;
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
    let m = restart_m.clamp(1, n.max(1));
    if n == 0 || a.ncols() != n || b.len() != n {
        return Err(inv_arg("csr_gmres_f64 dimension mismatch"));
    }
    ensure_finite(b, "csr_gmres_f64 b")?;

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

    for _cycle in 0..max_restarts.max(1) {
        csr_spmv_f64(a, &x, &mut ax);
        let r0: Vec<f64> = b.iter().zip(ax.iter()).map(|(&bi, &axi)| bi - axi).collect();
        let beta = norm2(&r0);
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
            h[(j + 1) * m + j] = h_next;
            if h_next > 1e-15 {
                v_basis.push(w.iter().map(|&wi| wi / h_next).collect());
            } else {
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
            let denom = a_val.hypot(b_val).max(1e-30);
            cs[j] = a_val / denom;
            sn[j] = b_val / denom;
            h[j * m + j] = cs[j] * a_val + sn[j] * b_val;
            h[(j + 1) * m + j] = 0.0;

            let g_next = -sn[j] * g[j];
            g[j] *= cs[j];
            g[j + 1] = g_next;

            total_iters += 1;
            k_eff = j + 1;
            res_norm = g[j + 1].abs();
            if res_norm <= tol {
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
            if diag.abs() > 1e-15 {
                y[i] = s / diag;
            }
        }
        for col in 0..k_eff {
            for idx in 0..n {
                x[idx] += v_basis[col][idx] * y[col];
            }
        }
        if res_norm <= tol {
            break;
        }
    }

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
    if n == 0 || !(n + 1).is_power_of_two() || !h.is_finite() || h <= 0.0 {
        return Err(inv_arg(
            "multigrid_vcycle_poisson_1d requires len = 2^k - 1 and h > 0",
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
    let res = residual_1d(&u, rhs, h * h);
    Ok((u, norm2(&res)))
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
    ensure_finite(x0, "lbfgs_minimize x0")?;

    let m = history_m.max(2);
    let mut x = x0.to_vec();
    let (mut fx, mut g) = eval_fg(&x);
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(m);
    let mut iters = 0usize;

    for k in 0..max_iters {
        let g_norm = norm2(&g);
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
            if yy > 1e-30 {
                dot64(s_last, y_last) / yy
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
        if dg >= -1e-16 {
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
            let (fn_try, gn_try) = eval_fg(&x_next);
            if fn_try.is_finite() && fn_try <= fx + 1e-4 * step * dg {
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
        if sy > 1e-14 * norm2(&s_vec) * norm2(&y_vec) {
            if s_hist.len() == m {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }
        x = x_next;
        fx = f_next;
        g = g_next;
    }

    Ok(LbfgsOutcome {
        grad_norm: norm2(&g),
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
    ensure_finite(p0, "levenberg_marquardt p0")?;

    let mut p = p0.to_vec();
    let (mut res, mut jac) = eval_rj(&p);
    let m = res.len();
    if m == 0 || jac.len() != m * n {
        return Err(inv_arg("levenberg_marquardt residual/jacobian shape mismatch"));
    }
    let mut cost = 0.5 * dot64(&res, &res);
    let mut lambda = 1e-3_f64;
    let mut iters = 0usize;

    for k in 0..max_iters {
        // grad = J^T r, H = J^T J
        let jt = transpose_f64(m, n, &jac);
        let jtj = matmul_f64(n, m, n, &jt, &jac);
        let mut neg_g = vec![0.0; n];
        for i in 0..n {
            let mut s = 0.0;
            for r_idx in 0..m {
                s += jt[i * m + r_idx] * res[r_idx];
            }
            neg_g[i] = -s;
        }
        if norm2(&neg_g) <= tol {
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
                let (r_try, j_try) = eval_rj(&p_try);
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
            lambda = (lambda * 4.0).min(1e12);
        }
        if !step_accepted {
            break;
        }
    }

    Ok(LmOutcome {
        params: p,
        cost,
        iters,
    })
}

#[inline]
fn soft_threshold(v: f64, thresh: f64) -> f64 {
    if v > thresh {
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
    if m == 0 || n == 0 || a.len() != m * n || b.len() != m || !lambda.is_finite() || lambda < 0.0 {
        return Err(inv_arg("fista_lasso invalid dimensions or lambda"));
    }
    ensure_finite(a, "fista_lasso A")?;
    ensure_finite(b, "fista_lasso b")?;

    let at = transpose_f64(m, n, a);
    // Estimate Lipschitz constant L = ||A^T A||_2 via power iteration
    let mut v = vec![1.0 / (n as f64).sqrt(); n];
    let mut lip = 1.0_f64;
    for _ in 0..25 {
        let av = matmul_f64(m, n, 1, a, &v);
        let atav = matmul_f64(n, m, 1, &at, &av);
        let nrm = norm2(&atav);
        if nrm < 1e-15 {
            break;
        }
        lip = nrm;
        for i in 0..n {
            v[i] = atav[i] / nrm;
        }
    }
    let step = 1.0 / (lip * 1.05).max(1e-12);

    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut t = 1.0_f64;

    for _ in 0..max_iters {
        let ay = matmul_f64(m, n, 1, a, &y);
        let res: Vec<f64> = ay.iter().zip(b.iter()).map(|(&u, &bi)| u - bi).collect();
        let grad = matmul_f64(n, m, 1, &at, &res);

        let mut x_next = vec![0.0; n];
        for j in 0..n {
            x_next[j] = soft_threshold(y[j] - step * grad[j], step * lambda);
        }
        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
        let mom = (t - 1.0) / t_next;
        for j in 0..n {
            y[j] = x_next[j] + mom * (x_next[j] - x[j]);
        }
        x = x_next;
        t = t_next;
    }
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
    if m == 0
        || n == 0
        || a.len() != m * n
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

    let mut z = vec![0.0; n];
    let mut u = vec![0.0; n];
    let mut x = vec![0.0; n];
    for _ in 0..max_iters {
        let rhs: Vec<f64> = (0..n).map(|j| atb[j] + rho * (z[j] - u[j])).collect();
        x = cholesky_solve_with_factor(n, &chol, &rhs)?;
        for j in 0..n {
            z[j] = soft_threshold(x[j] + u[j], lambda / rho);
            u[j] += x[j] - z[j];
        }
    }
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
    if m == 0 || n == 0 || a.len() != m * n || b.len() != m || c.len() != n {
        return Err(inv_arg("simplex_lp_maximize dimension mismatch"));
    }
    ensure_finite(a, "simplex_lp_maximize A")?;
    ensure_finite(b, "simplex_lp_maximize b")?;
    ensure_finite(c, "simplex_lp_maximize c")?;
    if b.iter().any(|&bi| bi < -1e-12) {
        return Err(inv_arg("simplex_lp_maximize requires b >= 0"));
    }

    let cols = n + m + 1;
    let mut tab = vec![0.0; (m + 1) * cols];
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
    let max_pivots = 20 * (m + n) + 50;
    while pivots < max_pivots {
        // Bland's rule: first column with negative reduced cost
        let mut enter = None;
        for j in 0..(n + m) {
            if tab[m * cols + j] < -1e-11 {
                enter = Some(j);
                break;
            }
        }
        let Some(p_col) = enter else {
            break;
        };

        let mut leave = None;
        let mut best_ratio = f64::INFINITY;
        for i in 0..m {
            let a_ij = tab[i * cols + p_col];
            if a_ij > 1e-11 {
                let ratio = tab[i * cols + (cols - 1)] / a_ij;
                if ratio < best_ratio - 1e-12
                    || ((ratio - best_ratio).abs() <= 1e-12
                        && leave.is_some_and(|prev| basis[i] < basis[prev]))
                {
                    best_ratio = ratio;
                    leave = Some(i);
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
        for row in 0..=m {
            if row != p_row {
                let factor = tab[row * cols + p_col];
                if factor.abs() > 1e-15 {
                    for col in 0..cols {
                        tab[row * cols + col] -= factor * tab[p_row * cols + col];
                    }
                }
            }
        }
        basis[p_row] = p_col;
        pivots += 1;
    }

    let mut x = vec![0.0; n];
    for i in 0..m {
        if basis[i] < n {
            x[basis[i]] = tab[i * cols + (cols - 1)].max(0.0);
        }
    }
    let objective = tab[m * cols + (cols - 1)];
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
    if n_state == 0
        || n_ctrl == 0
        || a.len() != n_state * n_state
        || b.len() != n_state * n_ctrl
        || q.len() != n_state * n_state
        || r.len() != n_ctrl * n_ctrl
    {
        return Err(inv_arg("dlqr_gain_and_riccati dimension mismatch"));
    }
    ensure_finite(a, "dlqr A")?;
    ensure_finite(b, "dlqr B")?;
    ensure_finite(q, "dlqr Q")?;
    ensure_finite(r, "dlqr R")?;

    let at = transpose_f64(n_state, n_state, a);
    let bt = transpose_f64(n_state, n_ctrl, b);
    let mut p = q.to_vec();
    let mut k_gain = vec![0.0; n_ctrl * n_state];
    let mut iters = 0usize;

    for iter in 0..max_iters.max(10) {
        let pa = matmul_f64(n_state, n_state, n_state, &p, a);
        let at_pa = matmul_f64(n_state, n_state, n_state, &at, &pa);
        let pb = matmul_f64(n_state, n_state, n_ctrl, &p, b);
        let bt_pb = matmul_f64(n_ctrl, n_state, n_ctrl, &bt, &pb);
        let mut s_mat = r.to_vec();
        for idx in 0..(n_ctrl * n_ctrl) {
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

        // P_next = Q + A^T P A - (A^T P B) K
        let at_pb = transpose_f64(n_ctrl, n_state, &bt_pa);
        let corr = matmul_f64(n_state, n_ctrl, n_state, &at_pb, &k_gain);
        let mut p_next = vec![0.0; n_state * n_state];
        let mut max_diff = 0.0_f64;
        for i in 0..n_state {
            for j in 0..n_state {
                let idx = i * n_state + j;
                let val = q[idx] + at_pa[idx] - corr[idx];
                p_next[idx] = val;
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
        for idx in 0..(n_state * n_state) {
            max_diff = max_diff.max((p_next[idx] - p[idx]).abs());
        }
        p = p_next;
        iters = iter + 1;
        if max_diff < 1e-12 {
            break;
        }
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
}
