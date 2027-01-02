//! Hardened v0.9.0 Numerical Tensor Decompositions, Non-Symmetric Preconditioned Krylov Solvers,
//! Nonlinear/Constrained Optimal Control & Filtering, High-Resolution PDE Solvers,
//! Variational Imaging, Interior-Point Optimization, Quadrature, Sequence Acceleration,
//! High-Order Symplectic Integration, and 3D Rigid-Body Alignment (`metml-tensor::pde_control_decomp`).
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]` (enforced at crate root).

use crate::linalg::{
    cholesky_decompose_f64, cholesky_solve_f64, householder_qr_f64, jacobi_symmetric_eigen_f64,
    lu_solve_f64, svd_jacobi_f64, KrylovOutcome, SvdOutcome,
};
use crate::scientific_computing::projected_gradient_box_qp;
use crate::sparse::CsrMatrix;
use core::f64::consts::PI;
use metml_core::philox::Philox4x32;
use metml_core::{fft_radix2_inplace, AxiomError, AxiomResult, NeumaierSum};

#[inline]
fn inv_arg(msg: &str) -> AxiomError {
    AxiomError::InvalidArgument(msg.to_string())
}

#[inline]
fn non_finite(index: usize, ctx: &str) -> AxiomError {
    AxiomError::NonFiniteDetected {
        index,
        detail: ctx.to_string(),
    }
}

#[inline]
fn ensure_scalar_finite(v: f64, ctx: &str) -> AxiomResult<()> {
    if !v.is_finite() {
        return Err(non_finite(0, ctx));
    }
    Ok(())
}

#[inline]
fn ensure_finite(xs: &[f64], ctx: &str) -> AxiomResult<()> {
    if let Some((idx, _)) = xs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(non_finite(idx, ctx));
    }
    Ok(())
}

#[inline]
fn ensure_csr_finite(a: &CsrMatrix, ctx: &str) -> AxiomResult<()> {
    if let Some((idx, _)) = a.values().iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(non_finite(idx, ctx));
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
fn checked_len3(d0: usize, d1: usize, d2: usize) -> AxiomResult<usize> {
    let d01 = checked_mat_len(d0, d1)?;
    checked_mat_len(d01, d2)
}

#[inline]
fn dot64(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = NeumaierSum::new();
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc.push(x * y);
    }
    acc.finish()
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
    let mut sum_sq = NeumaierSum::new();
    for &v in a {
        let s = v / m;
        sum_sq.push(s * s);
    }
    m * sum_sq.finish().max(0.0).sqrt()
}

fn matmul_checked(
    m: usize,
    k: usize,
    n: usize,
    a: &[f64],
    b: &[f64],
    ctx: &str,
) -> AxiomResult<Vec<f64>> {
    let mn = checked_mat_len(m, n)?;
    let mut c = vec![0.0_f64; mn];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            for j in 0..n {
                c[i * n + j] += aip * b[p * n + j];
            }
        }
    }
    ensure_finite(&c, ctx)?;
    Ok(c)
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

// ============================================================================
// 1 & 2. Non-Symmetric Sparse BiCGSTAB & ILU(0)-Preconditioned BiCGSTAB
// ============================================================================

struct Ilu0Factor<'a> {
    n: usize,
    row_ptr: &'a [usize],
    col_idx: &'a [u32],
    diag_idx: Vec<usize>,
    lu_vals: Vec<f64>,
}

impl<'a> Ilu0Factor<'a> {
    fn factorize(a: &'a CsrMatrix) -> AxiomResult<Self> {
        let n = a.nrows();
        if n == 0 || a.ncols() != n {
            return Err(inv_arg("ILU(0) requires non-empty square CSR matrix"));
        }
        ensure_csr_finite(a, "csr_ilu0_bicgstab_f64 A")?;

        let rp = a.row_ptr();
        let ci = a.col_idx();
        let mut lu_vals: Vec<f64> = a.values().iter().map(|&v| v as f64).collect();
        let a_scale = lu_vals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if !a_scale.is_finite() || a_scale <= 0.0 {
            return Err(inv_arg(
                "csr_ilu0_bicgstab_f64 matrix has zero or invalid scale",
            ));
        }

        let mut diag_idx = vec![usize::MAX; n];
        for i in 0..n {
            let start = rp[i];
            let end = rp[i + 1];
            let mut prev_col: Option<u32> = None;
            for (p, &col_u32) in ci.iter().enumerate().take(end).skip(start) {
                if let Some(prev) = prev_col {
                    if col_u32 <= prev {
                        return Err(inv_arg(
                            "csr_ilu0_bicgstab_f64 requires strictly sorted CSR column indices",
                        ));
                    }
                }
                prev_col = Some(col_u32);
                if col_u32 as usize == i {
                    diag_idx[i] = p;
                }
            }
            if diag_idx[i] == usize::MAX {
                return Err(inv_arg(
                    "csr_ilu0_bicgstab_f64 missing structural diagonal pivot in ILU(0)",
                ));
            }
        }

        let mut iw = vec![usize::MAX; n];
        for i in 0..n {
            let start = rp[i];
            let end = rp[i + 1];
            let mut row_scale = 0.0_f64;
            for p in start..end {
                row_scale = row_scale.max(lu_vals[p].abs());
                iw[ci[p] as usize] = p;
            }
            if !row_scale.is_finite() || row_scale <= 0.0 {
                return Err(inv_arg("csr_ilu0_bicgstab_f64 zero row in matrix"));
            }

            let d_i = diag_idx[i];
            for p in start..d_i {
                let k = ci[p] as usize;
                let u_kk = lu_vals[diag_idx[k]];
                let mult = lu_vals[p] / u_kk;
                if !mult.is_finite() {
                    for q_rst in start..end {
                        iw[ci[q_rst] as usize] = usize::MAX;
                    }
                    return Err(non_finite(p, "csr_ilu0_bicgstab_f64 ILU(0) multiplier"));
                }
                lu_vals[p] = mult;

                for q in (diag_idx[k] + 1)..rp[k + 1] {
                    let col_j = ci[q] as usize;
                    let pos_ij = iw[col_j];
                    if pos_ij != usize::MAX {
                        lu_vals[pos_ij] -= mult * lu_vals[q];
                        if !lu_vals[pos_ij].is_finite() {
                            for q_rst in start..end {
                                iw[ci[q_rst] as usize] = usize::MAX;
                            }
                            return Err(non_finite(
                                pos_ij,
                                "csr_ilu0_bicgstab_f64 ILU(0) elimination",
                            ));
                        }
                    }
                }
            }

            for p in start..end {
                iw[ci[p] as usize] = usize::MAX;
            }

            let u_ii = lu_vals[d_i];
            if !u_ii.is_finite() {
                return Err(non_finite(d_i, "csr_ilu0_bicgstab_f64 ILU(0) diagonal"));
            }
            let piv_tol = 1e-14 * row_scale.max(1e-15 * a_scale);
            if u_ii.abs() <= piv_tol {
                return Err(inv_arg(
                    "csr_ilu0_bicgstab_f64 zero or near-zero diagonal pivot in ILU(0)",
                ));
            }
        }

        Ok(Self {
            n,
            row_ptr: rp,
            col_idx: ci,
            diag_idx,
            lu_vals,
        })
    }

    fn solve(&self, rhs: &[f64], out: &mut [f64]) -> AxiomResult<()> {
        // Unit lower-triangular forward solve L y = rhs
        for i in 0..self.n {
            let mut sum = rhs[i];
            for p in self.row_ptr[i]..self.diag_idx[i] {
                sum -= self.lu_vals[p] * out[self.col_idx[p] as usize];
            }
            out[i] = sum;
        }
        ensure_finite(out, "csr_ilu0_bicgstab_f64 ILU(0) forward substitution")?;

        // Upper-triangular backward solve U z = y
        for i in (0..self.n).rev() {
            let mut sum = out[i];
            for p in (self.diag_idx[i] + 1)..self.row_ptr[i + 1] {
                sum -= self.lu_vals[p] * out[self.col_idx[p] as usize];
            }
            out[i] = sum / self.lu_vals[self.diag_idx[i]];
        }
        ensure_finite(out, "csr_ilu0_bicgstab_f64 ILU(0) backward substitution")?;
        Ok(())
    }
}

fn fill_shadow_vector(r: &[f64], restart_id: u64, out: &mut [f64]) {
    let mut rng = Philox4x32::new(0xB1C6_57AB_2027_0900, restart_id);
    for chunk in out.chunks_mut(4) {
        let u = rng.next_uniform_f32x4();
        for (dst, &ui) in chunk.iter_mut().zip(u.iter()) {
            *dst = 2.0 * (ui as f64) - 1.0;
        }
    }
    let r_nrm = norm2(r);
    if r_nrm > 0.0 && r_nrm.is_finite() {
        for (oi, &ri) in out.iter_mut().zip(r.iter()) {
            *oi += 0.5 * (ri / r_nrm);
        }
    }
    let nrm = norm2(out);
    if nrm > 0.0 && nrm.is_finite() {
        for oi in out.iter_mut() {
            *oi /= nrm;
        }
    } else {
        out.copy_from_slice(r);
    }
}

fn bicgstab_right_precond_core(
    a: &CsrMatrix,
    b: &[f64],
    tol: f64,
    max_iters: usize,
    precond: Option<&Ilu0Factor<'_>>,
    ctx: &str,
) -> AxiomResult<KrylovOutcome> {
    let n = a.nrows();
    if n == 0 || a.ncols() != n || b.len() != n {
        return Err(inv_arg("BiCGSTAB dimension mismatch"));
    }
    if max_iters == 0 {
        return Err(inv_arg("BiCGSTAB requires max_iters >= 1"));
    }
    ensure_scalar_finite(tol, ctx)?;
    if tol <= 0.0 {
        return Err(inv_arg("BiCGSTAB requires tol > 0.0"));
    }
    ensure_csr_finite(a, ctx)?;
    ensure_finite(b, ctx)?;

    let init_norm = norm2(b);
    ensure_scalar_finite(init_norm, ctx)?;
    if init_norm <= tol {
        return Ok(KrylovOutcome {
            x: vec![0.0_f64; n],
            iters: 0,
            residual_norm: init_norm,
        });
    }

    let a_scale = a
        .values()
        .iter()
        .map(|v| (v.abs()) as f64)
        .fold(0.0_f64, f64::max);
    if !a_scale.is_finite() || a_scale <= 0.0 {
        return Err(inv_arg("BiCGSTAB zero matrix cannot solve non-zero rhs"));
    }

    let b_scale = b.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let b_scaled: Vec<f64> = b.iter().map(|&bi| bi / b_scale).collect();
    let mut x_scaled = vec![0.0_f64; n];
    let mut r = b_scaled.clone();
    let mut r_hat = r.clone();
    let mut p = vec![0.0_f64; n];
    let mut p_hat = vec![0.0_f64; n];
    let mut v = vec![0.0_f64; n];
    let mut s = vec![0.0_f64; n];
    let mut s_hat = vec![0.0_f64; n];
    let mut t = vec![0.0_f64; n];
    let mut ax_tmp = vec![0.0_f64; n];

    let mut rho_prev = 1.0_f64;
    let mut alpha = 1.0_f64;
    let mut omega = 1.0_f64;
    let mut need_reset_p = true;
    let mut restarts = 0u64;
    let max_restarts = 6u64;
    let mut iters = 0usize;

    let mut step = 0usize;
    while step < max_iters {
        let r_norm = norm2(&r);
        ensure_scalar_finite(r_norm, ctx)?;
        if r_norm * b_scale <= tol {
            csr_spmv_f64(a, &x_scaled, &mut ax_tmp);
            ensure_finite(&ax_tmp, ctx)?;
            for i in 0..n {
                r[i] = b_scaled[i] - ax_tmp[i];
            }
            if norm2(&r) * b_scale <= tol {
                break;
            }
            r_hat.copy_from_slice(&r);
            need_reset_p = true;
        }

        let r_hat_norm = norm2(&r_hat);
        let rho_new = dot64(&r_hat, &r);
        ensure_scalar_finite(rho_new, ctx)?;
        if rho_new.abs() <= 1e-30 * r_hat_norm * norm2(&r) {
            if restarts >= max_restarts {
                return Err(inv_arg("BiCGSTAB breakdown: shadow residual orthogonal"));
            }
            restarts += 1;
            csr_spmv_f64(a, &x_scaled, &mut ax_tmp);
            ensure_finite(&ax_tmp, ctx)?;
            for i in 0..n {
                r[i] = b_scaled[i] - ax_tmp[i];
            }
            if norm2(&r) * b_scale <= tol {
                break;
            }
            fill_shadow_vector(&r, restarts, &mut r_hat);
            need_reset_p = true;
            continue;
        }

        if need_reset_p {
            p.copy_from_slice(&r);
        } else {
            let beta = (rho_new / rho_prev) * (alpha / omega);
            if !beta.is_finite() {
                if restarts >= max_restarts {
                    return Err(inv_arg("BiCGSTAB breakdown: non-finite beta"));
                }
                restarts += 1;
                fill_shadow_vector(&r, restarts, &mut r_hat);
                need_reset_p = true;
                continue;
            }
            for i in 0..n {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
            ensure_finite(&p, ctx)?;
        }

        if let Some(ilu) = precond {
            ilu.solve(&p, &mut p_hat)?;
        } else {
            p_hat.copy_from_slice(&p);
        }

        csr_spmv_f64(a, &p_hat, &mut v);
        ensure_finite(&v, ctx)?;
        let v_norm = norm2(&v);
        let phat_norm = norm2(&p_hat);
        ensure_scalar_finite(v_norm, ctx)?;
        if v_norm <= 1e-30 * a_scale * phat_norm {
            return Err(inv_arg("BiCGSTAB breakdown: singular operator (A * p = 0)"));
        }

        let rv = dot64(&r_hat, &v);
        ensure_scalar_finite(rv, ctx)?;
        if rv.abs() <= 1e-30 * norm2(&r_hat) * v_norm {
            if restarts >= max_restarts {
                return Err(inv_arg("BiCGSTAB breakdown: v^T r_hat == 0"));
            }
            restarts += 1;
            fill_shadow_vector(&r, restarts, &mut r_hat);
            need_reset_p = true;
            continue;
        }

        alpha = rho_new / rv;
        ensure_scalar_finite(alpha, ctx)?;
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        ensure_finite(&s, ctx)?;

        step += 1;
        iters = step;

        let s_norm = norm2(&s);
        ensure_scalar_finite(s_norm, ctx)?;
        if s_norm * b_scale <= tol {
            for i in 0..n {
                x_scaled[i] += alpha * p_hat[i];
            }
            ensure_finite(&x_scaled, ctx)?;
            csr_spmv_f64(a, &x_scaled, &mut ax_tmp);
            ensure_finite(&ax_tmp, ctx)?;
            for i in 0..n {
                r[i] = b_scaled[i] - ax_tmp[i];
            }
            if norm2(&r) * b_scale <= tol {
                break;
            }
            restarts += 1;
            fill_shadow_vector(&r, restarts, &mut r_hat);
            need_reset_p = true;
            continue;
        }

        if let Some(ilu) = precond {
            ilu.solve(&s, &mut s_hat)?;
        } else {
            s_hat.copy_from_slice(&s);
        }

        csr_spmv_f64(a, &s_hat, &mut t);
        ensure_finite(&t, ctx)?;
        let t_norm = norm2(&t);
        let shat_norm = norm2(&s_hat);
        ensure_scalar_finite(t_norm, ctx)?;
        if t_norm <= 1e-30 * a_scale * shat_norm {
            return Err(inv_arg("BiCGSTAB breakdown: singular operator (A * s = 0)"));
        }

        // Scale-safe omega = (t^T s) / ||t||_2^2 = (1 / ||t||_2) * ((t / ||t||_2)^T s),
        // with Sleijpen-van der Vorst minimum-angle guard preventing omega == 0 stagnation
        // on skew-symmetric / pure-imaginary-spectrum operators.
        let inv_tn = 1.0 / t_norm;
        let mut ts_acc = NeumaierSum::new();
        for (&ti, &si) in t.iter().zip(s.iter()) {
            ts_acc.push((ti * inv_tn) * si);
        }
        let ts_unit = ts_acc.finish();
        let min_proj = 1e-2 * s_norm;
        let ts_guarded = if ts_unit.abs() < min_proj {
            if ts_unit < 0.0 {
                -min_proj
            } else {
                min_proj
            }
        } else {
            ts_unit
        };
        omega = ts_guarded * inv_tn;
        ensure_scalar_finite(omega, ctx)?;

        for i in 0..n {
            x_scaled[i] += alpha * p_hat[i] + omega * s_hat[i];
            r[i] = s[i] - omega * t[i];
        }
        ensure_finite(&x_scaled, ctx)?;
        ensure_finite(&r, ctx)?;

        if norm2(&r) * b_scale <= tol {
            csr_spmv_f64(a, &x_scaled, &mut ax_tmp);
            ensure_finite(&ax_tmp, ctx)?;
            for i in 0..n {
                r[i] = b_scaled[i] - ax_tmp[i];
            }
            if norm2(&r) * b_scale <= tol {
                break;
            }
            r_hat.copy_from_slice(&r);
            need_reset_p = true;
            continue;
        }

        // Guard omega == 0 stagnation before next step's alpha / omega division
        if omega.abs() <= 1e-30 * (s_norm * inv_tn).max(1.0) {
            if restarts >= max_restarts {
                return Err(inv_arg("BiCGSTAB breakdown: omega stagnation"));
            }
            restarts += 1;
            csr_spmv_f64(a, &x_scaled, &mut ax_tmp);
            ensure_finite(&ax_tmp, ctx)?;
            for i in 0..n {
                r[i] = b_scaled[i] - ax_tmp[i];
            }
            fill_shadow_vector(&r, restarts, &mut r_hat);
            need_reset_p = true;
            continue;
        }

        rho_prev = rho_new;
        need_reset_p = false;
    }

    let x: Vec<f64> = x_scaled.iter().map(|&xi| xi * b_scale).collect();
    ensure_finite(&x, ctx)?;
    csr_spmv_f64(a, &x, &mut ax_tmp);
    ensure_finite(&ax_tmp, ctx)?;
    let exact_r: Vec<f64> = b
        .iter()
        .zip(ax_tmp.iter())
        .map(|(&bi, &axi)| bi - axi)
        .collect();
    ensure_finite(&exact_r, ctx)?;
    let res_norm = norm2(&exact_r);
    ensure_scalar_finite(res_norm, ctx)?;

    Ok(KrylovOutcome {
        x,
        iters,
        residual_norm: res_norm,
    })
}

/// van der Vorst BiCGSTAB iterative Krylov solver for general non-symmetric sparse square
/// systems `A x = b` (`tol > 0.0`, `max_iters >= 1`) with scale-free breakdown guards.
pub fn csr_bicgstab_f64(
    a: &CsrMatrix,
    b: &[f64],
    tol: f64,
    max_iters: usize,
) -> AxiomResult<KrylovOutcome> {
    bicgstab_right_precond_core(a, b, tol, max_iters, None, "csr_bicgstab_f64")
}

/// Sparsity-pattern-preserving `ILU(0)` incomplete LU factorization on the CSR graph of `a`
/// followed by right-preconditioned (`A M^{-1} y = b, x = M^{-1} y`) van der Vorst BiCGSTAB.
pub fn csr_ilu0_bicgstab_f64(
    a: &CsrMatrix,
    b: &[f64],
    tol: f64,
    max_iters: usize,
) -> AxiomResult<KrylovOutcome> {
    let n = a.nrows();
    if n == 0 || a.ncols() != n || b.len() != n {
        return Err(inv_arg("csr_ilu0_bicgstab_f64 dimension mismatch"));
    }
    if max_iters == 0 {
        return Err(inv_arg("csr_ilu0_bicgstab_f64 requires max_iters >= 1"));
    }
    ensure_scalar_finite(tol, "csr_ilu0_bicgstab_f64 tol")?;
    if tol <= 0.0 {
        return Err(inv_arg("csr_ilu0_bicgstab_f64 requires tol > 0.0"));
    }
    ensure_finite(b, "csr_ilu0_bicgstab_f64 b")?;

    let ilu = Ilu0Factor::factorize(a)?;
    bicgstab_right_precond_core(
        a,
        b,
        tol,
        max_iters,
        Some(&ilu),
        "csr_ilu0_bicgstab_f64",
    )
}

// ============================================================================
// 3. Halko-Martinsson-Tropp Randomized SVD
// ============================================================================

#[inline]
fn u32_to_open_unit_f64(w: u32) -> f64 {
    ((w as f64) + 0.5) * (1.0 / 4_294_967_296.0)
}

fn fill_philox_gaussian_f64(seed: u64, out: &mut [f64]) {
    let mut rng = Philox4x32::new(seed, 0);
    for chunk in out.chunks_mut(4) {
        let w = rng.next_u32x4();
        let u0 = u32_to_open_unit_f64(w[0]);
        let u1 = u32_to_open_unit_f64(w[1]);
        let u2 = u32_to_open_unit_f64(w[2]);
        let u3 = u32_to_open_unit_f64(w[3]);
        let r0 = (-2.0 * u0.ln()).sqrt();
        let th0 = 2.0 * PI * u1;
        let r1 = (-2.0 * u2.ln()).sqrt();
        let th1 = 2.0 * PI * u3;
        let vals = [r0 * th0.cos(), r0 * th0.sin(), r1 * th1.cos(), r1 * th1.sin()];
        for (dst, &v) in chunk.iter_mut().zip(vals.iter()) {
            *dst = v;
        }
    }
}

fn thin_qr_basis_f64(rows: usize, cols: usize, mat: &[f64]) -> AxiomResult<Vec<f64>> {
    let qr = householder_qr_f64(rows, cols, mat)?;
    let mut q_thin = vec![0.0_f64; checked_mat_len(rows, cols)?];
    for r in 0..rows {
        let src_row = &qr.q[r * rows..r * rows + cols];
        let dst_row = &mut q_thin[r * cols..(r + 1) * cols];
        dst_row.copy_from_slice(src_row);
    }
    Ok(q_thin)
}

/// Halko-Martinsson-Tropp Randomized SVD (`1 <= rank_k <= m.min(n)`):
/// uses `Philox4x32` Gaussian projection `Y = A Omega` (`l = (rank_k + oversample_p).min(m.min(n))`)
/// with `power_iters_q` stabilized subspace iterations, projects `B = Q^T A`, computes small
/// `svd_jacobi_f64`, and returns truncated `rank_k` [`SvdOutcome`].
pub fn randomized_svd_f64(
    m: usize,
    n: usize,
    a: &[f64],
    rank_k: usize,
    oversample_p: usize,
    power_iters_q: usize,
    seed: u64,
) -> AxiomResult<SvdOutcome> {
    let mn = checked_mat_len(m, n)?;
    if m == 0 || n == 0 || a.len() != mn {
        return Err(inv_arg("randomized_svd_f64 dimension mismatch"));
    }
    let min_dim = m.min(n);
    if rank_k == 0 || rank_k > min_dim {
        return Err(inv_arg(
            "randomized_svd_f64 requires 1 <= rank_k <= m.min(n)",
        ));
    }
    ensure_finite(a, "randomized_svd_f64 A")?;

    let l = rank_k.saturating_add(oversample_p).min(min_dim);
    let nl = checked_mat_len(n, l)?;
    let _ml = checked_mat_len(m, l)?;
    let mk = checked_mat_len(m, rank_k)?;
    let kn = checked_mat_len(rank_k, n)?;

    let a_scale = a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if a_scale == 0.0 {
        let mut u = vec![0.0_f64; mk];
        let mut vt = vec![0.0_f64; kn];
        for k in 0..rank_k {
            u[k * rank_k + k] = 1.0;
            vt[k * n + k] = 1.0;
        }
        return Ok(SvdOutcome {
            u,
            s: vec![0.0_f64; rank_k],
            vt,
        });
    }

    let a_scaled: Vec<f64> = a.iter().map(|&v| v / a_scale).collect();
    let mut omega = vec![0.0_f64; nl];
    fill_philox_gaussian_f64(seed, &mut omega);

    // Y = A_scaled * Omega (m x l)
    let mut y = matmul_checked(m, n, l, &a_scaled, &omega, "randomized_svd_f64 Y")?;
    let mut q = thin_qr_basis_f64(m, l, &y)?;

    // Stabilized subspace iterations: Z = A^T Q -> Q_tilde = qr(Z) -> Y = A Q_tilde -> Q = qr(Y)
    if power_iters_q > 0 {
        let mut at = vec![0.0_f64; mn];
        for i in 0..m {
            for j in 0..n {
                at[j * m + i] = a_scaled[i * n + j];
            }
        }
        for _ in 0..power_iters_q {
            let z = matmul_checked(n, m, l, &at, &q, "randomized_svd_f64 A^T Q")?;
            let q_tilde = thin_qr_basis_f64(n, l, &z)?;
            y = matmul_checked(m, n, l, &a_scaled, &q_tilde, "randomized_svd_f64 A Q_tilde")?;
            q = thin_qr_basis_f64(m, l, &y)?;
        }
    }

    // B = Q^T * A_scaled (l x n)
    let mut qt = vec![0.0_f64; l * m];
    for r in 0..m {
        for c in 0..l {
            qt[c * m + r] = q[r * l + c];
        }
    }
    let b_mat = matmul_checked(l, m, n, &qt, &a_scaled, "randomized_svd_f64 Q^T A")?;
    let svd_b = svd_jacobi_f64(l, n, &b_mat)?;

    // Truncate to rank_k: U = Q * U_B[:, 0..rank_k] (m x rank_k)
    let mut u_out = vec![0.0_f64; mk];
    for i in 0..m {
        for p in 0..l {
            let q_ip = q[i * l + p];
            for c in 0..rank_k {
                u_out[i * rank_k + c] += q_ip * svd_b.u[p * l + c];
            }
        }
    }
    let s_out: Vec<f64> = svd_b.s[..rank_k].iter().map(|&sv| sv * a_scale).collect();
    let vt_out: Vec<f64> = svd_b.vt[..kn].to_vec();

    ensure_finite(&u_out, "randomized_svd_f64 U")?;
    ensure_finite(&s_out, "randomized_svd_f64 S")?;
    ensure_finite(&vt_out, "randomized_svd_f64 Vt")?;

    Ok(SvdOutcome {
        u: u_out,
        s: s_out,
        vt: vt_out,
    })
}

// ============================================================================
// 4. De Lathauwer Higher-Order SVD (3D Tucker Decomposition)
// ============================================================================

fn left_singular_basis(m: usize, n: usize, unfolding: &[f64], rank: usize) -> AxiomResult<Vec<f64>> {
    let svd = svd_jacobi_f64(m, n, unfolding)?;
    let r_thin = m.min(n);
    let mut u_mode = vec![0.0_f64; checked_mat_len(m, rank)?];
    let copy_cols = rank.min(r_thin);
    for row in 0..m {
        for col in 0..copy_cols {
            u_mode[row * rank + col] = svd.u[row * r_thin + col];
        }
    }
    // If m > n and rank > n, complete remaining orthonormal columns via deterministic two-pass MGS
    let mut col_vec = vec![0.0_f64; m];
    for new_k in copy_cols..rank {
        let mut best_row = 0usize;
        let mut min_proj_sq = f64::INFINITY;
        for row in 0..m {
            let mut proj_sq = 0.0_f64;
            for prev in 0..new_k {
                let u_rp = u_mode[row * rank + prev];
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
                let mut dot = 0.0_f64;
                for row in 0..m {
                    dot += u_mode[row * rank + prev] * col_vec[row];
                }
                for row in 0..m {
                    col_vec[row] -= dot * u_mode[row * rank + prev];
                }
            }
        }
        let nrm = norm2(&col_vec);
        if !nrm.is_finite() || nrm <= 0.0 {
            return Err(inv_arg("hosvd_tucker_3d basis completion breakdown"));
        }
        for row in 0..m {
            u_mode[row * rank + new_k] = col_vec[row] / nrm;
        }
    }
    ensure_finite(&u_mode, "hosvd_tucker_3d factor basis")?;
    Ok(u_mode)
}

/// De Lathauwer Higher-Order SVD (3D Tucker decomposition) on `d0 x d1 x d2` tensor
/// truncated to multilinear ranks `(r0, r1, r2)` (`1 <= ri <= di`).
/// Returns `(core_g, reconstructed, rmse)` where `rmse = ||X - X_hat||_F / sqrt(d0 * d1 * d2)`.
pub fn hosvd_tucker_3d(
    d0: usize,
    d1: usize,
    d2: usize,
    tensor: &[f64],
    ranks: (usize, usize, usize),
) -> AxiomResult<(Vec<f64>, Vec<f64>, f64)> {
    let (r0, r1, r2) = ranks;
    if d0 == 0 || d1 == 0 || d2 == 0 {
        return Err(inv_arg("hosvd_tucker_3d dimensions must be >= 1"));
    }
    if r0 == 0 || r0 > d0 || r1 == 0 || r1 > d1 || r2 == 0 || r2 > d2 {
        return Err(inv_arg(
            "hosvd_tucker_3d requires 1 <= r_i <= d_i for every mode",
        ));
    }
    let numel = checked_len3(d0, d1, d2)?;
    let core_len = checked_len3(r0, r1, r2)?;
    if tensor.len() != numel {
        return Err(inv_arg("hosvd_tucker_3d tensor length mismatch"));
    }
    ensure_finite(tensor, "hosvd_tucker_3d tensor")?;

    let d12 = checked_mat_len(d1, d2)?;
    let d02 = checked_mat_len(d0, d2)?;
    let d01 = checked_mat_len(d0, d1)?;

    // Mode-1 unfolding: d0 x (d1 * d2) (identical layout to row-major d0 x d1 x d2)
    let u0 = left_singular_basis(d0, d12, tensor, r0)?;

    // Mode-2 unfolding: d1 x (d0 * d2)
    let mut x1 = vec![0.0_f64; numel];
    for i in 0..d0 {
        for j in 0..d1 {
            for k in 0..d2 {
                x1[j * d02 + (i * d2 + k)] = tensor[(i * d1 + j) * d2 + k];
            }
        }
    }
    let u1 = left_singular_basis(d1, d02, &x1, r1)?;

    // Mode-3 unfolding: d2 x (d0 * d1)
    let mut x2 = vec![0.0_f64; numel];
    for i in 0..d0 {
        for j in 0..d1 {
            for k in 0..d2 {
                x2[k * d01 + (i * d1 + j)] = tensor[(i * d1 + j) * d2 + k];
            }
        }
    }
    let u2 = left_singular_basis(d2, d01, &x2, r2)?;

    // Sequential contractions for core G = X x_1 U0^T x_2 U1^T x_3 U2^T
    let mut t1 = vec![0.0_f64; checked_len3(r0, d1, d2)?];
    for i in 0..d0 {
        for a in 0..r0 {
            let u_ia = u0[i * r0 + a];
            for jk in 0..d12 {
                t1[a * d12 + jk] += u_ia * tensor[i * d12 + jk];
            }
        }
    }
    ensure_finite(&t1, "hosvd_tucker_3d contraction 1")?;

    let mut t2 = vec![0.0_f64; checked_len3(r0, r1, d2)?];
    for a in 0..r0 {
        for j in 0..d1 {
            for b in 0..r1 {
                let u_jb = u1[j * r1 + b];
                for k in 0..d2 {
                    t2[(a * r1 + b) * d2 + k] += u_jb * t1[(a * d1 + j) * d2 + k];
                }
            }
        }
    }
    ensure_finite(&t2, "hosvd_tucker_3d contraction 2")?;

    let mut core_g = vec![0.0_f64; core_len];
    for ab in 0..(r0 * r1) {
        for k in 0..d2 {
            let v_abk = t2[ab * d2 + k];
            for c in 0..r2 {
                core_g[ab * r2 + c] += v_abk * u2[k * r2 + c];
            }
        }
    }
    ensure_finite(&core_g, "hosvd_tucker_3d core_g")?;

    // Reconstruct X_hat = G x_3 U2 x_2 U1 x_1 U0
    let mut s2 = vec![0.0_f64; checked_len3(r0, r1, d2)?];
    for ab in 0..(r0 * r1) {
        for c in 0..r2 {
            let g_abc = core_g[ab * r2 + c];
            for k in 0..d2 {
                s2[ab * d2 + k] += g_abc * u2[k * r2 + c];
            }
        }
    }
    ensure_finite(&s2, "hosvd_tucker_3d reconstruction 1")?;

    let mut s1 = vec![0.0_f64; checked_len3(r0, d1, d2)?];
    for a in 0..r0 {
        for b in 0..r1 {
            for j in 0..d1 {
                let u_jb = u1[j * r1 + b];
                for k in 0..d2 {
                    s1[(a * d1 + j) * d2 + k] += u_jb * s2[(a * r1 + b) * d2 + k];
                }
            }
        }
    }
    ensure_finite(&s1, "hosvd_tucker_3d reconstruction 2")?;

    let mut reconstructed = vec![0.0_f64; numel];
    for i in 0..d0 {
        for a in 0..r0 {
            let u_ia = u0[i * r0 + a];
            for jk in 0..d12 {
                reconstructed[i * d12 + jk] += u_ia * s1[a * d12 + jk];
            }
        }
    }
    ensure_finite(&reconstructed, "hosvd_tucker_3d reconstructed")?;

    let diff: Vec<f64> = tensor
        .iter()
        .zip(reconstructed.iter())
        .map(|(&x, &xh)| x - xh)
        .collect();
    ensure_finite(&diff, "hosvd_tucker_3d residual")?;
    let rmse = norm2(&diff) / (numel as f64).sqrt();
    ensure_scalar_finite(rmse, "hosvd_tucker_3d rmse")?;

    Ok((core_g, reconstructed, rmse))
}

// ============================================================================
// 5. Sylvester Matrix Equation Solver: A X + X B = C
// ============================================================================

/// Solves the Sylvester matrix equation `A X + X B = C` (`A: m x m`, `B: n x n`, `C: m x n`,
/// `1 <= m * n <= 256`) via the Kronecker linear system
/// `(I_n \otimes A + B^T \otimes I_m) vec(X^T) = vec(C^T)` and [`lu_solve_f64`].
pub fn sylvester_solve_f64(
    m: usize,
    a: &[f64],
    n: usize,
    b: &[f64],
    c: &[f64],
) -> AxiomResult<Vec<f64>> {
    if m == 0 || n == 0 {
        return Err(inv_arg("sylvester_solve_f64 requires m >= 1 and n >= 1"));
    }
    let mn = m
        .checked_mul(n)
        .ok_or_else(|| inv_arg("sylvester_solve_f64 m * n overflow"))?;
    if mn > 256 {
        return Err(inv_arg(
            "sylvester_solve_f64 requires 1 <= m * n <= 256 (Kronecker size cap)",
        ));
    }
    let mm = checked_mat_len(m, m)?;
    let nn = checked_mat_len(n, n)?;
    if a.len() != mm || b.len() != nn || c.len() != mn {
        return Err(inv_arg("sylvester_solve_f64 slice length mismatch"));
    }
    ensure_finite(a, "sylvester_solve_f64 A")?;
    ensure_finite(b, "sylvester_solve_f64 B")?;
    ensure_finite(c, "sylvester_solve_f64 C")?;

    let mut k_sys = vec![0.0_f64; mn * mn];
    let mut rhs = vec![0.0_f64; mn];

    // Row-major flattening of X^T (n x m) places X_{i, j} at index (j * m + i).
    // Equation (j * m + i): sum_p A_{i, p} X_{p, j} + sum_q B^T_{j, q} X_{i, q} = C_{i, j}.
    for j in 0..n {
        for i in 0..m {
            let row_idx = j * m + i;
            rhs[row_idx] = c[i * n + j];
            for p in 0..m {
                let col_idx = j * m + p;
                k_sys[row_idx * mn + col_idx] += a[i * m + p];
            }
            for q in 0..n {
                let col_idx = q * m + i;
                k_sys[row_idx * mn + col_idx] += b[q * n + j];
            }
        }
    }
    ensure_finite(&k_sys, "sylvester_solve_f64 Kronecker matrix")?;

    let (sol_xt, _) = lu_solve_f64(mn, &k_sys, &rhs)?;
    let mut x_out = vec![0.0_f64; mn];
    for i in 0..m {
        for j in 0..n {
            x_out[i * n + j] = sol_xt[j * m + i];
        }
    }
    ensure_finite(&x_out, "sylvester_solve_f64 output")?;
    Ok(x_out)
}

// ============================================================================
// 6. Box-Constrained Linear Model Predictive Control (Receding Horizon Step)
// ============================================================================

/// Box-constrained Linear Model Predictive Control (`u_i in [-u_limit, u_limit]`,
/// `u_limit > 0`, `q_diag >= 0`, `r_diag > 0`, `1 <= horizon <= 32`):
/// condenses `X = S_x x_cur + S_u U`, assembles SPD Hessian `H = S_u^T Q_bar S_u + R_bar`
/// and gradient `g = S_u^T Q_bar S_x x_cur`, and solves via [`projected_gradient_box_qp`].
#[allow(clippy::too_many_arguments)]
pub fn mpc_receding_horizon_step(
    n_state: usize,
    n_ctrl: usize,
    a: &[f64],
    b: &[f64],
    x_cur: &[f64],
    horizon: usize,
    q_diag: &[f64],
    r_diag: &[f64],
    u_limit: f64,
) -> AxiomResult<Vec<f64>> {
    if n_state == 0 || n_ctrl == 0 {
        return Err(inv_arg(
            "mpc_receding_horizon_step requires n_state >= 1 and n_ctrl >= 1",
        ));
    }
    if horizon == 0 || horizon > 32 {
        return Err(inv_arg(
            "mpc_receding_horizon_step requires 1 <= horizon <= 32",
        ));
    }
    let nn_s = checked_mat_len(n_state, n_state)?;
    let ns_nc = checked_mat_len(n_state, n_ctrl)?;
    let total_x = checked_mat_len(horizon, n_state)?;
    let total_u = checked_mat_len(horizon, n_ctrl)?;
    let sx_len = checked_mat_len(total_x, n_state)?;
    let su_len = checked_mat_len(total_x, total_u)?;
    let hh_len = checked_mat_len(total_u, total_u)?;

    if a.len() != nn_s
        || b.len() != ns_nc
        || x_cur.len() != n_state
        || q_diag.len() != n_state
        || r_diag.len() != n_ctrl
    {
        return Err(inv_arg("mpc_receding_horizon_step slice length mismatch"));
    }

    ensure_finite(a, "mpc_receding_horizon_step A")?;
    ensure_finite(b, "mpc_receding_horizon_step B")?;
    ensure_finite(x_cur, "mpc_receding_horizon_step x_cur")?;
    ensure_finite(q_diag, "mpc_receding_horizon_step q_diag")?;
    ensure_finite(r_diag, "mpc_receding_horizon_step r_diag")?;
    ensure_scalar_finite(u_limit, "mpc_receding_horizon_step u_limit")?;

    if u_limit <= 0.0 {
        return Err(inv_arg("mpc_receding_horizon_step requires u_limit > 0.0"));
    }
    if q_diag.iter().any(|&q| q < 0.0) {
        return Err(inv_arg(
            "mpc_receding_horizon_step requires q_diag[i] >= 0.0",
        ));
    }
    if r_diag.iter().any(|&r| r <= 0.0) {
        return Err(inv_arg(
            "mpc_receding_horizon_step requires r_diag[i] > 0.0",
        ));
    }

    // Powers A^k (k = 0..=horizon) and impulse blocks A^k B (k = 0..horizon)
    let mut a_pow = vec![0.0_f64; nn_s];
    for i in 0..n_state {
        a_pow[i * n_state + i] = 1.0;
    }
    let mut ab_blocks: Vec<Vec<f64>> = Vec::with_capacity(horizon);
    let mut sx = vec![0.0_f64; sx_len];

    for t in 0..horizon {
        let ab_t = matmul_checked(
            n_state,
            n_state,
            n_ctrl,
            &a_pow,
            b,
            "mpc_receding_horizon_step A^t B",
        )?;
        ab_blocks.push(ab_t);

        a_pow = matmul_checked(
            n_state,
            n_state,
            n_state,
            &a_pow,
            a,
            "mpc_receding_horizon_step A^(t+1)",
        )?;
        for r in 0..n_state {
            let dst_row = (t * n_state + r) * n_state;
            sx[dst_row..dst_row + n_state]
                .copy_from_slice(&a_pow[r * n_state..(r + 1) * n_state]);
        }
    }

    let mut su = vec![0.0_f64; su_len];
    for t in 0..horizon {
        for j in 0..=t {
            let blk = &ab_blocks[t - j];
            for r in 0..n_state {
                let row_idx = t * n_state + r;
                let col_off = j * n_ctrl;
                for c in 0..n_ctrl {
                    su[row_idx * total_u + (col_off + c)] = blk[r * n_ctrl + c];
                }
            }
        }
    }

    // Free response x_free = S_x * x_cur (length total_x)
    let x_free = matmul_checked(
        total_x,
        n_state,
        1,
        &sx,
        x_cur,
        "mpc_receding_horizon_step S_x x_cur",
    )?;

    // Build exact symmetric SPD Hessian H = S_u^T Q_bar S_u + R_bar and gradient g = S_u^T Q_bar x_free
    let mut h_mat = vec![0.0_f64; hh_len];
    let mut g_vec = vec![0.0_f64; total_u];

    for t in 0..horizon {
        for (s_idx, &q_w) in q_diag.iter().enumerate() {
            if q_w == 0.0 {
                continue;
            }
            let row = t * n_state + s_idx;
            let su_row = &su[row * total_u..(row + 1) * total_u];
            let q_xf = q_w * x_free[row];
            for i in 0..total_u {
                g_vec[i] += su_row[i] * q_xf;
                let q_sui = q_w * su_row[i];
                for j in i..total_u {
                    h_mat[i * total_u + j] += q_sui * su_row[j];
                }
            }
        }
    }
    for i in 0..total_u {
        for j in (i + 1)..total_u {
            h_mat[j * total_u + i] = h_mat[i * total_u + j];
        }
    }
    for t in 0..horizon {
        for (c, &r_w) in r_diag.iter().enumerate() {
            let idx = t * n_ctrl + c;
            h_mat[idx * total_u + idx] += r_w;
        }
    }
    ensure_finite(&h_mat, "mpc_receding_horizon_step Hessian H")?;
    ensure_finite(&g_vec, "mpc_receding_horizon_step gradient g")?;

    // Normalize (H, g) by max |H_ij| > 0 for scale-free projected-gradient convergence
    let h_scale = h_mat.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if !h_scale.is_finite() || h_scale <= 0.0 {
        return Err(inv_arg("mpc_receding_horizon_step invalid Hessian scale"));
    }
    let h_norm: Vec<f64> = h_mat.iter().map(|&v| v / h_scale).collect();
    let g_norm: Vec<f64> = g_vec.iter().map(|&v| v / h_scale).collect();
    ensure_finite(&h_norm, "mpc_receding_horizon_step H_norm")?;
    ensure_finite(&g_norm, "mpc_receding_horizon_step g_norm")?;

    let lo = vec![-u_limit; total_u];
    let hi = vec![u_limit; total_u];
    let g_nrm = norm2(&g_norm);
    ensure_scalar_finite(g_nrm, "mpc_receding_horizon_step g_nrm")?;
    if g_nrm == 0.0 {
        return Ok(vec![0.0_f64; total_u]);
    }
    let tol = (1e-10 * g_nrm).max(f64::MIN_POSITIVE);

    let mut u_opt = projected_gradient_box_qp(total_u, &h_norm, &g_norm, &lo, &hi, 4000, tol)?;
    for ui in &mut u_opt {
        *ui = ui.clamp(-u_limit, u_limit);
    }
    ensure_finite(&u_opt, "mpc_receding_horizon_step output")?;
    Ok(u_opt)
}

// ============================================================================
// 7. Julier-Uhlmann Unscented Kalman Filter (UKF) 2D Polar Radar Update
// ============================================================================

#[inline]
fn wrap_angle_pi(angle: f64) -> f64 {
    if (-PI..=PI).contains(&angle) {
        angle
    } else {
        angle.sin().atan2(angle.cos())
    }
}

/// Julier-Uhlmann Unscented Kalman Filter (UKF) measurement update for 2D Cartesian position
/// `(x, y)` observed via nonlinear polar radar `(r = hypot(x, y), theta = atan2(y, x))`.
/// Validates SPD `cov_2x2`, wraps angular residuals and circular mean across the `±pi` branch cut,
/// and returns `(post_mean, post_cov)` via the Unscented Joseph Form.
pub fn ukf_unscented_update_2d_radar(
    mean_xy: [f64; 2],
    cov_2x2: [f64; 4],
    obs_range_bearing: [f64; 2],
    r_obs_diag: [f64; 2],
) -> AxiomResult<([f64; 2], [f64; 4])> {
    ensure_finite(&mean_xy, "ukf_unscented_update_2d_radar mean_xy")?;
    ensure_finite(&cov_2x2, "ukf_unscented_update_2d_radar cov_2x2")?;
    ensure_finite(
        &obs_range_bearing,
        "ukf_unscented_update_2d_radar obs_range_bearing",
    )?;
    ensure_finite(&r_obs_diag, "ukf_unscented_update_2d_radar r_obs_diag")?;

    if obs_range_bearing[0] < 0.0 {
        return Err(inv_arg(
            "ukf_unscented_update_2d_radar requires obs_range >= 0.0",
        ));
    }
    if r_obs_diag[0] <= 0.0 || r_obs_diag[1] <= 0.0 {
        return Err(inv_arg(
            "ukf_unscented_update_2d_radar requires r_obs_diag > 0.0",
        ));
    }

    // Validates symmetric SPD prior covariance and computes lower-triangular Cholesky factor L
    let l = cholesky_decompose_f64(2, &cov_2x2)?;

    // Julier-Uhlmann Gaussian kurtosis rule for n = 2: kappa = 3 - n = 1, gamma = sqrt(3)
    let gamma = 3.0_f64.sqrt();
    let weights = [1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0];
    let c0 = [gamma * l[0], gamma * l[2]];
    let c1 = [gamma * l[1], gamma * l[3]];

    let sigmas = [
        mean_xy,
        [mean_xy[0] + c0[0], mean_xy[1] + c0[1]],
        [mean_xy[0] + c1[0], mean_xy[1] + c1[1]],
        [mean_xy[0] - c0[0], mean_xy[1] - c0[1]],
        [mean_xy[0] - c1[0], mean_xy[1] - c1[1]],
    ];
    for sp in &sigmas {
        ensure_finite(sp, "ukf_unscented_update_2d_radar sigma point")?;
    }

    let mut z_sig = [[0.0_f64; 2]; 5];
    let mut z_mean_r = 0.0_f64;
    let mut sin_sum = 0.0_f64;
    let mut cos_sum = 0.0_f64;

    for i in 0..5 {
        let r_i = sigmas[i][0].hypot(sigmas[i][1]);
        let th_i = sigmas[i][1].atan2(sigmas[i][0]);
        ensure_scalar_finite(r_i, "ukf_unscented_update_2d_radar sigma range")?;
        ensure_scalar_finite(th_i, "ukf_unscented_update_2d_radar sigma bearing")?;
        z_sig[i] = [r_i, th_i];
        z_mean_r += weights[i] * r_i;
        let (s, c) = th_i.sin_cos();
        sin_sum += weights[i] * s;
        cos_sum += weights[i] * c;
    }

    // Weighted circular mean followed by unfolded residual refinement around +-pi branch cut
    let th_base = if sin_sum.hypot(cos_sum) > 1e-12 {
        sin_sum.atan2(cos_sum)
    } else {
        z_sig[0][1]
    };
    let mut th_corr = 0.0_f64;
    for i in 0..5 {
        th_corr += weights[i] * wrap_angle_pi(z_sig[i][1] - th_base);
    }
    let z_mean_th = wrap_angle_pi(th_base + th_corr);
    ensure_scalar_finite(z_mean_r, "ukf_unscented_update_2d_radar z_mean_r")?;
    ensure_scalar_finite(z_mean_th, "ukf_unscented_update_2d_radar z_mean_th")?;

    let mut dx = [[0.0_f64; 2]; 5];
    let mut dz = [[0.0_f64; 2]; 5];
    let mut s_mat = [r_obs_diag[0], 0.0, 0.0, r_obs_diag[1]];
    let mut pxz = [0.0_f64; 4];

    for i in 0..5 {
        dx[i] = [sigmas[i][0] - mean_xy[0], sigmas[i][1] - mean_xy[1]];
        dz[i] = [z_sig[i][0] - z_mean_r, wrap_angle_pi(z_sig[i][1] - z_mean_th)];
        let w = weights[i];

        s_mat[0] += w * dz[i][0] * dz[i][0];
        s_mat[1] += w * dz[i][0] * dz[i][1];
        s_mat[3] += w * dz[i][1] * dz[i][1];

        pxz[0] += w * dx[i][0] * dz[i][0];
        pxz[1] += w * dx[i][0] * dz[i][1];
        pxz[2] += w * dx[i][1] * dz[i][0];
        pxz[3] += w * dx[i][1] * dz[i][1];
    }
    s_mat[2] = s_mat[1];
    ensure_finite(&s_mat, "ukf_unscented_update_2d_radar S")?;
    ensure_finite(&pxz, "ukf_unscented_update_2d_radar P_xz")?;

    // K = P_xz * S^{-1} => K^T = S^{-1} * P_xz^T
    let k_row0 = cholesky_solve_f64(2, &s_mat, &[pxz[0], pxz[1]])?;
    let k_row1 = cholesky_solve_f64(2, &s_mat, &[pxz[2], pxz[3]])?;
    let k_gain = [k_row0[0], k_row0[1], k_row1[0], k_row1[1]];
    ensure_finite(&k_gain, "ukf_unscented_update_2d_radar Kalman gain")?;

    let innov = [
        obs_range_bearing[0] - z_mean_r,
        wrap_angle_pi(obs_range_bearing[1] - z_mean_th),
    ];
    let post_mean = [
        mean_xy[0] + k_gain[0] * innov[0] + k_gain[1] * innov[1],
        mean_xy[1] + k_gain[2] * innov[0] + k_gain[3] * innov[1],
    ];
    ensure_finite(&post_mean, "ukf_unscented_update_2d_radar post_mean")?;

    // Unscented Joseph Form: P^+ = sum_i w_i (dx_i - K dz_i)(dx_i - K dz_i)^T + K R K^T
    let mut p00 = k_gain[0] * k_gain[0] * r_obs_diag[0] + k_gain[1] * k_gain[1] * r_obs_diag[1];
    let mut p01 = k_gain[0] * k_gain[2] * r_obs_diag[0] + k_gain[1] * k_gain[3] * r_obs_diag[1];
    let mut p11 = k_gain[2] * k_gain[2] * r_obs_diag[0] + k_gain[3] * k_gain[3] * r_obs_diag[1];

    for i in 0..5 {
        let ex0 = dx[i][0] - (k_gain[0] * dz[i][0] + k_gain[1] * dz[i][1]);
        let ex1 = dx[i][1] - (k_gain[2] * dz[i][0] + k_gain[3] * dz[i][1]);
        let w = weights[i];
        p00 += w * ex0 * ex0;
        p01 += w * ex0 * ex1;
        p11 += w * ex1 * ex1;
    }
    let post_cov = [p00, p01, p01, p11];
    ensure_finite(&post_cov, "ukf_unscented_update_2d_radar post_cov")?;

    Ok((post_mean, post_cov))
}

// ============================================================================
// 8. 2D Peaceman-Rachford Alternating Direction Implicit (ADI) Heat Solver
// ============================================================================

fn solve_const_spd_tridiag(
    diag_val: f64,
    off_val: f64,
    rhs: &[f64],
    out: &mut [f64],
    c_prime: &mut [f64],
    d_prime: &mut [f64],
) -> AxiomResult<()> {
    let n = rhs.len();
    ensure_finite(rhs, "adi_peaceman_rachford_2d_heat tridiag rhs")?;
    if !diag_val.is_finite() || diag_val <= 0.0 {
        return Err(inv_arg("adi_peaceman_rachford_2d_heat invalid diagonal"));
    }
    if n > 1 {
        c_prime[0] = off_val / diag_val;
    }
    d_prime[0] = rhs[0] / diag_val;
    for i in 1..n {
        let denom = diag_val - off_val * c_prime[i - 1];
        if !denom.is_finite() || denom <= 0.0 {
            return Err(inv_arg(
                "adi_peaceman_rachford_2d_heat singular tridiagonal pivot",
            ));
        }
        if i + 1 < n {
            c_prime[i] = off_val / denom;
        }
        d_prime[i] = (rhs[i] - off_val * d_prime[i - 1]) / denom;
    }
    out[n - 1] = d_prime[n - 1];
    for i in (0..(n - 1)).rev() {
        out[i] = d_prime[i] - c_prime[i] * out[i + 1];
    }
    ensure_finite(out, "adi_peaceman_rachford_2d_heat tridiag out")?;
    Ok(())
}

/// Unconditionally stable 2D Peaceman-Rachford Alternating Direction Implicit (ADI) solver for
/// `u_t = kappa (u_xx + u_yy)` on an `nx x ny` grid (`nx >= 3, ny >= 3`, `kappa, dx, dy, dt > 0`)
/// with homogeneous Dirichlet boundary conditions (`u = 0` on the border).
#[allow(clippy::too_many_arguments)]
pub fn adi_peaceman_rachford_2d_heat(
    nx: usize,
    ny: usize,
    u0: &[f64],
    kappa: f64,
    dx: f64,
    dy: f64,
    dt: f64,
    steps: usize,
) -> AxiomResult<Vec<f64>> {
    if nx < 3 || ny < 3 {
        return Err(inv_arg(
            "adi_peaceman_rachford_2d_heat requires nx >= 3 and ny >= 3",
        ));
    }
    let n_cells = checked_mat_len(nx, ny)?;
    if u0.len() != n_cells {
        return Err(inv_arg("adi_peaceman_rachford_2d_heat u0 length mismatch"));
    }
    ensure_finite(u0, "adi_peaceman_rachford_2d_heat u0")?;
    ensure_scalar_finite(kappa, "adi_peaceman_rachford_2d_heat kappa")?;
    ensure_scalar_finite(dx, "adi_peaceman_rachford_2d_heat dx")?;
    ensure_scalar_finite(dy, "adi_peaceman_rachford_2d_heat dy")?;
    ensure_scalar_finite(dt, "adi_peaceman_rachford_2d_heat dt")?;
    if kappa <= 0.0 || dx <= 0.0 || dy <= 0.0 || dt <= 0.0 {
        return Err(inv_arg(
            "adi_peaceman_rachford_2d_heat requires kappa, dx, dy, dt > 0.0",
        ));
    }

    let rx = (0.5 * kappa * dt) / (dx * dx);
    let ry = (0.5 * kappa * dt) / (dy * dy);
    ensure_scalar_finite(rx, "adi_peaceman_rachford_2d_heat rx")?;
    ensure_scalar_finite(ry, "adi_peaceman_rachford_2d_heat ry")?;
    ensure_scalar_finite(1.0 + 2.0 * rx, "adi_peaceman_rachford_2d_heat 1 + 2*rx")?;
    ensure_scalar_finite(1.0 + 2.0 * ry, "adi_peaceman_rachford_2d_heat 1 + 2*ry")?;

    let mut u = u0.to_vec();
    // Enforce homogeneous Dirichlet boundary u = 0 on border
    for i in 0..nx {
        u[i * ny] = 0.0;
        u[i * ny + (ny - 1)] = 0.0;
    }
    for j in 0..ny {
        u[j] = 0.0;
        u[(nx - 1) * ny + j] = 0.0;
    }

    if steps == 0 {
        return Ok(u);
    }

    let mx = nx - 2;
    let my = ny - 2;
    let mut u_star = vec![0.0_f64; n_cells];
    let mut rhs_x = vec![0.0_f64; mx];
    let mut sol_x = vec![0.0_f64; mx];
    let mut cp_x = vec![0.0_f64; mx.saturating_sub(1)];
    let mut dp_x = vec![0.0_f64; mx];

    let mut rhs_y = vec![0.0_f64; my];
    let mut sol_y = vec![0.0_f64; my];
    let mut cp_y = vec![0.0_f64; my.saturating_sub(1)];
    let mut dp_y = vec![0.0_f64; my];

    for _ in 0..steps {
        // Half-step 1: implicit in x, explicit in y -> u_star
        u_star.fill(0.0);
        for j in 1..=my {
            for i in 1..=mx {
                rhs_x[i - 1] = ry * u[i * ny + (j - 1)]
                    + (1.0 - 2.0 * ry) * u[i * ny + j]
                    + ry * u[i * ny + (j + 1)];
            }
            solve_const_spd_tridiag(
                1.0 + 2.0 * rx,
                -rx,
                &rhs_x,
                &mut sol_x,
                &mut cp_x,
                &mut dp_x,
            )?;
            for i in 1..=mx {
                u_star[i * ny + j] = sol_x[i - 1];
            }
        }

        // Half-step 2: implicit in y, explicit in x -> u
        u.fill(0.0);
        for i in 1..=mx {
            for j in 1..=my {
                rhs_y[j - 1] = rx * u_star[(i - 1) * ny + j]
                    + (1.0 - 2.0 * rx) * u_star[i * ny + j]
                    + rx * u_star[(i + 1) * ny + j];
            }
            solve_const_spd_tridiag(
                1.0 + 2.0 * ry,
                -ry,
                &rhs_y,
                &mut sol_y,
                &mut cp_y,
                &mut dp_y,
            )?;
            for j in 1..=my {
                u[i * ny + j] = sol_y[j - 1];
            }
        }
    }

    ensure_finite(&u, "adi_peaceman_rachford_2d_heat output")?;
    Ok(u)
}

// ============================================================================
// 9. 1D Fourier Pseudospectral Viscous Burgers Solver (2/3 Dealiasing + IFRK4)
// ============================================================================

fn burgers_nonlinear_rhs(
    u_hat: &[(f64, f64)],
    k_wave: &[f64],
    dealias_mask: &[bool],
    work: &mut [(f64, f64)],
    out: &mut [(f64, f64)],
) -> AxiomResult<()> {
    let n = u_hat.len();
    for m in 0..n {
        work[m] = if dealias_mask[m] {
            u_hat[m]
        } else {
            (0.0, 0.0)
        };
    }
    fft_radix2_inplace(work, true)?;
    for slot in work.iter_mut() {
        let u_phys = slot.0;
        let u_sq = u_phys * u_phys;
        if !u_sq.is_finite() {
            return Err(non_finite(
                0,
                "pseudospectral_viscous_burgers_1d u^2 overflow",
            ));
        }
        *slot = (u_sq, 0.0);
    }
    fft_radix2_inplace(work, false)?;

    // N_m(u_hat) = -0.5 * i * k_m * FFT(u^2)_m * mask_m
    for m in 0..n {
        if dealias_mask[m] {
            let half_k = 0.5 * k_wave[m];
            let (re, im) = work[m];
            let nr = half_k * im;
            let ni = -half_k * re;
            if !nr.is_finite() || !ni.is_finite() {
                return Err(non_finite(
                    m,
                    "pseudospectral_viscous_burgers_1d nonlinear derivative",
                ));
            }
            out[m] = (nr, ni);
        } else {
            out[m] = (0.0, 0.0);
        }
    }
    Ok(())
}

/// 1D periodic Viscous Burgers solver `u_t + u u_x = nu u_xx` (`u0.len()` power of 2 `>= 8`,
/// `domain_len, nu_visc, dt > 0`) using [`fft_radix2_inplace`], Orszag 2/3-rule dealiasing on
/// `0.5 * d(u^2)/dx`, and Integrating-Factor RK4 (IFRK4) time integration.
pub fn pseudospectral_viscous_burgers_1d(
    u0: &[f64],
    domain_len: f64,
    nu_visc: f64,
    dt: f64,
    steps: usize,
) -> AxiomResult<Vec<f64>> {
    let n = u0.len();
    if n < 8 || !n.is_power_of_two() {
        return Err(inv_arg(
            "pseudospectral_viscous_burgers_1d requires power-of-two length >= 8",
        ));
    }
    ensure_finite(u0, "pseudospectral_viscous_burgers_1d u0")?;
    ensure_scalar_finite(domain_len, "pseudospectral_viscous_burgers_1d domain_len")?;
    ensure_scalar_finite(nu_visc, "pseudospectral_viscous_burgers_1d nu_visc")?;
    ensure_scalar_finite(dt, "pseudospectral_viscous_burgers_1d dt")?;
    if domain_len <= 0.0 || nu_visc <= 0.0 || dt <= 0.0 {
        return Err(inv_arg(
            "pseudospectral_viscous_burgers_1d requires domain_len, nu_visc, dt > 0.0",
        ));
    }
    if steps == 0 {
        return Ok(u0.to_vec());
    }

    let base_k = 2.0 * PI / domain_len;
    ensure_scalar_finite(base_k, "pseudospectral_viscous_burgers_1d base_k")?;
    let k_cut = n / 3;
    let half_n = n / 2;

    let mut k_wave = vec![0.0_f64; n];
    let mut dealias_mask = vec![false; n];
    let mut e_half = vec![0.0_f64; n];
    let mut e_full = vec![0.0_f64; n];

    for m in 0..n {
        let m_signed: isize = if m <= half_n {
            m as isize
        } else {
            (m as isize) - (n as isize)
        };
        let m_abs = m_signed.unsigned_abs();
        let km = base_k * (m_signed as f64);
        ensure_scalar_finite(km, "pseudospectral_viscous_burgers_1d wavenumber")?;
        let decay_half = -0.5 * nu_visc * dt * (km * km);
        e_half[m] = decay_half.exp();
        e_full[m] = (2.0 * decay_half).exp();
        if m != half_n && m_abs <= k_cut {
            k_wave[m] = km;
            dealias_mask[m] = true;
        }
    }

    let mut u_hat: Vec<(f64, f64)> = u0.iter().map(|&v| (v, 0.0)).collect();
    fft_radix2_inplace(&mut u_hat, false)?;

    let mut work = vec![(0.0_f64, 0.0_f64); n];
    let mut stage_in = vec![(0.0_f64, 0.0_f64); n];
    let mut k1 = vec![(0.0_f64, 0.0_f64); n];
    let mut k2 = vec![(0.0_f64, 0.0_f64); n];
    let mut k3 = vec![(0.0_f64, 0.0_f64); n];
    let mut k4 = vec![(0.0_f64, 0.0_f64); n];

    for _ in 0..steps {
        burgers_nonlinear_rhs(&u_hat, &k_wave, &dealias_mask, &mut work, &mut k1)?;

        for m in 0..n {
            let eh = e_half[m];
            stage_in[m] = (
                eh * (u_hat[m].0 + 0.5 * dt * k1[m].0),
                eh * (u_hat[m].1 + 0.5 * dt * k1[m].1),
            );
        }
        burgers_nonlinear_rhs(&stage_in, &k_wave, &dealias_mask, &mut work, &mut k2)?;

        for m in 0..n {
            let eh = e_half[m];
            stage_in[m] = (
                eh * u_hat[m].0 + 0.5 * dt * k2[m].0,
                eh * u_hat[m].1 + 0.5 * dt * k2[m].1,
            );
        }
        burgers_nonlinear_rhs(&stage_in, &k_wave, &dealias_mask, &mut work, &mut k3)?;

        for m in 0..n {
            let ef = e_full[m];
            let eh = e_half[m];
            stage_in[m] = (
                ef * u_hat[m].0 + eh * dt * k3[m].0,
                ef * u_hat[m].1 + eh * dt * k3[m].1,
            );
        }
        burgers_nonlinear_rhs(&stage_in, &k_wave, &dealias_mask, &mut work, &mut k4)?;

        let dt6 = dt / 6.0;
        for m in 0..n {
            let ef = e_full[m];
            let eh = e_half[m];
            let nr = ef * u_hat[m].0
                + dt6 * (ef * k1[m].0 + 2.0 * eh * (k2[m].0 + k3[m].0) + k4[m].0);
            let ni = ef * u_hat[m].1
                + dt6 * (ef * k1[m].1 + 2.0 * eh * (k2[m].1 + k3[m].1) + k4[m].1);
            if !nr.is_finite() || !ni.is_finite() {
                return Err(non_finite(
                    m,
                    "pseudospectral_viscous_burgers_1d IFRK4 update",
                ));
            }
            u_hat[m] = (nr, ni);
        }
    }

    fft_radix2_inplace(&mut u_hat, true)?;
    let out: Vec<f64> = u_hat.iter().map(|&(re, _)| re).collect();
    ensure_finite(&out, "pseudospectral_viscous_burgers_1d output")?;
    Ok(out)
}

// ============================================================================
// 10. 1D Periodic Finite-Volume MUSCL + van Leer TVD Advection Solver
// ============================================================================

/// Scale-safe, division-by-zero-free van Leer harmonic slope limiter:
/// computes `phi(a / b) * b = ((r + |r|) / (1 + |r|)) * b = 2 a b / (a + b)` when `a` and `b`
/// share the same strict sign, and `0.0` otherwise.
#[inline]
fn van_leer_limited_diff(a: f64, b: f64) -> f64 {
    if (a > 0.0 && b > 0.0) || (a < 0.0 && b < 0.0) {
        let m = a.abs().max(b.abs());
        let ha = a / m;
        let hb = b / m;
        m * ((2.0 * ha * hb) / (ha + hb))
    } else {
        0.0
    }
}

/// 1D periodic finite-volume MUSCL + van Leer harmonic flux-limiter (`phi(r) = (r + |r|) / (1 + |r|)`)
/// linear advection solver (`u_t + vel_c u_x = 0`, `u0.len() >= 4`, `dx > 0`, `dt > 0`,
/// CFL `|vel_c| * dt / dx <= 1.0`), strictly preserving discrete Total Variation.
pub fn tvd_van_leer_advect_1d(
    u0: &[f64],
    vel_c: f64,
    dx: f64,
    dt: f64,
    steps: usize,
) -> AxiomResult<Vec<f64>> {
    let n = u0.len();
    if n < 4 {
        return Err(inv_arg("tvd_van_leer_advect_1d requires u0.len() >= 4"));
    }
    ensure_finite(u0, "tvd_van_leer_advect_1d u0")?;
    ensure_scalar_finite(vel_c, "tvd_van_leer_advect_1d vel_c")?;
    ensure_scalar_finite(dx, "tvd_van_leer_advect_1d dx")?;
    ensure_scalar_finite(dt, "tvd_van_leer_advect_1d dt")?;
    if dx <= 0.0 || dt <= 0.0 {
        return Err(inv_arg(
            "tvd_van_leer_advect_1d requires dx > 0.0 and dt > 0.0",
        ));
    }

    let nu = (vel_c * dt) / dx;
    let abs_nu = (vel_c.abs() * dt) / dx;
    ensure_scalar_finite(nu, "tvd_van_leer_advect_1d CFL")?;
    ensure_scalar_finite(abs_nu, "tvd_van_leer_advect_1d |CFL|")?;
    if abs_nu > 1.0 {
        return Err(inv_arg(
            "tvd_van_leer_advect_1d CFL violation: |vel_c| * dt / dx must be <= 1.0",
        ));
    }

    let mut u = u0.to_vec();
    if steps == 0 || vel_c == 0.0 {
        return Ok(u);
    }

    // Normalized interface flux f_hat_{i+1/2} = (dt / dx) * F_{i+1/2} so u_i^{n+1} = u_i - (f_hat_{i+1/2} - f_hat_{i-1/2})
    let mut flux = vec![0.0_f64; n];
    let mut u_next = vec![0.0_f64; n];
    let half_om = 0.5 * (1.0 - abs_nu);

    for _ in 0..steps {
        if vel_c > 0.0 {
            for i in 0..n {
                let im1 = if i == 0 { n - 1 } else { i - 1 };
                let ip1 = if i + 1 == n { 0 } else { i + 1 };
                let dup = u[i] - u[im1];
                let ddn = u[ip1] - u[i];
                let slope = van_leer_limited_diff(dup, ddn);
                flux[i] = nu * (u[i] + half_om * slope);
            }
        } else {
            for i in 0..n {
                let ip1 = if i + 1 == n { 0 } else { i + 1 };
                let ip2 = if ip1 + 1 == n { 0 } else { ip1 + 1 };
                let dup = u[ip2] - u[ip1];
                let ddn = u[ip1] - u[i];
                let slope = van_leer_limited_diff(dup, ddn);
                flux[i] = nu * (u[ip1] - half_om * slope);
            }
        }
        ensure_finite(&flux, "tvd_van_leer_advect_1d flux")?;

        for i in 0..n {
            let im1 = if i == 0 { n - 1 } else { i - 1 };
            u_next[i] = u[i] - (flux[i] - flux[im1]);
        }
        ensure_finite(&u_next, "tvd_van_leer_advect_1d step")?;
        core::mem::swap(&mut u, &mut u_next);
    }

    Ok(u)
}

// ============================================================================
// 11. Zhao (2005) 2D Fast Sweeping Method for the Eikonal Equation
// ============================================================================

#[inline]
fn eikonal_local_update(
    dims: (usize, usize),
    ij: (usize, usize),
    source_ij: (usize, usize),
    slowness: &[f64],
    h_grid: f64,
    t_grid: &mut [f64],
) -> AxiomResult<()> {
    let (nx, ny) = dims;
    let (i, j) = ij;
    if (i, j) == source_ij {
        return Ok(());
    }
    let a = match (i > 0, i + 1 < nx) {
        (true, true) => t_grid[(i - 1) * ny + j].min(t_grid[(i + 1) * ny + j]),
        (true, false) => t_grid[(i - 1) * ny + j],
        (false, true) => t_grid[(i + 1) * ny + j],
        (false, false) => f64::INFINITY,
    };
    let b = match (j > 0, j + 1 < ny) {
        (true, true) => t_grid[i * ny + (j - 1)].min(t_grid[i * ny + (j + 1)]),
        (true, false) => t_grid[i * ny + (j - 1)],
        (false, true) => t_grid[i * ny + (j + 1)],
        (false, false) => f64::INFINITY,
    };
    let min_ab = a.min(b);
    if !min_ab.is_finite() {
        return Ok(());
    }
    let f = slowness[i * ny + j] * h_grid;
    ensure_scalar_finite(f, "fast_sweeping_eikonal_2d s * h")?;

    let t_bar = if !a.is_finite() || !b.is_finite() || (a - b).abs() >= f {
        min_ab + f
    } else {
        let ratio = (a - b) / f;
        0.5 * (a + b) + 0.5 * f * (2.0 - ratio * ratio).max(0.0).sqrt()
    };
    ensure_scalar_finite(t_bar, "fast_sweeping_eikonal_2d candidate T")?;
    if t_bar < t_grid[i * ny + j] {
        t_grid[i * ny + j] = t_bar;
    }
    Ok(())
}

/// Zhao (2005) 4-quadrant alternating Gauss-Seidel Fast Sweeping Method solving
/// `|\nabla T(x, y)| = s(x, y)` on `nx x ny` (`nx >= 2, ny >= 2`, `slowness > 0`, `h_grid > 0`,
/// `sweeps >= 1`, `T[source_ij] = 0`).
pub fn fast_sweeping_eikonal_2d(
    nx: usize,
    ny: usize,
    slowness: &[f64],
    source_ij: (usize, usize),
    h_grid: f64,
    sweeps: usize,
) -> AxiomResult<Vec<f64>> {
    if nx < 2 || ny < 2 {
        return Err(inv_arg(
            "fast_sweeping_eikonal_2d requires nx >= 2 and ny >= 2",
        ));
    }
    if sweeps == 0 {
        return Err(inv_arg("fast_sweeping_eikonal_2d requires sweeps >= 1"));
    }
    let n_cells = checked_mat_len(nx, ny)?;
    if slowness.len() != n_cells {
        return Err(inv_arg(
            "fast_sweeping_eikonal_2d slowness length mismatch",
        ));
    }
    if source_ij.0 >= nx || source_ij.1 >= ny {
        return Err(inv_arg("fast_sweeping_eikonal_2d source_ij out of bounds"));
    }
    ensure_finite(slowness, "fast_sweeping_eikonal_2d slowness")?;
    ensure_scalar_finite(h_grid, "fast_sweeping_eikonal_2d h_grid")?;
    if h_grid <= 0.0 {
        return Err(inv_arg("fast_sweeping_eikonal_2d requires h_grid > 0.0"));
    }
    if slowness.iter().any(|&s| s <= 0.0) {
        return Err(inv_arg(
            "fast_sweeping_eikonal_2d requires slowness[k] > 0.0 everywhere",
        ));
    }

    let mut t_grid = vec![f64::INFINITY; n_cells];
    t_grid[source_ij.0 * ny + source_ij.1] = 0.0;
    let dims = (nx, ny);

    for _ in 0..sweeps {
        // Quadrant 1: i ascending, j ascending
        for i in 0..nx {
            for j in 0..ny {
                eikonal_local_update(dims, (i, j), source_ij, slowness, h_grid, &mut t_grid)?;
            }
        }
        // Quadrant 2: i descending, j ascending
        for i in (0..nx).rev() {
            for j in 0..ny {
                eikonal_local_update(dims, (i, j), source_ij, slowness, h_grid, &mut t_grid)?;
            }
        }
        // Quadrant 3: i descending, j descending
        for i in (0..nx).rev() {
            for j in (0..ny).rev() {
                eikonal_local_update(dims, (i, j), source_ij, slowness, h_grid, &mut t_grid)?;
            }
        }
        // Quadrant 4: i ascending, j descending
        for i in 0..nx {
            for j in (0..ny).rev() {
                eikonal_local_update(dims, (i, j), source_ij, slowness, h_grid, &mut t_grid)?;
            }
        }
    }

    ensure_finite(&t_grid, "fast_sweeping_eikonal_2d output")?;
    Ok(t_grid)
}

// ============================================================================
// 12. Chambolle-Pock Primal-Dual 1D ROF Total Variation Denoising
// ============================================================================

/// First-order primal-dual Chambolle-Pock ($O(1/k^2)$ strongly-convex accelerated) solver for
/// 1D Rudin-Osher-Fatemi Total Variation denoising:
/// `\min_u 0.5 ||u - f||_2^2 + lambda_tv \sum_i |u_{i+1} - u_i|`
/// (`noisy.len() >= 2`, `lambda_tv >= 0.0`, `iters >= 1`).
pub fn chambolle_pock_tv_denoise_1d(
    noisy: &[f64],
    lambda_tv: f64,
    iters: usize,
) -> AxiomResult<Vec<f64>> {
    let n = noisy.len();
    if n < 2 {
        return Err(inv_arg(
            "chambolle_pock_tv_denoise_1d requires noisy.len() >= 2",
        ));
    }
    if iters == 0 {
        return Err(inv_arg("chambolle_pock_tv_denoise_1d requires iters >= 1"));
    }
    ensure_finite(noisy, "chambolle_pock_tv_denoise_1d noisy")?;
    ensure_scalar_finite(lambda_tv, "chambolle_pock_tv_denoise_1d lambda_tv")?;
    if lambda_tv < 0.0 {
        return Err(inv_arg(
            "chambolle_pock_tv_denoise_1d requires lambda_tv >= 0.0",
        ));
    }
    if lambda_tv == 0.0 {
        return Ok(noisy.to_vec());
    }

    let mut u = noisy.to_vec();
    let mut u_bar = noisy.to_vec();
    let mut p = vec![0.0_f64; n - 1];

    // ||K||_2 < 2 => L^2 = 4; gamma = 1 for G(u) = 0.5 ||u - f||_2^2
    let mut tau = 0.5_f64;
    let mut sigma = 0.5_f64;

    for _ in 0..iters {
        // Dual ascent + L_inf box projection onto [-lambda_tv, lambda_tv]
        for i in 0..(n - 1) {
            let grad_u = u_bar[i + 1] - u_bar[i];
            p[i] = (p[i] + sigma * grad_u).clamp(-lambda_tv, lambda_tv);
        }
        ensure_finite(&p, "chambolle_pock_tv_denoise_1d dual p")?;

        let theta = 1.0 / (1.0 + 2.0 * tau).sqrt();
        let w_old = 1.0 / (1.0 + tau);
        let w_tau = tau * w_old;

        // Primal descent with overflow-safe convex combination of u and noisy
        for i in 0..n {
            let ktp_i = if i == 0 {
                -p[0]
            } else if i + 1 == n {
                p[n - 2]
            } else {
                p[i - 1] - p[i]
            };
            let u_new = w_old * u[i] + w_tau * noisy[i] - w_tau * ktp_i;
            u_bar[i] = u_new + theta * (u_new - u[i]);
            u[i] = u_new;
        }
        ensure_finite(&u, "chambolle_pock_tv_denoise_1d primal u")?;
        ensure_finite(&u_bar, "chambolle_pock_tv_denoise_1d u_bar")?;

        tau *= theta;
        sigma /= theta;
    }

    Ok(u)
}

// ============================================================================
// 13. Log-Barrier Newton Central-Path Interior-Point Inequality QP Solver
// ============================================================================

fn solve_barrier_newton_step(
    n: usize,
    m_ineq: usize,
    q_sym: &[f64],
    a_ineq: &[f64],
    slacks: &[f64],
    mu: f64,
    grad: &[f64],
) -> AxiomResult<Vec<f64>> {
    let mut hess = q_sym.to_vec();
    let mut hess_ok = true;
    for r in 0..m_ineq {
        let inv_s = 1.0 / slacks[r];
        let coeff = mu * inv_s * inv_s;
        if !coeff.is_finite() {
            hess_ok = false;
            break;
        }
        let a_row = &a_ineq[r * n..(r + 1) * n];
        for i in 0..n {
            let c_ai = coeff * a_row[i];
            for j in i..n {
                hess[i * n + j] += c_ai * a_row[j];
            }
        }
    }
    if hess_ok {
        for i in 0..n {
            for j in (i + 1)..n {
                hess[j * n + i] = hess[i * n + j];
            }
        }
        if hess.iter().all(|v| v.is_finite()) {
            let neg_grad: Vec<f64> = grad.iter().map(|&g| -g).collect();
            if let Ok(dx) = cholesky_solve_f64(n, &hess, &neg_grad) {
                return Ok(dx);
            }
        }
    }

    // Condition-safe augmented primal-dual block fallback avoiding 1/s_i^2 formation:
    // [ Q    A^T            ] [ dx ] = [ -grad ]
    // [ -A   diag(s^2 / mu) ] [ dz ]   [   0   ]
    let _ = n
        .checked_add(m_ineq)
        .ok_or_else(|| inv_arg("interior_point_ineq_qp block dimension overflow"))?;
    let mut active_rows = Vec::with_capacity(m_ineq);
    for (r, &s_r) in slacks.iter().enumerate() {
        let a_row = &a_ineq[r * n..(r + 1) * n];
        let row_max = a_row.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let d_rr = (s_r * s_r) / mu;
        if row_max == 0.0 && d_rr == 0.0 {
            continue;
        }
        active_rows.push((r, d_rr));
    }
    let eff_dim = n + active_rows.len();
    let mut eff_blk = vec![0.0_f64; checked_mat_len(eff_dim, eff_dim)?];
    let mut eff_rhs = vec![0.0_f64; eff_dim];
    for i in 0..n {
        eff_rhs[i] = -grad[i];
        for j in 0..n {
            eff_blk[i * eff_dim + j] = q_sym[i * n + j];
        }
    }
    for (k, &(r, d_rr)) in active_rows.iter().enumerate() {
        let row_idx = n + k;
        let a_row = &a_ineq[r * n..(r + 1) * n];
        for j in 0..n {
            eff_blk[j * eff_dim + row_idx] = a_row[j];
            eff_blk[row_idx * eff_dim + j] = -a_row[j];
        }
        eff_blk[row_idx * eff_dim + row_idx] = d_rr;
    }
    ensure_finite(&eff_blk, "interior_point_ineq_qp block matrix")?;
    let (sol, _) = lu_solve_f64(eff_dim, &eff_blk, &eff_rhs)?;
    Ok(sol[..n].to_vec())
}

/// Log-barrier Newton central-path solver for `\min 0.5 x^T Q x + c^T x` subject to `A x < b`:
/// validates symmetric SPD `Q` ([`cholesky_decompose_f64`]) and strict feasibility `b - A x0 > 0`,
/// running barrier continuation `mu` down to `<= 1e-8` with damped backtracking line search
/// maintaining strict feasibility `A x < b` at every iterate.
pub fn interior_point_ineq_qp(
    n: usize,
    m_ineq: usize,
    q_spd: &[f64],
    c_lin: &[f64],
    a_ineq: &[f64],
    b_ineq: &[f64],
    x0_strict: &[f64],
) -> AxiomResult<Vec<f64>> {
    if n == 0 || m_ineq == 0 {
        return Err(inv_arg(
            "interior_point_ineq_qp requires n >= 1 and m_ineq >= 1",
        ));
    }
    let nn = checked_mat_len(n, n)?;
    let mn = checked_mat_len(m_ineq, n)?;
    if q_spd.len() != nn
        || c_lin.len() != n
        || a_ineq.len() != mn
        || b_ineq.len() != m_ineq
        || x0_strict.len() != n
    {
        return Err(inv_arg("interior_point_ineq_qp dimension mismatch"));
    }
    ensure_finite(q_spd, "interior_point_ineq_qp Q")?;
    ensure_finite(c_lin, "interior_point_ineq_qp c")?;
    ensure_finite(a_ineq, "interior_point_ineq_qp A")?;
    ensure_finite(b_ineq, "interior_point_ineq_qp b")?;
    ensure_finite(x0_strict, "interior_point_ineq_qp x0")?;

    let _ = cholesky_decompose_f64(n, q_spd)?;

    let mut q_sym = vec![0.0_f64; nn];
    for i in 0..n {
        for j in 0..n {
            q_sym[i * n + j] = 0.5 * (q_spd[i * n + j] + q_spd[j * n + i]);
        }
    }

    let mut x = x0_strict.to_vec();
    let mut slacks = vec![0.0_f64; m_ineq];
    for r in 0..m_ineq {
        let a_row = &a_ineq[r * n..(r + 1) * n];
        let ax_r = dot64(a_row, &x);
        ensure_scalar_finite(ax_r, "interior_point_ineq_qp A x0")?;
        let s_r = b_ineq[r] - ax_r;
        ensure_scalar_finite(s_r, "interior_point_ineq_qp b - A x0")?;
        let scale_r = b_ineq[r].abs().max(ax_r.abs());
        if s_r <= 0.0 || s_r <= 1e-15 * scale_r {
            return Err(inv_arg(
                "interior_point_ineq_qp requires strictly feasible x0_strict (A x0 < b)",
            ));
        }
        slacks[r] = s_r;
    }

    let mut qx = vec![0.0_f64; n];
    let mut qd = vec![0.0_f64; n];
    let mut grad_obj = vec![0.0_f64; n];
    let mut grad = vec![0.0_f64; n];
    let mut ad = vec![0.0_f64; m_ineq];
    let mut x_trial = vec![0.0_f64; n];
    let mut slacks_trial = vec![0.0_f64; m_ineq];

    let mu_final = (1e-8 / (m_ineq as f64)).max(1e-10);
    let mut mu = 1.0_f64;

    loop {
        for _newton_it in 0..45 {
            for i in 0..n {
                qx[i] = dot64(&q_sym[i * n..(i + 1) * n], &x);
                grad_obj[i] = qx[i] + c_lin[i];
                grad[i] = grad_obj[i];
            }
            for r in 0..m_ineq {
                let inv_s = mu / slacks[r];
                ensure_scalar_finite(inv_s, "interior_point_ineq_qp mu / slack")?;
                let a_row = &a_ineq[r * n..(r + 1) * n];
                for i in 0..n {
                    grad[i] += inv_s * a_row[i];
                }
            }
            ensure_finite(&grad, "interior_point_ineq_qp barrier grad")?;

            let grad_norm = norm2(&grad);
            let obj_g_norm = norm2(&grad_obj).max(1.0);
            if grad_norm <= 1e-11 * obj_g_norm {
                break;
            }

            let d = solve_barrier_newton_step(n, m_ineq, &q_sym, a_ineq, &slacks, mu, &grad)?;
            ensure_finite(&d, "interior_point_ineq_qp Newton direction")?;

            let g_dot_d = dot64(&grad, &d);
            ensure_scalar_finite(g_dot_d, "interior_point_ineq_qp g^T d")?;
            if g_dot_d >= 0.0 {
                break;
            }
            let newton_dec_sq = -g_dot_d;
            if 0.5 * newton_dec_sq <= 1e-12 * mu.max(1e-6) {
                // Take one final damped step if strictly feasible, then exit stage
            }

            // Compute A * d and maximum fraction-to-the-boundary step alpha_max
            let mut alpha = 1.0_f64;
            for r in 0..m_ineq {
                let ad_r = dot64(&a_ineq[r * n..(r + 1) * n], &d);
                ensure_scalar_finite(ad_r, "interior_point_ineq_qp A d")?;
                ad[r] = ad_r;
                if ad_r > 0.0 {
                    let ratio = 0.99 * (slacks[r] / ad_r);
                    if ratio < alpha {
                        alpha = ratio;
                    }
                }
            }
            if alpha <= 0.0 || !alpha.is_finite() {
                break;
            }

            for i in 0..n {
                qd[i] = dot64(&q_sym[i * n..(i + 1) * n], &d);
            }
            ensure_finite(&qd, "interior_point_ineq_qp Q d")?;
            let go_d = dot64(&grad_obj, &d);
            let d_qd = dot64(&d, &qd);
            ensure_scalar_finite(go_d, "interior_point_ineq_qp grad_obj^T d")?;
            ensure_scalar_finite(d_qd, "interior_point_ineq_qp d^T Q d")?;

            let mut accepted = false;
            for _ls in 0..45 {
                let mut strictly_feasible = true;
                for i in 0..n {
                    x_trial[i] = x[i] + alpha * d[i];
                    if !x_trial[i].is_finite() {
                        strictly_feasible = false;
                        break;
                    }
                }
                if strictly_feasible {
                    for r in 0..m_ineq {
                        let s_tr = b_ineq[r] - dot64(&a_ineq[r * n..(r + 1) * n], &x_trial);
                        if !s_tr.is_finite() || s_tr <= 0.0 {
                            strictly_feasible = false;
                            break;
                        }
                        slacks_trial[r] = s_tr;
                    }
                }
                if strictly_feasible {
                    // Cancellation-free barrier difference phi(x + alpha d) - phi(x)
                    let mut log_term = NeumaierSum::new();
                    let mut log_ok = true;
                    for r in 0..m_ineq {
                        let rel = -alpha * (ad[r] / slacks[r]);
                        let lp = if rel.abs() < 0.5 && rel > -1.0 {
                            rel.ln_1p()
                        } else {
                            (slacks_trial[r] / slacks[r]).ln()
                        };
                        if !lp.is_finite() {
                            log_ok = false;
                            break;
                        }
                        log_term.push(lp);
                    }
                    if log_ok {
                        let dphi = alpha * go_d + 0.5 * alpha * alpha * d_qd - mu * log_term.finish();
                        if dphi.is_finite() && dphi <= 1e-4 * alpha * g_dot_d {
                            accepted = true;
                            break;
                        }
                    }
                }
                alpha *= 0.5;
            }

            if !accepted {
                break;
            }

            x.copy_from_slice(&x_trial);
            slacks.copy_from_slice(&slacks_trial);

            if 0.5 * newton_dec_sq <= 1e-12 * mu.max(1e-6) {
                break;
            }
        }

        if mu <= mu_final {
            break;
        }
        mu = (mu * 0.1).max(mu_final);
    }

    ensure_finite(&x, "interior_point_ineq_qp output")?;
    for r in 0..m_ineq {
        let s_r = b_ineq[r] - dot64(&a_ineq[r * n..(r + 1) * n], &x);
        if !s_r.is_finite() || s_r <= 0.0 {
            return Err(inv_arg(
                "interior_point_ineq_qp lost strict feasibility A x < b",
            ));
        }
    }
    Ok(x)
}

// ============================================================================
// 14. Golub-Welsch Gauss-Legendre Quadrature Nodes & Weights
// ============================================================================

/// Golub-Welsch algorithm (`1 <= n_pts <= 128`): forms the symmetric tridiagonal Jacobi matrix
/// with off-diagonals `\beta_k = k / \sqrt{4 k^2 - 1}`, diagonalizes via [`jacobi_symmetric_eigen_f64`],
/// sorts nodes ascending in `(-1, 1)`, and computes weights `w_i = 2 * v_{0, i}^2`.
pub fn golub_welsch_gauss_legendre(n_pts: usize) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    if n_pts == 0 || n_pts > 128 {
        return Err(inv_arg(
            "golub_welsch_gauss_legendre requires 1 <= n_pts <= 128",
        ));
    }
    if n_pts == 1 {
        return Ok((vec![0.0_f64], vec![2.0_f64]));
    }

    let mut j_mat = vec![0.0_f64; n_pts * n_pts];
    for k in 1..n_pts {
        let kf = k as f64;
        let beta = kf / (4.0 * kf * kf - 1.0).sqrt();
        j_mat[(k - 1) * n_pts + k] = beta;
        j_mat[k * n_pts + (k - 1)] = beta;
    }

    let eig = jacobi_symmetric_eigen_f64(n_pts, &j_mat, 100)?;
    let mut pairs: Vec<(f64, f64)> = (0..n_pts)
        .map(|col| {
            let x_i = eig.eigenvalues[col];
            let v0 = eig.eigenvectors[col];
            let w_i = 2.0 * v0 * v0;
            (x_i, w_i)
        })
        .collect();

    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut nodes = Vec::with_capacity(n_pts);
    let mut weights = Vec::with_capacity(n_pts);
    for (x_i, w_i) in pairs {
        ensure_scalar_finite(x_i, "golub_welsch_gauss_legendre node")?;
        ensure_scalar_finite(w_i, "golub_welsch_gauss_legendre weight")?;
        if x_i <= -1.0 || x_i >= 1.0 || w_i <= 0.0 {
            return Err(inv_arg(
                "golub_welsch_gauss_legendre node/weight out of domain (-1, 1)",
            ));
        }
        nodes.push(x_i);
        weights.push(w_i);
    }

    Ok((nodes, weights))
}

// ============================================================================
// 15. Wynn's Epsilon-Algorithm Sequence Accelerator
// ============================================================================

/// Wynn's `\varepsilon`-algorithm sequence accelerator (`partial_sums.len() >= 3`),
/// returning the latest estimate from the highest even column with projective cross-rule
/// stagnation guards (`|\varepsilon_{k}^{(m+1)} - \varepsilon_{k}^{(m)}| < 1e-30`).
pub fn wynn_epsilon_accelerate(partial_sums: &[f64]) -> AxiomResult<f64> {
    let n = partial_sums.len();
    if n < 3 {
        return Err(inv_arg(
            "wynn_epsilon_accelerate requires partial_sums.len() >= 3",
        ));
    }
    ensure_finite(partial_sums, "wynn_epsilon_accelerate partial_sums")?;

    let s_base = partial_sums[0];
    let mut max_delta = 0.0_f64;
    for &s in partial_sums.iter().skip(1) {
        let d = (s - s_base).abs();
        ensure_scalar_finite(d, "wynn_epsilon_accelerate delta")?;
        if d > max_delta {
            max_delta = d;
        }
    }
    if max_delta == 0.0 {
        return Ok(s_base);
    }

    // Shift & normalize partial sums to O(1) so the 1e-30 stagnation threshold is scale-free.
    // Represent projective infinity (1 / 0) in odd auxiliary columns as `None`.
    let mut col_prev: Vec<Option<f64>> = vec![Some(0.0); n + 1];
    let mut col_curr: Vec<Option<f64>> = partial_sums
        .iter()
        .map(|&s| Some((s - s_base) / max_delta))
        .collect();
    let mut best_even = col_curr[n - 1].unwrap_or(0.0);

    for k in 0..(n - 1) {
        let next_len = n - 1 - k;
        let next_is_even = (k + 1) % 2 == 0;
        let mut col_next: Vec<Option<f64>> = Vec::with_capacity(next_len);

        for m in 0..next_len {
            let base_val = col_prev[m + 1];
            let entry = match (col_curr[m + 1], col_curr[m]) {
                (Some(a), Some(b)) => {
                    let diff = a - b;
                    if !diff.is_finite() || diff.abs() < 1e-30 {
                        if next_is_even {
                            base_val
                        } else {
                            None
                        }
                    } else {
                        let inv = 1.0 / diff;
                        match base_val {
                            Some(bv) if (bv + inv).is_finite() => Some(bv + inv),
                            _ => {
                                if next_is_even {
                                    base_val
                                } else {
                                    None
                                }
                            }
                        }
                    }
                }
                // 1 / (Inf - finite) == 0 and 1 / (finite - Inf) == 0 on the projective cross-rule
                (None, Some(_)) | (Some(_), None) => base_val,
                (None, None) => {
                    if next_is_even {
                        base_val
                    } else {
                        None
                    }
                }
            };
            col_next.push(entry);
        }

        if next_is_even {
            if let Some(Some(v)) = col_next.last().copied() {
                if v.is_finite() {
                    best_even = v;
                }
            }
        }

        col_prev = col_curr;
        col_curr = col_next;
    }

    let out = s_base + max_delta * best_even;
    ensure_scalar_finite(out, "wynn_epsilon_accelerate output")?;
    Ok(out)
}

// ============================================================================
// 16. Yoshida (1990) 4th-Order Triple-Verlet Symplectic Integrator
// ============================================================================

fn eval_force_checked<F>(d: usize, q: &[f64], force_fn: &F) -> AxiomResult<Vec<f64>>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    let f = force_fn(q);
    if f.len() != d {
        return Err(AxiomError::ShapeMismatch {
            expected: vec![d],
            actual: vec![f.len()],
        });
    }
    ensure_finite(&f, "yoshida_4th_order_symplectic force_fn output")?;
    Ok(f)
}

/// Yoshida (1990) 4th-order triple-Verlet symplectic Hamiltonian integrator
/// (`w1 = 1 / (2 - 2^{1/3})`, `w0 = 1 - 2 w1`, `mass > 0`, `dt > 0`),
/// validating `force_fn` output length and finiteness at every substep.
pub fn yoshida_4th_order_symplectic<F>(
    q0: &[f64],
    p0: &[f64],
    mass: f64,
    dt: f64,
    steps: usize,
    force_fn: F,
) -> AxiomResult<(Vec<f64>, Vec<f64>)>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    let d = q0.len();
    if d == 0 || p0.len() != d {
        return Err(inv_arg(
            "yoshida_4th_order_symplectic requires non-empty q0 and q0.len() == p0.len()",
        ));
    }
    ensure_finite(q0, "yoshida_4th_order_symplectic q0")?;
    ensure_finite(p0, "yoshida_4th_order_symplectic p0")?;
    ensure_scalar_finite(mass, "yoshida_4th_order_symplectic mass")?;
    ensure_scalar_finite(dt, "yoshida_4th_order_symplectic dt")?;
    if mass <= 0.0 || dt <= 0.0 {
        return Err(inv_arg(
            "yoshida_4th_order_symplectic requires mass > 0.0 and dt > 0.0",
        ));
    }

    let w1 = 1.0 / (2.0 - 2.0_f64.cbrt());
    let w0 = 1.0 - 2.0 * w1;
    let sub_dts = [w1 * dt, w0 * dt, w1 * dt];
    for &tau in &sub_dts {
        ensure_scalar_finite(tau, "yoshida_4th_order_symplectic substep dt")?;
        ensure_scalar_finite(tau / mass, "yoshida_4th_order_symplectic substep dt / mass")?;
    }

    let mut q = q0.to_vec();
    let mut p = p0.to_vec();
    let mut force = eval_force_checked(d, &q, &force_fn)?;

    for _ in 0..steps {
        for &tau in &sub_dts {
            let half_tau = 0.5 * tau;
            let tau_inv_m = tau / mass;

            for (pi, &fi) in p.iter_mut().zip(force.iter()) {
                *pi += half_tau * fi;
            }
            ensure_finite(&p, "yoshida_4th_order_symplectic half-step momentum")?;

            for (qi, &pi) in q.iter_mut().zip(p.iter()) {
                *qi += tau_inv_m * pi;
            }
            ensure_finite(&q, "yoshida_4th_order_symplectic substep position")?;

            force = eval_force_checked(d, &q, &force_fn)?;

            for (pi, &fi) in p.iter_mut().zip(force.iter()) {
                *pi += half_tau * fi;
            }
            ensure_finite(&p, "yoshida_4th_order_symplectic substep momentum")?;
        }
    }

    Ok((q, p))
}

// ============================================================================
// 17. Kabsch 3D Rigid-Body Procrustes Alignment (Strictly in SO(3))
// ============================================================================

#[inline]
fn det3x3(m: &[f64; 9]) -> f64 {
    m[0] * (m[4] * m[8] - m[5] * m[7])
        - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

/// Kabsch optimal 3D rigid-body alignment (`src_pts.len() == dst_pts.len() >= 3`) minimizing
/// `\sqrt{\frac{1}{N} \sum_k ||(R p_k + t) - q_k||_2^2}` over `R \in SO(3)` (`det(R) = +1` strictly)
/// and `t \in \mathbb{R}^3`. Returns `(rot_3x3_row_major, translation_xyz, aligned_rmsd)`.
pub fn kabsch_procrustes_align_3d(
    src_pts: &[[f64; 3]],
    dst_pts: &[[f64; 3]],
) -> AxiomResult<([f64; 9], [f64; 3], f64)> {
    let n = src_pts.len();
    if n < 3 || dst_pts.len() != n {
        return Err(inv_arg(
            "kabsch_procrustes_align_3d requires src_pts.len() == dst_pts.len() >= 3",
        ));
    }
    let _ = checked_mat_len(n, 3)?;

    let mut sum_p = [NeumaierSum::new(), NeumaierSum::new(), NeumaierSum::new()];
    let mut sum_q = [NeumaierSum::new(), NeumaierSum::new(), NeumaierSum::new()];

    for (k, (p, q)) in src_pts.iter().zip(dst_pts.iter()).enumerate() {
        for c in 0..3 {
            if !p[c].is_finite() {
                return Err(non_finite(
                    k * 3 + c,
                    "kabsch_procrustes_align_3d src_pts",
                ));
            }
            if !q[c].is_finite() {
                return Err(non_finite(
                    k * 3 + c,
                    "kabsch_procrustes_align_3d dst_pts",
                ));
            }
            sum_p[c].push(p[c]);
            sum_q[c].push(q[c]);
        }
    }

    let inv_n = 1.0 / (n as f64);
    let c_src = [
        sum_p[0].finish() * inv_n,
        sum_p[1].finish() * inv_n,
        sum_p[2].finish() * inv_n,
    ];
    let c_dst = [
        sum_q[0].finish() * inv_n,
        sum_q[1].finish() * inv_n,
        sum_q[2].finish() * inv_n,
    ];
    ensure_finite(&c_src, "kabsch_procrustes_align_3d src centroid")?;
    ensure_finite(&c_dst, "kabsch_procrustes_align_3d dst centroid")?;

    let mut scale_p = 0.0_f64;
    let mut scale_q = 0.0_f64;
    for (p, q) in src_pts.iter().zip(dst_pts.iter()) {
        for c in 0..3 {
            let dp = (p[c] - c_src[c]).abs();
            let dq = (q[c] - c_dst[c]).abs();
            ensure_scalar_finite(dp, "kabsch_procrustes_align_3d centered src")?;
            ensure_scalar_finite(dq, "kabsch_procrustes_align_3d centered dst")?;
            scale_p = scale_p.max(dp);
            scale_q = scale_q.max(dq);
        }
    }

    let rot = if scale_p == 0.0 || scale_q == 0.0 {
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    } else {
        let mut h_acc = [
            NeumaierSum::new(),
            NeumaierSum::new(),
            NeumaierSum::new(),
            NeumaierSum::new(),
            NeumaierSum::new(),
            NeumaierSum::new(),
            NeumaierSum::new(),
            NeumaierSum::new(),
            NeumaierSum::new(),
        ];
        for (p, q) in src_pts.iter().zip(dst_pts.iter()) {
            let hp = [
                (p[0] - c_src[0]) / scale_p,
                (p[1] - c_src[1]) / scale_p,
                (p[2] - c_src[2]) / scale_p,
            ];
            let hq = [
                (q[0] - c_dst[0]) / scale_q,
                (q[1] - c_dst[1]) / scale_q,
                (q[2] - c_dst[2]) / scale_q,
            ];
            for i in 0..3 {
                for j in 0..3 {
                    h_acc[i * 3 + j].push(hp[i] * hq[j]);
                }
            }
        }
        let h_mat: [f64; 9] = core::array::from_fn(|idx| h_acc[idx].finish());
        ensure_finite(&h_mat, "kabsch_procrustes_align_3d cross-covariance H")?;

        let svd = svd_jacobi_f64(3, 3, &h_mat)?;

        // Candidate R_0 = V * U^T; since svd.vt is V^T, V_{i, k} = svd.vt[k * 3 + i]
        let mut r_cand = [0.0_f64; 9];
        for i in 0..3 {
            for j in 0..3 {
                r_cand[i * 3 + j] = svd.vt[i] * svd.u[j * 3]
                    + svd.vt[3 + i] * svd.u[j * 3 + 1]
                    + svd.vt[6 + i] * svd.u[j * 3 + 2];
            }
        }
        let d_sign = if det3x3(&r_cand) < 0.0 { -1.0 } else { 1.0 };

        let mut r_so3 = [0.0_f64; 9];
        for i in 0..3 {
            for j in 0..3 {
                r_so3[i * 3 + j] = svd.vt[i] * svd.u[j * 3]
                    + svd.vt[3 + i] * svd.u[j * 3 + 1]
                    + d_sign * svd.vt[6 + i] * svd.u[j * 3 + 2];
            }
        }
        r_so3
    };
    ensure_finite(&rot, "kabsch_procrustes_align_3d rotation")?;

    let trans = [
        c_dst[0] - (rot[0] * c_src[0] + rot[1] * c_src[1] + rot[2] * c_src[2]),
        c_dst[1] - (rot[3] * c_src[0] + rot[4] * c_src[1] + rot[5] * c_src[2]),
        c_dst[2] - (rot[6] * c_src[0] + rot[7] * c_src[1] + rot[8] * c_src[2]),
    ];
    ensure_finite(&trans, "kabsch_procrustes_align_3d translation")?;

    let mut errs = Vec::with_capacity(n * 3);
    for (p, q) in src_pts.iter().zip(dst_pts.iter()) {
        let rx = rot[0] * p[0] + rot[1] * p[1] + rot[2] * p[2] + trans[0];
        let ry = rot[3] * p[0] + rot[4] * p[1] + rot[5] * p[2] + trans[1];
        let rz = rot[6] * p[0] + rot[7] * p[1] + rot[8] * p[2] + trans[2];
        errs.push(rx - q[0]);
        errs.push(ry - q[1]);
        errs.push(rz - q[2]);
    }
    ensure_finite(&errs, "kabsch_procrustes_align_3d residuals")?;
    let rmsd = norm2(&errs) / (n as f64).sqrt();
    ensure_scalar_finite(rmsd, "kabsch_procrustes_align_3d rmsd")?;

    Ok((rot, trans, rmsd))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::CooMatrix;

    fn build_2d_convection_diffusion_csr(grid_m: usize, peclet: f32) -> CsrMatrix {
        let n = grid_m * grid_m;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for ix in 0..grid_m {
            for iy in 0..grid_m {
                let r = (ix * grid_m + iy) as u32;
                rows.push(r);
                cols.push(r);
                vals.push(4.0 + peclet);
                if ix > 0 {
                    rows.push(r);
                    cols.push(((ix - 1) * grid_m + iy) as u32);
                    vals.push(-1.0 - 0.6 * peclet);
                }
                if ix + 1 < grid_m {
                    rows.push(r);
                    cols.push(((ix + 1) * grid_m + iy) as u32);
                    vals.push(-1.0 + 0.1 * peclet);
                }
                if iy > 0 {
                    rows.push(r);
                    cols.push((ix * grid_m + (iy - 1)) as u32);
                    vals.push(-1.0 - 0.5 * peclet);
                }
                if iy + 1 < grid_m {
                    rows.push(r);
                    cols.push((ix * grid_m + (iy + 1)) as u32);
                    vals.push(-1.0 + 0.15 * peclet);
                }
            }
        }
        CooMatrix::new(n, n, rows, cols, vals)
            .unwrap()
            .to_csr_radix()
    }

    #[test]
    fn bicgstab_and_ilu0_bicgstab_solve_nonsymmetric_convection_diffusion_and_guard_breakdown() {
        let csr = build_2d_convection_diffusion_csr(12, 1.5);
        let n = csr.nrows();
        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() + 1.0).collect();
        let mut b = vec![0.0_f64; n];
        csr_spmv_f64(&csr, &x_true, &mut b);

        let unpre = csr_bicgstab_f64(&csr, &b, 1e-10, 400).unwrap();
        let pre = csr_ilu0_bicgstab_f64(&csr, &b, 1e-10, 400).unwrap();

        assert!(unpre.residual_norm <= 1e-10);
        assert!(pre.residual_norm <= 1e-10);
        assert!(
            pre.iters * 2 < unpre.iters,
            "expected ILU(0)-BiCGSTAB ({}) to converge in < half iterations of BiCGSTAB ({})",
            pre.iters,
            unpre.iters
        );
        for i in 0..n {
            assert!((pre.x[i] - x_true[i]).abs() < 1e-8);
            assert!((unpre.x[i] - x_true[i]).abs() < 1e-8);
        }

        // Skew-symmetric + weak diagonal matrix where r0^T A r0 ~ 0 triggers shadow restart without NaN
        let skew = CooMatrix::new(
            2,
            2,
            vec![0, 1],
            vec![1, 0],
            vec![1.0, -1.0],
        )
        .unwrap()
        .to_csr_radix();
        let skew_sol = csr_bicgstab_f64(&skew, &[2.0, -3.0], 1e-12, 50).unwrap();
        assert!((skew_sol.x[0] - 3.0).abs() < 1e-10);
        assert!((skew_sol.x[1] - 2.0).abs() < 1e-10);

        // ILU(0) rejects missing/zero diagonal pivot
        assert!(csr_ilu0_bicgstab_f64(&skew, &[2.0, -3.0], 1e-10, 50).is_err());

        // Adversarial validation
        assert!(csr_bicgstab_f64(&csr, &b, 0.0, 10).is_err());
        assert!(csr_bicgstab_f64(&csr, &b, -1e-6, 10).is_err());
        assert!(csr_bicgstab_f64(&csr, &b, f64::NAN, 10).is_err());
        assert!(csr_bicgstab_f64(&csr, &b, 1e-8, 0).is_err());
        assert!(csr_bicgstab_f64(&csr, &[1.0], 1e-8, 10).is_err());

        let zero_csr = CooMatrix::new(2, 2, vec![], vec![], vec![])
            .unwrap()
            .to_csr_radix();
        assert!(csr_bicgstab_f64(&zero_csr, &[1.0, 2.0], 1e-8, 10).is_err());
    }

    #[test]
    fn randomized_svd_recovers_low_rank_spectrum_and_scale_extremes() {
        let m = 24usize;
        let n = 18usize;
        let true_rank = 3usize;
        let mut a = vec![0.0_f64; m * n];
        let weights = [15.0, 6.5, 2.25];
        for (r, &w_r) in weights.iter().enumerate() {
            for i in 0..m {
                let ui = (((i + 1) * (r + 2)) as f64 * 0.31).sin();
                for j in 0..n {
                    let vj = (((j + 1) * (r + 3)) as f64 * 0.29).cos();
                    a[i * n + j] += w_r * ui * vj;
                }
            }
        }

        let exact = svd_jacobi_f64(m, n, &a).unwrap();
        let rsvd = randomized_svd_f64(m, n, &a, true_rank, 5, 3, 42).unwrap();
        assert_eq!(rsvd.u.len(), m * true_rank);
        assert_eq!(rsvd.s.len(), true_rank);
        assert_eq!(rsvd.vt.len(), true_rank * n);

        for k in 0..3 {
            assert!(
                (rsvd.s[k] - exact.s[k]).abs() < 1e-10,
                "s[{k}] mismatch: {} vs {}",
                rsvd.s[k],
                exact.s[k]
            );
        }

        // Verify reconstruction A_hat = U * diag(S) * Vt matches A to machine precision
        for i in 0..m {
            for j in 0..n {
                let mut rec = 0.0_f64;
                for k in 0..3 {
                    rec += rsvd.u[i * 3 + k] * rsvd.s[k] * rsvd.vt[k * n + j];
                }
                assert!((rec - a[i * n + j]).abs() < 1e-10);
            }
        }

        // Scale invariance at 1e180 without overflow
        let a_huge: Vec<f64> = a.iter().map(|&v| v * 1e180).collect();
        let rsvd_huge = randomized_svd_f64(m, n, &a_huge, 3, 4, 2, 7).unwrap();
        assert!((rsvd_huge.s[0] / 1e180 - exact.s[0]).abs() < 1e-10);

        // Adversarial checks
        assert!(randomized_svd_f64(m, n, &a, 0, 2, 1, 1).is_err());
        assert!(randomized_svd_f64(m, n, &a, 19, 2, 1, 1).is_err());
        assert!(randomized_svd_f64(0, 4, &[], 1, 0, 0, 1).is_err());
        let mut a_nan = a.clone();
        a_nan[5] = f64::NAN;
        assert!(randomized_svd_f64(m, n, &a_nan, 2, 2, 1, 1).is_err());
    }

    #[test]
    fn hosvd_tucker_3d_exact_low_rank_pythagorean_and_tall_mode_completion() {
        let (d0, d1, d2) = (6usize, 5usize, 4usize);
        let mut x = vec![0.0_f64; d0 * d1 * d2];
        // Construct multilinear rank-(2, 2, 2) tensor + small orthogonal perturbation
        for i in 0..d0 {
            for j in 0..d1 {
                for k in 0..d2 {
                    let t1 = ((i as f64) * 0.5).sin()
                        * ((j as f64) * 0.7).cos()
                        * ((k as f64) + 1.0);
                    let t2 = ((i as f64) + 1.0)
                        * ((j as f64) * 0.4).sin()
                        * ((k as f64) * 0.9).cos();
                    x[(i * d1 + j) * d2 + k] = 3.0 * t1 - 1.5 * t2;
                }
            }
        }
        let (core, rec, rmse) = hosvd_tucker_3d(d0, d1, d2, &x, (2, 2, 2)).unwrap();
        assert_eq!(core.len(), 8);
        assert_eq!(rec.len(), d0 * d1 * d2);
        assert!(rmse < 1e-12, "expected exact rank-(2,2,2) rmse ~ 0, got {rmse}");

        // Full-rank on tall unfolding d0 = 6 > d1 * d2 = 4 with ranks = (6, 2, 2)
        let tall: Vec<f64> = (0..24).map(|idx| (idx as f64 * 0.37).cos() + 0.5).collect();
        let (core_t, _rec_t, rmse_t) = hosvd_tucker_3d(6, 2, 2, &tall, (6, 2, 2)).unwrap();
        assert_eq!(core_t.len(), 24);
        assert!(rmse_t < 1e-12);
        // Parseval norm conservation: ||G||_F == ||X||_F for full multilinear rank
        assert!((norm2(&core_t) - norm2(&tall)).abs() < 1e-11);

        // Adversarial checks
        assert!(hosvd_tucker_3d(6, 2, 2, &tall, (0, 2, 2)).is_err());
        assert!(hosvd_tucker_3d(6, 2, 2, &tall, (7, 2, 2)).is_err());
        assert!(hosvd_tucker_3d(0, 2, 2, &[], (1, 1, 1)).is_err());
    }

    #[test]
    fn sylvester_solve_f64_solves_ax_plus_xb_eq_c_and_caps_dimension() {
        let m = 4usize;
        let n = 3usize;
        let a = vec![
            5.0, -1.0, 0.2, 0.0, //
            0.5, 4.0, -0.3, 0.1, //
            -0.2, 0.4, 6.0, -0.5, //
            0.1, -0.2, 0.3, 3.5,
        ];
        let b = vec![
            2.5, 0.4, -0.1, //
            -0.3, 3.0, 0.5, //
            0.2, -0.2, 4.2,
        ];
        let c: Vec<f64> = (0..(m * n)).map(|k| (k as f64) * 1.25 - 3.0).collect();

        let x = sylvester_solve_f64(m, &a, n, &b, &c).unwrap();
        let ax = matmul_checked(m, m, n, &a, &x, "test AX").unwrap();
        let xb = matmul_checked(m, n, n, &x, &b, "test XB").unwrap();
        for idx in 0..(m * n) {
            assert!(
                (ax[idx] + xb[idx] - c[idx]).abs() < 1e-11,
                "Sylvester residual at {idx}: {}",
                ax[idx] + xb[idx] - c[idx]
            );
        }

        // Singular spectrum A + B = 0 rejected
        assert!(sylvester_solve_f64(1, &[2.0], 1, &[-2.0], &[1.0]).is_err());
        // Kronecker size cap m * n > 256 rejected
        let big_a = vec![1.0; 17 * 17];
        let big_b = vec![1.0; 16 * 16];
        let big_c = vec![1.0; 17 * 16];
        assert!(sylvester_solve_f64(17, &big_a, 16, &big_b, &big_c).is_err());
    }

    #[test]
    fn mpc_receding_horizon_step_stabilizes_double_integrator_under_box_saturation() {
        // Discrete double integrator dt = 0.2: x_{k+1} = [[1, 0.2], [0, 1]] x_k + [[0.02], [0.2]] u_k
        let a = [1.0, 0.2, 0.0, 1.0];
        let b = [0.02, 0.2];
        let q_diag = [10.0, 2.0];
        let r_diag = [0.1];
        let u_limit = 1.5;

        let mut x = [2.0_f64, 0.5_f64];
        let init_energy = x[0] * x[0] + x[1] * x[1];
        for step in 0..35 {
            let u_seq =
                mpc_receding_horizon_step(2, 1, &a, &b, &x, 12, &q_diag, &r_diag, u_limit)
                    .unwrap();
            assert_eq!(u_seq.len(), 12);
            for &ui in &u_seq {
                assert!(ui.abs() <= u_limit + 1e-12);
            }
            if step == 0 {
                // Large initial state must saturate box limit in negative restoring direction
                assert!((u_seq[0] - (-u_limit)).abs() < 1e-6);
            }
            let u0 = u_seq[0];
            x = [
                a[0] * x[0] + a[1] * x[1] + b[0] * u0,
                a[2] * x[0] + a[3] * x[1] + b[1] * u0,
            ];
        }
        let final_energy = x[0] * x[0] + x[1] * x[1];
        assert!(final_energy < 1e-4 * init_energy, "MPC failed to stabilize: {x:?}");

        // Adversarial validation
        assert!(mpc_receding_horizon_step(2, 1, &a, &b, &x, 0, &q_diag, &r_diag, 1.0).is_err());
        assert!(mpc_receding_horizon_step(2, 1, &a, &b, &x, 33, &q_diag, &r_diag, 1.0).is_err());
        assert!(mpc_receding_horizon_step(2, 1, &a, &b, &x, 5, &[-1.0, 1.0], &r_diag, 1.0).is_err());
        assert!(mpc_receding_horizon_step(2, 1, &a, &b, &x, 5, &q_diag, &[0.0], 1.0).is_err());
        assert!(mpc_receding_horizon_step(2, 1, &a, &b, &x, 5, &q_diag, &r_diag, 0.0).is_err());
    }

    #[test]
    fn ukf_unscented_update_2d_radar_handles_pi_branch_cut_and_reduces_uncertainty() {
        // Target near negative x-axis (-10.0, 0.05) where sigma points straddle +pi and -pi!
        let prior_mean = [-10.0, 0.05];
        let prior_cov = [0.6, 0.05, 0.05, 0.8];
        // Radar measurement at r = 10.0, bearing = -pi + 0.02 (just across the -pi branch cut!)
        let obs = [10.0, -PI + 0.02];
        let r_obs = [0.04, 0.0025];

        let (post_mean, post_cov) =
            ukf_unscented_update_2d_radar(prior_mean, prior_cov, obs, r_obs).unwrap();

        // Expected y for r = 10, theta = -pi + 0.02 is -10 * sin(0.02) ~ -0.20, x ~ -10.0
        assert!(
            (post_mean[0] - (-10.0)).abs() < 0.15,
            "unexpected post_mean x: {}",
            post_mean[0]
        );
        assert!(
            post_mean[1] < prior_mean[1] && post_mean[1] > -0.30,
            "branch cut wrap failed on post_mean y: {}",
            post_mean[1]
        );
        // Posterior covariance must be symmetric SPD and have strictly smaller trace than prior
        assert!((post_cov[1] - post_cov[2]).abs() == 0.0);
        assert!(cholesky_decompose_f64(2, &post_cov).is_ok());
        assert!(post_cov[0] + post_cov[3] < prior_cov[0] + prior_cov[3]);

        // Adversarial validation
        assert!(
            ukf_unscented_update_2d_radar(prior_mean, [1.0, 2.0, 2.0, 1.0], obs, r_obs).is_err()
        );
        assert!(ukf_unscented_update_2d_radar(prior_mean, prior_cov, [-0.1, 0.0], r_obs).is_err());
        assert!(ukf_unscented_update_2d_radar(prior_mean, prior_cov, obs, [0.0, 0.1]).is_err());
    }

    #[test]
    fn adi_peaceman_rachford_2d_heat_matches_exact_dirichlet_eigenmode_decay() {
        let nx = 21usize;
        let ny = 21usize;
        let dx = 1.0 / ((nx - 1) as f64);
        let dy = 1.0 / ((ny - 1) as f64);
        let kappa = 0.25_f64;
        let dt = 0.02_f64; // Large CFL: kappa * dt / dx^2 = 2.0 (explicit FTCS would blow up!)
        let steps = 20usize;
        let t_final = (steps as f64) * dt;

        let mut u0 = vec![0.0_f64; nx * ny];
        for i in 0..nx {
            let x = (i as f64) * dx;
            for j in 0..ny {
                let y = (j as f64) * dy;
                u0[i * ny + j] = (PI * x).sin() * (PI * y).sin();
            }
        }

        let u_end = adi_peaceman_rachford_2d_heat(nx, ny, &u0, kappa, dx, dy, dt, steps).unwrap();
        let exact_decay = (-2.0 * kappa * PI * PI * t_final).exp();
        for i in 0..nx {
            let x = (i as f64) * dx;
            for j in 0..ny {
                let y = (j as f64) * dy;
                let exact = (PI * x).sin() * (PI * y).sin() * exact_decay;
                assert!(
                    (u_end[i * ny + j] - exact).abs() < 2e-3,
                    "ADI mismatch at ({i}, {j}): {} vs {exact}",
                    u_end[i * ny + j]
                );
            }
        }

        assert!(adi_peaceman_rachford_2d_heat(2, 5, &[0.0; 10], 1.0, 0.1, 0.1, 0.01, 1).is_err());
        assert!(adi_peaceman_rachford_2d_heat(4, 4, &[0.0; 16], 0.0, 0.1, 0.1, 0.01, 1).is_err());
    }

    #[test]
    fn pseudospectral_viscous_burgers_1d_matches_cole_hopf_analytical_solution() {
        // Exact Cole-Hopf solution on [0, 2*pi):
        // phi(x, t) = 2.0 + exp(-nu * t) * cos(x) => u(x, t) = -2 * nu * phi_x / phi
        //           = 2 * nu * exp(-nu * t) * sin(x) / (2.0 + exp(-nu * t) * cos(x))
        let n = 64usize;
        let domain_len = 2.0 * PI;
        let nu = 0.2_f64;
        let dt = 0.005_f64;
        let steps = 100usize;
        let t_final = (steps as f64) * dt;

        let u0: Vec<f64> = (0..n)
            .map(|j| {
                let x = domain_len * (j as f64) / (n as f64);
                (2.0 * nu * x.sin()) / (2.0 + x.cos())
            })
            .collect();

        let u_num = pseudospectral_viscous_burgers_1d(&u0, domain_len, nu, dt, steps).unwrap();
        let decay = (-nu * t_final).exp();
        for (j, &uj) in u_num.iter().enumerate() {
            let x = domain_len * (j as f64) / (n as f64);
            let u_exact = (2.0 * nu * decay * x.sin()) / (2.0 + decay * x.cos());
            assert!(
                (uj - u_exact).abs() < 1e-9,
                "Cole-Hopf mismatch at {j}: {uj} vs {u_exact}"
            );
        }

        // Non-power-of-two or < 8 rejected
        assert!(pseudospectral_viscous_burgers_1d(&[0.0; 4], 1.0, 0.1, 0.01, 1).is_err());
        assert!(pseudospectral_viscous_burgers_1d(&[0.0; 12], 1.0, 0.1, 0.01, 1).is_err());
    }

    #[test]
    fn tvd_van_leer_advect_1d_strictly_diminishes_total_variation_without_gibbs() {
        let n = 64usize;
        let mut u0 = vec![0.0_f64; n];
        for slot in u0.iter_mut().take(32).skip(16) {
            *slot = 1.0;
        }
        let tv = |v: &[f64]| -> f64 {
            (0..v.len())
                .map(|i| (v[(i + 1) % v.len()] - v[i]).abs())
                .sum()
        };

        let mut u_pos = u0.clone();
        let mut prev_tv = tv(&u_pos);
        let init_mass: f64 = u0.iter().sum();
        for _ in 0..40 {
            u_pos = tvd_van_leer_advect_1d(&u_pos, 0.85, 1.0, 1.0, 1).unwrap();
            let cur_tv = tv(&u_pos);
            assert!(
                cur_tv <= prev_tv + 1e-12,
                "TV increased: {cur_tv} > {prev_tv}"
            );
            for &val in &u_pos {
                assert!(
                    (-1e-12..=1.0 + 1e-12).contains(&val),
                    "Gibbs overshoot/undershoot detected: {val}"
                );
            }
            prev_tv = cur_tv;
        }
        let final_mass: f64 = u_pos.iter().sum();
        assert!((final_mass - init_mass).abs() < 1e-11);

        // Negative velocity & exact CFL = 1.0 shift
        let u_shift = tvd_van_leer_advect_1d(&u0, -2.0, 1.0, 0.5, n).unwrap();
        for i in 0..n {
            assert!((u_shift[i] - u0[i]).abs() < 1e-12);
        }

        // CFL > 1.0 rejected
        assert!(tvd_van_leer_advect_1d(&u0, 1.01, 1.0, 1.0, 1).is_err());
    }

    #[test]
    fn fast_sweeping_eikonal_2d_recovers_euclidean_travel_time() {
        let nx = 31usize;
        let ny = 31usize;
        let s0 = 2.0_f64;
        let h = 0.05_f64;
        let slowness = vec![s0; nx * ny];
        let src = (15usize, 15usize);

        let t_map = fast_sweeping_eikonal_2d(nx, ny, &slowness, src, h, 4).unwrap();
        assert_eq!(t_map[src.0 * ny + src.1], 0.0);

        for i in 0..nx {
            for j in 0..ny {
                let dx = ((i as isize - src.0 as isize) as f64) * h;
                let dy = ((j as isize - src.1 as isize) as f64) * h;
                let exact = s0 * dx.hypot(dy);
                if i == src.0 || j == src.1 {
                    // Exact to machine precision along coordinate characteristics
                    assert!(
                        (t_map[i * ny + j] - exact).abs() < 1e-13,
                        "Axis Eikonal error at ({i}, {j}): {} vs {exact}",
                        t_map[i * ny + j]
                    );
                } else {
                    // First-order Godunov upwind Eikonal error from point source is O(h |log h|) < 0.10
                    assert!(
                        (t_map[i * ny + j] - exact).abs() < 0.10,
                        "Eikonal error at ({i}, {j}): {} vs {exact}",
                        t_map[i * ny + j]
                    );
                }

                // Verify discrete Godunov upwind Eikonal equation ((T - a)^+)^2 + ((T - b)^+)^2 = (s*h)^2
                if (i, j) != src {
                    let a = match (i > 0, i + 1 < nx) {
                        (true, true) => t_map[(i - 1) * ny + j].min(t_map[(i + 1) * ny + j]),
                        (true, false) => t_map[(i - 1) * ny + j],
                        (false, true) => t_map[(i + 1) * ny + j],
                        (false, false) => f64::INFINITY,
                    };
                    let b = match (j > 0, j + 1 < ny) {
                        (true, true) => t_map[i * ny + (j - 1)].min(t_map[i * ny + (j + 1)]),
                        (true, false) => t_map[i * ny + (j - 1)],
                        (false, true) => t_map[i * ny + (j + 1)],
                        (false, false) => f64::INFINITY,
                    };
                    let tx = (t_map[i * ny + j] - a).max(0.0);
                    let ty = (t_map[i * ny + j] - b).max(0.0);
                    assert!((tx.hypot(ty) - s0 * h).abs() < 1e-13);
                }
            }
        }

        assert!(fast_sweeping_eikonal_2d(31, 31, &slowness, (31, 0), h, 2).is_err());
        assert!(fast_sweeping_eikonal_2d(31, 31, &vec![0.0; nx * ny], src, h, 2).is_err());
        assert!(fast_sweeping_eikonal_2d(31, 31, &slowness, src, h, 0).is_err());
    }

    #[test]
    fn chambolle_pock_tv_denoise_1d_denoises_piecewise_constant_signal_and_conserves_mean() {
        let n = 64usize;
        let mut clean = vec![0.0_f64; n];
        for v in clean.iter_mut().skip(n / 2) {
            *v = 4.0;
        }
        let mut rng = Philox4x32::new(12345, 0);
        let mut noisy = clean.clone();
        for chunk in noisy.chunks_mut(4) {
            let g = rng.next_normal_f32x4();
            for (dst, &gi) in chunk.iter_mut().zip(g.iter()) {
                *dst += 0.35 * (gi as f64);
            }
        }

        let denoised = chambolle_pock_tv_denoise_1d(&noisy, 1.2, 200).unwrap();
        let mean_noisy: f64 = noisy.iter().sum::<f64>() / (n as f64);
        let mean_den: f64 = denoised.iter().sum::<f64>() / (n as f64);
        assert!((mean_noisy - mean_den).abs() < 1e-11);

        let err_noisy: f64 = noisy
            .iter()
            .zip(clean.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let err_den: f64 = denoised
            .iter()
            .zip(clean.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        assert!(err_den < 0.25 * err_noisy);

        assert!(chambolle_pock_tv_denoise_1d(&[1.0], 0.5, 10).is_err());
        assert!(chambolle_pock_tv_denoise_1d(&[1.0, 2.0], -0.1, 10).is_err());
        assert!(chambolle_pock_tv_denoise_1d(&[1.0, 2.0], 0.5, 0).is_err());
    }

    #[test]
    fn interior_point_ineq_qp_converges_to_active_boundary_optimum_while_strictly_feasible() {
        // Minimize 0.5 * ((x0 - 3)^2 + (x1 - 2)^2) = 0.5 x^T I x + [-3, -2]^T x + const
        // subject to x0 + x1 < 2, -x0 < 1, -x1 < 1.
        // Unconstrained min is (3, 2) (violates x0 + x1 < 2); constrained optimum is (1.5, 0.5).
        let q = [1.0, 0.0, 0.0, 1.0];
        let c = [-3.0, -2.0];
        let a = [
            1.0, 1.0, //
            -1.0, 0.0, //
            0.0, -1.0,
        ];
        let b = [2.0, 1.0, 1.0];
        let x0 = [0.0, 0.0];

        let x_opt = interior_point_ineq_qp(2, 3, &q, &c, &a, &b, &x0).unwrap();
        assert!((x_opt[0] - 1.5).abs() < 1e-6, "x_opt[0] = {}", x_opt[0]);
        assert!((x_opt[1] - 0.5).abs() < 1e-6, "x_opt[1] = {}", x_opt[1]);
        assert!(x_opt[0] + x_opt[1] < 2.0);

        // Reject infeasible x0 (on or outside boundary) and non-SPD Q
        assert!(interior_point_ineq_qp(2, 3, &q, &c, &a, &b, &[1.0, 1.0]).is_err());
        assert!(interior_point_ineq_qp(2, 3, &[1.0, 0.0, 0.0, -1.0], &c, &a, &b, &x0).is_err());
    }

    #[test]
    fn golub_welsch_gauss_legendre_integrates_degree_2n_minus_1_to_machine_precision() {
        let n_pts = 12usize;
        let (nodes, weights) = golub_welsch_gauss_legendre(n_pts).unwrap();
        assert_eq!(nodes.len(), n_pts);
        assert_eq!(weights.len(), n_pts);
        for i in 0..n_pts {
            assert!(nodes[i] > -1.0 && nodes[i] < 1.0);
            assert!(weights[i] > 0.0);
            if i + 1 < n_pts {
                assert!(nodes[i] < nodes[i + 1]);
            }
        }

        // Exactness on all monomials x^d for d = 0..=(2 * n_pts - 1)
        for deg in 0..=(2 * n_pts - 1) {
            let quad: f64 = nodes
                .iter()
                .zip(weights.iter())
                .map(|(&x, &w)| w * x.powi(deg as i32))
                .sum();
            let exact = if deg % 2 == 0 {
                2.0 / ((deg + 1) as f64)
            } else {
                0.0
            };
            assert!(
                (quad - exact).abs() < 1e-13,
                "deg {deg}: quad={quad} vs exact={exact}"
            );
        }

        assert!(golub_welsch_gauss_legendre(0).is_err());
        assert!(golub_welsch_gauss_legendre(129).is_err());
    }

    #[test]
    fn wynn_epsilon_accelerate_accelerates_leibniz_pi_and_guards_stagnation() {
        // Leibniz partial sums for pi: 4 * sum_{k=0}^m (-1)^k / (2k + 1)
        let mut sums = Vec::with_capacity(11);
        let mut acc = 0.0_f64;
        for k in 0..11 {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            acc += 4.0 * sign / ((2 * k + 1) as f64);
            sums.push(acc);
        }
        let raw_err = (sums[10] - PI).abs();
        let wynn_odd = wynn_epsilon_accelerate(&sums).unwrap();
        let wynn_even = wynn_epsilon_accelerate(&sums[..10]).unwrap();
        assert!((wynn_odd - PI).abs() < 1e-7);
        assert!((wynn_even - PI).abs() < 1e-6);
        assert!((wynn_odd - PI).abs() < 1e-5 * raw_err);

        // Stagnating / already-converged partial sums must not divide 0/0
        assert_eq!(wynn_epsilon_accelerate(&[5.0, 5.0, 5.0]).unwrap(), 5.0);
        assert!(
            (wynn_epsilon_accelerate(&[1.0, 2.0, 2.0, 2.0, 2.0]).unwrap() - 2.0).abs() < 1e-12
        );

        assert!(wynn_epsilon_accelerate(&[1.0, 2.0]).is_err());
        assert!(wynn_epsilon_accelerate(&[1.0, f64::NAN, 2.0]).is_err());
    }

    #[test]
    fn yoshida_4th_order_symplectic_conserves_kepler_hamiltonian_at_fourth_order() {
        // 2D Kepler orbit e = 0.5: q0 = (0.5, 0), p0 = (0, sqrt(3)), H = 0.5*|p|^2 - 1/|q| = -1
        let q0 = [0.5_f64, 0.0_f64];
        let p0 = [0.0_f64, 3.0_f64.sqrt()];
        let kepler_force = |q: &[f64]| -> Vec<f64> {
            let r = q[0].hypot(q[1]);
            let r3 = r * r * r;
            vec![-q[0] / r3, -q[1] / r3]
        };
        let energy = |q: &[f64], p: &[f64]| -> f64 {
            0.5 * (p[0] * p[0] + p[1] * p[1]) - 1.0 / q[0].hypot(q[1])
        };

        let e0 = energy(&q0, &p0);
        let (q_coarse, p_coarse) =
            yoshida_4th_order_symplectic(&q0, &p0, 1.0, 0.005, 400, kepler_force).unwrap();
        let (q_fine, p_fine) =
            yoshida_4th_order_symplectic(&q0, &p0, 1.0, 0.0025, 800, kepler_force).unwrap();
        let err_coarse = (energy(&q_coarse, &p_coarse) - e0).abs();
        let err_fine = (energy(&q_fine, &p_fine) - e0).abs();
        assert!(err_fine < 1e-9, "fine energy drift too large: {err_fine}");
        // 4th-order scaling: halving dt reduces Hamiltonian error by ~16x
        assert!(
            err_coarse > 14.0 * err_fine,
            "expected ~16x 4th-order error reduction: coarse={err_coarse}, fine={err_fine}"
        );

        // Callback output validation
        assert!(
            yoshida_4th_order_symplectic(&q0, &p0, 1.0, 0.01, 2, |_| vec![1.0]).is_err()
        );
        assert!(
            yoshida_4th_order_symplectic(&q0, &p0, 1.0, 0.01, 2, |_| vec![f64::NAN, 0.0]).is_err()
        );
        assert!(yoshida_4th_order_symplectic(&q0, &p0, 0.0, 0.01, 2, kepler_force).is_err());
        assert!(yoshida_4th_order_symplectic(&q0, &p0, 1.0, 0.0, 2, kepler_force).is_err());
    }

    #[test]
    fn kabsch_procrustes_align_3d_recovers_exact_rigid_pose_and_enforces_so3_on_reflections() {
        let src = [
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
            [1.5, -1.0, 0.5],
            [-0.5, 0.8, -1.2],
        ];
        // Construct exact SO(3) rotation via Euler angles + translation
        let (sa, ca) = 0.7_f64.sin_cos();
        let (sb, cb) = (-0.4_f64).sin_cos();
        let r_true = [
            ca * cb,
            -sa,
            ca * sb,
            sa * cb,
            ca,
            sa * sb,
            -sb,
            0.0,
            cb,
        ];
        let t_true = [3.5, -2.25, 1.75];

        let mut dst = [[0.0_f64; 3]; 5];
        for (k, p) in src.iter().enumerate() {
            dst[k] = [
                r_true[0] * p[0] + r_true[1] * p[1] + r_true[2] * p[2] + t_true[0],
                r_true[3] * p[0] + r_true[4] * p[1] + r_true[5] * p[2] + t_true[1],
                r_true[6] * p[0] + r_true[7] * p[1] + r_true[8] * p[2] + t_true[2],
            ];
        }

        let (rot, trans, rmsd) = kabsch_procrustes_align_3d(&src, &dst).unwrap();
        assert!(rmsd < 1e-13, "expected zero RMSD, got {rmsd}");
        assert!((det3x3(&rot) - 1.0).abs() < 1e-12);
        for idx in 0..9 {
            assert!((rot[idx] - r_true[idx]).abs() < 1e-12);
        }
        for idx in 0..3 {
            assert!((trans[idx] - t_true[idx]).abs() < 1e-12);
        }

        // Reflection case: mirror dst across z -> -z (det = -1); Kabsch MUST still return det(R) = +1!
        let mut mirrored = src;
        for pt in &mut mirrored {
            pt[2] = -pt[2];
        }
        let (rot_ref, _t_ref, rmsd_ref) = kabsch_procrustes_align_3d(&src, &mirrored).unwrap();
        assert!(
            (det3x3(&rot_ref) - 1.0).abs() < 1e-12,
            "reflection was not projected onto SO(3): det = {}",
            det3x3(&rot_ref)
        );
        assert!(rmsd_ref > 0.1);

        // Adversarial checks
        assert!(kabsch_procrustes_align_3d(&src[..2], &dst[..2]).is_err());
        assert!(kabsch_procrustes_align_3d(&src, &dst[..4]).is_err());
        let mut nan_pts = src;
        nan_pts[2][1] = f64::INFINITY;
        assert!(kabsch_procrustes_align_3d(&nan_pts, &dst).is_err());
    }

    #[test]
    fn adversarial_multiscale_overflow_and_corner_cases() {
        // 1. ILU(0) elimination-induced zero pivot rejection ([[1, 2], [1, 2]])
        let elim_zero = CooMatrix::new(2, 2, vec![0, 0, 1, 1], vec![0, 1, 0, 1], vec![1.0, 2.0, 1.0, 2.0])
            .unwrap()
            .to_csr_radix();
        assert!(csr_ilu0_bicgstab_f64(&elim_zero, &[1.0, 1.0], 1e-8, 20).is_err());

        // 2. Wide matrix randomized SVD (m < n) & zero matrix
        let wide: Vec<f64> = (0..(6 * 16)).map(|i| ((i as f64) * 0.19).sin()).collect();
        let rsvd_w = randomized_svd_f64(6, 16, &wide, 4, 2, 2, 99).unwrap();
        assert_eq!(rsvd_w.u.len(), 6 * 4);
        assert_eq!(rsvd_w.s.len(), 4);
        assert_eq!(rsvd_w.vt.len(), 4 * 16);
        let rsvd_zero = randomized_svd_f64(5, 7, &[0.0; 35], 3, 2, 1, 1).unwrap();
        assert_eq!(rsvd_zero.s, vec![0.0; 3]);

        // 3. Unconstrained-limit MPC (huge u_limit = 1e12) still solves accurately instead of stalling at 0
        let u_unc = mpc_receding_horizon_step(
            1,
            1,
            &[1.0],
            &[1.0],
            &[2.0],
            1,
            &[4.0],
            &[1.0],
            1e12,
        )
        .unwrap();
        // Minimize 0.5 * (4 * (2 + u)^2 + 1 * u^2) => 4*(2 + u) + u = 0 => 5 u = -8 => u = -1.6
        assert!((u_unc[0] - (-1.6)).abs() < 1e-9, "u_unc = {}", u_unc[0]);

        // 4. Dimension overflow rejection via checked_mul
        assert!(hosvd_tucker_3d(usize::MAX, 2, 2, &[1.0], (1, 1, 1)).is_err());
        assert!(sylvester_solve_f64(usize::MAX, &[1.0], 2, &[1.0; 4], &[1.0]).is_err());
        assert!(adi_peaceman_rachford_2d_heat(usize::MAX, 4, &[0.0], 1.0, 0.1, 0.1, 0.01, 1).is_err());
        assert!(fast_sweeping_eikonal_2d(usize::MAX, 4, &[1.0], (0, 0), 0.1, 1).is_err());

        // 5. High-order Gauss-Legendre n_pts = 64 & n_pts = 1
        let (n1, w1) = golub_welsch_gauss_legendre(1).unwrap();
        assert_eq!(n1, vec![0.0]);
        assert_eq!(w1, vec![2.0]);
        let (n64, w64) = golub_welsch_gauss_legendre(64).unwrap();
        let sum_w64: f64 = w64.iter().sum();
        assert!((sum_w64 - 2.0).abs() < 1e-12);
        let int_exp: f64 = n64.iter().zip(w64.iter()).map(|(&x, &w)| w * x.exp()).sum();
        let exact_exp = 1.0_f64.exp() - (-1.0_f64).exp();
        assert!((int_exp - exact_exp).abs() < 1e-13);

        // 6. Kabsch at extreme 1e180 coordinates without cross-covariance overflow
        let huge_src = [
            [1e180, 0.0, 0.0],
            [0.0, 2e180, 0.0],
            [0.0, 0.0, 3e180],
        ];
        let (rot_h, _tr_h, rmsd_h) = kabsch_procrustes_align_3d(&huge_src, &huge_src).unwrap();
        assert!((det3x3(&rot_h) - 1.0).abs() < 1e-12);
        assert!(rmsd_h <= 1e166);
    }
}
