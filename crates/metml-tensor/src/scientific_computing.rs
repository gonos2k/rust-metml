//! Scientific Computing & Computational Physics Engine (`metml-tensor::scientific_computing`):
//! - Symmetric Lanczos Krylov Eigensolver with Full Two-Pass MGS Reorthogonalization
//! - Higham Order-6 (`[6/6]`) Scaling-and-Squaring Padé Matrix Exponential $\exp(A)$
//! - 1D P1 Finite Element Method (FEM) Reaction-Diffusion BVP Assembly & $O(N)$ Solver
//! - Chebyshev-Gauss-Lobatto Spectral Differentiation Matrix & 1D Helmholtz Spectral BVP Solver
//! - Iterative Work-Stack Adaptive Gauss-Kronrod `G7-K15` Numerical Quadrature
//! - Natural $C^2$ Cubic Spline Interpolation & Salzer Barycentric Chebyshev Interpolation
//! - 5-Point Quadratic Savitzky-Golay Smoothing & First-Derivative Filtering
//! - Exact Brent-Dekker Bracketed Root Finder & Good Broyden Quasi-Newton Nonlinear System Solver
//! - L-Stable Implicit Backward Euler Stiff ODE Solver, Dormand-Prince RK45 Adaptive ODE Solver,
//!   and Symplectic Velocity-Verlet Hamiltonian Integrator
//! - Projected-Gradient Box-Constrained QP & Augmented-Lagrangian Equality-Constrained QP Solvers
//! - Non-Negative Matrix Factorization (NMF) via Lee-Seung Multiplicative Updates (`Philox4x32`)
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]` (enforced at crate root).

use crate::linalg::{cholesky_solve_f64, jacobi_symmetric_eigen_f64, lu_solve_f64};
use crate::sparse::CsrMatrix;
use core::cmp::Ordering;
use core::f64::consts::PI;
use metml_core::philox::Philox4x32;
use metml_core::{AxiomError, AxiomResult, NeumaierSum};
use std::collections::BinaryHeap;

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
fn checked_mat_len(rows: usize, cols: usize) -> AxiomResult<usize> {
    rows.checked_mul(cols)
        .filter(|&len| len <= (isize::MAX as usize) / 8)
        .ok_or_else(|| inv_arg("matrix dimensions overflow"))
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
    let mut sum_sq = 0.0_f64;
    for &v in a {
        let s = v / m;
        sum_sq += s * s;
    }
    m * sum_sq.sqrt()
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

/// Solve an `n x n` tridiagonal system in $O(n)$ time via Thomas elimination with local row-scale pivot guards.
/// `sub` and `sup` have length `n - 1`; `diag` and `rhs` have length `n`.
fn solve_tridiagonal(
    sub: &[f64],
    diag: &[f64],
    sup: &[f64],
    rhs: &[f64],
    ctx: &str,
) -> AxiomResult<Vec<f64>> {
    let n = diag.len();
    if n == 0 || rhs.len() != n || sub.len() + 1 != n || sup.len() + 1 != n {
        return Err(inv_arg("solve_tridiagonal dimension mismatch"));
    }
    ensure_finite(sub, ctx)?;
    ensure_finite(diag, ctx)?;
    ensure_finite(sup, ctx)?;
    ensure_finite(rhs, ctx)?;

    let mut c_prime = vec![0.0_f64; n.saturating_sub(1)];
    let mut d_prime = vec![0.0_f64; n];

    let b0 = diag[0];
    let sup_0 = if n > 1 { sup[0].abs() } else { 0.0 };
    let row_scale_0 = b0.abs().max(sup_0);
    if !b0.is_finite() || row_scale_0 == 0.0 || b0.abs() < 1e-14 * row_scale_0 {
        return Err(inv_arg("solve_tridiagonal singular or near-singular pivot"));
    }
    if n > 1 {
        c_prime[0] = sup[0] / b0;
        ensure_scalar_finite(c_prime[0], ctx)?;
    }
    d_prime[0] = rhs[0] / b0;
    ensure_scalar_finite(d_prime[0], ctx)?;

    for i in 1..n {
        let sub_i = sub[i - 1].abs();
        let sup_i = if i + 1 < n { sup[i].abs() } else { 0.0 };
        let row_scale_i = diag[i].abs().max(sub_i).max(sup_i);
        let denom = diag[i] - sub[i - 1] * c_prime[i - 1];
        if !denom.is_finite() || row_scale_i == 0.0 || denom.abs() < 1e-14 * row_scale_i {
            return Err(inv_arg("solve_tridiagonal singular or near-singular pivot"));
        }
        if i + 1 < n {
            c_prime[i] = sup[i] / denom;
            ensure_scalar_finite(c_prime[i], ctx)?;
        }
        d_prime[i] = (rhs[i] - sub[i - 1] * d_prime[i - 1]) / denom;
        ensure_scalar_finite(d_prime[i], ctx)?;
    }

    let mut x = vec![0.0_f64; n];
    x[n - 1] = d_prime[n - 1];
    for i in (0..(n - 1)).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    ensure_finite(&x, ctx)?;
    Ok(x)
}

// ============================================================================
// 1. Symmetric Lanczos Krylov Eigensolver on CSR Matrices
// ============================================================================

fn ensure_csr_symmetric_and_finite(a: &CsrMatrix, ctx: &str) -> AxiomResult<f64> {
    let n = a.nrows();
    if n == 0 || a.ncols() != n {
        return Err(inv_arg("lanczos_top_eigen_csr requires non-empty square matrix"));
    }
    let vals = a.values();
    if let Some((idx, _)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(non_finite(idx, ctx));
    }
    let rp = a.row_ptr();
    let ci = a.col_idx();
    let mut max_abs = 0.0_f64;
    for r in 0..n {
        for k in rp[r]..rp[r + 1] {
            let c = ci[k] as usize;
            let v_rc = vals[k] as f64;
            max_abs = max_abs.max(v_rc.abs());
            if c == r {
                continue;
            }
            let row_c_cols = &ci[rp[c]..rp[c + 1]];
            let v_cr = match row_c_cols.binary_search(&(r as u32)) {
                Ok(pos) => vals[rp[c] + pos] as f64,
                Err(_) => 0.0,
            };
            if (v_rc - v_cr).abs() > 1e-5 * v_rc.abs().max(v_cr.abs()) {
                return Err(inv_arg("lanczos_top_eigen_csr requires symmetric CSR matrix"));
            }
        }
    }
    Ok(max_abs)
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

fn orthogonal_unit_restart(
    n: usize,
    basis: &[Vec<f64>],
    rng: &mut Philox4x32,
) -> AxiomResult<Vec<f64>> {
    let mut cand = vec![0.0_f64; n];
    for chunk in cand.chunks_mut(4) {
        let u = rng.next_uniform_f32x4();
        for (dst, &ui) in chunk.iter_mut().zip(u.iter()) {
            *dst = 2.0 * (ui as f64) - 1.0;
        }
    }
    for _pass in 0..2 {
        for q in basis {
            let proj = dot64(q, &cand);
            for (ci, &qi) in cand.iter_mut().zip(q.iter()) {
                *ci -= proj * qi;
            }
        }
    }
    let nrm = norm2(&cand);
    if nrm.is_finite() && nrm > 1e-7 {
        for ci in &mut cand {
            *ci /= nrm;
        }
        return Ok(cand);
    }

    // Deterministic fallback: pick coordinate with minimum squared projection onto existing basis
    let mut best_coord = 0usize;
    let mut min_proj_sq = f64::INFINITY;
    for coord in 0..n {
        let mut proj_sq = 0.0_f64;
        for q in basis {
            let qc = q[coord];
            proj_sq += qc * qc;
        }
        if proj_sq < min_proj_sq {
            min_proj_sq = proj_sq;
            best_coord = coord;
        }
    }
    cand.fill(0.0);
    cand[best_coord] = 1.0;
    for _pass in 0..2 {
        for q in basis {
            let proj = dot64(q, &cand);
            for (ci, &qi) in cand.iter_mut().zip(q.iter()) {
                *ci -= proj * qi;
            }
        }
    }
    let nrm_fb = norm2(&cand);
    if !nrm_fb.is_finite() || nrm_fb <= 0.0 {
        return Err(inv_arg("lanczos_top_eigen_csr basis orthogonalization breakdown"));
    }
    for ci in &mut cand {
        *ci /= nrm_fb;
    }
    Ok(cand)
}

/// Symmetric Lanczos Krylov iteration (`1 <= steps_m <= a.nrows()`, `a.nrows() == a.ncols()`)
/// with full two-pass Modified Gram-Schmidt reorthogonalization and `jacobi_symmetric_eigen_f64`
/// on the projected tridiagonal matrix $T_{m \times m}$, returning Ritz eigenvalues sorted descending.
pub fn lanczos_top_eigen_csr(
    a: &CsrMatrix,
    steps_m: usize,
    seed: u64,
) -> AxiomResult<Vec<f64>> {
    let n = a.nrows();
    if n == 0 || a.ncols() != n {
        return Err(inv_arg("lanczos_top_eigen_csr requires non-empty square matrix"));
    }
    if steps_m == 0 || steps_m > n {
        return Err(inv_arg(
            "lanczos_top_eigen_csr requires 1 <= steps_m <= a.nrows()",
        ));
    }
    let _ = checked_mat_len(steps_m, steps_m)?;
    let _ = checked_mat_len(steps_m, n)?;
    let a_scale = ensure_csr_symmetric_and_finite(a, "lanczos_top_eigen_csr A")?;

    let mut rng = Philox4x32::new(seed, 0);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(steps_m);
    let q0 = orthogonal_unit_restart(n, &basis, &mut rng)?;
    basis.push(q0);

    let mut alphas = vec![0.0_f64; steps_m];
    let mut betas = vec![0.0_f64; steps_m.saturating_sub(1)];
    let mut w = vec![0.0_f64; n];
    let inv_tol = 1e-13 * a_scale;

    for j in 0..steps_m {
        csr_spmv_f64(a, &basis[j], &mut w);
        ensure_finite(&w, "lanczos_top_eigen_csr SpMV")?;

        let alpha_j = dot64(&basis[j], &w);
        ensure_scalar_finite(alpha_j, "lanczos_top_eigen_csr alpha")?;
        alphas[j] = alpha_j;

        if j > 0 {
            let b_prev = betas[j - 1];
            for (wi, &q_prev_i) in w.iter_mut().zip(basis[j - 1].iter()) {
                *wi -= b_prev * q_prev_i;
            }
        }
        for (wi, &qj_i) in w.iter_mut().zip(basis[j].iter()) {
            *wi -= alpha_j * qj_i;
        }

        // Full two-pass Modified Gram-Schmidt reorthogonalization against all prior Krylov vectors
        for _pass in 0..2 {
            for q_prev in &basis {
                let c = dot64(q_prev, &w);
                for (wi, &qi) in w.iter_mut().zip(q_prev.iter()) {
                    *wi -= c * qi;
                }
            }
        }

        if j + 1 < steps_m {
            let beta = norm2(&w);
            ensure_scalar_finite(beta, "lanczos_top_eigen_csr beta")?;
            if beta > inv_tol {
                betas[j] = beta;
                let q_next: Vec<f64> = w.iter().map(|&wi| wi / beta).collect();
                ensure_finite(&q_next, "lanczos_top_eigen_csr q_next")?;
                basis.push(q_next);
            } else {
                // Invariant subspace reached: decouple off-diagonal beta = 0 and continue orthogonal basis
                betas[j] = 0.0;
                let q_next = orthogonal_unit_restart(n, &basis, &mut rng)?;
                basis.push(q_next);
            }
        }
    }

    let mut t_mat = vec![0.0_f64; steps_m * steps_m];
    for j in 0..steps_m {
        t_mat[j * steps_m + j] = alphas[j];
        if j + 1 < steps_m {
            t_mat[j * steps_m + (j + 1)] = betas[j];
            t_mat[(j + 1) * steps_m + j] = betas[j];
        }
    }

    let eig = jacobi_symmetric_eigen_f64(steps_m, &t_mat, 60)?;
    Ok(eig.eigenvalues)
}

// ============================================================================
// 2. Higham (2005) Order-6 ([6/6]) Scaling-and-Squaring Padé Matrix Exponential
// ============================================================================

#[inline]
fn scale_pow2_neg(x: f64, mut s: usize) -> f64 {
    let mut val = x;
    while s > 0 {
        let step = s.min(512);
        val *= (-((step as i32) as f64)).exp2();
        s -= step;
    }
    val
}

/// Higham (2005) scaling-and-squaring order-6 (`[6/6]`) Padé matrix exponential $\exp(A)$:
/// chooses $s = \max(0, \lceil \log_2(\|A\|_\infty) + 1 \rceil)$, scales $B = A / 2^s$,
/// forms $U, V$ with exact `[6/6]` Padé coefficients, solves $(V - U) E = 2 U$ directly for the
/// identity-free perturbation $E = \exp(B) - I$ via [`lu_solve_f64`], runs `s.saturating_sub(10)`
/// perturbation squarings $E \leftarrow 2 E + E^2$, forms $R = I + E$, and runs `s.min(10)` squarings.
pub fn pade_matrix_exp_f64(n: usize, a: &[f64]) -> AxiomResult<Vec<f64>> {
    let nn = checked_mat_len(n, n)?;
    if n == 0 || a.len() != nn {
        return Err(inv_arg("pade_matrix_exp_f64 dimension mismatch"));
    }
    ensure_finite(a, "pade_matrix_exp_f64 A")?;

    let a_max = a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let s: usize = if a_max == 0.0 {
        0
    } else {
        let mut norm_inf = 0.0_f64;
        let mut row_overflowed = false;
        for i in 0..n {
            let mut row_sum = 0.0_f64;
            for j in 0..n {
                row_sum += a[i * n + j].abs();
            }
            if !row_sum.is_finite() {
                row_overflowed = true;
                break;
            }
            if row_sum > norm_inf {
                norm_inf = row_sum;
            }
        }
        if !row_overflowed {
            if norm_inf <= 0.5 {
                0
            } else {
                (norm_inf.log2() + 1.0).ceil().max(0.0) as usize
            }
        } else {
            let mut scaled_inf = 0.0_f64;
            for i in 0..n {
                let mut rs = 0.0_f64;
                for j in 0..n {
                    rs += a[i * n + j].abs() / a_max;
                }
                scaled_inf = scaled_inf.max(rs);
            }
            (a_max.log2() + scaled_inf.log2() + 1.0).ceil().max(0.0) as usize
        }
    };

    let b: Vec<f64> = a.iter().map(|&aij| scale_pow2_neg(aij, s)).collect();
    ensure_finite(&b, "pade_matrix_exp_f64 scaled B")?;

    let b2 = matmul_checked(n, n, n, &b, &b, "pade_matrix_exp_f64 B^2")?;
    let b4 = matmul_checked(n, n, n, &b2, &b2, "pade_matrix_exp_f64 B^4")?;
    let b6 = matmul_checked(n, n, n, &b2, &b4, "pade_matrix_exp_f64 B^6")?;

    const C0: f64 = 1.0;
    const C1: f64 = 1.0 / 2.0;
    const C2: f64 = 5.0 / 44.0;
    const C3: f64 = 1.0 / 66.0;
    const C4: f64 = 1.0 / 792.0;
    const C5: f64 = 1.0 / 15_840.0;
    const C6: f64 = 1.0 / 665_280.0;

    let mut v_even = vec![0.0_f64; nn];
    let mut w_odd = vec![0.0_f64; nn];
    for i in 0..n {
        for j in 0..n {
            let idx = i * n + j;
            let diag = if i == j { 1.0 } else { 0.0 };
            v_even[idx] = C0 * diag + C2 * b2[idx] + C4 * b4[idx] + C6 * b6[idx];
            w_odd[idx] = C1 * diag + C3 * b2[idx] + C5 * b4[idx];
        }
    }
    let u_odd = matmul_checked(n, n, n, &b, &w_odd, "pade_matrix_exp_f64 U")?;

    let mut lhs = vec![0.0_f64; nn];
    let mut rhs = vec![0.0_f64; nn];
    for idx in 0..nn {
        lhs[idx] = v_even[idx] - u_odd[idx];
        rhs[idx] = 2.0 * u_odd[idx];
    }
    ensure_finite(&lhs, "pade_matrix_exp_f64 V - U")?;
    ensure_finite(&rhs, "pade_matrix_exp_f64 2 U")?;

    let mut e_mat = vec![0.0_f64; nn];
    let mut rhs_col = vec![0.0_f64; n];
    for col in 0..n {
        for row in 0..n {
            rhs_col[row] = rhs[row * n + col];
        }
        let (sol_col, _) = lu_solve_f64(n, &lhs, &rhs_col)?;
        for row in 0..n {
            e_mat[row * n + col] = sol_col[row];
        }
    }

    let pert_squarings = s.saturating_sub(2);
    for _ in 0..pert_squarings {
        let e2 = matmul_checked(n, n, n, &e_mat, &e_mat, "pade_matrix_exp_f64 E^2")?;
        for idx in 0..nn {
            e_mat[idx] = 2.0 * e_mat[idx] + e2[idx];
        }
        ensure_finite(&e_mat, "pade_matrix_exp_f64 perturbation squaring")?;
    }

    let mut r_mat = e_mat;
    for i in 0..n {
        r_mat[i * n + i] += 1.0;
    }
    ensure_finite(&r_mat, "pade_matrix_exp_f64 I + E")?;

    for _ in 0..s.min(2) {
        r_mat = matmul_checked(n, n, n, &r_mat, &r_mat, "pade_matrix_exp_f64 squaring")?;
    }
    ensure_finite(&r_mat, "pade_matrix_exp_f64 output")?;
    Ok(r_mat)
}

// ============================================================================
// 3. 1D Piecewise-Linear P1 Finite Element Method (Reaction-Diffusion BVP)
// ============================================================================

/// 1D piecewise-linear P1 hat-basis Finite Element solver for
/// $-(a(x) u'(x))' + c(x) u(x) = f(x)$ on strictly increasing `x_nodes` (`n_nodes >= 3`)
/// with Dirichlet boundary conditions `u[0] = bc_left`, `u[n_nodes - 1] = bc_right`.
pub fn fem_1d_reaction_diffusion(
    x_nodes: &[f64],
    diffusivity_elem: &[f64],
    reaction_elem: &[f64],
    rhs_nodal: &[f64],
    bc_left: f64,
    bc_right: f64,
) -> AxiomResult<Vec<f64>> {
    let n_nodes = x_nodes.len();
    if n_nodes < 3 {
        return Err(inv_arg("fem_1d_reaction_diffusion requires n_nodes >= 3"));
    }
    let n_elem = n_nodes - 1;
    if diffusivity_elem.len() != n_elem
        || reaction_elem.len() != n_elem
        || rhs_nodal.len() != n_nodes
    {
        return Err(inv_arg("fem_1d_reaction_diffusion slice length mismatch"));
    }
    ensure_finite(x_nodes, "fem_1d_reaction_diffusion x_nodes")?;
    ensure_finite(diffusivity_elem, "fem_1d_reaction_diffusion diffusivity_elem")?;
    ensure_finite(reaction_elem, "fem_1d_reaction_diffusion reaction_elem")?;
    ensure_finite(rhs_nodal, "fem_1d_reaction_diffusion rhs_nodal")?;
    ensure_scalar_finite(bc_left, "fem_1d_reaction_diffusion bc_left")?;
    ensure_scalar_finite(bc_right, "fem_1d_reaction_diffusion bc_right")?;

    let mut diag = vec![0.0_f64; n_nodes];
    let mut off = vec![0.0_f64; n_elem];
    let mut load = vec![0.0_f64; n_nodes];

    for e in 0..n_elem {
        let h = x_nodes[e + 1] - x_nodes[e];
        if !h.is_finite() || h <= 0.0 {
            return Err(inv_arg(
                "fem_1d_reaction_diffusion requires strictly increasing x_nodes",
            ));
        }
        let a_e = diffusivity_elem[e];
        if a_e <= 0.0 {
            return Err(inv_arg(
                "fem_1d_reaction_diffusion requires diffusivity_elem > 0",
            ));
        }
        let c_e = reaction_elem[e];
        if c_e < 0.0 {
            return Err(inv_arg(
                "fem_1d_reaction_diffusion requires reaction_elem >= 0",
            ));
        }

        let stiff = a_e / h;
        let mass_h6 = (c_e * h) / 6.0;
        let k_diag = stiff + 2.0 * mass_h6;
        let k_off = -stiff + mass_h6;

        let fi = rhs_nodal[e];
        let fj = rhs_nodal[e + 1];
        let b0 = (h / 6.0) * (2.0 * fi + fj);
        let b1 = (h / 6.0) * (fi + 2.0 * fj);

        diag[e] += k_diag;
        diag[e + 1] += k_diag;
        off[e] += k_off;
        load[e] += b0;
        load[e + 1] += b1;
    }

    ensure_finite(&diag, "fem_1d_reaction_diffusion diag")?;
    ensure_finite(&off, "fem_1d_reaction_diffusion off")?;
    ensure_finite(&load, "fem_1d_reaction_diffusion load")?;

    let m_int = n_nodes - 2;
    let diag_int = diag[1..(n_nodes - 1)].to_vec();
    let sub_int = off[1..(n_elem - 1)].to_vec();
    let sup_int = sub_int.clone();
    let mut rhs_int = load[1..(n_nodes - 1)].to_vec();
    rhs_int[0] -= off[0] * bc_left;
    rhs_int[m_int - 1] -= off[n_elem - 1] * bc_right;
    ensure_finite(&rhs_int, "fem_1d_reaction_diffusion rhs_int")?;

    let u_int = solve_tridiagonal(
        &sub_int,
        &diag_int,
        &sup_int,
        &rhs_int,
        "fem_1d_reaction_diffusion solve",
    )?;

    let mut u = Vec::with_capacity(n_nodes);
    u.push(bc_left);
    u.extend_from_slice(&u_int);
    u.push(bc_right);
    ensure_finite(&u, "fem_1d_reaction_diffusion output")?;
    Ok(u)
}

// ============================================================================
// 4. Chebyshev-Gauss-Lobatto Spectral Differentiation & 1D Helmholtz BVP
// ============================================================================

fn cgl_nodes(n_poly: usize) -> Vec<f64> {
    let m = n_poly + 1;
    let mut x = vec![0.0_f64; m];
    x[0] = 1.0;
    x[n_poly] = -1.0;
    let half = n_poly / 2;
    for j in 1..=half {
        if 2 * j == n_poly {
            x[j] = 0.0;
        } else {
            let val = (PI * (j as f64) / (n_poly as f64)).cos();
            x[j] = val;
            x[n_poly - j] = -val;
        }
    }
    x
}

/// Chebyshev-Gauss-Lobatto nodes $x_j = \cos(\pi j / N)$ ($j = 0..=N$, `1 <= n_poly <= 256`)
/// and $(N+1) \times (N+1)$ spectral differentiation matrix $D_N$ using the negative-row-sum
/// diagonal formula $D_{ii} = -\sum_{j \ne i} D_{ij}$.
pub fn chebyshev_diff_matrix(n_poly: usize) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    if !(1..=256).contains(&n_poly) {
        return Err(inv_arg(
            "chebyshev_diff_matrix requires 1 <= n_poly <= 256",
        ));
    }
    let m = n_poly + 1;
    let mm = checked_mat_len(m, m)?;
    let x = cgl_nodes(n_poly);
    let mut d = vec![0.0_f64; mm];

    let two_n = 2.0 * (n_poly as f64);
    for i in 0..=n_poly {
        let ci = if i == 0 || i == n_poly { 2.0 } else { 1.0 };
        let mut row_acc = NeumaierSum::new();
        for j in 0..=n_poly {
            if i == j {
                continue;
            }
            let cj = if j == 0 || j == n_poly { 2.0 } else { 1.0 };
            let sign = if ((i + j) & 1) == 0 { 1.0 } else { -1.0 };
            // Identity: cos(pi i / N) - cos(pi j / N) = 2 sin(pi (i + j) / (2N)) sin(pi (j - i) / (2N))
            let denom = 2.0
                * (PI * ((i + j) as f64) / two_n).sin()
                * (PI * ((j as isize - i as isize) as f64) / two_n).sin();
            let dij = (ci / cj) * sign / denom;
            d[i * m + j] = dij;
            row_acc.push(dij);
        }
        d[i * m + i] = -row_acc.finish();
    }
    ensure_finite(&d, "chebyshev_diff_matrix D")?;
    Ok((x, d))
}

/// Spectral Chebyshev collocation solver for 1D Helmholtz BVP
/// $-u''(x) + \lambda u(x) = f(x)$ on $[-1, 1]$ with $u(-1) = \text{bc\_minus1}$ and
/// $u(+1) = \text{bc\_plus1}$ (`lambda >= 0.0`, `2 <= n_poly <= 128`).
pub fn chebyshev_helmholtz_bvp_1d(
    n_poly: usize,
    lambda: f64,
    bc_minus1: f64,
    bc_plus1: f64,
    rhs_fn: impl Fn(f64) -> f64,
) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    if !(2..=128).contains(&n_poly) {
        return Err(inv_arg(
            "chebyshev_helmholtz_bvp_1d requires 2 <= n_poly <= 128",
        ));
    }
    ensure_scalar_finite(lambda, "chebyshev_helmholtz_bvp_1d lambda")?;
    if lambda < 0.0 {
        return Err(inv_arg(
            "chebyshev_helmholtz_bvp_1d requires lambda >= 0.0",
        ));
    }
    ensure_scalar_finite(bc_minus1, "chebyshev_helmholtz_bvp_1d bc_minus1")?;
    ensure_scalar_finite(bc_plus1, "chebyshev_helmholtz_bvp_1d bc_plus1")?;

    let (x_nodes, d_mat) = chebyshev_diff_matrix(n_poly)?;
    let m = n_poly + 1;
    let d2 = matmul_checked(m, m, m, &d_mat, &d_mat, "chebyshev_helmholtz_bvp_1d D^2")?;

    // Note: x_nodes[0] = +1.0 (u = bc_plus1), x_nodes[n_poly] = -1.0 (u = bc_minus1)
    let m_int = n_poly - 1;
    let mut a_int = vec![0.0_f64; m_int * m_int];
    let mut b_int = vec![0.0_f64; m_int];

    for r in 0..m_int {
        let i = r + 1;
        let fi = rhs_fn(x_nodes[i]);
        if !fi.is_finite() {
            return Err(non_finite(i, "chebyshev_helmholtz_bvp_1d rhs_fn"));
        }
        let l_i0 = -d2[i * m];
        let l_in = -d2[i * m + n_poly];
        b_int[r] = fi - l_i0 * bc_plus1 - l_in * bc_minus1;

        for c in 0..m_int {
            let j = c + 1;
            let mut lij = -d2[i * m + j];
            if i == j {
                lij += lambda;
            }
            a_int[r * m_int + c] = lij;
        }
    }
    ensure_finite(&a_int, "chebyshev_helmholtz_bvp_1d A_int")?;
    ensure_finite(&b_int, "chebyshev_helmholtz_bvp_1d b_int")?;

    let (u_int, _) = lu_solve_f64(m_int, &a_int, &b_int)?;
    let mut u_values = Vec::with_capacity(m);
    u_values.push(bc_plus1);
    u_values.extend_from_slice(&u_int);
    u_values.push(bc_minus1);
    ensure_finite(&u_values, "chebyshev_helmholtz_bvp_1d u_values")?;
    Ok((x_nodes, u_values))
}

// ============================================================================
// 5. Iterative Work-Stack Adaptive Gauss-Kronrod G7-K15 Quadrature
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct GkPanel {
    left: f64,
    right: f64,
    val: f64,
    err: f64,
    seq: usize,
}

impl PartialEq for GkPanel {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for GkPanel {}

impl PartialOrd for GkPanel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for GkPanel {
    fn cmp(&self, other: &Self) -> Ordering {
        self.err
            .total_cmp(&other.err)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

fn eval_g7k15_panel(
    left: f64,
    right: f64,
    seq: usize,
    f: &impl Fn(f64) -> f64,
) -> AxiomResult<GkPanel> {
    // Exact QUADPACK dqk15 nodes & weights on [-1, 1]
    const XGK: [f64; 8] = [
        0.991_455_371_120_812_6,
        0.949_107_912_342_758_5,
        0.864_864_423_359_769_1,
        0.741_531_185_599_394_4,
        0.586_087_235_467_691_1,
        0.405_845_151_377_397_2,
        0.207_784_955_007_898_47,
        0.0,
    ];
    const WGK: [f64; 8] = [
        0.022_935_322_010_529_226,
        0.063_092_092_629_978_55,
        0.104_790_010_322_250_18,
        0.140_653_259_715_525_92,
        0.169_004_726_639_267_9,
        0.190_350_578_064_785_42,
        0.204_432_940_075_298_9,
        0.209_482_141_084_727_83,
    ];
    const WG: [f64; 4] = [
        0.129_484_966_168_869_7,
        0.279_705_391_489_276_64,
        0.381_830_050_505_118_9,
        0.417_959_183_673_469_4,
    ];

    let lo = left.min(right);
    let hi = left.max(right);
    let mid = (0.5 * left + 0.5 * right).clamp(lo, hi);
    let half = 0.5 * right - 0.5 * left;
    let f_mid = f(mid);
    if !f_mid.is_finite() {
        return Err(non_finite(7, "adaptive_gauss_kronrod_g7k15 integrand"));
    }

    let mut res_k = WGK[7] * f_mid;
    let mut res_g = WG[3] * f_mid;

    for j in 0..7 {
        let dx = half * XGK[j];
        let fm = f(mid - dx);
        let fp = f(mid + dx);
        if !fm.is_finite() || !fp.is_finite() {
            return Err(non_finite(j, "adaptive_gauss_kronrod_g7k15 integrand"));
        }
        let f_sum = fm + fp;
        res_k += WGK[j] * f_sum;
        if (j & 1) == 1 {
            res_g += WG[j / 2] * f_sum;
        }
    }

    let i_k15 = res_k * half;
    let i_g7 = res_g * half;
    let err = (i_k15 - i_g7).abs();
    if !i_k15.is_finite() || !err.is_finite() {
        return Err(non_finite(0, "adaptive_gauss_kronrod_g7k15 panel overflow"));
    }
    Ok(GkPanel {
        left,
        right,
        val: i_k15,
        err,
        seq,
    })
}

/// Iterative priority-queue adaptive 7-point Gauss / 15-point Kronrod quadrature on $[a, b]$
/// (`tol > 0.0`, `max_subdivs >= 1`), returning `(integral, estimated_error)`.
pub fn adaptive_gauss_kronrod_g7k15(
    a: f64,
    b: f64,
    tol: f64,
    max_subdivs: usize,
    f: impl Fn(f64) -> f64,
) -> AxiomResult<(f64, f64)> {
    ensure_scalar_finite(a, "adaptive_gauss_kronrod_g7k15 a")?;
    ensure_scalar_finite(b, "adaptive_gauss_kronrod_g7k15 b")?;
    ensure_scalar_finite(tol, "adaptive_gauss_kronrod_g7k15 tol")?;
    if tol <= 0.0 || max_subdivs == 0 {
        return Err(inv_arg(
            "adaptive_gauss_kronrod_g7k15 requires tol > 0.0 and max_subdivs >= 1",
        ));
    }

    if a == b {
        let fa = f(a);
        if !fa.is_finite() {
            return Err(non_finite(0, "adaptive_gauss_kronrod_g7k15 integrand"));
        }
        return Ok((0.0, 0.0));
    }

    let mut next_seq = 0usize;
    let first = eval_g7k15_panel(a, b, next_seq, &f)?;
    next_seq += 1;
    let mut total_err = first.err;
    let mut heap: BinaryHeap<GkPanel> = BinaryHeap::with_capacity(max_subdivs.min(1024) + 1);
    heap.push(first);

    let mut subdivs = 0usize;
    while total_err > tol && subdivs < max_subdivs {
        let Some(panel) = heap.pop() else {
            break;
        };
        if panel.err == 0.0 {
            heap.push(panel);
            break;
        }
        let lo = panel.left.min(panel.right);
        let hi = panel.left.max(panel.right);
        let mid = (0.5 * panel.left + 0.5 * panel.right).clamp(lo, hi);
        if mid == panel.left || mid == panel.right {
            heap.push(panel);
            break;
        }

        let left_p = eval_g7k15_panel(panel.left, mid, next_seq, &f)?;
        next_seq += 1;
        let right_p = eval_g7k15_panel(mid, panel.right, next_seq, &f)?;
        next_seq += 1;
        total_err = (total_err - panel.err).max(0.0) + left_p.err + right_p.err;
        if !total_err.is_finite() {
            return Err(non_finite(
                0,
                "adaptive_gauss_kronrod_g7k15 error sum overflow",
            ));
        }
        heap.push(left_p);
        heap.push(right_p);
        subdivs += 1;

        if total_err <= tol && subdivs < max_subdivs {
            let mut exact_err = NeumaierSum::new();
            for p in &heap {
                exact_err.push(p.err);
            }
            total_err = exact_err.finish();
            if !total_err.is_finite() {
                return Err(non_finite(
                    0,
                    "adaptive_gauss_kronrod_g7k15 error sum overflow",
                ));
            }
        }
    }

    let mut val_acc = NeumaierSum::new();
    let mut err_acc = NeumaierSum::new();
    for p in &heap {
        val_acc.push(p.val);
        err_acc.push(p.err);
    }
    let integral = val_acc.finish();
    let est_err = err_acc.finish();
    if !integral.is_finite() || !est_err.is_finite() {
        return Err(non_finite(
            0,
            "adaptive_gauss_kronrod_g7k15 integral overflow",
        ));
    }
    if est_err > tol {
        return Err(inv_arg(
            "adaptive_gauss_kronrod_g7k15 failed to reach tolerance within max_subdivs",
        ));
    }
    Ok((integral, est_err))
}

// ============================================================================
// 6. Natural C^2 Cubic Spline & Salzer Barycentric Chebyshev Interpolation
// ============================================================================

/// Exact natural $C^2$ cubic spline interpolant ($S''(x_0) = S''(x_{n-1}) = 0$).
#[derive(Debug, Clone, PartialEq)]
pub struct CubicNaturalSpline {
    xs: Vec<f64>,
    ys: Vec<f64>,
    m_sec: Vec<f64>,
}

impl CubicNaturalSpline {
    /// Fit a natural $C^2$ cubic spline through knots `(xs, ys)` (`xs.len() == ys.len() >= 3`,
    /// strictly increasing `xs`).
    pub fn fit(xs: &[f64], ys: &[f64]) -> AxiomResult<Self> {
        let n = xs.len();
        if n < 3 || ys.len() != n {
            return Err(inv_arg(
                "CubicNaturalSpline::fit requires xs.len() == ys.len() >= 3",
            ));
        }
        ensure_finite(xs, "CubicNaturalSpline::fit xs")?;
        ensure_finite(ys, "CubicNaturalSpline::fit ys")?;

        let mut h = vec![0.0_f64; n - 1];
        for i in 0..(n - 1) {
            let hi = xs[i + 1] - xs[i];
            if !hi.is_finite() || hi <= 0.0 {
                return Err(inv_arg(
                    "CubicNaturalSpline::fit requires strictly increasing xs",
                ));
            }
            h[i] = hi;
        }

        let m_int = n - 2;
        let mut sub = vec![0.0_f64; m_int.saturating_sub(1)];
        let mut diag = vec![0.0_f64; m_int];
        let mut sup = vec![0.0_f64; m_int.saturating_sub(1)];
        let mut rhs = vec![0.0_f64; m_int];

        for k in 0..m_int {
            let i = k + 1;
            let h_prev = h[i - 1];
            let h_curr = h[i];
            diag[k] = 2.0 * (h_prev + h_curr);
            if k > 0 {
                sub[k - 1] = h_prev;
            }
            if k + 1 < m_int {
                sup[k] = h_curr;
            }
            let slope_next = (ys[i + 1] - ys[i]) / h_curr;
            let slope_prev = (ys[i] - ys[i - 1]) / h_prev;
            rhs[k] = 6.0 * (slope_next - slope_prev);
        }

        let m_interior = solve_tridiagonal(
            &sub,
            &diag,
            &sup,
            &rhs,
            "CubicNaturalSpline::fit tridiagonal",
        )?;

        let mut m_sec = Vec::with_capacity(n);
        m_sec.push(0.0);
        m_sec.extend_from_slice(&m_interior);
        m_sec.push(0.0);
        ensure_finite(&m_sec, "CubicNaturalSpline::fit m_sec")?;

        Ok(Self {
            xs: xs.to_vec(),
            ys: ys.to_vec(),
            m_sec,
        })
    }

    #[inline]
    fn locate_interval(&self, x: f64) -> usize {
        let n = self.xs.len();
        let idx = self.xs.partition_point(|&xi| xi <= x);
        idx.saturating_sub(1).min(n - 2)
    }

    /// Evaluate the cubic spline at finite `x` via $O(\log n)$ binary search.
    pub fn eval(&self, x: f64) -> AxiomResult<f64> {
        ensure_scalar_finite(x, "CubicNaturalSpline::eval x")?;
        let i = self.locate_interval(x);
        let h = self.xs[i + 1] - self.xs[i];
        let dx_r = self.xs[i + 1] - x;
        let dx_l = x - self.xs[i];
        let mi = self.m_sec[i];
        let mi1 = self.m_sec[i + 1];

        let cubic = (mi * dx_r * dx_r * dx_r + mi1 * dx_l * dx_l * dx_l) / (6.0 * h);
        let lin_r = (self.ys[i] / h - (mi * h) / 6.0) * dx_r;
        let lin_l = (self.ys[i + 1] / h - (mi1 * h) / 6.0) * dx_l;
        let val = cubic + lin_r + lin_l;
        ensure_scalar_finite(val, "CubicNaturalSpline::eval output")?;
        Ok(val)
    }

    /// Evaluate the exact analytical first derivative $S'(x)$ at finite `x`.
    pub fn eval_deriv(&self, x: f64) -> AxiomResult<f64> {
        ensure_scalar_finite(x, "CubicNaturalSpline::eval_deriv x")?;
        let i = self.locate_interval(x);
        let h = self.xs[i + 1] - self.xs[i];
        let dx_r = self.xs[i + 1] - x;
        let dx_l = x - self.xs[i];
        let mi = self.m_sec[i];
        let mi1 = self.m_sec[i + 1];

        let deriv = (-mi * dx_r * dx_r + mi1 * dx_l * dx_l) / (2.0 * h)
            + (self.ys[i + 1] - self.ys[i]) / h
            - ((mi1 - mi) * h) / 6.0;
        ensure_scalar_finite(deriv, "CubicNaturalSpline::eval_deriv output")?;
        Ok(deriv)
    }
}

/// Salzer second-form barycentric interpolation at Chebyshev-Gauss-Lobatto nodes
/// $x_j = \cos(\pi j / N)$ ($j = 0..=N$) with weights $w_j = (-1)^j \delta_j$
/// ($\delta_0 = \delta_N = 1/2$, else $1$) on $[-1, 1]$.
pub fn barycentric_chebyshev_interp(values_at_cgl: &[f64], query_x: f64) -> AxiomResult<f64> {
    let m = values_at_cgl.len();
    if m < 2 {
        return Err(inv_arg(
            "barycentric_chebyshev_interp requires at least 2 CGL node values",
        ));
    }
    ensure_finite(values_at_cgl, "barycentric_chebyshev_interp values")?;
    ensure_scalar_finite(query_x, "barycentric_chebyshev_interp query_x")?;
    if !(-1.0..=1.0).contains(&query_x) {
        return Err(inv_arg(
            "barycentric_chebyshev_interp requires query_x in [-1.0, 1.0]",
        ));
    }

    let n_poly = m - 1;
    let nodes = cgl_nodes(n_poly);

    for (j, &xj) in nodes.iter().enumerate() {
        if query_x == xj {
            return Ok(values_at_cgl[j]);
        }
    }

    let v_max = values_at_cgl
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    if v_max == 0.0 {
        return Ok(0.0);
    }

    let mut num = NeumaierSum::new();
    let mut den = NeumaierSum::new();
    for (j, (&xj, &fj)) in nodes.iter().zip(values_at_cgl.iter()).enumerate() {
        let delta = if j == 0 || j == n_poly { 0.5 } else { 1.0 };
        let sign = if (j & 1) == 0 { 1.0 } else { -1.0 };
        let kernel = (sign * delta) / (query_x - xj);
        if !kernel.is_finite() {
            return Ok(fj);
        }
        num.push(kernel * (fj / v_max));
        den.push(kernel);
    }

    let den_tot = den.finish();
    let num_tot = num.finish();
    if !den_tot.is_finite() || !num_tot.is_finite() || den_tot == 0.0 {
        return Err(non_finite(
            0,
            "barycentric_chebyshev_interp barycentric ratio overflow",
        ));
    }
    let out = (num_tot / den_tot) * v_max;
    ensure_scalar_finite(out, "barycentric_chebyshev_interp output")?;
    Ok(out)
}

// ============================================================================
// 7. 5-Point Quadratic Savitzky-Golay Smoothing & First Derivative
// ============================================================================

#[inline]
fn apply_stencil5(win: &[f64], coeff: [f64; 5], denom: f64) -> f64 {
    (coeff[0] / denom) * win[0]
        + (coeff[1] / denom) * win[1]
        + (coeff[2] / denom) * win[2]
        + (coeff[3] / denom) * win[3]
        + (coeff[4] / denom) * win[4]
}

#[inline]
fn apply_stencil5_deriv(win: &[f64], coeff: [f64; 5], c_denom: f64, dx: f64) -> f64 {
    let d = c_denom * dx;
    if d.is_finite() && d > 0.0 {
        let w0 = coeff[0] / d;
        let w1 = coeff[1] / d;
        let w2 = coeff[2] / d;
        let w3 = coeff[3] / d;
        let w4 = coeff[4] / d;
        if w0.is_finite() && w1.is_finite() && w2.is_finite() && w3.is_finite() && w4.is_finite() {
            return w0 * win[0] + w1 * win[1] + w2 * win[2] + w3 * win[3] + w4 * win[4];
        }
        return apply_stencil5(win, coeff, c_denom) / dx;
    }
    ((coeff[0] / c_denom) / dx) * win[0]
        + ((coeff[1] / c_denom) / dx) * win[1]
        + ((coeff[2] / c_denom) / dx) * win[2]
        + ((coeff[3] / c_denom) / dx) * win[3]
        + ((coeff[4] / c_denom) / dx) * win[4]
}

/// 5-point quadratic Savitzky-Golay smoothing (`[-3, 12, 17, 12, -3] / 35` interior + exact
/// asymmetric 5-point quadratic boundary stencils) and first derivative
/// (`[-2, -1, 0, 1, 2] / (10 * dx)` interior + exact quadratic boundary derivative stencils).
pub fn savitzky_golay_quadratic_5pt(y: &[f64], dx: f64) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    let n = y.len();
    if n < 5 {
        return Err(inv_arg("savitzky_golay_quadratic_5pt requires y.len() >= 5"));
    }
    ensure_finite(y, "savitzky_golay_quadratic_5pt y")?;
    ensure_scalar_finite(dx, "savitzky_golay_quadratic_5pt dx")?;
    if dx <= 0.0 {
        return Err(inv_arg("savitzky_golay_quadratic_5pt requires dx > 0.0"));
    }

    let mut smooth = vec![0.0_f64; n];
    let mut deriv = vec![0.0_f64; n];

    let left_win = &y[0..5];
    let right_win = &y[(n - 5)..n];

    // Exact 5-point least-squares quadratic boundary evaluations at t = -2, -1 and t = +1, +2
    smooth[0] = apply_stencil5(left_win, [31.0, 9.0, -3.0, -5.0, 3.0], 35.0);
    smooth[1] = apply_stencil5(left_win, [9.0, 13.0, 12.0, 6.0, -5.0], 35.0);
    smooth[n - 2] = apply_stencil5(right_win, [-5.0, 6.0, 12.0, 13.0, 9.0], 35.0);
    smooth[n - 1] = apply_stencil5(right_win, [3.0, -5.0, -3.0, 9.0, 31.0], 35.0);

    deriv[0] = apply_stencil5_deriv(left_win, [-54.0, 13.0, 40.0, 27.0, -26.0], 70.0, dx);
    deriv[1] = apply_stencil5_deriv(left_win, [-34.0, 3.0, 20.0, 17.0, -6.0], 70.0, dx);
    deriv[n - 2] = apply_stencil5_deriv(right_win, [6.0, -17.0, -20.0, -3.0, 34.0], 70.0, dx);
    deriv[n - 1] = apply_stencil5_deriv(right_win, [26.0, -27.0, -40.0, -13.0, 54.0], 70.0, dx);

    for i in 2..(n - 2) {
        let win = &y[(i - 2)..=(i + 2)];
        smooth[i] = apply_stencil5(win, [-3.0, 12.0, 17.0, 12.0, -3.0], 35.0);
        deriv[i] = apply_stencil5_deriv(win, [-2.0, -1.0, 0.0, 1.0, 2.0], 10.0, dx);
    }

    ensure_finite(&smooth, "savitzky_golay_quadratic_5pt smooth")?;
    ensure_finite(&deriv, "savitzky_golay_quadratic_5pt deriv")?;
    Ok((smooth, deriv))
}

// ============================================================================
// 8. Exact Brent-Dekker Bracketed Root Finder
// ============================================================================

#[inline]
fn same_nonzero_sign(x: f64, y: f64) -> bool {
    (x > 0.0 && y > 0.0) || (x < 0.0 && y < 0.0)
}

#[inline]
fn safe_span(b: f64, a: f64) -> f64 {
    let raw = b - a;
    if raw.is_finite() {
        raw
    } else {
        0.5 * b - 0.5 * a
    }
}

/// Exact Brent-Dekker bracketed root finder on $[a, b]$ (`f(a)` and `f(b)` of opposite signs
/// or zero, `tol > 0.0`, `max_iters >= 1`), returning `(root, iters)`.
pub fn brent_root_find(
    a: f64,
    b: f64,
    tol: f64,
    max_iters: usize,
    f: impl Fn(f64) -> f64,
) -> AxiomResult<(f64, usize)> {
    ensure_scalar_finite(a, "brent_root_find a")?;
    ensure_scalar_finite(b, "brent_root_find b")?;
    ensure_scalar_finite(tol, "brent_root_find tol")?;
    if tol <= 0.0 || max_iters == 0 {
        return Err(inv_arg(
            "brent_root_find requires tol > 0.0 and max_iters >= 1",
        ));
    }

    let mut a_cur = a;
    let mut b_cur = b;
    let mut fa = f(a_cur);
    if !fa.is_finite() {
        return Err(non_finite(0, "brent_root_find f(a)"));
    }
    let mut fb = f(b_cur);
    if !fb.is_finite() {
        return Err(non_finite(1, "brent_root_find f(b)"));
    }

    if fa == 0.0 {
        return Ok((a_cur, 0));
    }
    if fb == 0.0 {
        return Ok((b_cur, 0));
    }
    if same_nonzero_sign(fa, fb) {
        return Err(inv_arg("brent_root_find root is not bracketed on [a, b]"));
    }

    let mut c = a_cur;
    let mut fc = fa;
    let mut d = safe_span(b_cur, a_cur);
    let mut e = d;

    if fc.abs() < fb.abs() {
        a_cur = b_cur;
        b_cur = c;
        c = a_cur;
        fa = fb;
        fb = fc;
        fc = fa;
    }

    for iter in 1..=max_iters {
        let tol1 = 2.0 * f64::EPSILON * b_cur.abs() + 0.5 * tol;
        let raw_cb = c - b_cur;
        let xm = if raw_cb.is_finite() {
            0.5 * raw_cb
        } else {
            0.5 * c - 0.5 * b_cur
        };
        if fb == 0.0 || xm.abs() <= tol1 {
            return Ok((b_cur, iter));
        }

        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q) = if a_cur == c
                || (0.5 * a_cur - 0.5 * c).abs() <= 0.5 * f64::EPSILON * a_cur.abs().max(c.abs())
            {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q0 = fa / fc;
                let r0 = fb / fc;
                let ba = b_cur - a_cur;
                if ba.is_finite() {
                    (
                        s * (2.0 * xm * q0 * (q0 - r0) - ba * (r0 - 1.0)),
                        (q0 - 1.0) * (r0 - 1.0) * (s - 1.0),
                    )
                } else {
                    (f64::NAN, 0.0)
                }
            };
            if p > 0.0 {
                q = -q;
            }
            p = p.abs();
            let bound1 = 3.0 * xm * q - (tol1 * q).abs();
            let bound2 = (e * q).abs();
            if p.is_finite() && q.is_finite() && q != 0.0 && 2.0 * p < bound1.min(bound2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }

        a_cur = b_cur;
        fa = fb;
        if d.abs() > tol1 {
            b_cur += d;
        } else if xm >= 0.0 {
            b_cur += tol1;
        } else {
            b_cur -= tol1;
        }

        fb = f(b_cur);
        if !fb.is_finite() {
            return Err(non_finite(iter, "brent_root_find f(x)"));
        }

        if same_nonzero_sign(fb, fc) {
            c = a_cur;
            fc = fa;
            d = safe_span(b_cur, a_cur);
            e = d;
        }
        if fc.abs() < fb.abs() {
            a_cur = b_cur;
            b_cur = c;
            c = a_cur;
            fa = fb;
            fb = fc;
            fc = fa;
        }

        let tol_now = 2.0 * f64::EPSILON * b_cur.abs() + 0.5 * tol;
        let raw_cb_now = c - b_cur;
        let xm_now = if raw_cb_now.is_finite() {
            0.5 * raw_cb_now
        } else {
            0.5 * c - 0.5 * b_cur
        };
        if fb == 0.0 || xm_now.abs() <= tol_now {
            return Ok((b_cur, iter));
        }
    }

    Err(inv_arg(
        "brent_root_find failed to converge within max_iters",
    ))
}

// ============================================================================
// 9. Good Broyden Quasi-Newton Nonlinear System Solver with FD Refresh & Armijo
// ============================================================================

fn eval_vec_cb(n: usize, x: &[f64], f: &impl Fn(&[f64]) -> Vec<f64>, ctx: &str) -> AxiomResult<Vec<f64>> {
    let fx = f(x);
    if fx.len() != n {
        return Err(AxiomError::ShapeMismatch {
            expected: vec![n],
            actual: vec![fx.len()],
        });
    }
    ensure_finite(&fx, ctx)?;
    Ok(fx)
}

fn central_fd_jacobian(
    x: &[f64],
    f: &impl Fn(&[f64]) -> Vec<f64>,
    ctx: &str,
) -> AxiomResult<Vec<f64>> {
    let n = x.len();
    let nn = checked_mat_len(n, n)?;
    let mut jac = vec![0.0_f64; nn];
    let mut x_pert = x.to_vec();

    for j in 0..n {
        let h = 1e-7 * (1.0 + x[j].abs());
        let xp = x[j] + h;
        let xm = x[j] - h;
        if !h.is_finite() || h <= 0.0 || !xp.is_finite() || !xm.is_finite() {
            return Err(non_finite(j, ctx));
        }
        x_pert[j] = xp;
        let fp = eval_vec_cb(n, &x_pert, f, ctx)?;
        x_pert[j] = xm;
        let fm = eval_vec_cb(n, &x_pert, f, ctx)?;
        x_pert[j] = x[j];

        let inv_2h = 1.0 / (xp - xm);
        for i in 0..n {
            jac[i * n + j] = (fp[i] - fm[i]) * inv_2h;
        }
    }
    ensure_finite(&jac, ctx)?;
    Ok(jac)
}

fn damped_newton_direction(n: usize, jac: &[f64], fx: &[f64]) -> AxiomResult<Vec<f64>> {
    let neg_fx: Vec<f64> = fx.iter().map(|&v| -v).collect();
    if let Ok((p, _)) = lu_solve_f64(n, jac, &neg_fx) {
        return Ok(p);
    }
    // Regularized Levenberg-Marquardt fallback (J^T J + mu I) p = -J^T F
    let j_max = jac.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if !j_max.is_finite() || j_max <= 0.0 {
        return Err(inv_arg("broyden_nonlinear_solve zero Jacobian"));
    }
    let scale = j_max;
    let mut jtj = vec![0.0_f64; n * n];
    let mut neg_jtf = vec![0.0_f64; n];
    for r in 0..n {
        let fr = fx[r] / scale;
        for i in 0..n {
            let jri = jac[r * n + i] / scale;
            neg_jtf[i] -= jri * fr;
            for j in 0..n {
                jtj[i * n + j] += jri * (jac[r * n + j] / scale);
            }
        }
    }
    for i in 0..n {
        jtj[i * n + i] += 1e-8;
    }
    let (p_scaled, _) = lu_solve_f64(n, &jtj, &neg_jtf)?;
    ensure_finite(&p_scaled, "broyden_nonlinear_solve damped step")?;
    Ok(p_scaled)
}

/// Nonlinear system $F(x) = 0$ solver using central finite-difference initial Jacobian,
/// Good Broyden rank-1 Jacobian updates, automatic FD Jacobian refresh on stall, and
/// Armijo backtracking line search on $\|F(x)\|_2^2$, returning `(x_sol, residual_norm, iters)`.
pub fn broyden_nonlinear_solve(
    x0: &[f64],
    tol: f64,
    max_iters: usize,
    f: impl Fn(&[f64]) -> Vec<f64>,
) -> AxiomResult<(Vec<f64>, f64, usize)> {
    let n = x0.len();
    if n == 0 || max_iters == 0 {
        return Err(inv_arg(
            "broyden_nonlinear_solve requires non-empty x0 and max_iters >= 1",
        ));
    }
    let _ = checked_mat_len(n, n)?;
    ensure_finite(x0, "broyden_nonlinear_solve x0")?;
    ensure_scalar_finite(tol, "broyden_nonlinear_solve tol")?;
    if tol <= 0.0 {
        return Err(inv_arg("broyden_nonlinear_solve requires tol > 0.0"));
    }

    let mut x = x0.to_vec();
    let mut fx = eval_vec_cb(n, &x, &f, "broyden_nonlinear_solve F(x0)")?;
    let mut res_norm = norm2(&fx);
    ensure_scalar_finite(res_norm, "broyden_nonlinear_solve initial norm")?;
    if res_norm <= tol {
        return Ok((x, res_norm, 0));
    }

    let mut b_jac = central_fd_jacobian(&x, &f, "broyden_nonlinear_solve initial Jacobian")?;
    let mut jac_is_fresh = true;

    for iter in 1..=max_iters {
        let mut step_accepted = None;

        for _attempt in 0..2 {
            let p_res = damped_newton_direction(n, &b_jac, &fx);
            let p = match p_res {
                Ok(dir) => dir,
                Err(_) if !jac_is_fresh => {
                    b_jac = central_fd_jacobian(&x, &f, "broyden_nonlinear_solve FD refresh")?;
                    jac_is_fresh = true;
                    continue;
                }
                Err(e) => return Err(e),
            };

            let mut alpha = 1.0_f64;
            let mut found = None;
            for _ls in 0..22 {
                let x_trial: Vec<f64> = x
                    .iter()
                    .zip(p.iter())
                    .map(|(&xi, &pi)| xi + alpha * pi)
                    .collect();
                ensure_finite(&x_trial, "broyden_nonlinear_solve x_trial")?;
                let fx_trial = eval_vec_cb(n, &x_trial, &f, "broyden_nonlinear_solve F(x_trial)")?;
                let trial_norm = norm2(&fx_trial);
                ensure_scalar_finite(trial_norm, "broyden_nonlinear_solve trial_norm")?;

                // Armijo condition on ||F||_2^2: ||F(x + a p)||_2^2 <= (1 - 2 c1 a) ||F(x)||_2^2
                let armijo_factor = (1.0 - 2e-4 * alpha).sqrt();
                if trial_norm <= armijo_factor * res_norm {
                    found = Some((x_trial, fx_trial, trial_norm));
                    break;
                }
                alpha *= 0.5;
            }

            if let Some(acc) = found {
                step_accepted = Some(acc);
                break;
            } else if !jac_is_fresh {
                b_jac = central_fd_jacobian(&x, &f, "broyden_nonlinear_solve FD refresh")?;
                jac_is_fresh = true;
            } else {
                break;
            }
        }

        let Some((x_new, fx_new, res_new)) = step_accepted else {
            return Err(inv_arg(
                "broyden_nonlinear_solve line search stalled at non-root stationary point",
            ));
        };

        if res_new <= tol {
            return Ok((x_new, res_new, iter));
        }

        // Good Broyden rank-1 update: B_{k+1} = B_k + ((y - B_k s) s^T) / (s^T s)
        let s: Vec<f64> = x_new.iter().zip(x.iter()).map(|(&xn, &xo)| xn - xo).collect();
        let y: Vec<f64> = fx_new
            .iter()
            .zip(fx.iter())
            .map(|(&fn_i, &fo_i)| fn_i - fo_i)
            .collect();
        let s_norm = norm2(&s);
        if s_norm.is_finite() && s_norm > 0.0 {
            let s_unit: Vec<f64> = s.iter().map(|&si| si / s_norm).collect();
            for i in 0..n {
                let mut bs_i = 0.0_f64;
                for j in 0..n {
                    bs_i += b_jac[i * n + j] * s[j];
                }
                let diff_scaled = (y[i] - bs_i) / s_norm;
                for j in 0..n {
                    b_jac[i * n + j] += diff_scaled * s_unit[j];
                }
            }
            ensure_finite(&b_jac, "broyden_nonlinear_solve Broyden update")?;
            jac_is_fresh = false;
        } else {
            b_jac = central_fd_jacobian(&x_new, &f, "broyden_nonlinear_solve FD refresh")?;
            jac_is_fresh = true;
        }

        x = x_new;
        fx = fx_new;
        res_norm = res_new;
    }

    Err(inv_arg(
        "broyden_nonlinear_solve failed to converge within max_iters",
    ))
}

// ============================================================================
// 10. L-Stable Implicit Backward Euler Stiff ODE Integrator
// ============================================================================

fn eval_ode_rhs(
    d: usize,
    t: f64,
    y: &[f64],
    rhs: &impl Fn(f64, &[f64]) -> Vec<f64>,
    ctx: &str,
) -> AxiomResult<Vec<f64>> {
    let fy = rhs(t, y);
    if fy.len() != d {
        return Err(AxiomError::ShapeMismatch {
            expected: vec![d],
            actual: vec![fy.len()],
        });
    }
    ensure_finite(&fy, ctx)?;
    Ok(fy)
}

/// L-stable implicit Backward Euler stiff ODE integrator solving
/// $y_{k+1} - y_k - \Delta t \, f(t_{k+1}, y_{k+1}) = 0$ at each step via Newton-Raphson
/// (up to 15 Newton iterations with finite-difference Jacobian $I - \Delta t J_f$ and [`lu_solve_f64`]).
pub fn implicit_backward_euler_ode(
    y0: &[f64],
    t0: f64,
    t1: f64,
    steps: usize,
    rhs: impl Fn(f64, &[f64]) -> Vec<f64>,
) -> AxiomResult<Vec<f64>> {
    let d = y0.len();
    if d == 0 || steps == 0 {
        return Err(inv_arg(
            "implicit_backward_euler_ode requires non-empty y0 and steps >= 1",
        ));
    }
    let dd = checked_mat_len(d, d)?;
    ensure_finite(y0, "implicit_backward_euler_ode y0")?;
    ensure_scalar_finite(t0, "implicit_backward_euler_ode t0")?;
    ensure_scalar_finite(t1, "implicit_backward_euler_ode t1")?;
    if t1 < t0 {
        return Err(inv_arg("implicit_backward_euler_ode requires t1 >= t0"));
    }

    if t1 == t0 {
        let _ = eval_ode_rhs(d, t0, y0, &rhs, "implicit_backward_euler_ode rhs")?;
        return Ok(y0.to_vec());
    }

    let span = t1 - t0;
    ensure_scalar_finite(span, "implicit_backward_euler_ode t1 - t0")?;
    let dt_nom = span / (steps as f64);
    let mut y = y0.to_vec();
    let mut t_cur = t0;

    for step in 0..steps {
        let t_next = if step + 1 == steps {
            t1
        } else {
            t0 + ((step + 1) as f64) * dt_nom
        };
        let dt = t_next - t_cur;

        let mut z = y.clone();
        let mut fz = eval_ode_rhs(d, t_next, &z, &rhs, "implicit_backward_euler_ode rhs")?;
        let mut g: Vec<f64> = (0..d).map(|i| z[i] - y[i] - dt * fz[i]).collect();
        ensure_finite(&g, "implicit_backward_euler_ode residual")?;

        let mut converged = false;
        let mut jg = vec![0.0_f64; dd];
        let mut z_pert = vec![0.0_f64; d];

        for _newton in 0..15 {
            let scale = norm2(&y).max(norm2(&z)).max(dt * norm2(&fz));
            ensure_scalar_finite(scale, "implicit_backward_euler_ode scale")?;
            let g_norm = norm2(&g);
            ensure_scalar_finite(g_norm, "implicit_backward_euler_ode residual norm")?;
            if g_norm <= 1e-12 * scale {
                converged = true;
                break;
            }

            z_pert.copy_from_slice(&z);
            for j in 0..d {
                let ref_mag = z[j].abs().max(y[j].abs());
                let base = if ref_mag > 0.0 {
                    ref_mag.max(1e-150)
                } else {
                    1.0
                };
                let h = 1e-7 * base;
                let zp = z[j] + h;
                let zm = z[j] - h;
                if !h.is_finite() || h <= 0.0 || !zp.is_finite() || !zm.is_finite() || zp == zm {
                    return Err(non_finite(j, "implicit_backward_euler_ode FD perturbation"));
                }
                z_pert[j] = zp;
                let fp = eval_ode_rhs(d, t_next, &z_pert, &rhs, "implicit_backward_euler_ode FD+")?;
                z_pert[j] = zm;
                let fm = eval_ode_rhs(d, t_next, &z_pert, &rhs, "implicit_backward_euler_ode FD-")?;
                z_pert[j] = z[j];

                let inv_2h = 1.0 / (zp - zm);
                for i in 0..d {
                    let df_ij = (fp[i] - fm[i]) * inv_2h;
                    jg[i * d + j] = (if i == j { 1.0 } else { 0.0 }) - dt * df_ij;
                }
            }
            ensure_finite(&jg, "implicit_backward_euler_ode Newton Jacobian")?;

            let neg_g: Vec<f64> = g.iter().map(|&gi| -gi).collect();
            let (delta, _) = lu_solve_f64(d, &jg, &neg_g)?;

            // Damped backtracking guard for strongly nonlinear stiff steps
            let mut alpha = 1.0_f64;
            let mut accepted = None;
            for _ls in 0..10 {
                let z_trial: Vec<f64> = z
                    .iter()
                    .zip(delta.iter())
                    .map(|(&zi, &di)| zi + alpha * di)
                    .collect();
                ensure_finite(&z_trial, "implicit_backward_euler_ode z_trial")?;
                let f_trial = eval_ode_rhs(
                    d,
                    t_next,
                    &z_trial,
                    &rhs,
                    "implicit_backward_euler_ode trial rhs",
                )?;
                let g_trial: Vec<f64> = (0..d)
                    .map(|i| z_trial[i] - y[i] - dt * f_trial[i])
                    .collect();
                ensure_finite(&g_trial, "implicit_backward_euler_ode g_trial")?;
                let gt_norm = norm2(&g_trial);
                ensure_scalar_finite(gt_norm, "implicit_backward_euler_ode gt_norm")?;
                let trial_scale = norm2(&y).max(norm2(&z_trial)).max(dt * norm2(&f_trial));
                ensure_scalar_finite(trial_scale, "implicit_backward_euler_ode trial_scale")?;
                if gt_norm < g_norm || gt_norm <= 1e-12 * trial_scale {
                    accepted = Some((z_trial, f_trial, g_trial, gt_norm));
                    break;
                }
                alpha *= 0.5;
            }

            let Some((z_new, f_new, g_new, gt_norm)) = accepted else {
                return Err(inv_arg(
                    "implicit_backward_euler_ode Newton line search failed",
                ));
            };
            let step_norm = alpha * norm2(&delta);
            ensure_scalar_finite(step_norm, "implicit_backward_euler_ode step_norm")?;
            z = z_new;
            fz = f_new;
            g = g_new;
            let new_scale = norm2(&y).max(norm2(&z)).max(dt * norm2(&fz));
            ensure_scalar_finite(new_scale, "implicit_backward_euler_ode new_scale")?;
            if gt_norm <= 1e-11 * new_scale
                || (step_norm <= 1e-12 * new_scale && gt_norm <= 1e-9 * new_scale)
            {
                converged = true;
                break;
            }
        }

        if !converged {
            return Err(inv_arg(
                "implicit_backward_euler_ode Newton failed to converge in 15 iterations",
            ));
        }

        y = z;
        t_cur = t_next;
    }

    ensure_finite(&y, "implicit_backward_euler_ode output")?;
    Ok(y)
}

// ============================================================================
// 11. Dormand-Prince 5(4) Adaptive Step-Size ODE Solver (RK45)
// ============================================================================

fn wrms_norm(vec: &[f64], ref_a: &[f64], ref_b: &[f64], atol: f64, rtol: f64) -> AxiomResult<f64> {
    let d = vec.len();
    let mut scaled = Vec::with_capacity(d);
    for i in 0..d {
        let sc = atol + rtol * ref_a[i].abs().max(ref_b[i].abs());
        if !sc.is_finite() || sc <= 0.0 {
            return Err(non_finite(i, "rk45_dormand_prince_adaptive error scale"));
        }
        let r = vec[i] / sc;
        if !r.is_finite() {
            return Err(non_finite(i, "rk45_dormand_prince_adaptive error ratio"));
        }
        scaled.push(r);
    }
    let nrm = norm2(&scaled) / (d as f64).sqrt();
    ensure_scalar_finite(nrm, "rk45_dormand_prince_adaptive wrms")?;
    Ok(nrm)
}

/// Embedded Dormand-Prince 5(4) (`DOPRI5`) adaptive step-size explicit Runge-Kutta ODE solver
/// (`t1 > t0`, `rtol > 0.0`, `atol > 0.0`, `max_steps >= 1`), returning `(y_final, accepted_steps)`.
pub fn rk45_dormand_prince_adaptive(
    y0: &[f64],
    t0: f64,
    t1: f64,
    rtol: f64,
    atol: f64,
    max_steps: usize,
    rhs: impl Fn(f64, &[f64]) -> Vec<f64>,
) -> AxiomResult<(Vec<f64>, usize)> {
    let d = y0.len();
    if d == 0 || max_steps == 0 {
        return Err(inv_arg(
            "rk45_dormand_prince_adaptive requires non-empty y0 and max_steps >= 1",
        ));
    }
    ensure_finite(y0, "rk45_dormand_prince_adaptive y0")?;
    ensure_scalar_finite(t0, "rk45_dormand_prince_adaptive t0")?;
    ensure_scalar_finite(t1, "rk45_dormand_prince_adaptive t1")?;
    ensure_scalar_finite(rtol, "rk45_dormand_prince_adaptive rtol")?;
    ensure_scalar_finite(atol, "rk45_dormand_prince_adaptive atol")?;
    if t1 <= t0 || rtol <= 0.0 || atol <= 0.0 {
        return Err(inv_arg(
            "rk45_dormand_prince_adaptive requires t1 > t0, rtol > 0.0, and atol > 0.0",
        ));
    }

    let span = t1 - t0;
    ensure_scalar_finite(span, "rk45_dormand_prince_adaptive t1 - t0")?;

    let mut t = t0;
    let mut y = y0.to_vec();
    let mut k1 = eval_ode_rhs(d, t, &y, &rhs, "rk45_dormand_prince_adaptive k1")?;

    let d0 = wrms_norm(&y, &y, &y, atol, rtol)?;
    let d1 = wrms_norm(&k1, &y, &y, atol, rtol)?;
    let h_floor = (span * 1e-12).max(f64::MIN_POSITIVE).min(span);
    let mut h = if d0 < 1e-5 || d1 < 1e-5 {
        (1e-6 * span).max(h_floor)
    } else {
        (0.01 * (d0 / d1)).clamp(h_floor, span)
    };

    let mut accepted_steps = 0usize;
    let mut consecutive_rejects = 0usize;
    let mut stage = vec![0.0_f64; d];

    loop {
        if t >= t1 {
            break;
        }
        if accepted_steps >= max_steps {
            return Err(inv_arg(
                "rk45_dormand_prince_adaptive exceeded max_steps before reaching t1",
            ));
        }
        if t + h > t1 {
            h = t1 - t;
        }
        let h_min = (16.0 * f64::EPSILON * t.abs().max(t1.abs())).max(f64::MIN_POSITIVE);
        if h <= 0.0 || (h < h_min && (t1 - t) > h_min) {
            return Err(inv_arg("rk45_dormand_prince_adaptive step size underflow"));
        }

        // Stage 2: c2 = 1/5
        for i in 0..d {
            stage[i] = y[i] + h * (1.0 / 5.0) * k1[i];
        }
        ensure_finite(&stage, "rk45 stage 2")?;
        let k2 = eval_ode_rhs(d, t + (1.0 / 5.0) * h, &stage, &rhs, "rk45 k2")?;

        // Stage 3: c3 = 3/10
        for i in 0..d {
            stage[i] = y[i] + h * ((3.0 / 40.0) * k1[i] + (9.0 / 40.0) * k2[i]);
        }
        ensure_finite(&stage, "rk45 stage 3")?;
        let k3 = eval_ode_rhs(d, t + (3.0 / 10.0) * h, &stage, &rhs, "rk45 k3")?;

        // Stage 4: c4 = 4/5
        for i in 0..d {
            stage[i] = y[i]
                + h * ((44.0 / 45.0) * k1[i] - (56.0 / 15.0) * k2[i] + (32.0 / 9.0) * k3[i]);
        }
        ensure_finite(&stage, "rk45 stage 4")?;
        let k4 = eval_ode_rhs(d, t + (4.0 / 5.0) * h, &stage, &rhs, "rk45 k4")?;

        // Stage 5: c5 = 8/9
        for i in 0..d {
            stage[i] = y[i]
                + h * ((19_372.0 / 6_561.0) * k1[i] - (25_360.0 / 2_187.0) * k2[i]
                    + (64_448.0 / 6_561.0) * k3[i]
                    - (212.0 / 729.0) * k4[i]);
        }
        ensure_finite(&stage, "rk45 stage 5")?;
        let k5 = eval_ode_rhs(d, t + (8.0 / 9.0) * h, &stage, &rhs, "rk45 k5")?;

        // Stage 6: c6 = 1
        for i in 0..d {
            stage[i] = y[i]
                + h * ((9_017.0 / 3_168.0) * k1[i] - (355.0 / 33.0) * k2[i]
                    + (46_732.0 / 5_247.0) * k3[i]
                    + (49.0 / 176.0) * k4[i]
                    - (5_103.0 / 18_656.0) * k5[i]);
        }
        ensure_finite(&stage, "rk45 stage 6")?;
        let k6 = eval_ode_rhs(d, t + h, &stage, &rhs, "rk45 k6")?;

        // 5th-order solution y_next (c7 = 1, FSAL)
        let mut y_next = vec![0.0_f64; d];
        for i in 0..d {
            y_next[i] = y[i]
                + h * ((35.0 / 384.0) * k1[i]
                    + (500.0 / 1_113.0) * k3[i]
                    + (125.0 / 192.0) * k4[i]
                    - (2_187.0 / 6_784.0) * k5[i]
                    + (11.0 / 84.0) * k6[i]);
        }
        ensure_finite(&y_next, "rk45 y_next")?;
        let k7 = eval_ode_rhs(d, t + h, &y_next, &rhs, "rk45 k7")?;

        // Exact 5(4) embedded error vector
        let mut err_vec = vec![0.0_f64; d];
        for i in 0..d {
            err_vec[i] = h
                * ((71.0 / 57_600.0) * k1[i] - (71.0 / 16_695.0) * k3[i]
                    + (71.0 / 1_920.0) * k4[i]
                    - (17_253.0 / 339_200.0) * k5[i]
                    + (22.0 / 525.0) * k6[i]
                    - (1.0 / 40.0) * k7[i]);
        }
        ensure_finite(&err_vec, "rk45 err_vec")?;
        let err_nrm = wrms_norm(&err_vec, &y, &y_next, atol, rtol)?;

        if err_nrm <= 1.0 {
            t += h;
            let snap_tol = (16.0 * f64::EPSILON * t.abs().max(t1.abs())).max(f64::MIN_POSITIVE);
            if (t1 - t).abs() <= snap_tol {
                t = t1;
            }
            y = y_next;
            k1 = k7;
            accepted_steps += 1;
            consecutive_rejects = 0;

            let fac = if err_nrm == 0.0 {
                5.0
            } else {
                (0.9 * err_nrm.powf(-0.2)).clamp(0.2, 5.0)
            };
            h *= fac;
        } else {
            consecutive_rejects += 1;
            if consecutive_rejects > 64 {
                return Err(inv_arg(
                    "rk45_dormand_prince_adaptive excessive step rejections (stiff or singular rhs)",
                ));
            }
            let fac = (0.9 * err_nrm.powf(-0.2)).clamp(0.1, 0.5);
            h *= fac;
        }
    }

    ensure_finite(&y, "rk45_dormand_prince_adaptive output")?;
    Ok((y, accepted_steps))
}

// ============================================================================
// 12. Symplectic Velocity-Verlet Hamiltonian Integrator
// ============================================================================

/// Second-order symplectic Velocity-Verlet Hamiltonian integrator:
/// $p_{n+1/2} = p_n + \frac{\Delta t}{2} F(q_n)$,
/// $q_{n+1} = q_n + \Delta t \frac{p_{n+1/2}}{m}$,
/// $p_{n+1} = p_{n+1/2} + \frac{\Delta t}{2} F(q_{n+1})$.
pub fn velocity_verlet_symplectic(
    q0: &[f64],
    p0: &[f64],
    mass: f64,
    dt: f64,
    steps: usize,
    force_fn: impl Fn(&[f64]) -> Vec<f64>,
) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    let d = q0.len();
    if d == 0 || p0.len() != d {
        return Err(inv_arg(
            "velocity_verlet_symplectic requires non-empty q0 and q0.len() == p0.len()",
        ));
    }
    ensure_finite(q0, "velocity_verlet_symplectic q0")?;
    ensure_finite(p0, "velocity_verlet_symplectic p0")?;
    ensure_scalar_finite(mass, "velocity_verlet_symplectic mass")?;
    ensure_scalar_finite(dt, "velocity_verlet_symplectic dt")?;
    if mass <= 0.0 {
        return Err(inv_arg("velocity_verlet_symplectic requires mass > 0.0"));
    }

    let mut q = q0.to_vec();
    let mut p = p0.to_vec();
    let mut force = eval_vec_cb(d, &q, &force_fn, "velocity_verlet_symplectic force")?;

    let half_dt = 0.5 * dt;
    let dt_inv_m = dt / mass;
    ensure_scalar_finite(dt_inv_m, "velocity_verlet_symplectic dt / mass")?;

    for _ in 0..steps {
        for (pi, &fi) in p.iter_mut().zip(force.iter()) {
            *pi += half_dt * fi;
        }
        ensure_finite(&p, "velocity_verlet_symplectic half-step momentum")?;

        for (qi, &pi) in q.iter_mut().zip(p.iter()) {
            *qi += dt_inv_m * pi;
        }
        ensure_finite(&q, "velocity_verlet_symplectic position")?;

        force = eval_vec_cb(d, &q, &force_fn, "velocity_verlet_symplectic force")?;
        for (pi, &fi) in p.iter_mut().zip(force.iter()) {
            *pi += half_dt * fi;
        }
        ensure_finite(&p, "velocity_verlet_symplectic momentum")?;
    }

    Ok((q, p))
}

// ============================================================================
// 13. Constrained Quadratic Programming: Box-QP & Augmented Lagrangian Eq-QP
// ============================================================================

fn validate_symmetric_psd(n: usize, q: &[f64], ctx: &str) -> AxiomResult<f64> {
    let q_max = q.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let eig = jacobi_symmetric_eigen_f64(n, q, 60)?;
    let min_ev = eig.eigenvalues.last().copied().unwrap_or(0.0);
    if min_ev < -1e-10 * q_max {
        return Err(inv_arg(ctx));
    }
    Ok(eig.eigenvalues.first().copied().unwrap_or(0.0).max(0.0))
}

fn sym_matvec(n: usize, q: &[f64], x: &[f64], out: &mut [f64]) {
    for (i, slot) in out.iter_mut().enumerate().take(n) {
        let mut s = 0.0_f64;
        for j in 0..n {
            s += q[i * n + j] * x[j];
        }
        *slot = s;
    }
}

#[inline]
fn box_pg_component(xi: f64, gi: f64, loi: f64, hii: f64, alpha_ref: f64) -> f64 {
    let lo_bound = (xi - hii) / alpha_ref;
    let hi_bound = (xi - loi) / alpha_ref;
    if lo_bound <= hi_bound {
        gi.clamp(lo_bound, hi_bound)
    } else {
        (xi - (xi - alpha_ref * gi).clamp(loi, hii)) / alpha_ref
    }
}

/// Minimizes $\frac{1}{2} x^T Q x + c^T x$ subject to $\text{lo}_i \le x_i \le \text{hi}_i$
/// (`lo[i] <= hi[i]`, symmetric PSD/SPD `Q`) via spectral Armijo / exact-step projected gradient.
pub fn projected_gradient_box_qp(
    n: usize,
    q_spd: &[f64],
    c_lin: &[f64],
    lo: &[f64],
    hi: &[f64],
    max_iters: usize,
    tol: f64,
) -> AxiomResult<Vec<f64>> {
    let nn = checked_mat_len(n, n)?;
    if n == 0
        || max_iters == 0
        || q_spd.len() != nn
        || c_lin.len() != n
        || lo.len() != n
        || hi.len() != n
    {
        return Err(inv_arg("projected_gradient_box_qp dimension mismatch"));
    }
    ensure_finite(q_spd, "projected_gradient_box_qp Q")?;
    ensure_finite(c_lin, "projected_gradient_box_qp c")?;
    ensure_finite(lo, "projected_gradient_box_qp lo")?;
    ensure_finite(hi, "projected_gradient_box_qp hi")?;
    ensure_scalar_finite(tol, "projected_gradient_box_qp tol")?;
    if tol <= 0.0 {
        return Err(inv_arg("projected_gradient_box_qp requires tol > 0.0"));
    }
    for i in 0..n {
        if lo[i] > hi[i] {
            return Err(inv_arg(
                "projected_gradient_box_qp requires lo[i] <= hi[i] for all i",
            ));
        }
    }

    let l_max = validate_symmetric_psd(
        n,
        q_spd,
        "projected_gradient_box_qp requires symmetric PSD/SPD matrix Q",
    )?;

    let mut x: Vec<f64> = (0..n).map(|i| 0.0_f64.clamp(lo[i], hi[i])).collect();

    // Degenerate Q == 0 (separable box LP): closed-form exact solution in O(n)
    if l_max == 0.0 {
        for i in 0..n {
            x[i] = if c_lin[i] > 0.0 {
                lo[i]
            } else if c_lin[i] < 0.0 {
                hi[i]
            } else {
                x[i]
            };
        }
        return Ok(x);
    }

    let alpha_ref = (1.0 / l_max).min(1e300);
    let alpha_lo = (1e-8 * alpha_ref).max(f64::MIN_POSITIVE);
    let alpha_hi = (1e8 * alpha_ref).min(1e300);
    let mut alpha_bb = alpha_ref;
    let mut qx = vec![0.0_f64; n];
    let mut qd = vec![0.0_f64; n];
    let mut grad = vec![0.0_f64; n];

    sym_matvec(n, q_spd, &x, &mut qx);
    ensure_finite(&qx, "projected_gradient_box_qp Qx")?;
    for i in 0..n {
        grad[i] = qx[i] + c_lin[i];
    }
    ensure_finite(&grad, "projected_gradient_box_qp grad")?;

    for _iter in 0..max_iters {
        let pg_map: Vec<f64> = (0..n)
            .map(|i| box_pg_component(x[i], grad[i], lo[i], hi[i], alpha_ref))
            .collect();
        let pg_norm = norm2(&pg_map);
        ensure_scalar_finite(pg_norm, "projected_gradient_box_qp pg_norm")?;
        if pg_norm <= tol {
            break;
        }

        // Armijo backtracking along projected arc z(beta) = proj(x - beta * grad)
        let mut beta = alpha_bb;
        let mut d_vec = vec![0.0_f64; n];
        for _ls in 0..30 {
            let mut all_finite = true;
            for i in 0..n {
                let lo_shift = lo[i] - x[i];
                let hi_shift = hi[i] - x[i];
                let di = (-beta * grad[i]).clamp(lo_shift, hi_shift);
                if !di.is_finite() {
                    all_finite = false;
                    break;
                }
                d_vec[i] = di;
            }
            if !all_finite {
                beta *= 0.5;
                continue;
            }
            sym_matvec(n, q_spd, &d_vec, &mut qd);
            if qd.iter().any(|v| !v.is_finite()) {
                beta *= 0.5;
                continue;
            }
            let gd = dot64(&grad, &d_vec);
            let dqd = dot64(&d_vec, &qd);
            let df_arc = gd + 0.5 * dqd;
            if gd.is_finite() && dqd.is_finite() && df_arc.is_finite() && df_arc <= 1e-4 * gd {
                break;
            }
            beta *= 0.5;
        }

        // Exact 1D quadratic step along feasible direction d_vec
        ensure_finite(&d_vec, "projected_gradient_box_qp d_vec")?;
        sym_matvec(n, q_spd, &d_vec, &mut qd);
        ensure_finite(&qd, "projected_gradient_box_qp Qd")?;
        let gd = dot64(&grad, &d_vec);
        let dqd = dot64(&d_vec, &qd);
        ensure_scalar_finite(gd, "projected_gradient_box_qp gd")?;
        ensure_scalar_finite(dqd, "projected_gradient_box_qp dQd")?;
        if gd >= 0.0 {
            break;
        }

        let grad_norm = norm2(&grad);
        let d_norm = norm2(&d_vec);
        let is_zero_curv =
            dqd <= 0.0 || (d_norm > 0.0 && grad_norm.is_finite() && (dqd / d_norm) <= 1e-30 * grad_norm);
        if is_zero_curv {
            // Zero-curvature PSD descent direction: jump directly to the box boundary along d_vec
            let d_max = d_vec.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if d_max > 0.0 {
                let mut hat_tau_max = f64::INFINITY;
                let mut hit_idx = None;
                for i in 0..n {
                    let hat_di_abs = d_vec[i].abs() / d_max;
                    if hat_di_abs == 0.0 {
                        continue;
                    }
                    let half_rem = if d_vec[i] > 0.0 {
                        (0.5 * hi[i] - 0.5 * x[i]).max(0.0)
                    } else {
                        (0.5 * x[i] - 0.5 * lo[i]).max(0.0)
                    };
                    let cand_tau = half_rem / hat_di_abs;
                    if cand_tau < hat_tau_max {
                        hat_tau_max = cand_tau;
                        hit_idx = Some(i);
                    }
                }
                if hat_tau_max.is_finite() {
                    for i in 0..n {
                        if d_vec[i] == 0.0 {
                            continue;
                        }
                        if Some(i) == hit_idx {
                            x[i] = if d_vec[i] > 0.0 { hi[i] } else { lo[i] };
                        } else {
                            let half_step = hat_tau_max * (d_vec[i] / d_max);
                            x[i] = ((x[i] + half_step) + half_step).clamp(lo[i], hi[i]);
                        }
                    }
                }
            }
            ensure_finite(&x, "projected_gradient_box_qp x")?;
            sym_matvec(n, q_spd, &x, &mut qx);
            ensure_finite(&qx, "projected_gradient_box_qp Qx")?;
            for i in 0..n {
                grad[i] = qx[i] + c_lin[i];
            }
            ensure_finite(&grad, "projected_gradient_box_qp grad")?;
            alpha_bb = alpha_ref;
            continue;
        }

        let tau = (-gd / dqd).clamp(0.0, 1.0);

        let mut s_sq = 0.0_f64;
        let mut s_y = 0.0_f64;
        for i in 0..n {
            let x_new_i = (x[i] + tau * d_vec[i]).clamp(lo[i], hi[i]);
            let si = x_new_i - x[i];
            x[i] = x_new_i;
            let qx_new_i = qx[i] + tau * qd[i];
            let g_new_i = qx_new_i + c_lin[i];
            let yi = g_new_i - grad[i];
            qx[i] = qx_new_i;
            grad[i] = g_new_i;
            s_sq += si * si;
            s_y += si * yi;
        }
        // Refresh exact Qx periodically to eliminate floating-point drift
        if (_iter & 15) == 15 {
            sym_matvec(n, q_spd, &x, &mut qx);
            for i in 0..n {
                grad[i] = qx[i] + c_lin[i];
            }
        }
        ensure_finite(&x, "projected_gradient_box_qp x")?;
        ensure_finite(&grad, "projected_gradient_box_qp grad")?;

        if s_y > 1e-16 * s_sq && s_sq > 0.0 && s_y.is_finite() && s_sq.is_finite() {
            alpha_bb = (s_sq / s_y).clamp(alpha_lo, alpha_hi);
        } else {
            alpha_bb = alpha_ref;
        }
    }

    sym_matvec(n, q_spd, &x, &mut qx);
    ensure_finite(&qx, "projected_gradient_box_qp Qx")?;
    for i in 0..n {
        grad[i] = qx[i] + c_lin[i];
    }
    ensure_finite(&grad, "projected_gradient_box_qp grad")?;
    let final_pg_map: Vec<f64> = (0..n)
        .map(|i| box_pg_component(x[i], grad[i], lo[i], hi[i], alpha_ref))
        .collect();
    let final_pg_norm = norm2(&final_pg_map);
    ensure_scalar_finite(final_pg_norm, "projected_gradient_box_qp final_pg_norm")?;
    if final_pg_norm > tol {
        return Err(inv_arg(
            "projected_gradient_box_qp failed to converge within max_iters",
        ));
    }

    ensure_finite(&x, "projected_gradient_box_qp output")?;
    Ok(x)
}

/// Equality-constrained QP solver $\min_x \frac{1}{2} x^T Q x + c^T x$ subject to $A x = b$
/// via Augmented Lagrangian updates:
/// $(Q + \rho A^T A) x = -(c + A^T \lambda - \rho A^T b)$,
/// $\lambda \leftarrow \lambda + \rho (A x - b)$, returning `(x_opt, multipliers)`.
pub fn augmented_lagrangian_eq_qp(
    n: usize,
    m_eq: usize,
    q_spd: &[f64],
    c_lin: &[f64],
    a_eq: &[f64],
    b_eq: &[f64],
    outer_iters: usize,
) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    let nn = checked_mat_len(n, n)?;
    let mn = checked_mat_len(m_eq, n)?;
    if n == 0
        || m_eq == 0
        || outer_iters == 0
        || q_spd.len() != nn
        || c_lin.len() != n
        || a_eq.len() != mn
        || b_eq.len() != m_eq
    {
        return Err(inv_arg("augmented_lagrangian_eq_qp dimension mismatch"));
    }
    ensure_finite(q_spd, "augmented_lagrangian_eq_qp Q")?;
    ensure_finite(c_lin, "augmented_lagrangian_eq_qp c")?;
    ensure_finite(a_eq, "augmented_lagrangian_eq_qp A")?;
    ensure_finite(b_eq, "augmented_lagrangian_eq_qp b")?;

    let l_max = validate_symmetric_psd(
        n,
        q_spd,
        "augmented_lagrangian_eq_qp requires symmetric PSD/SPD matrix Q",
    )?;

    // Precompute A^T A (n x n symmetric)
    let mut ata = vec![0.0_f64; nn];
    for r in 0..m_eq {
        for i in 0..n {
            let ari = a_eq[r * n + i];
            for j in 0..n {
                ata[i * n + j] += ari * a_eq[r * n + j];
            }
        }
    }
    ensure_finite(&ata, "augmented_lagrangian_eq_qp A^T A")?;

    let ata_max = (0..n).map(|i| ata[i * n + i].abs()).fold(0.0_f64, f64::max);
    if !ata_max.is_finite() || ata_max <= 0.0 {
        return Err(inv_arg(
            "augmented_lagrangian_eq_qp constraint matrix A cannot be all zeros",
        ));
    }

    let q_scale = if l_max > 0.0 { l_max } else { ata_max };
    let mut rho = 100.0 * (q_scale / ata_max);
    let rho_cap = 1e6 * (q_scale / ata_max);

    let mut x = vec![0.0_f64; n];
    let mut lambda = vec![0.0_f64; m_eq];
    let mut k_mat = vec![0.0_f64; nn];
    let mut qx = vec![0.0_f64; n];
    let mut r_eq = vec![0.0_f64; m_eq];
    let mut prev_eq_norm = f64::INFINITY;
    let b_norm = norm2(b_eq);
    let c_norm = norm2(c_lin);
    ensure_scalar_finite(b_norm, "augmented_lagrangian_eq_qp b_norm")?;
    ensure_scalar_finite(c_norm, "augmented_lagrangian_eq_qp c_norm")?;

    for _outer in 0..outer_iters {
        for idx in 0..nn {
            k_mat[idx] = q_spd[idx] + rho * ata[idx];
        }
        ensure_finite(&k_mat, "augmented_lagrangian_eq_qp Q + rho A^T A")?;

        // Residual-form solve for dx = x_{k+1} - x_k (algebraically identical to
        // (Q + rho A^T A) x_{k+1} = -(c + A^T lambda - rho A^T b) without large-rho cancellation):
        // (Q + rho A^T A) dx = -(Q x_k + c + A^T lambda + rho A^T (A x_k - b))
        sym_matvec(n, q_spd, &x, &mut qx);
        for r in 0..m_eq {
            let mut ax_r = 0.0_f64;
            for j in 0..n {
                ax_r += a_eq[r * n + j] * x[j];
            }
            r_eq[r] = ax_r - b_eq[r];
        }
        ensure_finite(&r_eq, "augmented_lagrangian_eq_qp A x - b")?;

        let mut rhs = vec![0.0_f64; n];
        for i in 0..n {
            let mut at_dual = 0.0_f64;
            for r in 0..m_eq {
                at_dual += a_eq[r * n + i] * (lambda[r] + rho * r_eq[r]);
            }
            rhs[i] = -(qx[i] + c_lin[i] + at_dual);
        }
        ensure_finite(&rhs, "augmented_lagrangian_eq_qp rhs")?;

        let dx = cholesky_solve_f64(n, &k_mat, &rhs)?;
        for i in 0..n {
            x[i] += dx[i];
        }
        ensure_finite(&x, "augmented_lagrangian_eq_qp x")?;

        let mut all_rows_tight = true;
        for r in 0..m_eq {
            let mut ax_r = 0.0_f64;
            let mut row_abs = b_eq[r].abs();
            for j in 0..n {
                let prod = a_eq[r * n + j] * x[j];
                ax_r += prod;
                row_abs += prod.abs();
            }
            ensure_scalar_finite(ax_r, "augmented_lagrangian_eq_qp A x")?;
            ensure_scalar_finite(row_abs, "augmented_lagrangian_eq_qp row_abs")?;
            r_eq[r] = ax_r - b_eq[r];
            lambda[r] += rho * r_eq[r];
            if r_eq[r].abs() > 1e-13 * row_abs.max(b_norm) {
                all_rows_tight = false;
            }
        }
        ensure_finite(&lambda, "augmented_lagrangian_eq_qp lambda")?;

        let eq_norm = norm2(&r_eq);
        ensure_scalar_finite(eq_norm, "augmented_lagrangian_eq_qp eq_norm")?;
        sym_matvec(n, q_spd, &x, &mut qx);
        ensure_finite(&qx, "augmented_lagrangian_eq_qp Qx")?;
        let mut kkt_stationarity = vec![0.0_f64; n];
        for i in 0..n {
            let mut at_lam = 0.0_f64;
            for r in 0..m_eq {
                at_lam += a_eq[r * n + i] * lambda[r];
            }
            kkt_stationarity[i] = qx[i] + c_lin[i] + at_lam;
        }
        ensure_finite(&kkt_stationarity, "augmented_lagrangian_eq_qp KKT")?;
        let stat_norm = norm2(&kkt_stationarity);
        let qx_norm = norm2(&qx);
        ensure_scalar_finite(stat_norm, "augmented_lagrangian_eq_qp stat_norm")?;
        ensure_scalar_finite(qx_norm, "augmented_lagrangian_eq_qp qx_norm")?;
        let c_scale = c_norm.max(qx_norm);
        if all_rows_tight && stat_norm <= 1e-12 * c_scale {
            break;
        }

        if eq_norm > 0.25 * prev_eq_norm && rho < rho_cap {
            rho = (rho * 10.0).min(rho_cap);
        }
        prev_eq_norm = eq_norm;
    }

    for r in 0..m_eq {
        let mut ax_r = 0.0_f64;
        let mut row_abs = b_eq[r].abs();
        for j in 0..n {
            let prod = a_eq[r * n + j] * x[j];
            ax_r += prod;
            row_abs += prod.abs();
        }
        ensure_scalar_finite(ax_r, "augmented_lagrangian_eq_qp final A x")?;
        ensure_scalar_finite(row_abs, "augmented_lagrangian_eq_qp final row_abs")?;
        if (ax_r - b_eq[r]).abs() > 1e-7 * row_abs.max(b_norm).max(1.0) {
            return Err(inv_arg(
                "augmented_lagrangian_eq_qp failed to satisfy equality constraints A x = b",
            ));
        }
    }

    sym_matvec(n, q_spd, &x, &mut qx);
    ensure_finite(&qx, "augmented_lagrangian_eq_qp final Qx")?;
    let qx_norm_final = norm2(&qx);
    ensure_scalar_finite(qx_norm_final, "augmented_lagrangian_eq_qp final qx_norm")?;
    let mut kkt = vec![0.0_f64; n];
    for i in 0..n {
        let mut at_lam = 0.0_f64;
        for r in 0..m_eq {
            at_lam += a_eq[r * n + i] * lambda[r];
        }
        kkt[i] = qx[i] + c_lin[i] + at_lam;
    }
    ensure_finite(&kkt, "augmented_lagrangian_eq_qp final KKT")?;
    let kkt_norm = norm2(&kkt);
    ensure_scalar_finite(kkt_norm, "augmented_lagrangian_eq_qp final kkt_norm")?;
    if kkt_norm > 1e-6 * c_norm.max(qx_norm_final).max(1.0) {
        return Err(inv_arg(
            "augmented_lagrangian_eq_qp failed KKT stationarity convergence check",
        ));
    }

    ensure_finite(&x, "augmented_lagrangian_eq_qp x_opt")?;
    ensure_finite(&lambda, "augmented_lagrangian_eq_qp multipliers")?;
    Ok((x, lambda))
}

// ============================================================================
// 14. Non-Negative Matrix Factorization (NMF) via Lee-Seung Multiplicative Updates
// ============================================================================

/// Non-Negative Matrix Factorization $V \approx W H$ (`v_nonneg >= 0.0`,
/// `1 <= rank_k <= m.min(n)`) via Lee-Seung Euclidean multiplicative updates initialized
/// deterministically with [`Philox4x32`], returning `(w_m_by_k, h_k_by_n, frobenius_rmse)`.
pub fn nmf_lee_seung(
    m: usize,
    n: usize,
    v_nonneg: &[f64],
    rank_k: usize,
    max_iters: usize,
    seed: u64,
) -> AxiomResult<(Vec<f64>, Vec<f64>, f64)> {
    let mn = checked_mat_len(m, n)?;
    if m == 0 || n == 0 || v_nonneg.len() != mn {
        return Err(inv_arg("nmf_lee_seung dimension mismatch"));
    }
    if max_iters == 0 {
        return Err(inv_arg("nmf_lee_seung requires max_iters >= 1"));
    }
    if rank_k == 0 || rank_k > m.min(n) {
        return Err(inv_arg("nmf_lee_seung requires 1 <= rank_k <= m.min(n)"));
    }
    let mk = checked_mat_len(m, rank_k)?;
    let kn = checked_mat_len(rank_k, n)?;
    let kk = checked_mat_len(rank_k, rank_k)?;
    ensure_finite(v_nonneg, "nmf_lee_seung V")?;
    if v_nonneg.iter().any(|&v| v < 0.0) {
        return Err(inv_arg("nmf_lee_seung requires all entries of V >= 0.0"));
    }

    let v_max = v_nonneg.iter().copied().fold(0.0_f64, f64::max);
    if v_max == 0.0 {
        return Ok((vec![0.0_f64; mk], vec![0.0_f64; kn], 0.0));
    }

    // Scale V by v_max so multiplicative updates remain completely overflow/underflow-free
    let v_scaled: Vec<f64> = v_nonneg.iter().map(|&v| v / v_max).collect();
    let mean_scaled = v_scaled.iter().sum::<f64>() / (mn as f64);
    let init_scale = (mean_scaled / (rank_k as f64)).sqrt().max(1e-3);

    let mut rng = Philox4x32::new(seed, 0);
    let mut w = vec![0.0_f64; mk];
    for chunk in w.chunks_mut(4) {
        let u = rng.next_uniform_f32x4();
        for (dst, &ui) in chunk.iter_mut().zip(u.iter()) {
            *dst = init_scale * (0.1 + 0.9 * (ui as f64));
        }
    }
    let mut h = vec![0.0_f64; kn];
    for chunk in h.chunks_mut(4) {
        let u = rng.next_uniform_f32x4();
        for (dst, &ui) in chunk.iter_mut().zip(u.iter()) {
            *dst = init_scale * (0.1 + 0.9 * (ui as f64));
        }
    }

    let eps = 1e-15_f64;
    let mut wt_v = vec![0.0_f64; kn];
    let mut wt_w = vec![0.0_f64; kk];
    let mut wtw_h = vec![0.0_f64; kn];
    let mut v_ht = vec![0.0_f64; mk];
    let mut h_ht = vec![0.0_f64; kk];
    let mut w_hht = vec![0.0_f64; mk];

    for _iter in 0..max_iters {
        // 1. Update H <- H * (W^T V) / (W^T W H + eps)
        wt_v.fill(0.0);
        wt_w.fill(0.0);
        for i in 0..m {
            for a in 0..rank_k {
                let wia = w[i * rank_k + a];
                for j in 0..n {
                    wt_v[a * n + j] += wia * v_scaled[i * n + j];
                }
                for b in 0..rank_k {
                    wt_w[a * rank_k + b] += wia * w[i * rank_k + b];
                }
            }
        }
        wtw_h.fill(0.0);
        for a in 0..rank_k {
            for b in 0..rank_k {
                let ab = wt_w[a * rank_k + b];
                for j in 0..n {
                    wtw_h[a * n + j] += ab * h[b * n + j];
                }
            }
        }
        for idx in 0..kn {
            h[idx] *= wt_v[idx] / (wtw_h[idx] + eps);
        }

        // 2. Update W <- W * (V H^T) / (W H H^T + eps)
        v_ht.fill(0.0);
        for i in 0..m {
            for j in 0..n {
                let vij = v_scaled[i * n + j];
                for a in 0..rank_k {
                    v_ht[i * rank_k + a] += vij * h[a * n + j];
                }
            }
        }
        h_ht.fill(0.0);
        for a in 0..rank_k {
            for j in 0..n {
                let haj = h[a * n + j];
                for b in 0..rank_k {
                    h_ht[a * rank_k + b] += haj * h[b * n + j];
                }
            }
        }
        w_hht.fill(0.0);
        for i in 0..m {
            for b in 0..rank_k {
                let wib = w[i * rank_k + b];
                for a in 0..rank_k {
                    w_hht[i * rank_k + a] += wib * h_ht[b * rank_k + a];
                }
            }
        }
        for idx in 0..mk {
            w[idx] *= v_ht[idx] / (w_hht[idx] + eps);
        }
    }

    let mut diff_scaled = vec![0.0_f64; mn];
    for i in 0..m {
        for j in 0..n {
            let mut wh_ij = 0.0_f64;
            for a in 0..rank_k {
                wh_ij += w[i * rank_k + a] * h[a * n + j];
            }
            diff_scaled[i * n + j] = v_scaled[i * n + j] - wh_ij;
        }
    }
    let rmse_scaled = norm2(&diff_scaled) / (mn as f64).sqrt();
    let frobenius_rmse = v_max * rmse_scaled;
    ensure_scalar_finite(frobenius_rmse, "nmf_lee_seung frobenius_rmse")?;

    let sqrt_vmax = v_max.sqrt();
    for val in &mut w {
        *val *= sqrt_vmax;
    }
    for val in &mut h {
        *val *= sqrt_vmax;
    }
    ensure_finite(&w, "nmf_lee_seung W")?;
    ensure_finite(&h, "nmf_lee_seung H")?;

    Ok((w, h, frobenius_rmse))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::CooMatrix;

    #[test]
    fn lanczos_matches_jacobi_eigenvalues_and_handles_invariant_subspace() {
        let n = 12usize;
        let mut dense = vec![0.0_f64; n * n];
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();

        for i in 0..n {
            let d = 4.0 + (i as f64) * 0.5;
            dense[i * n + i] = d;
            rows.push(i as u32);
            cols.push(i as u32);
            vals.push(d as f32);
            if i + 1 < n {
                dense[i * n + (i + 1)] = -1.25;
                dense[(i + 1) * n + i] = -1.25;
                rows.push(i as u32);
                cols.push((i + 1) as u32);
                vals.push(-1.25_f32);
                rows.push((i + 1) as u32);
                cols.push(i as u32);
                vals.push(-1.25_f32);
            }
        }
        let csr = CooMatrix::new(n, n, rows, cols, vals).unwrap().to_csr_radix();
        let exact = jacobi_symmetric_eigen_f64(n, &dense, 50).unwrap();

        // Full Lanczos (m == n) must match all Jacobi eigenvalues to machine precision
        let ritz_full = lanczos_top_eigen_csr(&csr, n, 42).unwrap();
        assert_eq!(ritz_full.len(), n);
        for i in 0..n {
            assert!(
                (ritz_full[i] - exact.eigenvalues[i]).abs() < 1e-11,
                "idx={i}: ritz={} exact={}",
                ritz_full[i],
                exact.eigenvalues[i]
            );
        }

        // Truncated Lanczos approximates top eigenvalue accurately
        let ritz_top = lanczos_top_eigen_csr(&csr, 7, 1337).unwrap();
        assert_eq!(ritz_top.len(), 7);
        assert!((ritz_top[0] - exact.eigenvalues[0]).abs() < 1e-4);

        // Identity matrix triggers immediate invariant subspace breakdown (beta = 0) and still returns m = 4 ones
        let id_csr = CooMatrix::new(4, 4, vec![0, 1, 2, 3], vec![0, 1, 2, 3], vec![1.0; 4])
            .unwrap()
            .to_csr_radix();
        let id_eigs = lanczos_top_eigen_csr(&id_csr, 4, 9).unwrap();
        assert_eq!(id_eigs.len(), 4);
        for ev in id_eigs {
            assert!((ev - 1.0).abs() < 1e-13);
        }
    }

    #[test]
    fn pade_matrix_exp_rotation_and_nilpotent_accuracy() {
        for &theta in &[0.0_f64, 0.37, 1.85, 12.4, -7.25] {
            let a = [0.0, -theta, theta, 0.0];
            let exp_a = pade_matrix_exp_f64(2, &a).unwrap();
            let expected = [theta.cos(), -theta.sin(), theta.sin(), theta.cos()];
            for k in 0..4 {
                assert!(
                    (exp_a[k] - expected[k]).abs() < 1e-13,
                    "theta={theta} idx={k}: got={} expected={}",
                    exp_a[k],
                    expected[k]
                );
            }
        }

        // Upper-triangular 3x3 nilpotent: A^3 = 0 => exp(A) = I + A + A^2 / 2
        let nilp = [
            0.0, 2.0, 3.0, //
            0.0, 0.0, 4.0, //
            0.0, 0.0, 0.0,
        ];
        let exp_n = pade_matrix_exp_f64(3, &nilp).unwrap();
        let exact_n = [
            1.0, 2.0, 7.0, //
            0.0, 1.0, 4.0, //
            0.0, 0.0, 1.0,
        ];
        for k in 0..9 {
            assert!((exp_n[k] - exact_n[k]).abs() < 1e-13);
        }
    }

    #[test]
    fn fem_1d_and_chebyshev_helmholtz_spectral_bvp_match_analytical_solutions() {
        // 1D FEM: -u''(x) + u(x) = (1 + pi^2) sin(pi x) on [0, 1], u(0) = 0, u(1) = 0 => u(x) = sin(pi x)
        let n_nodes = 201usize;
        let x_nodes: Vec<f64> = (0..n_nodes)
            .map(|i| (i as f64) / ((n_nodes - 1) as f64))
            .collect();
        let diff = vec![1.0; n_nodes - 1];
        let react = vec![1.0; n_nodes - 1];
        let rhs: Vec<f64> = x_nodes
            .iter()
            .map(|&x| (1.0 + PI * PI) * (PI * x).sin())
            .collect();
        let u_fem = fem_1d_reaction_diffusion(&x_nodes, &diff, &react, &rhs, 0.0, 0.0).unwrap();
        for (xi, ui) in x_nodes.iter().zip(u_fem.iter()) {
            let exact = (PI * xi).sin();
            assert!((ui - exact).abs() < 5e-5, "x={xi}: u={ui} exact={exact}");
        }

        // Chebyshev Differentiation: constant -> exact 0.0, and d/dx(x^3) = 3 x^2
        let (cgl_x, d_mat) = chebyshev_diff_matrix(16).unwrap();
        let m = cgl_x.len();
        for i in 0..m {
            let mut row_sum = 0.0_f64;
            let mut df_cubic = 0.0_f64;
            for j in 0..m {
                row_sum += d_mat[i * m + j];
                df_cubic += d_mat[i * m + j] * cgl_x[j].powi(3);
            }
            assert!(row_sum.abs() < 1e-13, "row_sum={row_sum}");
            assert!((df_cubic - 3.0 * cgl_x[i].powi(2)).abs() < 1e-12);
        }

        // Chebyshev Helmholtz BVP: -u''(x) + 2 u(x) = e^x on [-1, 1], u(-1)=e^-1, u(1)=e^1 => u(x)=e^x
        let (bx, bu) = chebyshev_helmholtz_bvp_1d(
            20,
            2.0,
            (-1.0_f64).exp(),
            1.0_f64.exp(),
            |x| x.exp(),
        )
        .unwrap();
        for (&xi, &ui) in bx.iter().zip(bu.iter()) {
            assert!(
                (ui - xi.exp()).abs() < 1e-12,
                "x={xi}: u={ui} exact={}",
                xi.exp()
            );
        }
    }

    #[test]
    fn gauss_kronrod_cubic_spline_barycentric_chebyshev_and_savitzky_golay() {
        // Adaptive G7-K15 on peaked Lorentzian int_{-1}^{1} 1 / (1 + 25 x^2) dx = (2/5) atan(5)
        let (val, err) =
            adaptive_gauss_kronrod_g7k15(-1.0, 1.0, 1e-12, 64, |x| 1.0 / (1.0 + 25.0 * x * x))
                .unwrap();
        let exact_int = 0.4 * 5.0_f64.atan();
        assert!(err <= 1e-12);
        assert!((val - exact_int).abs() < 1e-13);

        // Endpoint singularity int_0^1 1 / sqrt(x + 1e-6) dx = 2 (sqrt(1 + 1e-6) - sqrt(1e-6))
        let (val2, _) =
            adaptive_gauss_kronrod_g7k15(0.0, 1.0, 1e-10, 128, |x| 1.0 / (x + 1e-6).sqrt())
                .unwrap();
        let exact2 = 2.0 * ((1.0 + 1e-6_f64).sqrt() - 1e-6_f64.sqrt());
        assert!((val2 - exact2).abs() < 1e-10);

        // CubicNaturalSpline on sin(x) over [0, pi]
        let n_knots = 81usize;
        let xs: Vec<f64> = (0..n_knots)
            .map(|i| PI * (i as f64) / ((n_knots - 1) as f64))
            .collect();
        let ys: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();
        let spline = CubicNaturalSpline::fit(&xs, &ys).unwrap();
        for k in 0..50 {
            let qx = PI * ((k as f64) + 0.37) / 50.0;
            let sy = spline.eval(qx).unwrap();
            let sdy = spline.eval_deriv(qx).unwrap();
            assert!((sy - qx.sin()).abs() < 1e-6);
            assert!((sdy - qx.cos()).abs() < 5e-5);
        }

        // Salzer Barycentric Chebyshev Interpolation suppresses Runge's phenomenon on 1 / (1 + 25 x^2)
        let n_cgl = 64usize;
        let nodes = cgl_nodes(n_cgl);
        let f_cgl: Vec<f64> = nodes.iter().map(|&x| 1.0 / (1.0 + 25.0 * x * x)).collect();
        for &qx in &[-1.0, -0.93, -0.41, 0.0, 0.27, 0.88, 1.0] {
            let interp = barycentric_chebyshev_interp(&f_cgl, qx).unwrap();
            let truth = 1.0 / (1.0 + 25.0 * qx * qx);
            assert!(
                (interp - truth).abs() < 1e-5,
                "qx={qx}: interp={interp} truth={truth}"
            );
        }

        // Savitzky-Golay 5-point quadratic reproduces any quadratic and its derivative exactly everywhere (including boundaries)
        let dx = 0.05;
        let y_quad: Vec<f64> = (0..25)
            .map(|i| {
                let x = (i as f64) * dx;
                3.0 * x * x - 1.5 * x + 2.25
            })
            .collect();
        let (sg_s, sg_d) = savitzky_golay_quadratic_5pt(&y_quad, dx).unwrap();
        for i in 0..25 {
            let x = (i as f64) * dx;
            assert!((sg_s[i] - y_quad[i]).abs() < 1e-12);
            assert!((sg_d[i] - (6.0 * x - 1.5)).abs() < 1e-11);
        }
    }

    #[test]
    fn brent_root_and_broyden_2d_nonlinear_system_converge() {
        let (root, iters) = brent_root_find(0.0, 2.0, 1e-14, 100, |x| x.cos() - x).unwrap();
        assert!(iters > 0 && iters < 30);
        assert!((root - 0.739_085_133_215_160_7).abs() < 1e-13);

        // 2D nonlinear system: x^2 + y^2 - 5 = 0, exp(x) + y - (e + 2) = 0 => solution (1, 2)
        let target_e = 1.0_f64.exp() + 2.0;
        let (sol, res, b_iters) = broyden_nonlinear_solve(&[0.4, 1.3], 1e-11, 80, |v| {
            vec![v[0] * v[0] + v[1] * v[1] - 5.0, v[0].exp() + v[1] - target_e]
        })
        .unwrap();
        assert!(res <= 1e-11 && b_iters <= 40);
        assert!((sol[0] - 1.0).abs() < 1e-10);
        assert!((sol[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn stiff_backward_euler_rk45_and_symplectic_velocity_verlet_conservation() {
        // Stiff ODE: y' = -10^5 (y - cos(t)) - sin(t), y(0) = 1.0 => exact y(t) = cos(t)
        // With dt = 0.01, |lambda * dt| = 1000 >> 2 (explicit Euler/RK4 explodes; L-stable Backward Euler is rock solid)
        let y_stiff = implicit_backward_euler_ode(&[1.0], 0.0, 1.0, 100, |t, y| {
            vec![-1.0e5 * (y[0] - t.cos()) - t.sin()]
        })
        .unwrap();
        assert!((y_stiff[0] - 1.0_f64.cos()).abs() < 1e-3);

        // Pure decay stiff mode lambda = -10^5: y' = -10^5 y, y(0) = 1.0
        let y_decay =
            implicit_backward_euler_ode(&[1.0], 0.0, 1.0, 40, |_t, y| vec![-1.0e5 * y[0]])
                .unwrap();
        assert!(y_decay[0] >= 0.0 && y_decay[0] < 1e-80);

        // Dormand-Prince RK45 on harmonic oscillator [y0' = y1, y1' = -y0], y(0) = [1, 0]
        let (y_rk, steps_acc) =
            rk45_dormand_prince_adaptive(&[1.0, 0.0], 0.0, 2.0 * PI, 1e-11, 1e-13, 2000, |_t, y| {
                vec![y[1], -y[0]]
            })
            .unwrap();
        assert!(steps_acc > 10);
        assert!((y_rk[0] - 1.0).abs() < 1e-9);
        assert!(y_rk[1].abs() < 1e-9);

        // Symplectic Velocity-Verlet over 10,000 steps on nonlinear pendulum + spring H = p^2/(2m) + 0.5 k q^2 + 0.25 q^4
        let mass = 1.5;
        let q0 = [1.2_f64];
        let p0 = [0.8_f64];
        let energy = |q: &[f64], p: &[f64]| -> f64 {
            0.5 * p[0] * p[0] / mass + 0.5 * 2.0 * q[0] * q[0] + 0.25 * q[0].powi(4)
        };
        let e0 = energy(&q0, &p0);
        let (qf, pf) = velocity_verlet_symplectic(&q0, &p0, mass, 0.002, 10_000, |q| {
            vec![-2.0 * q[0] - q[0].powi(3)]
        })
        .unwrap();
        let ef = energy(&qf, &pf);
        assert!(
            (ef - e0).abs() < 1e-5,
            "Hamiltonian drift too large: e0={e0}, ef={ef}"
        );
    }

    #[test]
    fn box_qp_augmented_lagrangian_qp_and_nmf_lee_seung() {
        // Box QP: min 0.5 (2 x0^2 + 4 x1^2) + (-6 x0 + 2 x1)
        // Unconstrained optimum: x0 = 3, x1 = -0.5; box [0, 2] x [0, 2] => optimal x* = [2.0, 0.0]
        let x_box = projected_gradient_box_qp(
            2,
            &[2.0, 0.0, 0.0, 4.0],
            &[-6.0, 2.0],
            &[0.0, 0.0],
            &[2.0, 2.0],
            200,
            1e-11,
        )
        .unwrap();
        assert!((x_box[0] - 2.0).abs() < 1e-9);
        assert!(x_box[1].abs() < 1e-9);

        // Equality-Constrained QP: min 0.5 (x0^2 + x1^2) s.t. x0 + x1 = 2 => x* = [1, 1], lambda* = -1
        let (x_eq, lam) = augmented_lagrangian_eq_qp(
            2,
            1,
            &[1.0, 0.0, 0.0, 1.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[2.0],
            20,
        )
        .unwrap();
        assert!((x_eq[0] - 1.0).abs() < 1e-11);
        assert!((x_eq[1] - 1.0).abs() < 1e-11);
        assert!((lam[0] + 1.0).abs() < 1e-11);

        // NMF Lee-Seung on exact rank-2 non-negative 4x3 matrix
        let w_true = [
            1.0, 0.2, //
            0.5, 1.5, //
            2.0, 0.1, //
            0.3, 1.2,
        ];
        let h_true = [
            1.4, 0.2, 0.9, //
            0.1, 1.8, 0.7,
        ];
        let v_mat = matmul_checked(4, 2, 3, &w_true, &h_true, "test V").unwrap();
        let (w_est, h_est, rmse) = nmf_lee_seung(4, 3, &v_mat, 2, 800, 77).unwrap();
        assert!(w_est.iter().all(|&v| v >= 0.0 && v.is_finite()));
        assert!(h_est.iter().all(|&v| v >= 0.0 && v.is_finite()));
        assert!(rmse < 1e-3, "nmf rmse={rmse}");
    }

    #[test]
    fn adversarial_nan_overflow_callback_and_domain_guards() {
        // Lanczos: non-symmetric CSR, out-of-range steps_m
        let asym_csr = CooMatrix::new(2, 2, vec![0, 0], vec![0, 1], vec![1.0, 3.0])
            .unwrap()
            .to_csr_radix();
        assert!(lanczos_top_eigen_csr(&asym_csr, 1, 0).is_err());
        let sym_csr = CooMatrix::new(2, 2, vec![0, 1], vec![0, 1], vec![1.0, 2.0])
            .unwrap()
            .to_csr_radix();
        assert!(lanczos_top_eigen_csr(&sym_csr, 0, 0).is_err());
        assert!(lanczos_top_eigen_csr(&sym_csr, 3, 0).is_err());

        // Pade exp: dimension overflow, NaN, and genuine exp(1000) overflow
        assert!(pade_matrix_exp_f64(usize::MAX, &[1.0]).is_err());
        assert!(pade_matrix_exp_f64(1, &[f64::NAN]).is_err());
        assert!(pade_matrix_exp_f64(1, &[1000.0]).is_err());

        // FEM: non-increasing nodes, non-positive diffusivity, negative reaction, NaN BCs
        assert!(fem_1d_reaction_diffusion(&[0.0, 0.0, 1.0], &[1.0, 1.0], &[0.0, 0.0], &[0.0; 3], 0.0, 0.0).is_err());
        assert!(fem_1d_reaction_diffusion(&[0.0, 0.5, 1.0], &[0.0, 1.0], &[0.0, 0.0], &[0.0; 3], 0.0, 0.0).is_err());
        assert!(fem_1d_reaction_diffusion(&[0.0, 0.5, 1.0], &[1.0, 1.0], &[-0.1, 0.0], &[0.0; 3], 0.0, 0.0).is_err());
        assert!(fem_1d_reaction_diffusion(&[0.0, 0.5, 1.0], &[1.0, 1.0], &[0.0, 0.0], &[0.0; 3], f64::NAN, 0.0).is_err());

        // Chebyshev bounds & NaN callback
        assert!(chebyshev_diff_matrix(0).is_err());
        assert!(chebyshev_diff_matrix(257).is_err());
        assert!(chebyshev_helmholtz_bvp_1d(1, 1.0, 0.0, 0.0, |_| 0.0).is_err());
        assert!(chebyshev_helmholtz_bvp_1d(129, 1.0, 0.0, 0.0, |_| 0.0).is_err());
        assert!(chebyshev_helmholtz_bvp_1d(4, -0.5, 0.0, 0.0, |_| 0.0).is_err());
        assert!(chebyshev_helmholtz_bvp_1d(4, 1.0, 0.0, 0.0, |_| f64::NAN).is_err());

        // Gauss-Kronrod NaN integrand & invalid tol
        assert!(adaptive_gauss_kronrod_g7k15(0.0, 1.0, 0.0, 10, |x| x).is_err());
        assert!(adaptive_gauss_kronrod_g7k15(0.0, 1.0, 1e-6, 10, |_| f64::INFINITY).is_err());

        // Spline & Barycentric & Savitzky-Golay guards
        assert!(CubicNaturalSpline::fit(&[0.0, 1.0], &[0.0, 1.0]).is_err());
        assert!(CubicNaturalSpline::fit(&[0.0, 2.0, 1.0], &[0.0, 1.0, 2.0]).is_err());
        let sp = CubicNaturalSpline::fit(&[0.0, 1.0, 2.0], &[0.0, 1.0, 4.0]).unwrap();
        assert!(sp.eval(f64::NAN).is_err());
        assert!(sp.eval_deriv(f64::INFINITY).is_err());
        assert!(barycentric_chebyshev_interp(&[1.0], 0.0).is_err());
        assert!(barycentric_chebyshev_interp(&[1.0, 2.0], f64::NAN).is_err());
        assert!(savitzky_golay_quadratic_5pt(&[1.0; 4], 0.1).is_err());
        assert!(savitzky_golay_quadratic_5pt(&[1.0; 5], -0.1).is_err());

        // Brent: unbracketed (including subnormal underflow trap 1e-200 * 1e-200 == 0.0!), NaN
        assert!(brent_root_find(0.0, 1.0, 1e-9, 50, |_| 1e-200).is_err());
        assert!(brent_root_find(0.0, 1.0, 1e-9, 50, |_| f64::NAN).is_err());

        // Broyden, Backward Euler, RK45, Velocity-Verlet callback length mismatch & NaN
        assert!(broyden_nonlinear_solve(&[1.0, 2.0], 1e-8, 20, |_| vec![1.0]).is_err());
        assert!(broyden_nonlinear_solve(&[1.0], 1e-8, 20, |_| vec![f64::NAN]).is_err());
        assert!(implicit_backward_euler_ode(&[1.0, 2.0], 0.0, 1.0, 5, |_, _| vec![1.0]).is_err());
        assert!(rk45_dormand_prince_adaptive(&[1.0, 2.0], 0.0, 1.0, 1e-6, 1e-8, 20, |_, _| vec![1.0]).is_err());
        assert!(rk45_dormand_prince_adaptive(&[1.0], 1.0, 0.0, 1e-6, 1e-8, 20, |_, y| y.to_vec()).is_err());
        assert!(velocity_verlet_symplectic(&[1.0], &[0.0], 0.0, 0.01, 10, |_| vec![0.0]).is_err());
        assert!(velocity_verlet_symplectic(&[1.0, 2.0], &[0.0, 0.0], 1.0, 0.01, 10, |_| vec![0.0]).is_err());

        // Box QP & Augmented Lagrangian QP & NMF negative / overflow guards
        assert!(projected_gradient_box_qp(1, &[-2.0], &[0.0], &[-1.0], &[1.0], 20, 1e-6).is_err());
        assert!(projected_gradient_box_qp(1, &[-1e-18], &[0.0], &[-1.0], &[1.0], 20, 1e-6).is_err());
        assert!(projected_gradient_box_qp(1, &[2.0], &[0.0], &[2.0], &[1.0], 20, 1e-6).is_err());
        assert!(augmented_lagrangian_eq_qp(2, 2, &[1.0, 0.0, 0.0, 1.0], &[0.0, 0.0], &[1.0, 0.0, 1.0, 0.0], &[1.0, 2.0], 20).is_err());
        assert!(nmf_lee_seung(2, 2, &[1.0, -0.1, 0.5, 2.0], 1, 50, 1).is_err());
        assert!(nmf_lee_seung(usize::MAX, 2, &[1.0], 1, 10, 1).is_err());
    }

    #[test]
    fn adversarial_extreme_scales_and_mid_iteration_callback_failures() {
        use core::cell::Cell;

        // 1. Minimal 3-node FEM: -u'' = 2 on [0, 1], u(0)=0, u(1)=0 => u(0.5) = 0.25
        let u3 = fem_1d_reaction_diffusion(&[0.0, 0.5, 1.0], &[1.0, 1.0], &[0.0, 0.0], &[2.0; 3], 0.0, 0.0).unwrap();
        assert!((u3[1] - 0.25).abs() < 1e-13);

        // 2. Reversed & degenerate integration limits in G7-K15, plus NaN check at a == b
        let (rev_val, _) = adaptive_gauss_kronrod_g7k15(1.0, 0.0, 1e-12, 16, |x| 3.0 * x * x).unwrap();
        assert!((rev_val + 1.0).abs() < 1e-13);
        assert_eq!(adaptive_gauss_kronrod_g7k15(2.0, 2.0, 1e-12, 4, |x| x).unwrap(), (0.0, 0.0));
        assert!(adaptive_gauss_kronrod_g7k15(2.0, 2.0, 1e-12, 4, |_| f64::NAN).is_err());

        // 3. Zero-matrix Lanczos, zero-Q Box-QP, and zero-V / extreme 1e120 NMF
        let zero_csr = CooMatrix::new(3, 3, vec![], vec![], vec![]).unwrap().to_csr_radix();
        assert_eq!(lanczos_top_eigen_csr(&zero_csr, 3, 1).unwrap(), vec![0.0; 3]);
        let box_lp = projected_gradient_box_qp(2, &[0.0; 4], &[3.0, -5.0], &[-2.0, -1.0], &[4.0, 7.0], 10, 1e-9).unwrap();
        assert_eq!(box_lp, vec![-2.0, 7.0]);

        let (w_z, h_z, rmse_z) = nmf_lee_seung(2, 3, &[0.0; 6], 2, 20, 5).unwrap();
        assert_eq!(rmse_z, 0.0);
        assert!(w_z.iter().all(|&v| v == 0.0) && h_z.iter().all(|&v| v == 0.0));

        let v_huge = [1e120, 2e120, 2e120, 4e120];
        let (_, _, rmse_huge) = nmf_lee_seung(2, 2, &v_huge, 1, 100, 11).unwrap();
        assert!(rmse_huge.is_finite() && rmse_huge < 1e110);

        // 4. Tiny-scale 1e-20 Augmented Lagrangian Eq-QP & Box-QP
        let (x_tiny_eq, lam_tiny) = augmented_lagrangian_eq_qp(
            2,
            1,
            &[1e-20, 0.0, 0.0, 1e-20],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[2e-10],
            20,
        )
        .unwrap();
        assert!((x_tiny_eq[0] - 1e-10).abs() < 1e-21);
        assert!((lam_tiny[0] + 1e-30).abs() < 1e-40);

        // 5. Mid-iteration callback failures (wrong length or NaN after several valid calls)
        let calls = Cell::new(0usize);
        assert!(broyden_nonlinear_solve(&[2.0, 2.0], 1e-10, 20, |x| {
            let c = calls.get() + 1;
            calls.set(c);
            if c >= 6 {
                vec![x[0]]
            } else {
                vec![x[0] * x[0] - 1.0, x[1] * x[1] - 1.0]
            }
        })
        .is_err());

        calls.set(0);
        assert!(rk45_dormand_prince_adaptive(&[1.0], 0.0, 1.0, 1e-6, 1e-8, 50, |_t, y| {
            let c = calls.get() + 1;
            calls.set(c);
            if c == 5 {
                vec![f64::NAN]
            } else {
                vec![-y[0]]
            }
        })
        .is_err());

        calls.set(0);
        assert!(velocity_verlet_symplectic(&[1.0], &[0.0], 1.0, 0.01, 10, |q| {
            let c = calls.get() + 1;
            calls.set(c);
            if c == 4 {
                vec![]
            } else {
                vec![-q[0]]
            }
        })
        .is_err());
    }

    #[test]
    fn adversarial_v09_domain_i_scientific_computing_regressions() {
        // [I-C01] augmented_lagrangian_eq_qp: inconsistent A x = b with large ker(A) drift must fail
        let incons_ker = augmented_lagrangian_eq_qp(
            2,
            2,
            &[1.0, 0.0, 0.0, 1.0],
            &[0.0, -1.0e6],
            &[1.0, 0.0, 1.0, 0.0],
            &[1.0, 2.0],
            30,
        );
        assert!(incons_ker.is_err());

        // Consistent QP with large ker(A) component still converges accurately
        let (x_cons, lam_cons) = augmented_lagrangian_eq_qp(
            2,
            1,
            &[1.0, 0.0, 0.0, 1.0],
            &[0.0, -1.0e6],
            &[1.0, 0.0],
            &[1.0],
            25,
        )
        .unwrap();
        assert!((x_cons[0] - 1.0).abs() < 1e-10);
        assert!((x_cons[1] - 1.0e6).abs() < 1e-6);
        assert!((lam_cons[0] + 1.0).abs() < 1e-10);

        // Unconverged 1-outer-iter equality QP with huge Q / tiny rho progress fails feasibility/stationarity
        assert!(augmented_lagrangian_eq_qp(
            2,
            1,
            &[1.0, 0.0, 0.0, 1.0],
            &[-1.0e6, 0.0],
            &[1.0, 1.0],
            &[2.0],
            1,
        )
        .is_err());

        // [I-C03] rk45_dormand_prince_adaptive: accurate integration on [0, 1e-15] and [0, 1e-14]
        let (y_fs, steps_fs) = rk45_dormand_prince_adaptive(
            &[1.0],
            0.0,
            1.0e-15,
            1.0e-11,
            1.0e-13,
            500,
            |_t, y| vec![1.0e15 * y[0]],
        )
        .unwrap();
        assert!(steps_fs >= 5);
        assert!(
            (y_fs[0] - 1.0_f64.exp()).abs() < 1.0e-9,
            "y_fs={} expected e={}",
            y_fs[0],
            1.0_f64.exp()
        );

        let (y_14, steps_14) = rk45_dormand_prince_adaptive(
            &[1.0],
            0.0,
            1.0e-14,
            1.0e-11,
            1.0e-13,
            500,
            |_t, y| vec![1.0e14 * y[0]],
        )
        .unwrap();
        assert!(steps_14 >= 5);
        assert!(
            (y_14[0] - 1.0_f64.exp()).abs() < 1.0e-9,
            "y_14={} expected e={}",
            y_14[0],
            1.0_f64.exp()
        );

        // [I-C04] pade_matrix_exp_f64: perturbation squaring on diag(-1e20, 1.0) and nilpotent [[0, 1e308], [0, 0]]
        let exp_stiff = pade_matrix_exp_f64(2, &[-1.0e20, 0.0, 0.0, 1.0]).unwrap();
        assert!(exp_stiff[0].abs() < 1.0e-15);
        assert_eq!(exp_stiff[1], 0.0);
        assert_eq!(exp_stiff[2], 0.0);
        assert!(
            (exp_stiff[3] - 1.0_f64.exp()).abs() < 1.0e-13,
            "got {} expected {}",
            exp_stiff[3],
            1.0_f64.exp()
        );

        let exp_nilp_max = pade_matrix_exp_f64(2, &[0.0, 1.0e308, 0.0, 0.0]).unwrap();
        assert!((exp_nilp_max[0] - 1.0).abs() < 1.0e-14);
        assert!((exp_nilp_max[1] - 1.0e308).abs() <= 1.0e293);
        assert_eq!(exp_nilp_max[2], 0.0);
        assert!((exp_nilp_max[3] - 1.0).abs() < 1.0e-14);

        // [I-C05] implicit_backward_euler_ode: overflowing norm2(&y) returns NonFiniteDetected instead of fake convergence
        let be_ovf = implicit_backward_euler_ode(&[1.5e308, 1.5e308], 0.0, 1.0, 4, |_t, _y| {
            vec![-1.0e307, -1.0e307]
        });
        assert!(matches!(
            be_ovf,
            Err(AxiomError::NonFiniteDetected { .. })
        ));

        // [I-H08] barycentric_chebyshev_interp: [-1, 1] domain enforcement, exact node hit, and 1e308 overflow immunity
        assert!(barycentric_chebyshev_interp(&[1.0, 2.0, 3.0], -1.000_001).is_err());
        assert!(barycentric_chebyshev_interp(&[1.0, 2.0, 3.0], 1.000_001).is_err());
        let huge_cgl = [1.0e308, 1.0e308];
        let v_mid = barycentric_chebyshev_interp(&huge_cgl, 0.0).unwrap();
        let v_off = barycentric_chebyshev_interp(&huge_cgl, 0.37).unwrap();
        assert!((v_mid - 1.0e308).abs() <= 1.0e293);
        assert!((v_off - 1.0e308).abs() <= 1.0e293);
        let nodes4 = cgl_nodes(4);
        let vals4: Vec<f64> = nodes4.iter().map(|&x| 2.0 * x * x - x + 0.5).collect();
        assert_eq!(
            barycentric_chebyshev_interp(&vals4, nodes4[1]).unwrap(),
            vals4[1]
        );
        let near_node = nodes4[1] - 1.0e-15;
        let expected_near = 2.0 * near_node * near_node - near_node + 0.5;
        assert!(
            (barycentric_chebyshev_interp(&vals4, near_node).unwrap() - expected_near).abs()
                < 1.0e-13
        );

        // [I-H09] projected_gradient_box_qp: zero-curvature PSD boundary jump and post-loop stationarity verification
        let x_psd_box = projected_gradient_box_qp(
            2,
            &[1.0e12, 0.0, 0.0, 0.0],
            &[-1.0e12, -1.0],
            &[1.0, 1.0],
            &[10.0, 10.0],
            5,
            1.0e-10,
        )
        .unwrap();
        assert!((x_psd_box[0] - 1.0).abs() < 1.0e-10);
        assert!((x_psd_box[1] - 10.0).abs() < 1.0e-10);

        // Unconverged 1-iter rotated ill-conditioned SPD box QP must return Err rather than silent suboptimal iterate
        let q_rot = [500.5, -499.5, -499.5, 500.5];
        assert!(projected_gradient_box_qp(
            2,
            &q_rot,
            &[-10.0, -5.0],
            &[0.0, 0.0],
            &[100.0, 100.0],
            1,
            1.0e-10,
        )
        .is_err());

        // [I-H10] Multi-scale solve_tridiagonal & scale-homogeneous CSR symmetry check
        let tri_sol =
            solve_tridiagonal(&[0.0], &[1.0e20, 1.0], &[0.0], &[2.0e20, 3.0], "multiscale")
                .unwrap();
        assert!((tri_sol[0] - 2.0).abs() < 1.0e-13);
        assert!((tri_sol[1] - 3.0).abs() < 1.0e-13);

        let tiny_asym_csr = CooMatrix::new(
            2,
            2,
            vec![0, 1],
            vec![1, 0],
            vec![1.0e-20_f32, 2.0e-20_f32],
        )
        .unwrap()
        .to_csr_radix();
        assert!(lanczos_top_eigen_csr(&tiny_asym_csr, 1, 7).is_err());

        // [I-M13] Extreme-domain Brent root finding, Gauss-Kronrod quadrature, and Savitzky-Golay 1e308 smoothing
        let (huge_root, _) =
            brent_root_find(-1.0e308, 1.0e308, 1.0e295, 200, |x| 0.5 * x - 1.0e307).unwrap();
        assert!((huge_root - 2.0e307).abs() <= 1.0e296);

        let (gk_huge, _) =
            adaptive_gauss_kronrod_g7k15(-1.0e307, 1.0e307, 1.0e-10, 32, |_| 1.0e-307).unwrap();
        assert!((gk_huge - 2.0).abs() < 1.0e-11);

        let (sg_huge, dsg_huge) = savitzky_golay_quadratic_5pt(&[1.0e308; 7], 1.0).unwrap();
        for (&s, &ds) in sg_huge.iter().zip(dsg_huge.iter()) {
            assert!(s.is_finite() && (s - 1.0e308).abs() <= 1.0e294);
            assert!(ds.is_finite() && ds.abs() <= 1.0e294);
        }

        // [I-M14] nmf_lee_seung rejects max_iters == 0 (both nonzero V and zero V)
        assert!(nmf_lee_seung(2, 2, &[1.0, 2.0, 2.0, 4.0], 1, 0, 1).is_err());
        assert!(nmf_lee_seung(2, 2, &[0.0; 4], 1, 0, 1).is_err());
    }
}
