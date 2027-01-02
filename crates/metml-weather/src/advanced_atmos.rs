//! Advanced Dynamical Meteorology, High-Order Shock-Capturing PDE Schemes (WENO5, Rusanov SWE,
//! Crank-Nicolson, FFT Poisson, Arakawa Jacobian), Strong-Constraint 4D-Var (Lorenz-96 Adjoint),
//! Square-Root ETKF, Maximal Lyapunov Exponents, SVD EOF Teleconnections, Two-Stream Radiation,
//! QG Omega & Eliassen-Palm Flux, Ocean Gyres/Waves, Köhler Cloud Activation, and Spatial FSS.
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]` (enforced at crate root).

use crate::thermo::GRAVITY_G;
use core::f64::consts::PI;
use metml_core::{fft_radix2_inplace, AxiomError, AxiomResult};
use metml_tensor::{jacobi_symmetric_eigen_f64, lbfgs_minimize, svd_jacobi_f64};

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

// ============================================================================
// 1. 5th-Order WENO5 Shock-Capturing Advection & Rusanov Shallow-Water Solver
// ============================================================================

#[inline]
fn weno5_reconstruct_plus(v0: f64, v1: f64, v2: f64, v3: f64, v4: f64) -> f64 {
    let eps = 1e-6;
    let p0 = (2.0 * v0 - 7.0 * v1 + 11.0 * v2) / 6.0;
    let p1 = (-v1 + 5.0 * v2 + 2.0 * v3) / 6.0;
    let p2 = (2.0 * v2 + 5.0 * v3 - v4) / 6.0;

    let d0a = v0 - 2.0 * v1 + v2;
    let d0b = v0 - 4.0 * v1 + 3.0 * v2;
    let beta0 = (13.0 / 12.0) * d0a * d0a + 0.25 * d0b * d0b;

    let d1a = v1 - 2.0 * v2 + v3;
    let d1b = v1 - v3;
    let beta1 = (13.0 / 12.0) * d1a * d1a + 0.25 * d1b * d1b;

    let d2a = v2 - 2.0 * v3 + v4;
    let d2b = 3.0 * v2 - 4.0 * v3 + v4;
    let beta2 = (13.0 / 12.0) * d2a * d2a + 0.25 * d2b * d2b;

    let a0 = 0.1 / ((eps + beta0) * (eps + beta0));
    let a1 = 0.6 / ((eps + beta1) * (eps + beta1));
    let a2 = 0.3 / ((eps + beta2) * (eps + beta2));
    let inv_sum = 1.0 / (a0 + a1 + a2);
    (a0 * p0 + a1 * p1 + a2 * p2) * inv_sum
}

/// Jiang-Shu 5th-Order WENO5 Finite-Volume Periodic Advection ($\partial_t u + c \partial_x u = 0$)
/// integrated with 3-stage Strong-Stability-Preserving Runge-Kutta (SSP-RK3).
pub fn weno5_periodic_advect_rk3(
    u0: &[f64],
    c_vel: f64,
    dx: f64,
    dt: f64,
    steps: usize,
) -> AxiomResult<Vec<f64>> {
    let n = u0.len();
    if n < 6 || !c_vel.is_finite() || dx <= 0.0 || dt <= 0.0 {
        return Err(inv_arg("weno5_periodic_advect_rk3 requires n >= 6, dx > 0, dt > 0"));
    }
    ensure_finite(u0, "weno5_periodic_advect_rk3")?;

    let rhs_op = |u: &[f64]| -> Vec<f64> {
        let mut flux = vec![0.0; n];
        // Flux at interface i + 1/2
        for (i, f_slot) in flux.iter_mut().enumerate() {
            if c_vel >= 0.0 {
                let im2 = (i + n - 2) % n;
                let im1 = (i + n - 1) % n;
                let ip1 = (i + 1) % n;
                let ip2 = (i + 2) % n;
                *f_slot = c_vel * weno5_reconstruct_plus(u[im2], u[im1], u[i], u[ip1], u[ip2]);
            } else {
                let ip3 = (i + 3) % n;
                let ip2 = (i + 2) % n;
                let ip1 = (i + 1) % n;
                let im1 = (i + n - 1) % n;
                *f_slot = c_vel * weno5_reconstruct_plus(u[ip3], u[ip2], u[ip1], u[i], u[im1]);
            }
        }
        let inv_dx = 1.0 / dx;
        (0..n)
            .map(|i| {
                let im1 = (i + n - 1) % n;
                -(flux[i] - flux[im1]) * inv_dx
            })
            .collect()
    };

    let mut u = u0.to_vec();
    for _ in 0..steps {
        let k1 = rhs_op(&u);
        let u1: Vec<f64> = u.iter().zip(k1.iter()).map(|(&a, &r)| a + dt * r).collect();
        let k2 = rhs_op(&u1);
        let u2: Vec<f64> = (0..n)
            .map(|i| 0.75 * u[i] + 0.25 * (u1[i] + dt * k2[i]))
            .collect();
        let k3 = rhs_op(&u2);
        for i in 0..n {
            u[i] = (1.0 / 3.0) * u[i] + (2.0 / 3.0) * (u2[i] + dt * k3[i]);
        }
    }
    Ok(u)
}

/// 1D Finite-Volume Rusanov (Local Lax-Friedrichs) Shallow-Water Equations Riemann Solver
/// with reflective wall boundary conditions. Returns `(height_h, momentum_hu)`.
pub fn rusanov_shallow_water_1d(
    h0: &[f64],
    hu0: &[f64],
    dx: f64,
    dt: f64,
    steps: usize,
) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    let n = h0.len();
    if n < 4 || hu0.len() != n || dx <= 0.0 || dt <= 0.0 {
        return Err(inv_arg("rusanov_shallow_water_1d invalid inputs"));
    }
    ensure_finite(h0, "rusanov h0")?;
    ensure_finite(hu0, "rusanov hu0")?;
    if h0.iter().any(|&h| h <= 0.0) {
        return Err(inv_arg("rusanov_shallow_water_1d requires strictly positive depth h0"));
    }

    let mut h = h0.to_vec();
    let mut hu = hu0.to_vec();
    let mut flux_h = vec![0.0; n + 1];
    let mut flux_hu = vec![0.0; n + 1];
    let inv_dx = 1.0 / dx;

    for _ in 0..steps {
        // Reflective boundaries: h_ghost = h_edge, hu_ghost = -hu_edge => flux_h = 0 at walls
        for iface in 0..=n {
            let (hl, hul, hr, hur) = if iface == 0 {
                (h[0], -hu[0], h[0], hu[0])
            } else if iface == n {
                (h[n - 1], hu[n - 1], h[n - 1], -hu[n - 1])
            } else {
                (h[iface - 1], hu[iface - 1], h[iface], hu[iface])
            };
            let ul = hul / hl.max(1e-12);
            let ur = hur / hr.max(1e-12);
            let cl = (GRAVITY_G * hl.max(1e-12)).sqrt();
            let cr = (GRAVITY_G * hr.max(1e-12)).sqrt();
            let smax = (ul.abs() + cl).max(ur.abs() + cr);

            let fl_h = hul;
            let fl_hu = hul * ul + 0.5 * GRAVITY_G * hl * hl;
            let fr_h = hur;
            let fr_hu = hur * ur + 0.5 * GRAVITY_G * hr * hr;

            flux_h[iface] = 0.5 * (fl_h + fr_h) - 0.5 * smax * (hr - hl);
            flux_hu[iface] = 0.5 * (fl_hu + fr_hu) - 0.5 * smax * (hur - hul);
        }

        for i in 0..n {
            h[i] -= dt * inv_dx * (flux_h[i + 1] - flux_h[i]);
            hu[i] -= dt * inv_dx * (flux_hu[i + 1] - flux_hu[i]);
        }
    }
    Ok((h, hu))
}

// ============================================================================
// 2. Thomas Tridiagonal O(N), Crank-Nicolson Implicit Diffusion, FFT Poisson, Arakawa Jacobian
// ============================================================================

/// Exact $O(N)$ Thomas Algorithm for tridiagonal linear systems:
/// `sub_a[i] x[i-1] + diag_b[i] x[i] + sup_c[i] x[i+1] = rhs_d[i]`.
pub fn thomas_tridiagonal_solve(
    sub_a: &[f64],
    diag_b: &[f64],
    sup_c: &[f64],
    rhs_d: &[f64],
) -> AxiomResult<Vec<f64>> {
    let n = diag_b.len();
    if n == 0 || sub_a.len() != n || sup_c.len() != n || rhs_d.len() != n {
        return Err(inv_arg("thomas_tridiagonal_solve length mismatch"));
    }
    ensure_finite(sub_a, "thomas sub_a")?;
    ensure_finite(diag_b, "thomas diag_b")?;
    ensure_finite(sup_c, "thomas sup_c")?;
    ensure_finite(rhs_d, "thomas rhs_d")?;

    let max_diag = diag_b.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let piv_tol = (max_diag * 1e-14).max(f64::MIN_POSITIVE);
    let mut c_star = vec![0.0; n];
    let mut d_star = vec![0.0; n];
    if max_diag == 0.0 || diag_b[0].abs() <= piv_tol {
        return Err(inv_arg("thomas_tridiagonal_solve zero pivot"));
    }
    c_star[0] = sup_c[0] / diag_b[0];
    d_star[0] = rhs_d[0] / diag_b[0];

    for i in 1..n {
        let denom = diag_b[i] - sub_a[i] * c_star[i - 1];
        if denom.abs() <= piv_tol {
            return Err(inv_arg("thomas_tridiagonal_solve zero pivot"));
        }
        c_star[i] = if i + 1 < n { sup_c[i] / denom } else { 0.0 };
        d_star[i] = (rhs_d[i] - sub_a[i] * d_star[i - 1]) / denom;
    }

    let mut x = vec![0.0; n];
    x[n - 1] = d_star[n - 1];
    for i in (0..(n - 1)).rev() {
        x[i] = d_star[i] - c_star[i] * x[i + 1];
    }
    Ok(x)
}

/// Unconditionally stable 2nd-order Crank-Nicolson 1D heat/eddy diffusion ($\partial_t u = \kappa \partial_{xx} u$)
/// with fixed Dirichlet endpoint values `u[0]` and `u[n-1]`.
pub fn crank_nicolson_diffusion_1d(
    u0: &[f64],
    kappa: f64,
    dx: f64,
    dt: f64,
    steps: usize,
) -> AxiomResult<Vec<f64>> {
    let n = u0.len();
    if n < 3 || kappa < 0.0 || dx <= 0.0 || dt <= 0.0 {
        return Err(inv_arg("crank_nicolson_diffusion_1d invalid arguments"));
    }
    ensure_finite(u0, "crank_nicolson u0")?;

    let m = n - 2;
    let r = 0.5 * kappa * dt / (dx * dx);
    let sub_a = vec![-r; m];
    let diag_b = vec![1.0 + 2.0 * r; m];
    let sup_c = vec![-r; m];

    let mut u = u0.to_vec();
    for _ in 0..steps {
        let mut rhs = vec![0.0; m];
        for (j, rhs_slot) in rhs.iter_mut().enumerate() {
            let idx = j + 1;
            *rhs_slot = r * u[idx - 1] + (1.0 - 2.0 * r) * u[idx] + r * u[idx + 1];
        }
        rhs[0] += r * u[0];
        rhs[m - 1] += r * u[n - 1];
        let interior = thomas_tridiagonal_solve(&sub_a, &diag_b, &sup_c, &rhs)?;
        u[1..(n - 1)].copy_from_slice(&interior);
    }
    Ok(u)
}

/// Exact FFT Spectral Periodic 1D Poisson Solver solving $\partial_{xx} \psi = \zeta$ with zero-mean gauge.
pub fn fft_poisson_1d_periodic(vorticity: &[f64], domain_length: f64) -> AxiomResult<Vec<f64>> {
    let n = vorticity.len();
    if n < 4 || !n.is_power_of_two() || domain_length <= 0.0 {
        return Err(inv_arg(
            "fft_poisson_1d_periodic requires power-of-two n >= 4 and L > 0",
        ));
    }
    ensure_finite(vorticity, "fft_poisson_1d_periodic")?;

    let mut spec: Vec<(f64, f64)> = vorticity.iter().map(|&z| (z, 0.0)).collect();
    fft_radix2_inplace(&mut spec, false)?;
    spec[0] = (0.0, 0.0);
    for (m, coeff) in spec.iter_mut().enumerate().skip(1) {
        let k_int = if m <= n / 2 {
            m as f64
        } else {
            (m as isize - n as isize) as f64
        };
        let wn = 2.0 * PI * k_int / domain_length;
        let inv_neg_k2 = -1.0 / (wn * wn);
        coeff.0 *= inv_neg_k2;
        coeff.1 *= inv_neg_k2;
    }
    fft_radix2_inplace(&mut spec, true)?;
    Ok(spec.into_iter().map(|(re, _)| re).collect())
}

/// Arakawa (1966) 2nd-Order Energy- and Enstrophy-Conserving Discrete Jacobian
/// $J(\psi, \zeta) = \frac{1}{3}(J^{++} + J^{+\times} + J^{\times+})$ on a doubly-periodic `nx x ny` grid.
pub fn arakawa_jacobian_2d_periodic(
    nx: usize,
    ny: usize,
    psi: &[f64],
    zeta: &[f64],
    dx: f64,
    dy: f64,
) -> AxiomResult<Vec<f64>> {
    if nx < 3 || ny < 3 || psi.len() != nx * ny || zeta.len() != nx * ny || dx <= 0.0 || dy <= 0.0
    {
        return Err(inv_arg("arakawa_jacobian_2d_periodic invalid dimensions"));
    }
    ensure_finite(psi, "arakawa psi")?;
    ensure_finite(zeta, "arakawa zeta")?;

    let idx = |ix: usize, iy: usize| -> usize { iy * nx + ix };
    let inv_4dxdy = 1.0 / (4.0 * dx * dy);
    let mut jac = vec![0.0; nx * ny];

    for jy in 0..ny {
        let jyp = (jy + 1) % ny;
        let jym = (jy + ny - 1) % ny;
        for ix in 0..nx {
            let ixp = (ix + 1) % nx;
            let ixm = (ix + nx - 1) % nx;

            let p_ip_j = psi[idx(ixp, jy)];
            let p_im_j = psi[idx(ixm, jy)];
            let p_i_jp = psi[idx(ix, jyp)];
            let p_i_jm = psi[idx(ix, jym)];
            let p_ip_jp = psi[idx(ixp, jyp)];
            let p_ip_jm = psi[idx(ixp, jym)];
            let p_im_jp = psi[idx(ixm, jyp)];
            let p_im_jm = psi[idx(ixm, jym)];

            let z_ip_j = zeta[idx(ixp, jy)];
            let z_im_j = zeta[idx(ixm, jy)];
            let z_i_jp = zeta[idx(ix, jyp)];
            let z_i_jm = zeta[idx(ix, jym)];
            let z_ip_jp = zeta[idx(ixp, jyp)];
            let z_ip_jm = zeta[idx(ixp, jym)];
            let z_im_jp = zeta[idx(ixm, jyp)];
            let z_im_jm = zeta[idx(ixm, jym)];

            let j_pp = ((p_ip_j - p_im_j) * (z_i_jp - z_i_jm)
                - (p_i_jp - p_i_jm) * (z_ip_j - z_im_j))
                * inv_4dxdy;
            let j_px = (p_ip_j * (z_ip_jp - z_ip_jm)
                - p_im_j * (z_im_jp - z_im_jm)
                - p_i_jp * (z_ip_jp - z_im_jp)
                + p_i_jm * (z_ip_jm - z_im_jm))
                * inv_4dxdy;
            let j_xp = (z_i_jp * (p_ip_jp - p_im_jp)
                - z_i_jm * (p_ip_jm - p_im_jm)
                - z_ip_j * (p_ip_jp - p_ip_jm)
                + z_im_j * (p_im_jp - p_im_jm))
                * inv_4dxdy;

            jac[idx(ix, jy)] = (j_pp + j_px + j_xp) / 3.0;
        }
    }
    Ok(jac)
}

// ============================================================================
// 3. Lorenz-96 Strong-Constraint 4D-Var (Exact Adjoint), ETKF, Lyapunov, & SVD EOF
// ============================================================================

fn lorenz96_rhs(x: &[f64], forcing_f: f64) -> Vec<f64> {
    let n = x.len();
    (0..n)
        .map(|i| {
            let ip1 = (i + 1) % n;
            let im1 = (i + n - 1) % n;
            let im2 = (i + n - 2) % n;
            (x[ip1] - x[im2]) * x[im1] - x[i] + forcing_f
        })
        .collect()
}

fn lorenz96_rhs_adjoint(x: &[f64], adj_out: &[f64]) -> Vec<f64> {
    // f_i(x) = (x_{i+1} - x_{i-2}) x_{i-1} - x_i + F
    // (J^T a)_k = sum_i (df_i / dx_k) a_i
    let n = x.len();
    let mut adj_in = vec![0.0; n];
    for i in 0..n {
        let ai = adj_out[i];
        let ip1 = (i + 1) % n;
        let im1 = (i + n - 1) % n;
        let im2 = (i + n - 2) % n;
        adj_in[ip1] += x[im1] * ai;
        adj_in[im2] -= x[im1] * ai;
        adj_in[im1] += (x[ip1] - x[im2]) * ai;
        adj_in[i] -= ai;
    }
    adj_in
}

struct Rk4TapeStep {
    x: Vec<f64>,
    x1: Vec<f64>,
    x2: Vec<f64>,
    x3: Vec<f64>,
}

fn lorenz96_rk4_step_with_tape(x: &[f64], forcing_f: f64, dt: f64) -> (Vec<f64>, Rk4TapeStep) {
    let n = x.len();
    let k1 = lorenz96_rhs(x, forcing_f);
    let x1: Vec<f64> = (0..n).map(|i| x[i] + 0.5 * dt * k1[i]).collect();
    let k2 = lorenz96_rhs(&x1, forcing_f);
    let x2: Vec<f64> = (0..n).map(|i| x[i] + 0.5 * dt * k2[i]).collect();
    let k3 = lorenz96_rhs(&x2, forcing_f);
    let x3: Vec<f64> = (0..n).map(|i| x[i] + dt * k3[i]).collect();
    let k4 = lorenz96_rhs(&x3, forcing_f);
    let x_next: Vec<f64> = (0..n)
        .map(|i| x[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
        .collect();
    (
        x_next,
        Rk4TapeStep {
            x: x.to_vec(),
            x1,
            x2,
            x3,
        },
    )
}

fn lorenz96_rk4_step_adjoint(tape: &Rk4TapeStep, dt: f64, adj_next: &[f64]) -> Vec<f64> {
    let n = adj_next.len();
    let mut adj_x = adj_next.to_vec();

    let adj_k4: Vec<f64> = adj_next.iter().map(|&a| a * (dt / 6.0)).collect();
    let adj_x3 = lorenz96_rhs_adjoint(&tape.x3, &adj_k4);
    for i in 0..n {
        adj_x[i] += adj_x3[i];
    }

    let adj_k3: Vec<f64> = (0..n)
        .map(|i| adj_next[i] * (dt / 3.0) + adj_x3[i] * dt)
        .collect();
    let adj_x2 = lorenz96_rhs_adjoint(&tape.x2, &adj_k3);
    for i in 0..n {
        adj_x[i] += adj_x2[i];
    }

    let adj_k2: Vec<f64> = (0..n)
        .map(|i| adj_next[i] * (dt / 3.0) + adj_x2[i] * (0.5 * dt))
        .collect();
    let adj_x1 = lorenz96_rhs_adjoint(&tape.x1, &adj_k2);
    for i in 0..n {
        adj_x[i] += adj_x1[i];
    }

    let adj_k1: Vec<f64> = (0..n)
        .map(|i| adj_next[i] * (dt / 6.0) + adj_x1[i] * (0.5 * dt))
        .collect();
    let adj_x0_from_k1 = lorenz96_rhs_adjoint(&tape.x, &adj_k1);
    for i in 0..n {
        adj_x[i] += adj_x0_from_k1[i];
    }
    adj_x
}

/// Single RK4 step of the $N$-variable chaotic Lorenz-96 atmospheric ring ($\dot{X}_i = (X_{i+1}-X_{i-2})X_{i-1} - X_i + F$).
pub fn lorenz96_rk4_step(x: &[f64], forcing_f: f64, dt: f64) -> AxiomResult<Vec<f64>> {
    if x.len() < 4 || !forcing_f.is_finite() || !dt.is_finite() || dt <= 0.0 {
        return Err(inv_arg("lorenz96_rk4_step requires n >= 4 and dt > 0"));
    }
    ensure_finite(x, "lorenz96_rk4_step")?;
    Ok(lorenz96_rk4_step_with_tape(x, forcing_f, dt).0)
}

/// Configuration for [`lorenz96_4dvar_assimilate`].
#[derive(Debug, Clone, Copy)]
pub struct Lorenz96FourDVarConfig {
    pub forcing_f: f64,
    pub dt: f64,
    pub sigma_b: f64,
    pub sigma_o: f64,
    pub lbfgs_iters: usize,
}

/// Outcome of Strong-Constraint 4D-Var assimilation [`lorenz96_4dvar_assimilate`].
#[derive(Debug, Clone)]
pub struct FourDVarOutcome {
    pub x0_analysis: Vec<f64>,
    pub initial_cost: f64,
    pub final_cost: f64,
}

/// Strong-Constraint 4D-Var Data Assimilation on Lorenz-96 using the exact discrete RK4 Adjoint
/// and L-BFGS optimization over an observation window `obs_window[0..T][0..N]`.
pub fn lorenz96_4dvar_assimilate(
    cfg: Lorenz96FourDVarConfig,
    xb: &[f64],
    obs_window: &[Vec<Option<f64>>],
) -> AxiomResult<FourDVarOutcome> {
    let n = xb.len();
    if n < 4
        || obs_window.is_empty()
        || obs_window.iter().any(|row| row.len() != n)
        || cfg.dt <= 0.0
        || cfg.sigma_b <= 0.0
        || cfg.sigma_o <= 0.0
    {
        return Err(inv_arg("lorenz96_4dvar_assimilate invalid arguments"));
    }
    ensure_finite(xb, "lorenz96_4dvar xb")?;

    let inv_b2 = 1.0 / (cfg.sigma_b * cfg.sigma_b);
    let inv_o2 = 1.0 / (cfg.sigma_o * cfg.sigma_o);

    let cost_and_grad = |x0: &[f64]| -> (f64, Vec<f64>) {
        let mut states = Vec::with_capacity(obs_window.len());
        let mut tapes = Vec::with_capacity(obs_window.len().saturating_sub(1));
        let mut cur = x0.to_vec();
        states.push(cur.clone());
        for _ in 1..obs_window.len() {
            let (nxt, tape) = lorenz96_rk4_step_with_tape(&cur, cfg.forcing_f, cfg.dt);
            states.push(nxt.clone());
            tapes.push(tape);
            cur = nxt;
        }

        let mut cost = 0.0;
        let mut grad_x0 = vec![0.0; n];
        for i in 0..n {
            let diff = x0[i] - xb[i];
            cost += 0.5 * inv_b2 * diff * diff;
            grad_x0[i] = inv_b2 * diff;
        }

        let mut adj = vec![0.0; n];
        for t in (0..obs_window.len()).rev() {
            for i in 0..n {
                if let Some(y_ti) = obs_window[t][i] {
                    let innov = states[t][i] - y_ti;
                    cost += 0.5 * inv_o2 * innov * innov;
                    adj[i] += inv_o2 * innov;
                }
            }
            if t > 0 {
                adj = lorenz96_rk4_step_adjoint(&tapes[t - 1], cfg.dt, &adj);
            }
        }
        for i in 0..n {
            grad_x0[i] += adj[i];
        }
        (cost, grad_x0)
    };

    let (initial_cost, _) = cost_and_grad(xb);
    let opt = lbfgs_minimize(xb, 8, cfg.lbfgs_iters.max(5), 1e-8, cost_and_grad)?;
    Ok(FourDVarOutcome {
        x0_analysis: opt.x,
        initial_cost,
        final_cost: opt.f_val,
    })
}

/// Hunt et al. (2007) Ensemble Transform Kalman Filter (ETKF) deterministic square-root update.
/// `ensemble` is `K` members of length `N`; `obs_indices` selects observed state indices (`M`).
pub fn etkf_ensemble_update(
    ensemble: &[Vec<f64>],
    obs_indices: &[usize],
    y_obs: &[f64],
    r_obs_var: f64,
    inflation: f64,
) -> AxiomResult<Vec<Vec<f64>>> {
    let k_ens = ensemble.len();
    if k_ens < 2 || obs_indices.is_empty() || obs_indices.len() != y_obs.len() || r_obs_var <= 0.0 || inflation <= 0.0 {
        return Err(inv_arg("etkf_ensemble_update invalid dimensions or variance"));
    }
    let n_state = ensemble[0].len();
    if n_state == 0
        || ensemble.iter().any(|m| m.len() != n_state)
        || obs_indices.iter().any(|&idx| idx >= n_state)
    {
        return Err(inv_arg("etkf_ensemble_update inconsistent state/obs indices"));
    }
    for member in ensemble {
        ensure_finite(member, "etkf member")?;
    }
    ensure_finite(y_obs, "etkf y_obs")?;

    let inv_k = 1.0 / (k_ens as f64);
    let mut x_mean = vec![0.0; n_state];
    for member in ensemble {
        for (i, &val) in member.iter().enumerate() {
            x_mean[i] += val * inv_k;
        }
    }

    // X_b: N x K perturbations; Y_b: M x K observed perturbations
    let m_obs = obs_indices.len();
    let mut xb_pert = vec![0.0; n_state * k_ens];
    let mut yb_pert = vec![0.0; m_obs * k_ens];
    let mut yb_mean = vec![0.0; m_obs];
    for (o, &s_idx) in obs_indices.iter().enumerate() {
        yb_mean[o] = x_mean[s_idx];
    }
    for (m_idx, member) in ensemble.iter().enumerate() {
        for i in 0..n_state {
            xb_pert[i * k_ens + m_idx] = member[i] - x_mean[i];
        }
        for (o, &s_idx) in obs_indices.iter().enumerate() {
            yb_pert[o * k_ens + m_idx] = member[s_idx] - yb_mean[o];
        }
    }

    // P_tilde_inv = ((K - 1) / inflation) I_K + Y_b^T R^{-1} Y_b  (K x K SPD!)
    let inv_r = 1.0 / r_obs_var;
    let prior_prec = ((k_ens - 1) as f64) / inflation;
    let mut p_inv = vec![0.0; k_ens * k_ens];
    for p in 0..k_ens {
        p_inv[p * k_ens + p] = prior_prec;
        for q in 0..k_ens {
            let mut s = 0.0;
            for o in 0..m_obs {
                s += yb_pert[o * k_ens + p] * inv_r * yb_pert[o * k_ens + q];
            }
            p_inv[p * k_ens + q] += s;
        }
    }

    // Eigendecompose SPD p_inv = V Lambda V^T => P_tilde = V Lambda^{-1} V^T,
    // W_a = [(K - 1) P_tilde]^{1/2} = V ((K - 1) / Lambda)^{1/2} V^T
    let eig = jacobi_symmetric_eigen_f64(k_ens, &p_inv, 40)?;
    let mut p_tilde = vec![0.0; k_ens * k_ens];
    let mut w_sym = vec![0.0; k_ens * k_ens];
    let km1 = (k_ens - 1) as f64;
    for col in 0..k_ens {
        let lam = eig.eigenvalues[col].max(1e-14);
        let inv_lam = 1.0 / lam;
        let sqrt_scale = (km1 / lam).sqrt();
        for i in 0..k_ens {
            let vi = eig.eigenvectors[i * k_ens + col];
            for j in 0..k_ens {
                let vj = eig.eigenvectors[j * k_ens + col];
                p_tilde[i * k_ens + j] += vi * inv_lam * vj;
                w_sym[i * k_ens + j] += vi * sqrt_scale * vj;
            }
        }
    }

    // w_mean = P_tilde * Y_b^T * R^{-1} * (y_obs - y_mean)
    let mut c_vec = vec![0.0; k_ens];
    for p in 0..k_ens {
        let mut s = 0.0;
        for o in 0..m_obs {
            s += yb_pert[o * k_ens + p] * inv_r * (y_obs[o] - yb_mean[o]);
        }
        c_vec[p] = s;
    }
    let mut w_mean = vec![0.0; k_ens];
    for i in 0..k_ens {
        let mut s = 0.0;
        for j in 0..k_ens {
            s += p_tilde[i * k_ens + j] * c_vec[j];
        }
        w_mean[i] = s;
    }

    // X_a(:, m) = x_mean + X_b * (w_mean + W_sym(:, m))
    let mut analysis = vec![vec![0.0; n_state]; k_ens];
    for m_idx in 0..k_ens {
        for i in 0..n_state {
            let mut acc = x_mean[i];
            for p in 0..k_ens {
                acc += xb_pert[i * k_ens + p] * (w_mean[p] + w_sym[p * k_ens + m_idx]);
            }
            analysis[m_idx][i] = acc;
        }
    }
    Ok(analysis)
}

/// Benettin Tangent-Space Renormalization Maximal Lyapunov Exponent ($\lambda_1 \approx 0.906$)
/// on the classic Lorenz-63 strange attractor ($\sigma=10, \rho=28, \beta=8/3$).
pub fn lorenz63_maximal_lyapunov_exponent(
    dt: f64,
    warmup_steps: usize,
    measure_steps: usize,
) -> AxiomResult<f64> {
    if !dt.is_finite() || dt <= 0.0 || measure_steps == 0 {
        return Err(inv_arg("lorenz63_maximal_lyapunov_exponent invalid inputs"));
    }
    let (sigma, rho, beta) = (10.0, 28.0, 8.0 / 3.0);
    let rhs = |s: [f64; 3]| -> [f64; 3] {
        [
            sigma * (s[1] - s[0]),
            s[0] * (rho - s[2]) - s[1],
            s[0] * s[1] - beta * s[2],
        ]
    };
    let tlm = |s: [f64; 3], v: [f64; 3]| -> [f64; 3] {
        [
            sigma * (v[1] - v[0]),
            (rho - s[2]) * v[0] - v[1] - s[0] * v[2],
            s[1] * v[0] + s[0] * v[1] - beta * v[2],
        ]
    };

    let mut state = [1.0, 1.0, 1.0];
    for _ in 0..warmup_steps {
        let k1 = rhs(state);
        let s1 = [state[0] + 0.5 * dt * k1[0], state[1] + 0.5 * dt * k1[1], state[2] + 0.5 * dt * k1[2]];
        let k2 = rhs(s1);
        let s2 = [state[0] + 0.5 * dt * k2[0], state[1] + 0.5 * dt * k2[1], state[2] + 0.5 * dt * k2[2]];
        let k3 = rhs(s2);
        let s3 = [state[0] + dt * k3[0], state[1] + dt * k3[1], state[2] + dt * k3[2]];
        let k4 = rhs(s3);
        for i in 0..3 {
            state[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }

    let mut v = [1.0, 0.0, 0.0];
    let mut log_stretch_sum = 0.0;
    for _ in 0..measure_steps {
        let k1 = rhs(state);
        let v1 = tlm(state, v);

        let s_a = [state[0] + 0.5 * dt * k1[0], state[1] + 0.5 * dt * k1[1], state[2] + 0.5 * dt * k1[2]];
        let va = [v[0] + 0.5 * dt * v1[0], v[1] + 0.5 * dt * v1[1], v[2] + 0.5 * dt * v1[2]];
        let k2 = rhs(s_a);
        let v2 = tlm(s_a, va);

        let s_b = [state[0] + 0.5 * dt * k2[0], state[1] + 0.5 * dt * k2[1], state[2] + 0.5 * dt * k2[2]];
        let vb = [v[0] + 0.5 * dt * v2[0], v[1] + 0.5 * dt * v2[1], v[2] + 0.5 * dt * v2[2]];
        let k3 = rhs(s_b);
        let v3 = tlm(s_b, vb);

        let s_c = [state[0] + dt * k3[0], state[1] + dt * k3[1], state[2] + dt * k3[2]];
        let vc = [v[0] + dt * v3[0], v[1] + dt * v3[1], v[2] + dt * v3[2]];
        let k4 = rhs(s_c);
        let v4 = tlm(s_c, vc);

        for i in 0..3 {
            state[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            v[i] += (dt / 6.0) * (v1[i] + 2.0 * v2[i] + 2.0 * v3[i] + v4[i]);
        }
        let nrm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-30);
        log_stretch_sum += nrm.ln();
        v = [v[0] / nrm, v[1] / nrm, v[2] / nrm];
    }

    Ok(log_stretch_sum / ((measure_steps as f64) * dt))
}

/// Outcome of SVD Empirical Orthogonal Function (EOF) climate teleconnection decomposition.
#[derive(Debug, Clone)]
pub struct EofOutcome {
    pub variance_fractions: Vec<f64>,
    pub eof1_spatial: Vec<f64>,
    pub pc1_timeseries: Vec<f64>,
}

/// Empirical Orthogonal Function (EOF / Principal Component) Analysis of an `n_time x n_space`
/// climate anomaly matrix using Jacobi Thin SVD.
pub fn eof_teleconnection_svd(
    n_time: usize,
    n_space: usize,
    anomalies: &[f64],
) -> AxiomResult<EofOutcome> {
    if n_time < 2 || n_space < 2 || anomalies.len() != n_time * n_space {
        return Err(inv_arg("eof_teleconnection_svd invalid dimensions"));
    }
    ensure_finite(anomalies, "eof_teleconnection_svd")?;

    let svd = svd_jacobi_f64(n_time, n_space, anomalies)?;
    let r = n_time.min(n_space);
    let total_energy: f64 = svd.s.iter().map(|&sv| sv * sv).sum::<f64>().max(1e-30);
    let variance_fractions: Vec<f64> = svd.s.iter().map(|&sv| (sv * sv) / total_energy).collect();
    let eof1_spatial = svd.vt[..n_space].to_vec();
    let pc1_timeseries: Vec<f64> = (0..n_time).map(|t| svd.u[t * r] * svd.s[0]).collect();
    Ok(EofOutcome {
        variance_fractions,
        eof1_spatial,
        pc1_timeseries,
    })
}

// ============================================================================
// 4. Radiative Transfer, QG Omega, EP Flux, Ocean Gyres/Waves, Köhler, FSS, Rank Histogram
// ============================================================================

/// Eddington / Meador-Weaver Two-Stream Plane-Parallel Cloud/Aerosol Radiative Transfer.
/// Returns `(reflectance_R, transmittance_T, absorptance_A)` with $R + T + A = 1$.
pub fn two_stream_radiative_transfer(
    optical_depth_tau: f64,
    single_scatter_albedo_w0: f64,
    asymmetry_g: f64,
) -> AxiomResult<(f64, f64, f64)> {
    if !optical_depth_tau.is_finite()
        || optical_depth_tau < 0.0
        || !(0.0..=1.0).contains(&single_scatter_albedo_w0)
        || !(-1.0..=1.0).contains(&asymmetry_g)
    {
        return Err(inv_arg("two_stream_radiative_transfer invalid optical parameters"));
    }
    let w0 = single_scatter_albedo_w0.min(1.0 - 1e-12);
    let gamma1 = 0.25 * (7.0 - w0 * (4.0 + 3.0 * asymmetry_g));
    let gamma2 = -0.25 * (1.0 - w0 * (4.0 - 3.0 * asymmetry_g));
    let k = (gamma1 * gamma1 - gamma2 * gamma2).max(0.0).sqrt();
    let kt = (k * optical_depth_tau).min(200.0);
    let exp_neg_kt = (-kt).exp();
    let exp_neg_2kt = exp_neg_kt * exp_neg_kt;

    // Rewrite sinh/cosh in ratio form with exp(-k*tau) for unconditional stability at large tau
    let denom = k * (1.0 + exp_neg_2kt) + gamma1 * (1.0 - exp_neg_2kt);
    let refl = (gamma2 * (1.0 - exp_neg_2kt) / denom).clamp(0.0, 1.0);
    let trans = (2.0 * k * exp_neg_kt / denom).clamp(0.0, 1.0);
    let absorp = (1.0 - refl - trans).max(0.0);
    Ok((refl, trans, absorp))
}

/// 1D Vertical Quasi-Geostrophic Omega Equation solver:
/// $(-\sigma k_h^2 + f_0^2 \partial_{pp}) \omega(p) = \text{forcing}(p)$ with $\omega_{\text{top}} = \omega_{\text{sfc}} = 0$.
pub fn qg_omega_vertical_velocity_1d(
    forcing_interior: &[f64],
    sigma_stability: f64,
    f0: f64,
    k_horiz: f64,
    dp_pa: f64,
) -> AxiomResult<Vec<f64>> {
    let m = forcing_interior.len();
    if m < 2 || sigma_stability <= 0.0 || f0 == 0.0 || k_horiz <= 0.0 || dp_pa <= 0.0 {
        return Err(inv_arg("qg_omega_vertical_velocity_1d invalid parameters"));
    }
    ensure_finite(forcing_interior, "qg_omega forcing")?;

    let inv_c_off = (dp_pa * dp_pa) / (f0 * f0);
    let burger_sq = sigma_stability * k_horiz * k_horiz * inv_c_off;
    let sub_a = vec![1.0; m];
    let diag_b = vec![-(2.0 + burger_sq); m];
    let sup_c = vec![1.0; m];
    let rhs_scaled: Vec<f64> = forcing_interior.iter().map(|&f| f * inv_c_off).collect();
    thomas_tridiagonal_solve(&sub_a, &diag_b, &sup_c, &rhs_scaled)
}

/// Stratospheric Eliassen-Palm (EP) Eddy Wave-Activity Flux $(F_y, F_z)$:
/// $F_y = -\rho_0 \overline{u' v'}$, $F_z = \rho_0 f_0 \overline{v' \theta'} / (\partial_z \bar{\theta})$.
pub fn eliassen_palm_flux(
    u_prime: &[f64],
    v_prime: &[f64],
    theta_prime: &[f64],
    dtheta_dz: f64,
    f0: f64,
    rho0: f64,
) -> AxiomResult<(f64, f64)> {
    let n = u_prime.len();
    if n == 0
        || v_prime.len() != n
        || theta_prime.len() != n
        || dtheta_dz.abs() < 1e-12
        || rho0 <= 0.0
    {
        return Err(inv_arg("eliassen_palm_flux invalid inputs"));
    }
    ensure_finite(u_prime, "ep u_prime")?;
    ensure_finite(v_prime, "ep v_prime")?;
    ensure_finite(theta_prime, "ep theta_prime")?;

    let inv_n = 1.0 / (n as f64);
    let uv_bar: f64 = u_prime
        .iter()
        .zip(v_prime.iter())
        .map(|(&u, &v)| u * v)
        .sum::<f64>()
        * inv_n;
    let vth_bar: f64 = v_prime
        .iter()
        .zip(theta_prime.iter())
        .map(|(&v, &th)| v * th)
        .sum::<f64>()
        * inv_n;
    let fy = -rho0 * uv_bar;
    let fz = rho0 * f0 * vth_bar / dtheta_dz;
    Ok((fy, fz))
}

/// Stommel (1948) Westward-Intensified Wind-Driven Ocean Gyre (Gulf Stream / Kuroshio)
/// meridional velocity profile $v(x) = \partial_x \psi(x)$ across normalized longitude $x/L \in [0, 1]$.
/// `epsilon = r_drag / (beta * L) << 1` produces intense western boundary current!
pub fn stommel_western_boundary_meridional_velocity(
    x_norm: &[f64],
    sverdrup_interior_scale: f64,
    epsilon_wbc: f64,
) -> AxiomResult<Vec<f64>> {
    if x_norm.is_empty() || !sverdrup_interior_scale.is_finite() || epsilon_wbc <= 1e-4 {
        return Err(inv_arg("stommel_western_boundary_meridional_velocity invalid inputs"));
    }
    ensure_finite(x_norm, "stommel x_norm")?;

    // Solution of eps * psi'' + psi' = -1 with psi(0) = psi(1) = 0:
    // psi(x) = (1 - x) - (exp(-x/eps) - exp(-1/eps)) / (1 - exp(-1/eps))  (up to constant)
    // Exact ODE: eps psi'' + psi' = -S => psi(x) = S * [ (1 - exp(-x/eps))/(1 - exp(-1/eps)) - x ]
    // => v(x) = d psi / dx = S * [ (1/eps) * exp(-x/eps) / (1 - exp(-1/eps)) - 1 ]
    let exp_inv = (-1.0 / epsilon_wbc).exp();
    let denom = (1.0 - exp_inv).max(1e-30);
    let out: Vec<f64> = x_norm
        .iter()
        .map(|&xn| {
            let xc = xn.clamp(0.0, 1.0);
            sverdrup_interior_scale
                * (((-xc / epsilon_wbc).exp() / (epsilon_wbc * denom)) - 1.0)
        })
        .collect();
    Ok(out)
}

/// Exact Surface Gravity Wave Dispersion Solver ($\omega^2 = g k \tanh(k H)$) via Newton-Raphson.
/// Returns `(wavenumber_k_rad_m, phase_speed_c_ms)`.
pub fn gravity_wave_dispersion_wavenumber(
    period_sec: f64,
    depth_h_m: f64,
) -> AxiomResult<(f64, f64)> {
    if !period_sec.is_finite() || period_sec <= 0.0 || !depth_h_m.is_finite() || depth_h_m <= 0.0 {
        return Err(inv_arg("gravity_wave_dispersion_wavenumber requires T > 0, H > 0"));
    }
    let omega = 2.0 * PI / period_sec;
    let k0_deep = (omega * omega) / GRAVITY_G;
    // Fenton-McKee initial guess
    let mut k = k0_deep / ((k0_deep * depth_h_m).sqrt().tanh()).max(1e-6);

    for _ in 0..30 {
        let kh = k * depth_h_m;
        let th = kh.tanh();
        let sech2 = 1.0 - th * th;
        let f = GRAVITY_G * k * th - omega * omega;
        let df = GRAVITY_G * (th + kh * sech2);
        let step = f / df.max(1e-30);
        k = (k - step).max(1e-12);
        if step.abs() <= 1e-13 * k {
            break;
        }
    }
    Ok((k, omega / k))
}

/// Pierson-Moskowitz (1964) Fully-Developed Ocean Wind-Wave Energy Spectrum $S(f)$ ($\text{m}^2/\text{Hz}$)
/// and Significant Wave Height $H_s = 4 \sqrt{\int S(f)\,df}$ (m).
pub fn pierson_moskowitz_wave_spectrum(
    freqs_hz: &[f64],
    wind_u19_5_ms: f64,
) -> AxiomResult<(Vec<f64>, f64)> {
    if freqs_hz.len() < 2 || wind_u19_5_ms <= 0.0 || freqs_hz.iter().any(|&f| !f.is_finite() || f <= 0.0) {
        return Err(inv_arg("pierson_moskowitz_wave_spectrum invalid frequencies or wind"));
    }

    let alpha_pm = 0.0081;
    let beta_pm = 0.74;
    let f0 = GRAVITY_G / (2.0 * PI * wind_u19_5_ms);
    let spec: Vec<f64> = freqs_hz
        .iter()
        .map(|&f| {
            let ratio = f0 / f;
            let r4 = ratio * ratio * ratio * ratio;
            (alpha_pm * GRAVITY_G * GRAVITY_G / ((2.0 * PI).powi(4) * f.powi(5)))
                * (-beta_pm * r4).exp()
        })
        .collect();

    let mut m0 = 0.0;
    for i in 1..freqs_hz.len() {
        let df = (freqs_hz[i] - freqs_hz[i - 1]).abs();
        m0 += 0.5 * (spec[i] + spec[i - 1]) * df;
    }
    let hs = 4.0 * m0.sqrt();
    Ok((spec, hs))
}

/// Seinfeld & Pandis Köhler Aerosol-Cloud Droplet Activation Theory (Kelvin curvature + Raoult solute).
/// Returns `(critical_radius_m, critical_supersaturation_fraction)`.
pub fn kohler_critical_radius_and_supersat(
    temp_k: f64,
    dry_radius_m: f64,
    vant_hoff_i: f64,
    solute_density_kgm3: f64,
    solute_molar_mass_kgmol: f64,
) -> AxiomResult<(f64, f64)> {
    if temp_k <= 150.0
        || dry_radius_m <= 0.0
        || vant_hoff_i <= 0.0
        || solute_density_kgm3 <= 0.0
        || solute_molar_mass_kgmol <= 0.0
    {
        return Err(inv_arg("kohler_critical_radius_and_supersat invalid inputs"));
    }
    let sigma_w = 0.072; // J/m^2 surface tension of water
    let rho_w = 1000.0; // kg/m^3
    let m_w = 0.018_015; // kg/mol
    let r_univ = 8.314_462_6; // J/(mol K)

    // Kelvin curvature parameter A (m) and Raoult solute parameter B (m^3)
    let a_kelvin = (2.0 * sigma_w * m_w) / (rho_w * r_univ * temp_k);
    let b_raoult = (vant_hoff_i * solute_density_kgm3 * m_w * dry_radius_m.powi(3))
        / (rho_w * solute_molar_mass_kgmol);

    let r_crit = (3.0 * b_raoult / a_kelvin).sqrt();
    let s_crit = ((4.0 * a_kelvin.powi(3)) / (27.0 * b_raoult)).sqrt();
    Ok((r_crit, s_crit))
}

/// Roberts & Lean (2008) Neighborhood Spatial Verification Fractions Skill Score (`FSS in [0, 1]`).
pub fn fractions_skill_score_2d(
    rows: usize,
    cols: usize,
    fcst: &[f64],
    obs: &[f64],
    threshold: f64,
    radius: usize,
) -> AxiomResult<f64> {
    if rows == 0 || cols == 0 || fcst.len() != rows * cols || obs.len() != rows * cols {
        return Err(inv_arg("fractions_skill_score_2d dimension mismatch"));
    }
    ensure_finite(fcst, "fss fcst")?;
    ensure_finite(obs, "fss obs")?;

    let box_fractions = |field: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; rows * cols];
        for r in 0..rows {
            let r0 = r.saturating_sub(radius);
            let r1 = (r + radius).min(rows - 1);
            for c in 0..cols {
                let c0 = c.saturating_sub(radius);
                let c1 = (c + radius).min(cols - 1);
                let mut cnt = 0usize;
                let mut hits = 0usize;
                for rr in r0..=r1 {
                    for cc in c0..=c1 {
                        cnt += 1;
                        if field[rr * cols + cc] >= threshold {
                            hits += 1;
                        }
                    }
                }
                out[r * cols + c] = (hits as f64) / (cnt as f64);
            }
        }
        out
    };

    let f_frac = box_fractions(fcst);
    let o_frac = box_fractions(obs);
    let mut mse = 0.0;
    let mut mse_ref = 0.0;
    for (&f, &o) in f_frac.iter().zip(o_frac.iter()) {
        let d = f - o;
        mse += d * d;
        mse_ref += f * f + o * o;
    }
    if mse_ref <= 1e-15 {
        return Ok(1.0);
    }
    Ok((1.0 - mse / mse_ref).clamp(0.0, 1.0))
}

/// Talagrand Ensemble Rank Histogram (`M + 1` bins) and Pearson $\chi^2$ uniformity statistic.
/// `ensemble_cases[case_idx]` holds the `M` member forecasts for `observations[case_idx]`.
pub fn talagrand_rank_histogram(
    ensemble_cases: &[Vec<f64>],
    observations: &[f64],
) -> AxiomResult<(Vec<usize>, f64)> {
    let n_cases = observations.len();
    if n_cases == 0 || ensemble_cases.len() != n_cases || ensemble_cases[0].is_empty() {
        return Err(inv_arg("talagrand_rank_histogram empty inputs"));
    }
    let m = ensemble_cases[0].len();
    if ensemble_cases.iter().any(|e| e.len() != m) {
        return Err(inv_arg("talagrand_rank_histogram inconsistent ensemble size"));
    }
    ensure_finite(observations, "talagrand observations")?;

    let mut bins = vec![0usize; m + 1];
    for (ens, &obs) in ensemble_cases.iter().zip(observations.iter()) {
        ensure_finite(ens, "talagrand ens")?;
        let rank = ens.iter().filter(|&&v| v < obs).count();
        bins[rank] += 1;
    }
    let expected = (n_cases as f64) / ((m + 1) as f64);
    let chi2: f64 = bins
        .iter()
        .map(|&c| {
            let d = (c as f64) - expected;
            (d * d) / expected
        })
        .sum();
    Ok((bins, chi2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weno5_arakawa_conservation_and_lorenz96_4dvar_adjoint_are_exact() {
        // 1. WENO5 mass conservation
        let u0: Vec<f64> = (0..32)
            .map(|i| (2.0 * PI * (i as f64) / 32.0).sin() + 1.5)
            .collect();
        let mass0: f64 = u0.iter().sum();
        let u1 = weno5_periodic_advect_rk3(&u0, 1.0, 1.0 / 32.0, 0.005, 40).unwrap();
        let mass1: f64 = u1.iter().sum();
        assert!((mass0 - mass1).abs() < 1e-12);

        // 2. Arakawa Jacobian exact discrete energy & enstrophy conservation
        let (nx, ny) = (8, 8);
        let psi: Vec<f64> = (0..(nx * ny))
            .map(|k| ((k as f64) * 0.7).sin() + 0.4 * ((k as f64) * 1.3).cos())
            .collect();
        let zeta: Vec<f64> = (0..(nx * ny))
            .map(|k| ((k as f64) * 1.1).cos() - 0.5 * ((k as f64) * 0.5).sin())
            .collect();
        let jac = arakawa_jacobian_2d_periodic(nx, ny, &psi, &zeta, 1.0, 1.0).unwrap();
        let energy_tendency: f64 = psi.iter().zip(jac.iter()).map(|(p, j)| p * j).sum();
        let enstrophy_tendency: f64 = zeta.iter().zip(jac.iter()).map(|(z, j)| z * j).sum();
        assert!(energy_tendency.abs() < 1e-12, "Arakawa dE={energy_tendency}");
        assert!(
            enstrophy_tendency.abs() < 1e-12,
            "Arakawa dZ={enstrophy_tendency}"
        );

        // 3. Verify Lorenz-96 RK4 Adjoint matches finite difference to < 1e-7!
        let x0 = vec![8.1, 7.5, 8.4, 7.9, 8.2, 7.7];
        let (x1, tape) = lorenz96_rk4_step_with_tape(&x0, 8.0, 0.05);
        let seed_adj = vec![0.4, -0.7, 0.2, 1.1, -0.3, 0.6];
        let ana_grad = lorenz96_rk4_step_adjoint(&tape, 0.05, &seed_adj);
        let eps = 1e-6;
        for i in 0..6 {
            let mut xp = x0.clone();
            let mut xm = x0.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let yp = lorenz96_rk4_step(&xp, 8.0, 0.05).unwrap();
            let ym = lorenz96_rk4_step(&xm, 8.0, 0.05).unwrap();
            let fd: f64 = yp
                .iter()
                .zip(ym.iter())
                .zip(seed_adj.iter())
                .map(|((&p, &m), &w)| w * (p - m) / (2.0 * eps))
                .sum();
            assert!((ana_grad[i] - fd).abs() < 1e-7, "4D-Var adj mismatch at {i}: {} vs {fd}", ana_grad[i]);
            let _ = &x1;
        }
    }
}
