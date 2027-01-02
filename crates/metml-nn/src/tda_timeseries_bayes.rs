//! v0.9.0 Topological Data Analysis (`TDA` Vietoris-Rips Persistent Homology & Betti Curves),
//! Dynamical Systems & Spectral Time-Series (`SSA`, `Burg AR PSD`, `DMD`, `SINDy`, `Holt-Winters`),
//! Changepoint Detection (`Page CUSUM` + `Adams-MacKay BOCPD`),
//! Variational & Laplace Bayesian Inference (`CAVI ARD Linear Regression`, `Laplace Logistic Evidence`),
//! Probabilistic Graphical Models (`Tree/Chain Belief Propagation`, `Chow-Liu Dependence Tree`),
//! Manifold & Multi-View Learning (`Classical MDS vs Geodesic Isomap`, `Regularized CCA`, `FastICA`),
//! and Post-Hoc Uncertainty Calibration (`Temperature Scaling + ECE`, `Mondrian Conformal Intervals`).
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]` (enforced at crate root).

use core::f64::consts::{PI, TAU};
use metml_core::{floyd_warshall_apsp, kruskal_mst, AxiomError, AxiomResult, DisjointSet};
use metml_tensor::{
    cholesky_decompose_f64, cholesky_solve_f64, cholesky_solve_with_factor,
    jacobi_symmetric_eigen_f64, qr_least_squares_f64, svd_jacobi_f64,
};

#[inline]
fn inv_arg(msg: &str) -> AxiomError {
    AxiomError::InvalidArgument(msg.to_string())
}

#[inline]
fn non_finite(index: usize, msg: &str) -> AxiomError {
    AxiomError::NonFiniteDetected {
        index,
        detail: msg.to_string(),
    }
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
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Scale-safe Euclidean norm preventing intermediate `x^2` overflow or underflow.
#[inline]
fn norm2_f64(xs: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &v in xs {
        if v.is_nan() {
            return f64::NAN;
        }
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let mut sum_sq = 0.0_f64;
    for &v in xs {
        let s = v / max_abs;
        sum_sq += s * s;
    }
    max_abs * sum_sq.sqrt()
}

/// Scale-safe Euclidean distance `||a - b||_2`.
#[inline]
fn dist_l2_f64(a: &[f64], b: &[f64]) -> AxiomResult<f64> {
    let mut max_abs = 0.0_f64;
    for (idx, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        let diff = va - vb;
        if !diff.is_finite() {
            return Err(non_finite(idx, "Euclidean distance difference overflow"));
        }
        let ad = diff.abs();
        if ad > max_abs {
            max_abs = ad;
        }
    }
    if max_abs == 0.0 {
        return Ok(0.0);
    }
    let mut sum_sq = 0.0_f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let s = (va - vb) / max_abs;
        sum_sq += s * s;
    }
    let out = max_abs * sum_sq.sqrt();
    if !out.is_finite() {
        return Err(non_finite(0, "Euclidean distance overflow"));
    }
    Ok(out)
}

#[inline]
fn stable_sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

#[inline]
fn stable_softplus(z: f64) -> f64 {
    z.max(0.0) + (-z.abs()).exp().ln_1p()
}

/// Lanczos approximation ($g = 7, n = 9$) for $\ln \Gamma(z)$ on $z > 0$ accurate to $< 10^{-15}$.
fn lgamma_pos(z: f64) -> f64 {
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return PI.ln() - (PI * z).sin().ln() - lgamma_pos(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut acc = P[0];
    for (i, &c) in P.iter().enumerate().skip(1) {
        acc += c / (zm1 + (i as f64));
    }
    let t = zm1 + 7.5;
    0.5 * TAU.ln() + (zm1 + 0.5) * t.ln() - t + acc.ln()
}

// ============================================================================
// 1. Vietoris-Rips Persistent Homology (H0 & H1) on 2D Point Clouds
// ============================================================================

#[derive(Clone, Copy)]
struct VrEdge {
    u: usize,
    v: usize,
    dist: f64,
}

#[derive(Clone, Copy)]
struct VrTriangle {
    e_a: usize,
    e_b: usize,
    e_c: usize,
    diam: f64,
}

#[inline]
fn bitset_highest_bit(bits: &[u64; 32]) -> Option<usize> {
    for w in (0..32).rev() {
        let word = bits[w];
        if word != 0 {
            return Some(w * 64 + (63 - (word.leading_zeros() as usize)));
        }
    }
    None
}

/// Exact 0D (`H0`) and 1D (`H1`) Vietoris-Rips persistent homology over $\mathbb{Z}_2$
/// on a 2D point cloud (`2 <= points.len() <= 64`, `max_eps > 0`).
///
/// Returns `(h0_bars, h1_bars)`:
/// - `h0_bars`: finite `(0.0, death_eps)` component-merge persistence bars up to `max_eps`.
/// - `h1_bars`: non-zero persistence `(birth_edge_len, death_triangle_diam)` 1-cycle bars
///   (`death > birth + 1e-12`), with unpaired 1-cycle creators truncated at `max_eps`.
#[allow(clippy::type_complexity)]
pub fn vietoris_rips_persistence_0d_1d(
    points: &[(f64, f64)],
    max_eps: f64,
) -> AxiomResult<(Vec<(f64, f64)>, Vec<(f64, f64)>)> {
    let n = points.len();
    if !(2..=64).contains(&n) {
        return Err(inv_arg(
            "vietoris_rips_persistence_0d_1d requires 2 <= points.len() <= 64",
        ));
    }
    if !max_eps.is_finite() {
        return Err(non_finite(0, "vietoris_rips max_eps"));
    }
    if max_eps <= 0.0 {
        return Err(inv_arg(
            "vietoris_rips_persistence_0d_1d requires max_eps > 0",
        ));
    }
    for (idx, &(x, y)) in points.iter().enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(non_finite(idx, "vietoris_rips point coordinate"));
        }
    }

    let mut edges = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = points[i].0 - points[j].0;
            let dy = points[i].1 - points[j].1;
            if !dx.is_finite() || !dy.is_finite() {
                return Err(non_finite(i, "vietoris_rips coordinate difference overflow"));
            }
            let dist = dx.hypot(dy);
            if !dist.is_finite() {
                return Err(non_finite(i, "vietoris_rips pairwise distance overflow"));
            }
            if dist <= max_eps {
                edges.push(VrEdge { u: i, v: j, dist });
            }
        }
    }

    edges.sort_by(|a, b| {
        a.dist
            .total_cmp(&b.dist)
            .then_with(|| a.u.cmp(&b.u))
            .then_with(|| a.v.cmp(&b.v))
    });

    let m = edges.len();
    // Since n <= 64, m <= 64 * 63 / 2 = 2016 <= 32 * 64 = 2048.
    let mut edge_lookup = vec![usize::MAX; n * n];
    for (e_idx, e) in edges.iter().enumerate() {
        edge_lookup[e.u * n + e.v] = e_idx;
        edge_lookup[e.v * n + e.u] = e_idx;
    }

    // H0 reduction via Kruskal Union-Find: MST edges destroy H0 classes; non-MST edges create H1 cycles.
    let mut dsu = DisjointSet::new(n);
    let mut is_mst_edge = vec![false; m];
    let mut h0_bars = Vec::new();
    for (e_idx, e) in edges.iter().enumerate() {
        if dsu.union(e.u, e.v) {
            is_mst_edge[e_idx] = true;
            h0_bars.push((0.0, e.dist));
        }
    }

    // Enumerate 2-simplices (triangles) with diameter <= max_eps (iff all 3 boundary edges exist).
    let mut triangles = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let e_ij = edge_lookup[i * n + j];
            if e_ij == usize::MAX {
                continue;
            }
            for k in (j + 1)..n {
                let e_jk = edge_lookup[j * n + k];
                if e_jk == usize::MAX {
                    continue;
                }
                let e_ik = edge_lookup[i * n + k];
                if e_ik == usize::MAX {
                    continue;
                }
                let mut bnd = [e_ij, e_jk, e_ik];
                bnd.sort_unstable();
                let diam = edges[bnd[2]].dist;
                triangles.push(VrTriangle {
                    e_a: bnd[0],
                    e_b: bnd[1],
                    e_c: bnd[2],
                    diam,
                });
            }
        }
    }

    triangles.sort_by(|a, b| {
        a.diam
            .total_cmp(&b.diam)
            .then_with(|| a.e_c.cmp(&b.e_c))
            .then_with(|| a.e_b.cmp(&b.e_b))
            .then_with(|| a.e_a.cmp(&b.e_a))
    });

    // Exact Z_2 boundary matrix reduction of \partial_2
    let mut pivot_col: Vec<Option<[u64; 32]>> = vec![None; m];
    let mut paired_death: Vec<Option<f64>> = vec![None; m];

    for tri in &triangles {
        let mut col = [0u64; 32];
        col[tri.e_a / 64] ^= 1u64 << (tri.e_a % 64);
        col[tri.e_b / 64] ^= 1u64 << (tri.e_b % 64);
        col[tri.e_c / 64] ^= 1u64 << (tri.e_c % 64);

        while let Some(piv) = bitset_highest_bit(&col) {
            if let Some(ref prev) = pivot_col[piv] {
                for w in 0..32 {
                    col[w] ^= prev[w];
                }
            } else {
                pivot_col[piv] = Some(col);
                paired_death[piv] = Some(tri.diam);
                break;
            }
        }
    }

    let mut h1_bars = Vec::new();
    for e_idx in 0..m {
        if !is_mst_edge[e_idx] {
            let birth = edges[e_idx].dist;
            let death = paired_death[e_idx].unwrap_or(max_eps);
            if death > birth + 1e-12 {
                h1_bars.push((birth, death));
            }
        }
    }

    for (idx, &(b, d)) in h0_bars.iter().chain(h1_bars.iter()).enumerate() {
        if !b.is_finite() || !d.is_finite() {
            return Err(non_finite(idx, "vietoris_rips output bar"));
        }
    }
    Ok((h0_bars, h1_bars))
}

// ============================================================================
// 2. 1D Betti Curve from Persistence Intervals
// ============================================================================

/// Counts active persistence intervals `birth <= r < death` at each filtration radius `r` in `radii_grid`.
pub fn betti_curve_1d(intervals: &[(f64, f64)], radii_grid: &[f64]) -> AxiomResult<Vec<usize>> {
    if radii_grid.is_empty() {
        return Err(inv_arg("betti_curve_1d requires non-empty radii_grid"));
    }
    ensure_finite(radii_grid, "betti_curve_1d radii_grid")?;
    for (idx, &(b, d)) in intervals.iter().enumerate() {
        if !b.is_finite() || !d.is_finite() {
            return Err(non_finite(idx, "betti_curve_1d interval"));
        }
        if b < 0.0 || d < b {
            return Err(inv_arg(
                "betti_curve_1d requires 0.0 <= birth <= death for all intervals",
            ));
        }
    }

    let mut curve = Vec::with_capacity(radii_grid.len());
    for &r in radii_grid {
        let active = intervals.iter().filter(|&&(b, d)| b <= r && r < d).count();
        curve.push(active);
    }
    Ok(curve)
}

// ============================================================================
// 3. Singular Spectrum Analysis (SSA)
// ============================================================================

/// Singular Spectrum Analysis (`2 <= window_l < series.len()`): embeds `series` into a
/// `window_l x (N - window_l + 1)` trajectory matrix, decomposes via `svd_jacobi_f64`,
/// groups `keep_components`, and reconstructs via anti-diagonal Hankelization.
///
/// Returns `(reconstructed_series, singular_values)`.
pub fn singular_spectrum_analysis_ssa(
    series: &[f64],
    window_l: usize,
    keep_components: &[usize],
) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    let n = series.len();
    if n < 3 || window_l < 2 || window_l >= n || keep_components.is_empty() {
        return Err(inv_arg("singular_spectrum_analysis_ssa invalid parameters"));
    }
    ensure_finite(series, "ssa series")?;

    let k = n - window_l + 1;
    let rank_max = window_l.min(k);
    let mut seen = vec![false; rank_max];
    for &idx in keep_components {
        if idx >= rank_max {
            return Err(inv_arg(
                "singular_spectrum_analysis_ssa component index out of bounds",
            ));
        }
        if seen[idx] {
            return Err(inv_arg(
                "singular_spectrum_analysis_ssa duplicate component index",
            ));
        }
        seen[idx] = true;
    }

    let lk = checked_mat_len(window_l, k)?;
    let mut traj = vec![0.0_f64; lk];
    for i in 0..window_l {
        for j in 0..k {
            traj[i * k + j] = series[i + j];
        }
    }

    let svd = svd_jacobi_f64(window_l, k, &traj)?;
    let mut x_rec = vec![0.0_f64; lk];
    for &c in keep_components {
        let sigma = svd.s[c];
        for i in 0..window_l {
            let u_ic = svd.u[i * rank_max + c];
            for j in 0..k {
                let vt_cj = svd.vt[c * k + j];
                x_rec[i * k + j] += (u_ic * vt_cj) * sigma;
            }
        }
    }

    let mut anti_sum = vec![0.0_f64; n];
    let mut anti_cnt = vec![0usize; n];
    for i in 0..window_l {
        for j in 0..k {
            let t = i + j;
            anti_sum[t] += x_rec[i * k + j];
            anti_cnt[t] += 1;
        }
    }

    let mut reconstructed = Vec::with_capacity(n);
    for t in 0..n {
        reconstructed.push(anti_sum[t] / (anti_cnt[t] as f64));
    }

    ensure_finite(&reconstructed, "ssa reconstructed_series")?;
    ensure_finite(&svd.s, "ssa singular_values")?;
    Ok((reconstructed, svd.s))
}

// ============================================================================
// 4. Burg Maximum-Entropy AR(p) Lattice Spectral Estimation
// ============================================================================

/// Burg maximum-entropy autoregressive `AR(p)` lattice estimator
/// (`1 <= order_p < series.len() - 1`, `freqs_norm` in `[0.0, 0.5]` cycles/sample).
///
/// Returns `(ar_coeffs_a1_to_ap, noise_variance, psd_at_freqs)` for the all-pole filter
/// $A(z) = 1 + \sum_{m=1}^p a_m z^{-m}$.
pub fn burg_ar_psd_estimate(
    series: &[f64],
    order_p: usize,
    freqs_norm: &[f64],
) -> AxiomResult<(Vec<f64>, f64, Vec<f64>)> {
    let n = series.len();
    if n < 3 || order_p == 0 || order_p >= n - 1 || freqs_norm.is_empty() {
        return Err(inv_arg("burg_ar_psd_estimate invalid order or lengths"));
    }
    ensure_finite(series, "burg series")?;
    ensure_finite(freqs_norm, "burg freqs_norm")?;
    if freqs_norm.iter().any(|&f| !(0.0..=0.5).contains(&f)) {
        return Err(inv_arg(
            "burg_ar_psd_estimate requires freqs_norm in [0.0, 0.5]",
        ));
    }

    let scale = series.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Err(inv_arg("burg_ar_psd_estimate requires non-zero signal"));
    }

    let mut ef: Vec<f64> = series.iter().map(|&v| v / scale).collect();
    let mut eb = ef.clone();
    let mut e_var: f64 = ef.iter().map(|&v| v * v).sum::<f64>() / (n as f64);
    let mut a = vec![0.0_f64; order_p];

    for m in 1..=order_p {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for t in m..n {
            let f_t = ef[t];
            let b_tm1 = eb[t - 1];
            num += f_t * b_tm1;
            den += f_t * f_t + b_tm1 * b_tm1;
        }
        let k_m = if den <= 1e-30 {
            0.0
        } else {
            (-2.0 * num / den).clamp(-1.0 + 1e-12, 1.0 - 1e-12)
        };

        let prev_a = a.clone();
        a[m - 1] = k_m;
        for i in 0..(m - 1) {
            a[i] = prev_a[i] + k_m * prev_a[m - 2 - i];
        }

        for t in (m..n).rev() {
            let f_old = ef[t];
            let b_old = eb[t - 1];
            ef[t] = f_old + k_m * b_old;
            eb[t] = b_old + k_m * f_old;
        }

        e_var *= (1.0 - k_m * k_m).max(1e-24);
    }

    let noise_variance = (e_var * scale) * scale;
    if !noise_variance.is_finite() || noise_variance < 0.0 {
        return Err(non_finite(0, "burg_ar_psd_estimate noise_variance"));
    }

    let mut psd = Vec::with_capacity(freqs_norm.len());
    for (idx, &f) in freqs_norm.iter().enumerate() {
        let mut re = 1.0_f64;
        let mut im = 0.0_f64;
        for (k_idx, &ak) in a.iter().enumerate() {
            let angle = TAU * f * ((k_idx + 1) as f64);
            let (s, c) = angle.sin_cos();
            re += ak * c;
            im -= ak * s;
        }
        let mag_sq = (re * re + im * im).max(1e-30);
        let p_val = ((e_var / mag_sq) * scale) * scale;
        if !p_val.is_finite() {
            return Err(non_finite(idx, "burg_ar_psd_estimate psd overflow"));
        }
        psd.push(p_val);
    }

    ensure_finite(&a, "burg ar_coeffs")?;
    Ok((a, noise_variance, psd))
}

// ============================================================================
// 5. Exact SVD-Projected Dynamic Mode Decomposition (DMD)
// ============================================================================

fn eigen_2x2_real(a00: f64, a01: f64, a10: f64, a11: f64) -> [(f64, f64); 2] {
    let mean = 0.5 * (a00 + a11);
    let half_diff = 0.5 * (a00 - a11);
    let disc = half_diff * half_diff + a01 * a10;
    if disc >= 0.0 {
        let s = disc.sqrt();
        [(mean + s, 0.0), (mean - s, 0.0)]
    } else {
        let im = (-disc).sqrt();
        [(mean, im), (mean, -im)]
    }
}

/// Real Schur / Francis Double-Shift QR eigenvalue solver for general `r x r` real matrices.
fn general_real_eigenvalues(r: usize, a: &[f64]) -> AxiomResult<Vec<(f64, f64)>> {
    ensure_finite(a, "dmd A_tilde")?;
    if r == 1 {
        return Ok(vec![(a[0], 0.0)]);
    }
    if r == 2 {
        let ev = eigen_2x2_real(a[0], a[1], a[2], a[3]);
        return Ok(vec![ev[0], ev[1]]);
    }

    let scale = a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(vec![(0.0, 0.0); r]);
    }
    let mut h: Vec<f64> = a.iter().map(|&v| v / scale).collect();

    // 1. Householder reduction to Upper Hessenberg form
    for col in 0..(r - 2) {
        let len = r - col - 1;
        let mut v = vec![0.0_f64; len];
        for i in 0..len {
            v[i] = h[(col + 1 + i) * r + col];
        }
        let nv = norm2_f64(&v);
        if nv <= 0.0 {
            continue;
        }
        for vi in &mut v {
            *vi /= nv;
        }
        let sign = if v[0] >= 0.0 { 1.0 } else { -1.0 };
        v[0] += sign;
        let nv2 = norm2_f64(&v);
        if nv2 <= 0.0 {
            continue;
        }
        for vi in &mut v {
            *vi /= nv2;
        }

        for j in col..r {
            let mut dot = 0.0_f64;
            for i in 0..len {
                dot += v[i] * h[(col + 1 + i) * r + j];
            }
            for i in 0..len {
                h[(col + 1 + i) * r + j] -= 2.0 * v[i] * dot;
            }
        }
        for row in 0..r {
            let mut dot = 0.0_f64;
            for i in 0..len {
                dot += h[row * r + (col + 1 + i)] * v[i];
            }
            for i in 0..len {
                h[row * r + (col + 1 + i)] -= 2.0 * dot * v[i];
            }
        }
        for i in (col + 2)..r {
            h[i * r + col] = 0.0;
        }
    }

    // 2. Francis Implicit Double-Shift QR iterations
    let mut eigs = Vec::with_capacity(r);
    let mut m = r - 1;
    let mut stall = 0usize;
    let max_iters = 500 * r;
    let mut total_iters = 0usize;

    loop {
        if m == 0 {
            eigs.push((h[0] * scale, 0.0));
            break;
        }
        let tol_m = 1e-13 * (h[(m - 1) * r + (m - 1)].abs() + h[m * r + m].abs()).max(1e-14);
        if h[m * r + (m - 1)].abs() <= tol_m {
            eigs.push((h[m * r + m] * scale, 0.0));
            m -= 1;
            stall = 0;
            continue;
        }

        if m == 1 {
            let pair = eigen_2x2_real(h[0], h[1], h[r], h[r + 1]);
            eigs.push((pair[0].0 * scale, pair[0].1 * scale));
            eigs.push((pair[1].0 * scale, pair[1].1 * scale));
            break;
        }
        let tol_mm1 =
            1e-13 * (h[(m - 2) * r + (m - 2)].abs() + h[(m - 1) * r + (m - 1)].abs()).max(1e-14);
        if h[(m - 1) * r + (m - 2)].abs() <= tol_mm1 {
            let pair = eigen_2x2_real(
                h[(m - 1) * r + (m - 1)],
                h[(m - 1) * r + m],
                h[m * r + (m - 1)],
                h[m * r + m],
            );
            eigs.push((pair[0].0 * scale, pair[0].1 * scale));
            eigs.push((pair[1].0 * scale, pair[1].1 * scale));
            if m == 2 {
                eigs.push((h[0] * scale, 0.0));
                break;
            }
            m -= 2;
            stall = 0;
            continue;
        }

        total_iters += 1;
        if total_iters > max_iters {
            return Err(inv_arg(
                "dynamic_mode_decomposition_dmd QR eigenvalue iteration failed to converge",
            ));
        }

        let mut l = m - 1;
        while l > 0 {
            let tol_l = 1e-13 * (h[(l - 1) * r + (l - 1)].abs() + h[l * r + l].abs()).max(1e-14);
            if h[l * r + (l - 1)].abs() <= tol_l {
                h[l * r + (l - 1)] = 0.0;
                break;
            }
            l -= 1;
        }
        if m - l == 1 {
            let pair = eigen_2x2_real(
                h[l * r + l],
                h[l * r + m],
                h[m * r + l],
                h[m * r + m],
            );
            eigs.push((pair[0].0 * scale, pair[0].1 * scale));
            eigs.push((pair[1].0 * scale, pair[1].1 * scale));
            if l == 0 {
                break;
            }
            m = l - 1;
            stall = 0;
            continue;
        }

        stall += 1;
        let (s, t) = if stall.is_multiple_of(15) {
            let w = h[m * r + (m - 1)].abs() + h[(m - 1) * r + (m - 2)].abs() + 1e-3;
            (1.5 * w, 0.75 * w * w)
        } else {
            let a11 = h[(m - 1) * r + (m - 1)];
            let a12 = h[(m - 1) * r + m];
            let a21 = h[m * r + (m - 1)];
            let a22 = h[m * r + m];
            (a11 + a22, a11 * a22 - a12 * a21)
        };

        let h00 = h[l * r + l];
        let h01 = h[l * r + l + 1];
        let h10 = h[(l + 1) * r + l];
        let h11 = h[(l + 1) * r + l + 1];
        let h21 = h[(l + 2) * r + l + 1];

        let mut x = (h00 - s) * h00 + h01 * h10 + t;
        let mut y = h10 * (h00 + h11 - s);
        let mut z = h10 * h21;

        for k in l..=(m - 1) {
            let plen = (m + 1 - k).min(3);
            if k > l {
                x = h[k * r + (k - 1)];
                y = h[(k + 1) * r + (k - 1)];
                z = if plen == 3 {
                    h[(k + 2) * r + (k - 1)]
                } else {
                    0.0
                };
            }
            let raw_b = [x, y, z];
            let mut v = raw_b[..plen].to_vec();
            let nv = norm2_f64(&v);
            if nv > 0.0 {
                for vi in &mut v {
                    *vi /= nv;
                }
                let sign = if v[0] >= 0.0 { 1.0 } else { -1.0 };
                v[0] += sign;
                let nv2 = norm2_f64(&v);
                if nv2 > 0.0 {
                    for vi in &mut v {
                        *vi /= nv2;
                    }
                    let c_start = if k > l { k - 1 } else { l };
                    for j in c_start..r {
                        let mut dot = 0.0_f64;
                        for i in 0..plen {
                            dot += v[i] * h[(k + i) * r + j];
                        }
                        for i in 0..plen {
                            h[(k + i) * r + j] -= 2.0 * v[i] * dot;
                        }
                    }
                    let r_end = (k + plen + 1).min(m + 1);
                    for row in 0..r_end {
                        let mut dot = 0.0_f64;
                        for i in 0..plen {
                            dot += h[row * r + (k + i)] * v[i];
                        }
                        for i in 0..plen {
                            h[row * r + (k + i)] -= 2.0 * dot * v[i];
                        }
                    }
                    if k > l {
                        h[(k + 1) * r + (k - 1)] = 0.0;
                        if plen == 3 {
                            h[(k + 2) * r + (k - 1)] = 0.0;
                        }
                    }
                }
            }
        }
    }

    for (idx, &(re, im)) in eigs.iter().enumerate() {
        if !re.is_finite() || !im.is_finite() {
            return Err(non_finite(idx, "dmd eigenvalue"));
        }
    }
    eigs.sort_by(|a, b| {
        b.0.hypot(b.1)
            .total_cmp(&a.0.hypot(a.1))
            .then_with(|| b.0.total_cmp(&a.0))
            .then_with(|| b.1.total_cmp(&a.1))
    });
    Ok(eigs)
}

/// Exact SVD-projected Dynamic Mode Decomposition (`DMD`).
/// `snapshots_col_major` has length `n_space * n_snaps` where column `t` (`t * n_space .. (t+1) * n_space`) is `x_t`.
///
/// Returns `(eigenvalues_re_im, one_step_rmse)`.
pub fn dynamic_mode_decomposition_dmd(
    n_space: usize,
    n_snaps: usize,
    snapshots_col_major: &[f64],
    rank_r: usize,
) -> AxiomResult<(Vec<(f64, f64)>, f64)> {
    if n_space == 0
        || n_snaps < 3
        || rank_r == 0
        || rank_r > n_space.min(n_snaps - 1)
        || checked_mat_len(n_space, n_snaps)? != snapshots_col_major.len()
    {
        return Err(inv_arg("dynamic_mode_decomposition_dmd invalid dimensions"));
    }
    ensure_finite(snapshots_col_major, "dmd snapshots_col_major")?;

    let m_cols = n_snaps - 1;
    let snap_scale = snapshots_col_major
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    if snap_scale == 0.0 {
        return Err(inv_arg(
            "dynamic_mode_decomposition_dmd rank-deficient all-zero snapshots",
        ));
    }

    let nm = checked_mat_len(n_space, m_cols)?;
    let mut x_rm = vec![0.0_f64; nm];
    let mut xp_rm = vec![0.0_f64; nm];
    for t in 0..m_cols {
        for i in 0..n_space {
            x_rm[i * m_cols + t] = snapshots_col_major[t * n_space + i] / snap_scale;
            xp_rm[i * m_cols + t] = snapshots_col_major[(t + 1) * n_space + i] / snap_scale;
        }
    }

    let svd = svd_jacobi_f64(n_space, m_cols, &x_rm)?;
    let full_r = n_space.min(m_cols);
    if svd.s[0] <= 0.0 || svd.s[rank_r - 1] <= 1e-13 * svd.s[0] {
        return Err(inv_arg(
            "dynamic_mode_decomposition_dmd snapshot matrix is rank-deficient for rank_r",
        ));
    }

    // u_r: n_space x rank_r
    let mut u_r = vec![0.0_f64; n_space * rank_r];
    for i in 0..n_space {
        for k in 0..rank_r {
            u_r[i * rank_r + k] = svd.u[i * full_r + k];
        }
    }

    // ut_xp = U_r^T * X' (rank_r x m_cols)
    let mut ut_xp = vec![0.0_f64; rank_r * m_cols];
    for a in 0..rank_r {
        for t in 0..m_cols {
            let mut acc = 0.0_f64;
            for i in 0..n_space {
                acc += u_r[i * rank_r + a] * xp_rm[i * m_cols + t];
            }
            ut_xp[a * m_cols + t] = acc;
        }
    }

    // a_tilde = ut_xp * V_r * Sigma_r^{-1} (rank_r x rank_r)
    let mut a_tilde = vec![0.0_f64; rank_r * rank_r];
    for a in 0..rank_r {
        for b in 0..rank_r {
            let mut acc = 0.0_f64;
            for t in 0..m_cols {
                let v_tb = svd.vt[b * m_cols + t];
                acc += ut_xp[a * m_cols + t] * v_tb;
            }
            a_tilde[a * rank_r + b] = acc / svd.s[b];
        }
    }

    let mut eigs = general_real_eigenvalues(rank_r, &a_tilde)?;
    eigs.sort_by(|a, b| {
        b.0.hypot(b.1)
            .total_cmp(&a.0.hypot(a.1))
            .then_with(|| b.0.total_cmp(&a.0))
            .then_with(|| b.1.total_cmp(&a.1))
    });

    // 1-step reconstruction on X' via U_r * A_tilde * U_r^T * X
    let mut ut_x = vec![0.0_f64; rank_r * m_cols];
    for a in 0..rank_r {
        for t in 0..m_cols {
            let mut acc = 0.0_f64;
            for i in 0..n_space {
                acc += u_r[i * rank_r + a] * x_rm[i * m_cols + t];
            }
            ut_x[a * m_cols + t] = acc;
        }
    }
    let mut w_proj = vec![0.0_f64; rank_r * m_cols];
    for a in 0..rank_r {
        for t in 0..m_cols {
            let mut acc = 0.0_f64;
            for b in 0..rank_r {
                acc += a_tilde[a * rank_r + b] * ut_x[b * m_cols + t];
            }
            w_proj[a * m_cols + t] = acc;
        }
    }

    let mut diff = Vec::with_capacity(nm);
    for i in 0..n_space {
        for t in 0..m_cols {
            let mut pred = 0.0_f64;
            for a in 0..rank_r {
                pred += u_r[i * rank_r + a] * w_proj[a * m_cols + t];
            }
            diff.push(pred - xp_rm[i * m_cols + t]);
        }
    }
    let one_step_rmse = snap_scale * (norm2_f64(&diff) / (nm as f64).sqrt());
    if !one_step_rmse.is_finite() {
        return Err(non_finite(0, "dmd one_step_rmse overflow"));
    }

    Ok((eigs, one_step_rmse))
}

// ============================================================================
// 6. Sparse Identification of Nonlinear Dynamics (SINDy via STLSQ)
// ============================================================================

fn build_sindy_monomial_row(x: &[f64], poly_degree: usize, out: &mut Vec<f64>) {
    out.clear();
    let d = x.len();
    out.push(1.0);
    // Degree 1
    out.extend_from_slice(x);
    if poly_degree >= 2 {
        for i in 0..d {
            for j in i..d {
                out.push(x[i] * x[j]);
            }
        }
    }
    if poly_degree >= 3 {
        for i in 0..d {
            for j in i..d {
                for k in j..d {
                    out.push((x[i] * x[j]) * x[k]);
                }
            }
        }
    }
}

fn solve_ridge_subproblem(
    n_samples: usize,
    n_cols: usize,
    theta_sub: &[f64],
    y: &[f64],
    ridge: f64,
) -> AxiomResult<Vec<f64>> {
    if ridge == 0.0 {
        if n_samples < n_cols {
            return Err(inv_arg(
                "sindy_discover_ode requires n_samples >= active library size when ridge == 0",
            ));
        }
        return qr_least_squares_f64(n_samples, n_cols, theta_sub, y);
    }

    let mut gram = vec![0.0_f64; n_cols * n_cols];
    let mut rhs = vec![0.0_f64; n_cols];
    for t in 0..n_samples {
        let row = &theta_sub[t * n_cols..(t + 1) * n_cols];
        let yt = y[t];
        for i in 0..n_cols {
            rhs[i] += row[i] * yt;
            for j in i..n_cols {
                gram[i * n_cols + j] += row[i] * row[j];
            }
        }
    }
    let mut max_diag = 0.0_f64;
    for i in 0..n_cols {
        max_diag = max_diag.max(gram[i * n_cols + i]);
    }
    let eff_ridge = ridge.max(1e-13 * max_diag).max(1e-15);
    for i in 0..n_cols {
        gram[i * n_cols + i] += eff_ridge;
        for j in (i + 1)..n_cols {
            gram[j * n_cols + i] = gram[i * n_cols + j];
        }
    }
    ensure_finite(&gram, "sindy gram")?;
    ensure_finite(&rhs, "sindy rhs")?;
    cholesky_solve_f64(n_cols, &gram, &rhs)
}

/// Brunton-Proctor-Kutz SINDy via 10 rounds of Sequential Thresholded Least-Squares (`STLSQ`)
/// (`1 <= d_state <= 4`, `1 <= poly_degree <= 3`, `threshold_lambda >= 0`, `ridge >= 0`).
///
/// Builds `[1, x_0..x_{d-1}, quadratic.., cubic..]` in graded lexicographic order and returns
/// `d_state` sparse coefficient vectors.
pub fn sindy_discover_ode(
    n_samples: usize,
    d_state: usize,
    states: &[f64],
    dstates_dt: &[f64],
    poly_degree: usize,
    threshold_lambda: f64,
    ridge: f64,
) -> AxiomResult<Vec<Vec<f64>>> {
    if n_samples < 2
        || !(1..=4).contains(&d_state)
        || !(1..=3).contains(&poly_degree)
        || !threshold_lambda.is_finite()
        || threshold_lambda < 0.0
        || !ridge.is_finite()
        || ridge < 0.0
    {
        return Err(inv_arg("sindy_discover_ode invalid hyperparameters"));
    }
    let nd = checked_mat_len(n_samples, d_state)?;
    if states.len() != nd || dstates_dt.len() != nd {
        return Err(inv_arg("sindy_discover_ode states/dstates_dt length mismatch"));
    }
    ensure_finite(states, "sindy states")?;
    ensure_finite(dstates_dt, "sindy dstates_dt")?;

    let mut row_buf = Vec::new();
    build_sindy_monomial_row(&states[0..d_state], poly_degree, &mut row_buf);
    let n_terms = row_buf.len();
    if ridge == 0.0 && n_samples < n_terms {
        return Err(inv_arg(
            "sindy_discover_ode requires n_samples >= monomial library size when ridge == 0",
        ));
    }

    let nt = checked_mat_len(n_samples, n_terms)?;
    let mut theta = Vec::with_capacity(nt);
    for t in 0..n_samples {
        build_sindy_monomial_row(&states[t * d_state..(t + 1) * d_state], poly_degree, &mut row_buf);
        theta.extend_from_slice(&row_buf);
    }
    ensure_finite(&theta, "sindy polynomial library overflow")?;

    let mut discovered = Vec::with_capacity(d_state);
    for s in 0..d_state {
        let y_s: Vec<f64> = (0..n_samples).map(|t| dstates_dt[t * d_state + s]).collect();
        let mut xi = solve_ridge_subproblem(n_samples, n_terms, &theta, &y_s, ridge)?;

        for _round in 0..10 {
            let mut active_cols = Vec::new();
            for (j, val) in xi.iter_mut().enumerate() {
                if val.abs() < threshold_lambda {
                    *val = 0.0;
                } else {
                    active_cols.push(j);
                }
            }
            if active_cols.is_empty() {
                break;
            }
            let k_act = active_cols.len();
            let mut theta_act = Vec::with_capacity(n_samples * k_act);
            for t in 0..n_samples {
                let full_row = &theta[t * n_terms..(t + 1) * n_terms];
                for &col in &active_cols {
                    theta_act.push(full_row[col]);
                }
            }
            let xi_act = solve_ridge_subproblem(n_samples, k_act, &theta_act, &y_s, ridge)?;
            xi.fill(0.0);
            for (&col, &val) in active_cols.iter().zip(xi_act.iter()) {
                xi[col] = val;
            }
        }
        ensure_finite(&xi, "sindy sparse coefficients")?;
        discovered.push(xi);
    }

    Ok(discovered)
}

// ============================================================================
// 7. Mean-Field Variational Bayes (CAVI) Linear Regression
// ============================================================================

/// Coordinate Ascent Variational Inference (`CAVI`) Mean-Field Bayesian Linear Regression
/// (`n >= d >= 1`, `max_iters >= 1`) with ARD Gamma weight precisions $q(\alpha_j)$
/// and Gamma noise precision $q(\beta)$.
///
/// Returns `(posterior_mean_w, posterior_diag_var_w, expected_beta_noise_prec, final_elbo)`.
pub fn variational_bayes_linear_regression(
    n: usize,
    d: usize,
    x: &[f64],
    y: &[f64],
    max_iters: usize,
) -> AxiomResult<(Vec<f64>, Vec<f64>, f64, f64)> {
    if d == 0 || n < d || max_iters == 0 || checked_mat_len(n, d)? != x.len() || y.len() != n {
        return Err(inv_arg(
            "variational_bayes_linear_regression invalid dimensions",
        ));
    }
    ensure_finite(x, "vb_linreg x")?;
    ensure_finite(y, "vb_linreg y")?;

    let dd = checked_mat_len(d, d)?;
    let mut xtx = vec![0.0_f64; dd];
    let mut xty = vec![0.0_f64; d];
    for i in 0..n {
        let row = &x[i * d..(i + 1) * d];
        let yi = y[i];
        for j in 0..d {
            xty[j] += row[j] * yi;
            for k in j..d {
                xtx[j * d + k] += row[j] * row[k];
            }
        }
    }
    for j in 0..d {
        for k in (j + 1)..d {
            xtx[k * d + j] = xtx[j * d + k];
        }
    }
    ensure_finite(&xtx, "vb_linreg X^T X")?;
    ensure_finite(&xty, "vb_linreg X^T y")?;

    let a0 = 1e-6_f64;
    let b0 = 1e-6_f64;
    let c0 = 1e-6_f64;
    let d0 = 1e-6_f64;

    let inv_n = 1.0 / (n as f64);
    let y_mean: f64 = y.iter().map(|&v| v * inv_n).sum();
    let y_centered: Vec<f64> = y.iter().map(|&v| v - y_mean).collect();
    ensure_finite(&y_centered, "vb_linreg centered y")?;
    let y_var = (norm2_f64(&y_centered) / (n as f64).sqrt()).powi(2);

    let mut alpha_bar = vec![1.0_f64; d];
    let mut beta_bar = if y_var.is_finite() && y_var > 1e-12 {
        (1.0 / y_var).clamp(1e-6, 1e6)
    } else {
        1.0
    };

    let a_n = a0 + 0.5;
    let c_n = c0 + 0.5 * (n as f64);

    let mut m_n = vec![0.0_f64; d];
    let mut s_diag = vec![1.0_f64; d];
    let mut b_n = vec![b0 + 0.5; d];
    let mut d_n = d0 + 0.5;
    let mut log_det_sn = 0.0_f64;

    let mut max_xtx_diag = 0.0_f64;
    for j in 0..d {
        max_xtx_diag = max_xtx_diag.max(xtx[j * d + j]);
    }

    for _iter in 0..max_iters {
        // 1. Update q(w) = N(m_N, S_N) where P = S_N^{-1} = diag(alpha_bar) + beta_bar * X^T X
        let mut p_mat = vec![0.0_f64; dd];
        let floor = (1e-13 * beta_bar * max_xtx_diag).max(1e-15);
        for j in 0..d {
            for k in 0..d {
                p_mat[j * d + k] = beta_bar * xtx[j * d + k];
            }
            p_mat[j * d + j] += alpha_bar[j].max(floor);
        }
        ensure_finite(&p_mat, "vb_linreg posterior precision")?;
        let l_fac = cholesky_decompose_f64(d, &p_mat)?;

        let rhs: Vec<f64> = xty.iter().map(|&v| beta_bar * v).collect();
        ensure_finite(&rhs, "vb_linreg rhs")?;
        m_n = cholesky_solve_with_factor(d, &l_fac, &rhs)?;

        log_det_sn = 0.0;
        let mut tr_xtx_sn = 0.0_f64;
        let mut e_vec = vec![0.0_f64; d];
        for j in 0..d {
            log_det_sn -= 2.0 * l_fac[j * d + j].ln();
            e_vec.fill(0.0);
            e_vec[j] = 1.0;
            let col_j = cholesky_solve_with_factor(d, &l_fac, &e_vec)?;
            s_diag[j] = col_j[j].max(1e-30);
            for k in 0..d {
                tr_xtx_sn += xtx[k * d + j] * col_j[k];
            }
        }

        // 2. Update q(alpha_j) = Gamma(a_N, b_{N, j})
        for j in 0..d {
            b_n[j] = b0 + 0.5 * (m_n[j] * m_n[j] + s_diag[j]);
            if !b_n[j].is_finite() || b_n[j] <= 0.0 {
                return Err(non_finite(j, "vb_linreg alpha rate overflow"));
            }
            alpha_bar[j] = (a_n / b_n[j]).clamp(1e-30, 1e30);
        }

        // 3. Update q(beta) = Gamma(c_N, d_N)
        let mut res = Vec::with_capacity(n);
        for i in 0..n {
            let pred = dot_f64(&x[i * d..(i + 1) * d], &m_n);
            res.push(y[i] - pred);
        }
        ensure_finite(&res, "vb_linreg residual")?;
        let rss = norm2_f64(&res).powi(2);
        d_n = d0 + 0.5 * (rss + tr_xtx_sn.max(0.0));
        if !d_n.is_finite() || d_n <= 0.0 {
            return Err(non_finite(0, "vb_linreg beta rate overflow"));
        }
        beta_bar = (c_n / d_n).clamp(1e-30, 1e30);
    }

    // Exact stationary ELBO after full q(w) -> (q(alpha), q(beta)) sweep
    let mut elbo = -0.5 * (n as f64) * TAU.ln() + 0.5 * log_det_sn + 0.5 * (d as f64);
    let alpha_const = a0 * b0.ln() - lgamma_pos(a0) + lgamma_pos(a_n);
    for &bn_j in &b_n {
        elbo += alpha_const - a_n * bn_j.ln();
    }
    elbo += c0 * d0.ln() - lgamma_pos(c0) + lgamma_pos(c_n) - c_n * d_n.ln();

    ensure_finite(&m_n, "vb_linreg posterior_mean_w")?;
    ensure_finite(&s_diag, "vb_linreg posterior_diag_var_w")?;
    if !beta_bar.is_finite() || !elbo.is_finite() {
        return Err(non_finite(0, "vb_linreg scalar output"));
    }
    Ok((m_n, s_diag, beta_bar, elbo))
}

// ============================================================================
// 8. Laplace Approximation Log-Evidence & BIC for L2 Logistic Regression
// ============================================================================

/// L2-regularized Logistic Regression MAP (`prior_prec > 0`) via Newton-Raphson IRLS,
/// Laplace marginal log-evidence $\log p(y \mid X) \approx \log p(y, w_{\text{MAP}}) + \frac{d}{2}\log(2\pi) - \frac{1}{2}\log\det H_{\text{MAP}}$,
/// and Schwarz `BIC`, returning `(w_map, log_evidence_laplace, bic)`.
pub fn laplace_logistic_evidence_bic(
    n: usize,
    d: usize,
    x: &[f64],
    y01: &[f64],
    prior_prec: f64,
) -> AxiomResult<(Vec<f64>, f64, f64)> {
    if n == 0
        || d == 0
        || checked_mat_len(n, d)? != x.len()
        || y01.len() != n
        || !prior_prec.is_finite()
        || prior_prec <= 0.0
    {
        return Err(inv_arg("laplace_logistic_evidence_bic invalid inputs"));
    }
    let (w_map, _mean_nll) =
        crate::probabilistic_causal::logistic_regression_newton(n, d, x, y01, prior_prec, 60)?;

    let dd = checked_mat_len(d, d)?;
    let mut hess = vec![0.0_f64; dd];
    let mut nll_sum = 0.0_f64;

    for i in 0..n {
        let row = &x[i * d..(i + 1) * d];
        let z = dot_f64(row, &w_map);
        if !z.is_finite() {
            return Err(non_finite(i, "laplace_logistic logit overflow"));
        }
        nll_sum += stable_softplus(z) - y01[i] * z;
        let p = stable_sigmoid(z);
        let wi = p * (1.0 - p);
        for j in 0..d {
            let wxj = wi * row[j];
            for k in j..d {
                hess[j * d + k] += wxj * row[k];
            }
        }
    }

    let mut max_diag = 0.0_f64;
    for j in 0..d {
        max_diag = max_diag.max(hess[j * d + j]);
    }
    let eff_prior = prior_prec.max(1e-13 * max_diag);
    for j in 0..d {
        hess[j * d + j] += eff_prior;
        for k in (j + 1)..d {
            hess[k * d + j] = hess[j * d + k];
        }
    }
    ensure_finite(&hess, "laplace_logistic Hessian")?;

    let l_hess = cholesky_decompose_f64(d, &hess)?;
    let mut log_det_h = 0.0_f64;
    for j in 0..d {
        log_det_h += 2.0 * l_hess[j * d + j].ln();
    }

    let w_norm = norm2_f64(&w_map);
    let log_prior =
        -0.5 * (d as f64) * TAU.ln() + 0.5 * (d as f64) * prior_prec.ln() - 0.5 * prior_prec * w_norm * w_norm;
    let log_joint = -nll_sum + log_prior;
    let log_evidence = log_joint + 0.5 * (d as f64) * TAU.ln() - 0.5 * log_det_h;
    let bic = 2.0 * nll_sum + (d as f64) * (n as f64).ln();

    if !log_evidence.is_finite() || !bic.is_finite() {
        return Err(non_finite(0, "laplace_logistic evidence/bic overflow"));
    }
    Ok((w_map, log_evidence, bic))
}

// ============================================================================
// 9. Exact Sum-Product Belief Propagation on a Binary Chain MRF
// ============================================================================

/// Exact forward-backward Sum-Product Belief Propagation on a binary chain Markov Random Field
/// (`unary_potentials.len() >= 2`, `pairwise_potentials.len() == n - 1`, positive finite potentials).
///
/// Each `pairwise_potentials[e]` is row-major `[\psi(0,0), \psi(0,1), \psi(1,0), \psi(1,1)]`.
/// Returns normalized node marginals `[P(X_i = 0), P(X_i = 1)]`.
pub fn belief_propagation_tree_chain(
    unary_potentials: &[[f64; 2]],
    pairwise_potentials: &[[f64; 4]],
) -> AxiomResult<Vec<[f64; 2]>> {
    let n = unary_potentials.len();
    if n < 2 || pairwise_potentials.len() != n - 1 {
        return Err(inv_arg("belief_propagation_tree_chain invalid chain length"));
    }

    let mut phi = Vec::with_capacity(n);
    for (i, u) in unary_potentials.iter().enumerate() {
        if !u[0].is_finite() || !u[1].is_finite() {
            return Err(non_finite(i, "belief_propagation unary potential"));
        }
        if u[0] <= 0.0 || u[1] <= 0.0 {
            return Err(inv_arg(
                "belief_propagation_tree_chain requires strictly positive potentials",
            ));
        }
        let m = u[0].max(u[1]);
        phi.push([u[0] / m, u[1] / m]);
    }

    let mut psi = Vec::with_capacity(n - 1);
    for (e, p) in pairwise_potentials.iter().enumerate() {
        for &val in p {
            if !val.is_finite() {
                return Err(non_finite(e, "belief_propagation pairwise potential"));
            }
            if val <= 0.0 {
                return Err(inv_arg(
                    "belief_propagation_tree_chain requires strictly positive potentials",
                ));
            }
        }
        let m = p[0].max(p[1]).max(p[2]).max(p[3]);
        psi.push([p[0] / m, p[1] / m, p[2] / m, p[3] / m]);
    }

    let mut fwd = vec![[0.5_f64, 0.5_f64]; n];
    for i in 0..(n - 1) {
        let mut raw = [0.0_f64; 2];
        for (x_next, r_next) in raw.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for x_cur in 0..2 {
                sum += phi[i][x_cur] * fwd[i][x_cur] * psi[i][x_cur * 2 + x_next];
            }
            *r_next = sum;
        }
        let z = raw[0] + raw[1];
        if !z.is_finite() || z <= 0.0 {
            return Err(non_finite(i, "belief_propagation forward message"));
        }
        fwd[i + 1] = [raw[0] / z, raw[1] / z];
    }

    let mut bwd = vec![[0.5_f64, 0.5_f64]; n];
    for i in (0..(n - 1)).rev() {
        let mut raw = [0.0_f64; 2];
        for (x_cur, r_cur) in raw.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for x_next in 0..2 {
                sum += phi[i + 1][x_next] * bwd[i + 1][x_next] * psi[i][x_cur * 2 + x_next];
            }
            *r_cur = sum;
        }
        let z = raw[0] + raw[1];
        if !z.is_finite() || z <= 0.0 {
            return Err(non_finite(i, "belief_propagation backward message"));
        }
        bwd[i] = [raw[0] / z, raw[1] / z];
    }

    let mut marginals = Vec::with_capacity(n);
    for i in 0..n {
        let b0 = phi[i][0] * fwd[i][0] * bwd[i][0];
        let b1 = phi[i][1] * fwd[i][1] * bwd[i][1];
        let z = b0 + b1;
        if !z.is_finite() || z <= 0.0 {
            return Err(non_finite(i, "belief_propagation marginal normalization"));
        }
        let p0 = b0 / z;
        let p1 = b1 / z;
        if !p0.is_finite() || !p1.is_finite() {
            return Err(non_finite(i, "belief_propagation output marginal"));
        }
        marginals.push([p0, p1]);
    }

    Ok(marginals)
}

// ============================================================================
// 10. Chow-Liu Optimal First-Order Dependence Tree
// ============================================================================

/// Learns the optimal first-order Markov tree (`Chow & Liu 1968`) maximizing total pairwise
/// Mutual Information via Laplace-smoothed joint distributions and Kruskal Maximum Spanning Tree
/// (`n_samples >= 4`, `n_vars >= 2`, `binary_table` values in `{0, 1}`).
///
/// Returns `(mst_edges_u_v_mi, total_mi)`.
#[allow(clippy::type_complexity)]
pub fn chow_liu_tree_structure(
    n_samples: usize,
    n_vars: usize,
    binary_table: &[u8],
) -> AxiomResult<(Vec<(usize, usize, f64)>, f64)> {
    if n_samples < 4
        || n_vars < 2
        || checked_mat_len(n_samples, n_vars)? != binary_table.len()
    {
        return Err(inv_arg("chow_liu_tree_structure invalid dimensions"));
    }
    if binary_table.iter().any(|&b| b > 1) {
        return Err(inv_arg(
            "chow_liu_tree_structure requires binary_table values in {0, 1}",
        ));
    }

    let denom = (n_samples as f64) + 4.0;
    let mut neg_edges = Vec::with_capacity(n_vars * (n_vars - 1) / 2);

    for i in 0..n_vars {
        for j in (i + 1)..n_vars {
            let mut counts = [[0usize; 2]; 2];
            for s in 0..n_samples {
                let xi = binary_table[s * n_vars + i] as usize;
                let xj = binary_table[s * n_vars + j] as usize;
                counts[xi][xj] += 1;
            }
            let p00 = (counts[0][0] as f64 + 1.0) / denom;
            let p01 = (counts[0][1] as f64 + 1.0) / denom;
            let p10 = (counts[1][0] as f64 + 1.0) / denom;
            let p11 = (counts[1][1] as f64 + 1.0) / denom;
            let pi = [p00 + p01, p10 + p11];
            let pj = [p00 + p10, p01 + p11];
            let p_joint = [[p00, p01], [p10, p11]];

            let mut mi = 0.0_f64;
            for a in 0..2 {
                for b in 0..2 {
                    let pab = p_joint[a][b];
                    mi += pab * (pab / (pi[a] * pj[b])).ln();
                }
            }
            let mi_clean = mi.max(0.0);
            if !mi_clean.is_finite() {
                return Err(non_finite(i, "chow_liu mutual information"));
            }
            neg_edges.push((i, j, -mi_clean));
        }
    }

    let mst = kruskal_mst(n_vars, &neg_edges)?;
    let mut edges = Vec::with_capacity(mst.edges.len());
    let mut total_mi = 0.0_f64;
    for (u, v, nw) in mst.edges {
        let mi = (-nw).max(0.0);
        total_mi += mi;
        edges.push((u, v, mi));
    }
    if !total_mi.is_finite() {
        return Err(non_finite(0, "chow_liu total_mi overflow"));
    }
    Ok((edges, total_mi))
}

// ============================================================================
// 11. Page Two-Sided CUSUM & Adams-MacKay Bayesian Online Changepoint Detection
// ============================================================================

fn student_t_log_pdf(x: f64, nu: f64, loc: f64, scale_sq: f64) -> f64 {
    let half_nu = 0.5 * nu;
    let half_nup1 = 0.5 * (nu + 1.0);
    let z2 = (x - loc) * (x - loc) / (nu * scale_sq);
    lgamma_pos(half_nup1)
        - lgamma_pos(half_nu)
        - 0.5 * (nu * PI * scale_sq).ln()
        - half_nup1 * z2.ln_1p()
}

/// Two-sided standardized Page `CUSUM` alarm detector (`cusum_thresh > 0`) paired with
/// Adams & MacKay (2007) Bayesian Online Changepoint Detection (`BOCPD`, `hazard_lambda > 1.0`)
/// under a conjugate Normal-Inverse-Gamma / Student-$t$ predictive model.
///
/// Returns `(cusum_alarm_indices, bocpd_recent_cp_prob_per_step)` where
/// `bocpd_recent_cp_prob_per_step[t] = P(r_t <= 2 | x_{1:t})`.
pub fn cusum_and_bocpd_changepoint(
    series: &[f64],
    hazard_lambda: f64,
    cusum_thresh: f64,
) -> AxiomResult<(Vec<usize>, Vec<f64>)> {
    let n = series.len();
    if n < 4
        || !hazard_lambda.is_finite()
        || hazard_lambda <= 1.0
        || !cusum_thresh.is_finite()
        || cusum_thresh <= 0.0
    {
        return Err(inv_arg("cusum_and_bocpd_changepoint invalid parameters"));
    }
    ensure_finite(series, "changepoint series")?;

    let scale = series.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        // Completely constant zero signal: no CUSUM alarms, steady BOCPD run-length growth.
        let h = 1.0 / hazard_lambda;
        let mut probs = Vec::with_capacity(n);
        let mut r_dist = vec![1.0_f64];
        probs.push(1.0);
        for _t in 1..n {
            let mut next = vec![0.0_f64; r_dist.len() + 1];
            next[0] = h;
            for (r, &pr) in r_dist.iter().enumerate() {
                next[r + 1] = (1.0 - h) * pr;
            }
            let recent: f64 = next.iter().take(3).sum();
            probs.push(recent.clamp(0.0, 1.0));
            r_dist = next;
        }
        return Ok((Vec::new(), probs));
    }

    let xs: Vec<f64> = series.iter().map(|&v| v / scale).collect();
    let inv_n = 1.0 / (n as f64);
    let global_mean: f64 = xs.iter().map(|&v| v * inv_n).sum();
    let global_var: f64 = xs
        .iter()
        .map(|&v| (v - global_mean) * (v - global_mean))
        .sum::<f64>()
        * inv_n;

    // Robust within-regime noise std from median first difference |x_t - x_{t-1}| / (Phi^{-1}(0.75) * sqrt(2))
    let mut abs_diffs: Vec<f64> = xs.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
    abs_diffs.sort_by(|a, b| a.total_cmp(b));
    let med_diff = abs_diffs[abs_diffs.len() / 2];
    let sigma_robust = med_diff / 0.953_872_552_409_793_1;
    let global_std = global_var.sqrt();
    let sigma_hat = if sigma_robust > 1e-12 {
        sigma_robust
    } else if global_std > 1e-12 {
        0.1 * global_std
    } else {
        0.0
    };

    // 1. Two-sided standardized Page CUSUM with post-alarm regime baseline reset
    let mut cusum_alarms = Vec::new();
    if sigma_hat > 0.0 {
        let slack_k = 0.5_f64;
        let mut s_pos = 0.0_f64;
        let mut s_neg = 0.0_f64;
        let mut seg_sum = xs[0];
        let mut seg_cnt = 1usize;

        for (t, &xt) in xs.iter().enumerate().skip(1) {
            let mu_ref = seg_sum / (seg_cnt as f64);
            let z = (xt - mu_ref) / sigma_hat;
            s_pos = (s_pos + z - slack_k).max(0.0);
            s_neg = (s_neg - z - slack_k).max(0.0);

            if s_pos > cusum_thresh || s_neg > cusum_thresh {
                cusum_alarms.push(t);
                s_pos = 0.0;
                s_neg = 0.0;
                seg_sum = xt;
                seg_cnt = 1;
            } else {
                seg_sum += xt;
                seg_cnt += 1;
            }
        }
    }

    // 2. Adams-MacKay BOCPD with Normal-Inverse-Gamma / Student-t predictive distribution
    let h = 1.0 / hazard_lambda;
    let ln_h = h.ln();
    let ln_1mh = (1.0 - h).ln();

    let mu0 = global_mean;
    let kappa0 = 0.1_f64;
    let alpha0 = 1.0_f64;
    let beta0 = (sigma_hat * sigma_hat).max(0.05 * global_var).max(1e-8);

    // Initialize at t = 0: r_0 = 0 with P(r_0 = 0) = 1.0, then update NIG posterior with xs[0]
    let mut log_r = vec![0.0_f64];
    let mut mus = vec![(kappa0 * mu0 + xs[0]) / (kappa0 + 1.0)];
    let mut kappas = vec![kappa0 + 1.0];
    let mut alphas = vec![alpha0 + 0.5];
    let mut betas = vec![beta0 + 0.5 * kappa0 * (xs[0] - mu0) * (xs[0] - mu0) / (kappa0 + 1.0)];

    let mut bocpd_probs = Vec::with_capacity(n);
    bocpd_probs.push(1.0);

    for &xt in xs.iter().skip(1) {
        let prev_len = log_r.len();
        let mut next_log_r = vec![f64::NEG_INFINITY; prev_len + 1];

        // Fresh segment hypothesis r_t = 0 (changepoint between t-1 and t)
        let s2_0 = beta0 * (kappa0 + 1.0) / (alpha0 * kappa0);
        let lp0 = student_t_log_pdf(xt, 2.0 * alpha0, mu0, s2_0);
        next_log_r[0] = ln_h + lp0;

        // Continuing segment hypotheses r_t = r + 1
        for r in 0..prev_len {
            let s2_r = betas[r] * (kappas[r] + 1.0) / (alphas[r] * kappas[r]);
            let lpr = student_t_log_pdf(xt, 2.0 * alphas[r], mus[r], s2_r);
            next_log_r[r + 1] = log_r[r] + ln_1mh + lpr;
        }

        let max_lr = next_log_r
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = next_log_r.iter().map(|&v| (v - max_lr).exp()).sum();
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            return Err(non_finite(0, "bocpd log-likelihood normalization"));
        }
        let log_z = max_lr + sum_exp.ln();
        for v in &mut next_log_r {
            *v -= log_z;
        }

        let recent_prob: f64 = next_log_r
            .iter()
            .take(3)
            .map(|&lr| lr.exp())
            .sum::<f64>()
            .clamp(0.0, 1.0);
        bocpd_probs.push(recent_prob);

        // NIG conjugate posterior updates for r_t = 0..=prev_len given xt
        let mut next_mus = Vec::with_capacity(prev_len + 1);
        let mut next_kappas = Vec::with_capacity(prev_len + 1);
        let mut next_alphas = Vec::with_capacity(prev_len + 1);
        let mut next_betas = Vec::with_capacity(prev_len + 1);

        next_kappas.push(kappa0 + 1.0);
        next_mus.push((kappa0 * mu0 + xt) / (kappa0 + 1.0));
        next_alphas.push(alpha0 + 0.5);
        next_betas.push(beta0 + 0.5 * kappa0 * (xt - mu0) * (xt - mu0) / (kappa0 + 1.0));

        for r in 0..prev_len {
            let kp = kappas[r] + 1.0;
            let diff = xt - mus[r];
            next_kappas.push(kp);
            next_mus.push((kappas[r] * mus[r] + xt) / kp);
            next_alphas.push(alphas[r] + 0.5);
            next_betas.push(betas[r] + 0.5 * kappas[r] * diff * diff / kp);
        }

        log_r = next_log_r;
        mus = next_mus;
        kappas = next_kappas;
        alphas = next_alphas;
        betas = next_betas;
    }

    ensure_finite(&bocpd_probs, "bocpd probabilities")?;
    Ok((cusum_alarms, bocpd_probs))
}

// ============================================================================
// 12. Additive Holt-Winters Triple Exponential Smoothing
// ============================================================================

/// Additive Holt-Winters Triple Exponential Smoothing
/// (`season_len >= 2`, `series.len() >= 2 * season_len`, `alpha, beta, gamma in (0, 1)`, `horizon >= 1`).
pub fn holt_winters_additive_forecast(
    series: &[f64],
    season_len: usize,
    alpha: f64,
    beta: f64,
    gamma: f64,
    horizon: usize,
) -> AxiomResult<Vec<f64>> {
    let m = season_len;
    let two_m = m
        .checked_mul(2)
        .ok_or_else(|| inv_arg("holt_winters season_len overflow"))?;
    if m < 2
        || horizon == 0
        || series.len() < two_m
        || !alpha.is_finite()
        || !beta.is_finite()
        || !gamma.is_finite()
        || alpha <= 0.0
        || alpha >= 1.0
        || beta <= 0.0
        || beta >= 1.0
        || gamma <= 0.0
        || gamma >= 1.0
    {
        return Err(inv_arg("holt_winters_additive_forecast invalid inputs"));
    }
    ensure_finite(series, "holt_winters series")?;

    let inv_m = 1.0 / (m as f64);
    let mean1: f64 = series[0..m].iter().map(|&v| v * inv_m).sum();
    let mean2: f64 = series[m..two_m].iter().map(|&v| v * inv_m).sum();
    let mut trend = (mean2 - mean1) * inv_m;
    let center = 0.5 * ((m - 1) as f64);

    let mut season = vec![0.0_f64; m];
    for j in 0..m {
        let local_level = mean1 + trend * ((j as f64) - center);
        season[j] = series[j] - local_level;
    }
    let mut level = mean1 + trend * center;

    for (t, &yt) in series.iter().enumerate().skip(m) {
        let s_idx = t % m;
        let prev_s = season[s_idx];
        let next_level = alpha * (yt - prev_s) + (1.0 - alpha) * (level + trend);
        let next_trend = beta * (next_level - level) + (1.0 - beta) * trend;
        let next_season = gamma * (yt - next_level) + (1.0 - gamma) * prev_s;
        level = next_level;
        trend = next_trend;
        season[s_idx] = next_season;
    }

    let last_mod = (series.len() - 1) % m;
    let mut forecasts = Vec::with_capacity(horizon);
    for h in 1..=horizon {
        let s_idx = (last_mod + (h % m)) % m;
        let yh = level + (h as f64) * trend + season[s_idx];
        forecasts.push(yh);
    }

    ensure_finite(&forecasts, "holt_winters forecasts")?;
    Ok(forecasts)
}

// ============================================================================
// 13. Classical Torgerson MDS vs Geodesic Isomap (1D)
// ============================================================================

fn embed_1d_double_centered(n: usize, dist_mat: &[f64]) -> AxiomResult<Vec<f64>> {
    let d_scale = dist_mat.iter().copied().fold(0.0_f64, f64::max);
    if !d_scale.is_finite() || d_scale <= 0.0 {
        return Err(inv_arg(
            "classical_mds_and_isomap_1d degenerate zero-distance manifold",
        ));
    }

    let mut d2 = vec![0.0_f64; n * n];
    let mut row_means = vec![0.0_f64; n];
    let inv_n = 1.0 / (n as f64);
    for i in 0..n {
        let mut r_sum = 0.0_f64;
        for j in 0..n {
            let s = dist_mat[i * n + j] / d_scale;
            let sq = s * s;
            d2[i * n + j] = sq;
            r_sum += sq;
        }
        row_means[i] = r_sum * inv_n;
    }
    let grand_mean: f64 = row_means.iter().sum::<f64>() * inv_n;

    let mut gram = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in i..n {
            let bij = -0.5 * (d2[i * n + j] - row_means[i] - row_means[j] + grand_mean);
            let bji = -0.5 * (d2[j * n + i] - row_means[j] - row_means[i] + grand_mean);
            let sym = 0.5 * (bij + bji);
            gram[i * n + j] = sym;
            gram[j * n + i] = sym;
        }
    }

    let eig = jacobi_symmetric_eigen_f64(n, &gram, 100)?;
    let lam0 = eig.eigenvalues[0].max(0.0);
    let scale_coord = d_scale * lam0.sqrt();

    let mut orient_dot = 0.0_f64;
    for i in 0..n {
        orient_dot += ((i as f64) - 0.5 * ((n - 1) as f64)) * eig.eigenvectors[i * n];
    }
    let sign = if orient_dot < 0.0 { -1.0 } else { 1.0 };

    let mut coords = Vec::with_capacity(n);
    for i in 0..n {
        coords.push(sign * scale_coord * eig.eigenvectors[i * n]);
    }
    ensure_finite(&coords, "mds_isomap 1d embedding")?;
    Ok(coords)
}

/// Compares 1D Euclidean Classical Torgerson MDS against 1D Geodesic Isomap
/// (`k_neighbors >= 2`, symmetric $k$-NN graph + `floyd_warshall_apsp` + double-centering + top Jacobi eigenvector).
///
/// Rejects disconnected $k$-NN graphs cleanly and returns `(mds_1d, isomap_1d)`.
pub fn classical_mds_and_isomap_1d(
    n: usize,
    d: usize,
    points: &[f64],
    k_neighbors: usize,
) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    if n < 3 || d == 0 || k_neighbors < 2 || k_neighbors >= n || checked_mat_len(n, d)? != points.len() {
        return Err(inv_arg("classical_mds_and_isomap_1d invalid parameters"));
    }
    ensure_finite(points, "mds_isomap points")?;

    let nn = checked_mat_len(n, n)?;
    let mut d_euc = vec![0.0_f64; nn];
    for i in 0..n {
        let pi = &points[i * d..(i + 1) * d];
        for j in (i + 1)..n {
            let pj = &points[j * d..(j + 1) * d];
            let dist = dist_l2_f64(pi, pj)?;
            d_euc[i * n + j] = dist;
            d_euc[j * n + i] = dist;
        }
    }

    let mut edges = Vec::with_capacity(2 * n * k_neighbors);
    for i in 0..n {
        let mut neighbors: Vec<(usize, f64)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| (j, d_euc[i * n + j]))
            .collect();
        neighbors.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        for &(j, w) in neighbors.iter().take(k_neighbors) {
            edges.push((i, j, w));
            edges.push((j, i, w));
        }
    }

    let d_geo = floyd_warshall_apsp(n, &edges)?;
    if d_geo.iter().any(|&g| !g.is_finite()) {
        return Err(inv_arg(
            "classical_mds_and_isomap_1d k-NN graph is disconnected",
        ));
    }

    let mds_1d = embed_1d_double_centered(n, &d_euc)?;
    let isomap_1d = embed_1d_double_centered(n, &d_geo)?;
    Ok((mds_1d, isomap_1d))
}

// ============================================================================
// 14. Regularized Canonical Correlation Analysis (CCA)
// ============================================================================

fn spd_inv_sqrt(dim: usize, cov: &[f64], reg: f64) -> AxiomResult<Vec<f64>> {
    let mut max_diag = 0.0_f64;
    for i in 0..dim {
        max_diag = max_diag.max(cov[i * dim + i]);
    }
    let eff_reg = reg.max(1e-13 * max_diag);
    let mut c_reg = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        for j in i..dim {
            let sym = 0.5 * (cov[i * dim + j] + cov[j * dim + i]);
            c_reg[i * dim + j] = sym;
            c_reg[j * dim + i] = sym;
        }
        c_reg[i * dim + i] += eff_reg;
    }
    let eig = jacobi_symmetric_eigen_f64(dim, &c_reg, 80)?;
    if eig.eigenvalues[dim - 1] <= 0.0 {
        return Err(inv_arg("cca covariance + reg I is not positive definite"));
    }

    // V * diag(lam^{-1/2}) * V^T
    let mut out = vec![0.0_f64; dim * dim];
    for k in 0..dim {
        let inv_s = 1.0 / eig.eigenvalues[k].sqrt();
        for i in 0..dim {
            let vik = eig.eigenvectors[i * dim + k];
            for j in 0..dim {
                out[i * dim + j] += (vik * eig.eigenvectors[j * dim + k]) * inv_s;
            }
        }
    }
    ensure_finite(&out, "cca inv_sqrt")?;
    Ok(out)
}

/// Regularized Canonical Correlation Analysis (`n >= 3`, `reg > 0`):
/// centers `X` (`n x dx`) and `Y` (`n x dy`), forms $(C_{xx} + \text{reg}\,I)^{-1/2} C_{xy} (C_{yy} + \text{reg}\,I)^{-1/2}$,
/// and extracts top canonical correlation and projection weights via `svd_jacobi_f64`.
///
/// Returns `(top_canonical_corr, wx, wy)` with `top_canonical_corr in [0.0, 1.0]`.
pub fn canonical_correlation_cca(
    n: usize,
    dx: usize,
    x: &[f64],
    dy: usize,
    y: &[f64],
    reg: f64,
) -> AxiomResult<(f64, Vec<f64>, Vec<f64>)> {
    if n < 3
        || dx == 0
        || dy == 0
        || checked_mat_len(n, dx)? != x.len()
        || checked_mat_len(n, dy)? != y.len()
        || !reg.is_finite()
        || reg <= 0.0
    {
        return Err(inv_arg("canonical_correlation_cca invalid inputs"));
    }
    ensure_finite(x, "cca x")?;
    ensure_finite(y, "cca y")?;

    let inv_n = 1.0 / (n as f64);
    let mut mx = vec![0.0_f64; dx];
    let mut my = vec![0.0_f64; dy];
    for i in 0..n {
        for j in 0..dx {
            mx[j] += x[i * dx + j] * inv_n;
        }
        for j in 0..dy {
            my[j] += y[i * dy + j] * inv_n;
        }
    }

    let mut xc = vec![0.0_f64; n * dx];
    let mut yc = vec![0.0_f64; n * dy];
    for i in 0..n {
        for j in 0..dx {
            xc[i * dx + j] = x[i * dx + j] - mx[j];
        }
        for j in 0..dy {
            yc[i * dy + j] = y[i * dy + j] - my[j];
        }
    }
    ensure_finite(&xc, "cca centered X")?;
    ensure_finite(&yc, "cca centered Y")?;

    let inv_nm1 = 1.0 / ((n - 1) as f64);
    let mut cxx = vec![0.0_f64; checked_mat_len(dx, dx)?];
    let mut cyy = vec![0.0_f64; checked_mat_len(dy, dy)?];
    let mut cxy = vec![0.0_f64; checked_mat_len(dx, dy)?];

    for i in 0..n {
        let rx = &xc[i * dx..(i + 1) * dx];
        let ry = &yc[i * dy..(i + 1) * dy];
        for a in 0..dx {
            for b in 0..dx {
                cxx[a * dx + b] += (rx[a] * rx[b]) * inv_nm1;
            }
            for b in 0..dy {
                cxy[a * dy + b] += (rx[a] * ry[b]) * inv_nm1;
            }
        }
        for a in 0..dy {
            for b in 0..dy {
                cyy[a * dy + b] += (ry[a] * ry[b]) * inv_nm1;
            }
        }
    }
    ensure_finite(&cxx, "cca C_xx")?;
    ensure_finite(&cyy, "cca C_yy")?;
    ensure_finite(&cxy, "cca C_xy")?;

    let ix_half = spd_inv_sqrt(dx, &cxx, reg)?;
    let iy_half = spd_inv_sqrt(dy, &cyy, reg)?;

    // tmp = ix_half * cxy (dx x dy), t_mat = tmp * iy_half (dx x dy)
    let mut tmp = vec![0.0_f64; dx * dy];
    for i in 0..dx {
        for k in 0..dx {
            let v = ix_half[i * dx + k];
            for j in 0..dy {
                tmp[i * dy + j] += v * cxy[k * dy + j];
            }
        }
    }
    let mut t_mat = vec![0.0_f64; dx * dy];
    for i in 0..dx {
        for k in 0..dy {
            let v = tmp[i * dy + k];
            for j in 0..dy {
                t_mat[i * dy + j] += v * iy_half[k * dy + j];
            }
        }
    }

    let svd = svd_jacobi_f64(dx, dy, &t_mat)?;
    let r_min = dx.min(dy);
    let top_corr = svd.s[0].clamp(0.0, 1.0);

    let mut wx = vec![0.0_f64; dx];
    for i in 0..dx {
        let mut s = 0.0_f64;
        for k in 0..dx {
            s += ix_half[i * dx + k] * svd.u[k * r_min];
        }
        wx[i] = s;
    }

    let mut wy = vec![0.0_f64; dy];
    for j in 0..dy {
        let mut s = 0.0_f64;
        for k in 0..dy {
            s += iy_half[j * dy + k] * svd.vt[k];
        }
        wy[j] = s;
    }

    if !top_corr.is_finite() {
        return Err(non_finite(0, "cca top_canonical_corr"));
    }
    ensure_finite(&wx, "cca wx")?;
    ensure_finite(&wy, "cca wy")?;
    Ok((top_corr, wx, wy))
}

// ============================================================================
// 15. Hyvärinen Symmetric 2-Channel FastICA
// ============================================================================

/// Hyvärinen symmetric 2-channel `FastICA` (`mixed_2xn.len() == 2 * n`, `n >= 16`,
/// row-major `[ch0_0..ch0_{n-1}, ch1_0..ch1_{n-1}]`):
/// centers, whitens via PCA eigendecomposition, and iterates `tanh` negentropy fixed-point
/// updates with symmetric polar orthogonalization $W \leftarrow (W W^T)^{-1/2} W$.
///
/// Returns `(unmixing_2x2, separated_2xn)`.
pub fn fastica_symmetric_2ch(
    mixed_2xn: &[f64],
    max_iters: usize,
) -> AxiomResult<([f64; 4], Vec<f64>)> {
    if max_iters == 0 || !mixed_2xn.len().is_multiple_of(2) || mixed_2xn.len() < 32 {
        return Err(inv_arg(
            "fastica_symmetric_2ch requires max_iters >= 1 and 2 * n samples with n >= 16",
        ));
    }
    ensure_finite(mixed_2xn, "fastica mixed_2xn")?;

    let n = mixed_2xn.len() / 2;
    let inv_n = 1.0 / (n as f64);
    let m0: f64 = mixed_2xn[0..n].iter().map(|&v| v * inv_n).sum();
    let m1: f64 = mixed_2xn[n..2 * n].iter().map(|&v| v * inv_n).sum();

    let mut xc0 = Vec::with_capacity(n);
    let mut xc1 = Vec::with_capacity(n);
    let mut scale = 0.0_f64;
    for t in 0..n {
        let v0 = mixed_2xn[t] - m0;
        let v1 = mixed_2xn[n + t] - m1;
        if !v0.is_finite() || !v1.is_finite() {
            return Err(non_finite(t, "fastica centering overflow"));
        }
        scale = scale.max(v0.abs()).max(v1.abs());
        xc0.push(v0);
        xc1.push(v1);
    }
    if scale == 0.0 {
        return Err(inv_arg("fastica_symmetric_2ch zero-variance input"));
    }

    let u0: Vec<f64> = xc0.iter().map(|&v| v / scale).collect();
    let u1: Vec<f64> = xc1.iter().map(|&v| v / scale).collect();

    let mut c00 = 0.0_f64;
    let mut c01 = 0.0_f64;
    let mut c11 = 0.0_f64;
    for t in 0..n {
        c00 += u0[t] * u0[t] * inv_n;
        c01 += u0[t] * u1[t] * inv_n;
        c11 += u1[t] * u1[t] * inv_n;
    }

    let eig = jacobi_symmetric_eigen_f64(2, &[c00, c01, c01, c11], 40)?;
    if eig.eigenvalues[0] <= 0.0 || eig.eigenvalues[1] <= 1e-13 * eig.eigenvalues[0] {
        return Err(inv_arg(
            "fastica_symmetric_2ch rank-deficient collinear channels",
        ));
    }

    // Whitening matrix K_u = diag(lam^{-1/2}) * E^T on scaled data U
    let is0 = 1.0 / eig.eigenvalues[0].sqrt();
    let is1 = 1.0 / eig.eigenvalues[1].sqrt();
    let ku = [
        is0 * eig.eigenvectors[0],
        is0 * eig.eigenvectors[2],
        is1 * eig.eigenvectors[1],
        is1 * eig.eigenvectors[3],
    ];

    let mut z0 = Vec::with_capacity(n);
    let mut z1 = Vec::with_capacity(n);
    for t in 0..n {
        z0.push(ku[0] * u0[t] + ku[1] * u1[t]);
        z1.push(ku[2] * u0[t] + ku[3] * u1[t]);
    }

    // Symmetric FastICA on Z
    let (s_init, c_init) = 0.37_f64.sin_cos();
    let mut w = [c_init, s_init, -s_init, c_init];

    for _ in 0..max_iters {
        let w_prev = w;
        let mut w_raw = [0.0_f64; 4];

        for r in 0..2 {
            let wr0 = w[r * 2];
            let wr1 = w[r * 2 + 1];
            let mut ez0_g = 0.0_f64;
            let mut ez1_g = 0.0_f64;
            let mut egp = 0.0_f64;
            for t in 0..n {
                let wx = wr0 * z0[t] + wr1 * z1[t];
                let g = wx.tanh();
                let gp = 1.0 - g * g;
                ez0_g += z0[t] * g;
                ez1_g += z1[t] * g;
                egp += gp;
            }
            ez0_g *= inv_n;
            ez1_g *= inv_n;
            egp *= inv_n;
            w_raw[r * 2] = ez0_g - egp * wr0;
            w_raw[r * 2 + 1] = ez1_g - egp * wr1;
        }

        // Polar symmetric orthogonalization W = (W_raw W_raw^T)^{-1/2} W_raw = U_svd * Vt_svd
        let svd = svd_jacobi_f64(2, 2, &w_raw)?;
        if svd.s[1] <= 1e-12 {
            break;
        }
        w = [
            svd.u[0] * svd.vt[0] + svd.u[1] * svd.vt[2],
            svd.u[0] * svd.vt[1] + svd.u[1] * svd.vt[3],
            svd.u[2] * svd.vt[0] + svd.u[3] * svd.vt[2],
            svd.u[2] * svd.vt[1] + svd.u[3] * svd.vt[3],
        ];

        let d0 = (w[0] * w_prev[0] + w[1] * w_prev[1]).abs();
        let d1 = (w[2] * w_prev[2] + w[3] * w_prev[3]).abs();
        if (1.0 - d0).abs() < 1e-11 && (1.0 - d1).abs() < 1e-11 {
            break;
        }
    }

    // Full unmixing on centered unscaled X: W_total = (1 / scale) * (W * K_u)
    let wk = [
        w[0] * ku[0] + w[1] * ku[2],
        w[0] * ku[1] + w[1] * ku[3],
        w[2] * ku[0] + w[3] * ku[2],
        w[2] * ku[1] + w[3] * ku[3],
    ];
    let unmixing = [
        wk[0] / scale,
        wk[1] / scale,
        wk[2] / scale,
        wk[3] / scale,
    ];
    ensure_finite(&unmixing, "fastica unmixing_2x2")?;

    let mut separated = vec![0.0_f64; 2 * n];
    for t in 0..n {
        separated[t] = w[0] * z0[t] + w[1] * z1[t];
        separated[n + t] = w[2] * z0[t] + w[3] * z1[t];
    }
    ensure_finite(&separated, "fastica separated_2xn")?;

    Ok((unmixing, separated))
}

// ============================================================================
// 16. Guo et al. Temperature Scaling & Expected Calibration Error (ECE)
// ============================================================================

fn binary_ece_at_inv_temp(logits: &[f64], labels01: &[u8], inv_temp: f64, n_bins: usize) -> f64 {
    let n = logits.len();
    let mut bin_cnt = vec![0usize; n_bins];
    let mut bin_prob_sum = vec![0.0_f64; n_bins];
    let mut bin_pos_sum = vec![0.0_f64; n_bins];

    for (&z, &y) in logits.iter().zip(labels01.iter()) {
        let p = stable_sigmoid(z * inv_temp);
        let b = ((p * (n_bins as f64)).floor() as usize).min(n_bins - 1);
        bin_cnt[b] += 1;
        bin_prob_sum[b] += p;
        bin_pos_sum[b] += y as f64;
    }

    let inv_n = 1.0 / (n as f64);
    let mut ece = 0.0_f64;
    for b in 0..n_bins {
        if bin_cnt[b] > 0 {
            let avg_p = bin_prob_sum[b] / (bin_cnt[b] as f64);
            let avg_y = bin_pos_sum[b] / (bin_cnt[b] as f64);
            ece += ((bin_cnt[b] as f64) * inv_n) * (avg_y - avg_p).abs();
        }
    }
    ece
}

/// Guo et al. (2017) post-hoc Temperature Scaling (`logits.len() == labels01.len() >= 4`, `n_bins >= 2`).
/// Optimizes $T \in [0.05, 20.0]$ minimizing binary NLL $\text{BCE}(\sigma(z / T), y)$ via
/// safeguarded Newton + bisection over the strictly convex inverse-temperature parameterization $\beta = 1 / T \in [0.05, 20.0]$.
///
/// Returns `(opt_temp, ece_before, ece_after)`.
pub fn temperature_scaling_and_ece(
    logits: &[f64],
    labels01: &[u8],
    n_bins: usize,
) -> AxiomResult<(f64, f64, f64)> {
    let n = logits.len();
    if n < 4 || labels01.len() != n || n_bins < 2 {
        return Err(inv_arg("temperature_scaling_and_ece invalid inputs"));
    }
    ensure_finite(logits, "temperature_scaling logits")?;
    if labels01.iter().any(|&y| y > 1) {
        return Err(inv_arg(
            "temperature_scaling_and_ece requires labels01 in {0, 1}",
        ));
    }

    let ece_before = binary_ece_at_inv_temp(logits, labels01, 1.0, n_bins);
    if logits.iter().all(|&z| z == 0.0) {
        return Ok((1.0, ece_before, ece_before));
    }

    let inv_n = 1.0 / (n as f64);
    let grad_hess = |beta: f64| -> (f64, f64) {
        let mut g = 0.0_f64;
        let mut h = 0.0_f64;
        for (&z, &y) in logits.iter().zip(labels01.iter()) {
            let p = stable_sigmoid(beta * z);
            g += (p - (y as f64)) * z;
            h += p * (1.0 - p) * z * z;
        }
        (g * inv_n, h * inv_n)
    };

    let mut lo = 0.05_f64; // T = 20.0
    let mut hi = 20.0_f64; // T = 0.05
    let (g_lo, _) = grad_hess(lo);
    let (g_hi, _) = grad_hess(hi);

    let beta_opt = if g_lo >= 0.0 {
        lo
    } else if g_hi <= 0.0 {
        hi
    } else {
        let mut b = 1.0_f64;
        for _ in 0..40 {
            let (g, h) = grad_hess(b);
            if g.abs() <= 1e-13 {
                break;
            }
            if g < 0.0 {
                lo = b;
            } else {
                hi = b;
            }
            let cand = if h > 1e-15 { b - g / h } else { 0.5 * (lo + hi) };
            b = if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            };
            if (hi - lo) <= 1e-13 * (1.0 + b) {
                break;
            }
        }
        b.clamp(0.05, 20.0)
    };

    let opt_temp = (1.0 / beta_opt).clamp(0.05, 20.0);
    let ece_after = binary_ece_at_inv_temp(logits, labels01, 1.0 / opt_temp, n_bins);

    if !opt_temp.is_finite() || !ece_before.is_finite() || !ece_after.is_finite() {
        return Err(non_finite(0, "temperature_scaling output"));
    }
    Ok((opt_temp, ece_before, ece_after))
}

// ============================================================================
// 17. Mondrian Group-Conditional Split Conformal Prediction
// ============================================================================

/// Mondrian group-conditional split conformal prediction (`alpha in (0, 1)`, `n_groups >= 1`,
/// each group having `>= 1` calibration point and valid finite-sample rank `ceil((n_g + 1)(1 - alpha)) <= n_g`).
///
/// Returns `(group_quantiles, test_intervals)`.
#[allow(clippy::type_complexity)]
pub fn mondrian_group_conformal_intervals(
    cal_preds: &[f64],
    cal_y: &[f64],
    cal_groups: &[usize],
    test_preds: &[f64],
    test_groups: &[usize],
    n_groups: usize,
    alpha: f64,
) -> AxiomResult<(Vec<f64>, Vec<(f64, f64)>)> {
    let n_cal = cal_preds.len();
    let n_test = test_preds.len();
    if n_groups == 0
        || n_cal < n_groups
        || cal_y.len() != n_cal
        || cal_groups.len() != n_cal
        || n_test == 0
        || test_groups.len() != n_test
        || !alpha.is_finite()
        || alpha <= 0.0
        || alpha >= 1.0
    {
        return Err(inv_arg("mondrian_group_conformal_intervals invalid inputs"));
    }
    ensure_finite(cal_preds, "mondrian cal_preds")?;
    ensure_finite(cal_y, "mondrian cal_y")?;
    ensure_finite(test_preds, "mondrian test_preds")?;

    let mut group_res = vec![Vec::new(); n_groups];
    for i in 0..n_cal {
        let g = cal_groups[i];
        if g >= n_groups {
            return Err(inv_arg(
                "mondrian_group_conformal_intervals cal_groups index out of bounds",
            ));
        }
        let r = (cal_y[i] - cal_preds[i]).abs();
        if !r.is_finite() {
            return Err(non_finite(i, "mondrian calibration residual overflow"));
        }
        group_res[g].push(r);
    }

    for &tg in test_groups {
        if tg >= n_groups {
            return Err(inv_arg(
                "mondrian_group_conformal_intervals test_groups index out of bounds",
            ));
        }
    }

    let mut group_quantiles = Vec::with_capacity(n_groups);
    for (g, res_g) in group_res.iter_mut().enumerate() {
        if res_g.is_empty() {
            return Err(inv_arg(
                "mondrian_group_conformal_intervals requires >= 1 calibration sample per group",
            ));
        }
        res_g.sort_by(|a, b| a.total_cmp(b));
        let q_g = crate::classical_ml::conformal_prediction_quantile(res_g, alpha)?;
        if !q_g.is_finite() {
            return Err(non_finite(g, "mondrian group quantile"));
        }
        group_quantiles.push(q_g);
    }

    let mut intervals = Vec::with_capacity(n_test);
    for j in 0..n_test {
        let q = group_quantiles[test_groups[j]];
        let lo = test_preds[j] - q;
        let hi = test_preds[j] + q;
        if !lo.is_finite() || !hi.is_finite() {
            return Err(non_finite(j, "mondrian test interval overflow"));
        }
        intervals.push((lo, hi));
    }

    Ok((group_quantiles, intervals))
}

// ============================================================================
// Unit & Adversarial Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use metml_core::Philox4x32;

    fn philox_normal(rng: &mut Philox4x32) -> (f64, f64) {
        let w = rng.next_u32x4();
        let u1_raw = (((w[1] as u64) << 32) | (w[0] as u64)) >> 11;
        let u2_raw = (((w[3] as u64) << 32) | (w[2] as u64)) >> 11;
        let u1 = ((u1_raw as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0);
        let u2 = ((u2_raw as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0);
        let r = (-2.0 * u1.ln()).sqrt();
        let th = TAU * u2;
        (r * th.cos(), r * th.sin())
    }

    #[test]
    fn tda_vietoris_rips_detects_dominant_h1_loop_and_betti_curve() {
        let n = 16usize;
        let radius = 2.0_f64;
        let mut rng = Philox4x32::new(202709, 1);
        let mut circle_pts = Vec::with_capacity(n);
        for i in 0..n {
            let theta = TAU * (i as f64) / (n as f64);
            let (nx, ny) = philox_normal(&mut rng);
            circle_pts.push((radius * theta.cos() + 0.04 * nx, radius * theta.sin() + 0.04 * ny));
        }

        let (h0, h1) = vietoris_rips_persistence_0d_1d(&circle_pts, 4.2).unwrap();
        assert_eq!(h0.len(), n - 1);
        assert!(!h1.is_empty(), "expected dominant H1 loop bar on noisy circle");

        let max_pers = h1
            .iter()
            .map(|&(b, d)| d - b)
            .fold(0.0_f64, f64::max);
        // Chord birth ~ 2*R*sin(pi/16) ~ 0.78, triangle death ~ sqrt(3)*R ~ 3.46 -> persistence > 2.2
        assert!(max_pers > 2.2, "max H1 persistence too small: {max_pers}");

        let grid = [0.2, 1.0, 2.0, 3.0, 4.0];
        let b1 = betti_curve_1d(&h1, &grid).unwrap();
        assert_eq!(b1[0], 0);
        assert_eq!(b1[2], 1);
        assert_eq!(b1[4], 0);
    }

    #[test]
    fn ssa_burg_dmd_sindy_and_holt_winters_recover_exact_dynamics() {
        // 1. SSA denoises rank-2 sinusoid
        let n_ts = 64usize;
        let mut rng = Philox4x32::new(42, 7);
        let clean: Vec<f64> = (0..n_ts).map(|t| (TAU * 0.1 * (t as f64)).sin() * 3.0).collect();
        let noisy: Vec<f64> = clean
            .iter()
            .map(|&c| c + 0.35 * philox_normal(&mut rng).0)
            .collect();
        let (rec, svals) = singular_spectrum_analysis_ssa(&noisy, 20, &[0, 1]).unwrap();
        assert!(svals[0] > 5.0 * svals[2]);
        let mse_noisy: f64 = noisy
            .iter()
            .zip(clean.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            / (n_ts as f64);
        let mse_rec: f64 = rec
            .iter()
            .zip(clean.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            / (n_ts as f64);
        assert!(mse_rec < 0.35 * mse_noisy, "mse_rec={mse_rec}, mse_noisy={mse_noisy}");

        // 2. Burg AR PSD peaks sharply at true normalized frequency f0 = 0.15
        let sig: Vec<f64> = (0..128)
            .map(|t| {
                (TAU * 0.15 * (t as f64)).cos() + 0.05 * philox_normal(&mut rng).0
            })
            .collect();
        let freqs = [0.02, 0.08, 0.15, 0.25, 0.40];
        let (ar, nvar, psd) = burg_ar_psd_estimate(&sig, 4, &freqs).unwrap();
        assert_eq!(ar.len(), 4);
        assert!(nvar > 0.0);
        assert!(
            psd[2] > 20.0 * psd[0] && psd[2] > 20.0 * psd[3] && psd[2] > 20.0 * psd[4],
            "psd={psd:?}"
        );

        // 3. DMD extracts complex eigenvalues of 4D coupled damped oscillator (rank 4 -> Francis QR!)
        let (r1, th1) = (0.96_f64, 0.45_f64);
        let (r2, th2) = (0.90_f64, 1.05_f64);
        let a_true = [
            r1 * th1.cos(), -r1 * th1.sin(), 0.0, 0.0,
            r1 * th1.sin(),  r1 * th1.cos(), 0.0, 0.0,
            0.0, 0.0, r2 * th2.cos(), -r2 * th2.sin(),
            0.0, 0.0, r2 * th2.sin(),  r2 * th2.cos(),
        ];
        let n_snaps = 20usize;
        let mut snaps_cm = Vec::with_capacity(4 * n_snaps);
        let mut cur = [1.2_f64, -0.4, 0.8, 0.5];
        for _ in 0..n_snaps {
            snaps_cm.extend_from_slice(&cur);
            let mut nxt = [0.0; 4];
            for i in 0..4 {
                for j in 0..4 {
                    nxt[i] += a_true[i * 4 + j] * cur[j];
                }
            }
            cur = nxt;
        }
        let (eigs, rmse) = dynamic_mode_decomposition_dmd(4, n_snaps, &snaps_cm, 4).unwrap();
        assert!(rmse < 1e-12, "dmd rmse={rmse}");
        assert!((eigs[0].0.hypot(eigs[0].1) - r1).abs() < 1e-10);
        assert!((eigs[2].0.hypot(eigs[2].1) - r2).abs() < 1e-10);

        // 4. SINDy discovers damped nonlinear Duffing-like ODE: dx0 = x1, dx1 = -2*x0 - 0.3*x1 - 0.5*x0^3
        let m_samp = 80usize;
        let mut states = Vec::with_capacity(m_samp * 2);
        let mut dstates = Vec::with_capacity(m_samp * 2);
        for i in 0..m_samp {
            let t = (i as f64) * 0.07;
            let x0 = (1.3 * t).cos() * (-0.1 * t).exp();
            let x1 = (1.7 * t).sin() * (-0.08 * t).exp();
            states.push(x0);
            states.push(x1);
            dstates.push(x1);
            dstates.push(-2.0 * x0 - 0.3 * x1 - 0.5 * x0 * x0 * x0);
        }
        let coeffs = sindy_discover_ode(m_samp, 2, &states, &dstates, 3, 0.05, 1e-9).unwrap();
        // Basis for d=2, deg=3: [1, x0, x1, x0^2, x0*x1, x1^2, x0^3, x0^2*x1, x0*x1^2, x1^3] (10 terms)
        assert_eq!(coeffs[0].len(), 10);
        assert!((coeffs[0][2] - 1.0).abs() < 1e-7);
        assert_eq!(coeffs[0].iter().filter(|&&c| c.abs() > 1e-9).count(), 1);
        assert!((coeffs[1][1] + 2.0).abs() < 1e-7);
        assert!((coeffs[1][2] + 0.3).abs() < 1e-7);
        assert!((coeffs[1][6] + 0.5).abs() < 1e-7);
        assert_eq!(coeffs[1].iter().filter(|&&c| c.abs() > 1e-9).count(), 3);

        // 5. Holt-Winters additive recovers exact linear trend + period-4 seasonality
        let season_pat = [2.0, -1.0, 0.5, -1.5];
        let hw_series: Vec<f64> = (0..16)
            .map(|t| 10.0 + 0.75 * (t as f64) + season_pat[t % 4])
            .collect();
        let fc = holt_winters_additive_forecast(&hw_series, 4, 0.4, 0.3, 0.5, 6).unwrap();
        for (h_idx, &pred) in fc.iter().enumerate() {
            let t = 16 + h_idx;
            let exact = 10.0 + 0.75 * (t as f64) + season_pat[t % 4];
            assert!((pred - exact).abs() < 1e-11, "pred={pred}, exact={exact}");
        }
    }

    #[test]
    fn vb_laplace_bp_chow_liu_changepoint_manifold_cca_ica_calibration_and_mondrian() {
        let mut rng = Philox4x32::new(777, 19);

        // 1. Variational Bayes ARD Linear Regression prunes irrelevant feature #2
        let n = 60usize;
        let mut x_vb = Vec::with_capacity(n * 3);
        let mut y_vb = Vec::with_capacity(n);
        for _ in 0..n {
            let (z0, z1) = philox_normal(&mut rng);
            let (z2, eps) = philox_normal(&mut rng);
            x_vb.extend_from_slice(&[z0, z1, z2]);
            y_vb.push(2.5 * z0 - 1.5 * z1 + 0.1 * eps);
        }
        let (_, _, _, elbo_1) = variational_bayes_linear_regression(n, 3, &x_vb, &y_vb, 1).unwrap();
        let (w_mean, w_var, beta_hat, elbo_30) =
            variational_bayes_linear_regression(n, 3, &x_vb, &y_vb, 30).unwrap();
        assert!(elbo_30 >= elbo_1 - 1e-9, "elbo_1={elbo_1}, elbo_30={elbo_30}");
        assert!((w_mean[0] - 2.5).abs() < 0.08 && (w_mean[1] + 1.5).abs() < 0.08);
        assert!(w_mean[2].abs() < 0.05 && w_var[2] < w_var[0] * 5.0);
        assert!(beta_hat > 40.0 && beta_hat < 200.0);

        // 2. Laplace Logistic Evidence prefers true 1D feature over 4D pure-noise features
        let n_log = 50usize;
        let mut x_true1 = Vec::with_capacity(n_log);
        let mut x_noise4 = Vec::with_capacity(n_log * 4);
        let mut y_log = Vec::with_capacity(n_log);
        for _ in 0..n_log {
            let (u, n1) = philox_normal(&mut rng);
            let (n2, n3) = philox_normal(&mut rng);
            let (n4, _) = philox_normal(&mut rng);
            let y = if u > 0.0 { 1.0 } else { 0.0 };
            x_true1.push(u);
            x_noise4.extend_from_slice(&[n1, n2, n3, n4]);
            y_log.push(y);
        }
        let (w1, ev_true, bic_true) =
            laplace_logistic_evidence_bic(n_log, 1, &x_true1, &y_log, 0.5).unwrap();
        let (_, ev_noise, bic_noise) =
            laplace_logistic_evidence_bic(n_log, 4, &x_noise4, &y_log, 0.5).unwrap();
        assert!(w1[0] > 1.5 && ev_true > ev_noise && bic_true < bic_noise);

        // 3. Chain Belief Propagation matches exact brute-force enumeration over 2^4 states
        let unary = [[0.7, 0.3], [0.4, 0.6], [0.8, 0.2], [0.25, 0.75]];
        let pairwise = [
            [2.0, 0.5, 0.5, 1.8],
            [0.4, 1.5, 1.2, 0.6],
            [1.9, 0.3, 0.7, 2.2],
        ];
        let bp_marg = belief_propagation_tree_chain(&unary, &pairwise).unwrap();
        let mut exact_unnorm = [[0.0_f64; 2]; 4];
        let mut z_tot = 0.0_f64;
        for mask in 0..16usize {
            let s = [mask & 1, (mask >> 1) & 1, (mask >> 2) & 1, (mask >> 3) & 1];
            let w = unary[0][s[0]]
                * unary[1][s[1]]
                * unary[2][s[2]]
                * unary[3][s[3]]
                * pairwise[0][s[0] * 2 + s[1]]
                * pairwise[1][s[1] * 2 + s[2]]
                * pairwise[2][s[2] * 2 + s[3]];
            z_tot += w;
            for i in 0..4 {
                exact_unnorm[i][s[i]] += w;
            }
        }
        for i in 0..4 {
            assert!((bp_marg[i][0] - exact_unnorm[i][0] / z_tot).abs() < 1e-13);
            assert!((bp_marg[i][1] - exact_unnorm[i][1] / z_tot).abs() < 1e-13);
        }

        // 4. Chow-Liu recovers exact star/chain tree 0 - 1 - 2 - 3
        let n_cl = 200usize;
        let mut table = Vec::with_capacity(n_cl * 4);
        for _ in 0..n_cl {
            let w = rng.next_u32x4();
            let b0 = (w[0] & 1) as u8;
            let b1 = if (w[1] % 100) < 90 { b0 } else { 1 - b0 };
            let b2 = if (w[2] % 100) < 90 { b1 } else { 1 - b1 };
            let b3 = if (w[3] % 100) < 90 { b2 } else { 1 - b2 };
            table.extend_from_slice(&[b0, b1, b2, b3]);
        }
        let (cl_edges, tot_mi) = chow_liu_tree_structure(n_cl, 4, &table).unwrap();
        assert_eq!(cl_edges.len(), 3);
        assert!(tot_mi > 0.6);
        for &(u, v, _) in &cl_edges {
            assert_eq!(u.abs_diff(v), 1, "expected chain edge, got ({u}, {v})");
        }

        // 5. CUSUM & BOCPD detect step-mean changepoint at t = 30
        let mut cp_series = Vec::with_capacity(60);
        for t in 0..60 {
            let mu = if t < 30 { 0.0 } else { 4.0 };
            cp_series.push(mu + 0.18 * philox_normal(&mut rng).0);
        }
        let (alarms, bocpd) = cusum_and_bocpd_changepoint(&cp_series, 50.0, 4.5).unwrap();
        assert!(alarms.iter().any(|&idx| (30..=32).contains(&idx)), "alarms={alarms:?}");
        assert!(alarms.iter().all(|&idx| idx >= 28), "false pre-change alarm: {alarms:?}");
        assert!(bocpd[25] < 0.05 && bocpd[30] > 0.85 && bocpd[45] < 0.05);

        // 6. Isomap unrolls curved 2D horseshoe arc (0..1.6*pi) monotonically while Euclidean MDS folds back
        let n_arc = 25usize;
        let mut arc_pts = Vec::with_capacity(n_arc * 2);
        for i in 0..n_arc {
            let th = 1.6 * PI * (i as f64) / ((n_arc - 1) as f64);
            arc_pts.push(th.cos());
            arc_pts.push(th.sin());
        }
        let (mds_1d, iso_1d) = classical_mds_and_isomap_1d(n_arc, 2, &arc_pts, 2).unwrap();
        assert!(iso_1d.windows(2).all(|w| w[1] > w[0]), "Isomap must be strictly monotonic along geodesic");
        assert!(!mds_1d.windows(2).all(|w| w[1] > w[0]), "Euclidean MDS folds back on 1.6*pi horseshoe");
        assert!(
            (iso_1d[n_arc - 1] - iso_1d[0]).abs() > 3.0 * (mds_1d[n_arc - 1] - mds_1d[0]).abs(),
            "iso end gap={}, mds end gap={}",
            (iso_1d[n_arc - 1] - iso_1d[0]).abs(),
            (mds_1d[n_arc - 1] - mds_1d[0]).abs()
        );

        // 7. Regularized CCA finds shared latent factor across two views
        let n_cca = 80usize;
        let mut vx = Vec::with_capacity(n_cca * 2);
        let mut vy = Vec::with_capacity(n_cca * 2);
        for _ in 0..n_cca {
            let (z_shared, nx) = philox_normal(&mut rng);
            let (ny, indep_x) = philox_normal(&mut rng);
            let (indep_y, _) = philox_normal(&mut rng);
            vx.extend_from_slice(&[z_shared + 0.05 * nx, indep_x]);
            vy.extend_from_slice(&[0.5 * indep_y, -2.0 * z_shared + 0.05 * ny]);
        }
        let (corr, wx, wy) = canonical_correlation_cca(n_cca, 2, &vx, 2, &vy, 1e-4).unwrap();
        assert!(corr > 0.95 && wx[0].abs() > 3.0 * wx[1].abs() && wy[1].abs() > 3.0 * wy[0].abs());

        // 8. FastICA separates super-Gaussian / sub-Gaussian mixed sources
        let n_ica = 256usize;
        let mut s_true0 = Vec::with_capacity(n_ica);
        let mut s_true1 = Vec::with_capacity(n_ica);
        for t in 0..n_ica {
            let tf = t as f64;
            s_true0.push((0.11 * tf).sin());
            s_true1.push(if ((0.037 * tf).sin()) >= 0.0 { 1.0 } else { -1.0 });
        }
        let mut mixed = vec![0.0_f64; 2 * n_ica];
        for t in 0..n_ica {
            mixed[t] = 0.8 * s_true0[t] + 0.6 * s_true1[t];
            mixed[n_ica + t] = -0.5 * s_true0[t] + 0.9 * s_true1[t];
        }
        let (_w_ica, sep) = fastica_symmetric_2ch(&mixed, 80).unwrap();
        let corr_mat = |a: &[f64], b: &[f64]| -> f64 {
            let ma = a.iter().sum::<f64>() / (a.len() as f64);
            let mb = b.iter().sum::<f64>() / (b.len() as f64);
            let ca: Vec<f64> = a.iter().map(|&v| v - ma).collect();
            let cb: Vec<f64> = b.iter().map(|&v| v - mb).collect();
            (dot_f64(&ca, &cb) / (norm2_f64(&ca) * norm2_f64(&cb))).abs()
        };
        let c00 = corr_mat(&sep[0..n_ica], &s_true0);
        let c01 = corr_mat(&sep[0..n_ica], &s_true1);
        let c10 = corr_mat(&sep[n_ica..], &s_true0);
        let c11 = corr_mat(&sep[n_ica..], &s_true1);
        let best_assign = (c00 + c11).max(c01 + c10);
        assert!(best_assign > 1.92, "FastICA correlation sum={best_assign}");

        // 9. Temperature Scaling reduces ECE on overconfident logits
        let mut logits = Vec::with_capacity(200);
        let mut labels = Vec::with_capacity(200);
        for i in 0..200 {
            let pos = i >= 100;
            // True probability 0.75 when pos else 0.25 (true logit = ±ln(3) ≈ ±1.0986), but model outputs ±5.5!
            logits.push(if pos { 5.5 } else { -5.5 });
            let correct = (i % 4) != 0; // exact 75% accuracy!
            let y = if pos == correct { 1u8 } else { 0u8 };
            labels.push(y);
        }
        let (t_opt, ece_pre, ece_post) = temperature_scaling_and_ece(&logits, &labels, 10).unwrap();
        assert!(t_opt > 3.5 && ece_post < 0.05 && ece_pre > 0.20);

        // 10. Mondrian Conformal produces narrower intervals for low-noise group 0 than high-noise group 1
        let mut cal_p = Vec::new();
        let mut cal_y = Vec::new();
        let mut cal_g = Vec::new();
        for k in 1..=19 {
            cal_p.push(0.0);
            cal_y.push(0.05 * (k as f64) / 19.0);
            cal_g.push(0);
            cal_p.push(0.0);
            cal_y.push(2.0 * (k as f64) / 19.0);
            cal_g.push(1);
        }
        let (qs, intvs) = mondrian_group_conformal_intervals(
            &cal_p,
            &cal_y,
            &cal_g,
            &[10.0, 10.0],
            &[0, 1],
            2,
            0.10,
        )
        .unwrap();
        assert!(qs[0] < 0.06 && qs[1] > 1.7 && (intvs[0].1 - intvs[0].0) < 0.12);
    }

    #[test]
    fn tda_timeseries_bayes_adversarial_nan_bounds_and_disconnected_guards() {
        assert!(vietoris_rips_persistence_0d_1d(&[(0.0, 0.0)], 1.0).is_err());
        assert!(vietoris_rips_persistence_0d_1d(&[(0.0, 0.0), (1.0, f64::NAN)], 1.0).is_err());
        assert!(vietoris_rips_persistence_0d_1d(&[(0.0, 0.0), (1.0, 1.0)], 0.0).is_err());

        assert!(betti_curve_1d(&[(0.0, 1.0)], &[]).is_err());
        assert!(betti_curve_1d(&[(2.0, 1.0)], &[0.5]).is_err());
        assert_eq!(betti_curve_1d(&[], &[0.5, 1.0]).unwrap(), vec![0, 0]);

        assert!(singular_spectrum_analysis_ssa(&[1.0, 2.0, 3.0, 4.0], 2, &[]).is_err());
        assert!(singular_spectrum_analysis_ssa(&[1.0, 2.0, 3.0, 4.0], 2, &[0, 0]).is_err());
        assert!(burg_ar_psd_estimate(&[0.0; 8], 2, &[0.1]).is_err());
        assert!(burg_ar_psd_estimate(&[1.0, 2.0, 3.0, 4.0], 1, &[0.6]).is_err());

        // Disconnected 2-cluster point cloud rejected cleanly by Isomap
        let two_islands = [
            0.0, 0.0, 0.1, 0.0, 0.0, 0.1,
            100.0, 100.0, 100.1, 100.0, 100.0, 100.1,
        ];
        assert!(classical_mds_and_isomap_1d(6, 2, &two_islands, 2).is_err());

        // Scale-invariant MDS/Isomap at 1e200 macro scale (prevents D^2 overflow!)
        let line_hi = [0.0, 1e200, 2e200, 3e200];
        let (mds_hi, iso_hi) = classical_mds_and_isomap_1d(4, 1, &line_hi, 2).unwrap();
        assert!(mds_hi.iter().all(|v| v.is_finite()) && iso_hi.iter().all(|v| v.is_finite()));

        assert!(belief_propagation_tree_chain(&[[1.0, 0.0], [0.5, 0.5]], &[[1.0; 4]]).is_err());
        assert!(chow_liu_tree_structure(4, 2, &[0, 1, 0, 2, 1, 0, 1, 1]).is_err());
        assert!(cusum_and_bocpd_changepoint(&[1.0, 2.0, 3.0, 4.0], 1.0, 4.0).is_err());
        assert!(holt_winters_additive_forecast(&[1.0; 8], 4, 1.0, 0.2, 0.2, 2).is_err());
        assert!(canonical_correlation_cca(4, 1, &[1.0; 4], 1, &[2.0; 4], 0.0).is_err());
        assert!(fastica_symmetric_2ch(&[1.0; 32], 10).is_err()); // collinear zero-variance
        assert!(temperature_scaling_and_ece(&[1.0, -1.0, 2.0, -2.0], &[0, 1, 2, 0], 4).is_err());
        assert!(mondrian_group_conformal_intervals(
            &[0.0, 0.0],
            &[1.0, 2.0],
            &[0, 0], // group 1 empty!
            &[0.0],
            &[0],
            2,
            0.5
        )
        .is_err());

        // Micro-scale 1e-200 Burg AR preserves exact reflection coefficients without underflow NaN
        let micro_sig: Vec<f64> = (0..16).map(|t| 1e-200 * (0.4 * (t as f64)).cos()).collect();
        let (ar_micro, nv_micro, psd_micro) =
            burg_ar_psd_estimate(&micro_sig, 2, &[0.05, 0.25]).unwrap();
        assert!(ar_micro.iter().all(|v| v.is_finite()) && nv_micro.is_finite() && psd_micro.iter().all(|v| v.is_finite()));

        // DMD rank 1, 2, and 3 (3D real + complex-conjugate eigenvalues)
        let snaps_1d = [1.0, 0.8, 0.64, 0.512];
        let (e1, r1) = dynamic_mode_decomposition_dmd(1, 4, &snaps_1d, 1).unwrap();
        assert!((e1[0].0 - 0.8).abs() < 1e-12 && e1[0].1.abs() < 1e-12 && r1 < 1e-12);

        let a3 = [
            0.85, 0.0, 0.0,
            0.0, 0.9 * 0.7_f64.cos(), -0.9 * 0.7_f64.sin(),
            0.0, 0.9 * 0.7_f64.sin(),  0.9 * 0.7_f64.cos(),
        ];
        let mut snaps_3d = Vec::with_capacity(3 * 8);
        let mut c3 = [1.0, 1.0, 0.5];
        for _ in 0..8 {
            snaps_3d.extend_from_slice(&c3);
            c3 = [
                a3[0] * c3[0],
                a3[4] * c3[1] + a3[5] * c3[2],
                a3[7] * c3[1] + a3[8] * c3[2],
            ];
        }
        let (e3, r3) = dynamic_mode_decomposition_dmd(3, 8, &snaps_3d, 3).unwrap();
        assert_eq!(e3.len(), 3);
        assert!(r3 < 1e-12 && (e3[0].0.hypot(e3[0].1) - 0.9).abs() < 1e-10 && (e3[2].0 - 0.85).abs() < 1e-10);
    }
}
