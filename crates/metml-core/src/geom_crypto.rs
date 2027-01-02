//! Computational Geometry, Spatial Indexing, Range Trees, String Compression,
//! Probabilistic Sketches, Error-Correcting Codes, and Cryptographic Primitives.
//!
//! Pure Rust (`core`/`std` only), zero external dependencies, `#![forbid(unsafe_code)]`,
//! iterative explicit stacks, and full non-finite / overflow adversarial hardening.

use crate::policy::{AxiomError, AxiomResult};
use crate::repro::DoubleDouble;
use core::cmp::Ordering;

const MAX_FENWICK_LEN: usize = 16_000_000;
const MAX_SEGTREE_LEN: usize = 16_000_000;
const MAX_BWT_LEN: usize = 16_000_000;
const MAX_SA_LEN: usize = 32_000_000;
const MAX_BLOOM_BITS: usize = 64_000_000;
const MAX_BLOOM_HASHES: usize = 32;
const MAX_SHAMIR_RECON_SHARES: usize = 4_096;

#[inline]
fn inv_arg(msg: &str) -> AxiomError {
    AxiomError::InvalidArgument(msg.to_string())
}

#[inline]
fn non_finite(index: usize, detail: &str) -> AxiomError {
    AxiomError::NonFiniteDetected {
        index,
        detail: detail.to_string(),
    }
}

#[inline]
fn ensure_finite_points(pts: &[(f64, f64)], ctx: &str) -> AxiomResult<()> {
    if let Some((idx, _)) = pts
        .iter()
        .enumerate()
        .find(|(_, &(x, y))| !x.is_finite() || !y.is_finite())
    {
        return Err(non_finite(idx, ctx));
    }
    Ok(())
}

#[inline]
fn ensure_finite_slice(xs: &[f64], ctx: &str) -> AxiomResult<()> {
    if let Some((idx, _)) = xs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(non_finite(idx, ctx));
    }
    Ok(())
}

#[inline]
fn canonical_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

#[inline]
fn frexp_f64(x: f64) -> (f64, i32) {
    if x == 0.0 {
        return (0.0, 0);
    }
    let mut bits = x.to_bits();
    let sign = bits & 0x8000_0000_0000_0000;
    let mut exp = ((bits >> 52) & 0x7FF) as i32;
    if exp == 0 {
        // Subnormal: multiply by 2^64 to normalize without mantissa rounding.
        let norm = x * 18_446_744_073_709_551_616.0;
        bits = norm.to_bits();
        exp = ((bits >> 52) & 0x7FF) as i32 - 64;
    }
    let m_bits = sign | 0x3FE0_0000_0000_0000 | (bits & 0x000F_FFFF_FFFF_FFFF);
    (f64::from_bits(m_bits), exp - 1022)
}

#[inline]
fn ldexp_neg_f64(mut x: f64, mut neg_shift: i32) -> f64 {
    if neg_shift < -1074 || x == 0.0 {
        return 0.0;
    }
    while neg_shift < 0 {
        let step = neg_shift.max(-512);
        let factor = f64::from_bits(((1023 + step) as u64) << 52);
        x *= factor;
        neg_shift -= step;
    }
    x
}

/// Pure orientation predicate for `(a - o) x (b - o)` immune to extreme anisotropic axis scales
/// (e.g. `sx = 1e308`, `sy = 1e-10` or subnormals).
#[inline]
fn cross2d_orient(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let mut dx1 = a.0 - o.0;
    let mut dy1 = a.1 - o.1;
    let mut dx2 = b.0 - o.0;
    let mut dy2 = b.1 - o.1;
    if dx1.is_finite() && dy1.is_finite() && dx2.is_finite() && dy2.is_finite() {
        let p1 = dx1 * dy2;
        let p2 = dy1 * dx2;
        let c = p1 - p2;
        let prod_bound = dx1.abs().max(dx2.abs()) * dy1.abs().max(dy2.abs());
        if c.is_finite() && p1.is_finite() && p2.is_finite() && prod_bound >= 1e-280 {
            return c;
        }
    }

    let sx = o.0.abs().max(a.0.abs()).max(b.0.abs());
    let sy = o.1.abs().max(a.1.abs()).max(b.1.abs());
    if sx == 0.0 || sy == 0.0 {
        return 0.0;
    }
    if !dx1.is_finite() || !dx2.is_finite() {
        dx1 = (a.0 / sx) - (o.0 / sx);
        dx2 = (b.0 / sx) - (o.0 / sx);
    }
    if !dy1.is_finite() || !dy2.is_finite() {
        dy1 = (a.1 / sy) - (o.1 / sy);
        dy2 = (b.1 / sy) - (o.1 / sy);
    }

    let (mx1, ex1) = frexp_f64(dx1);
    let (my2, ey2) = frexp_f64(dy2);
    let (my1, ey1) = frexp_f64(dy1);
    let (mx2, ex2) = frexp_f64(dx2);
    let p1 = mx1 * my2;
    let p2 = my1 * mx2;
    if p1 == 0.0 {
        return -p2;
    }
    if p2 == 0.0 {
        return p1;
    }
    let e1 = ex1 + ey2;
    let e2 = ey1 + ex2;
    let e_max = e1.max(e2);
    ldexp_neg_f64(p1, e1 - e_max) - ldexp_neg_f64(p2, e2 - e_max)
}

#[inline]
fn dist2d(a: (f64, f64), b: (f64, f64)) -> f64 {
    let d = (a.0 - b.0).hypot(a.1 - b.1);
    if d.is_finite() {
        return d;
    }
    let scale = a.0.abs().max(a.1.abs()).max(b.0.abs()).max(b.1.abs());
    if scale == 0.0 {
        return 0.0;
    }
    ((a.0 / scale - b.0 / scale).hypot(a.1 / scale - b.1 / scale)) * scale
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

// ============================================================================
// 1. Andrew's Monotone Chain Convex Hull
// ============================================================================

/// Andrew's $O(N \log N)$ monotone-chain 2D convex hull.
///
/// Returns counter-clockwise (CCW) extreme hull vertices without repeating the start vertex.
/// Deduplicates identical points and cleanly handles 1, 2, or collinear point sets.
pub fn convex_hull_monotone_chain(points: &[(f64, f64)]) -> AxiomResult<Vec<(f64, f64)>> {
    if points.is_empty() {
        return Err(inv_arg(
            "convex_hull_monotone_chain requires at least 1 point",
        ));
    }
    ensure_finite_points(points, "non-finite coordinate in convex_hull_monotone_chain")?;

    let mut pts: Vec<(f64, f64)> = points
        .iter()
        .map(|&(x, y)| (canonical_zero(x), canonical_zero(y)))
        .collect();
    pts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    pts.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);

    if pts.len() <= 2 {
        return Ok(pts);
    }

    let mut lower: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2
            && cross2d_orient(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0
        {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2
            && cross2d_orient(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0
        {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    Ok(lower)
}

// ============================================================================
// 2. Shoelace Polygon Area & Centroid
// ============================================================================

/// Computes positive Shoelace polygon area and area-weighted centroid `(cx, cy)`.
///
/// Requires `poly.len() >= 3`, finite coordinates, and non-degenerate `area > 1e-15`.
pub fn polygon_area_and_centroid(poly: &[(f64, f64)]) -> AxiomResult<(f64, (f64, f64))> {
    let n = poly.len();
    if n < 3 {
        return Err(inv_arg(
            "polygon_area_and_centroid requires at least 3 vertices",
        ));
    }
    ensure_finite_points(poly, "non-finite vertex in polygon_area_and_centroid")?;

    // Shift relative to poly[0] for translation stability far from origin.
    let (x0, y0) = poly[0];
    let mut twice_signed_area = 0.0_f64;
    let mut cx_acc = 0.0_f64;
    let mut cy_acc = 0.0_f64;

    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let ux = a.0 - x0;
        let uy = a.1 - y0;
        let vx = b.0 - x0;
        let vy = b.1 - y0;
        let cross = ux * vy - vx * uy;
        twice_signed_area += cross;
        cx_acc += (ux + vx) * cross;
        cy_acc += (uy + vy) * cross;
    }

    if !twice_signed_area.is_finite() || !cx_acc.is_finite() || !cy_acc.is_finite() {
        return Err(non_finite(
            0,
            "overflow in polygon_area_and_centroid accumulation",
        ));
    }

    let area = 0.5 * twice_signed_area.abs();
    if !area.is_finite() || area <= 1e-15 {
        return Err(inv_arg(
            "polygon_area_and_centroid requires non-degenerate polygon with area > 1e-15",
        ));
    }

    let denom = 3.0 * twice_signed_area;
    let cx = x0 + cx_acc / denom;
    let cy = y0 + cy_acc / denom;
    if !area.is_finite() || !cx.is_finite() || !cy.is_finite() {
        return Err(non_finite(
            0,
            "non-finite output in polygon_area_and_centroid",
        ));
    }

    Ok((area, (cx, cy)))
}

// ============================================================================
// 3. Point-in-Polygon Winding Number Test
// ============================================================================

#[inline]
fn point_on_segment(a: (f64, f64), b: (f64, f64), p: (f64, f64)) -> bool {
    if p == a || p == b {
        return true;
    }
    let raw_max = a
        .0
        .abs()
        .max(a.1.abs())
        .max(b.0.abs())
        .max(b.1.abs())
        .max(p.0.abs())
        .max(p.1.abs());
    if raw_max == 0.0 || !raw_max.is_finite() {
        return false;
    }

    // Power-of-2 shared normalization preserves full 53-bit differences without division rounding.
    let (sa, sb, sp) = if raw_max < f64::MIN_POSITIVE {
        let boost = 18_446_744_073_709_551_616.0; // 2^64
        let boosted_max = raw_max * boost;
        let sc = f64::from_bits(boosted_max.to_bits() & 0x7FF0_0000_0000_0000);
        (
            ((a.0 * boost) / sc, (a.1 * boost) / sc),
            ((b.0 * boost) / sc, (b.1 * boost) / sc),
            ((p.0 * boost) / sc, (p.1 * boost) / sc),
        )
    } else {
        let sc = f64::from_bits(raw_max.to_bits() & 0x7FF0_0000_0000_0000);
        ((a.0 / sc, a.1 / sc), (b.0 / sc, b.1 / sc), (p.0 / sc, p.1 / sc))
    };

    let sdx1 = sb.0 - sa.0;
    let sdy1 = sb.1 - sa.1;
    let sdx2 = sp.0 - sa.0;
    let sdy2 = sp.1 - sa.1;
    let slen_ab = sdx1.hypot(sdy1);
    if slen_ab == 0.0 || !slen_ab.is_finite() {
        return false;
    }

    // Dot projection check: 0 <= (p - a) . (b - a) <= |b - a|^2 within ULP slack.
    let ux = sdx1 / slen_ab;
    let uy = sdy1 / slen_ab;
    let proj = sdx2 * ux + sdy2 * uy;
    let proj_slack = 16.0 * f64::EPSILON * slen_ab;
    if proj < -proj_slack || proj > slen_ab + proj_slack {
        return false;
    }

    let p1 = sdx1 * sdy2;
    let p2 = sdy1 * sdx2;
    let err_floor = sdx1.abs() * (sp.1.abs() + sa.1.abs())
        + sdy2.abs() * (sb.0.abs() + sa.0.abs())
        + sdy1.abs() * (sp.0.abs() + sa.0.abs())
        + sdx2.abs() * (sb.1.abs() + sa.1.abs());
    (p1 - p2).abs() <= 16.0 * f64::EPSILON * (p1.abs() + p2.abs() + err_floor)
}

/// Winding-number point-in-polygon test returning `true` for strictly interior and boundary points.
pub fn point_in_polygon_winding(poly: &[(f64, f64)], pt: (f64, f64)) -> AxiomResult<bool> {
    let n = poly.len();
    if n < 3 {
        return Err(inv_arg(
            "point_in_polygon_winding requires at least 3 vertices",
        ));
    }
    ensure_finite_points(poly, "non-finite polygon vertex in point_in_polygon_winding")?;
    if !pt.0.is_finite() || !pt.1.is_finite() {
        return Err(non_finite(
            0,
            "non-finite query point in point_in_polygon_winding",
        ));
    }

    let mut winding: i64 = 0;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if point_on_segment(a, b, pt) {
            return Ok(true);
        }
        if a.1 <= pt.1 {
            if b.1 > pt.1 && cross2d_orient(a, b, pt) > 0.0 {
                winding += 1;
            }
        } else if b.1 <= pt.1 && cross2d_orient(a, b, pt) < 0.0 {
            winding -= 1;
        }
    }

    Ok(winding != 0)
}

// ============================================================================
// 4. Sutherland-Hodgman Convex Polygon Clipping
// ============================================================================

fn clean_polygon_ring(ring: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(ring.len());
    for &p in ring {
        if let Some(&last) = out.last() {
            let scale = 1.0_f64
                .max(last.0.abs())
                .max(last.1.abs())
                .max(p.0.abs())
                .max(p.1.abs());
            if dist2d(last, p) <= 32.0 * f64::EPSILON * scale {
                continue;
            }
        }
        out.push(p);
    }
    while out.len() >= 2 {
        let first = out[0];
        let last = out[out.len() - 1];
        let scale = 1.0_f64
            .max(first.0.abs())
            .max(first.1.abs())
            .max(last.0.abs())
            .max(last.1.abs());
        if dist2d(first, last) <= 32.0 * f64::EPSILON * scale {
            out.pop();
        } else {
            break;
        }
    }
    out
}

#[inline]
fn unit_edge(a: (f64, f64), b: (f64, f64)) -> Option<(f64, f64)> {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len = dx.hypot(dy);
    if len.is_finite() && len > 0.0 {
        let ux = dx / len;
        let uy = dy / len;
        if ux.is_finite() && uy.is_finite() {
            return Some((ux, uy));
        }
    }
    let scale = a.0.abs().max(a.1.abs()).max(b.0.abs()).max(b.1.abs());
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let sdx = (b.0 / scale) - (a.0 / scale);
    let sdy = (b.1 / scale) - (a.1 / scale);
    let slen = sdx.hypot(sdy);
    if !slen.is_finite() || slen == 0.0 {
        return None;
    }
    Some((sdx / slen, sdy / slen))
}

#[inline]
fn scaled_diff(u: f64, v: f64, sc: f64) -> f64 {
    let d = u - v;
    if d.is_finite() {
        d / sc
    } else {
        (u / sc) - (v / sc)
    }
}

/// Clips `subject` polygon against a convex counter-clockwise `clip_ccw` polygon.
pub fn sutherland_hodgman_clip_convex(
    subject: &[(f64, f64)],
    clip_ccw: &[(f64, f64)],
) -> AxiomResult<Vec<(f64, f64)>> {
    if subject.len() < 3 {
        return Err(inv_arg(
            "sutherland_hodgman_clip_convex requires subject with >= 3 vertices",
        ));
    }
    if clip_ccw.len() < 3 {
        return Err(inv_arg(
            "sutherland_hodgman_clip_convex requires clip_ccw with >= 3 vertices",
        ));
    }
    ensure_finite_points(
        subject,
        "non-finite subject vertex in sutherland_hodgman_clip_convex",
    )?;
    ensure_finite_points(
        clip_ccw,
        "non-finite clip_ccw vertex in sutherland_hodgman_clip_convex",
    )?;

    // Reject explicit zero-length edges in raw `clip_ccw` and validate turns before stripping 0-deg collinear vertices.
    let mut clip: Vec<(f64, f64)> = clip_ccw.to_vec();
    for i in 0..clip.len() {
        if unit_edge(clip[i], clip[(i + 1) % clip.len()]).is_none() {
            return Err(inv_arg(
                "sutherland_hodgman_clip_convex clip_ccw contains zero-length edge",
            ));
        }
    }

    let turn_tol = 64.0 * f64::EPSILON;
    for i in 0..clip.len() {
        let prev = clip[(i + clip.len() - 1) % clip.len()];
        let curr = clip[i];
        let next = clip[(i + 1) % clip.len()];
        let u1 = unit_edge(prev, curr).ok_or_else(|| {
            inv_arg("sutherland_hodgman_clip_convex clip_ccw contains zero-length edge")
        })?;
        let u2 = unit_edge(curr, next).ok_or_else(|| {
            inv_arg("sutherland_hodgman_clip_convex clip_ccw contains zero-length edge")
        })?;
        let turn_unit = u1.0 * u2.1 - u1.1 * u2.0;
        let dot_unit = u1.0 * u2.0 + u1.1 * u2.1;
        if turn_unit < -turn_tol {
            return Err(inv_arg(
                "sutherland_hodgman_clip_convex requires convex CCW clip polygon",
            ));
        }
        if turn_unit.abs() <= turn_tol && dot_unit <= 0.0 {
            return Err(inv_arg(
                "sutherland_hodgman_clip_convex clip_ccw contains 180-degree edge reversal",
            ));
        }
    }

    // Strip redundant 0-degree collinear vertices (`|turn_unit| <= 64*EPS` and `dot_unit > 0`).
    loop {
        if clip.len() < 3 {
            return Err(inv_arg(
                "sutherland_hodgman_clip_convex clip_ccw degenerates to fewer than 3 non-collinear vertices",
            ));
        }
        let mut remove_idx = None;
        for i in 0..clip.len() {
            let prev = clip[(i + clip.len() - 1) % clip.len()];
            let curr = clip[i];
            let next = clip[(i + 1) % clip.len()];
            let u1 = unit_edge(prev, curr).ok_or_else(|| {
                inv_arg("sutherland_hodgman_clip_convex clip_ccw contains zero-length edge")
            })?;
            let u2 = unit_edge(curr, next).ok_or_else(|| {
                inv_arg("sutherland_hodgman_clip_convex clip_ccw contains zero-length edge")
            })?;
            let turn_unit = u1.0 * u2.1 - u1.1 * u2.0;
            let dot_unit = u1.0 * u2.0 + u1.1 * u2.1;
            if turn_unit < -turn_tol || (turn_unit.abs() <= turn_tol && dot_unit <= 0.0) {
                return Err(inv_arg(
                    "sutherland_hodgman_clip_convex requires convex CCW clip polygon",
                ));
            }
            if turn_unit.abs() <= turn_tol && dot_unit > 0.0 {
                remove_idx = Some(i);
                break;
            }
        }
        if let Some(idx) = remove_idx {
            clip.remove(idx);
        } else {
            break;
        }
    }

    let mut edges = Vec::with_capacity(clip.len());
    for i in 0..clip.len() {
        let u = unit_edge(clip[i], clip[(i + 1) % clip.len()]).ok_or_else(|| {
            inv_arg("sutherland_hodgman_clip_convex clip_ccw contains zero-length edge")
        })?;
        edges.push(u);
    }

    let mut total_turn = 0.0_f64;
    for i in 0..clip.len() {
        let u1 = edges[(i + clip.len() - 1) % clip.len()];
        let u2 = edges[i];
        let turn_unit = u1.0 * u2.1 - u1.1 * u2.0;
        let dot_unit = u1.0 * u2.0 + u1.1 * u2.1;
        if turn_unit < -turn_tol || (turn_unit.abs() <= turn_tol && dot_unit <= 0.0) {
            return Err(inv_arg(
                "sutherland_hodgman_clip_convex requires convex CCW clip polygon",
            ));
        }
        total_turn += turn_unit.atan2(dot_unit);
    }
    let two_pi = 2.0 * core::f64::consts::PI;
    if !total_turn.is_finite() || (total_turn - two_pi).abs() > 1e-6 {
        return Err(inv_arg(
            "sutherland_hodgman_clip_convex requires simple convex CCW clip polygon (winding number 1)",
        ));
    }

    let mut output = clean_polygon_ring(subject);
    if output.len() < 3 {
        return Ok(Vec::new());
    }

    for (i, &u_ab) in edges.iter().enumerate() {
        let a = clip[i];
        let b = clip[(i + 1) % clip.len()];
        let input = output;
        if input.is_empty() {
            return Ok(Vec::new());
        }
        let mut next_poly = Vec::with_capacity(input.len() + 2);
        let mut s = input[input.len() - 1];
        let mut s_in = cross2d_orient(a, b, s) >= 0.0;

        for &e in &input {
            let e_in = cross2d_orient(a, b, e) >= 0.0;
            if s_in && e_in {
                next_poly.push(e);
            } else if s_in != e_in {
                let sc = a
                    .0
                    .abs()
                    .max(a.1.abs())
                    .max(b.0.abs())
                    .max(b.1.abs())
                    .max(s.0.abs())
                    .max(s.1.abs())
                    .max(e.0.abs())
                    .max(e.1.abs())
                    .max(1.0);
                let d_s = u_ab.0 * scaled_diff(s.1, a.1, sc) - u_ab.1 * scaled_diff(s.0, a.0, sc);
                let d_e = u_ab.0 * scaled_diff(e.1, a.1, sc) - u_ab.1 * scaled_diff(e.0, a.0, sc);
                let ad_s = d_s.abs();
                let ad_e = d_e.abs();
                let denom = ad_s + ad_e;
                let (ix, iy) = if denom > 0.0 && denom.is_finite() {
                    let t = (ad_s / denom).clamp(0.0, 1.0);
                    let one_minus_t = if t < 0.5 {
                        1.0 - t
                    } else {
                        (ad_e / denom).clamp(0.0, 1.0)
                    };
                    let mut rx = (one_minus_t * s.0 + t * e.0).clamp(s.0.min(e.0), s.0.max(e.0));
                    let mut ry = (one_minus_t * s.1 + t * e.1).clamp(s.1.min(e.1), s.1.max(e.1));
                    let nx = -u_ab.1;
                    let ny = u_ab.0;
                    let dxm = rx - a.0;
                    let dym = ry - a.1;
                    if dxm.is_finite() && dym.is_finite() {
                        let dn = dxm * nx + dym * ny;
                        if dn.is_finite() {
                            let cx = rx - dn * nx;
                            let cy = ry - dn * ny;
                            if cx.is_finite() && cy.is_finite() {
                                rx = cx.clamp(s.0.min(e.0), s.0.max(e.0));
                                ry = cy.clamp(s.1.min(e.1), s.1.max(e.1));
                            }
                        }
                    }
                    (rx, ry)
                } else {
                    (0.5 * s.0 + 0.5 * e.0, 0.5 * s.1 + 0.5 * e.1)
                };
                next_poly.push((ix, iy));
                if e_in {
                    next_poly.push(e);
                }
            }
            s = e;
            s_in = e_in;
        }

        ensure_finite_points(
            &next_poly,
            "non-finite intersection vertex in sutherland_hodgman_clip_convex",
        )?;
        output = clean_polygon_ring(&next_poly);
        if output.len() < 3 {
            return Ok(Vec::new());
        }
    }

    Ok(output)
}

// ============================================================================
// 5. Iterative Ramer-Douglas-Peucker Polyline Simplification
// ============================================================================

#[inline]
fn point_to_segment_dist(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len = dx.hypot(dy);
    if len == 0.0 || !len.is_finite() {
        if !len.is_finite() {
            let scale = a
                .0
                .abs()
                .max(a.1.abs())
                .max(b.0.abs())
                .max(b.1.abs())
                .max(p.0.abs())
                .max(p.1.abs());
            if scale == 0.0 {
                return 0.0;
            }
            let inv = 1.0 / scale;
            let sdx = b.0 * inv - a.0 * inv;
            let sdy = b.1 * inv - a.1 * inv;
            let slen2 = sdx * sdx + sdy * sdy;
            if slen2 == 0.0 {
                return ((p.0 * inv - a.0 * inv).hypot(p.1 * inv - a.1 * inv)) * scale;
            }
            let spx = p.0 * inv - a.0 * inv;
            let spy = p.1 * inv - a.1 * inv;
            let t = ((spx * sdx + spy * sdy) / slen2).clamp(0.0, 1.0);
            let proj_x = (a.0 * inv) + t * sdx;
            let proj_y = (a.1 * inv) + t * sdy;
            return ((p.0 * inv - proj_x).hypot(p.1 * inv - proj_y)) * scale;
        }
        return dist2d(p, a);
    }

    let ux = dx / len;
    let uy = dy / len;
    let px = p.0 - a.0;
    let py = p.1 - a.1;
    let proj = px * ux + py * uy;
    if proj <= 0.0 {
        dist2d(p, a)
    } else if proj >= len {
        dist2d(p, b)
    } else {
        (px * uy - py * ux).abs()
    }
}

/// Iterative explicit-stack Ramer-Douglas-Peucker polyline simplification.
pub fn rdp_simplify_polyline(points: &[(f64, f64)], epsilon: f64) -> AxiomResult<Vec<(f64, f64)>> {
    let n = points.len();
    if n < 2 {
        return Err(inv_arg("rdp_simplify_polyline requires at least 2 points"));
    }
    if !epsilon.is_finite() {
        return Err(non_finite(
            0,
            "non-finite epsilon in rdp_simplify_polyline",
        ));
    }
    if epsilon < 0.0 {
        return Err(inv_arg("rdp_simplify_polyline requires epsilon >= 0.0"));
    }
    ensure_finite_points(points, "non-finite point in rdp_simplify_polyline")?;

    if n == 2 {
        return Ok(points.to_vec());
    }

    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;

    let mut stack: Vec<(usize, usize)> = vec![(0, n - 1)];
    while let Some((start, end)) = stack.pop() {
        if end <= start + 1 {
            continue;
        }
        let a = points[start];
        let b = points[end];
        let mut max_dist = -1.0_f64;
        let mut max_idx = start;

        for (i, &pt) in points.iter().enumerate().take(end).skip(start + 1) {
            let d = point_to_segment_dist(pt, a, b);
            if !d.is_finite() {
                return Err(non_finite(i, "distance overflow in rdp_simplify_polyline"));
            }
            if d > max_dist {
                max_dist = d;
                max_idx = i;
            }
        }

        if max_dist > epsilon {
            keep[max_idx] = true;
            stack.push((max_idx, end));
            stack.push((start, max_idx));
        }
    }

    let simplified: Vec<(f64, f64)> = points
        .iter()
        .zip(&keep)
        .filter_map(|(&pt, &k)| if k { Some(pt) } else { None })
        .collect();
    Ok(simplified)
}

// ============================================================================
// 6. 2D Balanced KD-Tree (Iterative Build, Nearest & Radius Search)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct KdNode {
    pt: (f64, f64),
    orig_idx: usize,
    axis: u8,
    left: Option<usize>,
    right: Option<usize>,
}

/// Balanced 2D spatial KD-Tree supporting exact nearest-neighbor and Euclidean radius queries.
#[derive(Debug, Clone)]
pub struct KdTree2D {
    nodes: Vec<KdNode>,
    root: usize,
}

impl KdTree2D {
    /// Builds a balanced `KdTree2D` iteratively using median partitioning.
    pub fn build(points: &[(f64, f64)]) -> AxiomResult<Self> {
        let n = points.len();
        if n == 0 {
            return Err(inv_arg("KdTree2D::build requires non-empty points"));
        }
        ensure_finite_points(points, "non-finite point in KdTree2D::build")?;

        let mut items: Vec<(usize, (f64, f64))> = points
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| (i, (canonical_zero(x), canonical_zero(y))))
            .collect();

        let dummy = KdNode {
            pt: (0.0, 0.0),
            orig_idx: 0,
            axis: 0,
            left: None,
            right: None,
        };
        let mut nodes = vec![dummy; n];
        let root = n / 2;

        let mut stack: Vec<(usize, usize, u8)> = vec![(0, n, 0)];
        while let Some((l, r, depth)) = stack.pop() {
            let mid = l + (r - l) / 2;
            // Choose axis by wider bounding-box spread (falling back to depth & 1).
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for &(_, (x, y)) in &items[l..r] {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
            let spread_x = max_x - min_x;
            let spread_y = max_y - min_y;
            let axis = if spread_x.is_finite() && spread_y.is_finite() {
                u8::from(spread_y > spread_x)
            } else {
                depth & 1
            };

            let rel_mid = mid - l;
            items[l..r].select_nth_unstable_by(rel_mid, |a, b| {
                if axis == 0 {
                    a.1 .0
                        .total_cmp(&b.1 .0)
                        .then_with(|| a.1 .1.total_cmp(&b.1 .1))
                        .then_with(|| a.0.cmp(&b.0))
                } else {
                    a.1 .1
                        .total_cmp(&b.1 .1)
                        .then_with(|| a.1 .0.total_cmp(&b.1 .0))
                        .then_with(|| a.0.cmp(&b.0))
                }
            });

            let (orig_idx, pt) = items[mid];
            let left = if l < mid {
                let left_mid = l + (mid - l) / 2;
                stack.push((l, mid, depth.wrapping_add(1)));
                Some(left_mid)
            } else {
                None
            };
            let right = if mid + 1 < r {
                let right_mid = (mid + 1) + (r - (mid + 1)) / 2;
                stack.push((mid + 1, r, depth.wrapping_add(1)));
                Some(right_mid)
            } else {
                None
            };

            nodes[mid] = KdNode {
                pt,
                orig_idx,
                axis,
                left,
                right,
            };
        }

        Ok(Self { nodes, root })
    }

    /// Finds the nearest neighbor `(original_index, point, euclidean_dist)` to `query`.
    pub fn nearest(&self, query: (f64, f64)) -> AxiomResult<(usize, (f64, f64), f64)> {
        if !query.0.is_finite() || !query.1.is_finite() {
            return Err(non_finite(0, "non-finite query in KdTree2D::nearest"));
        }

        let mut best_idx = usize::MAX;
        let mut best_pt = (0.0, 0.0);
        let mut best_dist = f64::INFINITY;

        // Stack holds `(node_idx, lower_bound_plane_dist)`.
        let mut stack: Vec<(usize, f64)> = vec![(self.root, 0.0)];
        while let Some((node_idx, plane_lb)) = stack.pop() {
            if plane_lb > best_dist {
                continue;
            }
            let node = self.nodes[node_idx];
            let d = dist2d(node.pt, query);
            if d.is_nan() {
                return Err(non_finite(
                    node.orig_idx,
                    "NaN distance in KdTree2D::nearest",
                ));
            }
            if d.is_finite() && (d < best_dist || (d == best_dist && node.orig_idx < best_idx)) {
                best_dist = d;
                best_idx = node.orig_idx;
                best_pt = node.pt;
            }

            let q_coord = if node.axis == 0 { query.0 } else { query.1 };
            let n_coord = if node.axis == 0 { node.pt.0 } else { node.pt.1 };
            let plane_dist = (q_coord - n_coord).abs();
            let (near, far) = if q_coord <= n_coord {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };

            if let Some(far_idx) = far {
                if plane_dist <= best_dist {
                    stack.push((far_idx, plane_dist));
                }
            }
            if let Some(near_idx) = near {
                stack.push((near_idx, 0.0));
            }
        }

        if !best_dist.is_finite() || best_idx == usize::MAX {
            return Err(non_finite(
                0,
                "nearest neighbor distance overflow in KdTree2D::nearest",
            ));
        }

        Ok((best_idx, best_pt, best_dist))
    }

    /// Returns sorted original indices of all points with Euclidean distance `<= radius` from `query`.
    pub fn radius_search(&self, query: (f64, f64), radius: f64) -> AxiomResult<Vec<usize>> {
        if !query.0.is_finite() || !query.1.is_finite() {
            return Err(non_finite(0, "non-finite query in KdTree2D::radius_search"));
        }
        if !radius.is_finite() {
            return Err(non_finite(
                0,
                "non-finite radius in KdTree2D::radius_search",
            ));
        }
        if radius < 0.0 {
            return Err(inv_arg("KdTree2D::radius_search requires radius >= 0.0"));
        }

        let mut hits = Vec::new();
        let mut stack = vec![self.root];
        let slack = 4.0 * f64::EPSILON * radius;

        while let Some(node_idx) = stack.pop() {
            let node = self.nodes[node_idx];
            let d = dist2d(node.pt, query);
            if d.is_nan() {
                return Err(non_finite(
                    node.orig_idx,
                    "NaN distance in KdTree2D::radius_search",
                ));
            }
            if d <= radius {
                hits.push(node.orig_idx);
            }

            let q_coord = if node.axis == 0 { query.0 } else { query.1 };
            let n_coord = if node.axis == 0 { node.pt.0 } else { node.pt.1 };

            if let Some(left_idx) = node.left {
                if !(q_coord > n_coord && (q_coord - n_coord) > radius + slack) {
                    stack.push(left_idx);
                }
            }
            if let Some(right_idx) = node.right {
                if !(q_coord < n_coord && (n_coord - q_coord) > radius + slack) {
                    stack.push(right_idx);
                }
            }
        }

        hits.sort_unstable();
        Ok(hits)
    }
}

// ============================================================================
// 7. Voronoi Nearest-Cell + Shepard Inverse-Distance Weighting (IDW)
// ============================================================================

/// Computes nearest Voronoi cell indices and Shepard Inverse-Distance Weighted (IDW)
/// interpolated values for `queries` over scattered 2D `sites`.
pub fn voronoi_idw_natural_interp(
    sites: &[(f64, f64)],
    values: &[f64],
    queries: &[(f64, f64)],
    power: f64,
) -> AxiomResult<(Vec<usize>, Vec<f64>)> {
    if sites.is_empty() {
        return Err(inv_arg(
            "voronoi_idw_natural_interp requires non-empty sites",
        ));
    }
    if queries.is_empty() {
        return Err(inv_arg(
            "voronoi_idw_natural_interp requires non-empty queries",
        ));
    }
    if sites.len() != values.len() {
        return Err(inv_arg(
            "voronoi_idw_natural_interp requires sites.len() == values.len()",
        ));
    }
    if !power.is_finite() {
        return Err(non_finite(
            0,
            "non-finite power in voronoi_idw_natural_interp",
        ));
    }
    if power <= 0.0 {
        return Err(inv_arg("voronoi_idw_natural_interp requires power > 0.0"));
    }
    ensure_finite_points(sites, "non-finite site in voronoi_idw_natural_interp")?;
    ensure_finite_slice(values, "non-finite value in voronoi_idw_natural_interp")?;
    ensure_finite_points(queries, "non-finite query in voronoi_idw_natural_interp")?;

    let mut max_coord = 0.0_f64;
    for &(x, y) in sites.iter().chain(queries.iter()) {
        max_coord = max_coord.max(x.abs()).max(y.abs());
    }
    let use_quarter_scale = max_coord > 1e300;
    let use_subnorm_boost = max_coord > 0.0 && max_coord < 1e-290;

    let m = sites.len();
    let mut cell_indices = Vec::with_capacity(queries.len());
    let mut interp_values = Vec::with_capacity(queries.len());
    let mut dists = vec![0.0_f64; m];

    for (q_idx, &q) in queries.iter().enumerate() {
        let mut nearest_idx = 0usize;
        let mut min_dist = f64::INFINITY;
        let mut zero_mean = 0.0_f64;
        let mut zero_cnt = 0usize;

        for (i, &s) in sites.iter().enumerate() {
            let d = if use_quarter_scale {
                let raw_dx = q.0 - s.0;
                let dx = if raw_dx.is_finite() {
                    0.25 * raw_dx
                } else {
                    0.25 * q.0 - 0.25 * s.0
                };
                let raw_dy = q.1 - s.1;
                let dy = if raw_dy.is_finite() {
                    0.25 * raw_dy
                } else {
                    0.25 * q.1 - 0.25 * s.1
                };
                dx.hypot(dy)
            } else if use_subnorm_boost {
                const BOOST: f64 = 1_267_650_600_228_229_401_496_703_205_376.0; // 2^100
                ((q.0 * BOOST) - (s.0 * BOOST)).hypot((q.1 * BOOST) - (s.1 * BOOST))
            } else {
                dist2d(q, s)
            };
            if !d.is_finite() {
                return Err(non_finite(
                    q_idx,
                    "distance overflow in voronoi_idw_natural_interp",
                ));
            }
            dists[i] = d;
            if d < min_dist {
                min_dist = d;
                nearest_idx = i;
            }
            if d == 0.0 {
                zero_cnt += 1;
                let nf = zero_cnt as f64;
                let diff = values[i] - zero_mean;
                zero_mean = if diff.is_finite() {
                    zero_mean + diff / nf
                } else {
                    ((nf - 1.0) / nf) * zero_mean + values[i] / nf
                };
            }
        }

        cell_indices.push(nearest_idx);

        let val = if zero_cnt > 0 {
            zero_mean
        } else {
            // Factor out min_dist^(-power): relative weights (min_dist / d_i)^power lie in [0, 1]
            // with w_{nearest} == 1.0, accumulated via West's weighted Welford online mean.
            let mut cum_w = 0.0_f64;
            let mut mean = 0.0_f64;
            for (&d, &v) in dists.iter().zip(values) {
                let w = (min_dist / d).powf(power);
                if w > 0.0 {
                    cum_w += w;
                    let diff = v - mean;
                    mean = if diff.is_finite() {
                        mean + (w / cum_w) * diff
                    } else {
                        ((cum_w - w) / cum_w) * mean + (w / cum_w) * v
                    };
                }
            }
            mean
        };

        if !val.is_finite() {
            return Err(non_finite(
                q_idx,
                "non-finite interpolated value in voronoi_idw_natural_interp",
            ));
        }
        interp_values.push(val);
    }

    Ok((cell_indices, interp_values))
}

// ============================================================================
// 8. FenwickTreeF64 (Binary Indexed Tree) & SegmentTreeMinMax
// ============================================================================

/// 1D Binary Indexed Tree (Fenwick Tree) over `f64` backed by `DoubleDouble` nodes and LCA range traversal.
#[derive(Debug, Clone)]
pub struct FenwickTreeF64 {
    n: usize,
    bit: Vec<DoubleDouble>,
}

impl FenwickTreeF64 {
    /// Creates a zero-initialized Fenwick tree of length `n` (`0 < n <= 16_000_000`).
    pub fn new(n: usize) -> AxiomResult<Self> {
        if n == 0 || n > MAX_FENWICK_LEN {
            return Err(inv_arg("FenwickTreeF64::new requires 0 < n <= 16_000_000"));
        }
        Ok(Self {
            n,
            bit: vec![DoubleDouble::from_f64(0.0); n + 1],
        })
    }

    /// Adds `delta` to 0-based index `idx` (`0 <= idx < n`).
    pub fn add(&mut self, idx: usize, delta: f64) -> AxiomResult<()> {
        if idx >= self.n {
            return Err(inv_arg("FenwickTreeF64::add index out of bounds"));
        }
        if !delta.is_finite() {
            return Err(non_finite(idx, "non-finite delta in FenwickTreeF64::add"));
        }

        let d_dd = DoubleDouble::from_f64(delta);
        let mut i = idx + 1;
        while i <= self.n {
            self.bit[i] = self.bit[i].add_dd(d_dd);
            i += i & i.wrapping_neg();
        }
        Ok(())
    }

    /// Computes prefix sum over the first `len` elements `[0, len)` (`0 <= len <= n`).
    pub fn prefix_sum(&self, len: usize) -> AxiomResult<f64> {
        if len > self.n {
            return Err(inv_arg("FenwickTreeF64::prefix_sum len out of bounds"));
        }
        let mut acc = DoubleDouble::from_f64(0.0);
        let mut i = len;
        while i > 0 {
            acc = acc.add_dd(self.bit[i]);
            i &= i - 1;
        }
        let sum = acc.to_f64();
        if !sum.is_finite() {
            return Err(non_finite(
                len,
                "non-finite sum in FenwickTreeF64::prefix_sum",
            ));
        }
        Ok(sum)
    }

    /// Computes range sum over half-open interval `[l, r)` (`0 <= l <= r <= n`)
    /// by traversing `r` and `l` only down to their BIT lowest common ancestor (LCA).
    pub fn range_sum(&self, l: usize, r: usize) -> AxiomResult<f64> {
        if l > r || r > self.n {
            return Err(inv_arg("FenwickTreeF64::range_sum invalid range"));
        }
        if l == r {
            return Ok(0.0);
        }
        let mut acc = DoubleDouble::from_f64(0.0);
        let mut ir = r;
        let mut il = l;
        while ir != il {
            if ir > il {
                acc = acc.add_dd(self.bit[ir]);
                ir &= ir - 1;
            } else {
                let neg = DoubleDouble {
                    hi: -self.bit[il].hi,
                    lo: -self.bit[il].lo,
                };
                acc = acc.add_dd(neg);
                il &= il - 1;
            }
        }
        let diff = acc.to_f64();
        if !diff.is_finite() {
            return Err(non_finite(
                l,
                "non-finite range difference in FenwickTreeF64::range_sum",
            ));
        }
        Ok(diff)
    }
}

/// Iterative bottom-up Segment Tree supporting point updates and `(min, max)` queries on `[l, r)`.
#[derive(Debug, Clone)]
pub struct SegmentTreeMinMax {
    n: usize,
    min_tree: Vec<f64>,
    max_tree: Vec<f64>,
}

impl SegmentTreeMinMax {
    /// Builds a `SegmentTreeMinMax` over a non-empty slice of finite `f64` values.
    pub fn build(values: &[f64]) -> AxiomResult<Self> {
        let n = values.len();
        if n == 0 || n > MAX_SEGTREE_LEN {
            return Err(inv_arg(
                "SegmentTreeMinMax::build requires 0 < values.len() <= 16_000_000",
            ));
        }
        ensure_finite_slice(values, "non-finite value in SegmentTreeMinMax::build")?;

        let size = n
            .checked_mul(2)
            .ok_or_else(|| inv_arg("SegmentTreeMinMax size overflow"))?;
        let mut min_tree = vec![f64::INFINITY; size];
        let mut max_tree = vec![f64::NEG_INFINITY; size];

        min_tree[n..(2 * n)].copy_from_slice(values);
        max_tree[n..(2 * n)].copy_from_slice(values);

        for i in (1..n).rev() {
            min_tree[i] = min_tree[2 * i].min(min_tree[2 * i + 1]);
            max_tree[i] = max_tree[2 * i].max(max_tree[2 * i + 1]);
        }

        Ok(Self {
            n,
            min_tree,
            max_tree,
        })
    }

    /// Point-updates index `idx` to `val` in $O(\log N)$ time.
    pub fn update(&mut self, idx: usize, val: f64) -> AxiomResult<()> {
        if idx >= self.n {
            return Err(inv_arg("SegmentTreeMinMax::update index out of bounds"));
        }
        if !val.is_finite() {
            return Err(non_finite(
                idx,
                "non-finite value in SegmentTreeMinMax::update",
            ));
        }

        let mut p = self.n + idx;
        self.min_tree[p] = val;
        self.max_tree[p] = val;
        while p > 1 {
            p >>= 1;
            self.min_tree[p] = self.min_tree[2 * p].min(self.min_tree[2 * p + 1]);
            self.max_tree[p] = self.max_tree[2 * p].max(self.max_tree[2 * p + 1]);
        }
        Ok(())
    }

    /// Queries `(min, max)` over half-open interval `[l, r)` (`0 <= l < r <= n`).
    pub fn range_min_max(&self, l: usize, r: usize) -> AxiomResult<(f64, f64)> {
        if l >= r || r > self.n {
            return Err(inv_arg(
                "SegmentTreeMinMax::range_min_max requires l < r <= n",
            ));
        }
        let mut left = self.n + l;
        let mut right = self.n + r;
        let mut cur_min = f64::INFINITY;
        let mut cur_max = f64::NEG_INFINITY;

        while left < right {
            if (left & 1) == 1 {
                cur_min = cur_min.min(self.min_tree[left]);
                cur_max = cur_max.max(self.max_tree[left]);
                left += 1;
            }
            if (right & 1) == 1 {
                right -= 1;
                cur_min = cur_min.min(self.min_tree[right]);
                cur_max = cur_max.max(self.max_tree[right]);
            }
            left >>= 1;
            right >>= 1;
        }

        Ok((cur_min, cur_max))
    }
}

// ============================================================================
// 9. Prefix-Doubling Suffix Array & Kasai O(N) LCP Array
// ============================================================================

/// Builds the Suffix Array and Kasai's $O(N)$ Longest Common Prefix (LCP) array.
///
/// `lcp.len() == data.len()`, `lcp[0] = 0`, and `lcp[i] = LCP(sa[i - 1], sa[i])` for `i >= 1`.
pub fn suffix_array_and_kasai_lcp(data: &[u8]) -> AxiomResult<(Vec<usize>, Vec<usize>)> {
    let n = data.len();
    if n == 0 {
        return Err(inv_arg(
            "suffix_array_and_kasai_lcp requires non-empty input",
        ));
    }
    if n > MAX_SA_LEN {
        return Err(inv_arg(
            "suffix_array_and_kasai_lcp input exceeds 32_000_000 byte limit",
        ));
    }
    if n == 1 {
        return Ok((vec![0], vec![0]));
    }

    let mut sa: Vec<usize> = (0..n).collect();
    let mut rank: Vec<isize> = data.iter().map(|&b| b as isize).collect();
    let mut tmp = vec![0isize; n];

    let mut k = 1usize;
    while k < n {
        sa.sort_unstable_by(|&a, &b| {
            let ra2 = if a + k < n { rank[a + k] } else { -1 };
            let rb2 = if b + k < n { rank[b + k] } else { -1 };
            (rank[a], ra2).cmp(&(rank[b], rb2))
        });

        tmp[sa[0]] = 0;
        for i in 1..n {
            let prev = sa[i - 1];
            let curr = sa[i];
            let rp2 = if prev + k < n { rank[prev + k] } else { -1 };
            let rc2 = if curr + k < n { rank[curr + k] } else { -1 };
            let diff = (rank[prev], rp2) != (rank[curr], rc2);
            tmp[curr] = tmp[prev] + isize::from(diff);
        }
        core::mem::swap(&mut rank, &mut tmp);

        if rank[sa[n - 1]] as usize == n - 1 {
            break;
        }
        match k.checked_shl(1) {
            Some(next_k) => k = next_k,
            None => break,
        }
    }

    let mut inv_sa = vec![0usize; n];
    for (r, &pos) in sa.iter().enumerate() {
        inv_sa[pos] = r;
    }

    let mut lcp = vec![0usize; n];
    let mut h = 0usize;
    for (i, &r) in inv_sa.iter().enumerate() {
        if r > 0 {
            let j = sa[r - 1];
            while i + h < n && j + h < n && data[i + h] == data[j + h] {
                h += 1;
            }
            lcp[r] = h;
            h = h.saturating_sub(1);
        } else {
            h = 0;
        }
    }

    Ok((sa, lcp))
}

// ============================================================================
// 10. Burrows-Wheeler Transform (Cyclic Rotation) + Run-Length Encoding
// ============================================================================

/// Encodes `data` via exact cyclic-rotation Burrows-Wheeler Transform followed by Run-Length Encoding.
///
/// Returns `(primary_idx, runs)` where `primary_idx` is the sorted row index of the unshifted string.
pub fn bwt_rle_encode(data: &[u8]) -> AxiomResult<(usize, Vec<(u8, usize)>)> {
    let n = data.len();
    if n == 0 {
        return Err(inv_arg("bwt_rle_encode requires non-empty input"));
    }
    if n > MAX_BWT_LEN {
        return Err(inv_arg(
            "bwt_rle_encode input exceeds 16_000_000 byte limit",
        ));
    }
    if n == 1 {
        return Ok((0, vec![(data[0], 1)]));
    }

    // Cyclic prefix-doubling sorts all N cyclic rotations in O(N log^2 N) worst-case time.
    let mut rot: Vec<usize> = (0..n).collect();
    let mut rank: Vec<usize> = data.iter().map(|&b| b as usize).collect();
    let mut tmp = vec![0usize; n];

    let mut k = 1usize;
    while k < n {
        rot.sort_by(|&a, &b| {
            let ka = (rank[a], rank[(a + k) % n]);
            let kb = (rank[b], rank[(b + k) % n]);
            ka.cmp(&kb)
        });

        tmp[rot[0]] = 0;
        for i in 1..n {
            let prev = rot[i - 1];
            let curr = rot[i];
            let same = rank[prev] == rank[curr] && rank[(prev + k) % n] == rank[(curr + k) % n];
            tmp[curr] = tmp[prev] + usize::from(!same);
        }
        core::mem::swap(&mut rank, &mut tmp);

        if rank[rot[n - 1]] == n - 1 {
            break;
        }
        match k.checked_shl(1) {
            Some(next_k) => k = next_k,
            None => break,
        }
    }

    // Deterministic tie-breaking by original rotation start index preserves LF-mapping on periodic data.
    rot.sort_unstable_by(|&a, &b| {
        if rank[a] != rank[b] {
            rank[a].cmp(&rank[b])
        } else {
            a.cmp(&b)
        }
    });

    let mut primary_idx = 0usize;
    let mut runs: Vec<(u8, usize)> = Vec::new();
    for (row, &start) in rot.iter().enumerate() {
        if start == 0 {
            primary_idx = row;
        }
        let last_byte = data[(start + n - 1) % n];
        if let Some(last_run) = runs.last_mut() {
            if last_run.0 == last_byte {
                last_run.1 += 1;
                continue;
            }
        }
        runs.push((last_byte, 1));
    }

    Ok((primary_idx, runs))
}

/// Decodes `(primary_idx, runs)` via RLE expansion and exact LF-mapping BWT inversion.
pub fn bwt_rle_decode(primary_idx: usize, runs: &[(u8, usize)]) -> AxiomResult<Vec<u8>> {
    if runs.is_empty() {
        return Err(inv_arg("bwt_rle_decode requires non-empty runs"));
    }

    let mut n = 0usize;
    for &(_, count) in runs {
        if count == 0 {
            return Err(inv_arg("bwt_rle_decode run length must be >= 1"));
        }
        n = n
            .checked_add(count)
            .filter(|&tot| tot <= MAX_BWT_LEN)
            .ok_or_else(|| inv_arg("bwt_rle_decode decoded size exceeds 16_000_000 limit"))?;
    }
    if primary_idx >= n {
        return Err(inv_arg("bwt_rle_decode primary_idx out of bounds"));
    }

    let mut l_col = Vec::with_capacity(n);
    let mut counts = [0usize; 256];
    for &(byte, count) in runs {
        counts[byte as usize] += count;
        l_col.resize(l_col.len() + count, byte);
    }

    let mut starts = [0usize; 256];
    let mut acc = 0usize;
    for (c, &cnt) in counts.iter().enumerate() {
        starts[c] = acc;
        acc += cnt;
    }

    let mut lf = Vec::with_capacity(n);
    for &b in &l_col {
        let slot = &mut starts[b as usize];
        lf.push(*slot);
        *slot += 1;
    }

    let mut out = vec![0u8; n];
    let mut row = primary_idx;
    let mut cycle_len = 0usize;
    for step in 0..n {
        let pos = n - 1 - step;
        out[pos] = l_col[row];
        row = lf[row];
        if cycle_len == 0 && row == primary_idx {
            cycle_len = step + 1;
        }
    }

    if row != primary_idx || cycle_len == 0 {
        return Err(inv_arg(
            "bwt_rle_decode invalid BWT column: LF walk does not close at primary_idx",
        ));
    }
    if cycle_len < n {
        let k = n / cycle_len;
        if !n.is_multiple_of(cycle_len) || !primary_idx.is_multiple_of(k) {
            return Err(inv_arg(
                "bwt_rle_decode invalid BWT column: disconnected LF cycles or unaligned periodic primary_idx",
            ));
        }
        for block in l_col.chunks_exact(k) {
            let b0 = block[0];
            if block.iter().any(|&b| b != b0) {
                return Err(inv_arg(
                    "bwt_rle_decode invalid periodic BWT block structure",
                ));
            }
        }
    }

    Ok(out)
}

// ============================================================================
// 11. BloomFilter (Kirsch-Mitzenmacher) & HyperLogLog (SplitMix64 + LC)
// ============================================================================

#[inline]
fn bloom_hash_pair(key: &[u8]) -> (u64, u64) {
    let mut h1: u64 = 0xCBF2_9CE4_8422_2325;
    let mut h2: u64 = 0x8422_2325_CBF2_9CE4 ^ (key.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for (i, &b) in key.iter().enumerate() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01B3);
        h2 ^= (b as u64).wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
        h2 = h2.rotate_left(5).wrapping_mul(0x0000_0100_0000_01B3);
    }
    let f1 = splitmix64(h1 ^ (key.len() as u64));
    let f2 = splitmix64(h2) | 1;
    (f1, f2)
}

/// Bit-packed Bloom filter using Kirsch-Mitzenmacher double hashing over two independent
/// 64-bit FNV-1a + SplitMix64 hashes.
#[derive(Debug, Clone)]
pub struct BloomFilter {
    num_bits: usize,
    num_hashes: usize,
    words: Vec<u64>,
}

impl BloomFilter {
    /// Creates a `BloomFilter` with `0 < num_bits <= 64_000_000` and `0 < num_hashes <= 32`.
    pub fn new(num_bits: usize, num_hashes: usize) -> AxiomResult<Self> {
        if num_bits == 0 || num_bits > MAX_BLOOM_BITS {
            return Err(inv_arg(
                "BloomFilter::new requires 0 < num_bits <= 64_000_000",
            ));
        }
        if num_hashes == 0 || num_hashes > MAX_BLOOM_HASHES {
            return Err(inv_arg("BloomFilter::new requires 0 < num_hashes <= 32"));
        }
        let num_words = num_bits.div_ceil(64);
        Ok(Self {
            num_bits,
            num_hashes,
            words: vec![0u64; num_words],
        })
    }

    /// Inserts `key` into the Bloom filter.
    pub fn insert(&mut self, key: &[u8]) {
        let (h1, h2) = bloom_hash_pair(key);
        let m = self.num_bits as u64;
        for i in 0..(self.num_hashes as u64) {
            let bit = (h1.wrapping_add(i.wrapping_mul(h2)) % m) as usize;
            self.words[bit >> 6] |= 1u64 << (bit & 63);
        }
    }

    /// Tests whether `key` may have been inserted (zero false negatives).
    pub fn may_contain(&self, key: &[u8]) -> bool {
        let (h1, h2) = bloom_hash_pair(key);
        let m = self.num_bits as u64;
        for i in 0..(self.num_hashes as u64) {
            let bit = (h1.wrapping_add(i.wrapping_mul(h2)) % m) as usize;
            if (self.words[bit >> 6] & (1u64 << (bit & 63))) == 0 {
                return false;
            }
        }
        true
    }
}

/// Cardinality estimator using Flajolet's HyperLogLog with SplitMix64 hashing
/// and LinearCounting small-range bias correction.
#[derive(Debug, Clone)]
pub struct HyperLogLog {
    p: u8,
    registers: Vec<u8>,
}

impl HyperLogLog {
    /// Creates a new `HyperLogLog` sketch with precision `p` in `4..=16` (`2^p` registers).
    pub fn new(precision_p: u8) -> AxiomResult<Self> {
        if !(4..=16).contains(&precision_p) {
            return Err(inv_arg("HyperLogLog::new requires precision_p in 4..=16"));
        }
        let m = 1usize << precision_p;
        Ok(Self {
            p: precision_p,
            registers: vec![0u8; m],
        })
    }

    /// Records a 64-bit item into the HyperLogLog registers.
    pub fn add(&mut self, item: u64) {
        let h = splitmix64(item);
        let p = self.p;
        let idx = (h >> (64 - p)) as usize;
        // Shift out top p bits and place sentinel 1-bit at position (p - 1) so rho <= (64 - p) + 1.
        let w = (h << p) | (1u64 << (p - 1));
        let rho = (w.leading_zeros() as u8) + 1;
        if rho > self.registers[idx] {
            self.registers[idx] = rho;
        }
    }

    /// Estimates distinct cardinality using harmonic mean + LinearCounting small-range correction.
    pub fn estimate(&self) -> f64 {
        let m = self.registers.len();
        let mf = m as f64;
        let alpha_m = match m {
            16 => 0.673,
            32 => 0.697,
            64 => 0.709,
            _ => 0.7213 / (1.0 + 1.079 / mf),
        };

        let mut sum_inv = 0.0_f64;
        let mut zero_regs = 0usize;
        for &r in &self.registers {
            if r == 0 {
                zero_regs += 1;
            }
            // Exact IEEE-754 power 2^(-r) for 0 <= r <= 61.
            let two_neg_r = f64::from_bits((1023u64 - (r as u64)) << 52);
            sum_inv += two_neg_r;
        }

        let raw = alpha_m * mf * mf / sum_inv;
        if raw <= 2.5 * mf && zero_regs > 0 {
            mf * (mf / (zero_regs as f64)).ln()
        } else {
            raw
        }
    }
}

// ============================================================================
// 12. IEEE 802.3 CRC-32 & Extended Hamming(8,4) SECDED
// ============================================================================

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (c & 1) != 0 {
                c = (c >> 1) ^ 0xEDB8_8320;
            } else {
                c >>= 1;
            }
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC32_IEEE_TABLE: [u32; 256] = build_crc32_table();

/// Computes standard IEEE 802.3 CRC-32 (reflected polynomial `0xEDB8_8320`).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        let idx = ((crc as u8) ^ b) as usize;
        crc = (crc >> 8) ^ CRC32_IEEE_TABLE[idx];
    }
    !crc
}

/// Encodes a 4-bit `nibble` (`<= 0x0F`) into an 8-bit extended Hamming(8,4) SECDED codeword.
///
/// Bit layout:
/// - Bit 0: overall even parity bit $p_0$
/// - Bit 1: $p_1 = d_0 \oplus d_1 \oplus d_3$
/// - Bit 2: $p_2 = d_0 \oplus d_2 \oplus d_3$
/// - Bit 3: $d_0$
/// - Bit 4: $p_4 = d_1 \oplus d_2 \oplus d_3$
/// - Bit 5: $d_1$
/// - Bit 6: $d_2$
/// - Bit 7: $d_3$
pub fn hamming84_secded_encode(nibble: u8) -> AxiomResult<u8> {
    if nibble > 0x0F {
        return Err(inv_arg("hamming84_secded_encode requires nibble <= 0x0F"));
    }
    let d0 = nibble & 1;
    let d1 = (nibble >> 1) & 1;
    let d2 = (nibble >> 2) & 1;
    let d3 = (nibble >> 3) & 1;

    let p1 = d0 ^ d1 ^ d3;
    let p2 = d0 ^ d2 ^ d3;
    let p4 = d1 ^ d2 ^ d3;

    let body = (p1 << 1) | (p2 << 2) | (d0 << 3) | (p4 << 4) | (d1 << 5) | (d2 << 6) | (d3 << 7);
    let p0 = (body.count_ones() & 1) as u8;
    Ok(body | p0)
}

/// Decodes an 8-bit extended Hamming(8,4) SECDED codeword.
///
/// Returns `Ok((nibble, 0))` when error-free, `Ok((corrected_nibble, 1))` when correcting any
/// 1-bit flip, and `Err(InvalidArgument)` when a 2-bit error is detected.
pub fn hamming84_secded_decode(codeword: u8) -> AxiomResult<(u8, usize)> {
    let s1 = ((codeword >> 1) ^ (codeword >> 3) ^ (codeword >> 5) ^ (codeword >> 7)) & 1;
    let s2 = ((codeword >> 2) ^ (codeword >> 3) ^ (codeword >> 6) ^ (codeword >> 7)) & 1;
    let s4 = ((codeword >> 4) ^ (codeword >> 5) ^ (codeword >> 6) ^ (codeword >> 7)) & 1;
    let syndrome = s1 | (s2 << 1) | (s4 << 2);
    let overall_parity = (codeword.count_ones() & 1) as u8;

    let (fixed, corrected_bits) = if overall_parity == 0 && syndrome == 0 {
        (codeword, 0usize)
    } else if overall_parity == 1 {
        (codeword ^ (1u8 << syndrome), 1usize)
    } else {
        return Err(inv_arg("hamming84 double-bit error detected"));
    };

    let d0 = (fixed >> 3) & 1;
    let d1 = (fixed >> 5) & 1;
    let d2 = (fixed >> 6) & 1;
    let d3 = (fixed >> 7) & 1;
    let nibble = d0 | (d1 << 1) | (d2 << 2) | (d3 << 3);
    Ok((nibble, corrected_bits))
}

// ============================================================================
// 13. FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256
// ============================================================================

const SHA256_H0: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const SHA256_K: [u32; 64] = [
    0x428A_2F98,
    0x7137_4491,
    0xB5C0_FBCF,
    0xE9B5_DBA5,
    0x3956_C25B,
    0x59F1_11F1,
    0x923F_82A4,
    0xAB1C_5ED5,
    0xD807_AA98,
    0x1283_5B01,
    0x2431_85BE,
    0x550C_7DC3,
    0x72BE_5D74,
    0x80DE_B1FE,
    0x9BDC_06A7,
    0xC19B_F174,
    0xE49B_69C1,
    0xEFBE_4786,
    0x0FC1_9DC6,
    0x240C_A1CC,
    0x2DE9_2C6F,
    0x4A74_84AA,
    0x5CB0_A9DC,
    0x76F9_88DA,
    0x983E_5152,
    0xA831_C66D,
    0xB003_27C8,
    0xBF59_7FC7,
    0xC6E0_0BF3,
    0xD5A7_9147,
    0x06CA_6351,
    0x1429_2967,
    0x27B7_0A85,
    0x2E1B_2138,
    0x4D2C_6DFC,
    0x5338_0D13,
    0x650A_7354,
    0x766A_0ABB,
    0x81C2_C92E,
    0x9272_2C85,
    0xA2BF_E8A1,
    0xA81A_664B,
    0xC24B_8B70,
    0xC76C_51A3,
    0xD192_E819,
    0xD699_0624,
    0xF40E_3585,
    0x106A_A070,
    0x19A4_C116,
    0x1E37_6C08,
    0x2748_774C,
    0x34B0_BCB5,
    0x391C_0CB3,
    0x4ED8_AA4A,
    0x5B9C_CA4F,
    0x682E_6FF3,
    0x748F_82EE,
    0x78A5_636F,
    0x84C8_7814,
    0x8CC7_0208,
    0x90BE_FFFA,
    0xA450_6CEB,
    0xBEF9_A3F7,
    0xC671_78F2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, &chunk) in block.as_chunks::<4>().0.iter().enumerate() {
        w[i] = u32::from_be_bytes(chunk);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

struct Sha256State {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u128,
}

impl Sha256State {
    #[inline]
    fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u128) * 8);

        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..(self.buf_len + take)].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                sha256_compress(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }

        let (chunks, rem) = data.as_chunks::<64>();
        for chunk in chunks {
            sha256_compress(&mut self.state, chunk);
        }

        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            sha256_compress(&mut self.state, &self.buf);
            self.buf.fill(0);
        } else {
            self.buf[self.buf_len..56].fill(0);
        }

        let len_be = (self.total_bits as u64).to_be_bytes();
        self.buf[56..64].copy_from_slice(&len_be);
        sha256_compress(&mut self.state, &self.buf);

        let mut digest = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            digest[(4 * i)..(4 * i + 4)].copy_from_slice(&word.to_be_bytes());
        }
        digest
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 cryptographic digest.
pub fn sha256_digest(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256State::new();
    hasher.update(data);
    hasher.finalize()
}

/// Pure-Rust RFC 2104 HMAC-SHA256 message authentication code.
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let hashed_key = sha256_digest(key);
        k_block[..32].copy_from_slice(&hashed_key);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }

    let ipad = k_block.map(|b| b ^ 0x36);
    let opad = k_block.map(|b| b ^ 0x5C);

    let mut inner = Sha256State::new();
    inner.update(&ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256State::new();
    outer.update(&opad);
    outer.update(&inner_hash);
    outer.finalize()
}

// ============================================================================
// 14. Deterministic 64-Bit Miller-Rabin & Shamir Secret Sharing over GF(p)
// ============================================================================

#[inline]
fn mod_pow_u64(base: u64, mut exp: u64, modu: u64) -> u64 {
    let m = modu as u128;
    let mut result = 1u128 % m;
    let mut b = (base as u128) % m;
    while exp > 0 {
        if (exp & 1) != 0 {
            result = (result * b) % m;
        }
        b = (b * b) % m;
        exp >>= 1;
    }
    result as u64
}

/// Exact deterministic Miller-Rabin primality test over the entire `u64` domain.
///
/// Uses `u128` modular multiplication and Jim Sinclair's 7-witness deterministic base set.
pub fn miller_rabin_is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL_PRIMES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for p in SMALL_PRIMES {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }

    let s = (n - 1).trailing_zeros();
    let d = (n - 1) >> s;
    const WITNESSES: [u64; 7] = [2, 325, 9375, 28178, 450775, 9780504, 1_795_265_022];

    for base in WITNESSES {
        let a = base % n;
        if a == 0 {
            continue;
        }
        let mut x = mod_pow_u64(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = ((x as u128 * x as u128) % (n as u128)) as u64;
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }

    true
}

#[inline]
fn uniform_mod_p(state: &mut u64, prime_p: u64) -> u64 {
    let zone = u64::MAX - (u64::MAX % prime_p);
    loop {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let r = splitmix64(*state);
        if prime_p.is_power_of_two() || r < zone {
            return r % prime_p;
        }
    }
}

fn mod_inv_gf_p(a: u64, prime_p: u64) -> AxiomResult<u64> {
    if a == 0 || prime_p < 2 {
        return Err(inv_arg("modular inverse undefined for 0 in GF(p)"));
    }
    let modu = prime_p as i128;
    let mut t: i128 = 0;
    let mut new_t: i128 = 1;
    let mut r: i128 = modu;
    let mut new_r: i128 = (a % prime_p) as i128;

    while new_r != 0 {
        let q = r / new_r;
        let next_t = t - q * new_t;
        t = new_t;
        new_t = next_t;
        let next_r = r - q * new_r;
        r = new_r;
        new_r = next_r;
    }

    if r != 1 {
        return Err(inv_arg("denominator is not invertible modulo prime_p"));
    }
    if t < 0 {
        t += modu;
    }
    Ok(t as u64)
}

/// Splits `secret` into `(threshold_k, num_shares_n)` Shamir shares `(x_i, f(x_i) mod p)` over $GF(p)$.
pub fn shamir_split_gf_p(
    secret: u64,
    threshold_k: usize,
    num_shares_n: usize,
    prime_p: u64,
    seed: u64,
) -> AxiomResult<Vec<(u64, u64)>> {
    if threshold_k == 0 || threshold_k > num_shares_n || num_shares_n > 255 {
        return Err(inv_arg(
            "shamir_split_gf_p requires 1 <= threshold_k <= num_shares_n <= 255",
        ));
    }
    if prime_p <= num_shares_n as u64 {
        return Err(inv_arg(
            "shamir_split_gf_p requires prime_p > num_shares_n",
        ));
    }
    if secret >= prime_p {
        return Err(inv_arg("shamir_split_gf_p requires secret < prime_p"));
    }
    if !miller_rabin_is_prime_u64(prime_p) {
        return Err(inv_arg("shamir_split_gf_p requires prime prime_p"));
    }

    let mut coeffs = Vec::with_capacity(threshold_k);
    coeffs.push(secret);
    let mut rng_state = splitmix64(seed ^ 0x5348_414D_4952_4746);
    for _ in 1..threshold_k {
        coeffs.push(uniform_mod_p(&mut rng_state, prime_p));
    }

    let p128 = prime_p as u128;
    let mut shares = Vec::with_capacity(num_shares_n);
    for i in 1..=(num_shares_n as u64) {
        let mut acc = 0u128;
        for &c in coeffs.iter().rev() {
            acc = (acc * (i as u128) + (c as u128)) % p128;
        }
        shares.push((i, acc as u64));
    }

    Ok(shares)
}

/// Reconstructs `secret = f(0) mod p` from Shamir `shares` over $GF(p)$ via Lagrange interpolation
/// and Extended Euclidean modular inversion.
pub fn shamir_reconstruct_gf_p(shares: &[(u64, u64)], prime_p: u64) -> AxiomResult<u64> {
    if shares.is_empty() || shares.len() > MAX_SHAMIR_RECON_SHARES {
        return Err(inv_arg(
            "shamir_reconstruct_gf_p requires 1 <= shares.len() <= 4096",
        ));
    }
    if !miller_rabin_is_prime_u64(prime_p) {
        return Err(inv_arg("shamir_reconstruct_gf_p requires prime prime_p"));
    }

    for &(x, y) in shares {
        if x == 0 || x >= prime_p {
            return Err(inv_arg(
                "shamir_reconstruct_gf_p requires 0 < x_i < prime_p",
            ));
        }
        if y >= prime_p {
            return Err(inv_arg("shamir_reconstruct_gf_p requires y_i < prime_p"));
        }
    }

    let mut xs: Vec<u64> = shares.iter().map(|&(x, _)| x).collect();
    xs.sort_unstable();
    for pair in xs.windows(2) {
        if pair[0] == pair[1] {
            return Err(inv_arg(
                "shamir_reconstruct_gf_p requires distinct x_i coordinates",
            ));
        }
    }

    let p128 = prime_p as u128;
    let mut secret_acc = 0u128;

    for (i, &(xi, yi)) in shares.iter().enumerate() {
        let mut num = 1u128;
        let mut den = 1u128;
        for (j, &(xj, _)) in shares.iter().enumerate() {
            if i == j {
                continue;
            }
            // Factor at x = 0: (0 - xj) / (xi - xj) mod p
            let neg_xj = (prime_p - xj) as u128;
            let diff = match xi.cmp(&xj) {
                Ordering::Greater => (xi - xj) as u128,
                Ordering::Less => (prime_p - (xj - xi)) as u128,
                Ordering::Equal => {
                    return Err(inv_arg("duplicate x_i in shamir_reconstruct_gf_p"));
                }
            };
            num = (num * neg_xj) % p128;
            den = (den * diff) % p128;
        }
        let inv_den = mod_inv_gf_p(den as u64, prime_p)? as u128;
        let basis_0 = (num * inv_den) % p128;
        let term = ((yi as u128) * basis_0) % p128;
        secret_acc = (secret_acc + term) % p128;
    }

    Ok(secret_acc as u64)
}

// ============================================================================
// Unit & Adversarial Hardening Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_to_bytes(hex: &str) -> Vec<u8> {
        assert_eq!(hex.len() % 2, 0);
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..(i + 2)], 16).unwrap())
            .collect()
    }

    fn bytes_to_hex(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            use core::fmt::Write;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    #[test]
    fn test_nist_sha256_and_rfc4231_hmac() {
        // NIST FIPS 180-4 vectors
        assert_eq!(
            bytes_to_hex(&sha256_digest(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            bytes_to_hex(&sha256_digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // 56-byte two-block boundary vector
        assert_eq!(
            bytes_to_hex(&sha256_digest(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Exact 55-byte single-block boundary and 64-byte block boundary
        let _ = sha256_digest(&[b'a'; 55]);
        let _ = sha256_digest(&[b'a'; 64]);

        // RFC 4231 Test Case 1
        let k1 = [0x0bu8; 20];
        assert_eq!(
            bytes_to_hex(&hmac_sha256(&k1, b"Hi There")),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );

        // RFC 4231 Test Case 2
        assert_eq!(
            bytes_to_hex(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );

        // RFC 4231 Test Case 6 (key > 64 bytes: 131 bytes of 0xaa)
        let k6 = [0xaau8; 131];
        assert_eq!(
            bytes_to_hex(&hmac_sha256(
                &k6,
                b"Test Using Larger Than Block-Size Key - Hash Key First"
            )),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn test_crc32_ieee_and_hamming84_secded_exhaustive() {
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

        assert!(hamming84_secded_encode(0x10).is_err());
        assert!(hamming84_secded_encode(0xFF).is_err());

        for nibble in 0u8..=0x0F {
            let cw = hamming84_secded_encode(nibble).unwrap();
            assert_eq!(cw.count_ones() % 2, 0);
            assert_eq!(hamming84_secded_decode(cw).unwrap(), (nibble, 0));

            // All 8 single-bit flips must be recovered with corrected_bits == 1.
            for b1 in 0..8 {
                let corrupted1 = cw ^ (1u8 << b1);
                assert_eq!(hamming84_secded_decode(corrupted1).unwrap(), (nibble, 1));
            }

            // All 28 double-bit flips must be rejected.
            for b1 in 0..8 {
                for b2 in (b1 + 1)..8 {
                    let corrupted2 = cw ^ (1u8 << b1) ^ (1u8 << b2);
                    assert!(hamming84_secded_decode(corrupted2).is_err());
                }
            }
        }
    }

    #[test]
    fn test_miller_rabin_and_shamir_gf_p() {
        assert!(!miller_rabin_is_prime_u64(0));
        assert!(!miller_rabin_is_prime_u64(1));
        assert!(miller_rabin_is_prime_u64(2));
        assert!(miller_rabin_is_prime_u64(3));
        assert!(!miller_rabin_is_prime_u64(4));

        // Carmichael numbers & strong pseudoprimes
        for carmichael in [561u64, 1105, 1729, 2465, 2821, 6601, 8911, 41_041, 3_215_031_751] {
            assert!(
                !miller_rabin_is_prime_u64(carmichael),
                "Carmichael/pseudoprime {carmichael} falsely marked prime"
            );
        }

        // Prime factors of Sinclair witness bases (28178 = 2*73*193, 1795265022 = 2*3*299210837)
        assert!(miller_rabin_is_prime_u64(73));
        assert!(miller_rabin_is_prime_u64(193));
        assert!(!miller_rabin_is_prime_u64(14_089)); // 73 * 193
        assert!(miller_rabin_is_prime_u64(299_210_837));
        assert!(miller_rabin_is_prime_u64(2_147_483_647)); // 2^31 - 1
        assert!(miller_rabin_is_prime_u64(2_305_843_009_213_693_951)); // 2^61 - 1
        assert!(miller_rabin_is_prime_u64(18_446_744_073_709_551_557)); // largest u64 prime
        assert!(!miller_rabin_is_prime_u64(u64::MAX));

        // Shamir (3, 5) over Mersenne prime 2^31 - 1
        let prime_p = 2_147_483_647u64;
        let secret = 1_234_567_890u64;
        let shares = shamir_split_gf_p(secret, 3, 5, prime_p, 0xCAFE_BABEu64).unwrap();
        assert_eq!(shares.len(), 5);

        // Every 3-share subset out of 5 reconstructs the exact secret
        for i in 0..5 {
            for j in (i + 1)..5 {
                for k in (j + 1)..5 {
                    let subset = [shares[i], shares[j], shares[k]];
                    let rec = shamir_reconstruct_gf_p(&subset, prime_p).unwrap();
                    assert_eq!(rec, secret);
                }
            }
        }
        // Full 5 shares also reconstructs the exact secret
        assert_eq!(shamir_reconstruct_gf_p(&shares, prime_p).unwrap(), secret);

        // Adversarial Shamir guards
        assert!(shamir_split_gf_p(secret, 0, 5, prime_p, 1).is_err());
        assert!(shamir_split_gf_p(secret, 6, 5, prime_p, 1).is_err());
        assert!(shamir_split_gf_p(prime_p, 3, 5, prime_p, 1).is_err());
        assert!(shamir_split_gf_p(10, 3, 5, 561, 1).is_err()); // composite p
        assert!(shamir_reconstruct_gf_p(&[], prime_p).is_err());
        assert!(shamir_reconstruct_gf_p(&[(0, 1)], prime_p).is_err());
        assert!(shamir_reconstruct_gf_p(&[(1, 5), (1, 9)], prime_p).is_err());
        assert!(shamir_reconstruct_gf_p(&[(1, prime_p)], prime_p).is_err());

        let _ = hex_to_bytes("deadbeef");
    }

    #[test]
    fn test_suffix_array_kasai_lcp_and_bwt_rle() {
        assert!(suffix_array_and_kasai_lcp(b"").is_err());
        assert_eq!(
            suffix_array_and_kasai_lcp(b"z").unwrap(),
            (vec![0], vec![0])
        );

        let (sa, lcp) = suffix_array_and_kasai_lcp(b"banana").unwrap();
        assert_eq!(sa, vec![5, 3, 1, 0, 4, 2]);
        assert_eq!(lcp, vec![0, 1, 3, 0, 0, 2]);

        // BWT + RLE roundtrip on standard, single-byte, periodic, and binary payloads
        let corpora: [&[u8]; 5] = [
            b"banana",
            b"x",
            b"abababab",
            b"abcabcabc",
            b"\x00\xff\x00\x00\xff\xff\xff\x01banana_mississippi_abracadabra",
        ];
        for &payload in &corpora {
            let (p_idx, runs) = bwt_rle_encode(payload).unwrap();
            let decoded = bwt_rle_decode(p_idx, &runs).unwrap();
            assert_eq!(decoded.as_slice(), payload);
        }

        // Adversarial BWT decode guards
        assert!(bwt_rle_encode(b"").is_err());
        assert!(bwt_rle_decode(0, &[]).is_err());
        assert!(bwt_rle_decode(0, &[(b'a', 0)]).is_err());
        assert!(bwt_rle_decode(5, &[(b'a', 5)]).is_err());
        assert!(bwt_rle_decode(0, &[(b'a', 10_000_000), (b'b', 6_000_001)]).is_err());
        assert!(bwt_rle_decode(0, &[(b'a', usize::MAX), (b'b', 2)]).is_err());
    }

    #[test]
    fn test_bloom_filter_and_hyperloglog() {
        assert!(BloomFilter::new(0, 4).is_err());
        assert!(BloomFilter::new(64_000_001, 4).is_err());
        assert!(BloomFilter::new(1024, 0).is_err());
        assert!(BloomFilter::new(1024, 33).is_err());

        let mut bf = BloomFilter::new(20_000, 7).unwrap();
        for i in 0u32..1_000 {
            bf.insert(&i.to_le_bytes());
        }
        for i in 0u32..1_000 {
            assert!(bf.may_contain(&i.to_le_bytes()));
        }
        let mut false_positives = 0usize;
        for i in 10_000u32..12_000 {
            if bf.may_contain(&i.to_le_bytes()) {
                false_positives += 1;
            }
        }
        // Theoretical FPR for m=20000, n=1000, k=7 is ~0.8%; allow generous margin < 3%
        assert!(
            false_positives < 60,
            "unexpectedly high Bloom FPR: {false_positives}/2000"
        );

        assert!(HyperLogLog::new(3).is_err());
        assert!(HyperLogLog::new(17).is_err());
        let mut hll = HyperLogLog::new(12).unwrap();
        assert!(hll.estimate().abs() < 1e-12);

        let true_card = 15_000u64;
        for item in 0..true_card {
            hll.add(item);
            hll.add(item); // duplicates must not inflate estimate
        }
        let est = hll.estimate();
        let rel_err = (est - (true_card as f64)).abs() / (true_card as f64);
        assert!(
            rel_err < 0.05,
            "HLL relative error {rel_err} too high (est={est})"
        );
    }

    #[test]
    fn test_fenwick_and_segment_tree_minmax() {
        assert!(FenwickTreeF64::new(0).is_err());
        assert!(FenwickTreeF64::new(16_000_001).is_err());

        let vals = [3.5, -2.0, 7.25, 0.0, 4.0, -5.5, 9.0];
        let mut ft = FenwickTreeF64::new(vals.len()).unwrap();
        for (i, &v) in vals.iter().enumerate() {
            ft.add(i, v).unwrap();
        }
        assert_eq!(ft.prefix_sum(0).unwrap(), 0.0);
        assert!((ft.prefix_sum(3).unwrap() - 8.75).abs() < 1e-12);
        assert!((ft.range_sum(1, 5).unwrap() - 9.25).abs() < 1e-12);
        assert_eq!(ft.range_sum(4, 4).unwrap(), 0.0);

        ft.add(2, -3.25).unwrap();
        assert!((ft.range_sum(1, 5).unwrap() - 6.0).abs() < 1e-12);

        // Adversarial Fenwick checks
        assert!(ft.add(7, 1.0).is_err());
        assert!(ft.add(0, f64::NAN).is_err());
        assert!(ft.prefix_sum(8).is_err());
        assert!(ft.range_sum(4, 3).is_err());

        // SegmentTreeMinMax
        assert!(SegmentTreeMinMax::build(&[]).is_err());
        assert!(SegmentTreeMinMax::build(&[1.0, f64::NAN]).is_err());

        let mut st = SegmentTreeMinMax::build(&vals).unwrap();
        assert_eq!(st.range_min_max(0, 7).unwrap(), (-5.5, 9.0));
        assert_eq!(st.range_min_max(0, 4).unwrap(), (-2.0, 7.25));
        assert_eq!(st.range_min_max(2, 3).unwrap(), (7.25, 7.25));

        st.update(5, 12.5).unwrap();
        assert_eq!(st.range_min_max(0, 7).unwrap(), (-2.0, 12.5));
        assert!(st.update(7, 1.0).is_err());
        assert!(st.update(0, f64::INFINITY).is_err());
        assert!(st.range_min_max(3, 3).is_err());
        assert!(st.range_min_max(4, 2).is_err());
    }

    #[test]
    fn test_computational_geometry_and_spatial_suite() {
        // 1. Convex Hull: square with interior points, duplicates, and collinear edge points
        let pts = [
            (0.0, 0.0),
            (2.0, 0.0),
            (2.0, 2.0),
            (0.0, 2.0),
            (1.0, 1.0),
            (1.0, 0.0),
            (0.0, 0.0),
            (-0.0, 2.0),
            (0.5, 1.5),
        ];
        let hull = convex_hull_monotone_chain(&pts).unwrap();
        assert_eq!(hull, vec![(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]);
        assert_eq!(
            convex_hull_monotone_chain(&[(5.0, 5.0), (5.0, 5.0)]).unwrap(),
            vec![(5.0, 5.0)]
        );
        assert_eq!(
            convex_hull_monotone_chain(&[(0.0, 0.0), (1.0, 1.0), (3.0, 3.0)]).unwrap(),
            vec![(0.0, 0.0), (3.0, 3.0)]
        );
        assert!(convex_hull_monotone_chain(&[]).is_err());
        assert!(convex_hull_monotone_chain(&[(0.0, f64::NAN)]).is_err());

        // 2. Shoelace Area & Centroid (CCW & CW + far-from-origin translation)
        let (area, (cx, cy)) = polygon_area_and_centroid(&hull).unwrap();
        assert!((area - 4.0).abs() < 1e-12);
        assert!((cx - 1.0).abs() < 1e-12 && (cy - 1.0).abs() < 1e-12);

        let mut cw_hull = hull.clone();
        cw_hull.reverse();
        let (area_cw, (cx_cw, cy_cw)) = polygon_area_and_centroid(&cw_hull).unwrap();
        assert!((area_cw - 4.0).abs() < 1e-12);
        assert!((cx_cw - 1.0).abs() < 1e-12 && (cy_cw - 1.0).abs() < 1e-12);
        assert!(polygon_area_and_centroid(&[(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)]).is_err());

        // 3. Winding Number Point-in-Polygon (interior, boundary edge, vertex, exterior)
        assert!(point_in_polygon_winding(&hull, (1.0, 1.0)).unwrap());
        assert!(point_in_polygon_winding(&hull, (2.0, 1.0)).unwrap()); // right edge
        assert!(point_in_polygon_winding(&hull, (0.0, 2.0)).unwrap()); // top-left vertex
        assert!(!point_in_polygon_winding(&hull, (2.001, 1.0)).unwrap());
        assert!(!point_in_polygon_winding(&hull, (-0.1, 0.5)).unwrap());

        // 4. Sutherland-Hodgman Convex Clipping
        let clip = [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)];
        let clipped = sutherland_hodgman_clip_convex(&hull, &clip).unwrap();
        let (clip_area, (ccx, ccy)) = polygon_area_and_centroid(&clipped).unwrap();
        assert!((clip_area - 1.0).abs() < 1e-12);
        assert!((ccx - 1.5).abs() < 1e-12 && (ccy - 1.5).abs() < 1e-12);
        let disjoint = [(5.0, 5.0), (6.0, 5.0), (5.5, 6.0)];
        assert!(sutherland_hodgman_clip_convex(&hull, &disjoint)
            .unwrap()
            .is_empty());
        // Reject CW clip polygon
        assert!(sutherland_hodgman_clip_convex(&hull, &cw_hull).is_err());

        // 5. Iterative RDP Polyline Simplification (perturbed tent + deep 5000-point stack + extreme coords)
        let poly_line = [
            (0.0, 0.0),
            (1.0, 1.02),
            (2.0, 1.98),
            (3.0, 3.0),
            (4.5, 1.51),
            (6.0, 0.0),
        ];
        let simp = rdp_simplify_polyline(&poly_line, 0.1).unwrap();
        assert_eq!(simp, vec![(0.0, 0.0), (3.0, 3.0), (6.0, 0.0)]);

        let deep_line: Vec<(f64, f64)> = (0..5_000)
            .map(|i| (i as f64, if i % 2 == 0 { 0.0 } else { 1.0 }))
            .collect();
        assert_eq!(
            rdp_simplify_polyline(&deep_line, 0.0).unwrap().len(),
            5_000
        );

        let extreme_hull = convex_hull_monotone_chain(&[
            (-1e300, -1e300),
            (1e300, -1e300),
            (0.0, 1e300),
            (0.0, 0.0),
        ])
        .unwrap();
        assert_eq!(extreme_hull.len(), 3);

        assert!(rdp_simplify_polyline(&[(0.0, 0.0)], 0.1).is_err());
        assert!(rdp_simplify_polyline(&poly_line, -0.1).is_err());
        assert!(rdp_simplify_polyline(&poly_line, f64::NAN).is_err());

        // 6. KdTree2D nearest & radius_search vs brute-force oracle
        let cloud: Vec<(f64, f64)> = (0..64)
            .map(|i| {
                let x = ((i * 17 + 3) % 29) as f64 * 0.5;
                let y = ((i * 31 + 7) % 23) as f64 * 0.5;
                (x, y)
            })
            .collect();
        let kdt = KdTree2D::build(&cloud).unwrap();
        for qx in [0.0, 3.25, 7.1, 13.5] {
            for qy in [0.0, 4.4, 9.8] {
                let q = (qx, qy);
                let (idx, pt, d) = kdt.nearest(q).unwrap();
                assert_eq!(pt, cloud[idx]);
                for (j, &c) in cloud.iter().enumerate() {
                    let dj = dist2d(q, c);
                    assert!(d < dj || ((d - dj).abs() <= 1e-12 && idx <= j));
                }

                let r = 3.0;
                let hits = kdt.radius_search(q, r).unwrap();
                let mut expected: Vec<usize> = cloud
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &c)| if dist2d(q, c) <= r { Some(j) } else { None })
                    .collect();
                expected.sort_unstable();
                assert_eq!(hits, expected);
            }
        }
        assert!(kdt.nearest((f64::NAN, 0.0)).is_err());
        assert!(kdt.radius_search((0.0, 0.0), -1.0).is_err());

        // 7. Voronoi + Shepard IDW (including exact site coincidence & large power)
        let sites = [(0.0, 0.0), (2.0, 0.0), (0.0, 2.0), (2.0, 2.0)];
        let values = [10.0, 20.0, 30.0, 40.0];
        let queries = [(0.0, 0.0), (1.0, 1.0), (1.9, 1.9)];
        let (cells, interp) = voronoi_idw_natural_interp(&sites, &values, &queries, 2.0).unwrap();
        assert_eq!(cells[0], 0);
        assert!((interp[0] - 10.0).abs() < 1e-12); // exact coincidence without 0/0
        assert!((interp[1] - 25.0).abs() < 1e-12); // symmetric center average
        assert_eq!(cells[2], 3);
        assert!(interp[2] > 35.0 && interp[2] < 40.0);

        let (_, interp_hi_p) =
            voronoi_idw_natural_interp(&sites, &values, &[(1.9, 1.9)], 500.0).unwrap();
        assert!((interp_hi_p[0] - 40.0).abs() < 1e-9);
        assert!(voronoi_idw_natural_interp(&sites, &values, &queries, 0.0).is_err());
        assert!(voronoi_idw_natural_interp(&sites, &[1.0], &queries, 2.0).is_err());
    }

    #[test]
    fn test_v09_domain_i_adversarial_geom_crypto_regressions() {
        // [I-C02] Extreme anisotropic diamond retains all 4 hull vertices
        let diamond = [(-1e308, 0.0), (0.0, -1e-10), (1e308, 0.0), (0.0, 1e-10)];
        let hull = convex_hull_monotone_chain(&diamond).unwrap();
        assert_eq!(hull.len(), 4);
        assert_eq!(
            hull,
            vec![(-1e308, 0.0), (0.0, -1e-10), (1e308, 0.0), (0.0, 1e-10)]
        );

        // [I-C02] Point-in-polygon boundary test on wide / extreme segments
        let wide_tri = [(-1e20, -1.0), (1e20, -1.0), (0.0, -2.0)];
        assert!(!point_in_polygon_winding(&wide_tri, (0.0, 1000.0)).unwrap());
        assert!(point_in_polygon_winding(&wide_tri, (0.0, -1.0)).unwrap());

        let huge_tri = [(-1e308, 0.0), (0.0, -1e308), (1e308, 0.0)];
        assert!(point_in_polygon_winding(&huge_tri, (0.0, 0.0)).unwrap());
        assert!(point_in_polygon_winding(&huge_tri, (0.0, -1.0)).unwrap());
        assert!(!point_in_polygon_winding(&huge_tri, (0.0, 1.0)).unwrap());

        // [I-H06] Sutherland-Hodgman rejects self-intersecting regular CCW pentagram {5/2},
        // zero-length clip edges, and 180-deg reversals, while handling redundant 0-deg collinear
        // clip vertices and +-1e308 subject segments cleanly.
        let subject_sq = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)];
        let pentagram: Vec<(f64, f64)> = [0usize, 2, 4, 1, 3]
            .into_iter()
            .map(|k| {
                let ang = 2.0 * core::f64::consts::PI * (k as f64) / 5.0;
                (ang.cos(), ang.sin())
            })
            .collect();
        assert!(sutherland_hodgman_clip_convex(&subject_sq, &pentagram).is_err());

        let zero_edge_clip = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 1.0)];
        assert!(sutherland_hodgman_clip_convex(&subject_sq, &zero_edge_clip).is_err());

        let spike_clip = [(0.0, 0.0), (2.0, 0.0), (1.0, 0.0), (0.0, 2.0)];
        assert!(sutherland_hodgman_clip_convex(&subject_sq, &spike_clip).is_err());

        let collinear_clip = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        let huge_subject = [
            (-1e308, -1e308),
            (1e308, -1e308),
            (1e308, 1e308),
            (-1e308, 1e308),
        ];
        let clipped_unit =
            sutherland_hodgman_clip_convex(&huge_subject, &collinear_clip).unwrap();
        let (unit_area, _) = polygon_area_and_centroid(&clipped_unit).unwrap();
        assert!((unit_area - 1.0).abs() < 1e-12);

        // [I-H07] BWT decode rejects disconnected LF cycles and non-periodic multi-cycles
        assert!(bwt_rle_decode(0, &[(b'a', 1), (b'b', 1)]).is_err());
        assert!(bwt_rle_decode(0, &[(b'b', 1), (b'a', 2), (b'b', 1)]).is_err());
        assert!(bwt_rle_decode(1, &[(b'b', 2), (b'a', 2)]).is_err());
        let (p_per, runs_per) = bwt_rle_encode(b"babababa").unwrap();
        assert_eq!(bwt_rle_decode(p_per, &runs_per).unwrap(), b"babababa");

        // [I-M11] FenwickTreeF64 DoubleDouble + BIT LCA range_sum
        for n in [3usize, 4, 8] {
            let mut ft_big = FenwickTreeF64::new(n).unwrap();
            ft_big.add(0, 1e308).unwrap();
            ft_big.add(2, 1e308).unwrap();
            assert_eq!(ft_big.range_sum(2, 3).unwrap(), 1e308);
        }
        let mut ft_cancel = FenwickTreeF64::new(8).unwrap();
        ft_cancel.add(0, 1e20).unwrap();
        ft_cancel.add(2, 1.0).unwrap();
        assert_eq!(ft_cancel.range_sum(2, 3).unwrap(), 1.0);
        assert_eq!(ft_cancel.range_sum(2, 5).unwrap(), 1.0);

        // [I-M12] KdTree2D & Voronoi Shepard IDW with +-1e308 outliers and 1e308 values
        let outlier_pts = [(-1e308, -1e308), (1e308, 0.0), (1e308, 3.0)];
        let kdt_ext = KdTree2D::build(&outlier_pts).unwrap();
        let (nn_idx, nn_pt, nn_d) = kdt_ext.nearest((1e308, 1.0)).unwrap();
        assert_eq!(nn_idx, 1);
        assert_eq!(nn_pt, (1e308, 0.0));
        assert!((nn_d - 1.0).abs() < 1e-12);
        assert_eq!(kdt_ext.radius_search((1e308, 0.0), 5.0).unwrap(), vec![1, 2]);

        let (v_cells, v_vals) = voronoi_idw_natural_interp(
            &[(-1e308, -1e308), (1e308, 0.0), (1e308, 0.0)],
            &[0.0, 1e308, 1e308],
            &[(1e308, 0.0), (0.0, 0.0)],
            2.0,
        )
        .unwrap();
        assert_eq!(v_cells[0], 1);
        assert_eq!(v_vals[0], 1e308);
        assert!(v_vals[1].is_finite() && v_vals[1] > 0.0);
    }
}
