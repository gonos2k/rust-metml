#![forbid(unsafe_code)]
//! Use Cases `P301`..=`P335` (Categories 25 & 26):
//! - Category 25 (`P301`..=`P318`): Computational Geometry, Spatial Indexing, Range Trees,
//!   Suffix/BWT String Compression, Probabilistic Sketches, Error-Correcting Codes & Cryptography
//! - Category 26 (`P319`..=`P335`): High-Order Numerical Analysis, Chebyshev Spectral Collocation,
//!   1D Finite Elements, Adaptive Quadrature, Stiff/Symplectic ODEs, Constrained QP & NMF

use super::UseCaseResult;
use core::cell::Cell;
use core::f64::consts::PI;
use metml_core::{
    bwt_rle_decode, bwt_rle_encode, convex_hull_monotone_chain, crc32_ieee,
    hamming84_secded_decode, hamming84_secded_encode, hmac_sha256, miller_rabin_is_prime_u64,
    point_in_polygon_winding, polygon_area_and_centroid, rdp_simplify_polyline, repro_sum_f64,
    sha256_digest, shamir_reconstruct_gf_p, shamir_split_gf_p, suffix_array_and_kasai_lcp,
    sutherland_hodgman_clip_convex, voronoi_idw_natural_interp, BloomFilter, FenwickTreeF64,
    HyperLogLog, KdTree2D, Philox4x32, SegmentTreeMinMax,
};
use metml_tensor::{
    adaptive_gauss_kronrod_g7k15, augmented_lagrangian_eq_qp, barycentric_chebyshev_interp,
    brent_root_find, broyden_nonlinear_solve, chebyshev_diff_matrix, chebyshev_helmholtz_bvp_1d,
    fem_1d_reaction_diffusion, implicit_backward_euler_ode, jacobi_symmetric_eigen_f64,
    lanczos_top_eigen_csr, nmf_lee_seung, pade_matrix_exp_f64, projected_gradient_box_qp,
    rk45_dormand_prince_adaptive, savitzky_golay_quadratic_5pt, velocity_verlet_symplectic,
    CooMatrix, CubicNaturalSpline,
};

const CAT25: &str = "25. 계산기하·공간인덱싱·부호이론·암호무결성";
const CAT26: &str = "26. 고수준수치해석·체비쇼프스펙트럼·유한요소·비선형해법";

#[inline]
fn max_nan(it: impl IntoIterator<Item = f64>) -> f64 {
    let mut iter = it.into_iter();
    let Some(first) = iter.next() else {
        return 0.0;
    };
    iter.fold(first, |acc, x| {
        if acc.is_nan() || x.is_nan() {
            f64::NAN
        } else {
            acc.max(x)
        }
    })
}

#[inline]
fn min_nan(it: impl IntoIterator<Item = f64>) -> f64 {
    let mut iter = it.into_iter();
    let Some(first) = iter.next() else {
        return 0.0;
    };
    iter.fold(first, |acc, x| {
        if acc.is_nan() || x.is_nan() {
            f64::NAN
        } else {
            acc.min(x)
        }
    })
}

#[inline]
fn point_to_seg_dist(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len2 = dx * dx + dy * dy;
    if len2 <= 0.0 {
        return (p.0 - a.0).hypot(p.1 - a.1);
    }
    let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0);
    let proj_x = a.0 + t * dx;
    let proj_y = a.1 + t * dy;
    (p.0 - proj_x).hypot(p.1 - proj_y)
}

pub fn run_p301_to_p335() -> Vec<UseCaseResult> {
    vec![
        p301_monotone_chain_convex_hull_storm_cells(),
        p302_shoelace_centroid_and_winding_geofencing(),
        p303_sutherland_hodgman_radar_watershed_clipping(),
        p304_rdp_typhoon_track_polyline_compression(),
        p305_kdtree2d_aws_station_nearest_and_radius(),
        p306_voronoi_shepard_idw_raingauge_interpolation(),
        p307_fenwick_tree_dynamic_precip_anomaly_qc(),
        p308_segment_tree_minmax_multidecade_heatwave_coldsnap(),
        p309_suffix_array_kasai_lcp_metar_motif(),
        p310_bwt_rle_wmo_gts_bulletin_lossless_roundtrip(),
        p311_bloom_filter_drifting_buoy_deduplication(),
        p312_hyperloglog_lightning_strike_cardinality(),
        p313_crc32_ieee_radiosonde_burst_error_integrity(),
        p314_hamming84_secded_uhf_telemetry_recovery(),
        p315_sha256_fips180_nwp_checkpoint_avalanche(),
        p316_hmac_sha256_wmo_emergency_warning_auth(),
        p317_miller_rabin_deterministic_carmichael_mersenne(),
        p318_shamir_threshold_secret_sharing_satellite_key(),
        p319_lanczos_mgs_sparse_spatial_covariance_eigenmodes(),
        p320_pade_matrix_exp_coriolis_inertial_energy(),
        p321_fem_1d_layered_snow_soil_thermal_conduction(),
        p322_chebyshev_spectral_diff_and_helmholtz_bvp(),
        p323_adaptive_gauss_kronrod_voigt_spectral_line(),
        p324_cubic_natural_spline_radiosonde_lapse_rate(),
        p325_barycentric_chebyshev_runge_suppression(),
        p326_savitzky_golay_5pt_lidar_inversion_gradient(),
        p327_brent_root_radiative_convective_equilibrium(),
        p328_broyden_coupled_land_surface_heat_moisture_balance(),
        p329_implicit_backward_euler_stiff_cloud_chemistry(),
        p330_rk45_dormand_prince_nonlinear_gravity_oscillation(),
        p331_velocity_verlet_symplectic_wave_packet_hamiltonian(),
        p332_projected_gradient_box_qp_precip_flux_blending(),
        p333_augmented_lagrangian_eq_qp_mass_conserving_wind(),
        p334_nmf_lee_seung_pm25_source_apportionment(),
        p335_hybrid_lanczos_pade_gauss_kronrod_damped_wave(),
    ]
}

// ============================================================================
// Category 25 (`P301`..=`P318`): Computational Geometry, Indexing & Crypto
// ============================================================================

fn p301_monotone_chain_convex_hull_storm_cells() -> UseCaseResult {
    // 24 scattered radar thunderstorm cells: 6 extreme hexagon vertices + 6 collinear edge cells + 12 interior cells
    let cells: [(f64, f64); 24] = [
        // 6 extreme vertices
        (0.0, 20.0),
        (15.0, 0.0),
        (45.0, 0.0),
        (60.0, 20.0),
        (45.0, 45.0),
        (15.0, 45.0),
        // 6 collinear boundary cells (must be pruned by monotone chain)
        (7.5, 10.0),
        (25.0, 0.0),
        (35.0, 0.0),
        (52.5, 10.0),
        (30.0, 45.0),
        (7.5, 32.5),
        // 12 strictly interior storm cells
        (20.0, 10.0),
        (30.0, 12.0),
        (40.0, 10.0),
        (18.0, 20.0),
        (28.0, 22.0),
        (35.0, 18.0),
        (42.0, 24.0),
        (22.0, 30.0),
        (30.0, 28.0),
        (38.0, 32.0),
        (25.0, 38.0),
        (36.0, 39.0),
    ];

    let hull = convex_hull_monotone_chain(&cells).unwrap();
    let m = hull.len();
    let mut min_turn = f64::INFINITY;
    let mut perim = 0.0_f64;
    for i in 0..m {
        let a = hull[i];
        let b = hull[(i + 1) % m];
        let c = hull[(i + 2) % m];
        let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
        min_turn = if min_turn.is_nan() || cross.is_nan() {
            f64::NAN
        } else {
            min_turn.min(cross)
        };
        perim += (b.0 - a.0).hypot(b.1 - a.1);
    }
    let exact_perim = 110.0 + 2.0 * 850.0_f64.sqrt();
    let perim_err = (perim - exact_perim).abs();

    let ok = cells.len() == 24
        && m == 6
        && min_turn.is_finite()
        && min_turn > 0.0
        && perim.is_finite()
        && perim_err.is_finite()
        && perim_err < 1e-11;

    UseCaseResult::new(
        "P301",
        CAT25,
        "Andrew Monotone Chain 2D 볼록껍질(Convex Hull) 24개 뇌우 셀 외곽선 추출 및 공선·내부 셀 제거 검증",
        ok,
        format!(
            "입력={}셀->외곽={}정점, 최소CCW외적={min_turn:.1}, 둘레={perim:.3}km(오차={perim_err:.2e})",
            cells.len(),
            m
        ),
    )
}

fn p302_shoelace_centroid_and_winding_geofencing() -> UseCaseResult {
    // Non-convex L-shaped severe weather warning polygon (area = 600 + 300 = 900 km^2)
    let warning_poly = [
        (0.0, 0.0),
        (40.0, 0.0),
        (40.0, 15.0),
        (15.0, 15.0),
        (15.0, 35.0),
        (0.0, 35.0),
    ];
    let (area, (cx, cy)) = polygon_area_and_centroid(&warning_poly).unwrap();
    let area_err = (area - 900.0).abs();
    let centroid_err = (cx - 95.0 / 6.0).hypot(cy - 40.0 / 3.0);

    let interior_pts = [(10.0, 10.0), (30.0, 8.0), (8.0, 28.0)];
    let boundary_pts = [(25.0, 15.0), (15.0, 15.0), (0.0, 20.0)];
    // Includes (25.0, 25.0) inside the concave notch [15,40]x[15,35]
    let exterior_pts = [(25.0, 25.0), (-2.0, 10.0), (42.0, 5.0)];

    let in_ok = interior_pts
        .iter()
        .all(|&p| point_in_polygon_winding(&warning_poly, p).unwrap());
    let bnd_ok = boundary_pts
        .iter()
        .all(|&p| point_in_polygon_winding(&warning_poly, p).unwrap());
    let ext_ok = exterior_pts
        .iter()
        .all(|&p| !point_in_polygon_winding(&warning_poly, p).unwrap());

    let ok = area.is_finite()
        && cx.is_finite()
        && cy.is_finite()
        && area_err.is_finite()
        && area_err < 1e-11
        && centroid_err.is_finite()
        && centroid_err < 1e-11
        && in_ok
        && bnd_ok
        && ext_ok;

    UseCaseResult::new(
        "P302",
        CAT25,
        "Shoelace 다각형 면적·무게중심 및 Winding Number 점-다각형 판정 비볼록 호우특보 지오펜싱",
        ok,
        format!(
            "면적={area:.1}km²(오차={area_err:.2e}), 중심=({cx:.2},{cy:.2}), 내부/경계/외부 판정=9/9 정확"
        ),
    )
}

fn p303_sutherland_hodgman_radar_watershed_clipping() -> UseCaseResult {
    // River watershed [0, 30] x [0, 20] (600 km^2) intersected with convex CCW radar scan sector
    let watershed = [(0.0, 0.0), (30.0, 0.0), (30.0, 20.0), (0.0, 20.0)];
    let radar_sector_ccw = [(10.0, -5.0), (40.0, -5.0), (40.0, 15.0), (10.0, 25.0)];

    let clipped = sutherland_hodgman_clip_convex(&watershed, &radar_sector_ccw).unwrap();
    let (inter_area, (cx, cy)) = polygon_area_and_centroid(&clipped).unwrap();
    // Exact intersection: [10,30]x[0,20] (400) minus upper-right corner triangle 0.5 * 5 * (5/3) = 25/6 -> 2375/6
    let exact_area = 2375.0 / 6.0;
    let area_err = (inter_area - exact_area).abs();
    let all_inside_both = clipped.iter().all(|&v| {
        point_in_polygon_winding(&watershed, v).unwrap()
            && point_in_polygon_winding(&radar_sector_ccw, v).unwrap()
    });

    let ok = clipped.len() == 5
        && inter_area.is_finite()
        && cx.is_finite()
        && cy.is_finite()
        && area_err.is_finite()
        && area_err < 1e-11
        && all_inside_both;

    UseCaseResult::new(
        "P303",
        CAT25,
        "Sutherland-Hodgman 볼록 다각형 클리핑 기상레이더 관측 섹터-하천 유역 교차 유효면적 정밀 산출",
        ok,
        format!(
            "교차정점={}개, 교차면적={inter_area:.4}km²(참값 395.8333, 오차={area_err:.2e}), 중심=({cx:.2},{cy:.2})",
            clipped.len()
        ),
    )
}

fn p304_rdp_typhoon_track_polyline_compression() -> UseCaseResult {
    // 121-point recurving typhoon track across 4 synoptic legs + high-frequency radar fix jitter (<= 0.078 deg)
    let anchors = [
        (138.0_f64, 14.0_f64),
        (130.0, 18.0),
        (125.0, 24.0),
        (127.0, 31.0),
        (136.0, 38.0),
    ];
    let mut track = Vec::with_capacity(121);
    for step in 0..=120usize {
        let leg = (step / 30).min(3);
        let frac = ((step - leg * 30) as f64) / 30.0;
        let base_x = anchors[leg].0 + frac * (anchors[leg + 1].0 - anchors[leg].0);
        let base_y = anchors[leg].1 + frac * (anchors[leg + 1].1 - anchors[leg].1);
        let (jx, jy) = if step % 30 == 0 {
            (0.0, 0.0)
        } else {
            (
                0.06 * ((step as f64) * 1.7).sin(),
                0.05 * ((step as f64) * 2.3).cos(),
            )
        };
        track.push((base_x + jx, base_y + jy));
    }

    let epsilon = 0.22;
    let simp = rdp_simplify_polyline(&track, epsilon).unwrap();
    let reduction = 1.0 - (simp.len() as f64) / (track.len() as f64);

    let max_dev = max_nan(track.iter().map(|&p| {
        min_nan(
            simp.windows(2)
                .map(|seg| point_to_seg_dist(p, seg[0], seg[1])),
        )
    }));

    let ok = simp.len() >= 5
        && reduction.is_finite()
        && reduction > 0.70
        && max_dev.is_finite()
        && max_dev < epsilon
        && simp.first() == track.first()
        && simp.last() == track.last();

    UseCaseResult::new(
        "P304",
        CAT25,
        "비재귀 Ramer-Douglas-Peucker(RDP) 고해상도 전향 태풍 경로 폴리라인 압축 및 최대 편차 보장",
        ok,
        format!(
            "정점 {}->{}개(압축률={:.1}%), 최대경로편차={max_dev:.4}° < eps={epsilon:.2}°",
            track.len(),
            simp.len(),
            reduction * 100.0
        ),
    )
}

fn p305_kdtree2d_aws_station_nearest_and_radius() -> UseCaseResult {
    // 200 AWS stations across [125.0, 130.5] x [33.0, 38.8]
    let mut rng = Philox4x32::new(305, 1);
    let mut stations = Vec::with_capacity(200);
    for _ in 0..100 {
        let u = rng.next_uniform_f32x4();
        stations.push((125.0 + 5.5 * (u[0] as f64), 33.0 + 5.8 * (u[1] as f64)));
        stations.push((125.0 + 5.5 * (u[2] as f64), 33.0 + 5.8 * (u[3] as f64)));
    }
    let kdt = KdTree2D::build(&stations).unwrap();

    let radius = 0.85_f64;
    let mut nn_exact_matches = 0usize;
    let mut rad_exact_matches = 0usize;
    let mut max_dist_diff = 0.0_f64;
    let num_queries = 40usize;

    for q_i in 0..num_queries {
        let u = rng.next_uniform_f32x4();
        let q = (
            124.8 + 6.0 * (u[0] as f64) + 0.001 * (q_i as f64),
            32.8 + 6.2 * (u[1] as f64),
        );
        let (kd_idx, kd_pt, kd_dist) = kdt.nearest(q).unwrap();

        let mut bf_idx = 0usize;
        let mut bf_dist = f64::INFINITY;
        let mut bf_rad = Vec::new();
        for (idx, &s) in stations.iter().enumerate() {
            let d = (q.0 - s.0).hypot(q.1 - s.1);
            if d < bf_dist {
                bf_dist = d;
                bf_idx = idx;
            }
            if d <= radius {
                bf_rad.push(idx);
            }
        }
        let diff = (kd_dist - bf_dist).abs();
        max_dist_diff = max_nan([max_dist_diff, diff]);
        if kd_idx == bf_idx && kd_pt == stations[bf_idx] && diff < 1e-12 {
            nn_exact_matches += 1;
        }
        let kd_rad = kdt.radius_search(q, radius).unwrap();
        if kd_rad == bf_rad {
            rad_exact_matches += 1;
        }
    }

    let ok = stations.len() == 200
        && nn_exact_matches == num_queries
        && rad_exact_matches == num_queries
        && max_dist_diff.is_finite()
        && max_dist_diff < 1e-12;

    UseCaseResult::new(
        "P305",
        CAT25,
        "균형 2D KD-Tree 200개 AWS 기상관측소 최근접 이웃(Nearest) 및 반경 탐색 전수 일치 검증",
        ok,
        format!(
            "관측소=200개, 최근접일치={nn_exact_matches}/{num_queries}, 반경탐색일치={rad_exact_matches}/{num_queries}, 오차={max_dist_diff:.2e}"
        ),
    )
}

fn p306_voronoi_shepard_idw_raingauge_interpolation() -> UseCaseResult {
    let sites = [
        (0.0, 0.0),
        (12.0, 2.0),
        (25.0, 0.5),
        (4.0, 11.0),
        (15.0, 13.0),
        (28.0, 12.0),
        (1.5, 23.0),
        (11.0, 25.0),
        (24.0, 24.0),
        (8.0, 7.0),
        (19.0, 6.5),
        (18.0, 19.0),
    ];
    let rain_mm = [
        6.5, 14.0, 28.5, 11.0, 42.0, 55.0, 9.0, 24.0, 64.5, 18.0, 36.0, 49.5,
    ];
    let min_rain = min_nan(rain_mm);
    let max_rain = max_nan(rain_mm);

    let mut queries: Vec<(f64, f64)> = sites.to_vec();
    for ix in 0..4 {
        for iy in 0..4 {
            queries.push((3.2 + 6.3 * (ix as f64), 2.7 + 6.1 * (iy as f64)));
        }
    }

    let (cells, interp) = voronoi_idw_natural_interp(&sites, &rain_mm, &queries, 2.0).unwrap();

    // Exact coincidence at all 12 rain-gauge sites
    let gauge_err = max_nan((0..sites.len()).map(|i| (interp[i] - rain_mm[i]).abs()));
    let gauge_cells_ok = (0..sites.len()).all(|i| cells[i] == i);

    // Interior queries must match nearest Voronoi cell and remain strictly convex-bounded
    let mut interior_ok = true;
    for q_idx in sites.len()..queries.len() {
        let q = queries[q_idx];
        let expected_cell = (0..sites.len())
            .min_by(|&a, &b| {
                let da = (q.0 - sites[a].0).hypot(q.1 - sites[a].1);
                let db = (q.0 - sites[b].0).hypot(q.1 - sites[b].1);
                da.total_cmp(&db)
            })
            .unwrap();
        let val = interp[q_idx];
        if cells[q_idx] != expected_cell
            || !val.is_finite()
            || val <= min_rain
            || val >= max_rain
        {
            interior_ok = false;
        }
    }

    let ok = gauge_err.is_finite() && gauge_err == 0.0 && gauge_cells_ok && interior_ok;

    UseCaseResult::new(
        "P306",
        CAT25,
        "Voronoi 최근접 셀 분할 및 Shepard IDW 불규칙 우량계 관측망 강수량 무특이점 공간보간",
        ok,
        format!(
            "관측점일치오차={gauge_err:.1}mm, 내부보간범위=[{:.1},{:.1}]⊂[{min_rain:.1},{max_rain:.1}]mm/h",
            min_nan(interp[sites.len()..].iter().copied()),
            max_nan(interp[sites.len()..].iter().copied())
        ),
    )
}

fn p307_fenwick_tree_dynamic_precip_anomaly_qc() -> UseCaseResult {
    let n = 365usize;
    let mut anom = Vec::with_capacity(n);
    let mut ft = FenwickTreeF64::new(n).unwrap();

    for day in 0..n {
        let seasonal = 8.5 * (2.0 * PI * (day as f64 - 170.0) / 365.0).cos();
        let synoptic = 5.2 * ((day as f64) * 0.63).sin() - 2.1 * ((day as f64) * 1.37).cos();
        let val = seasonal + synoptic;
        anom.push(val);
        ft.add(day, val).unwrap();
    }

    // Apply 25 live Quality-Control (QC) daily rain-gauge adjustments
    for k in 0..25usize {
        let idx = (k * 14 + 7) % n;
        let delta = if k % 2 == 0 { 3.75 } else { -4.25 };
        anom[idx] += delta;
        ft.add(idx, delta).unwrap();
    }

    let windows = [
        (0, 90),
        (90, 151),
        (151, 243), // JJA monsoon season
        (243, 334),
        (0, 365),
        (45, 290),
        (180, 210),
    ];
    let mut max_err = 0.0_f64;
    for &(l, r) in &windows {
        let bit_sum = ft.range_sum(l, r).unwrap();
        let exact_sum = repro_sum_f64(&anom[l..r]);
        max_err = max_nan([max_err, (bit_sum - exact_sum).abs()]);
    }
    let jja_sum = ft.range_sum(151, 243).unwrap();
    let full_prefix = ft.prefix_sum(365).unwrap();
    max_err = max_nan([max_err, (full_prefix - repro_sum_f64(&anom)).abs()]);

    let ok = jja_sum.is_finite()
        && full_prefix.is_finite()
        && max_err.is_finite()
        && max_err < 1e-11;

    UseCaseResult::new(
        "P307",
        CAT25,
        "FenwickTreeF64 O(log N) 실시간 QC 보정 일강수 편차 누적합·장마철 구간합 vs 무오차 합산 검증",
        ok,
        format!(
            "365일 QC보정=25건, 여름철(JJA)편차합={jja_sum:.2}mm, repro_sum 최대오차={max_err:.2e}"
        ),
    )
}

fn p308_segment_tree_minmax_multidecade_heatwave_coldsnap() -> UseCaseResult {
    let n = 2_400usize;
    let mut temps: Vec<f64> = (0..n)
        .map(|h| {
            let annual = 14.0 - 16.5 * (2.0 * PI * (h as f64) / 800.0).cos();
            let diurnal = 4.8 * (2.0 * PI * (h as f64) / 24.0).sin();
            annual + diurnal
        })
        .collect();
    temps[412] = 39.6; // extreme heatwave record
    temps[1_605] = -19.4; // extreme cold-snap record

    let mut seg = SegmentTreeMinMax::build(&temps).unwrap();

    // 20 live station homogenization point updates
    for u in 0..20usize {
        let idx = (u * 113 + 29) % n;
        let new_val = if u == 5 {
            40.8
        } else if u == 14 {
            -21.2
        } else {
            temps[idx] + 0.6 * ((u as f64) - 10.0)
        };
        temps[idx] = new_val;
        seg.update(idx, new_val).unwrap();
    }

    let mut max_err = 0.0_f64;
    for q in 0..30usize {
        let l = (q * 73) % (n - 40);
        let span = 1 + (q * 89) % (n - l);
        let r = l + span;
        let (s_min, s_max) = seg.range_min_max(l, r).unwrap();
        let bf_min = min_nan(temps[l..r].iter().copied());
        let bf_max = max_nan(temps[l..r].iter().copied());
        max_err = max_nan([max_err, (s_min - bf_min).abs(), (s_max - bf_max).abs()]);
    }
    let (global_min, global_max) = seg.range_min_max(0, n).unwrap();

    let ok = global_min.is_finite()
        && global_max.is_finite()
        && (global_min - (-21.2)).abs() < 1e-12
        && (global_max - 40.8).abs() < 1e-12
        && max_err.is_finite()
        && max_err == 0.0;

    UseCaseResult::new(
        "P308",
        CAT25,
        "SegmentTreeMinMax O(log N) 장기 시계열 기온 폭염·한파 구간 최소/최대 질의 및 동적 갱신 검증",
        ok,
        format!(
            "시계열={n}시간, 전역한파={global_min:.1}°C/폭염={global_max:.1}°C, 30개구간 오차={max_err:.1}"
        ),
    )
}

fn p309_suffix_array_kasai_lcp_metar_motif() -> UseCaseResult {
    let stream = b"METAR RKSI 020500Z 25018G32KT 1200 +TSRA BKN008CB OVC020 22/21 Q0998 RMK SLP982 | \
METAR RKSS 020500Z 25018G32KT 1200 +TSRA BKN008CB OVC020 23/21 Q0999 | \
METAR RKPC 020500Z 19012KT 9999 FEW020 26/22 Q1004";

    let (sa, lcp) = suffix_array_and_kasai_lcp(stream).unwrap();

    let mut sa_sorted = true;
    for pair in sa.windows(2) {
        if stream[pair[0]..] >= stream[pair[1]..] {
            sa_sorted = false;
        }
    }

    let (best_rank, &best_len) = lcp
        .iter()
        .enumerate()
        .max_by_key(|&(_, &len)| len)
        .unwrap();
    let pos_a = sa[best_rank - 1];
    let pos_b = sa[best_rank];
    let motif = core::str::from_utf8(&stream[pos_b..(pos_b + best_len)]).unwrap();
    let expected_motif = " 020500Z 25018G32KT 1200 +TSRA BKN008CB OVC020 2";

    let ok = sa.len() == stream.len()
        && lcp[0] == 0
        && sa_sorted
        && pos_a != pos_b
        && best_len == expected_motif.len()
        && motif == expected_motif
        && &stream[pos_a..(pos_a + best_len)] == expected_motif.as_bytes();

    UseCaseResult::new(
        "P309",
        CAT25,
        "Prefix-Doubling 접미사 배열(Suffix Array) & Kasai O(N) LCP 종관 METAR 스콜선 최장 반복 모티프 탐지",
        ok,
        format!(
            "전문={}B, 최장반복모티프={}B(\"{}\")",
            stream.len(),
            best_len,
            motif.trim()
        ),
    )
}

fn p310_bwt_rle_wmo_gts_bulletin_lossless_roundtrip() -> UseCaseResult {
    // 16 repetitive WMO GTS SYNOP/METAR station bulletins differing only in station code
    let mut raw = Vec::with_capacity(1_120);
    for st in 0..16u8 {
        let line = format!(
            "ZCZC WMO_GTS_AAXX_020600Z_471{:02}_WIND25015KT_VIS9999_QNH1013_TEMP22_DEW18=\n",
            st
        );
        raw.extend_from_slice(line.as_bytes());
    }

    let (primary_idx, runs) = bwt_rle_encode(&raw).unwrap();
    let decoded = bwt_rle_decode(primary_idx, &runs).unwrap();
    let total_run_bytes: usize = runs.iter().map(|&(_, cnt)| cnt).sum();
    let ratio = (raw.len() as f64) / (runs.len() as f64);

    let ok = decoded == raw
        && total_run_bytes == raw.len()
        && runs.len() < raw.len() / 2
        && ratio.is_finite()
        && ratio > 2.5;

    UseCaseResult::new(
        "P310",
        CAT25,
        "Burrows-Wheeler 변환(BWT) + RLE WMO GTS 기상전신 스트림 무손실 압축 및 비트 완전 복원",
        ok,
        format!(
            "원본={}B -> BWT런={}개(런압축비={ratio:.2}x < N/2), 무손실일치={}",
            raw.len(),
            runs.len(),
            decoded == raw
        ),
    )
}

fn p311_bloom_filter_drifting_buoy_deduplication() -> UseCaseResult {
    // m = 14,000 bits, k = 7 Kirsch-Mitzenmacher double hashes for 1,000 marine buoy packet IDs
    let mut bf = BloomFilter::new(14_000, 7).unwrap();
    let n_inserted = 1_000usize;
    for id in 0..n_inserted {
        let pkt = format!("WMO-BUOY-20270102-PKT-{id:05}");
        bf.insert(pkt.as_bytes());
    }

    let mut false_negatives = 0usize;
    for id in 0..n_inserted {
        let pkt = format!("WMO-BUOY-20270102-PKT-{id:05}");
        if !bf.may_contain(pkt.as_bytes()) {
            false_negatives += 1;
        }
    }

    let n_unseen = 4_000usize;
    let mut false_positives = 0usize;
    for id in 10_000..(10_000 + n_unseen) {
        let pkt = format!("WMO-BUOY-20270102-PKT-{id:05}");
        if bf.may_contain(pkt.as_bytes()) {
            false_positives += 1;
        }
    }
    let fpr = (false_positives as f64) / (n_unseen as f64);

    let ok = false_negatives == 0 && fpr.is_finite() && fpr < 0.03;

    UseCaseResult::new(
        "P311",
        CAT25,
        "Kirsch-Mitzenmacher BloomFilter 전지구 해양 표류부이 1,000개 패킷 중복 제거(위음성 0%)",
        ok,
        format!(
            "위음성={false_negatives}/1000(0.00%), 실측위양성률={:.3}%({false_positives}/{n_unseen} < 3%)",
            fpr * 100.0
        ),
    )
}

fn p312_hyperloglog_lightning_strike_cardinality() -> UseCaseResult {
    // Precision p = 10 -> 2^10 = 1,024 bytes (1 KiB) estimating 20,000 distinct lightning strikes
    let mut hll = HyperLogLog::new(10).unwrap();
    let true_distinct = 20_000u64;
    for strike in 0..true_distinct {
        let hash_id = 0x4C54_4732_0000_0000u64 | strike;
        hll.add(hash_id);
        if strike < 10_000 {
            // Overlapping TOA sensor duplicate report must not inflate cardinality
            hll.add(hash_id);
        }
    }

    let est = hll.estimate();
    let rel_err = (est - (true_distinct as f64)).abs() / (true_distinct as f64);

    let ok = est.is_finite() && rel_err.is_finite() && rel_err < 0.05;

    UseCaseResult::new(
        "P312",
        CAT25,
        "HyperLogLog(p=10, 1KiB 레지스터) 광역 낙뢰 관측망 20,000개 고유 방전 이벤트 기수 추정",
        ok,
        format!(
            "참값={true_distinct}건, HLL추정={est:.1}건, 상대오차={:.2}% (< 5%)",
            rel_err * 100.0
        ),
    )
}

fn p313_crc32_ieee_radiosonde_burst_error_integrity() -> UseCaseResult {
    let std_vec_crc = crc32_ieee(b"123456789");
    let frame = *b"RS41-SONDE:STN=47108;P=500.0hPa;T=-18.4C;RH=62%;WIND=265/48KT\r\n";
    let ref_crc = crc32_ieee(&frame);

    // Inject 240 burst error patterns (lengths 1..=32 bits across frame offsets)
    let mut total_bursts = 0usize;
    let mut detected = 0usize;
    for offset in 0..(frame.len() - 4) {
        for &mask in &[
            0x0000_0001u32,
            0x0000_001Fu32,
            0x0000_A55Au32,
            0x8001_1001u32,
        ] {
            let mut corrupted = frame;
            let bytes = mask.to_le_bytes();
            for j in 0..4 {
                corrupted[offset + j] ^= bytes[j];
            }
            total_bursts += 1;
            if crc32_ieee(&corrupted) != ref_crc {
                detected += 1;
            }
        }
    }

    let ok = std_vec_crc == 0xCBF4_3926 && total_bursts > 200 && detected == total_bursts;

    UseCaseResult::new(
        "P313",
        CAT25,
        "IEEE 802.3 CRC-32 표준 벡터(0xCBF43926) 및 라디오존데 텔레메트리 연집 비트오류 100% 검출",
        ok,
        format!("표준벡터=0x{std_vec_crc:08X}, 연집오류검출={detected}/{total_bursts}(100.0%)"),
    )
}

fn p314_hamming84_secded_uhf_telemetry_recovery() -> UseCaseResult {
    let payload = *b"AWS-47108:T=+14.2C;P=1013.2hPa\r\n";
    let mut codewords = Vec::with_capacity(payload.len() * 2);
    for &byte in &payload {
        codewords.push(hamming84_secded_encode(byte & 0x0F).unwrap());
        codewords.push(hamming84_secded_encode(byte >> 4).unwrap());
    }

    // Inject 1-bit flip in EVERY codeword and recover exact multi-byte payload
    let mut recovered = Vec::with_capacity(payload.len());
    let mut corrected_total = 0usize;
    for (pair_idx, &[cw_lo, cw_hi]) in codewords.as_chunks::<2>().0.iter().enumerate() {
        let b_lo = (pair_idx * 3 + 1) % 8;
        let b_hi = (pair_idx * 5 + 2) % 8;
        let (lo, c1) = hamming84_secded_decode(cw_lo ^ (1u8 << b_lo)).unwrap();
        let (hi, c2) = hamming84_secded_decode(cw_hi ^ (1u8 << b_hi)).unwrap();
        corrected_total += c1 + c2;
        recovered.push(lo | (hi << 4));
    }

    // Inject 2-bit flip in EVERY codeword and verify 100% DED rejection
    let mut double_flagged = 0usize;
    for (idx, &cw) in codewords.iter().enumerate() {
        let b1 = idx % 8;
        let b2 = (idx + 3) % 8;
        if hamming84_secded_decode(cw ^ (1u8 << b1) ^ (1u8 << b2)).is_err() {
            double_flagged += 1;
        }
    }

    let ok = recovered.as_slice() == payload.as_slice()
        && corrected_total == codewords.len()
        && double_flagged == codewords.len();

    UseCaseResult::new(
        "P314",
        CAT25,
        "확장 Hamming(8,4) SECDED UHF 기상 텔레메트리 단일 비트오류 100% 복원 및 2비트 오류 검출",
        ok,
        format!(
            "1비트정정={corrected_total}/{}코드워드(페이로드 100% 일치), 2비트검출={double_flagged}/{}",
            codewords.len(),
            codewords.len()
        ),
    )
}

fn p315_sha256_fips180_nwp_checkpoint_avalanche() -> UseCaseResult {
    const NIST_ABC: [u8; 32] = [
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22,
        0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00,
        0x15, 0xad,
    ];
    let abc_ok = sha256_digest(b"abc") == NIST_ABC;

    // 256-byte NWP model state checkpoint buffer
    let mut ckpt = [0u8; 256];
    for (i, slot) in ckpt.iter_mut().enumerate() {
        *slot = (i as u8).wrapping_mul(37).wrapping_add(0x5A);
    }
    let ref_hash = sha256_digest(&ckpt);

    let mut min_flipped = u32::MAX;
    let mut sum_flipped = 0u32;
    let trials = 16usize;
    for t in 0..trials {
        let mut mutated = ckpt;
        mutated[t * 16] ^= 1u8 << (t % 8);
        let h_mut = sha256_digest(&mutated);
        let flipped: u32 = ref_hash
            .iter()
            .zip(h_mut.iter())
            .map(|(&a, &b)| (a ^ b).count_ones())
            .sum();
        min_flipped = min_flipped.min(flipped);
        sum_flipped += flipped;
    }
    let avg_flipped = (sum_flipped as f64) / (trials as f64);

    let ok = abc_ok
        && sha256_digest(&ckpt) == ref_hash
        && min_flipped >= 100
        && avg_flipped.is_finite()
        && (110.0..=146.0).contains(&avg_flipped);

    UseCaseResult::new(
        "P315",
        CAT25,
        "FIPS 180-4 SHA-256 순수 Rust 수치예보 체크포인트 무결성 및 1비트 변조 쇄도효과(Avalanche) 검증",
        ok,
        format!(
            "NIST \"abc\" 일치={abc_ok}, 1비트변조 최소반전={min_flipped}/256bit, 평균={avg_flipped:.1}bit"
        ),
    )
}

fn p316_hmac_sha256_wmo_emergency_warning_auth() -> UseCaseResult {
    // RFC 4231 Test Case 2 prefix verification
    let rfc_mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
    let rfc_ok = rfc_mac[0..4] == [0x5b, 0xdc, 0xc1, 0x46];

    // 80-byte (> 64B block size) shared agency authentication key
    let agency_key =
        b"KMA-WMO-EMERGENCY-CAP-SIGNING-MASTER-KEY-2027-TSUNAMI-TYPHOON-AUTH-SECRET-BLOCK!";
    let bulletin = b"WMO-CAP-KR-2027-TY09: MAX_WIND=54MPS; STORM_SURGE=3.8M; EVAC=COASTAL_ZONES";
    let valid_tag = hmac_sha256(agency_key, bulletin);

    let verify_ct = |k: &[u8], m: &[u8], expected: &[u8; 32]| -> bool {
        let tag = hmac_sha256(k, m);
        let diff = tag
            .iter()
            .zip(expected.iter())
            .fold(0u8, |acc, (&a, &b)| acc | (a ^ b));
        diff == 0
    };

    let mut tampered_msg = *bulletin;
    tampered_msg[49] = b'0'; // downgrade 3.8M -> 0.8M storm surge
    let mut tampered_tag = valid_tag;
    tampered_tag[31] ^= 0x01;

    let auth_pass = verify_ct(agency_key, bulletin, &valid_tag);
    let reject_msg = !verify_ct(agency_key, &tampered_msg, &valid_tag);
    let reject_key = !verify_ct(b"FORGED-KEY", bulletin, &valid_tag);
    let reject_tag = !verify_ct(agency_key, bulletin, &tampered_tag);

    let ok = rfc_ok && auth_pass && reject_msg && reject_key && reject_tag;

    UseCaseResult::new(
        "P316",
        CAT25,
        "RFC 2104 HMAC-SHA256 WMO 긴급 태풍·폭풍해일 특보 메시지 서명 인증 및 위변조 차단",
        ok,
        format!(
            "RFC4231일치={rfc_ok}, 정상특보인증={auth_pass}, 본문/키/태그 위변조 차단=3/3 성공"
        ),
    )
}

fn p317_miller_rabin_deterministic_carmichael_mersenne() -> UseCaseResult {
    let carmichaels = [561_u64, 1_105, 1_729, 2_465, 6_601, 41_041, 3_215_031_751];
    let all_carmichael_rejected = carmichaels.iter().all(|&n| !miller_rabin_is_prime_u64(n));

    let m31 = (1_u64 << 31) - 1; // 2^31 - 1 = 2,147,483,647
    let m61 = (1_u64 << 61) - 1; // 2^61 - 1 = 2,305,843,009,213,693,951
    let m23_comp = (1_u64 << 23) - 1; // 47 * 178481 (Mersenne composite)
    let max_u64_prime = 18_446_744_073_709_551_557_u64; // 2^64 - 59

    let m31_ok = miller_rabin_is_prime_u64(m31);
    let m61_ok = miller_rabin_is_prime_u64(m61);
    let max_p_ok = miller_rabin_is_prime_u64(max_u64_prime);
    let m23_rejected = !miller_rabin_is_prime_u64(m23_comp);

    let ok = all_carmichael_rejected && m31_ok && m61_ok && max_p_ok && m23_rejected;

    UseCaseResult::new(
        "P317",
        CAT25,
        "결정론적 64-bit Miller-Rabin 소수 판정 카마이클 수(561·1729·41041) 기각 및 메르센 소수 인증",
        ok,
        format!(
            "카마이클기각=7/7, M31(2^31-1)={m31_ok}, M61(2^61-1)={m61_ok}, M23합성수기각={m23_rejected}"
        ),
    )
}

fn p318_shamir_threshold_secret_sharing_satellite_key() -> UseCaseResult {
    let prime_p = (1_u64 << 31) - 1;
    let cmd_key = 1_847_293_615_u64;
    let shares = shamir_split_gf_p(cmd_key, 3, 5, prime_p, 31_808).unwrap();

    // Every 3-of-5 agency coalition (10 combinations) must reconstruct exact command key
    let mut three_ok = 0usize;
    for i in 0..5 {
        for j in (i + 1)..5 {
            for k in (j + 1)..5 {
                let rec =
                    shamir_reconstruct_gf_p(&[shares[i], shares[j], shares[k]], prime_p).unwrap();
                if rec == cmd_key {
                    three_ok += 1;
                }
            }
        }
    }

    // Any 2-of-5 coalition (10 pairs) under degree-2 polynomial cannot recover cmd_key via 2-point Lagrange
    let mut two_blocked = 0usize;
    for i in 0..5 {
        for j in (i + 1)..5 {
            let guess = shamir_reconstruct_gf_p(&[shares[i], shares[j]], prime_p).unwrap();
            if guess != cmd_key {
                two_blocked += 1;
            }
        }
    }

    let ok = shares.len() == 5 && three_ok == 10 && two_blocked == 10;

    UseCaseResult::new(
        "P318",
        CAT25,
        "Shamir (3,5) 유한체 GF(2^31-1) 임계값 비밀분산 정지기상위성 비상 명령키 복원 및 2지분 노출방지",
        ok,
        format!("3기관연합 복원성공={three_ok}/10(키={cmd_key}), 2기관연합 복원차단={two_blocked}/10"),
    )
}

// ============================================================================
// Category 26 (`P319`..=`P335`): Spectral, FEM, Quadrature, ODEs, QP & NMF
// ============================================================================

fn p319_lanczos_mgs_sparse_spatial_covariance_eigenmodes() -> UseCaseResult {
    // 20x20 symmetric sparse spatial covariance matrix using exact dyadic rationals (0-ULP f32/f64 parity)
    let n = 20usize;
    let mut dense = vec![0.0_f64; n * n];
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();

    for i in 0..n {
        let diag = if i < 3 {
            12.0 - 2.0 * (i as f64)
        } else {
            3.5 + 0.125 * (i as f64)
        };
        dense[i * n + i] = diag;
        rows.push(i as u32);
        cols.push(i as u32);
        vals.push(diag as f32);

        if i + 1 < n {
            let v1 = -0.875_f64;
            dense[i * n + i + 1] = v1;
            dense[(i + 1) * n + i] = v1;
            rows.extend_from_slice(&[i as u32, (i + 1) as u32]);
            cols.extend_from_slice(&[(i + 1) as u32, i as u32]);
            vals.extend_from_slice(&[v1 as f32, v1 as f32]);
        }
        if i + 2 < n {
            let v2 = 0.375_f64;
            dense[i * n + i + 2] = v2;
            dense[(i + 2) * n + i] = v2;
            rows.extend_from_slice(&[i as u32, (i + 2) as u32]);
            cols.extend_from_slice(&[(i + 2) as u32, i as u32]);
            vals.extend_from_slice(&[v2 as f32, v2 as f32]);
        }
    }

    let csr = CooMatrix::new(n, n, rows, cols, vals).unwrap().to_csr_radix();
    // Subspace steps_m = 15 (< n = 20) with two-pass MGS reorthogonalization
    let ritz = lanczos_top_eigen_csr(&csr, 15, 319).unwrap();
    let jacobi = jacobi_symmetric_eigen_f64(n, &dense, 60).unwrap();

    let top1_err = (ritz[0] - jacobi.eigenvalues[0]).abs();
    let top2_err = (ritz[1] - jacobi.eigenvalues[1]).abs();

    let ok = ritz[0].is_finite()
        && top1_err.is_finite()
        && top2_err.is_finite()
        && top1_err < 1e-10
        && top2_err < 1e-9;

    UseCaseResult::new(
        "P319",
        CAT26,
        "대칭 Lanczos(2회 MGS 재직교화) 희소 공간공분산(CsrMatrix) 지배 고유모드 추출 vs Jacobi 검증",
        ok,
        format!(
            "Krylov m=15/20, λ1={:.6}(Jacobi오차={top1_err:.2e}), λ2={:.6}(오차={top2_err:.2e})",
            ritz[0], ritz[1]
        ),
    )
}

fn p320_pade_matrix_exp_coriolis_inertial_energy() -> UseCaseResult {
    // Coupled Coriolis inertial oscillation d/dt [u, v]^T = [[0, f], [-f, 0]] [u, v]^T over 48 hours
    let f_cor = 1.0e-4_f64;
    let t_end = 172_800.0_f64; // 48 h -> f*T = 17.28 rad (6 scaling-and-squaring stages)
    let theta = f_cor * t_end;
    let a_t = [0.0, theta, -theta, 0.0];
    let exp_at = pade_matrix_exp_f64(2, &a_t).unwrap();

    let (u0, v0) = (1.2_f64, -1.6_f64);
    let e0 = u0 * u0 + v0 * v0; // 4.0 m^2/s^2
    let u_t = exp_at[0] * u0 + exp_at[1] * v0;
    let v_t = exp_at[2] * u0 + exp_at[3] * v0;
    let e_t = u_t * u_t + v_t * v_t;

    let u_exact = u0 * theta.cos() + v0 * theta.sin();
    let v_exact = -u0 * theta.sin() + v0 * theta.cos();
    let state_err = (u_t - u_exact).hypot(v_t - v_exact);
    let energy_err = (e_t - e0).abs();

    let ok = e_t.is_finite()
        && state_err.is_finite()
        && energy_err.is_finite()
        && energy_err < 1e-13
        && state_err < 1e-13;

    UseCaseResult::new(
        "P320",
        CAT26,
        "Higham [6/6] 스케일링-제곱 Padé 행렬지수 exp(AT) 48시간 코리올리 관성진동 운동에너지 보존",
        ok,
        format!(
            "fT={theta:.2}rad, 운동에너지 E0={e0:.1}->ET={e_t:.13}(|ΔE|={energy_err:.2e}), 상태오차={state_err:.2e}"
        ),
    )
}

fn p321_fem_1d_layered_snow_soil_thermal_conduction() -> UseCaseResult {
    // 2-layer snow (a1=1.0 on [0,0.5]) / frozen soil (a2=4.0 on [0.5,1.0]) reaction-diffusion -(a T')' + c T = f
    // Exact flux-continuous analytical solution:
    //   [0, 0.5]: T1(x) = 1 - 4(x - 0.5) + 0.5 sin(2 pi x)  -> a1 T1'(0.5-) = -(4 + pi)
    //   [0.5, 1]: T2(x) = 1 - 1(x - 0.5) + 0.125 sin(2 pi x) -> a2 T2'(0.5+) = -(4 + pi)
    let n_elem = 200usize;
    let n_nodes = n_elem + 1;
    let c_react = 1.0_f64;
    let x_nodes: Vec<f64> = (0..n_nodes).map(|i| (i as f64) / (n_elem as f64)).collect();

    let exact_t = |x: f64| -> f64 {
        if x <= 0.5 {
            1.0 - 4.0 * (x - 0.5) + 0.5 * (2.0 * PI * x).sin()
        } else {
            1.0 - (x - 0.5) + 0.125 * (2.0 * PI * x).sin()
        }
    };

    let diff_elem: Vec<f64> = (0..n_elem)
        .map(|e| {
            let mid = 0.5 * (x_nodes[e] + x_nodes[e + 1]);
            if mid < 0.5 {
                1.0
            } else {
                4.0
            }
        })
        .collect();
    let react_elem = vec![c_react; n_elem];
    let rhs_nodal: Vec<f64> = x_nodes
        .iter()
        .map(|&x| 2.0 * PI * PI * (2.0 * PI * x).sin() + c_react * exact_t(x))
        .collect();

    let u_fem = fem_1d_reaction_diffusion(
        &x_nodes,
        &diff_elem,
        &react_elem,
        &rhs_nodal,
        exact_t(0.0),
        exact_t(1.0),
    )
    .unwrap();

    let max_err = max_nan(
        x_nodes
            .iter()
            .zip(u_fem.iter())
            .map(|(&x, &uh)| (uh - exact_t(x)).abs()),
    );
    let interface_t = u_fem[n_elem / 2];

    let ok = interface_t.is_finite() && max_err.is_finite() && max_err < 1e-3;

    UseCaseResult::new(
        "P321",
        CAT26,
        "1D P1 모자 기저 유한요소법(FEM) 적설-동토 2층 불연속 열전도 경계값 문제 및 플럭스 연속 검증",
        ok,
        format!(
            "격자={n_elem}요소(열전도비 1:4), 경계면온도={interface_t:.5}(참값 1.0), 최대오차={max_err:.2e}"
        ),
    )
}

fn p322_chebyshev_spectral_diff_and_helmholtz_bvp() -> UseCaseResult {
    // N = 16 Chebyshev-Gauss-Lobatto collocation on u(x) = exp(0.6 x) cos(1.2 x)
    let n_poly = 16usize;
    let alpha = 0.6_f64;
    let beta = 1.2_f64;
    let lambda = 2.5_f64;

    let u_exact = |x: f64| (alpha * x).exp() * (beta * x).cos();
    let du_exact =
        |x: f64| (alpha * x).exp() * (alpha * (beta * x).cos() - beta * (beta * x).sin());
    let d2u_exact = |x: f64| {
        (alpha * x).exp()
            * ((alpha * alpha - beta * beta) * (beta * x).cos() - 2.0 * alpha * beta * (beta * x).sin())
    };

    let (x_cgl, d_mat) = chebyshev_diff_matrix(n_poly).unwrap();
    let m = n_poly + 1;
    let u_nodal: Vec<f64> = x_cgl.iter().map(|&x| u_exact(x)).collect();
    let mut du_num = vec![0.0_f64; m];
    for i in 0..m {
        let mut acc = 0.0_f64;
        for j in 0..m {
            acc += d_mat[i * m + j] * u_nodal[j];
        }
        du_num[i] = acc;
    }
    let diff_err = max_nan(
        x_cgl
            .iter()
            .zip(du_num.iter())
            .map(|(&x, &duh)| (duh - du_exact(x)).abs()),
    );

    let (x_bvp, u_bvp) = chebyshev_helmholtz_bvp_1d(
        n_poly,
        lambda,
        u_exact(-1.0),
        u_exact(1.0),
        |x| -d2u_exact(x) + lambda * u_exact(x),
    )
    .unwrap();
    let bvp_err = max_nan(
        x_bvp
            .iter()
            .zip(u_bvp.iter())
            .map(|(&x, &uh)| (uh - u_exact(x)).abs()),
    );

    let ok = diff_err.is_finite()
        && bvp_err.is_finite()
        && diff_err < 1e-11
        && bvp_err < 1e-11;

    UseCaseResult::new(
        "P322",
        CAT26,
        "Chebyshev-Gauss-Lobatto(N=16) 스펙트럼 미분행렬 및 1D Helmholtz BVP 지수적 스펙트럼 수렴 검증",
        ok,
        format!("N={n_poly} 스펙트럼 미분오차={diff_err:.2e}, Helmholtz BVP 최대오차={bvp_err:.2e}"),
    )
}

fn p323_adaptive_gauss_kronrod_voigt_spectral_line() -> UseCaseResult {
    // Sharply peaked pseudo-Voigt infrared absorption line on [-10, 10] cm^-1 (gamma=0.005, sigma=0.02)
    let gamma = 0.005_f64;
    let sigma = 0.02_f64;
    let profile = |nu: f64| -> f64 {
        let lorentz = (0.7 / PI) * gamma / (nu * nu + gamma * gamma);
        let gauss = (0.3 / (sigma * PI.sqrt())) * (-(nu * nu) / (sigma * sigma)).exp();
        lorentz + gauss
    };

    let (integral, est_err) =
        adaptive_gauss_kronrod_g7k15(-10.0, 10.0, 1e-12, 256, profile).unwrap();
    let exact = 0.3 + (1.4 / PI) * (10.0 / gamma).atan();
    let abs_err = (integral - exact).abs();

    let ok = integral.is_finite()
        && est_err.is_finite()
        && abs_err.is_finite()
        && abs_err < 1e-11
        && est_err <= 1e-12;

    UseCaseResult::new(
        "P323",
        CAT26,
        "적응형 Gauss-Kronrod G7-K15 구적법 첨예 적외선 흡수 Voigt 스펙트럼 선형 함수 고정밀 적분",
        ok,
        format!("적분값={integral:.12}(참값={exact:.12}), 실제오차={abs_err:.2e}, 추정오차={est_err:.2e}"),
    )
}

fn p324_cubic_natural_spline_radiosonde_lapse_rate() -> UseCaseResult {
    // Radiosonde sounding from surface (288.15 K) to lower stratosphere 16 km (216.15 K), T''(0)=T''(16)=0
    let t_true = |z: f64| 288.15 - 4.5 * z + 6.0 * (PI * z / 8.0).sin();
    let dt_true = |z: f64| -4.5 + (6.0 * PI / 8.0) * (PI * z / 8.0).cos();

    let z_mandatory = [
        0.0_f64, 0.75, 1.5, 2.6, 3.8, 5.0, 6.2, 7.5, 8.8, 10.0, 11.2, 12.5, 13.8, 15.0, 16.0,
    ];
    let t_mandatory: Vec<f64> = z_mandatory.iter().map(|&z| t_true(z)).collect();
    let spline = CubicNaturalSpline::fit(&z_mandatory, &t_mandatory).unwrap();

    let knot_err = max_nan(
        z_mandatory
            .iter()
            .zip(t_mandatory.iter())
            .map(|(&z, &t)| (spline.eval(z).unwrap() - t).abs()),
    );

    let mut max_val_err = 0.0_f64;
    let mut max_lapse_err = 0.0_f64;
    for k in 0..=64usize {
        let z = 16.0 * (k as f64) / 64.0;
        let t_hat = spline.eval(z).unwrap();
        let dt_hat = spline.eval_deriv(z).unwrap();
        max_val_err = max_nan([max_val_err, (t_hat - t_true(z)).abs()]);
        max_lapse_err = max_nan([max_lapse_err, (dt_hat - dt_true(z)).abs()]);
    }

    let ok = knot_err.is_finite()
        && max_val_err.is_finite()
        && max_lapse_err.is_finite()
        && knot_err < 1e-12
        && max_val_err < 5e-3
        && max_lapse_err < 2e-2;

    UseCaseResult::new(
        "P324",
        CAT26,
        "자연 3차 스플라인(CubicNaturalSpline) 표준대기 라디오존데 지정기압면 기온 및 기온감률(dT/dz) 보간",
        ok,
        format!(
            "지정면오차={knot_err:.2e}K, 전고도기온오차={max_val_err:.2e}K, 감률오차={max_lapse_err:.2e}K/km"
        ),
    )
}

fn p325_barycentric_chebyshev_runge_suppression() -> UseCaseResult {
    // Runge function f(x) = 1 / (1 + 25 x^2) on [-1, 1] at N = 24 CGL nodes vs N = 24 equispaced nodes
    let n = 24usize;
    let runge = |x: f64| 1.0 / (1.0 + 25.0 * x * x);

    let f_cgl: Vec<f64> = (0..=n)
        .map(|j| runge((PI * (j as f64) / (n as f64)).cos()))
        .collect();

    // Equispaced nodes & binomial barycentric weights w_j = (-1)^j C(N, j)
    let x_eq: Vec<f64> = (0..=n)
        .map(|j| -1.0 + 2.0 * (j as f64) / (n as f64))
        .collect();
    let f_eq: Vec<f64> = x_eq.iter().map(|&x| runge(x)).collect();
    let mut w_eq = vec![1.0_f64; n + 1];
    for j in 1..=n {
        w_eq[j] = -w_eq[j - 1] * ((n - j + 1) as f64) / (j as f64);
    }

    let eval_equi = |qx: f64| -> f64 {
        for j in 0..=n {
            if (qx - x_eq[j]).abs() <= 1e-14 {
                return f_eq[j];
            }
        }
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for j in 0..=n {
            let term = w_eq[j] / (qx - x_eq[j]);
            num += term * f_eq[j];
            den += term;
        }
        num / den
    };

    let mut cheb_max_err = 0.0_f64;
    let mut equi_max_err = 0.0_f64;
    for k in 0..=200usize {
        let qx = -1.0 + 2.0 * (k as f64) / 200.0;
        let exact = runge(qx);
        let c_val = barycentric_chebyshev_interp(&f_cgl, qx).unwrap();
        let e_val = eval_equi(qx);
        cheb_max_err = max_nan([cheb_max_err, (c_val - exact).abs()]);
        equi_max_err = max_nan([equi_max_err, (e_val - exact).abs()]);
    }

    let ok = cheb_max_err.is_finite()
        && equi_max_err.is_finite()
        && cheb_max_err < 0.02
        && equi_max_err > 20.0;

    UseCaseResult::new(
        "P325",
        CAT26,
        "Salzer 무게중심 체비쇼프 보간(N=24) Runge 현상 억제 vs 등간격 다항식 경계 발산 대조 검증",
        ok,
        format!(
            "Chebyshev 최대오차={cheb_max_err:.4}(< 0.02) vs 등간격 Lagrange 발산오차={equi_max_err:.1}"
        ),
    )
}

fn p326_savitzky_golay_5pt_lidar_inversion_gradient() -> UseCaseResult {
    // 1) Exact quadratic polynomial preservation across interior + boundaries
    let dz = 0.025_f64;
    let n = 81usize;
    let quad_vals: Vec<f64> = (0..n)
        .map(|i| {
            let z = (i as f64) * dz;
            285.0 + 3.4 * z - 1.25 * z * z
        })
        .collect();
    let (q_smooth, q_deriv) = savitzky_golay_quadratic_5pt(&quad_vals, dz).unwrap();
    let quad_err = max_nan((0..n).map(|i| {
        let z = (i as f64) * dz;
        let e_v = (q_smooth[i] - quad_vals[i]).abs();
        let e_d = (q_deriv[i] - (3.4 - 2.5 * z)).abs();
        e_v.max(e_d)
    }));

    // 2) Noisy Raman lidar temperature inversion profile T(z) = 282 + 4 tanh((z - 1.0)/0.35)
    let mut rng = Philox4x32::new(326, 1);
    let mut noisy_t = Vec::with_capacity(n);
    let mut exact_dt = Vec::with_capacity(n);
    for i in 0..n {
        let z = (i as f64) * dz;
        let u = (z - 1.0) / 0.35;
        let clean = 282.0 + 4.0 * u.tanh();
        let sech = 1.0 / u.cosh();
        exact_dt.push((4.0 / 0.35) * sech * sech);
        let noise = 0.18 * (rng.next_normal_f32x4()[0] as f64);
        noisy_t.push(clean + noise);
    }

    let (_, sg_dt) = savitzky_golay_quadratic_5pt(&noisy_t, dz).unwrap();
    let sg_rmse = (sg_dt
        .iter()
        .zip(exact_dt.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / (n as f64))
        .sqrt();
    let fd_rmse = ((0..(n - 1))
        .map(|i| (((noisy_t[i + 1] - noisy_t[i]) / dz) - exact_dt[i]).powi(2))
        .sum::<f64>()
        / ((n - 1) as f64))
        .sqrt();

    let ok = quad_err.is_finite()
        && sg_rmse.is_finite()
        && fd_rmse.is_finite()
        && quad_err < 1e-10
        && sg_rmse < 0.45 * fd_rmse;

    UseCaseResult::new(
        "P326",
        CAT26,
        "5점 2차 Savitzky-Golay 필터 라이다 기온역전층 연직 경도(dT/dz) 잡음 억제 및 2차 곡률 보존",
        ok,
        format!(
            "2차다항식오차={quad_err:.2e}, 역전층 dT/dz RMSE: 차분={fd_rmse:.2}->SG={sg_rmse:.2}K/km"
        ),
    )
}

fn p327_brent_root_radiative_convective_equilibrium() -> UseCaseResult {
    // Nonlinear blackbody + ice-albedo + water-vapor greenhouse radiative equilibrium F(T_eq) = 0
    let s0 = 1_361.0_f64;
    let sigma_sb = 5.670_374_419e-8_f64;
    let evals = Cell::new(0usize);

    let flux_balance = |t: f64| -> f64 {
        evals.set(evals.get() + 1);
        let albedo = 0.30 - 0.04 * ((t - 275.0) / 15.0).tanh();
        let emiss = 0.612 - 0.015 * ((t - 285.0) / 20.0).tanh();
        0.25 * s0 * (1.0 - albedo) - emiss * sigma_sb * t.powi(4)
    };

    let (t_eq, iters) = brent_root_find(240.0, 320.0, 5e-13, 50, flux_balance).unwrap();
    let total_evals = evals.get();
    let residual = flux_balance(t_eq).abs();

    let ok = t_eq.is_finite()
        && residual.is_finite()
        && (284.0..=293.0).contains(&t_eq)
        && residual < 1e-12
        && total_evals < 15
        && iters < 15;

    UseCaseResult::new(
        "P327",
        CAT26,
        "Brent-Dekker 구간 보장 근 탐색 얼음-알베도·수증기 피드백 복사-대류 평형온도 초고속 수렴",
        ok,
        format!(
            "평형온도 T_eq={t_eq:.6}K, 에너지잔차={residual:.2e}W/m², 함수평가={total_evals}회(< 15)"
        ),
    )
}

fn p328_broyden_coupled_land_surface_heat_moisture_balance() -> UseCaseResult {
    // Coupled 2-variable land-surface sensible/latent heat & Clausius-Clapeyron moisture balance
    let r_sw_lw_in = 690.0_f64;
    let sigma_sb = 5.670_374_419e-8_f64;
    let emiss = 0.97_f64;
    let rho = 1.18_f64;
    let cp = 1_004.0_f64;
    let lv = 2.501e6_f64;
    let ch_u = 1.5e-3 * 4.5;
    let g_soil = 8.0_f64;
    let t_air = 296.0_f64;
    let q_air = 0.010_f64;
    let t_soil = 293.0_f64;
    let beta_wet = 0.65_f64;

    let q_sat = |t_k: f64| -> f64 {
        let t_c = t_k - 273.15;
        0.0038 * (17.67 * t_c / (t_c + 243.5)).exp()
    };

    let system = |x: &[f64]| -> Vec<f64> {
        let ts = x[0];
        let qs = x[1];
        let lw_out = emiss * sigma_sb * ts.powi(4);
        let sensible = rho * cp * ch_u * (ts - t_air);
        let latent = rho * lv * ch_u * (qs - q_air);
        let ground = g_soil * (ts - t_soil);
        let f1 = r_sw_lw_in - lw_out - sensible - latent - ground;
        let f2 = 1_000.0 * (qs - beta_wet * q_sat(ts) - (1.0 - beta_wet) * q_air);
        vec![f1, f2]
    };

    let (sol, res_norm, iters) =
        broyden_nonlinear_solve(&[295.0, 0.011], 1e-11, 50, system).unwrap();
    let check_res = system(&sol);
    let exact_norm = check_res[0].hypot(check_res[1]);

    let ok = sol[0].is_finite()
        && sol[1].is_finite()
        && res_norm.is_finite()
        && exact_norm.is_finite()
        && exact_norm < 1e-9
        && sol[0] > t_air
        && sol[1] > q_air
        && iters < 30;

    UseCaseResult::new(
        "P328",
        CAT26,
        "Good Broyden 준뉴턴 Rank-1 비선형 해법 무야코비안 지표면 현열·잠열·수분 결합 평형 방정식 풀이",
        ok,
        format!(
            "반복={iters}회, 지표온도 Ts={:.3}K, 비습 qs={:.5}kg/kg, 잔차노름={exact_norm:.2e}",
            sol[0], sol[1]
        ),
    )
}

fn p329_implicit_backward_euler_stiff_cloud_chemistry() -> UseCaseResult {
    // Stiff coupled cloud-radical relaxation: eigenvalues lambda_1 = -10^4, lambda_2 = -1.0 at dt = 0.05
    // Q = (1/sqrt(5)) [[2, -1], [1, 2]], A = Q diag(-10000, -1) Q^T
    let inv_s5 = 1.0 / 5.0_f64.sqrt();
    let q00 = 2.0 * inv_s5;
    let q01 = -inv_s5;
    let q10 = inv_s5;
    let q11 = 2.0 * inv_s5;
    let (lam1, lam2) = (-10_000.0_f64, -1.0_f64);

    let a00 = q00 * lam1 * q00 + q01 * lam2 * q01;
    let a01 = q00 * lam1 * q10 + q01 * lam2 * q11;
    let a10 = a01;
    let a11 = q10 * lam1 * q10 + q11 * lam2 * q11;

    let z0 = [1.0_f64, 1.0_f64];
    let y0 = [q00 * z0[0] + q01 * z0[1], q10 * z0[0] + q11 * z0[1]];
    let rhs = |_t: f64, y: &[f64]| -> Vec<f64> {
        vec![a00 * y[0] + a01 * y[1], a10 * y[0] + a11 * y[1]]
    };

    // t in [0, 3.5] with 70 steps -> exact dt = 0.05 (|lam1 * dt| = 500 >> 2.785 RK4 stability limit!)
    let t_end = 3.5_f64;
    let steps = 70usize;
    let y_be = implicit_backward_euler_ode(&y0, 0.0, t_end, steps, rhs).unwrap();

    let z_exact = [(lam1 * t_end).exp(), (lam2 * t_end).exp()];
    let y_exact = [
        q00 * z_exact[0] + q01 * z_exact[1],
        q10 * z_exact[0] + q11 * z_exact[1],
    ];
    let be_err = max_nan([
        (y_be[0] - y_exact[0]).abs(),
        (y_be[1] - y_exact[1]).abs(),
    ]);

    // Verify explicit RK4 at the exact same dt = 0.05 explodes past 1e50 within just 8 steps
    let dt = 0.05_f64;
    let mut y_rk4 = y0;
    for _ in 0..8 {
        let k1 = rhs(0.0, &y_rk4);
        let k2 = rhs(
            0.0,
            &[y_rk4[0] + 0.5 * dt * k1[0], y_rk4[1] + 0.5 * dt * k1[1]],
        );
        let k3 = rhs(
            0.0,
            &[y_rk4[0] + 0.5 * dt * k2[0], y_rk4[1] + 0.5 * dt * k2[1]],
        );
        let k4 = rhs(0.0, &[y_rk4[0] + dt * k3[0], y_rk4[1] + dt * k3[1]]);
        y_rk4[0] += (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]);
        y_rk4[1] += (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]);
    }
    let rk4_norm = y_rk4[0].hypot(y_rk4[1]);

    let ok = y_be[0].is_finite()
        && y_be[1].is_finite()
        && be_err.is_finite()
        && be_err < 5e-3
        && (!rk4_norm.is_finite() || rk4_norm > 1e50);

    UseCaseResult::new(
        "P329",
        CAT26,
        "L-안정 암시적 Backward Euler 강성(Stiff, λ=-10^4) 구름화학 이완 적분 vs 명시적 RK4 발산 억제",
        ok,
        format!(
            "Δt=0.05(|λ1·Δt|=500), 암시적 BE 오차={be_err:.2e}(< 5e-3) vs 명시적 RK4 8스텝={rk4_norm:.2e}(폭주)"
        ),
    )
}

fn p330_rk45_dormand_prince_nonlinear_gravity_oscillation() -> UseCaseResult {
    // Nonlinear Brunt-Vaisala / Duffing parcel oscillation: z'' + N0^2 z + beta z^3 = 0
    let n0_sq = 1.0_f64;
    let beta = 0.5_f64;
    let amp = 1.2_f64;

    // Exact analytical nonlinear period T = 4 * int_0^(pi/2) dtheta / sqrt(N0^2 + 0.5*beta*A^2*(1 + cos^2 theta))
    let (quarter_int, _) =
        adaptive_gauss_kronrod_g7k15(0.0, 0.5 * PI, 1e-13, 128, |theta| {
            let c = theta.cos();
            1.0 / (n0_sq + 0.5 * beta * amp * amp * (1.0 + c * c)).sqrt()
        })
        .unwrap();
    let two_periods = 8.0 * quarter_int;

    let energy = |z: f64, w: f64| 0.5 * w * w + 0.5 * n0_sq * z * z + 0.25 * beta * z.powi(4);
    let e0 = energy(amp, 0.0);

    let (y_end, accepted) = rk45_dormand_prince_adaptive(
        &[amp, 0.0],
        0.0,
        two_periods,
        1e-8,
        1e-10,
        5_000,
        |_t, y| vec![y[1], -n0_sq * y[0] - beta * y[0].powi(3)],
    )
    .unwrap();

    let state_err = (y_end[0] - amp).hypot(y_end[1]);
    let e_err = (energy(y_end[0], y_end[1]) - e0).abs();

    let ok = y_end[0].is_finite()
        && y_end[1].is_finite()
        && state_err.is_finite()
        && e_err.is_finite()
        && state_err < 1e-6
        && e_err < 1e-7;

    UseCaseResult::new(
        "P330",
        CAT26,
        "Dormand-Prince RK45 적응형 시간적분 비선형 Brunt-Väisälä/Duffing 중력진동 엄밀 주기 복귀 검증",
        ok,
        format!(
            "2주기 T={two_periods:.4}s(채택={accepted}스텝), 복귀상태오차={state_err:.2e}(< 1e-6), 에너지오차={e_err:.2e}"
        ),
    )
}

fn p331_velocity_verlet_symplectic_wave_packet_hamiltonian() -> UseCaseResult {
    // 2-DOF coupled anharmonic wave-packet Hamiltonian: H = 0.5*(p1^2+p2^2) + 0.5*(q1^2+q2^2) + 0.25*kappa*(q1-q2)^4
    let mass = 1.0_f64;
    let kappa = 0.4_f64;
    let dt = 0.01_f64;
    let steps = 4_000usize;
    let q0 = [1.0_f64, -0.5_f64];
    let p0 = [0.4_f64, 0.7_f64];

    let hamiltonian = |q: &[f64], p: &[f64]| -> f64 {
        0.5 * (p[0] * p[0] + p[1] * p[1]) / mass
            + 0.5 * (q[0] * q[0] + q[1] * q[1])
            + 0.25 * kappa * (q[0] - q[1]).powi(4)
    };
    let force = |q: &[f64]| -> Vec<f64> {
        let diff3 = kappa * (q[0] - q[1]).powi(3);
        vec![-q[0] - diff3, -q[1] + diff3]
    };

    let e0 = hamiltonian(&q0, &p0);
    let (q_vv, p_vv) = velocity_verlet_symplectic(&q0, &p0, mass, dt, steps, force).unwrap();
    let e_vv = hamiltonian(&q_vv, &p_vv);
    let rel_vv = (e_vv - e0).abs() / e0;

    // Non-symplectic explicit Forward Euler drift over the exact same 4,000 steps
    let mut q_eu = q0.to_vec();
    let mut p_eu = p0.to_vec();
    for _ in 0..steps {
        let f = force(&q_eu);
        q_eu[0] += dt * p_eu[0] / mass;
        q_eu[1] += dt * p_eu[1] / mass;
        p_eu[0] += dt * f[0];
        p_eu[1] += dt * f[1];
    }
    let rel_euler = (hamiltonian(&q_eu, &p_eu) - e0).abs() / e0;

    let ok = e_vv.is_finite()
        && rel_vv.is_finite()
        && rel_euler.is_finite()
        && rel_vv < 1e-4
        && rel_euler > 0.30;

    UseCaseResult::new(
        "P331",
        CAT26,
        "심플렉틱 Velocity-Verlet 4,000스텝 비선형 파동패킷 해밀토니안 에너지 보존 vs 비심플렉틱 표류 억제",
        ok,
        format!(
            "4,000스텝 |ΔE/E0|: Verlet={rel_vv:.2e}(< 1e-4) vs 명시적 Euler={rel_euler:.2e}(세속 표류)"
        ),
    )
}

fn p332_projected_gradient_box_qp_precip_flux_blending() -> UseCaseResult {
    // 5-sensor variational QPE precipitation flux weight blending with box constraints 0 <= w_i <= 1
    let n = 5usize;
    let q_spd = [
        4.0, 0.6, 0.2, 0.0, 0.1,
        0.6, 3.5, 0.4, 0.2, 0.0,
        0.2, 0.4, 3.0, 0.5, 0.2,
        0.0, 0.2, 0.5, 4.5, 0.3,
        0.1, 0.0, 0.2, 0.3, 2.8,
    ];
    // Chosen so unconstrained optimum has components < 0, > 1, and interior in (0, 1)
    let c_lin = [1.8, -5.2, -1.35, 2.1, -1.7];
    let lo = [0.0; 5];
    let hi = [1.0; 5];

    let w = projected_gradient_box_qp(n, &q_spd, &c_lin, &lo, &hi, 500, 1e-12).unwrap();

    // Verify primal box feasibility and exact KKT projected-gradient stationarity ||w - clamp(w - grad, 0, 1)||_inf
    let mut grad = [0.0_f64; 5];
    for i in 0..n {
        let mut s = c_lin[i];
        for j in 0..n {
            s += q_spd[i * n + j] * w[j];
        }
        grad[i] = s;
    }
    let kkt_res = max_nan((0..n).map(|i| (w[i] - (w[i] - grad[i]).clamp(0.0, 1.0)).abs()));
    let feasible = w.iter().all(|&wi| wi.is_finite() && (0.0..=1.0).contains(&wi));
    let has_lo_active = w.iter().any(|&wi| wi < 1e-9);
    let has_hi_active = w.iter().any(|&wi| wi > 1.0 - 1e-9);
    let has_interior = w.iter().any(|&wi| wi > 0.1 && wi < 0.9);

    let ok = feasible
        && kkt_res.is_finite()
        && kkt_res < 1e-10
        && has_lo_active
        && has_hi_active
        && has_interior;

    UseCaseResult::new(
        "P332",
        CAT26,
        "사영 기울기 Box-QP(0 ≤ w ≤ 1) 다중센서 강수 플럭스 변분 융합 및 KKT 상보성 정상성 검증",
        ok,
        format!(
            "최적가중치=[{:.2},{:.2},{:.2},{:.2},{:.2}], KKT정상성잔차={kkt_res:.2e}",
            w[0], w[1], w[2], w[3], w[4]
        ),
    )
}

fn p333_augmented_lagrangian_eq_qp_mass_conserving_wind() -> UseCaseResult {
    // Sasaki 3D mass-conserving wind divergence adjustment across 2 coupled grid cells (6 face fluxes, 2 eqs)
    let (n, m_eq) = (6usize, 2usize);
    let mut q_spd = vec![0.0_f64; n * n];
    let weights = [1.0, 1.0, 1.0, 1.0, 4.0, 4.0]; // vertical velocity changes penalized 4x stronger
    for (i, &wi) in weights.iter().enumerate() {
        q_spd[i * n + i] = wi;
    }
    let u0 = [8.4_f64, 5.1, -2.3, 3.8, 0.9, -0.7]; // raw divergent wind observations
    let c_lin: Vec<f64> = (0..n).map(|i| -weights[i] * u0[i]).collect();

    // Cell 1 continuity: u1 - u0 + v1 + w1 = 0; Cell 2 continuity (sharing face u1): u2 - u1 + v2 + w2 = 0
    let a_eq = [
        -1.0, 1.0, 1.0, 0.0, 1.0, 0.0,
         0.0, -1.0, 0.0, 1.0, 0.0, 1.0,
    ];
    let b_eq = [0.0, 0.0];

    let div_norm = |u: &[f64]| -> f64 {
        let r0 = (0..n).map(|j| a_eq[j] * u[j]).sum::<f64>() - b_eq[0];
        let r1 = (0..n).map(|j| a_eq[n + j] * u[j]).sum::<f64>() - b_eq[1];
        r0.hypot(r1)
    };
    let init_div = div_norm(&u0);

    let (u_adj, mult) =
        augmented_lagrangian_eq_qp(n, m_eq, &q_spd, &c_lin, &a_eq, &b_eq, 30).unwrap();
    let final_div = div_norm(&u_adj);

    let kkt_stat = max_nan((0..n).map(|i| {
        let grad_i = weights[i] * (u_adj[i] - u0[i]);
        let at_lam_i = a_eq[i] * mult[0] + a_eq[n + i] * mult[1];
        (grad_i + at_lam_i).abs()
    }));

    let ok = init_div.is_finite()
        && final_div.is_finite()
        && kkt_stat.is_finite()
        && init_div > 1.5
        && final_div < 1e-9
        && kkt_stat < 1e-9;

    UseCaseResult::new(
        "P333",
        CAT26,
        "증강 라그랑주 등식제약 QP(Augmented Lagrangian) 3차원 바람장 질량보존 무발산 변분 보정",
        ok,
        format!(
            "발산잔차 ||Au-b||: 보정전={init_div:.3} -> 보정후={final_div:.2e}, KKT잔차={kkt_stat:.2e}"
        ),
    )
}

fn p334_nmf_lee_seung_pm25_source_apportionment() -> UseCaseResult {
    // 12 urban-coastal receptor samples x 8 chemical species (Al, Si, Na, Cl, SO4, NH4, NO3, EC) from 3 sources
    let (m, n, k) = (12usize, 8usize, 3usize);
    // Source profiles H_true (3 x 8): [Asian Dust, Marine Sea-Salt, Urban Secondary Sulfate/Nitrate]
    let h_true: [[f64; 8]; 3] = [
        [1.20, 2.10, 0.08, 0.04, 0.12, 0.05, 0.06, 0.05],
        [0.04, 0.06, 1.45, 2.20, 0.18, 0.03, 0.04, 0.02],
        [0.06, 0.10, 0.05, 0.03, 1.85, 0.95, 1.35, 0.65],
    ];
    let w_true: [[f64; 3]; 12] = [
        [1.4, 0.2, 0.3],
        [0.1, 1.5, 0.2],
        [0.2, 0.1, 1.6],
        [1.1, 0.9, 0.2],
        [0.2, 1.1, 1.0],
        [1.0, 0.2, 1.2],
        [1.7, 0.4, 0.1],
        [0.3, 1.6, 0.4],
        [0.1, 0.3, 1.8],
        [0.8, 0.7, 0.9],
        [1.3, 0.1, 0.7],
        [0.4, 1.2, 0.6],
    ];

    let mut v_mat = vec![0.0_f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0_f64;
            for src in 0..k {
                sum += w_true[i][src] * h_true[src][j];
            }
            // Small deterministic non-negative analytical noise <= 0.008
            let jitter = 0.004 * (1.0 + (((i * 7 + j * 13) as f64) * 0.9).sin());
            v_mat[i * n + j] = sum + jitter;
        }
    }

    let (w, h, frob_rmse) = nmf_lee_seung(m, n, &v_mat, k, 600, 334).unwrap();
    let all_nonneg = w.iter().all(|&x| x.is_finite() && x >= 0.0)
        && h.iter().all(|&x| x.is_finite() && x >= 0.0);

    let mut sq_err = 0.0_f64;
    for i in 0..m {
        for j in 0..n {
            let mut wh = 0.0_f64;
            for a in 0..k {
                wh += w[i * k + a] * h[a * n + j];
            }
            sq_err += (v_mat[i * n + j] - wh).powi(2);
        }
    }
    let check_rmse = (sq_err / ((m * n) as f64)).sqrt();

    let ok = all_nonneg
        && frob_rmse.is_finite()
        && check_rmse.is_finite()
        && frob_rmse < 0.05
        && (frob_rmse - check_rmse).abs() < 1e-11;

    UseCaseResult::new(
        "P334",
        CAT26,
        "Lee-Seung 비음수 행렬분해(NMF) 도시-연안 복합 PM2.5 수용모델 황사·해염·2차황산염 오염원 분리",
        ok,
        format!("관측행렬=12x8(k=3 오염원), 비음수보장={all_nonneg}, 복원 Frobenius RMSE={frob_rmse:.4}(< 0.05)"),
    )
}

fn p335_hybrid_lanczos_pade_gauss_kronrod_damped_wave() -> UseCaseResult {
    // Coupled 6-node damped gravity-wave system: eta'' + 2*gamma*eta' + K*eta = 0
    // Verifies exact Lyapunov dissipation identity E(0) - E(T) == 2*gamma * int_0^T ||eta'(t)||_2^2 dt
    // combining Lanczos (spectrum of sparse K), Padé exp(t G) (12x12 generator), and Gauss-Kronrod quadrature!
    let n = 6usize;
    let gamma = 0.35_f64;
    let t_end = 1.6_f64;

    let mut k_dense = vec![0.0_f64; n * n];
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for i in 0..n {
        let d = 3.0 + 0.25 * (i as f64);
        k_dense[i * n + i] = d;
        rows.push(i as u32);
        cols.push(i as u32);
        vals.push(d as f32);
        if i + 1 < n {
            let off = -1.0_f64;
            k_dense[i * n + i + 1] = off;
            k_dense[(i + 1) * n + i] = off;
            rows.extend_from_slice(&[i as u32, (i + 1) as u32]);
            cols.extend_from_slice(&[(i + 1) as u32, i as u32]);
            vals.extend_from_slice(&[off as f32, off as f32]);
        }
    }
    let k_csr = CooMatrix::new(n, n, rows, cols, vals).unwrap().to_csr_radix();
    let eigs = lanczos_top_eigen_csr(&k_csr, n, 335).unwrap();
    let trace_k: f64 = (0..n).map(|i| k_dense[i * n + i]).sum();
    let trace_err = (repro_sum_f64(&eigs) - trace_k).abs();

    // Build 12x12 phase-space generator G = [[0, I], [-K, -2*gamma*I]]
    let dim = 2 * n;
    let mut g_mat = vec![0.0_f64; dim * dim];
    for i in 0..n {
        g_mat[i * dim + (n + i)] = 1.0;
        g_mat[(n + i) * dim + (n + i)] = -2.0 * gamma;
        for j in 0..n {
            g_mat[(n + i) * dim + j] = -k_dense[i * n + j];
        }
    }

    let x0 = [
        1.1_f64, -0.6, 0.4, -0.3, 0.5, -0.2, // initial wave displacement eta(0)
        0.3, 0.5, -0.4, 0.2, -0.3, 0.6,      // initial wave velocity eta'(0)
    ];

    let wave_energy = |state: &[f64]| -> f64 {
        let eta = &state[0..n];
        let vel = &state[n..dim];
        let kin: f64 = 0.5 * vel.iter().map(|&v| v * v).sum::<f64>();
        let mut pot = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                pot += 0.5 * eta[i] * k_dense[i * n + j] * eta[j];
            }
        }
        kin + pot
    };

    let propagate = |t: f64| -> Vec<f64> {
        let tg: Vec<f64> = g_mat.iter().map(|&g| t * g).collect();
        let exp_tg = pade_matrix_exp_f64(dim, &tg).unwrap();
        let mut xt = vec![0.0_f64; dim];
        for i in 0..dim {
            let mut s = 0.0_f64;
            for j in 0..dim {
                s += exp_tg[i * dim + j] * x0[j];
            }
            xt[i] = s;
        }
        xt
    };

    let e0 = wave_energy(&x0);
    let e_end = wave_energy(&propagate(t_end));
    let (dissipated, _) = adaptive_gauss_kronrod_g7k15(0.0, t_end, 1e-12, 128, |t| {
        let xt = propagate(t);
        let vel_sq: f64 = xt[n..dim].iter().map(|&v| v * v).sum();
        2.0 * gamma * vel_sq
    })
    .unwrap();

    let energy_balance_err = ((e0 - e_end) - dissipated).abs();

    let ok = e0.is_finite()
        && e_end.is_finite()
        && dissipated.is_finite()
        && trace_err.is_finite()
        && energy_balance_err.is_finite()
        && eigs.last().copied().unwrap_or(0.0) > gamma * gamma
        && trace_err < 1e-11
        && energy_balance_err < 1e-11;

    UseCaseResult::new(
        "P335",
        CAT26,
        "Lanczos + Padé exp(tG) + Gauss-Kronrod 3중 결합 감쇠 중력파 연산자 스펙트럼 소산 에너지 항등식 검증",
        ok,
        format!(
            "Lanczos tr오차={trace_err:.2e}, E(0)-E(T)={:.6} vs GK소산적분={dissipated:.6}(오차={energy_balance_err:.2e})",
            e0 - e_end
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_p301_to_p335() {
        let res = run_p301_to_p335();
        assert_eq!(res.len(), 35, "expected exactly 35 use-case results");
        for (idx, r) in res.iter().enumerate() {
            let expected_id = format!("P{:03}", 301 + idx);
            assert_eq!(r.id, expected_id, "ID mismatch at index {idx}");
            let expected_cat = if 301 + idx <= 318 { CAT25 } else { CAT26 };
            assert_eq!(r.category, expected_cat, "Category mismatch for {}", r.id);
            assert!(
                r.passed,
                "Use case {} ({}) FAILED: {}",
                r.id, r.title, r.metric_summary
            );
        }
    }
}
