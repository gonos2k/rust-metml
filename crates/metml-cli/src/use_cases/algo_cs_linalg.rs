//! Use Cases `P201`..=`P235`:
//! - Category 19 (`P201`..=`P218`): Graph, Network Flow, Dynamic Programming, String/Entropy & Spectral Signal Processing
//! - Category 20 (`P219`..=`P235`): Numerical Linear Algebra, Sparse Krylov/Multigrid, Convex Optimization & LQR Control

use super::UseCaseResult;
use core::f64::consts::PI;
use metml_core::{
    bellman_ford_shortest_paths, dijkstra_shortest_path, dinic_max_flow_min_cut, dwt_db4_1d,
    dwt_haar_1d, dynamic_time_warping_dtw, fft_radix2_inplace, floyd_warshall_apsp,
    huffman_encode_decode, hungarian_min_cost_assignment, idwt_db4_1d, idwt_haar_1d, kmp_search,
    knapsack_01_dp, kruskal_mst, levenshtein_edit_distance, reservoir_sample_vitter, tarjan_scc,
    topological_sort_kahn, welch_psd_f64, CountMinSketch, Philox4x32,
};
use metml_tensor::{
    admm_lasso, cholesky_decompose_f64, cholesky_solve_f64, csr_conjugate_gradient_f64,
    csr_gmres_f64, csr_preconditioned_cg_f64, dlqr_gain_and_riccati, fista_lasso,
    householder_qr_f64, jacobi_symmetric_eigen_f64, lbfgs_minimize, levenberg_marquardt,
    lu_solve_f64, multigrid_vcycle_poisson_1d, pinv_svd_f64, qr_least_squares_f64,
    simplex_lp_maximize, svd_jacobi_f64, CooMatrix,
};

const CAT19: &str = "19. 그래프·네트워크플로우·동적계획·신호처리";
const CAT20: &str = "20. 수치선형대수·크릴로프·볼록최적화·최적제어";

#[inline]
fn max_nan(iter: impl IntoIterator<Item = f64>) -> f64 {
    iter.into_iter().fold(0.0_f64, |acc, x| {
        if acc.is_nan() || x.is_nan() {
            f64::NAN
        } else {
            acc.max(x)
        }
    })
}

pub fn run_p201_to_p235() -> Vec<UseCaseResult> {
    vec![
        p201_fft_barometric_tide_and_parseval(),
        p202_welch_psd_turbulence_peak_detection(),
        p203_haar_wavelet_cold_front_jump_detection(),
        p204_daubechies4_wavelet_denoising_and_exact_inverse(),
        p205_dijkstra_storm_weighted_aviation_reroute(),
        p206_bellman_ford_tailwind_energy_and_neg_cycle(),
        p207_floyd_warshall_aws_backhaul_apsp(),
        p208_kruskal_mst_union_find_island_aws_network(),
        p209_dinic_max_flow_min_cut_watershed_flood_routing(),
        p210_hungarian_bipartite_dropsonde_aircraft_assignment(),
        p211_tarjan_scc_atmospheric_chemical_feedback_cycles(),
        p212_kahn_topological_sort_nwp_workflow_dag(),
        p213_knapsack_01_dp_satellite_payload_channel_selection(),
        p214_dtw_phase_shifted_hydrograph_alignment(),
        p215_levenshtein_edit_distance_metar_station_repair(),
        p216_kmp_linear_pattern_search_grib_stream(),
        p217_huffman_optimal_prefix_coding_shannon_bound(),
        p218_count_min_sketch_and_vitter_reservoir_sampling(),
        p219_lu_partial_pivoting_geostrophic_balance_solve(),
        p220_cholesky_spd_background_covariance_kalman_solve(),
        p221_householder_qr_overdetermined_lapse_rate_fit(),
        p222_jacobi_symmetric_eigendecomposition_principal_axes(),
        p223_jacobi_svd_eckart_young_low_rank_weather_compression(),
        p224_moore_penrose_pseudoinverse_ill_conditioned_radiance(),
        p225_sparse_csr_conjugate_gradient_elliptic_pressure(),
        p226_jacobi_preconditioned_cg_anisotropic_grid_speedup(),
        p227_restarted_gmres_nonsymmetric_advection_diffusion(),
        p228_geometric_multigrid_vcycle_1d_poisson(),
        p229_lbfgs_armijo_rosenbrock_valley_minimization(),
        p230_levenberg_marquardt_radar_zr_power_law_inversion(),
        p231_fista_lasso_compressed_sensing_wave_source_recovery(),
        p232_admm_lasso_cholesky_consensus_parity(),
        p233_simplex_lp_multi_reservoir_flood_hydropower_dispatch(),
        p234_discrete_lqr_riccati_weather_drone_gust_stabilization(),
        p235_tikhonov_ridge_fredholm_temperature_retrieval(),
    ]
}

// ============================================================================
// Category 19: P201..=P218
// ============================================================================

fn p201_fft_barometric_tide_and_parseval() -> UseCaseResult {
    let n = 64usize;
    // 64-hour surface pressure anomaly with diurnal (k=64/24~bin 3) & semidiurnal (bin 6) components
    let mut sig: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let t = (i as f64) / (n as f64);
            let p = 1.2 * (2.0 * PI * 3.0 * t).cos() + 2.1 * (2.0 * PI * 6.0 * t).sin();
            (p, 0.0)
        })
        .collect();
    let e_time: f64 = sig.iter().map(|&(r, im)| r * r + im * im).sum();
    let orig = sig.clone();
    fft_radix2_inplace(&mut sig, false).unwrap();
    let e_freq: f64 = sig.iter().map(|&(r, im)| r * r + im * im).sum::<f64>() / (n as f64);
    let peak_bin = (1..n / 2)
        .max_by(|&a, &b| {
            let ma = sig[a].0.hypot(sig[a].1);
            let mb = sig[b].0.hypot(sig[b].1);
            ma.total_cmp(&mb)
        })
        .unwrap();
    fft_radix2_inplace(&mut sig, true).unwrap();
    let rec_err = max_nan(
        sig.iter()
            .zip(orig.iter())
            .map(|(a, b)| (a.0 - b.0).abs() + a.1.abs()),
    );
    let ok = peak_bin == 6 && (e_time - e_freq).abs() < 1e-11 && rec_err < 1e-13;
    UseCaseResult::new(
        "P201",
        CAT19,
        "Cooley-Tukey Radix-2 FFT/IFFT 파세발 에너지 보존 및 반일주기 기압조석 주파수 분리",
        ok,
        format!("주피크 bin={peak_bin}, 파세발 오차={:.2e}, IFFT 복원오차={rec_err:.2e}", (e_time - e_freq).abs()),
    )
}

fn p202_welch_psd_turbulence_peak_detection() -> UseCaseResult {
    let n = 256usize;
    let mut rng = Philox4x32::new(202, 1);
    let sig: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / 64.0; // fs = 64 Hz, window = 64 -> bin k = k Hz
            2.5 * (2.0 * PI * 9.0 * t).sin()
                + 1.1 * (2.0 * PI * 18.0 * t).cos()
                + 0.35 * (rng.next_normal_f32x4()[0] as f64)
        })
        .collect();
    let psd = welch_psd_f64(&sig, 64, 32).unwrap();
    let dom_bin = (1..psd.len())
        .max_by(|&a, &b| psd[a].total_cmp(&psd[b]))
        .unwrap();
    let noise_median = psd[25];
    let snr = psd[dom_bin] / noise_median.max(1e-12);
    let ok = dom_bin == 9 && psd[18] > noise_median * 8.0 && snr > 25.0;
    UseCaseResult::new(
        "P202",
        CAT19,
        "Welch Hann 윈도우 평균 전력스펙트럼밀도(PSD) 난류 와류 지배 진동수 및 고조파 검출",
        ok,
        format!("지배 진동수={dom_bin}Hz(참값 9Hz), 2차 고조파 PSD={:.2}, SNR={snr:.1}x", psd[18]),
    )
}

fn p203_haar_wavelet_cold_front_jump_detection() -> UseCaseResult {
    // Temperature time series with an abrupt -9 K cold-frontal passage between t=15 and t=16
    let mut temp = vec![0.0; 32];
    for (i, slot) in temp.iter_mut().enumerate() {
        let base = if i < 16 { 295.0 } else { 286.0 };
        *slot = base + 0.15 * ((i as f64) * 0.3).sin();
    }
    // Shift jump onto an intra-pair boundary (index 14 -> 15) so level-1 detail captures it sharpest
    temp[15] = 286.1;
    let (approx, detail) = dwt_haar_1d(&temp).unwrap();
    let max_idx = (0..detail.len())
        .max_by(|&a, &b| detail[a].abs().total_cmp(&detail[b].abs()))
        .unwrap();
    let rec = idwt_haar_1d(&approx, &detail).unwrap();
    let rec_err = max_nan(rec.iter().zip(temp.iter()).map(|(a, b)| (a - b).abs()));
    let ok = max_idx == 7 && detail[max_idx].abs() > 5.0 && rec_err < 1e-12;
    UseCaseResult::new(
        "P203",
        CAT19,
        "직교 Haar 이산 웨이블릿(DWT/IDWT) 한랭전선 통과 급격 기온 하강 시점 다해상도 국소화",
        ok,
        format!("전선 급변 디테일 인덱스={max_idx}(t=14..15), |d_max|={:.2}, 복원오차={rec_err:.2e}", detail[max_idx].abs()),
    )
}

fn p204_daubechies4_wavelet_denoising_and_exact_inverse() -> UseCaseResult {
    let n = 64usize;
    let mut rng = Philox4x32::new(204, 7);
    let clean: Vec<f64> = (0..n)
        .map(|i| (2.0 * PI * (i as f64) / (n as f64)).sin() + 0.5 * (4.0 * PI * (i as f64) / (n as f64)).cos())
        .collect();
    let noisy: Vec<f64> = clean
        .iter()
        .map(|&c| c + 0.28 * (rng.next_normal_f32x4()[0] as f64))
        .collect();

    // Verify exact Db4 reconstruction on clean signal + VisuShrink soft-threshold denoising on noisy signal
    let (ac, dc) = dwt_db4_1d(&clean).unwrap();
    let exact_rec = idwt_db4_1d(&ac, &dc).unwrap();
    let exact_err = max_nan(exact_rec.iter().zip(clean.iter()).map(|(a, b)| (a - b).abs()));

    let (an, mut dn) = dwt_db4_1d(&noisy).unwrap();
    for d in &mut dn {
        *d = if d.abs() > 0.45 {
            d.signum() * (d.abs() - 0.45)
        } else {
            0.0
        };
    }
    let denoised = idwt_db4_1d(&an, &dn).unwrap();
    let rmse_noisy = (noisy.iter().zip(clean.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / (n as f64)).sqrt();
    let rmse_den = (denoised.iter().zip(clean.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / (n as f64)).sqrt();
    let ok = exact_err < 1e-13 && rmse_den < rmse_noisy * 0.72;
    UseCaseResult::new(
        "P204",
        CAT19,
        "Daubechies-4 (Db4) 4탭 직교 웨이블릿 소프트 임계 디노이징 및 완벽 역변환 검증",
        ok,
        format!("무손실 역변환 오차={exact_err:.2e}, 노이즈 RMSE {rmse_noisy:.4} -> 디노이징 {rmse_den:.4}"),
    )
}

fn p205_dijkstra_storm_weighted_aviation_reroute() -> UseCaseResult {
    // 6 waypoints: direct 0->2->5 encounters severe thunderstorm penalty (cost 28), reroute 0->1->3->4->5 costs 11
    let adj = vec![
        vec![(1, 2.5), (2, 4.0)],
        vec![(3, 3.0), (2, 2.0)],
        vec![(5, 24.0), (4, 9.0)],
        vec![(4, 2.5)],
        vec![(5, 3.0)],
        vec![],
    ];
    let (cost, path) = dijkstra_shortest_path(6, &adj, 0, 5).unwrap();
    let ok = (cost - 11.0).abs() < 1e-12 && path == vec![0, 1, 3, 4, 5];
    UseCaseResult::new(
        "P205",
        CAT19,
        "Dijkstra 이진 힙 최단경로 알고리즘 기반 뇌우 위험 가중 항공 우회 항로 최적 탐색",
        ok,
        format!("최적 항로={path:?}, 총 위험가중 비용={cost:.2} (직항 뇌우경로 28.0 대비 60.7% 절감)"),
    )
}

fn p206_bellman_ford_tailwind_energy_and_neg_cycle() -> UseCaseResult {
    // Jet-stream tailwind grants negative net fuel delta (-3.5) without cycle; cyclic graph has negative loop
    let dag_edges = vec![
        (0, 1, 5.0),
        (0, 2, 2.0),
        (1, 2, -3.5), // strong tailwind segment!
        (2, 3, 4.0),
    ];
    let (dist, cyc1) = bellman_ford_shortest_paths(4, &dag_edges, 0).unwrap();
    let mut loop_edges = dag_edges.clone();
    loop_edges.push((2, 1, 2.0)); // 1->2->1 cycle weight = -1.5 < 0!
    let (_, cyc2) = bellman_ford_shortest_paths(4, &loop_edges, 0).unwrap();
    let ok = !cyc1 && (dist[3] - 5.5).abs() < 1e-12 && cyc2;
    UseCaseResult::new(
        "P206",
        CAT19,
        "Bellman-Ford 제트기류 순풍(음수 간선) 연료 최적경로 및 비물리적 음수 사이클 정밀 탐지",
        ok,
        format!("순풍 반영 최소연료={:.2}(무사이클={}), 역풍루프 음수사이클 탐지={cyc2}", dist[3], !cyc1),
    )
}

fn p207_floyd_warshall_aws_backhaul_apsp() -> UseCaseResult {
    let edges = vec![
        (0, 1, 3.0),
        (1, 0, 3.0),
        (1, 2, 4.0),
        (2, 1, 4.0),
        (2, 3, 2.0),
        (3, 2, 2.0),
        (0, 3, 15.0),
        (3, 0, 15.0),
        (1, 4, 6.0),
        (4, 1, 6.0),
        (3, 4, 2.5),
        (4, 3, 2.5),
    ];
    let dist = floyd_warshall_apsp(5, &edges).unwrap();
    let d03 = dist[3]; // 0->1->2->3 = 9.0 < direct 15.0; 0->1->4 = 9.0 < 0->1->2->3->4 = 11.5
    let diameter = max_nan(dist.iter().copied());
    let ok = (d03 - 9.0).abs() < 1e-12 && (diameter - 9.0).abs() < 1e-12;
    UseCaseResult::new(
        "P207",
        CAT19,
        "Floyd-Warshall 전 쌍 최단경로(APSP) 기상청 백홀 통신망 지연시간 행렬 및 네트워크 지름 산출",
        ok,
        format!("0->3 우회 최단지연={d03:.1}ms (직통 15.0ms), 관측망 최대 지연 지름={diameter:.1}ms"),
    )
}

fn p208_kruskal_mst_union_find_island_aws_network() -> UseCaseResult {
    let edges = vec![
        (0, 1, 4.2),
        (0, 2, 8.5),
        (1, 2, 3.1),
        (1, 3, 7.0),
        (2, 3, 2.4),
        (2, 4, 6.3),
        (3, 4, 3.8),
        (3, 5, 5.1),
        (4, 5, 2.9),
    ];
    let mst = kruskal_mst(6, &edges).unwrap();
    // Selected: (2,3:2.4), (4,5:2.9), (1,2:3.1), (3,4:3.8), (0,1:4.2) => sum = 16.4
    let full_sum: f64 = edges.iter().map(|e| e.2).sum();
    let ok = mst.edges.len() == 5 && (mst.total_weight - 16.4).abs() < 1e-11;
    UseCaseResult::new(
        "P208",
        CAT19,
        "Kruskal 최소신장트리(MST) & 경로압축 Union-Find 도서 원격 기상관측소 해저케이블 최소비용 구축",
        ok,
        format!("MST 간선={}개, 최소 총연장={:.1}km (전체 후보 {:.1}km 대비 {:.1}% 절감)", mst.edges.len(), mst.total_weight, full_sum, (1.0 - mst.total_weight / full_sum) * 100.0),
    )
}

fn p209_dinic_max_flow_min_cut_watershed_flood_routing() -> UseCaseResult {
    // River basin flood diversion network from upstream reservoir 0 to sea outlet 5 (m^3/s)
    let pipes = vec![
        (0, 1, 180.0),
        (0, 2, 140.0),
        (1, 2, 70.0),
        (1, 3, 130.0),
        (2, 4, 150.0),
        (4, 3, 60.0),
        (3, 5, 210.0),
        (4, 5, 80.0),
    ];
    let (max_flow, s_side) = dinic_max_flow_min_cut(6, &pipes, 0, 5).unwrap();
    let min_cut_cap: f64 = pipes
        .iter()
        .filter(|&&(u, v, _)| s_side[u] && !s_side[v])
        .map(|&(_, _, c)| c)
        .sum();
    // Min cut: (1->3:130) + (4->3:60) + (4->5:80) = 270 m^3/s
    let ok = (max_flow - 270.0).abs() < 1e-9 && (max_flow - min_cut_cap).abs() < 1e-9;
    UseCaseResult::new(
        "P209",
        CAT19,
        "Dinic 블로킹 플로우 최대유량·최소컷(Max-Flow = Min-Cut) 유역 홍수 방수로 병목 용량 정밀 규명",
        ok,
        format!("최대 방류량={max_flow:.1} m^3/s == 최소컷 병목용량={min_cut_cap:.1} m^3/s"),
    )
}

fn p210_hungarian_bipartite_dropsonde_aircraft_assignment() -> UseCaseResult {
    // 5 reconnaissance aircraft assigned to 5 typhoon eyewall/rainband sectors minimizing flight time (min)
    let cost = vec![
        42.0, 18.0, 35.0, 29.0, 50.0, //
        30.0, 24.0, 14.0, 33.0, 41.0, //
        19.0, 37.0, 28.0, 22.0, 36.0, //
        45.0, 31.0, 26.0, 15.0, 27.0, //
        38.0, 29.0, 40.0, 34.0, 16.0,
    ];
    let (opt_cost, assign) = hungarian_min_cost_assignment(5, &cost).unwrap();
    // Greedy row-by-row without backtracking vs exact Hungarian
    let mut used = [false; 5];
    let mut greedy_cost = 0.0;
    for r in 0..5 {
        let best_c = (0..5)
            .filter(|&c| !used[c])
            .min_by(|&a, &b| cost[r * 5 + a].total_cmp(&cost[r * 5 + b]))
            .unwrap();
        used[best_c] = true;
        greedy_cost += cost[r * 5 + best_c];
    }
    // Optimal: r0->1(18), r1->2(14), r2->0(19), r3->3(15), r4->4(16) => 82.0!
    let mut uniq = assign.clone();
    uniq.sort_unstable();
    let ok = (opt_cost - 82.0).abs() < 1e-12 && uniq == vec![0, 1, 2, 3, 4] && opt_cost <= greedy_cost;
    UseCaseResult::new(
        "P210",
        CAT19,
        "Hungarian (Kuhn-Munkres) O(N^3) 최소비용 이분매칭 기상항공기-태풍 드롭존데 구역 전역 최적 할당",
        ok,
        format!("전역 최소 비행시간={opt_cost:.1}분, 매칭={assign:?} (탐욕 배정 {greedy_cost:.1}분)"),
    )
}

fn p211_tarjan_scc_atmospheric_chemical_feedback_cycles() -> UseCaseResult {
    // 0<->1<->2 NOx-O3 photolytic cycle; 3<->4 HOx radical cycle; 5->6 irreversible sink (HNO3 wet deposition)
    let adj = vec![
        vec![1],
        vec![2],
        vec![0, 3],
        vec![4],
        vec![3, 5],
        vec![6],
        vec![],
    ];
    let sccs = tarjan_scc(7, &adj).unwrap();
    let cyclic_groups = sccs.iter().filter(|c| c.len() >= 2).count();
    let max_cycle_size = sccs.iter().map(Vec::len).max().unwrap_or(0);
    let ok = sccs.len() == 4 && cyclic_groups == 2 && max_cycle_size == 3;
    UseCaseResult::new(
        "P211",
        CAT19,
        "Tarjan 강결합요소(SCC) 분해 기반 대기 광화학 반응망 내 NOx-O3·HOx 촉매 순환군 및 침적 싱크 분리",
        ok,
        format!("총 SCC={}개, 촉매 피드백 순환군={cyclic_groups}개 (최대 순환 크기={max_cycle_size})", sccs.len()),
    )
}

fn p212_kahn_topological_sort_nwp_workflow_dag() -> UseCaseResult {
    // 0:DecodeBUFR -> 1:QC -> 2:4DVar, 0 -> 3:LBC -> 4:SFNO, 2 -> 4:SFNO -> 5:GRIB2
    let dag = vec![vec![1, 3], vec![2], vec![4], vec![4], vec![5], vec![]];
    let order = topological_sort_kahn(6, &dag).unwrap().unwrap();
    let pos = |node: usize| order.iter().position(|&x| x == node).unwrap();
    let valid_deps = dag
        .iter()
        .enumerate()
        .all(|(u, vs)| vs.iter().all(|&v| pos(u) < pos(v)));
    let mut cyclic = dag.clone();
    cyclic[5].push(1);
    let cyc_rejected = topological_sort_kahn(6, &cyclic).unwrap().is_none();
    let ok = valid_deps && cyc_rejected;
    UseCaseResult::new(
        "P212",
        CAT19,
        "Kahn BFS 위상정렬 수치예보 파이프라인(BUFR->QC->4D-Var->SFNO->GRIB2) 실행 순서 보장 및 순환 차단",
        ok,
        format!("위상 실행순서={order:?}, 의존성 만족={valid_deps}, 순환 그래프 차단={cyc_rejected}"),
    )
}

fn p213_knapsack_01_dp_satellite_payload_channel_selection() -> UseCaseResult {
    // 6 geostationary weather sensor payloads (weight kg, information content bits) under 15 kg limit
    let weights = [4usize, 6, 5, 7, 3, 8];
    let values = [9.0, 14.0, 12.0, 16.0, 7.5, 17.0];
    let (best_val, items) = knapsack_01_dp(&weights, &values, 15).unwrap();
    let total_w: usize = items.iter().map(|&i| weights[i]).sum();
    // Exact DP global optimum: items {2 (5kg, 12.0), 3 (7kg, 16.0), 4 (3kg, 7.5)} = 15kg, val=35.5!
    // (Whereas greedy value/weight picks {4(2.5/kg,3kg), 2(2.4/kg,5kg), 1(2.33/kg,6kg)} = 14kg, val=33.5!)
    let ok = total_w <= 15 && (best_val - 35.5).abs() < 1e-12;
    UseCaseResult::new(
        "P213",
        CAT19,
        "0/1 배낭 동적계획법(Knapsack DP) 정지궤도 기상위성 탑재 무게 한계 내 채널 정보량 전역 극대화",
        ok,
        format!("선택 채널={items:?} (총질량 {total_w}/15kg), 정보이득={best_val:.1} bits (탐욕비율 33.5 상회)"),
    )
}

fn p214_dtw_phase_shifted_hydrograph_alignment() -> UseCaseResult {
    // Two identical flood hydrograph pulses shifted by 4 hours (double-penalty under L2, near-zero under DTW!)
    let n = 28usize;
    let obs: Vec<f64> = (0..n)
        .map(|t| (-(((t as f64) - 10.0) / 2.2).powi(2)).exp() * 50.0)
        .collect();
    let fcst_shifted: Vec<f64> = (0..n)
        .map(|t| (-(((t as f64) - 14.0) / 2.2).powi(2)).exp() * 50.0)
        .collect();
    let euclid = obs
        .iter()
        .zip(fcst_shifted.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    let dtw = dynamic_time_warping_dtw(&obs, &fcst_shifted, 6).unwrap();
    let ok = dtw < 1.0 && euclid > 60.0;
    UseCaseResult::new(
        "P214",
        CAT19,
        "Sakoe-Chiba 동적 시간 워핑(DTW) 4시간 위상 지연 홍수 수문곡선 정합 및 유클리드 이중벌점 해소",
        ok,
        format!("유클리드 L2 거리={euclid:.2} vs 밴드 DTW 정합거리={dtw:.4}"),
    )
}

fn p215_levenshtein_edit_distance_metar_station_repair() -> UseCaseResult {
    let corrupted = b"METAR RKS1 020000Z 27015KT CAV0K";
    let catalog: [&[u8]; 3] = [
        b"METAR RKSI 020000Z 27015KT CAVOK", // Incheon Intl (2 typos: 1->I, 0->O)
        b"METAR RKPK 020000Z 18008KT 9999",
        b"METAR RKPC 020000Z 09022KT RA",
    ];
    let dists: Vec<usize> = catalog
        .iter()
        .map(|c| levenshtein_edit_distance(corrupted, c))
        .collect();
    let best_idx = (0..3).min_by_key(|&i| dists[i]).unwrap();
    let ok = best_idx == 0 && dists[0] == 2 && dists[1] > 10;
    UseCaseResult::new(
        "P215",
        CAT19,
        "Wagner-Fischer 롤링 메모리 Levenshtein 편집거리 항공기상 전문(METAR) 노이즈 복구 및 공항 매칭",
        ok,
        format!("최소 편집거리={}(RKSI 인천공항 매칭), 타 공항 거리={:?}", dists[0], &dists[1..]),
    )
}

fn p216_kmp_linear_pattern_search_grib_stream() -> UseCaseResult {
    let mut stream = Vec::with_capacity(512);
    stream.extend_from_slice(b"NOISE_HEADER_GRIBGRIB_SEC0_PAYLOAD_7777_NEXT_GRIBGRIB_END");
    let hits = kmp_search(&stream, b"GRIBGRIB");
    // Also test overlapping pattern "ABABABA" inside "ABABABABA"
    let overlap_hits = kmp_search(b"ABABABABA", b"ABABA");
    let ok = hits == vec![13, 45] && overlap_hits == vec![0, 2, 4];
    UseCaseResult::new(
        "P216",
        CAT19,
        "Knuth-Morris-Pratt (KMP) 접두사 오토마타 O(N+M) 기상 텔레메트리 스트림 중첩 시그니처 무역행 탐색",
        ok,
        format!("GRIB 시그니처 오프셋={hits:?}, 중첩 패턴 오프셋={overlap_hits:?}"),
    )
}

fn p217_huffman_optimal_prefix_coding_shannon_bound() -> UseCaseResult {
    // Realistic skewed weather radar reflectivity bin stream (mostly clear-air '0', rare hail '9')
    let mut payload = Vec::with_capacity(400);
    payload.extend(core::iter::repeat_n(b'0', 260));
    payload.extend(core::iter::repeat_n(b'1', 80));
    payload.extend(core::iter::repeat_n(b'2', 35));
    payload.extend(core::iter::repeat_n(b'5', 18));
    payload.extend(core::iter::repeat_n(b'9', 7));

    let h = huffman_encode_decode(&payload).unwrap();
    let ratio = (payload.len() * 8) as f64 / (h.bit_len as f64);
    let ok = h.decoded_bytes == payload
        && h.avg_code_bits + 1e-12 >= h.shannon_entropy_bits
        && h.avg_code_bits < h.shannon_entropy_bits + 1.0
        && ratio > 5.0;
    UseCaseResult::new(
        "P217",
        CAT19,
        "최적 접두사 자유 Huffman 엔트로피 압축·무손실 복원 및 Shannon 정보이론 경계(H <= L < H+1) 검증",
        ok,
        format!("Shannon H={:.3} <= L_avg={:.3} bits/sym, 압축률={ratio:.2}x, 무손실={}", h.shannon_entropy_bits, h.avg_code_bits, h.decoded_bytes == payload),
    )
}

fn p218_count_min_sketch_and_vitter_reservoir_sampling() -> UseCaseResult {
    let mut cms = CountMinSketch::new(5, 128);
    let true_heavy = 420u64;
    cms.add(10847, true_heavy); // Station 10847 heavy lightning strikes
    for k in 0..200u64 {
        cms.add(20000 + k, 3);
    }
    let est = cms.estimate(10847);

    let stream: Vec<u64> = (1..=10_000).collect();
    let sample = reservoir_sample_vitter(&stream, 200, 218);
    let sample_mean = sample.iter().map(|&v| v as f64).sum::<f64>() / 200.0;
    let ok = est >= true_heavy && est <= true_heavy + 18 && sample.len() == 200 && (sample_mean - 5000.5).abs() < 600.0;
    UseCaseResult::new(
        "P218",
        CAT19,
        "준선형 Count-Min Sketch 낙뢰 집중 관측소 빈도 추정 및 Vitter 저수지 균일 스트림 샘플링",
        ok,
        format!("집중호우 스테이션 추정빈도={est}(참값 {true_heavy}), 1만개 스트림 표본평균={sample_mean:.1}(이론 5000.5)"),
    )
}

// ============================================================================
// Category 20: P219..=P235
// ============================================================================

fn p219_lu_partial_pivoting_geostrophic_balance_solve() -> UseCaseResult {
    // Requires row pivoting because A[0, 0] = 0.0!
    let a = vec![
        0.0, 2.0, 1.0, -1.0, //
        3.0, -1.0, 2.0, 1.0, //
        1.0, 4.0, -2.0, 3.0, //
        2.0, 1.0, 3.0, -2.0,
    ];
    let x_true = [2.5, -1.5, 4.0, 1.0];
    let mut b = vec![0.0; 4];
    for r in 0..4 {
        for c in 0..4 {
            b[r] += a[r * 4 + c] * x_true[c];
        }
    }
    let (x, det) = lu_solve_f64(4, &a, &b).unwrap();
    let err = max_nan(x.iter().zip(x_true.iter()).map(|(u, v)| (u - v).abs()));
    let ok = err < 1e-13 && det.abs() > 1.0;
    UseCaseResult::new(
        "P219",
        CAT20,
        "부분 피벗팅 LU 분해(PA = LU) 영(0) 주대각 피벗 기압-풍속 결합 연립방정식 기계정밀도 해법",
        ok,
        format!("최대 해 오차={err:.2e}, det(A)={det:.1}"),
    )
}

fn p220_cholesky_spd_background_covariance_kalman_solve() -> UseCaseResult {
    let n = 6usize;
    let mut b_cov = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let d = (i as f64 - j as f64) / 1.8;
            b_cov[i * n + j] = (-0.5 * d * d).exp() + if i == j { 0.25 } else { 0.0 };
        }
    }
    let innov = vec![1.2, -0.5, 0.8, 1.5, -0.9, 0.4];
    let l = cholesky_decompose_f64(n, &b_cov).unwrap();
    let x = cholesky_solve_f64(n, &b_cov, &innov).unwrap();
    // Residual ||B x - innov||_2
    let mut res2 = 0.0;
    for i in 0..n {
        let mut s = -innov[i];
        for j in 0..n {
            s += b_cov[i * n + j] * x[j];
        }
        res2 += s * s;
    }
    let ok = l[0] > 1.0 && res2.sqrt() < 1e-13;
    UseCaseResult::new(
        "P220",
        CAT20,
        "대칭양정부호(SPD) 가우시안 배경오차 공분산 행렬 Cholesky 분해(L L^T) 및 혁신벡터 정밀 역산",
        ok,
        format!("L_00={:.4}, ||B x - d||_2={:.2e}", l[0], res2.sqrt()),
    )
}

fn p221_householder_qr_overdetermined_lapse_rate_fit() -> UseCaseResult {
    // Fit T(z) = T0 - gamma * z_km across 8 radiosonde altitude levels: true T0 = 288.15 K, slope = -6.5 K/km
    let z_km = [0.0, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0];
    let mut a = Vec::with_capacity(16);
    let mut y = Vec::with_capacity(8);
    let noise = [0.08, -0.10, 0.04, -0.05, 0.07, -0.06, 0.03, -0.01];
    for (i, &z) in z_km.iter().enumerate() {
        a.push(1.0);
        a.push(z);
        y.push(288.15 - 6.5 * z + noise[i]);
    }
    let qr = householder_qr_f64(8, 2, &a).unwrap();
    // Check Q^T Q = I orthogonality
    let q_ref = &qr.q;
    let ortho_err = max_nan((0..8).flat_map(|i| {
        (0..8).map(move |j| {
            let dot: f64 = (0..8).map(|k| q_ref[k * 8 + i] * q_ref[k * 8 + j]).sum();
            let target = if i == j { 1.0 } else { 0.0 };
            (dot - target).abs()
        })
    }));
    let beta = qr_least_squares_f64(8, 2, &a, &y).unwrap();
    let ok = ortho_err < 1e-13 && (beta[0] - 288.15).abs() < 0.08 && (beta[1] + 6.5).abs() < 0.02;
    UseCaseResult::new(
        "P221",
        CAT20,
        "Householder 반사자 QR 분해 직교성 검증 및 과결정 라디오존데 대류권 기온감률(-6.5 K/km) 최소제곱 추정",
        ok,
        format!("추정 T0={:.2}K, 감률={:.3}K/km, ||Q^TQ-I||_max={ortho_err:.2e}", beta[0], beta[1]),
    )
}

fn p222_jacobi_symmetric_eigendecomposition_principal_axes() -> UseCaseResult {
    // 4x4 symmetric wind-stress covariance matrix
    let cov = vec![
        5.0, 2.0, 0.5, 0.1, //
        2.0, 4.0, 1.2, 0.3, //
        0.5, 1.2, 3.0, 0.8, //
        0.1, 0.3, 0.8, 2.0,
    ];
    let eig = jacobi_symmetric_eigen_f64(4, &cov, 40).unwrap();
    // Verify A v_k = lambda_k v_k for all 4 eigenpairs, V^T V = I orthogonality, and trace invariance
    let cov_ref = &cov;
    let v_ref = &eig.eigenvectors;
    let lams = &eig.eigenvalues;
    let max_av_err = max_nan((0..4).flat_map(|col| {
        let lam = lams[col];
        (0..4).map(move |r| {
            let av: f64 = (0..4).map(|c| cov_ref[r * 4 + c] * v_ref[c * 4 + col]).sum();
            (av - lam * v_ref[r * 4 + col]).abs()
        })
    }));
    let vtv_err = max_nan((0..4).flat_map(|c1| {
        (0..4).map(move |c2| {
            let dot: f64 = (0..4).map(|r| v_ref[r * 4 + c1] * v_ref[r * 4 + c2]).sum();
            let target = if c1 == c2 { 1.0 } else { 0.0 };
            (dot - target).abs()
        })
    }));
    let trace_sum: f64 = eig.eigenvalues.iter().sum();
    let ok = max_av_err < 1e-12
        && vtv_err < 1e-12
        && (trace_sum - 14.0).abs() < 1e-12
        && eig.eigenvalues.iter().all(|&l| l > 0.0);
    UseCaseResult::new(
        "P222",
        CAT20,
        "순환 Jacobi 직교 유사변환 고유값 분해(A = V Λ V^T) 난류 레이놀즈 응력 텐서 주축·대각합 불변성 검증",
        ok,
        format!("최대고유값 λ1={:.4}, 대각합={trace_sum:.4}, ||AV-VΛ||={max_av_err:.2e}, ||V^TV-I||={vtv_err:.2e}", eig.eigenvalues[0]),
    )
}

fn p223_jacobi_svd_eckart_young_low_rank_weather_compression() -> UseCaseResult {
    // 6x5 weather field constructed from 2 dominant modes + small rank-3 perturbation
    let (m, n) = (6usize, 5usize);
    let mut field = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            field[i * n + j] = 10.0 * ((i as f64 + 1.0) * 0.5).sin() * ((j as f64 + 1.0) * 0.6).cos()
                + 4.0 * ((i as f64) * 0.8).cos() * ((j as f64) * 0.9).sin()
                + 0.05 * ((i * j + 1) as f64).sin();
        }
    }
    let svd = svd_jacobi_f64(m, n, &field).unwrap();
    // Rank-2 truncated reconstruction error in Frobenius norm MUST equal sqrt(sum_{k>=2} s_k^2) by Eckart-Young!
    let mut frob_err2 = 0.0;
    for i in 0..m {
        for j in 0..n {
            let approx = svd.u[i * n] * svd.s[0] * svd.vt[j]
                + svd.u[i * n + 1] * svd.s[1] * svd.vt[n + j];
            frob_err2 += (field[i * n + j] - approx).powi(2);
        }
    }
    let tail_s2: f64 = svd.s[2..].iter().map(|s| s * s).sum();
    let energy_ratio = (svd.s[0].powi(2) + svd.s[1].powi(2)) / svd.s.iter().map(|s| s * s).sum::<f64>();
    let ok = (frob_err2.sqrt() - tail_s2.sqrt()).abs() < 1e-11 && energy_ratio > 0.999;
    UseCaseResult::new(
        "P223",
        CAT20,
        "단측 Hestenes-Jacobi SVD 및 Eckart-Young 정리 기반 Rank-2 기상장 최적 저랭크 압축 검증",
        ok,
        format!("Rank-2 보존에너지={:.3}%, ||A-A_2||_F={:.5} == 꼬리특이값={:.5}", energy_ratio * 100.0, frob_err2.sqrt(), tail_s2.sqrt()),
    )
}

fn p224_moore_penrose_pseudoinverse_ill_conditioned_radiance() -> UseCaseResult {
    // Rank-deficient 4x3 satellite weighting matrix (col 2 = col 0 + col 1); pinv finds minimum-norm solution!
    let a = vec![
        1.0, 0.0, 1.0, //
        0.0, 1.0, 1.0, //
        1.0, 1.0, 2.0, //
        2.0, -1.0, 1.0,
    ];
    let b = [3.0, 3.0, 6.0, 3.0]; // [1,1,2] solves Ax=b with ||x||^2 = 6; [3,3,0] has ||x||^2 = 18!
    let pinv = pinv_svd_f64(4, 3, &a, 1e-10).unwrap();
    let mut x_min = [0.0; 3];
    for i in 0..3 {
        for j in 0..4 {
            x_min[i] += pinv[i * 4 + j] * b[j];
        }
    }
    let norm_sq: f64 = x_min.iter().map(|v| v * v).sum();
    let ok = (x_min[0] - 1.0).abs() < 1e-10
        && (x_min[1] - 1.0).abs() < 1e-10
        && (x_min[2] - 2.0).abs() < 1e-10
        && (norm_sq - 6.0).abs() < 1e-10;
    UseCaseResult::new(
        "P224",
        CAT20,
        "Moore-Penrose 특이값 의사역행렬(A^+) 랭크 결핍 위성 복사 가중함수 최소 L2-노름 정규화 역산",
        ok,
        format!("최소노름 해=[{:.3}, {:.3}, {:.3}], ||x^+||_2^2={norm_sq:.3} (비정규해 18.0 대비 최소)", x_min[0], x_min[1], x_min[2]),
    )
}

fn p225_sparse_csr_conjugate_gradient_elliptic_pressure() -> UseCaseResult {
    // 2D 6x6 discrete Dirichlet Laplacian (36x36 sparse CSR matrix)
    let g = 6usize;
    let n = g * g;
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for r in 0..g {
        for c in 0..g {
            let u = (r * g + c) as u32;
            rows.push(u);
            cols.push(u);
            vals.push(4.0);
            if r > 0 {
                rows.push(u);
                cols.push(((r - 1) * g + c) as u32);
                vals.push(-1.0);
            }
            if r + 1 < g {
                rows.push(u);
                cols.push(((r + 1) * g + c) as u32);
                vals.push(-1.0);
            }
            if c > 0 {
                rows.push(u);
                cols.push((r * g + c - 1) as u32);
                vals.push(-1.0);
            }
            if c + 1 < g {
                rows.push(u);
                cols.push((r * g + c + 1) as u32);
                vals.push(-1.0);
            }
        }
    }
    let csr = CooMatrix::new(n, n, rows, cols, vals).unwrap().to_csr_radix();
    let rhs = vec![1.0; n];
    let cg = csr_conjugate_gradient_f64(&csr, &rhs, 1e-12, 100).unwrap();
    let ok = cg.residual_norm < 1e-12 && cg.iters <= 18;
    UseCaseResult::new(
        "P225",
        CAT20,
        "희소 CsrMatrix Hestenes-Stiefel 켤레기울기법(CG) 2D 비정역학 압력 포아송 방정식 정밀 해법",
        ok,
        format!("36x36 희소계(nnz={}) {}/36 반복 수렴, 잔차={:.2e}", csr.nnz(), cg.iters, cg.residual_norm),
    )
}

fn p226_jacobi_preconditioned_cg_anisotropic_grid_speedup() -> UseCaseResult {
    // Strongly diagonally stretched vertical-horizontal atmospheric grid (condition number ~ 10^4)
    let n = 24usize;
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for i in 0..n {
        let scale = 1.0 + 200.0 * (i as f32) * (i as f32);
        rows.push(i as u32);
        cols.push(i as u32);
        vals.push(2.5 * scale);
        if i > 0 {
            let off = -0.3 * (scale * (1.0 + 200.0 * ((i - 1) as f32).powi(2))).sqrt();
            rows.push(i as u32);
            cols.push((i - 1) as u32);
            vals.push(off);
            rows.push((i - 1) as u32);
            cols.push(i as u32);
            vals.push(off);
        }
    }
    let csr = CooMatrix::new(n, n, rows, cols, vals).unwrap().to_csr_radix();
    let rhs: Vec<f64> = (0..n).map(|i| 1.0 + (i as f64)).collect();
    let cg = csr_conjugate_gradient_f64(&csr, &rhs, 1e-9, 150).unwrap();
    let pcg = csr_preconditioned_cg_f64(&csr, &rhs, 1e-9, 150).unwrap();
    let ok = pcg.residual_norm < 1e-9 && pcg.iters * 2 < cg.iters;
    UseCaseResult::new(
        "P226",
        CAT20,
        "야코비 대각 전처리 켤레기울기법(PCG) 비등방 연직 격자 불량조건 타원형 PDE 반복수 대폭 단축",
        ok,
        format!("무전처리 CG={}회 vs 전처리 PCG={}회 ({:.1}x 가속), 잔차={:.2e}", cg.iters, pcg.iters, cg.iters as f64 / pcg.iters.max(1) as f64, pcg.residual_norm),
    )
}

fn p227_restarted_gmres_nonsymmetric_advection_diffusion() -> UseCaseResult {
    // Non-symmetric upwind advection-diffusion matrix (A != A^T)
    let n = 24usize;
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for i in 0..n {
        rows.push(i as u32);
        cols.push(i as u32);
        vals.push(5.0);
        if i > 0 {
            rows.push(i as u32);
            cols.push((i - 1) as u32);
            vals.push(-2.6); // strong downwind coupling
        }
        if i + 1 < n {
            rows.push(i as u32);
            cols.push((i + 1) as u32);
            vals.push(-0.4); // weak upwind diffusion
        }
    }
    let csr = CooMatrix::new(n, n, rows, cols, vals).unwrap().to_csr_radix();
    let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.4).sin() + 1.0).collect();
    let gmres = csr_gmres_f64(&csr, &rhs, 10, 1e-11, 6).unwrap();
    let ok = gmres.residual_norm < 1e-11;
    UseCaseResult::new(
        "P227",
        CAT20,
        "Arnoldi-Givens 재시작 GMRES(10) 비대칭 풍상 이류-확산(Advection-Diffusion) 희소 선형계 해법",
        ok,
        format!("GMRES(10) 총 반복={}회 수렴, 비대칭 잔차 ||b-Ax||_2={:.2e}", gmres.iters, gmres.residual_norm),
    )
}

fn p228_geometric_multigrid_vcycle_1d_poisson() -> UseCaseResult {
    // -u''(x) = pi^2 sin(pi x) on (0, 1) => exact u(x) = sin(pi x) on n = 31 interior nodes (h = 1/32)
    let n = 31usize;
    let h = 1.0 / 32.0;
    let rhs: Vec<f64> = (1..=n)
        .map(|i| PI * PI * (PI * (i as f64) * h).sin())
        .collect();
    let (u, res_l2) = multigrid_vcycle_poisson_1d(&rhs, h, 8).unwrap();
    let max_err = max_nan(
        u.iter()
            .enumerate()
            .map(|(idx, &ui)| (ui - (PI * ((idx + 1) as f64) * h).sin()).abs()),
    );
    let ok = res_l2 < 1e-6 && max_err < 1.5e-3; // O(h^2) ~ (1/32)^2 ~ 0.00098 discretization accuracy!
    UseCaseResult::new(
        "P228",
        CAT20,
        "기하 멀티그리드(Geometric V-Cycle Multigrid) 8-사이클 1D 포아송 방정식 O(h^2) 해석해 수렴 검증",
        ok,
        format!("8 V-Cycle 이산잔차={res_l2:.2e}, 연속 해석해 대비 O(h^2) 오차={max_err:.5}"),
    )
}

fn p229_lbfgs_armijo_rosenbrock_valley_minimization() -> UseCaseResult {
    // 4D chained Rosenbrock valley starting far from [1, 1, 1, 1]
    let x0 = [-1.2, 1.0, -0.8, 1.1];
    let opt = lbfgs_minimize(&x0, 8, 140, 1e-11, |x| {
        let mut f = 0.0;
        let mut g = vec![0.0; x.len()];
        for i in 0..(x.len() - 1) {
            let t1 = x[i] - 1.0;
            let t2 = x[i + 1] - x[i] * x[i];
            f += t1 * t1 + 100.0 * t2 * t2;
            g[i] += 2.0 * t1 - 400.0 * x[i] * t2;
            g[i + 1] += 200.0 * t2;
        }
        (f, g)
    })
    .unwrap();
    let max_param_err = max_nan(opt.x.iter().map(|&v| (v - 1.0).abs()));
    let ok = opt.f_val < 1e-17 && max_param_err < 1e-8;
    UseCaseResult::new(
        "P229",
        CAT20,
        "Nocedal 2-루프 L-BFGS 준뉴턴 & Armijo 선탐색 4차원 비볼록 Rosenbrock 곡면 초고정밀 최적화",
        ok,
        format!("{}회 반복 f*={:.2e}, ||∇f||={:.2e}, 최대 모수오차={max_param_err:.2e}", opt.iters, opt.f_val, opt.grad_norm),
    )
}

fn p230_levenberg_marquardt_radar_zr_power_law_inversion() -> UseCaseResult {
    // Fit Z = a * R^b (Marshall-Palmer true a = 200.0, b = 1.6) from nonlinear radar-gauge observations
    let rain_rates = [1.0_f64, 2.5, 5.0, 10.0, 20.0, 35.0];
    let z_obs: Vec<f64> = rain_rates.iter().map(|&r| 200.0_f64 * r.powf(1.6)).collect();
    let lm = levenberg_marquardt(&[120.0, 1.2], 60, 1e-10, |p| {
        let (a, b) = (p[0], p[1]);
        let mut res = Vec::with_capacity(rain_rates.len());
        let mut jac = Vec::with_capacity(rain_rates.len() * 2);
        for (&r, &zo) in rain_rates.iter().zip(z_obs.iter()) {
            let rb = r.powf(b);
            res.push(a * rb - zo);
            jac.push(rb);
            jac.push(a * rb * r.ln());
        }
        (res, jac)
    })
    .unwrap();
    let ok = (lm.params[0] - 200.0).abs() < 1e-6 && (lm.params[1] - 1.6).abs() < 1e-7;
    UseCaseResult::new(
        "P230",
        CAT20,
        "Levenberg-Marquardt 감쇠 가우스-뉴턴 비선형 최소제곱 기상레이더 Z = a R^b 강우관계식 역추정",
        ok,
        format!("{}회 수렴 a={:.4}(참값 200.0), b={:.5}(참값 1.60000), 잔차비용={:.2e}", lm.iters, lm.params[0], lm.params[1], lm.cost),
    )
}

fn p231_fista_lasso_compressed_sensing_wave_source_recovery() -> UseCaseResult {
    // Recover a 2-sparse 16-D wave-source vector from only m = 9 compressed measurements!
    let (m, n) = (9usize, 16usize);
    let mut rng = Philox4x32::new(231, 9);
    let a: Vec<f64> = (0..(m * n))
        .map(|_| (rng.next_normal_f32x4()[0] as f64) / (m as f64).sqrt())
        .collect();
    let mut x_true = vec![0.0; n];
    x_true[3] = 2.5;
    x_true[11] = -1.8;
    let mut b = vec![0.0; m];
    for i in 0..m {
        for j in 0..n {
            b[i] += a[i * n + j] * x_true[j];
        }
    }
    let x_hat = fista_lasso(m, n, &a, &b, 0.04, 350).unwrap();
    let active_ok = (x_hat[3] - 2.5).abs() < 0.25 && (x_hat[11] + 1.8).abs() < 0.25;
    let max_spurious = max_nan(
        x_hat
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != 3 && idx != 11)
            .map(|(_, &v)| v.abs()),
    );
    let ok = active_ok && max_spurious < 0.15;
    UseCaseResult::new(
        "P231",
        CAT20,
        "Beck-Teboulle FISTA 가속 근접기울기 LASSO(m=9 < n=16) 압축센싱 희소 대기 파원 정확 식별",
        ok,
        format!("복원 파원 x[3]={:.2}(2.50), x[11]={:.2}(-1.80), 비활성 최대잡음={max_spurious:.3}", x_hat[3], x_hat[11]),
    )
}

fn p232_admm_lasso_cholesky_consensus_parity() -> UseCaseResult {
    let (m, n) = (10usize, 8usize);
    let mut a = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            a[i * n + j] = (((i + 1) * (j + 2)) as f64 * 0.7).cos() + if i == j { 1.5 } else { 0.0 };
        }
    }
    let b = vec![3.2, -1.5, 0.4, 2.8, -0.9, 1.1, -2.0, 0.7, 1.4, -0.6];
    let x_fista = fista_lasso(m, n, &a, &b, 0.35, 500).unwrap();
    let x_admm = admm_lasso(m, n, &a, &b, 0.35, 2.0, 400).unwrap();
    let max_diff = max_nan(x_fista.iter().zip(x_admm.iter()).map(|(u, v)| (u - v).abs()));
    let nnz = x_admm.iter().filter(|&&v| v.abs() > 1e-4).count();
    let ok = max_diff < 1e-4 && nnz < n;
    UseCaseResult::new(
        "P232",
        CAT20,
        "교대방향 승수법(ADMM) Cholesky 분해 LASSO 최적화 및 FISTA 전역 최적해 일치성 검증",
        ok,
        format!("||x_ADMM - x_FISTA||_inf={max_diff:.2e}, 희소 선택 변수={nnz}/{n}개"),
    )
}

fn p233_simplex_lp_multi_reservoir_flood_hydropower_dispatch() -> UseCaseResult {
    // Maximize hydropower + water supply benefit 40*x0 + 30*x1 + 50*x2 under downstream channel & storage limits
    let a = vec![
        1.0, 1.0, 1.0, // total downstream channel capacity <= 100
        2.0, 1.0, 0.0, // basin A storage <= 110
        0.0, 1.0, 2.0, // basin B storage <= 120
    ];
    let b = vec![100.0, 110.0, 120.0];
    let c = vec![40.0, 30.0, 50.0];
    let lp = simplex_lp_maximize(3, 3, &a, &b, &c).unwrap();
    // Optimal corner: x0=40, x1=0, x2=60 -> sum=100, 2*40=80<=110, 2*60=120<=120 => obj = 1600 + 3000 = 4600!
    let ok = (lp.objective - 4600.0).abs() < 1e-8 && (lp.x[0] - 40.0).abs() < 1e-8 && (lp.x[2] - 60.0).abs() < 1e-8;
    UseCaseResult::new(
        "P233",
        CAT20,
        "Dantzig 심플렉스 선형계획법(Bland 규칙) 다목적 댐 홍수조절 한계 내 수력발전 편익 전역 극대화",
        ok,
        format!("피벗={}회, 최적 방류량=[{:.1}, {:.1}, {:.1}], 최대 편익={:.1}", lp.pivots, lp.x[0], lp.x[1], lp.x[2], lp.objective),
    )
}

fn p234_discrete_lqr_riccati_weather_drone_gust_stabilization() -> UseCaseResult {
    // Weather radiosonde drone pitch/rate dynamics under initial 1.8 rad gust perturbation
    let a = [1.0, 0.05, 0.0, 0.98];
    let b = [0.00125, 0.05];
    let q = [10.0, 0.0, 0.0, 1.0];
    let r = [0.08];
    let lqr = dlqr_gain_and_riccati(2, 1, &a, &b, &q, &r, 250).unwrap();

    let mut state = [1.8_f64, -1.2];
    let init_norm = (state[0].powi(2) + state[1].powi(2)).sqrt();
    for _ in 0..120 {
        let u = -(lqr.k_gain[0] * state[0] + lqr.k_gain[1] * state[1]);
        let nx0 = a[0] * state[0] + a[1] * state[1] + b[0] * u;
        let nx1 = a[2] * state[0] + a[3] * state[1] + b[1] * u;
        state = [nx0, nx1];
    }
    let final_norm = (state[0].powi(2) + state[1].powi(2)).sqrt();
    let ok = final_norm < 1e-4 && lqr.k_gain[0] > 1.0;
    UseCaseResult::new(
        "P234",
        CAT20,
        "이산 대수 리카티 방정식(DARE) & LQR 최적제어 기상 관측 무인기 돌풍 외란 자세 완전 안정화",
        ok,
        format!("LQR 게인 K=[{:.2}, {:.2}], 상태오차 {init_norm:.3} -> {final_norm:.2e}", lqr.k_gain[0], lqr.k_gain[1]),
    )
}

fn p235_tikhonov_ridge_fredholm_temperature_retrieval() -> UseCaseResult {
    // Ill-conditioned smooth satellite radiance kernel K_{ij} = exp(-(z_i - z_j)^2 / 0.12) (condition number > 10^6!)
    let n = 8usize;
    let mut k_mat = vec![0.0; n * n];
    for i in 0..n {
        let zi = (i as f64) / ((n - 1) as f64);
        for j in 0..n {
            let zj = (j as f64) / ((n - 1) as f64);
            k_mat[i * n + j] = (-(zi - zj).powi(2) / 0.25).exp() * (1.0 / (n as f64));
        }
    }
    let x_true: Vec<f64> = (0..n).map(|i| 285.0 - 35.0 * ((i as f64) / ((n - 1) as f64))).collect();
    let noise = [0.02, -0.015, 0.01, -0.02, 0.018, -0.012, 0.01, -0.015];
    let mut y_obs = vec![0.0; n];
    for i in 0..n {
        for j in 0..n {
            y_obs[i] += k_mat[i * n + j] * x_true[j];
        }
        y_obs[i] += noise[i];
    }
    // Unregularized LU vs Tikhonov (K^T K + lambda^2 I) x = K^T y
    let (x_unreg, _) = lu_solve_f64(n, &k_mat, &y_obs).unwrap();
    let err_unreg = (x_unreg.iter().zip(x_true.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / (n as f64)).sqrt();

    let lam2 = 1e-6;
    let mut ktk_reg = vec![0.0; n * n];
    let mut kty = vec![0.0; n];
    for i in 0..n {
        ktk_reg[i * n + i] = lam2;
        for k in 0..n {
            kty[i] += k_mat[k * n + i] * y_obs[k];
            for j in 0..n {
                ktk_reg[i * n + j] += k_mat[k * n + i] * k_mat[k * n + j];
            }
        }
    }
    let x_tikh = cholesky_solve_f64(n, &ktk_reg, &kty).unwrap();
    let err_tikh = (x_tikh.iter().zip(x_true.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / (n as f64)).sqrt();
    let ok = err_unreg > 50.0 && err_tikh < 2.0;
    UseCaseResult::new(
        "P235",
        CAT20,
        "Tikhonov 능형 정규화(Cholesky 정규방정식) 불량조건 Fredholm 1종 위성 온도 프로파일 역산 폭주 억제",
        ok,
        format!("비정규 LU 역산 RMSE={err_unreg:.1}K(폭주) -> Tikhonov 정규화 RMSE={err_tikh:.3}K"),
    )
}
