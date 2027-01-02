//! Operational Weather Heuristics & Hybrid AI-NWP Decision Problems `P131`..=`P160`:
//! - Category 13 (`P131`..=`P145`): Operational Meteorological Heuristics, Sensor Network Placement, & Weather Routing
//! - Category 14 (`P146`..=`P160`): Hybrid AI-Weather Calibration, MCTS Disaster Planning, & Adaptive Observation Heuristics

use super::UseCaseResult;
use metml_core::{
    ant_colony_tsp, bayesian_optimize_1d_ei, beam_search_tree, differential_evolution,
    nelder_mead_simplex, nsga2_rank_and_crowding, pso_optimize, sep_cma_es, simulated_annealing,
    submodular_greedy_maximize, tabu_search_k_subset, tsp_2opt_improve, tsp_nearest_neighbor,
    DeConfig, PsoConfig, SaConfig, Ucb1Bandit,
};
use metml_nn::{
    BpeTokenizer, KanSplineLayer, MetLm, MetLmConfig, SelectiveSsm, mcts_puct_plan,
};
use metml_weather::{
    analog_ensemble_heuristic, detect_cold_front_zones_heuristic,
    detect_typhoon_centers_heuristic, gaussian_plume_concentration, holland_typhoon_profile,
    kalman_filter_1d_cycle, kessler_warm_rain_tendency, optimal_interpolation_1d,
    quantile_mapping_bias_correction, radar_dbz_to_rain_rate_mmhr, rossby_haurwitz_wave,
    skill_weighted_superensemble_heuristic, trec_optical_flow_nowcast_heuristic,
    weather_routing_astar_typhoon, zero_dim_ebm_equilibrium_temp_k, LatLonGrid, SfnoForecaster,
    SphericalHarmonics,
};

const CAT13: &str = "13. 기상 휴리스틱·관측망·항로계획";
const CAT14: &str = "14. AI-기상 하이브리드 의사결정";

pub fn run_p131_to_p160() -> Vec<UseCaseResult> {
    vec![
        p131_multi_criteria_typhoon_tracker(),
        p132_synoptic_cold_front_locator(),
        p133_trec_radar_nowcasting_heuristic(),
        p134_analog_ensemble_weather_prediction(),
        p135_dynamic_skill_weighted_superensemble(),
        p136_astar_maritime_typhoon_routing(),
        p137_submodular_greedy_aws_sensor_network(),
        p138_2opt_dropsonde_aircraft_flight_tour(),
        p139_aco_ocean_buoy_maintenance_routing(),
        p140_tabu_search_doppler_radar_siting(),
        p141_simulated_annealing_kessler_tuning(),
        p142_pso_gaussian_plume_source_inversion(),
        p143_de_radar_zr_exponent_calibration(),
        p144_cma_es_oi_correlation_length_tuning(),
        p145_nsga2_pareto_nwp_skill_vs_latency(),
        p146_nelder_mead_ebm_climate_calibration(),
        p147_bayesian_gp_ei_sfno_lr_tuning(),
        p148_ucb1_multi_physics_scheme_selection(),
        p149_ensemble_spread_targeted_observations(),
        p150_puct_mcts_typhoon_evacuation_planning(),
        p151_beam_search_severe_warning_scenarios(),
        p152_sfno_spectral_tail_clipping_guard(),
        p153_adaptive_physics_weight_pinn_sfno(),
        p154_gradient_entropy_amr_eyewall_refinement(),
        p155_quantile_mapping_extreme_rain_debias(),
        p156_kalman_chi2_innovation_outlier_gating(),
        p157_time_lagged_ensemble_exponential_blend(),
        p158_mamba2_bomb_cyclone_rapid_deepening(),
        p159_kan_l1_pruning_compact_law_discovery(),
        p160_end_to_end_typhoon_routing_metlm_advisory(),
    ]
}

fn p131_multi_criteria_typhoon_tracker() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(16, 32);
    let n = grid.num_cells();
    let mut slp = vec![1012.0; n];
    let mut vort = vec![1.0e-5; n];
    let mut warm = vec![0.2; n];

    // True warm-core typhoon at (10, 18) vs cold-core extratropical low at (4, 8)
    let tc_idx = 10 * 32 + 18;
    slp[tc_idx] = 948.0;
    vort[tc_idx] = 1.8e-4;
    warm[tc_idx] = 5.5;

    let et_idx = 4 * 32 + 8;
    slp[et_idx] = 978.0;
    vort[et_idx] = 1.4e-4;
    warm[et_idx] = -2.5; // Cold core -> must be rejected by warm-core heuristic!

    let hits = detect_typhoon_centers_heuristic(&grid, &slp, &vort, &warm, (990.0, 8.0e-5, 2.0));
    let ok = hits.len() == 1 && hits[0].lat_idx == 10 && hits[0].lon_idx == 18;
    UseCaseResult::new(
        "P131",
        CAT13,
        "해면기압 극소·상대와도·상층 온난핵 3중 휴리스틱 기반 태풍 중심 추적(온대저기압 오탐 배제)",
        ok,
        format!("탐지 태풍={}개 (중심 {:.1} hPa, ΔT_upper=+{:.1} K, 한랭핵 저기압 정확 배제)", hits.len(), hits[0].min_slp_hpa, hits[0].warm_core_anom_k),
    )
}

fn p132_synoptic_cold_front_locator() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(48, 96);
    let mut theta_e = vec![0.0; grid.num_cells()];
    for i in 0..grid.n_lat {
        let lat_deg = grid.lat_rad[i].to_degrees();
        // Sharp baroclinic cold front near 35N (28 K theta_e drop over ~3 degrees latitude)
        let val = 318.0 - 14.0 * ((lat_deg - 35.0) / 1.8).tanh();
        for j in 0..grid.n_lon {
            theta_e[i * grid.n_lon + j] = val;
        }
    }
    let zones = detect_cold_front_zones_heuristic(&grid, &theta_e, 2.0);
    let (peak_lat, peak_grad) = zones
        .first()
        .map_or((0.0, 0.0), |z| (grid.lat_rad[z.0].to_degrees(), z.2));
    let ok = !zones.is_empty() && (peak_lat - 35.0).abs() < 6.0 && peak_grad > 2.5;
    UseCaseResult::new(
        "P132",
        CAT13,
        "상당온위 수평 경도(|∇θe|) 임계 휴리스틱을 이용한 한랭전선·전선생성대 자동 탐지",
        ok,
        format!("최대 전선강도 {peak_grad:.2} K/100km @ 위도 {peak_lat:.1}°N (탐지 격자 {}개)", zones.len()),
    )
}

fn p133_trec_radar_nowcasting_heuristic() -> UseCaseResult {
    let (rows, cols) = (16, 16);
    let mut f0 = vec![0.0; rows * cols];
    let mut f1 = vec![0.0; rows * cols];
    for r in 3..7 {
        for c in 2..6 {
            let dbz = 45.0 - 3.0 * ((r as f64 - 4.5).abs() + (c as f64 - 3.5).abs());
            f0[r * cols + c] = dbz;
            f1[(r + 1) * cols + (c + 2)] = dbz;
        }
    }
    let (shift, corr, f2) = trec_optical_flow_nowcast_heuristic(&f0, &f1, rows, cols, 3);
    let ok = shift == (1, 2) && corr > 0.999 && f2[6 * cols + 7] > 35.0;
    UseCaseResult::new(
        "P133",
        CAT13,
        "레이더 에코 교차상관(TREC) 광류 이동벡터 휴리스틱 기반 초단기 강수 외삽 나우캐스팅",
        ok,
        format!("추정 이동벡터 Δ(r,c)={shift:?} (상관 r={corr:.4}), t+1시간 에코 피크={:.1} dBZ", f2[6 * cols + 7]),
    )
}

fn p134_analog_ensemble_weather_prediction() -> UseCaseResult {
    let mut history = Vec::new();
    for k in 0..60 {
        let p = 1000.0 + (k as f64 - 30.0) * 0.5;
        let rh = 50.0 + ((k * 7) % 45) as f64;
        let rain = ((1012.0 - p).max(0.0) * 1.8) + ((rh - 70.0).max(0.0) * 0.9);
        history.push((vec![p, rh], rain));
    }
    let target_p: f64 = 996.0;
    let target_rh: f64 = 88.0;
    let true_rain = (1012.0 - target_p).max(0.0) * 1.8 + (target_rh - 70.0).max(0.0) * 0.9;
    let (anen_mean, anen_spread) =
        analog_ensemble_heuristic(&history, &[target_p, target_rh], &[1.0, 0.25], 5);
    let ok = (anen_mean - true_rain).abs() < 4.5 && anen_spread > 0.2 && anen_spread < 12.0;
    UseCaseResult::new(
        "P134",
        CAT13,
        "과거 유사 일기도 최근접 탐색 Analog Ensemble(AnEn) 휴리스틱 국지 강수량·불확실성 예측",
        ok,
        format!("5-유사일 평균 예측={anen_mean:.1}±{anen_spread:.1} mm (참값 {true_rain:.1} mm)"),
    )
}

fn p135_dynamic_skill_weighted_superensemble() -> UseCaseResult {
    // 4 NWP/AI models forecasting temperature (true = 24.2 C), with recent EMA RMSEs [0.4, 1.8, 2.5, 0.5]
    let forecasts = [24.1, 21.5, 27.4, 24.4];
    let ema_rmse = [0.4, 1.8, 2.5, 0.5];
    let equal_mean = forecasts.iter().sum::<f64>() / 4.0;
    let (super_pred, weights) = skill_weighted_superensemble_heuristic(&forecasts, &ema_rmse);
    let ok = (super_pred - 24.2).abs() < (equal_mean - 24.2).abs() && weights[0] + weights[3] > 0.90;
    UseCaseResult::new(
        "P135",
        CAT13,
        "최근 오차 역분산(1/RMSE²) 기반 다중모델 슈퍼앙상블(Dynamic MOS) 가중치 휴리스틱",
        ok,
        format!("슈퍼앙상블={super_pred:.2}°C (오차 {:.2}K) vs 단순평균={equal_mean:.2}°C | 상위2모델 비중={:.1}%", (super_pred - 24.2).abs(), (weights[0] + weights[3]) * 100.0),
    )
}

fn p136_astar_maritime_typhoon_routing() -> UseCaseResult {
    let (rows, cols) = (16, 16);
    let mut wind = vec![7.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let dist_km = (((r as f64 - 7.5).powi(2) + (c as f64 - 7.5).powi(2)).sqrt()) * 50.0;
            let (_, v) = holland_typhoon_profile(dist_km.max(5.0), 945.0, 1010.0, 32.0, 1.6, 7e-5);
            wind[r * cols + c] = v.max(7.0);
        }
    }
    let route = weather_routing_astar_typhoon(rows, cols, &wind, 25.0, (7, 1), (7, 14)).unwrap();
    let max_encountered = route
        .path
        .iter()
        .map(|&(r, c)| wind[r * cols + c])
        .fold(0.0f64, f64::max);
    let detoured = route.path.iter().any(|&(r, _)| r <= 4 || r >= 11);
    let ok = max_encountered < 25.0 && detoured;
    UseCaseResult::new(
        "P136",
        CAT13,
        "A* 허용 휴리스틱 + Holland 태풍 위험반경 회피 선박 최적 기상항로(Weather Routing)",
        ok,
        format!("항로 경유 {}격자, 조우 최대풍속={max_encountered:.1} m/s (< 한계 25m/s 안전 우회), 총비용={:.1}", route.path.len(), route.total_cost),
    )
}

fn p137_submodular_greedy_aws_sensor_network() -> UseCaseResult {
    // 16 candidate AWS sites on a 4x4 grid; objective = covered spatial variance reduction over all 16 cells
    let sites: Vec<(f64, f64)> = (0..16).map(|i| ((i / 4) as f64, (i % 4) as f64)).collect();
    let (selected, gains, val_greedy) = submodular_greedy_maximize(16, 4, |sel| {
        sites
            .iter()
            .map(|&(gx, gy)| {
                sel.iter()
                    .map(|&s| {
                        let d2 = (gx - sites[s].0).powi(2) + (gy - sites[s].1).powi(2);
                        (-0.5 * d2).exp()
                    })
                    .fold(0.0f64, f64::max)
            })
            .sum()
    });
    // Compare against clustered corner placement [0, 1, 4, 5]
    let clustered_val: f64 = sites
        .iter()
        .map(|&(gx, gy)| {
            [0usize, 1, 4, 5]
                .iter()
                .map(|&s| {
                    let d2 = (gx - sites[s].0).powi(2) + (gy - sites[s].1).powi(2);
                    (-0.5 * d2).exp()
                })
                .fold(0.0f64, f64::max)
        })
        .sum();
    // Submodularity diminishing returns: marginal gains are non-increasing
    let diminishing = gains.windows(2).all(|w| w[1] <= w[0] + 1e-9);
    let ok = val_greedy > clustered_val * 1.25 && diminishing && selected.len() == 4;
    UseCaseResult::new(
        "P137",
        CAT13,
        "탐욕적 부분모듈러(Submodular Greedy, 1-1/e 보장) 기상관측소(AWS) 공간 커버리지 최적 배치",
        ok,
        format!("선택 관측소={selected:?}, 커버리지={val_greedy:.2} (밀집배치 {clustered_val:.2} 대비 +{:.1}%)", (val_greedy / clustered_val - 1.0) * 100.0),
    )
}

fn p138_2opt_dropsonde_aircraft_flight_tour() -> UseCaseResult {
    // 14 dropsonde target waypoints arranged on two concentric rings around a typhoon
    let pts: Vec<(f64, f64)> = (0..14)
        .map(|k| {
            let ang = (k as f64) * 2.399_963; // golden-angle scrambled order -> crossing NN edges
            let r = if k % 2 == 0 { 80.0 } else { 180.0 };
            (r * ang.cos(), r * ang.sin())
        })
        .collect();
    let n = pts.len();
    let mut dist = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            dist[i * n + j] = ((pts[i].0 - pts[j].0).powi(2) + (pts[i].1 - pts[j].1).powi(2)).sqrt();
        }
    }
    let (nn_tour, nn_km) = tsp_nearest_neighbor(&dist, n, 0);
    let (_, opt_km, swaps) = tsp_2opt_improve(&nn_tour, &dist, n);
    let ok = opt_km < nn_km && swaps >= 1;
    UseCaseResult::new(
        "P138",
        CAT13,
        "최근접 이웃 + 2-Opt 지역탐색 휴리스틱 기반 태풍 정찰기 드롭존데 투하 최단 비행경로",
        ok,
        format!("14지점 순회 비행거리: NN={nn_km:.1} km -> 2-Opt({swaps}회 교차제거)={opt_km:.1} km"),
    )
}

fn p139_aco_ocean_buoy_maintenance_routing() -> UseCaseResult {
    let buoys: [(f64, f64); 10] = [
        (0.0, 0.0),
        (25.0, 60.0),
        (60.0, 10.0),
        (10.0, 50.0),
        (55.0, 55.0),
        (80.0, 35.0),
        (40.0, 75.0),
        (30.0, 5.0),
        (75.0, 65.0),
        (45.0, 35.0),
    ];
    let n = buoys.len();
    let mut dist = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            dist[i * n + j] =
                ((buoys[i].0 - buoys[j].0).powi(2) + (buoys[i].1 - buoys[j].1).powi(2)).sqrt();
        }
    }
    let sequential_km = metml_core::tsp_tour_length(&(0..n).collect::<Vec<_>>(), &dist, n);
    let (tour, aco_km) = ant_colony_tsp(&dist, n, 16, 35, 0.25, 2027);
    let ok = tour.len() == n && aco_km < sequential_km * 0.68;
    UseCaseResult::new(
        "P139",
        CAT13,
        "개미군집 최적화(ACO) 페로몬 증발·가시도 휴리스틱 기반 10개 해양기상부이 점검 항로",
        ok,
        format!("단순 순차항로={sequential_km:.1} km -> ACO 최적항로={aco_km:.1} km ({:.1}% 단축)", (1.0 - aco_km / sequential_km) * 100.0),
    )
}

fn p140_tabu_search_doppler_radar_siting() -> UseCaseResult {
    // Select 3 radar sites out of 12 mountain/coastal candidates minimizing blind-zone terrain penalty
    let site_coords: Vec<(f64, f64, f64)> = (0..12)
        .map(|i| {
            let x = (i % 4) as f64 * 80.0;
            let y = (i / 4) as f64 * 80.0;
            let clutter_penalty = if i < 3 { 18.0 } else { 2.0 }; // initial indices 0..3 have bad clutter
            (x, y, clutter_penalty)
        })
        .collect();
    let (best_mask, init_cost, best_cost) = tabu_search_k_subset(12, 3, 30, 4, |mask| {
        let chosen: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| b.then_some(i))
            .collect();
        let clutter: f64 = chosen.iter().map(|&i| site_coords[i].2).sum();
        let mut blind_dist = 0.0;
        for t in 0..12 {
            let min_d = chosen
                .iter()
                .map(|&s| {
                    ((site_coords[t].0 - site_coords[s].0).powi(2)
                        + (site_coords[t].1 - site_coords[s].1).powi(2))
                    .sqrt()
                })
                .fold(f64::INFINITY, f64::min);
            blind_dist += min_d * 0.25;
        }
        clutter + blind_dist
    });
    let chosen_ids: Vec<usize> = best_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i))
        .collect();
    let ok = best_cost < init_cost * 0.65
        && chosen_ids.len() == 3
        && chosen_ids.iter().all(|&i| i >= 3);
    UseCaseResult::new(
        "P140",
        CAT13,
        "타부 탐색(Tabu Search) 단기기억 휴리스틱을 통한 도플러 기상레이더 음영·클러터 최소화 배치",
        ok,
        format!("초기 배치 비용={init_cost:.1} -> 타부 최적 입지 {chosen_ids:?} 비용={best_cost:.1}"),
    )
}

fn p141_simulated_annealing_kessler_tuning() -> UseCaseResult {
    // Invert true Kessler threshold qc_crit = 0.85e-3 and k_auto = 1.6e-3 from non-smooth thresholded rain tendencies
    let true_obs: Vec<(f64, f64, (f64, f64))> = [0.4e-3, 0.7e-3, 1.1e-3, 1.6e-3, 2.2e-3]
        .into_iter()
        .map(|qc| (qc, 0.5e-3, kessler_warm_rain_tendency(qc, 0.5e-3, 0.85e-3, 1.6e-3, 2.2)))
        .collect();

    let out = simulated_annealing(
        &[1.5e-3, 0.5e-3],
        &[(0.2e-3, 2.0e-3), (0.3e-3, 3.5e-3)],
        SaConfig {
            steps: 1400,
            t_init: 1.0e-8,
            cooling_alpha: 0.995,
            step_scale: 0.14,
            seed: 141,
        },
        |p| {
            true_obs
                .iter()
                .map(|&(qc, qr, (_, dqr_true))| {
                    let (_, dqr) = kessler_warm_rain_tendency(qc, qr, p[0], p[1], 2.2);
                    (dqr - dqr_true).powi(2) * 1.0e12
                })
                .sum::<f64>()
                + 0.02 * (12.0 * p[0] * 1e3).sin().powi(2) // multi-modal ripple
        },
    );
    let ok = out.best_cost < 0.02 && (out.best_x[0] - 0.85e-3).abs() < 2.5e-4;
    UseCaseResult::new(
        "P141",
        CAT13,
        "모의 담금질(Simulated Annealing) 기반 비평활 임계형 Kessler 온난우 자동변환 모수 역추정",
        ok,
        format!("추정 qc_crit={:.3} g/kg(참값 0.850), k_auto={:.3}e-3, 비용 {:.3}-> {:.5}", out.best_x[0] * 1e3, out.best_x[1] * 1e3, out.initial_cost, out.best_cost),
    )
}

fn p142_pso_gaussian_plume_source_inversion() -> UseCaseResult {
    // Unknown chemical leak at stack height H = 42 m, emission rate Q = 85 g/s; 6 downwind sensors
    let sensors: [(f64, f64); 6] = [
        (300.0, 0.0),
        (500.0, 25.0),
        (800.0, -30.0),
        (1200.0, 0.0),
        (1600.0, 50.0),
        (2200.0, 0.0),
    ];
    let obs: Vec<f64> = sensors
        .iter()
        .map(|&(x, y)| {
            gaussian_plume_concentration((x, y, 1.5), 0.085, 5.0, 42.0, 0.08 * x, 0.06 * x).unwrap()
        })
        .collect();

    let res = pso_optimize(
        &[(10.0, 200.0), (10.0, 100.0)],
        PsoConfig {
            n_particles: 28,
            iterations: 80,
            ..PsoConfig::default()
        },
        |p| {
            sensors
                .iter()
                .zip(obs.iter())
                .map(|(&(x, y), &c_obs)| {
                    let c_sim = gaussian_plume_concentration(
                        (x, y, 1.5),
                        p[0] * 1e-3,
                        5.0,
                        p[1],
                        0.08 * x,
                        0.06 * x,
                    )
                    .unwrap();
                    ((c_sim - c_obs) * 1e6).powi(2)
                })
                .sum()
        },
    );
    let ok = (res.best_x[0] - 85.0).abs() < 2.5 && (res.best_x[1] - 42.0).abs() < 2.5;
    UseCaseResult::new(
        "P142",
        CAT13,
        "입자군집 최적화(PSO) 휴리스틱 기반 다지점 농도 센서로부터 대기오염 배출원(Q, H) 역추적",
        ok,
        format!("역추정 배출률 Q={:.2} g/s(참값 85.0), 유효굴뚝고도 H={:.2} m(참값 42.0)", res.best_x[0], res.best_x[1]),
    )
}

fn p143_de_radar_zr_exponent_calibration() -> UseCaseResult {
    // Tropical convective Z = a * R^b calibration (true a = 250, b = 1.25) from radar dBZ + AWS gauge pairs
    let dbz_samples = [24.0, 30.0, 36.0, 42.0, 48.0, 52.0];
    let gauge_mmhr: Vec<f64> = dbz_samples
        .iter()
        .map(|&z| radar_dbz_to_rain_rate_mmhr(z, 250.0, 1.25))
        .collect();

    let res = differential_evolution(
        &[(80.0, 500.0), (1.0, 2.0)],
        DeConfig {
            pop_size: 28,
            generations: 85,
            ..DeConfig::default()
        },
        |p| {
            dbz_samples
                .iter()
                .zip(gauge_mmhr.iter())
                .map(|(&z, &r_obs)| {
                    let r_est = radar_dbz_to_rain_rate_mmhr(z, p[0], p[1]);
                    (r_est - r_obs).powi(2)
                })
                .sum()
        },
    );
    let ok = res.best_cost < 0.05 && (res.best_x[0] - 250.0).abs() < 6.0 && (res.best_x[1] - 1.25).abs() < 0.03;
    UseCaseResult::new(
        "P143",
        CAT13,
        "차분진화(DE/rand/1/bin) 메타휴리스틱 기반 한반도 여름철 대류성 강수 레이더 Z-R 계수 보정",
        ok,
        format!("보정 Z=a·R^b: a={:.1}(참값 250.0), b={:.3}(참값 1.250), 잔차제곱합={:.5}", res.best_x[0], res.best_x[1], res.best_cost),
    )
}

fn p144_cma_es_oi_correlation_length_tuning() -> UseCaseResult {
    // Tune OI background error std sigma_b and correlation length L via leave-one-out cross-validation
    let x_grid: Vec<f64> = (0..21).map(|i| i as f64 * 25.0).collect(); // 0..500 km
    let truth: Vec<f64> = x_grid.iter().map(|&x| 290.0 + 4.0 * (x / 110.0).sin()).collect();
    let bg: Vec<f64> = x_grid.iter().map(|_| 290.0).collect();
    let obs_idx = [2usize, 6, 10, 14, 18];

    let res = sep_cma_es(&[1.0, 40.0], 12.0, 75, 144, |p| {
        let sb = p[0].clamp(0.3, 10.0);
        let l_km = p[1].clamp(15.0, 400.0);
        let pen = if !(0.3..=10.0).contains(&p[0]) || !(15.0..=400.0).contains(&p[1]) {
            25.0 + (p[0] - sb).powi(2) + (p[1] - l_km).powi(2)
        } else {
            0.0
        };
        let mut loocv = 0.0;
        for &hold in &obs_idx {
            let train_pos: Vec<f64> = obs_idx
                .iter()
                .copied()
                .filter(|&i| i != hold)
                .map(|i| x_grid[i])
                .collect();
            let train_val: Vec<f64> = obs_idx
                .iter()
                .copied()
                .filter(|&i| i != hold)
                .map(|i| truth[i])
                .collect();
            let xa =
                optimal_interpolation_1d(&x_grid, &bg, &train_pos, &train_val, sb * sb, 0.16, l_km)
                    .unwrap();
            loocv += (xa[hold] - truth[hold]).powi(2);
        }
        loocv + pen
    });
    let ok = res.best_cost < res.initial_cost * 0.05 && res.best_cost < 1.0;
    UseCaseResult::new(
        "P144",
        CAT13,
        "sep-CMA-ES 공분산 적응 진화전략 기반 최적내삽법(OI) 배경오차 상관길이 교차검증 튜닝",
        ok,
        format!("LOOCV 오차: 초기 {:.3} -> 튜닝 후 {:.4} (최적 상관길이 L={:.1} km, σ_b={:.2} K)", res.initial_cost, res.best_cost, res.best_x[1], res.best_x[0]),
    )
}

fn p145_nsga2_pareto_nwp_skill_vs_latency() -> UseCaseResult {
    // 8 NWP/AI forecast configurations: [RMSE_K (min), Latency_ms (min)]
    let configs = vec![
        vec![0.42, 95.0],  // high-res ensemble (Pareto rank 0)
        vec![0.55, 28.0],  // 3D-SFNO medium (Pareto rank 0)
        vec![0.78, 6.0],   // 1D-SFNO quantized fast (Pareto rank 0)
        vec![0.68, 45.0],  // dominated by #1
        vec![0.85, 35.0],  // dominated by #1 and #2
        vec![0.95, 110.0], // doubly dominated (rank 2)
    ];
    let ranked = nsga2_rank_and_crowding(&configs);
    let front0: Vec<usize> = ranked
        .iter()
        .filter(|it| it.front_rank == 0)
        .map(|it| it.index)
        .collect();
    let ok = front0 == vec![0, 1, 2] && ranked[5].front_rank >= 2 && ranked[1].crowding_distance > 0.5;
    UseCaseResult::new(
        "P145",
        CAT13,
        "NSGA-II 비지배 정렬·혼잡거리 휴리스틱을 통한 기상모델 예보오차(RMSE) vs 지연시간 파레토 전선",
        ok,
        format!("파레토 1전선(Rank 0) 모델={front0:?}, 중간모델 혼잡거리={:.2}, 열등모델 Rank={}", ranked[1].crowding_distance, ranked[5].front_rank),
    )
}

fn p146_nelder_mead_ebm_climate_calibration() -> UseCaseResult {
    // True parameters (alpha=0.30, eps=0.612) yield T_present=288.24K & T_LGM(S=1358, alpha+0.05)=282.80K
    let t_target_now = zero_dim_ebm_equilibrium_temp_k(1361.0, 0.30, 0.612, 0.0).unwrap();
    let t_target_lgm = zero_dim_ebm_equilibrium_temp_k(1358.0, 0.35, 0.612, 0.0).unwrap();
    let res = nelder_mead_simplex(&[0.44, 0.78], 0.06, 160, |p| {
        let alpha = p[0].clamp(0.05, 0.85);
        let eps = p[1].clamp(0.20, 0.99);
        let bound_pen = 500.0 * ((p[0] - alpha).powi(2) + (p[1] - eps).powi(2));
        let t_now = zero_dim_ebm_equilibrium_temp_k(1361.0, alpha, eps, 0.0).unwrap();
        let t_lgm = zero_dim_ebm_equilibrium_temp_k(1358.0, alpha + 0.05, eps, 0.0).unwrap();
        (t_now - t_target_now).powi(2) + (t_lgm - t_target_lgm).powi(2) + bound_pen
    });
    let ok = res.best_cost < 1e-4 && (res.best_x[0] - 0.30).abs() < 0.01;
    UseCaseResult::new(
        "P146",
        CAT14,
        "Nelder-Mead 무미분 심플렉스 휴리스틱을 통한 기후 에너지균형모델(현재·빙하기) 알베도/방출률 보정",
        ok,
        format!("보정 α={:.4}(참값 0.3000), ε={:.4}(참값 0.6120), 오차 {:.1} -> {:.2e}", res.best_x[0], res.best_x[1], res.initial_cost, res.best_cost),
    )
}

fn p147_bayesian_gp_ei_sfno_lr_tuning() -> UseCaseResult {
    // Use 1D Gaussian Process + Expected Improvement (EI) to tune log10(LR) in [-1.8, 0.3] for 30-step 2-block nonlinear SFNO training!
    let grid = LatLonGrid::gaussian(8, 16);
    let x0 = rossby_haurwitz_wave(&grid, 0.0, 3);
    let y1 = rossby_haurwitz_wave(&grid, 0.25, 3);
    let climo = vec![0.0; grid.num_cells()];

    let (best_log_lr, best_rmse, _, ys) =
        bayesian_optimize_1d_ei((-1.8, 0.3), 3, 7, 0.35, |log_lr| {
            let lr = 10.0f64.powf(log_lr);
            let mut sfno = SfnoForecaster::new(grid.clone(), 5);
            let mut rmse = 10.0;
            for _ in 0..30 {
                if let Ok(m) = sfno.train_step(&x0, &y1, &climo, lr, 2.0) {
                    rmse = if m.rmse.is_finite() { m.rmse } else { 10.0 };
                }
            }
            rmse
        });
    let worst_init = ys[..3].iter().copied().fold(0.0f64, f64::max);
    let ok = best_rmse < 0.03 && best_rmse < worst_init * 0.2;
    UseCaseResult::new(
        "P147",
        CAT14,
        "1D 가우시안 프로세스(GP) + 기대개선량(EI) 베이지안 최적화 휴리스틱 SFNO 학습률 탐색",
        ok,
        format!("10회 평가 최적 LR=10^({best_log_lr:.2})={:.3} -> 30스텝 비선형 SFNO RMSE={best_rmse:.5}", 10.0f64.powf(best_log_lr)),
    )
}

fn p148_ucb1_multi_physics_scheme_selection() -> UseCaseResult {
    // 4 cumulus parameterization schemes with unknown skill scores [0.52, 0.68, 0.89, 0.61]
    let true_skills = [0.52, 0.68, 0.89, 0.61];
    let mut bandit = Ucb1Bandit::new(4, 0.45);
    let mut rng = metml_core::Philox4x32::new(148, 1);
    for _ in 0..120 {
        let arm = bandit.select_arm();
        let noise = (rng.next_normal_f32x4()[0] as f64) * 0.08;
        bandit.update(arm, (true_skills[arm] + noise).clamp(0.0, 1.0));
    }
    let best_arm = (0..4).max_by_key(|&i| bandit.counts[i]).unwrap();
    let ok = best_arm == 2 && bandit.counts[2] > 70;
    UseCaseResult::new(
        "P148",
        CAT14,
        "UCB1 상한신뢰구간 밴딧 휴리스틱 기반 실시간 최우수 적운 물리모수화 방안 자동 선택",
        ok,
        format!("120회 예보 사이클 중 최적 방안(#2, skill=0.89) 선택 비율={}/120회", bandit.counts[2]),
    )
}

fn p149_ensemble_spread_targeted_observations() -> UseCaseResult {
    // Adaptive observation targeting heuristic: rank candidate dropsonde zones by ensemble variance * downstream impact weight
    let n = 24;
    let mut ens_var = vec![0.25; n];
    let mut impact = vec![0.4; n];
    ens_var[7] = 4.2;
    impact[7] = 0.95; // Upstream baroclinic trough sensitivity maximum!
    ens_var[15] = 3.1;
    impact[15] = 0.85;

    let (targets, _, score) = submodular_greedy_maximize(n, 2, |sel| {
        (0..n)
            .map(|j| {
                let red = sel
                    .iter()
                    .map(|&s| (-((j as f64 - s as f64).abs()) / 2.5).exp())
                    .fold(0.0f64, f64::max);
                ens_var[j] * impact[j] * red
            })
            .sum()
    });
    let ok = targets.contains(&7) && targets.contains(&15) && score > 7.0;
    UseCaseResult::new(
        "P149",
        CAT14,
        "앙상블 스프레드 × 하류 민감도 결합 목표관측(Targeted Observation) 우선순위 휴리스틱",
        ok,
        format!("최우선 목표관측 구역={targets:?} (상류 기압골 민감 구역 #7, #15 정확 포착, 기대오차감소={score:.2})"),
    )
}

fn p150_puct_mcts_typhoon_evacuation_planning() -> UseCaseResult {
    // 2-stage disaster response MCTS:
    // Action 0: Do nothing (low immediate cost 0, but catastrophic storm-surge penalty -20 if landfall hits)
    // Action 1: Pre-stage pumps & coastal evacuation (-3 setup cost, prevents surge damage -> +8 net safety score)
    // Action 2: Full region shutdown (-12 economic cost, +2 safety)
    let mcts = mcts_puct_plan(
        0usize,
        90,
        1.25,
        1.0,
        |&state| match state {
            0 => (vec![0.5, 0.3, 0.2], 0.0, false), // prior naively favors Action 0!
            1 => (vec![1.0], -18.0, false),
            2 => (vec![1.0], 9.0, false),
            3 => (vec![1.0], 1.0, false),
            _ => (Vec::new(), 0.0, true),
        },
        |&state, act| match (state, act) {
            (0, 0) => (1, 0.0),
            (0, 1) => (2, -3.0),
            (0, 2) => (3, -12.0),
            (1, _) => (4, -20.0),
            (2, _) => (4, 11.0),
            (3, _) => (4, 2.0),
            _ => (4, 0.0),
        },
    );
    let ok = mcts.best_root_action == 1 && mcts.root_action_q_values[1] > 5.0;
    UseCaseResult::new(
        "P150",
        CAT14,
        "PUCT 몬테카를로 트리 탐색(MCTS) 휴리스틱 기반 태풍 해일 선제 대피·배수 다단계 방재 의사결정",
        ok,
        format!("근시안적 무대응(사전확률 0.5, Q={:.1}) 극복 -> 선제 대피(#1, 방문 {}회, Q=+{:.1}) 최적 선택", mcts.root_action_q_values[0], mcts.root_action_visits[1], mcts.root_action_q_values[1]),
    )
}

fn p151_beam_search_severe_warning_scenarios() -> UseCaseResult {
    // 3-step warning escalation trajectory search (beam_width = 3) over discrete hazard levels 0..3
    let target_hazards = [1i32, 3, 2]; // Advisory -> Warning -> Step-down Advisory
    let beams = beam_search_tree(vec![0i32], 3, 3, |seq, step| {
        let prev = *seq.last().unwrap();
        (0..=3)
            .map(|lvl| {
                let mut ns = seq.clone();
                ns.push(lvl);
                let accuracy = -((lvl - target_hazards[step]).abs() as f64) * 3.0;
                let whiplash_pen = -((lvl - prev).abs() as f64) * 0.4;
                let lookahead_h = -0.2 * ((lvl - 2).abs() as f64);
                (ns, accuracy + whiplash_pen, lookahead_h)
            })
            .collect()
    });
    let ok = beams[0].state == vec![0, 1, 3, 2];
    UseCaseResult::new(
        "P151",
        CAT14,
        "K-빔 탐색(Beam Search) 휴리스틱을 이용한 다중 시간대 기상특보 발령·해제 시나리오 최적화",
        ok,
        format!("최적 특보 시퀀스={:?} (누적 효용 점수={:.2})", &beams[0].state[1..], beams[0].cumulative_score),
    )
}

fn p152_sfno_spectral_tail_clipping_guard() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(16, 32);
    let sht = SphericalHarmonics::new(grid.clone(), 10);
    let base = rossby_haurwitz_wave(&grid, 0.0, 4);
    let mut spec = sht.forward(&base);
    let e_synoptic = spec.degree_spectrum()[4];

    // Inject catastrophic high-wavenumber spectral ringing at l=9, 10 (simulating unstable rollout)
    for l in 9..=10 {
        for m in 0..=l {
            let idx = metml_weather::SpectralField::mode_idx(l, m);
            spec.cos_coeff[idx] = 2.5;
            if m > 0 {
                spec.sin_coeff[idx] = 2.5;
            }
        }
    }
    let e_tail_before = spec.degree_spectrum()[9] + spec.degree_spectrum()[10];

    // Heuristic spectral tail clipper: enforce k^-3 enstrophy cascade envelope above l >= 6
    let e_ref = spec.degree_spectrum()[4].max(1e-6);
    for l in 6..=10 {
        let cap = e_ref * (4.0 / (l as f64)).powi(3);
        let cur_e = spec.degree_spectrum()[l];
        if cur_e > cap {
            let scale = (cap / cur_e).sqrt();
            for m in 0..=l {
                let idx = metml_weather::SpectralField::mode_idx(l, m);
                spec.cos_coeff[idx] *= scale;
                spec.sin_coeff[idx] *= scale;
            }
        }
    }
    let e_tail_after = spec.degree_spectrum()[9] + spec.degree_spectrum()[10];
    let ok = e_tail_before > 50.0 && e_tail_after < e_synoptic * 0.6;
    UseCaseResult::new(
        "P152",
        CAT14,
        "SFNO 장기 롤아웃 고주파 발산 감지 및 k⁻³ 엔스트로피 캐스케이드 스펙트럼 클리핑 휴리스틱",
        ok,
        format!("고파수(l=9..10) 발산 에너지 {e_tail_before:.2} -> 물리 스펙트럼 클리핑 후 {e_tail_after:.4}"),
    )
}

fn p153_adaptive_physics_weight_pinn_sfno() -> UseCaseResult {
    // Planetary mass field (mean = 1.0 + wave) where uncalibrated initial skip_w = 0.75 starts with 0.25 global mass deficit!
    let grid = LatLonGrid::gaussian(12, 24);
    let x0: Vec<f64> = rossby_haurwitz_wave(&grid, 0.0, 3)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let y1: Vec<f64> = rossby_haurwitz_wave(&grid, 0.2, 3)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let climo = vec![1.0; grid.num_cells()];

    let mut sfno = SfnoForecaster::new(grid, 6);
    sfno.skip_w = 0.72; // Initial planetary mass imbalance (-0.28)
    let mut lambda_mass = 0.5;
    let mut last_m = sfno.train_step(&x0, &y1, &climo, 0.85, lambda_mass).unwrap();
    let init_drift = last_m.loss.mass_drift_abs;
    for _ in 0..60 {
        if last_m.loss.mass_drift_abs > 0.05 * last_m.rmse {
            lambda_mass = (lambda_mass * 1.12).min(6.0);
        }
        last_m = sfno.train_step(&x0, &y1, &climo, 0.85, lambda_mass).unwrap();
    }
    let ok = last_m.rmse < 0.02 && last_m.loss.mass_drift_abs < init_drift * 0.02;
    UseCaseResult::new(
        "P153",
        CAT14,
        "물리 잔차 비율 기반 적응형 가중치(Adaptive λ_mass) 휴리스틱 하이브리드 PINN-SFNO 학습",
        ok,
        format!("적응형 λ_mass 0.5->{lambda_mass:.2}: 전구 질량오차 {init_drift:.3} -> {:.2e}, RMSE={:.4}", last_m.loss.mass_drift_abs, last_m.rmse),
    )
}

fn p154_gradient_entropy_amr_eyewall_refinement() -> UseCaseResult {
    // Adaptive Mesh Refinement (AMR) tagging heuristic: refine top cells exceeding mean + 1.5*std of |grad V|
    let (rows, cols) = (20, 20);
    let mut wind = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let d_km = (((r as f64 - 10.0).powi(2) + (c as f64 - 10.0).powi(2)).sqrt()) * 15.0;
            let (_, v) = holland_typhoon_profile(d_km.max(3.0), 935.0, 1010.0, 30.0, 1.5, 6e-5);
            wind[r * cols + c] = v;
        }
    }
    let mut grads = Vec::with_capacity((rows - 2) * (cols - 2));
    for r in 1..(rows - 1) {
        for c in 1..(cols - 1) {
            let gx = 0.5 * (wind[r * cols + c + 1] - wind[r * cols + c - 1]);
            let gy = 0.5 * (wind[(r + 1) * cols + c] - wind[(r - 1) * cols + c]);
            grads.push((r, c, (gx * gx + gy * gy).sqrt()));
        }
    }
    let mean_g = grads.iter().map(|p| p.2).sum::<f64>() / (grads.len() as f64);
    let std_g = (grads.iter().map(|p| (p.2 - mean_g).powi(2)).sum::<f64>() / (grads.len() as f64)).sqrt();
    let thresh = mean_g + 1.5 * std_g;
    let refined: Vec<_> = grads.iter().filter(|p| p.2 >= thresh).collect();
    let frac = (refined.len() as f64) / (grads.len() as f64);
    let ok = !refined.is_empty() && frac < 0.18;
    UseCaseResult::new(
        "P154",
        CAT14,
        "풍속 구배 임계(μ + 1.5σ) 적응형 메쉬 세분화(AMR) 휴리스틱의 태풍 눈벽 고해상도 격자 집중",
        ok,
        format!("전체 격자 중 상위 {:.1}%({}개 눈벽 격자)만 선택 세분화 -> 연산량 {:.1}% 절감", frac * 100.0, refined.len(), (1.0 - frac) * 100.0),
    )
}

fn p155_quantile_mapping_extreme_rain_debias() -> UseCaseResult {
    // NWP model systematically under-predicts heavy monsoon rainfall by ~35%
    let model_cdf: Vec<f64> = (0..=20).map(|i| (i as f64).powf(1.35)).collect();
    let obs_cdf: Vec<f64> = (0..=20).map(|i| (i as f64).powf(1.52)).collect();
    let raw_95th = model_cdf[19];
    let true_95th = obs_cdf[19];
    let corrected = quantile_mapping_bias_correction(raw_95th, &model_cdf, &obs_cdf);
    let ok = (corrected - true_95th).abs() < 1e-9 && corrected > raw_95th * 1.4;
    UseCaseResult::new(
        "P155",
        CAT14,
        "경험적 누적분포 분위수 매핑(Quantile Mapping) 후처리 휴리스틱을 통한 극한강수 과소모의 보정",
        ok,
        format!("95퍼센타일 강수: 원시 모델={raw_95th:.1} mm/hr -> QM 편향보정={corrected:.1} mm/hr (관측 {true_95th:.1})"),
    )
}

fn p156_kalman_chi2_innovation_outlier_gating() -> UseCaseResult {
    // Cloud-contaminated satellite radiance spike (+28 K glitch at step 3) rejected by 3-sigma chi^2 innovation gate!
    let obs: [f64; 6] = [289.8, 290.2, 290.1, 318.5, 290.0, 289.9];
    let mut x = 289.5f64;
    let mut p = 1.0f64;
    let q = 0.05f64;
    let r = 0.25f64;
    let mut rejected = 0usize;

    for &y in &obs {
        let p_pred = p + q;
        let s_innov_var = p_pred + r;
        let chi2 = (y - x).powi(2) / s_innov_var;
        if chi2 > 9.0 {
            p = p_pred;
            rejected += 1;
        } else {
            let step = kalman_filter_1d_cycle(x, p, 1.0, q, r, &[y])[0];
            x = step.0;
            p = step.1;
        }
    }
    let ok = rejected == 1 && (x - 290.0).abs() < 0.25;
    UseCaseResult::new(
        "P156",
        CAT14,
        "칼만 이노베이션 카이제곱(χ² > 9) 게이팅 휴리스틱 기반 구름오염 위성 복사휘도 스파이크 자동 기각",
        ok,
        format!("구름오염 스파이크(318.5K) 기각={rejected}건, 최종 동화 기온={x:.2} K (참값 290.0 K)"),
    )
}

fn p157_time_lagged_ensemble_exponential_blend() -> UseCaseResult {
    let lags_hr: [f64; 5] = [24.0, 18.0, 12.0, 6.0, 0.0];
    let cycle_preds: [f64; 5] = [15.4, 16.8, 17.6, 18.5, 18.3]; // true obs = 18.4 C
    let weights: Vec<f64> = lags_hr.iter().map(|&h| (-0.12 * h).exp()).collect();
    let w_sum: f64 = weights.iter().sum();
    let lagged_ens: f64 = cycle_preds
        .iter()
        .zip(weights.iter())
        .map(|(f, w)| f * w / w_sum)
        .sum();
    let unweighted: f64 = cycle_preds.iter().sum::<f64>() / 5.0;
    let ok = (lagged_ens - 18.4).abs() < (unweighted - 18.4).abs() * 0.4;
    UseCaseResult::new(
        "P157",
        CAT14,
        "시간 지연 앙상블(Time-Lagged Ensemble) 지수감쇠 가중 휴리스틱을 통한 예보 점프 억제",
        ok,
        format!("지수감쇠 지연앙상블={lagged_ens:.2}°C (오차 {:.2}K) vs 단순평균={unweighted:.2}°C", (lagged_ens - 18.4).abs()),
    )
}

fn p158_mamba2_bomb_cyclone_rapid_deepening() -> UseCaseResult {
    let ssm = SelectiveSsm::new(4, 8, 158);
    let mut seq = vec![0.0f32; 25 * 4];
    let mut slp_series = Vec::with_capacity(25);
    for hr in 0..25 {
        let slp = if hr < 6 {
            1008.0 - 0.3 * (hr as f64)
        } else {
            1006.2 - 1.65 * ((hr - 6) as f64)
        };
        slp_series.push(slp);
        let dp_dt = if hr == 0 { 0.0 } else { slp - slp_series[hr - 1] };
        seq[hr * 4] = ((1010.0 - slp) / 30.0) as f32;
        seq[hr * 4 + 1] = (-dp_dt) as f32;
        seq[hr * 4 + 2] = 0.8;
        seq[hr * 4 + 3] = 0.5;
    }
    let ssm_feat = ssm.forward(&seq, 25).unwrap();
    let bergeron_38n = ((slp_series[0] - slp_series[24]) / 24.0)
        * (60.0f64.to_radians().sin() / 38.0f64.to_radians().sin());
    let ssm_response = (ssm_feat[24 * 4].abs() - ssm_feat[2 * 4].abs()).abs();
    let ok = bergeron_38n > 1.0 && ssm_response > 0.05;
    UseCaseResult::new(
        "P158",
        CAT14,
        "Mamba-2 SSM 상태추적 + Sanders-Gyakum Bergeron(>1.0) 휴리스틱 결합 폭탄저기압 급발달 탐지",
        ok,
        format!("38°N 24시간 기압강하 {:.1} hPa -> {:.2} Bergeron(폭탄저기압), SSM 상태변화={ssm_response:.3}", slp_series[0] - slp_series[24], bergeron_38n),
    )
}

fn p159_kan_l1_pruning_compact_law_discovery() -> UseCaseResult {
    // 3-input KAN where only x0 truly drives target y = x0^2; x1 and x2 are irrelevant distractors!
    let mut kan = KanSplineLayer::new(3, 1, 8, -1.0, 1.0);
    let mut rng = metml_core::Philox4x32::new(159, 0);
    for _ in 0..280 {
        let u = rng.next_uniform_f32x4();
        let x0 = u[0] * 2.0 - 1.0;
        let x1 = u[1] * 2.0 - 1.0;
        let x2 = u[2] * 2.0 - 1.0;
        let _ = kan.train_step(&[x0, x1, x2], &[x0 * x0], 0.14);
        kan.shrink_l1(0.0020);
    }
    let (e0, e1, e2) = (
        kan.input_edge_l1_norm(0),
        kan.input_edge_l1_norm(1),
        kan.input_edge_l1_norm(2),
    );
    let ok = e0 > (e1 + e2) * 3.0;
    UseCaseResult::new(
        "P159",
        CAT14,
        "KAN 스플라인 + L1 희소 가지치기 휴리스틱을 통한 무관 기상 예측인자 자동 제거 및 핵심 변수 식별",
        ok,
        format!("엣지 중요도 L1 노름: 핵심인자 x₀={e0:.3} >> 잡음인자 x₁={e1:.3}, x₂={e2:.3}"),
    )
}

fn p160_end_to_end_typhoon_routing_metlm_advisory() -> UseCaseResult {
    let (rows, cols) = (16, 32);
    let grid = LatLonGrid::gaussian(rows, cols);
    let mut slp = vec![1010.0; rows * cols];
    let mut vort = vec![1e-5; rows * cols];
    let mut warm = vec![0.1; rows * cols];
    let mut wind = vec![8.0; rows * cols];

    for r in 0..rows {
        for c in 0..cols {
            let d_km = (((r as f64 - 8.0).powi(2) + (c as f64 - 16.0).powi(2)).sqrt()) * 55.0;
            let (p, v) = holland_typhoon_profile(d_km.max(6.0), 945.0, 1010.0, 32.0, 1.6, 7e-5);
            slp[r * cols + c] = p;
            wind[r * cols + c] = v.max(8.0);
            if d_km < 30.0 {
                vort[r * cols + c] = 2.0e-4;
                warm[r * cols + c] = 5.2;
            }
        }
    }
    let tcs = detect_typhoon_centers_heuristic(&grid, &slp, &vort, &warm, (985.0, 8e-5, 2.0));
    let route = weather_routing_astar_typhoon(rows, cols, &wind, 25.0, (8, 4), (8, 28)).unwrap();

    let advisory = format!(
        "MARITIME WARNING: TC {:.0}hPa detected; A* safe route {} waypoints.",
        tcs[0].min_slp_hpa,
        route.path.len()
    );
    let tok = BpeTokenizer::train(&advisory.repeat(3), 280);
    let ids = tok.encode(&advisory);
    let lm = MetLm::new(
        MetLmConfig {
            vocab_size: tok.vocab_size(),
            d_model: 24,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            ffn_dim: 48,
            max_seq_len: 64,
            rms_eps: 1e-5,
        },
        160,
    );
    let logits = lm.forward_logits(&ids[..8]).unwrap();
    let ok = tcs.len() == 1
        && route.path.iter().any(|&(r, _)| r != 8)
        && tok.decode(&ids) == advisory
        && logits.iter().all(|v| v.is_finite());
    UseCaseResult::new(
        "P160",
        CAT14,
        "통합 기상항해 시스템(태풍 중심 추적 휴리스틱 -> A* 안전항로 탐색 -> MetLm 해상특보문 인코딩)",
        ok,
        format!("태풍({:.0}hPa) 탐지 -> {}격자 안전우회 -> 특보 {}토큰 MetLm 추론 완료", tcs[0].min_slp_hpa, route.path.len(), ids.len()),
    )
}
