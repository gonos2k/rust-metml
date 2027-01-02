//! Use Cases `P236`..=`P268`:
//! - Category 21 (`P236`..=`P252`): Statistical Machine Learning, Bayesian Filtering/MCMC & Graphical Models
//! - Category 22 (`P253`..=`P268`): Optimal Transport, FlashAttention-2, xLSTM, Reinforcement Learning & Explainable AI

use super::UseCaseResult;
use core::f64::consts::PI;
use metml_core::Philox4x32;
use metml_nn::{
    conformal_prediction_quantile, cosine_lr, dbscan_cluster, dp_sgd_clipped_noisy_step,
    exact_shapley_values, flash_attention_tiled_forward, gae_advantages_and_returns,
    gbdt_fit_predict_1d, gmm_em_1d, hmc_sample_1d, hmm_forward_and_viterbi,
    infonce_symmetric_loss_and_grad, integrated_gradients, kernel_ridge_regression_rbf,
    kmeans_plusplus, neural_ode_rk4_integrate, pagerank_power_iteration, particle_filter_smc_1d,
    ppo_clipped_surrogate_loss, rts_kalman_smoother_1d, sinkhorn_optimal_transport,
    slstm_stabilized_scan, spectral_clustering_2way, svm_rbf_smo_train, tabular_q_learning_grid,
    DpSgdConfig, FlashAttnConfig, KrrRbfConfig, LinearSsm1D, QGridConfig,
};
use metml_tensor::{cholesky_solve_f64, lbfgs_minimize};

const CAT21: &str = "21. 통계기계학습·베이지안추론·확률그래프모델";
const CAT22: &str = "22. 최적수송·플래시어텐션·강화학습·설명가능AI";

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

pub fn run_p236_to_p268() -> Vec<UseCaseResult> {
    vec![
        p236_kmeans_plusplus_synoptic_regime_clustering(),
        p237_spectral_clustering_fiedler_nonconvex_rings(),
        p238_dbscan_lightning_core_and_outlier_rejection(),
        p239_gmm_em_bimodal_land_sea_breeze_mixture(),
        p240_hmm_forward_viterbi_monsoon_typhoon_regime_decode(),
        p241_svm_rbf_smo_nonlinear_severe_storm_boundary(),
        p242_kernel_ridge_regression_orographic_temperature(),
        p243_gbdt_friedman_gradient_boosting_ozone_prediction(),
        p244_rts_kalman_smoother_reanalysis_mse_reduction(),
        p245_particle_filter_smc_nonlinear_cubic_sensor_tracking(),
        p246_hamiltonian_monte_carlo_bimodal_posterior_sampling(),
        p247_pagerank_teleconnection_climate_hub_ranking(),
        p248_split_conformal_prediction_finite_sample_coverage(),
        p249_mahalanobis_cholesky_correlated_sensor_anomaly(),
        p250_isotonic_pava_monotonic_pop_calibration(),
        p251_platt_sigmoid_lbfgs_probability_calibration(),
        p252_mutual_information_typhoon_ri_feature_selection(),
        p253_sinkhorn_optimal_transport_displaced_rainband(),
        p254_flash_attention2_online_tiled_exactness(),
        p255_xlstm_slstm_exponential_gate_overflow_immunity(),
        p256_gae_lambda_advantage_bias_variance_trajectory(),
        p257_ppo_clipped_surrogate_policy_trust_region(),
        p258_tabular_q_learning_storm_avoidance_grid_policy(),
        p259_infonce_symmetric_contrastive_satellite_radar_align(),
        p260_neural_ode_rk4_continuous_vortex_flow(),
        p261_exact_shapley_coalition_efficiency_and_dummy_axiom(),
        p262_integrated_gradients_completeness_axiom(),
        p263_dp_sgd_per_sample_clipping_and_gaussian_privacy(),
        p264_fedprox_non_iid_regional_weather_federated_averaging(),
        p265_sgdr_cosine_warm_restarts_basin_escape(),
        p266_polyak_ema_weight_averaging_noisy_sgd_stabilization(),
        p267_focal_loss_extreme_tornado_class_imbalance_focus(),
        p268_knowledge_distillation_temperature_kl_transfer(),
    ]
}

// ============================================================================
// Category 21: P236..=P252
// ============================================================================

fn p236_kmeans_plusplus_synoptic_regime_clustering() -> UseCaseResult {
    // 3 synoptic pressure-wind regimes: Siberian High (-6, -4), North Pacific High (6, 5), Typhoon Low (0, 9)
    let centers = [[-6.0, -4.0], [6.0, 5.0], [0.0, 9.0]];
    let mut rng = Philox4x32::new(236, 1);
    let mut data = Vec::with_capacity(36 * 2);
    for c in &centers {
        for _ in 0..12 {
            let z = rng.next_normal_f32x4();
            data.push(c[0] + 0.35 * (z[0] as f64));
            data.push(c[1] + 0.35 * (z[1] as f64));
        }
    }
    let km = kmeans_plusplus(36, 2, &data, 3, 30, 236).unwrap();
    let pure = (0..3).all(|g| {
        let lbl = km.assignments[g * 12];
        km.assignments[g * 12..(g + 1) * 12].iter().all(|&a| a == lbl)
    });
    let uniq_clusters = km.assignments[0] != km.assignments[12] && km.assignments[12] != km.assignments[24] && km.assignments[0] != km.assignments[24];
    let ok = pure && uniq_clusters && km.inertia < 16.0;
    UseCaseResult::new(
        "P236",
        CAT21,
        "K-Means++ (D^2 확률 시딩) 한반도 3대 종관 기압배치(시베리아·북태평양·태풍) 무감독 완벽 군집화",
        ok,
        format!("3개 군집 순도=100%, 수렴 반복={}회, 군집 내 관성(Inertia)={:.2}", km.iters, km.inertia),
    )
}

fn p237_spectral_clustering_fiedler_nonconvex_rings() -> UseCaseResult {
    // Concentric inner ring (r=1, 8 pts, chord=0.77) + outer ring (r=3, 16 pts, chord=1.17, radial gap=2.0)
    let mut pts = Vec::with_capacity(24);
    for k in 0..8 {
        let th = 2.0 * PI * (k as f64) / 8.0;
        pts.push((th.cos(), th.sin()));
    }
    for k in 0..16 {
        let th = 2.0 * PI * (k as f64) / 16.0;
        pts.push((3.0 * th.cos(), 3.0 * th.sin()));
    }
    let n = 24usize;
    let mut aff = vec![0.0; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d2 = (pts[i].0 - pts[j].0).powi(2) + (pts[i].1 - pts[j].1).powi(2);
            // Local Gaussian affinity sigma=0.55 connects neighbors along each ring (d<=1.17), weak across radial gap (d>=2.0)!
            let w = (-d2 / (2.0 * 0.55 * 0.55)).exp();
            aff[i * n + j] = w;
            aff[j * n + i] = w;
        }
    }
    let (labels, lambda2) = spectral_clustering_2way(n, &aff).unwrap();
    let inner_same = labels[..8].iter().all(|&l| l == labels[0]);
    let outer_same = labels[8..].iter().all(|&l| l == labels[8]);
    let ok = inner_same && outer_same && labels[0] != labels[8] && lambda2 > 1e-4 && lambda2 < 0.25;
    UseCaseResult::new(
        "P237",
        CAT21,
        "정규화 그래프 라플라시안 Fiedler 고유벡터(λ2) 기반 2-Way 스펙트럼 군집화 비볼록 동심원 태풍안벽 분리",
        ok,
        format!("내부링(8점)·외부링(16점) 100% 분리 성공, 대수적 연결도 λ2={lambda2:.5}"),
    )
}

fn p238_dbscan_lightning_core_and_outlier_rejection() -> UseCaseResult {
    // 2 dense thunderstorm lightning cells + 2 isolated sensor-glitch strikes
    let strikes = vec![
        10.0, 20.0, 10.2, 20.1, 9.9, 19.8, 10.1, 20.2, // cell 0
        30.0, 35.0, 30.2, 34.9, 29.8, 35.1, 30.1, 35.2, // cell 1
        80.0, 80.0, -45.0, 90.0, // 2 isolated noise outliers
    ];
    let labels = dbscan_cluster(10, 2, &strikes, 0.7, 3).unwrap();
    let noise_cnt = labels.iter().filter(|&&l| l == -1).count();
    let ok = noise_cnt == 2 && labels[8] == -1 && labels[9] == -1 && labels[0] == 0 && labels[4] == 1;
    UseCaseResult::new(
        "P238",
        CAT21,
        "DBSCAN 밀도 기반 공간 클러스터링 다중 뇌우 낙뢰 코어 추출 및 고립 센서 오탐 노이즈(-1) 자동 배제",
        ok,
        format!("탐지 뇌우 셀=2개, 배제된 고립 이상치={noise_cnt}개, 레이블={labels:?}"),
    )
}

fn p239_gmm_em_bimodal_land_sea_breeze_mixture() -> UseCaseResult {
    let mut rng = Philox4x32::new(239, 3);
    let mut winds = Vec::with_capacity(120);
    // Land breeze ~ N(-3.0, 0.5^2) (40%), Sea breeze ~ N(+4.5, 0.7^2) (60%)
    for _ in 0..48 {
        winds.push(-3.0 + 0.5 * (rng.next_normal_f32x4()[0] as f64));
    }
    for _ in 0..72 {
        winds.push(4.5 + 0.7 * (rng.next_normal_f32x4()[0] as f64));
    }
    let gmm = gmm_em_1d(&winds, 2, 60).unwrap();
    let ok = (gmm.means[0] + 3.0).abs() < 0.25
        && (gmm.means[1] - 4.5).abs() < 0.25
        && (gmm.weights[0] - 0.4).abs() < 0.08;
    UseCaseResult::new(
        "P239",
        CAT21,
        "가우시안 혼합모델(GMM) 로그-합-지수 EM 알고리즘 연안 육풍·해풍 양봉 분포 혼합비·평균 복원",
        ok,
        format!("복원 평균=[{:.2}, {:.2}]m/s, 혼합비=[{:.2}, {:.2}], LL={:.1}", gmm.means[0], gmm.means[1], gmm.weights[0], gmm.weights[1], gmm.log_likelihood),
    )
}

fn p240_hmm_forward_viterbi_monsoon_typhoon_regime_decode() -> UseCaseResult {
    // 3 hidden synoptic states: 0=Dry, 1=MonsoonFront, 2=Typhoon; 3 discrete rain-rate bins (Low=0, Mod=1, Extreme=2)
    let init = [0.75, 0.20, 0.05];
    let trans = [
        0.80, 0.18, 0.02, //
        0.10, 0.75, 0.15, //
        0.05, 0.15, 0.80,
    ];
    let emit = [
        0.85, 0.13, 0.02, // Dry -> mostly Low
        0.10, 0.78, 0.12, // Monsoon -> mostly Mod
        0.02, 0.13, 0.85, // Typhoon -> mostly Extreme
    ];
    let obs = [0, 0, 0, 1, 1, 1, 2, 2, 2];
    let hmm = hmm_forward_and_viterbi(&init, &trans, &emit, &obs).unwrap();
    let ok = hmm.viterbi_states == vec![0, 0, 0, 1, 1, 1, 2, 2, 2]
        && hmm.forward_log_likelihood >= hmm.viterbi_log_prob;
    UseCaseResult::new(
        "P240",
        CAT21,
        "은닉 마르코프 모델(HMM) 로그 Forward 주변우도 및 Viterbi 최우 기상 레짐(건조->장마->태풍) 복호화",
        ok,
        format!("Viterbi 상태열={:?}, logP_fwd={:.2} >= logP_vit={:.2}", hmm.viterbi_states, hmm.forward_log_likelihood, hmm.viterbi_log_prob),
    )
}

fn p241_svm_rbf_smo_nonlinear_severe_storm_boundary() -> UseCaseResult {
    // Non-linearly separable concentric storm-core classification: inner core (+1) vs outer ring (-1)
    let mut x = Vec::new();
    let mut y = Vec::new();
    for k in 0..8 {
        let th = 2.0 * PI * (k as f64) / 8.0;
        x.extend_from_slice(&[0.6 * th.cos(), 0.6 * th.sin()]);
        y.push(1.0);
    }
    for k in 0..8 {
        let th = 2.0 * PI * (k as f64) / 8.0;
        x.extend_from_slice(&[2.2 * th.cos(), 2.2 * th.sin()]);
        y.push(-1.0);
    }
    let svm = svm_rbf_smo_train(16, 2, &x, &y, 0.8, 8.0, 40).unwrap();
    let correct = (0..16)
        .filter(|&i| (svm.predict_sign(&x[2 * i..2 * i + 2]) - y[i]).abs() < 1e-9)
        .count();
    let test_inner = svm.predict_sign(&[0.1, -0.2]);
    let test_outer = svm.predict_sign(&[2.0, 1.1]);
    let ok = correct == 16 && test_inner == 1.0 && test_outer == -1.0;
    UseCaseResult::new(
        "P241",
        CAT21,
        "Platt SMO 쌍대 최적화 RBF 커널 SVM 비선형 동심원 슈퍼셀 코어/외곽 경계 100% 분류",
        ok,
        format!("학습 정확도={correct}/16 (100%), 미학습 코어={test_inner:+.0}, 외곽={test_outer:+.0}"),
    )
}

fn p242_kernel_ridge_regression_orographic_temperature() -> UseCaseResult {
    // Nonlinear mountain temperature inversion + lapse curve y(z) = sin(2.5 z) - 0.8 z
    let x_tr: Vec<f64> = (0..15).map(|i| (i as f64) * 0.2).collect();
    let y_tr: Vec<f64> = x_tr.iter().map(|&z| (2.5 * z).sin() - 0.8 * z).collect();
    let x_te: Vec<f64> = (0..14).map(|i| (i as f64) * 0.2 + 0.1).collect();
    let y_te_true: Vec<f64> = x_te.iter().map(|&z| (2.5 * z).sin() - 0.8 * z).collect();
    let preds = kernel_ridge_regression_rbf(
        KrrRbfConfig {
            d: 1,
            gamma: 1.8,
            alpha: 1e-4,
        },
        &x_tr,
        &y_tr,
        &x_te,
    )
    .unwrap();
    let rmse = (preds
        .iter()
        .zip(y_te_true.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / (x_te.len() as f64))
        .sqrt();
    let ok = rmse < 0.02;
    UseCaseResult::new(
        "P242",
        CAT21,
        "Cholesky 쌍대 해법 RBF 커널 능형회귀(KRR) 비선형 산악 역전층-감률 고도별 기온 정밀 내삽",
        ok,
        format!("미관측 중간고도 14지점 비선형 내삽 RMSE={rmse:.5} K"),
    )
}

fn p243_gbdt_friedman_gradient_boosting_ozone_prediction() -> UseCaseResult {
    // Nonlinear piecewise radiation-ozone curve
    let x_tr: Vec<f64> = (0..24).map(|i| (i as f64) * 0.25).collect();
    let f_true = |x: f64| -> f64 {
        if x < 2.0 {
            30.0 + 5.0 * x
        } else if x < 4.2 {
            40.0 + 22.0 * (x - 2.0)
        } else {
            88.4 - 8.0 * (x - 4.2)
        }
    };
    let y_tr: Vec<f64> = x_tr.iter().map(|&x| f_true(x)).collect();
    let mean_y = y_tr.iter().sum::<f64>() / (y_tr.len() as f64);
    let init_rmse = (y_tr.iter().map(|&y| (y - mean_y).powi(2)).sum::<f64>() / (y_tr.len() as f64)).sqrt();

    let (pred_tr, pred_te) = gbdt_fit_predict_1d(&x_tr, &y_tr, &[1.0, 3.0, 5.0], 35, 0.25).unwrap();
    let tr_rmse = (pred_tr
        .iter()
        .zip(y_tr.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / (y_tr.len() as f64))
        .sqrt();
    let ok = tr_rmse < init_rmse * 0.08 && (pred_te[1] - f_true(3.0)).abs() < 4.5;
    UseCaseResult::new(
        "P243",
        CAT21,
        "Friedman 그래디언트 부스팅 회귀트리(GBDT Depth-2 35트리) 비선형 광화학 오존 농도 학습",
        ok,
        format!("초기 RMSE={init_rmse:.2} -> GBDT={tr_rmse:.3} ppb, 피크구간 예측={:.1}(참값 {:.1})", pred_te[1], f_true(3.0)),
    )
}

fn p244_rts_kalman_smoother_reanalysis_mse_reduction() -> UseCaseResult {
    let mut rng = Philox4x32::new(244, 11);
    let t_len = 40usize;
    let mut x_true = Vec::with_capacity(t_len);
    let mut y_obs = Vec::with_capacity(t_len);
    let mut x = 1.5_f64;
    for _ in 0..t_len {
        let z = rng.next_normal_f32x4();
        x = 0.92 * x + 0.25 * (z[0] as f64);
        x_true.push(x);
        y_obs.push(x + 0.75 * (z[1] as f64));
    }
    let (filt, smooth) = rts_kalman_smoother_1d(
        LinearSsm1D {
            f_trans: 0.92,
            q_var: 0.25 * 0.25,
            r_var: 0.75 * 0.75,
            x0: 1.5,
            p0: 0.5,
        },
        &y_obs,
    )
    .unwrap();
    let rmse_obs = (y_obs.iter().zip(x_true.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / (t_len as f64)).sqrt();
    let rmse_filt = (filt.iter().zip(x_true.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / (t_len as f64)).sqrt();
    let rmse_smooth = (smooth.iter().zip(x_true.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / (t_len as f64)).sqrt();
    let ok = rmse_smooth < rmse_filt && rmse_filt < rmse_obs;
    UseCaseResult::new(
        "P244",
        CAT21,
        "Rauch-Tung-Striebel (RTS) 고정구간 칼만 스무더 전방 필터 대비 기후 재분석 사후 RMSE 엄격 개선",
        ok,
        format!("관측 RMSE={rmse_obs:.4} -> 전방 칼만={rmse_filt:.4} -> 양방향 RTS 스무더={rmse_smooth:.4}"),
    )
}

fn p245_particle_filter_smc_nonlinear_cubic_sensor_tracking() -> UseCaseResult {
    let mut rng = Philox4x32::new(245, 5);
    let t_len = 25usize;
    let mut x_true = Vec::with_capacity(t_len);
    let mut y_obs = Vec::with_capacity(t_len);
    let mut x = 1.2_f64;
    for _ in 0..t_len {
        let z = rng.next_normal_f32x4();
        x = 0.85 * x + 0.30 * (z[0] as f64);
        x_true.push(x);
        y_obs.push(0.1 * x.powi(3) + x + 0.25 * (z[1] as f64));
    }
    let est = particle_filter_smc_1d(&y_obs, 250, 0.30, 0.25, 2450).unwrap();
    let rmse = (est
        .iter()
        .zip(x_true.iter())
        .skip(2)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / ((t_len - 2) as f64))
        .sqrt();
    let ok = rmse < 0.35;
    UseCaseResult::new(
        "P245",
        CAT21,
        "Kitagawa 체계적 재샘플링 입자필터(SMC 250입자) 비선형 3차 복사센서 관측모델 상태 추적",
        ok,
        format!("비선형 상태 추적 RMSE={rmse:.4} (관측 잡음 σ=0.25 환경)"),
    )
}

fn p246_hamiltonian_monte_carlo_bimodal_posterior_sampling() -> UseCaseResult {
    // Double-well climate potential U(x) = 0.12 * (x^2 - 4)^2 => modes at x = -2 and x = +2 (barrier ~ 1.92 kT)!
    let (samples, acc_rate) = hmc_sample_1d(0.1, 0.22, 14, 600, 246, |x| {
        let d = x * x - 4.0;
        let log_p = -0.12 * d * d;
        let grad = -0.48 * x * d;
        (log_p, grad)
    })
    .unwrap();
    let left_visits = samples.iter().filter(|&&x| x < -1.0).count();
    let right_visits = samples.iter().filter(|&&x| x > 1.0).count();
    let ok = acc_rate > 0.65 && left_visits > 100 && right_visits > 100;
    UseCaseResult::new(
        "P246",
        CAT21,
        "심플렉틱 Leapfrog 해밀토니안 몬테카를로(HMC) 이중 우물(x=±2) 기후 다중평형 사후분포 횡단 샘플링",
        ok,
        format!("HMC 수락률={:.1}%, 좌측평형(-2)={left_visits}회 / 우측평형(+2)={right_visits}회 방문", acc_rate * 100.0),
    )
}

fn p247_pagerank_teleconnection_climate_hub_ranking() -> UseCaseResult {
    // Node 0 (Equatorial Pacific ENSO hub) receives teleconnection influence links from nodes 1..4 + dangling node 5
    let graph = vec![
        vec![1, 2],
        vec![0],
        vec![0, 3],
        vec![0],
        vec![0, 2],
        vec![], // dangling polar node handled via uniform teleportation
    ];
    let pr = pagerank_power_iteration(6, &graph, 0.85, 100).unwrap();
    let sum_pr: f64 = pr.iter().sum();
    let top_node = (0..6).max_by(|&a, &b| pr[a].total_cmp(&pr[b])).unwrap();
    let ok = (sum_pr - 1.0).abs() < 1e-12 && top_node == 0 && pr[0] > 0.30;
    UseCaseResult::new(
        "P247",
        CAT21,
        "Google PageRank 감쇠 거듭제곱 반복(댕글링 텔레포테이션) 전지구 기후 원격상관 핵심 허브 식별",
        ok,
        format!("1위 허브 노드=#{top_node}(PageRank={:.4}), 확률질량 합={sum_pr:.6}", pr[0]),
    )
}

fn p248_split_conformal_prediction_finite_sample_coverage() -> UseCaseResult {
    let mut rng = Philox4x32::new(248, 9);
    // Heavy-tailed mixture forecast errors on calibration (80) and held-out test (200)
    let draw_err = |r: &mut Philox4x32| -> f64 {
        let z = r.next_normal_f32x4();
        let u = r.next_uniform_f32x4()[0];
        let scale = if u < 0.15 { 3.2 } else { 0.8 };
        (z[0] as f64 * scale).abs()
    };
    let cal: Vec<f64> = (0..80).map(|_| draw_err(&mut rng)).collect();
    let q90 = conformal_prediction_quantile(&cal, 0.10).unwrap();
    let test_covered = (0..200).filter(|_| draw_err(&mut rng) <= q90).count();
    let emp_cov = (test_covered as f64) / 200.0;
    let ok = (0.85..=0.98).contains(&emp_cov) && q90 > 1.2;
    UseCaseResult::new(
        "P248",
        CAT21,
        "분포 무관 Split Conformal Prediction 비가우시안 두꺼운 꼬리 기온오차 유한표본 90% 커버리지 보장",
        ok,
        format!("보정 반폭 q_0.90=±{q90:.3}K, 미학습 200표본 실측 커버리지={:.1}% (목표 90%)", emp_cov * 100.0),
    )
}

fn p249_mahalanobis_cholesky_correlated_sensor_anomaly() -> UseCaseResult {
    // Highly correlated T & Td covariance: rho = 0.98 => var(T-Td) is tiny!
    // Point (1.5, -1.5) has modest marginal |z|=1.5 (misses univariate 3-sigma QC!)
    // yet massive Mahalanobis distance because T and Td moved opposite!
    let cov = [1.0, 0.96, 0.96, 1.0];
    let normal_shift = [1.8, 1.75]; // moves WITH correlation
    let subtle_fault = [1.5, -1.5]; // violates T-Td correlation!
    let s_norm = cholesky_solve_f64(2, &cov, &normal_shift).unwrap();
    let s_fault = cholesky_solve_f64(2, &cov, &subtle_fault).unwrap();
    let d_norm = (normal_shift[0] * s_norm[0] + normal_shift[1] * s_norm[1]).sqrt();
    let d_fault = (subtle_fault[0] * s_fault[0] + subtle_fault[1] * s_fault[1]).sqrt();
    let ok = d_norm < 2.2 && d_fault > 10.0;
    UseCaseResult::new(
        "P249",
        CAT21,
        "공분산 Cholesky 역산 마할라노비스 거리(D_M) 단변량 3σ QC가 놓치는 기온-노점 상관파괴 센서고장 탐지",
        ok,
        format!("정상 동반변동 D_M={d_norm:.2} (<3σ) vs 상관파괴 센서결함(|z|=1.5) D_M={d_fault:.2} (>10σ 검출)"),
    )
}

fn p250_isotonic_pava_monotonic_pop_calibration() -> UseCaseResult {
    // Pool-Adjacent-Violators Algorithm (PAVA) enforcing monotonically non-decreasing PoP calibration
    let raw_bins = [0.05, 0.28, 0.18, 0.52, 0.44, 0.85, 0.92];
    // Exact O(N) stack-based PAVA weighted block pooling
    let mut blocks: Vec<(f64, usize)> = Vec::new();
    for &y in &raw_bins {
        blocks.push((y, 1));
        while blocks.len() >= 2 {
            let n_b = blocks.len();
            let (s2, c2) = blocks[n_b - 1];
            let (s1, c1) = blocks[n_b - 2];
            if s1 / (c1 as f64) > s2 / (c2 as f64) {
                blocks.pop();
                blocks.pop();
                blocks.push((s1 + s2, c1 + c2));
            } else {
                break;
            }
        }
    }
    let mut iso = Vec::with_capacity(raw_bins.len());
    for (s, c) in blocks {
        iso.extend(core::iter::repeat_n(s / (c as f64), c));
    }
    let monotone = iso.windows(2).all(|w| w[0] <= w[1] + 1e-12);
    let mean_preserved = (iso.iter().sum::<f64>() - raw_bins.iter().sum::<f64>()).abs() < 1e-12;
    let ok = monotone && mean_preserved && (iso[1] - 0.23).abs() < 1e-12;
    UseCaseResult::new(
        "P250",
        CAT21,
        "Pool-Adjacent-Violators (PAVA) O(N) 단조 등위회귀(Isotonic) 강수확률(PoP) 역전 교정 및 기댓값 보존",
        ok,
        format!("단조성 만족={monotone}, 평균 보존={mean_preserved}, 교정 PoP=[{:.2}, {:.2}, {:.2}, {:.2}]", iso[0], iso[1], iso[3], iso[6]),
    )
}

fn p251_platt_sigmoid_lbfgs_probability_calibration() -> UseCaseResult {
    // Calibrate uncalibrated margin scores f_i into P(y=1|f) = 1 / (1 + exp(A*f + B)) via L-BFGS NLL minimization
    let scores = [-3.0, -2.1, -1.2, -0.4, 0.5, 1.3, 2.2, 3.1];
    let targets = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let opt = lbfgs_minimize(&[0.0, 0.0], 4, 50, 1e-8, |ab| {
        let (a, b) = (ab[0], ab[1]);
        let mut nll = 0.0;
        let mut ga = 0.0;
        let mut gb = 0.0;
        for (&f, &t) in scores.iter().zip(targets.iter()) {
            let z = a * f + b;
            // Smooth L2 regularization 0.05*(a^2 + b^2) prevents infinite separation slope
            let p = 1.0 / (1.0 + z.exp());
            nll += -(t * p.max(1e-15).ln() + (1.0 - t) * (1.0 - p).max(1e-15).ln());
            let dp_dz = -p * (1.0 - p);
            // d(-t ln p - (1-t) ln(1-p))/dz = (p - t) * (-1) ? Check: z = A f + B, p = 1/(1+e^z), ln p = -ln(1+e^z),
            // nll_i = t ln(1+e^z) + (1-t)(ln(1+e^z) - z) = ln(1+e^z) - (1-t)z => d/dz = e^z/(1+e^z) - (1-t) = (1-p) - (1-t) = t - p!
            let _ = dp_dz;
            let dz = t - p;
            ga += dz * f;
            gb += dz;
        }
        nll += 0.05 * (a * a + b * b);
        ga += 0.1 * a;
        gb += 0.1 * b;
        (nll, vec![ga, gb])
    })
    .unwrap();
    let p_neg = 1.0 / (1.0 + (opt.x[0] * (-2.5) + opt.x[1]).exp());
    let p_pos = 1.0 / (1.0 + (opt.x[0] * 2.5 + opt.x[1]).exp());
    let ok = opt.x[0] < -1.0 && p_neg < 0.08 && p_pos > 0.92;
    UseCaseResult::new(
        "P251",
        CAT21,
        "Platt 시그모이드 로지스틱 확률 교정(L-BFGS 우도 최적화) 악기상 판별 마진의 보정 확률 변환",
        ok,
        format!("최적 A={:.3}, B={:.3} -> P(f=-2.5)={p_neg:.3}, P(f=+2.5)={p_pos:.3}", opt.x[0], opt.x[1]),
    )
}

fn p252_mutual_information_typhoon_ri_feature_selection() -> UseCaseResult {
    // Discrete Shannon Mutual Information I(X; Y) on 3 candidate predictors for Rapid Intensification (RI):
    // X0 = nonlinear |shear - opt| <= thr (strongest MI), X1 = weak linear correlate, X2 = pure noise
    let n = 64usize;
    let mi_binary = |x: &[usize], y: &[usize]| -> f64 {
        let mut joint = [[0usize; 2]; 2];
        let mut px = [0usize; 2];
        let mut py = [0usize; 2];
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            joint[xi][yi] += 1;
            px[xi] += 1;
            py[yi] += 1;
        }
        let nf = n as f64;
        let mut mi = 0.0;
        for a in 0..2 {
            for b in 0..2 {
                if joint[a][b] > 0 {
                    let pxy = (joint[a][b] as f64) / nf;
                    let pa = (px[a] as f64) / nf;
                    let pb = (py[b] as f64) / nf;
                    mi += pxy * (pxy / (pa * pb)).log2();
                }
            }
        }
        mi
    };
    let ri: Vec<usize> = (0..n).map(|i| usize::from(i % 4 == 1 || i % 4 == 2)).collect();
    let x_ohc_shear: Vec<usize> = ri
        .iter()
        .enumerate()
        .map(|(i, &y)| if i % 16 == 0 { 1 - y } else { y })
        .collect();
    let x_weak: Vec<usize> = (0..n).map(|i| usize::from(i % 3 == 0)).collect();
    let x_noise: Vec<usize> = (0..n).map(|i| i % 2).collect();

    let mi0 = mi_binary(&x_ohc_shear, &ri);
    let mi1 = mi_binary(&x_weak, &ri);
    let mi2 = mi_binary(&x_noise, &ri);
    let ok = mi0 > 0.55 && mi1 < 0.05 && mi2 < 1e-12;
    UseCaseResult::new(
        "P252",
        CAT21,
        "Shannon 상호정보량 I(X;Y) 특징 선택을 통한 태풍 급강화(RI) 비선형 해양열용량·시어 핵심인자 선별",
        ok,
        format!("I(OHC·시어; RI)={mi0:.3} bits >> 약상관={mi1:.3}, 독립잡음={mi2:.2e} bits"),
    )
}

// ============================================================================
// Category 22: P253..=P268
// ============================================================================

fn p253_sinkhorn_optimal_transport_displaced_rainband() -> UseCaseResult {
    // 6-bin 1D rainband: truth at bin 1, Forecast A shifted by 1 bin (bin 2), Forecast B shifted by 4 bins (bin 5).
    // Pixel-wise L2 gives IDENTICAL double-penalty distance to Forecast A and Forecast B!
    // Sinkhorn Wasserstein Optimal Transport strictly prefers Forecast A (shift=1) over Forecast B (shift=4)!
    let n = 6usize;
    let truth = [0.02_f64, 0.90, 0.02, 0.02, 0.02, 0.02];
    let fcst_near = [0.02_f64, 0.02, 0.90, 0.02, 0.02, 0.02];
    let fcst_far = [0.02_f64, 0.02, 0.02, 0.02, 0.02, 0.90];

    let l2_near: f64 = truth.iter().zip(fcst_near.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
    let l2_far: f64 = truth.iter().zip(fcst_far.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();

    let mut cost = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let d = ((i as f64) - (j as f64)) / ((n - 1) as f64);
            cost[i * n + j] = d * d;
        }
    }
    let ot_near = sinkhorn_optimal_transport(&truth, &fcst_near, &cost, 0.25, 800).unwrap();
    let ot_far = sinkhorn_optimal_transport(&truth, &fcst_far, &cost, 0.25, 800).unwrap();
    let ok = (l2_near - l2_far).abs() < 1e-12
        && ot_near.marginal_error < 1e-8
        && ot_far.marginal_error < 1e-8
        && ot_far.transport_cost > ot_near.transport_cost * 5.0;
    UseCaseResult::new(
        "P253",
        CAT22,
        "로그 도메인 Sinkhorn-Knopp 엔트로피 최적수송(OT) 이동 강수대 L2 이중벌점 무감각 극복 검증",
        ok,
        format!("L2(1칸={l2_near:.3} == 4칸={l2_far:.3}) vs Sinkhorn W2^2(1칸={:.4} << 4칸={:.4})", ot_near.transport_cost, ot_far.transport_cost),
    )
}

fn p254_flash_attention2_online_tiled_exactness() -> UseCaseResult {
    let (seq, d) = (17usize, 8usize); // non-multiple of tile size (Br=4, Bc=5) testing boundary tail tiles!
    let mut rng = Philox4x32::new(254, 1);
    let q: Vec<f64> = (0..(seq * d)).map(|_| rng.next_normal_f32x4()[0] as f64).collect();
    let k: Vec<f64> = (0..(seq * d)).map(|_| rng.next_normal_f32x4()[0] as f64).collect();
    let v: Vec<f64> = (0..(seq * d)).map(|_| rng.next_normal_f32x4()[0] as f64).collect();

    let tiled = flash_attention_tiled_forward(
        FlashAttnConfig {
            seq_q: seq,
            seq_kv: seq,
            head_dim: d,
            block_r: 4,
            block_c: 5,
            causal: true,
        },
        &q,
        &k,
        &v,
    )
    .unwrap();
    let full = flash_attention_tiled_forward(
        FlashAttnConfig {
            seq_q: seq,
            seq_kv: seq,
            head_dim: d,
            block_r: seq,
            block_c: seq,
            causal: true,
        },
        &q,
        &k,
        &v,
    )
    .unwrap();
    let max_diff = max_nan(tiled.iter().zip(full.iter()).map(|(a, b)| (a - b).abs()));
    let sram_ratio = (seq * seq) as f64 / (4.0 * 5.0);
    let ok = max_diff < 1e-13;
    UseCaseResult::new(
        "P254",
        CAT22,
        "Dao FlashAttention-2 비정렬 블록 타일링(Br=4, Bc=5, T=17) 인과 어텐션 기계정밀도 일치 증명",
        ok,
        format!("타일 vs 전체 어텐션 최대오차={max_diff:.2e}, 스코어 버퍼 절감={sram_ratio:.1}x"),
    )
}

fn p255_xlstm_slstm_exponential_gate_overflow_immunity() -> UseCaseResult {
    // Naive exp(800.0) overflows IEEE-754 f64 (> 709.78 -> +Inf -> Inf/Inf = NaN!),
    // while sLSTM stabilizer m_t keeps gates in [0, 1] and recalls key spike at t=0 across 12 steps!
    let naive_overflow = 800.0_f64.exp().is_infinite();
    let z = [1.0, -0.1, 0.1, -0.05, 0.02, -0.03, 0.01, 0.0];
    let log_i = [820.0, 790.0, 785.0, 780.0, 775.0, 770.0, 765.0, 760.0];
    let log_f = [0.0, 815.0, 815.0, 815.0, 815.0, 815.0, 815.0, 815.0];
    let o = [4.0; 8];
    let h = slstm_stabilized_scan(&z, &log_i, &log_f, &o).unwrap();
    let ok = naive_overflow && h.iter().all(|v| v.is_finite()) && h[7] > 0.70;
    UseCaseResult::new(
        "P255",
        CAT22,
        "xLSTM (sLSTM) 로그 안정화 상태(m_t) 지수 게이팅 IEEE-754 오버플로(+820) 면역 및 장기 기억 보존",
        ok,
        format!("단순 exp(800)=+Inf({naive_overflow}) vs sLSTM h[7]={:.4} (유한·기억보존 100%)", h[7]),
    )
}

fn p256_gae_lambda_advantage_bias_variance_trajectory() -> UseCaseResult {
    // Sparse terminal flood-mitigation reward +10 at step 4; TD(0) (lambda=0) sees 0 at step 0, GAE(0.95) propagates credit!
    let rewards = [0.0, 0.0, 0.0, 0.0, 10.0];
    let values = [0.5, 0.5, 0.5, 0.5, 0.5];
    let dones = [false, false, false, false, true];
    let (adv_td0, _) = gae_advantages_and_returns(&rewards, &values, 0.0, &dones, 0.99, 0.0).unwrap();
    let (adv_gae, ret_gae) =
        gae_advantages_and_returns(&rewards, &values, 0.0, &dones, 0.99, 0.95).unwrap();
    let ok = adv_td0[0].abs() < 0.01 && adv_gae[0] > 7.0 && ret_gae[4] > 9.9;
    UseCaseResult::new(
        "P256",
        CAT22,
        "Schulman 일반화 우위 추정 GAE(γ=0.99, λ=0.95) 지연된 기상방재 보상 다단계 신용할당 검증",
        ok,
        format!("초기 시점 우위 TD(0) A_0={:.4} vs GAE(0.95) A_0={:.3}, 종단 타깃={:.2}", adv_td0[0], adv_gae[0], ret_gae[4]),
    )
}

fn p257_ppo_clipped_surrogate_policy_trust_region() -> UseCaseResult {
    // Token 0: ratio = exp(0.1) ~ 1.105 (inside [0.8, 1.2], grad active)
    // Token 1: ratio = exp(0.6) ~ 1.822 > 1.2 with A > 0 (clipped, grad == 0!)
    // Token 2: ratio = exp(-0.6) ~ 0.549 < 0.8 with A < 0 (clipped, grad == 0!)
    let logp_old = [-1.0, -1.0, -1.0];
    let logp_new = [-0.9, -0.4, -1.6];
    let adv = [2.0, 2.0, -2.0];
    let (loss, grad) = ppo_clipped_surrogate_loss(&logp_new, &logp_old, &adv, 0.2).unwrap();
    let ok = grad[0] < -0.5 && grad[1].abs() < 1e-12 && grad[2].abs() < 1e-12 && loss.is_finite();
    UseCaseResult::new(
        "P257",
        CAT22,
        "PPO 클리핑 서로게이트 목적함수(ε=0.2) 신뢰영역 내 그래디언트 전파 및 과도한 정책 이탈 자동 차단",
        ok,
        format!("PPO loss={loss:.3}, 활성 grad[0]={:.3} vs 클리핑 차단 grad[1..2]=[{:.1e}, {:.1e}]", grad[0], grad[1], grad[2]),
    )
}

fn p258_tabular_q_learning_storm_avoidance_grid_policy() -> UseCaseResult {
    // 5x5 airspace grid from (0,0) to (4,4) with a severe squall-line wall blocking row 2 cols 0..3
    let hazards = [(2, 0), (2, 1), (2, 2), (2, 3)];
    let out = tabular_q_learning_grid(
        QGridConfig {
            rows: 5,
            cols: 5,
            goal: (4, 4),
            episodes: 450,
            alpha: 0.25,
            gamma: 0.95,
            seed: 258,
        },
        &hazards,
    )
    .unwrap();
    let reached = out.greedy_path.last() == Some(&(4, 4));
    let zero_hits = out.greedy_path.iter().all(|pt| !hazards.contains(pt));
    // Manhattan shortest path length from (0,0) to (4,4) around (2,4) is 8 steps (9 waypoints)!
    let ok = reached && zero_hits && out.greedy_path.len() == 9;
    UseCaseResult::new(
        "P258",
        CAT22,
        "Watkins 오프폴리시 테이블 Q-Learning 스콜선 장벽(5x5 격자) 무충돌 최단 우회 정책(8스텝) 학습",
        ok,
        format!("목표 도달={reached}, 뇌우 충돌=0건, 학습 경로 길이={}스텝 ({:?})", out.greedy_path.len() - 1, out.greedy_path),
    )
}

fn p259_infonce_symmetric_contrastive_satellite_radar_align() -> UseCaseResult {
    // 4 paired (IR satellite, Doppler radar) embeddings: optimize z_a via gradient descent on symmetric InfoNCE!
    let n = 4usize;
    let d = 4usize;
    let z_b = vec![
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    let mut z_a = vec![
        0.2, 0.3, -0.1, 0.1, //
        -0.1, 0.2, 0.3, 0.0, //
        0.1, -0.2, 0.2, 0.3, //
        0.2, 0.0, -0.1, 0.2,
    ];
    let (loss0, g0) = infonce_symmetric_loss_and_grad(n, d, &z_a, &z_b, 0.2).unwrap();
    // Finite-difference check on z_a[0]
    let eps = 1e-6;
    let mut zp = z_a.clone();
    let mut zm = z_a.clone();
    zp[0] += eps;
    zm[0] -= eps;
    let (lp, _) = infonce_symmetric_loss_and_grad(n, d, &zp, &z_b, 0.2).unwrap();
    let (lm, _) = infonce_symmetric_loss_and_grad(n, d, &zm, &z_b, 0.2).unwrap();
    let fd_err = (g0[0] - (lp - lm) / (2.0 * eps)).abs();

    for _ in 0..45 {
        let (_, g) = infonce_symmetric_loss_and_grad(n, d, &z_a, &z_b, 0.2).unwrap();
        for (p, &gi) in z_a.iter_mut().zip(g.iter()) {
            *p -= 0.15 * gi;
        }
    }
    let (loss1, _) = infonce_symmetric_loss_and_grad(n, d, &z_a, &z_b, 0.2).unwrap();
    let ok = fd_err < 1e-7 && loss1 < loss0 * 0.05;
    UseCaseResult::new(
        "P259",
        CAT22,
        "대칭 InfoNCE 대조학습(CLIP/SimCLR) 위성-레이더 멀티모달 임베딩 정렬 및 유한차분 그래디언트 검증",
        ok,
        format!("InfoNCE 손실 {loss0:.3} -> {loss1:.4}, 해석적 그래디언트 오차={fd_err:.2e}"),
    )
}

fn p260_neural_ode_rk4_continuous_vortex_flow() -> UseCaseResult {
    // Pure solid-body cyclone rotation dz/dt = [-omega * y, omega * x] over 1 full period T = 2*pi
    let y0 = [3.0, 4.0]; // radius = 5.0
    let y_end = neural_ode_rk4_integrate(&y0, 0.0, 2.0 * PI, 128, |_t, z| vec![-z[1], z[0]]).unwrap();
    let err = ((y_end[0] - y0[0]).powi(2) + (y_end[1] - y0[1]).powi(2)).sqrt();
    let r_drift = (y_end[0].hypot(y_end[1]) - 5.0).abs();
    let ok = err < 1e-5 && r_drift < 1e-6;
    UseCaseResult::new(
        "P260",
        CAT22,
        "연속 깊이 Neural ODE 4차 Runge-Kutta 벡터장 적분을 통한 회전 사이클론 라그랑주 궤적 보존",
        ok,
        format!("1주기 회전 복귀오차={err:.2e}, 반경 드리프트={r_drift:.2e}"),
    )
}

fn p261_exact_shapley_coalition_efficiency_and_dummy_axiom() -> UseCaseResult {
    // Severe hail index game over 4 features: CAPE(0), Shear(1), FreezingLevel(2), IrrelevantStationID(3, dummy!)
    // Strong CAPE x Shear supercell synergy term 6.0 * x0 * x1
    let v_game = |mask: u32| -> f64 {
        let cape = f64::from(mask & 1);
        let shear = f64::from((mask >> 1) & 1);
        let fzl = f64::from((mask >> 2) & 1);
        let _dummy = f64::from((mask >> 3) & 1);
        1.0 + 3.0 * cape + 2.0 * shear + 1.5 * fzl + 6.0 * cape * shear
    };
    let phi = exact_shapley_values(4, v_game).unwrap();
    let total_gain = v_game(0b1111) - v_game(0);
    let eff_err = (phi.iter().sum::<f64>() - total_gain).abs();
    // Analytical Shapley: CAPE = 3 + 6/2 = 6.0, Shear = 2 + 6/2 = 5.0, FZL = 1.5, Dummy = 0.0
    let ok = eff_err < 1e-12 && (phi[0] - 6.0).abs() < 1e-12 && (phi[1] - 5.0).abs() < 1e-12 && phi[3].abs() < 1e-12;
    UseCaseResult::new(
        "P261",
        CAT22,
        "게임이론 정확 Shapley Value(2^4 연합) 슈퍼셀 우박 예측 CAPE×시어 시너지 분배 및 효율성·더미 공리 증명",
        ok,
        format!("φ=[CAPE:{:.1}, 시어:{:.1}, 빙결고도:{:.1}, 더미:{:.1e}], 효율성오차={eff_err:.2e}", phi[0], phi[1], phi[2], phi[3]),
    )
}

fn p262_integrated_gradients_completeness_axiom() -> UseCaseResult {
    // Nonlinear smooth convective storm predictor F(x) = exp(0.4*x0 + 0.3*x1) + sin(x0 * x2)
    let x0 = [0.0, 0.0, 0.0];
    let x = [1.4, 1.1, 0.9];
    let (ig, defect) = integrated_gradients(&x0, &x, 64, |z| {
        let e = (0.4 * z[0] + 0.3 * z[1]).exp();
        let val = e + (z[0] * z[2]).sin();
        let g0 = 0.4 * e + z[2] * (z[0] * z[2]).cos();
        let g1 = 0.3 * e;
        let g2 = z[0] * (z[0] * z[2]).cos();
        (val, vec![g0, g1, g2])
    })
    .unwrap();
    let ok = defect < 1e-4 && ig[0] > ig[1] && ig[0] > ig[2];
    UseCaseResult::new(
        "P262",
        CAT22,
        "Sundararajan Integrated Gradients 64-구간 리만 경로적분 비선형 대류모델 기여도 완전성 공리 검증",
        ok,
        format!("IG=[{:.3}, {:.3}, {:.3}], 완전성 결함 |∑IG-(F(x)-F(x0))|={defect:.2e}", ig[0], ig[1], ig[2]),
    )
}

fn p263_dp_sgd_per_sample_clipping_and_gaussian_privacy() -> UseCaseResult {
    // 7 normal weather station gradients (~1.0) + 1 extreme 500x adversarial/outlier gradient!
    // Unclipped SGD jumps wildly; DP-SGD clips each sample to C = 1.5 so single-record sensitivity is strictly bounded!
    let mut grads: Vec<Vec<f64>> = (0..7).map(|_| vec![-0.8, 0.6]).collect();
    grads.push(vec![400.0, -300.0]); // 500.0 L2 norm outlier!

    let mut p_dp = vec![1.0, -1.0];
    let clip_frac = dp_sgd_clipped_noisy_step(
        DpSgdConfig {
            lr: 0.2,
            max_grad_norm: 1.5,
            noise_multiplier: 0.3,
            seed: 263,
        },
        &mut p_dp,
        &grads,
    )
    .unwrap();
    let ok = (clip_frac - 0.125).abs() < 1e-12 && p_dp[0] > 1.05 && p_dp[1] < -1.04;
    UseCaseResult::new(
        "P263",
        CAT22,
        "Abadi 차분 프라이버시 DP-SGD 표본별 L2 클리핑(C=1.5) + 가우시안 잡음 500배 이상치 민감도 완벽 차단",
        ok,
        format!("클리핑 비율={:.1}%(1/8건), 다수방향 갱신 p=[{:.3}, {:.3}] (무클리핑 -8.86 폭주 방지)", clip_frac * 100.0, p_dp[0], p_dp[1]),
    )
}

fn p264_fedprox_non_iid_regional_weather_federated_averaging() -> UseCaseResult {
    let targets = [-8.0, 1.0, 10.0]; // global optimum = 1.0
    let run_fed = |mu_prox: f64| -> (f64, f64) {
        let mut w_glob = 0.0_f64;
        let mut client_drift = 0.0_f64;
        for _round in 0..8 {
            let mut local_ws = Vec::with_capacity(3);
            for &bk in &targets {
                let mut w = w_glob;
                for _ in 0..20 {
                    let grad = (w - bk) + mu_prox * (w - w_glob);
                    w -= 0.15 * grad;
                }
                local_ws.push(w);
            }
            client_drift = local_ws.iter().map(|&lw| (lw - w_glob).powi(2)).sum::<f64>() / 3.0;
            w_glob = local_ws.iter().sum::<f64>() / 3.0;
        }
        (w_glob, client_drift.sqrt())
    };
    let (w_avg, drift_avg) = run_fed(0.0);
    let (w_prox, drift_prox) = run_fed(2.0);
    let ok = (w_prox - 1.0).abs() < 0.05 && (w_avg - 1.0).abs() < 0.05 && drift_prox < drift_avg * 0.4;
    UseCaseResult::new(
        "P264",
        CAT22,
        "연합학습 FedProx 근접 정규화(μ=2.0) 비독립동등분포(Non-IID) 지역 기상청 클라이언트 드리프트 억제",
        ok,
        format!("전역 수렴 w*={w_prox:.3}(참값 1.0), 로컬 드리프트 편차 FedAvg={drift_avg:.2} -> FedProx={drift_prox:.2}"),
    )
}

fn p265_sgdr_cosine_warm_restarts_basin_escape() -> UseCaseResult {
    // 1D nonconvex mini-batch objective f(x) = 0.5*(f1(x) + f2(x)) = 0.08*x^2 + (1 - cos x):
    // Local minimum trap around x ~ 5.23 (f ~ 2.68), barrier at x ~ 3.79, global minimum at x = 0.0 (f = 0)!
    let eval_f = |x: f64| 0.08 * x * x + (1.0 - x.cos());
    let mb_grad = |x: f64, step: usize| -> f64 {
        if (step % 4) < 2 {
            0.32 * x // mini-batch f1(x) = 0.16 * x^2
        } else {
            2.0 * x.sin() // mini-batch f2(x) = 2 * (1 - cos x)
        }
    };

    // Low-LR monotonic schedule trapped in x ~ 5.23 local minimum
    let mut x_mono = 5.40_f64;
    for s in 0..120 {
        let lr = cosine_lr(s, 0, 120, 0.10, 1e-4) as f64;
        x_mono -= lr * mb_grad(x_mono, s);
    }

    // SGDR with warm restart burst at cycle 1 escaping x ~ 5.23 over barrier x ~ 3.79 into global minimum x = 0.0!
    let mut x_sgdr = 5.40_f64;
    for (cycle, &(eta_max, steps)) in [(0.10_f32, 40usize), (0.92, 60), (0.20, 60)].iter().enumerate() {
        let _ = cycle;
        for s in 0..steps {
            let lr = cosine_lr(s, 0, steps, eta_max, 1e-4) as f64;
            x_sgdr -= lr * mb_grad(x_sgdr, s);
        }
    }
    let f_mono = eval_f(x_mono);
    let f_sgdr = eval_f(x_sgdr);
    let ok = (x_mono - 5.23).abs() < 0.35 && x_sgdr.abs() < 0.02 && f_sgdr < f_mono * 0.01;
    UseCaseResult::new(
        "P265",
        CAT22,
        "Loshchilov-Hutter SGDR 코사인 웜 리스타트 스케줄 비볼록 국소 극소점(x≈5.23) 탈출 및 전역 최적해(x=0) 도달",
        ok,
        format!("단조감쇠 x={x_mono:.3}(국소함정 f={f_mono:.3}) vs SGDR 웜리스타트 x={x_sgdr:.5}(전역해 f={f_sgdr:.2e})"),
    )
}

fn p266_polyak_ema_weight_averaging_noisy_sgd_stabilization() -> UseCaseResult {
    let mut rng = Philox4x32::new(266, 3);
    let w_star = [2.0, -3.0];
    let mut w = [0.0, 0.0];
    let mut w_ema = [0.0, 0.0];
    let mut raw_sq_tail = 0.0;
    let mut ema_sq_tail = 0.0;
    for step in 0..600 {
        let z = rng.next_normal_f32x4();
        let g0 = (w[0] - w_star[0]) + 2.0 * (z[0] as f64);
        let g1 = (w[1] - w_star[1]) + 2.0 * (z[1] as f64);
        w[0] -= 0.45 * g0;
        w[1] -= 0.45 * g1;
        if step < 40 {
            w_ema = w;
        } else if step <= 100 {
            let k = (step - 39) as f64;
            w_ema[0] += (w[0] - w_ema[0]) / k;
            w_ema[1] += (w[1] - w_ema[1]) / k;
        } else {
            let beta = 0.992;
            w_ema[0] = beta * w_ema[0] + (1.0 - beta) * w[0];
            w_ema[1] = beta * w_ema[1] + (1.0 - beta) * w[1];
        }
        if step >= 350 {
            raw_sq_tail += (w[0] - w_star[0]).powi(2) + (w[1] - w_star[1]).powi(2);
            ema_sq_tail += (w_ema[0] - w_star[0]).powi(2) + (w_ema[1] - w_star[1]).powi(2);
        }
    }
    let rmse_raw = (raw_sq_tail / 250.0).sqrt();
    let rmse_ema = (ema_sq_tail / 250.0).sqrt();
    let ok = rmse_ema * 3.5 < rmse_raw;
    UseCaseResult::new(
        "P266",
        CAT22,
        "Polyak-Ruppert 지수이동평균(EMA) 가중치 평활화를 통한 고잡음 확률적 경사하강 진동 분산 대폭 억제",
        ok,
        format!("후반 250스텝 모수 RMSE: 원시 SGD={rmse_raw:.4} -> Polyak EMA={rmse_ema:.4} ({:.1}x 안정화)", rmse_raw / rmse_ema.max(1e-12)),
    )
}

fn p267_focal_loss_extreme_tornado_class_imbalance_focus() -> UseCaseResult {
    let focal_loss_and_grad = |z: f64, y: f64, gamma: f64| -> (f64, f64) {
        let p = 1.0 / (1.0 + (-z).exp());
        let pt = if y > 0.5 { p } else { 1.0 - p };
        let sign = if y > 0.5 { 1.0 } else { -1.0 };
        let mod_factor = (1.0 - pt).powf(gamma);
        let loss = -mod_factor * pt.max(1e-15).ln();
        let d_pt = -gamma * (1.0 - pt).powf(gamma - 1.0) * (-pt.ln()) - mod_factor / pt;
        let grad_z = d_pt * sign * p * (1.0 - p);
        (loss, grad_z)
    };
    let z_easy_neg = (0.02_f64 / 0.98).ln();
    let z_hard_pos = (0.10_f64 / 0.90).ln();

    let (_, g_ce_neg) = focal_loss_and_grad(z_easy_neg, 0.0, 0.0);
    let (_, g_ce_pos) = focal_loss_and_grad(z_hard_pos, 1.0, 0.0);
    let ce_pos_share = g_ce_pos.abs() / (1000.0 * g_ce_neg.abs() + g_ce_pos.abs());

    let (_, g_fl_neg) = focal_loss_and_grad(z_easy_neg, 0.0, 2.5);
    let (_, g_fl_pos) = focal_loss_and_grad(z_hard_pos, 1.0, 2.5);
    let fl_pos_share = g_fl_pos.abs() / (1000.0 * g_fl_neg.abs() + g_fl_pos.abs());

    let ok = ce_pos_share < 0.05 && fl_pos_share > 0.90;
    UseCaseResult::new(
        "P267",
        CAT22,
        "Lin Focal Loss (γ=2.5) 1000:1 극단적 클래스 불균형에서 희귀 토네이도 픽셀 그래디언트 집중도 역전 증명",
        ok,
        format!("희귀 양성 그래디언트 비중: 표준 CE={:.1}% (배경에 매몰) -> Focal={:.1}% (토네이도 집중)", ce_pos_share * 100.0, fl_pos_share * 100.0),
    )
}

fn p268_knowledge_distillation_temperature_kl_transfer() -> UseCaseResult {
    let softmax_t = |z: &[f64], temp: f64| -> Vec<f64> {
        let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = z.iter().map(|&v| ((v - m) / temp).exp()).collect();
        let s: f64 = exps.iter().sum();
        exps.into_iter().map(|e| e / s).collect()
    };
    let z_teacher = [5.0, 3.6, -4.0];
    let temp = 3.0_f64;
    let p_t = softmax_t(&z_teacher, temp);

    let mut z_student = [0.0, 0.0, 0.0];
    for _ in 0..250 {
        let p_s = softmax_t(&z_student, temp);
        for i in 0..3 {
            z_student[i] -= 0.65 * temp * (p_s[i] - p_t[i]);
        }
    }
    let p_s_final = softmax_t(&z_student, 1.0);
    let p_t_final = softmax_t(&z_teacher, 1.0);
    let kl_1: f64 = p_t_final
        .iter()
        .zip(p_s_final.iter())
        .map(|(&pt, &ps)| pt * (pt / ps.max(1e-15)).ln())
        .sum();
    let ok = kl_1 < 1e-6 && p_s_final[1] > 0.15 && p_s_final[2] < 1e-3;
    UseCaseResult::new(
        "P268",
        CAT22,
        "Hinton 온도 스케일(T=3.0) 지식증류(KD KL) 교사 기상모델의 비·진눈깨비 클래스 간 다크 놀리지 완벽 전이",
        ok,
        format!("증류 후 T=1 KL={kl_1:.2e}, 학생 확률=[비:{:.3}, 진눈깨비:{:.3}, 맑음:{:.2e}]", p_s_final[0], p_s_final[1], p_s_final[2]),
    )
}
