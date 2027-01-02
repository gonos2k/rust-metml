#![forbid(unsafe_code)]
//! Use Cases `P336`..=`P368` (Categories 27 & 28):
//! - Category 27 (`P336`..=`P352`): Causal Inference, Bandits, Exact GPR, Quantile/CQR, Anomaly Detection, Survival & Geostatistics
//! - Category 28 (`P353`..=`P368`): Mamba-2 SSD, Aux-Loss-Free MoE, Flow Matching/Consistency, FNO/PINN/MPNN, DPO, Lion/SAM, Twin-Q, TIES, AWQ, Matryoshka & Bonawitz SecAgg

use super::UseCaseResult;
use core::f64::consts::PI;
use metml_core::Philox4x32;
use metml_nn::frontier_v8::{
    aux_loss_free_moe_route_and_adapt, awq_salient_channel_quantize_int4,
    bonawitz_secure_aggregation_round, conditional_ot_flow_matching_1d,
    consistency_distill_one_step, dpo_preference_loss_and_grad, fno_spectral_conv_1d,
    lion_optimizer_step, mamba2_ssd_dual_forward, matryoshka_prefix_cosine_scores,
    mpnn_weather_mesh_step, pinn_1d_helmholtz_collocation, sam_perturbation_and_step,
    ties_merge_task_vectors, twin_q_clipped_double_backup, LionConfig, PinnHelmholtzConfig,
};
use metml_nn::probabilistic_causal::{
    conformalized_quantile_regression_cqr, fisher_lda_binary_fit, gaussian_process_rbf_predict,
    granger_causality_f_stat, huber_irls_linear_regression, isolation_forest_anomaly_scores,
    kaplan_meier_survival, kde_gaussian_1d, linucb_select_arm, linucb_sherman_morrison_update,
    local_outlier_factor_lof, logistic_regression_newton, ordinary_kriging_spherical_2d,
    pearl_backdoor_ate_discrete, quantile_pinball_linear_fit, ransac_line_fit_2d,
    thompson_bernoulli_bandit_simulate, ucb1_bandit_simulate, GprRbfConfig, SphericalVariogram,
};
use metml_tensor::qr_least_squares_f64;

const CAT27: &str = "27. 인과추론·밴딧·가우시안프로세스·분위수컨포멀·생존분석";
const CAT28: &str = "28. Mamba-2(SSD)·MoE무보조라우팅·플로우매칭·PINN·연합보안집계";

#[inline]
fn max_nan(it: impl IntoIterator<Item = f64>) -> f64 {
    it.into_iter().fold(f64::NEG_INFINITY, |acc, x| {
        if acc.is_nan() || x.is_nan() {
            f64::NAN
        } else {
            acc.max(x)
        }
    })
}

#[inline]
fn min_nan(it: impl IntoIterator<Item = f64>) -> f64 {
    it.into_iter().fold(f64::INFINITY, |acc, x| {
        if acc.is_nan() || x.is_nan() {
            f64::NAN
        } else {
            acc.min(x)
        }
    })
}

#[inline]
fn l2_norm(xs: &[f64]) -> f64 {
    let m = max_nan(xs.iter().map(|v| v.abs()));
    if !m.is_finite() || m == 0.0 {
        return m;
    }
    let ss: f64 = xs.iter().map(|&v| (v / m) * (v / m)).sum();
    m * ss.sqrt()
}

pub fn run_p336_to_p368() -> Vec<UseCaseResult> {
    vec![
        p336_exact_cholesky_gpr_spatial_temperature_interpolation(),
        p337_ucb1_bandit_adaptive_radar_elevation_scan(),
        p338_thompson_bernoulli_nwp_physics_parameterization(),
        p339_disjoint_linucb_sherman_morrison_contextual_warning(),
        p340_huber_irls_radiosonde_telemetry_spike_resistance(),
        p341_logistic_newton_raphson_thunderstorm_initiation(),
        p342_ransac_vertical_wind_shear_bird_clutter_rejection(),
        p343_pinball_quantile_asymmetric_wind_gust_envelopes(),
        p344_cqr_heteroscedastic_conformal_gust_intervals(),
        p345_fisher_lda_dual_pol_hydrometeor_hail_vs_rain(),
        p346_silverman_kde_bimodal_seasonal_temperature_pdf(),
        p347_isolation_forest_malfunctioning_aws_detection(),
        p348_breunig_lof_local_density_microburst_outlier(),
        p349_pearl_backdoor_ate_aerosol_rain_simpsons_paradox(),
        p350_granger_causality_enso_to_east_asian_summer_rainfall(),
        p351_kaplan_meier_right_censored_drought_persistence(),
        p352_ordinary_kriging_spherical_2d_watershed_precipitation(),
        p353_mamba2_ssd_recurrent_vs_semiseparable_duality(),
        p354_deepseek_aux_loss_free_moe_regime_load_balancing(),
        p355_conditional_ot_flow_matching_skewed_precipitation(),
        p356_consistency_distillation_one_step_ode_generator(),
        p357_fno_1d_spectral_conv_resolution_invariance(),
        p358_pinn_1d_helmholtz_radiative_diffusive_collocation(),
        p359_graphcast_mpnn_icosahedral_weather_mesh_propagation(),
        p360_rafailov_dpo_forecaster_bulletin_alignment_and_gradcheck(),
        p361_lion_sign_momentum_anisotropic_ill_conditioned_quadratic(),
        p362_foret_sam_flat_vs_sharp_basin_generalization(),
        p363_fujimoto_twin_q_clipped_double_overestimation_mitigation(),
        p364_yadav_ties_merging_regional_weather_lora_task_vectors(),
        p365_lin_awq_salient_channel_int4_vs_naive_rtn(),
        p366_matryoshka_nested_prefix_weather_analogue_retrieval(),
        p367_bonawitz_secure_aggregation_federated_observatories(),
        p368_hybrid_mamba2_moe_awq_dpo_weather_agent_block(),
    ]
}

// ============================================================================
// Category 27 (`P336`..=`P352`): Probabilistic, Bandit, Robust & Causal ML
// ============================================================================

fn p336_exact_cholesky_gpr_spatial_temperature_interpolation() -> UseCaseResult {
    let field_fn = |x: f64, y: f64| {
        4.2 * (-(x * x + y * y) / 4.5).exp()
            - 1.8 * (-((x - 0.8) * (x - 0.8) + (y + 0.8) * (y + 0.8)) / 4.5).exp()
    };
    let coords = [-1.6_f64, -0.8, 0.0, 0.8, 1.6];
    let mut x_train = Vec::with_capacity(25 * 2);
    let mut y_train = Vec::with_capacity(25);
    for &gx in &coords {
        for &gy in &coords {
            x_train.push(gx);
            x_train.push(gy);
            y_train.push(field_fn(gx, gy));
        }
    }
    // Test 0 & 1: observed stations; Test 2: interior valley; Test 3: far offshore data gap
    let test_pts = [(0.0, 0.0), (0.8, -0.8), (0.35, -0.25), (9.5, 9.5)];
    let mut x_test = Vec::with_capacity(4 * 2);
    for &(tx, ty) in &test_pts {
        x_test.push(tx);
        x_test.push(ty);
    }
    let cfg = GprRbfConfig {
        length_scale: 1.50,
        signal_var: 9.0,
        noise_var: 1e-8,
    };
    let out = gaussian_process_rbf_predict(25, 2, &x_train, &y_train, 4, &x_test, cfg).unwrap();

    let obs_err = max_nan([
        (out.mean[0] - field_fn(0.0, 0.0)).abs(),
        (out.mean[1] - field_fn(0.8, -0.8)).abs(),
    ]);
    let interp_err = (out.mean[2] - field_fn(0.35, -0.25)).abs();
    let obs_var_max = max_nan([out.variance[0], out.variance[1]]);
    let interp_var = out.variance[2];
    let gap_var = out.variance[3];
    let all_fin = out.mean.iter().all(|v| v.is_finite())
        && out.variance.iter().all(|v| v.is_finite())
        && out.log_marginal_likelihood.is_finite()
        && obs_err.is_finite()
        && interp_err.is_finite()
        && obs_var_max.is_finite();

    let ok = all_fin
        && obs_err < 1e-5
        && interp_err < 1e-3
        && obs_var_max < 1e-6
        && interp_var > 10.0 * obs_var_max
        && interp_var < 0.05
        && gap_var > 8.8;

    UseCaseResult::new(
        "P336",
        CAT27,
        "Exact Cholesky GPR (RBF 커널) 2D 기온 공간 내삽 — 관측소 사후분산 붕괴·공백역 분산 팽창 및 주변우도 검증",
        ok,
        format!(
            "내삽오차={interp_err:.4}K, 관측분산={obs_var_max:.2e} << 내삽분산={interp_var:.4} << 공백역분산={gap_var:.2}, logML={:.2}",
            out.log_marginal_likelihood
        ),
    )
}

fn p337_ucb1_bandit_adaptive_radar_elevation_scan() -> UseCaseResult {
    // 5 radar elevation scan strategies [0.5°, 1.2°, 2.4°, 4.0°, 6.5°]
    let true_means = [0.35, 0.55, 0.96, 0.48, 0.25];
    let horizon = 2500usize;
    let out = ucb1_bandit_simulate(&true_means, horizon, 0.65, 337).unwrap();
    let avg_regret = out.cumulative_regret / (horizon as f64);
    let total_pulls: usize = out.pull_counts.iter().sum();

    let ok = out.best_arm_share.is_finite()
        && out.cumulative_regret.is_finite()
        && avg_regret.is_finite()
        && total_pulls == horizon
        && out.best_arm_share > 0.80
        && avg_regret < 0.08;

    UseCaseResult::new(
        "P337",
        CAT27,
        "UCB1 다중슬롯 밴딧 기상레이더 최적 고도각 스캔 적응 선택 — 준선형 후회(Regret/T < 0.08) 및 최적암 집중",
        ok,
        format!(
            "최적고도각 선택비율={:.1}%, 누적후회={:.2}, 평균후회(R/T)={avg_regret:.4}",
            out.best_arm_share * 100.0,
            out.cumulative_regret
        ),
    )
}

fn p338_thompson_bernoulli_nwp_physics_parameterization() -> UseCaseResult {
    // 4 NWP cumulus-microphysics parameterization schemes (CSI > 0.5 hit probability)
    let true_probs = [0.28, 0.42, 0.88, 0.20];
    let horizon = 2000usize;
    let out = thompson_bernoulli_bandit_simulate(&true_probs, horizon, 338).unwrap();
    let avg_regret = out.cumulative_regret / (horizon as f64);
    let total_pulls: usize = out.pull_counts.iter().sum();

    let ok = out.best_arm_share.is_finite()
        && out.cumulative_regret.is_finite()
        && avg_regret.is_finite()
        && total_pulls == horizon
        && out.best_arm_share > 0.80
        && avg_regret < 0.06;

    UseCaseResult::new(
        "P338",
        CAT27,
        "Marsaglia-Tsang Beta-Bernoulli Thompson Sampling 수치예보 물리 모수화 스킴 베이지안 수렴(>80% 최적 선택)",
        ok,
        format!(
            "최적 물리모수화 선택비율={:.1}%, 평균후회(R/T)={avg_regret:.4}, 호출분포={:?}",
            out.best_arm_share * 100.0,
            out.pull_counts
        ),
    )
}

fn p339_disjoint_linucb_sherman_morrison_contextual_warning() -> UseCaseResult {
    let d = 3usize;
    let n_arms = 3usize;
    // Arm 0: Coastal storm-surge alert; Arm 1: Mountain flash-flood alert; Arm 2: Dry-inland wind advisory
    let theta_star = [
        [0.25, 1.45, -0.55],
        [0.25, -0.55, 1.45],
        [0.95, -0.95, -0.95],
    ];
    let eye3 = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let mut a_inv_per_arm = vec![eye3.clone(); n_arms];
    let mut a_exact_per_arm = vec![eye3; n_arms];
    let mut b_per_arm = vec![vec![0.0_f64; d]; n_arms];

    let mut rng = Philox4x32::new(339, 1);
    let total_rounds = 180usize;
    let warmup = 30usize;
    let mut post_warmup_correct = 0usize;

    for t in 0..total_rounds {
        let z = rng.next_normal_f32x4();
        let (base_coast, base_mtn) = match t % 3 {
            0 => (1.25, -0.75),  // Coastal moisture surge regime
            1 => (-0.75, 1.25),  // Mountain upslope regime
            _ => (-0.85, -0.85), // Dry continental inland regime
        };
        let x_t = [
            1.0,
            base_coast + 0.15 * (z[0] as f64),
            base_mtn + 0.15 * (z[1] as f64),
        ];

        let mut opt_arm = 0usize;
        let mut opt_val = f64::NEG_INFINITY;
        for (a, th) in theta_star.iter().enumerate() {
            let mu = th[0] * x_t[0] + th[1] * x_t[1] + th[2] * x_t[2];
            if mu > opt_val {
                opt_val = mu;
                opt_arm = a;
            }
        }

        let mut arm_contexts = Vec::with_capacity(n_arms * d);
        for _ in 0..n_arms {
            arm_contexts.extend_from_slice(&x_t);
        }
        let (chosen, ucb_scores) =
            linucb_select_arm(d, &a_inv_per_arm, &b_per_arm, &arm_contexts, 0.45).unwrap();
        assert!(ucb_scores.iter().all(|s| s.is_finite()));

        if t >= warmup && chosen == opt_arm {
            post_warmup_correct += 1;
        }
        let th_c = &theta_star[chosen];
        let mean_r = th_c[0] * x_t[0] + th_c[1] * x_t[1] + th_c[2] * x_t[2];
        let reward = mean_r + 0.08 * (z[2] as f64);

        linucb_sherman_morrison_update(
            d,
            &mut a_inv_per_arm[chosen],
            &mut b_per_arm[chosen],
            &x_t,
            reward,
        )
        .unwrap();
        for r in 0..d {
            for c in 0..d {
                a_exact_per_arm[chosen][r * d + c] += x_t[r] * x_t[c];
            }
        }
    }

    let post_acc = (post_warmup_correct as f64) / ((total_rounds - warmup) as f64);
    let mut inv_errs = Vec::with_capacity(n_arms * d * d);
    for a in 0..n_arms {
        for r in 0..d {
            for c in 0..d {
                let mut prod = 0.0_f64;
                for k in 0..d {
                    prod += a_exact_per_arm[a][r * d + k] * a_inv_per_arm[a][k * d + c];
                }
                let target = if r == c { 1.0 } else { 0.0 };
                inv_errs.push((prod - target).abs());
            }
        }
    }
    let max_inv_err = max_nan(inv_errs);

    let ok = post_acc.is_finite()
        && max_inv_err.is_finite()
        && post_acc > 0.85
        && max_inv_err < 1e-11;

    UseCaseResult::new(
        "P339",
        CAT27,
        "Disjoint LinUCB 컨텍스트 밴딧 & Sherman-Morrison 역행렬 갱신 연안·산악 레짐별 악기상 특보 라우팅",
        ok,
        format!(
            "웜업 후 최적특보 정확도={:.1}%, Sherman-Morrison 역행렬 최대오차={max_inv_err:.2e}",
            post_acc * 100.0
        ),
    )
}

fn p340_huber_irls_radiosonde_telemetry_spike_resistance() -> UseCaseResult {
    // Standard atmospheric temperature lapse profile T(z) = 288.15 - 6.50 * z [K] with +50 K telemetry spikes
    let n = 40usize;
    let true_intercept = 288.15_f64;
    let true_slope = -6.50_f64;
    let mut rng = Philox4x32::new(340, 2);
    let mut x = Vec::with_capacity(n * 2);
    let mut y = Vec::with_capacity(n);

    for i in 0..n {
        let z_km = (i as f64) * (10.0 / ((n - 1) as f64));
        let noise = 0.04 * (rng.next_normal_f32x4()[0] as f64);
        let mut temp_k = true_intercept + true_slope * z_km + noise;
        if matches!(i, 31 | 34 | 36 | 38 | 39) {
            temp_k += 50.0; // +50 K upper-troposphere telemetry spike corruption
        }
        x.push(1.0);
        x.push(z_km);
        y.push(temp_k);
    }

    let ols_beta = qr_least_squares_f64(n, 2, &x, &y).unwrap();
    let huber_beta = huber_irls_linear_regression(n, 2, &x, &y, 0.5, 80).unwrap();

    let ols_slope_err = (ols_beta[1] - true_slope).abs();
    let huber_slope_err = (huber_beta[1] - true_slope).abs();
    let huber_int_err = (huber_beta[0] - true_intercept).abs();

    let ok = ols_slope_err.is_finite()
        && huber_slope_err.is_finite()
        && huber_int_err.is_finite()
        && huber_slope_err < 0.08
        && huber_int_err < 0.25
        && ols_slope_err > 1.0;

    UseCaseResult::new(
        "P340",
        CAT27,
        "Huber IRLS 강건 M-추정 회귀 — +50K 라디오존데 텔레메트리 스파이크 오염 하 표준 기온감률(-6.50 K/km) 복원",
        ok,
        format!(
            "Huber 기울기={:.4}(오차={huber_slope_err:.4} < 0.08) vs OLS 편향기울기={:.4}(오차={ols_slope_err:.2})",
            huber_beta[1], ols_beta[1]
        ),
    )
}

fn p341_logistic_newton_raphson_thunderstorm_initiation() -> UseCaseResult {
    // Features: [1.0, scaled_CAPE, scaled_CIN_inhibition]
    let mut rng = Philox4x32::new(341, 1);
    let n_train = 48usize;
    let mut x_tr = Vec::with_capacity(n_train * 3);
    let mut y_tr = Vec::with_capacity(n_train);

    for i in 0..n_train {
        let z = rng.next_normal_f32x4();
        let is_storm = i >= n_train / 2;
        let (cape_s, cin_s, label) = if is_storm {
            (1.25 + 0.35 * (z[0] as f64), -1.15 + 0.35 * (z[1] as f64), 1.0)
        } else {
            (-1.25 + 0.35 * (z[0] as f64), 1.15 + 0.35 * (z[1] as f64), 0.0)
        };
        x_tr.extend_from_slice(&[1.0, cape_s, cin_s]);
        y_tr.push(label);
    }

    let (w, mean_nll) = logistic_regression_newton(n_train, 3, &x_tr, &y_tr, 0.05, 50).unwrap();

    // Held-out 16 validation soundings (8 suppressed, 8 deep moist convection)
    let val_cases: [([f64; 3], f64); 16] = [
        ([1.0, -1.5, 1.3], 0.0),
        ([1.0, -0.9, 0.8], 0.0),
        ([1.0, -1.2, 1.6], 0.0),
        ([1.0, -0.7, 0.9], 0.0),
        ([1.0, -1.8, 0.7], 0.0),
        ([1.0, -1.0, 1.1], 0.0),
        ([1.0, -0.6, 0.7], 0.0),
        ([1.0, -1.4, 1.0], 0.0),
        ([1.0, 1.5, -1.2], 1.0),
        ([1.0, 0.9, -0.8], 1.0),
        ([1.0, 1.3, -1.5], 1.0),
        ([1.0, 0.8, -0.7], 1.0),
        ([1.0, 1.7, -0.9], 1.0),
        ([1.0, 1.1, -1.1], 1.0),
        ([1.0, 0.7, -0.8], 1.0),
        ([1.0, 1.4, -1.3], 1.0),
    ];
    let mut val_correct = 0usize;
    let mut probs_finite = true;
    for (feat, y_true) in &val_cases {
        let logit = w[0] * feat[0] + w[1] * feat[1] + w[2] * feat[2];
        let p = 1.0 / (1.0 + (-logit).exp());
        if !p.is_finite() {
            probs_finite = false;
        }
        let pred = if p >= 0.5 { 1.0_f64 } else { 0.0_f64 };
        if (pred - *y_true).abs() < 1e-12 {
            val_correct += 1;
        }
    }
    let val_acc = (val_correct as f64) / (val_cases.len() as f64);

    let ok = w.iter().all(|v| v.is_finite())
        && mean_nll.is_finite()
        && probs_finite
        && mean_nll < 0.25
        && val_correct == val_cases.len()
        && w[1] > 0.5
        && w[2] < -0.5;

    UseCaseResult::new(
        "P341",
        CAT27,
        "L2 정규화 Newton-Raphson 헤시안 로지스틱 회귀 CAPE·CIN 기반 대류성 뇌우 발생 판별(검증 100% 분리)",
        ok,
        format!(
            "최종 NLL={mean_nll:.4} (<0.25), 검증분리도={:.0}%, 가중치=[{:.2}, {:.2}, {:.2}]",
            val_acc * 100.0,
            w[0],
            w[1],
            w[2]
        ),
    )
}

fn p342_ransac_vertical_wind_shear_bird_clutter_rejection() -> UseCaseResult {
    // 40 VAD Doppler altitude gates: 26 clean wind-shear inliers + 14 (35%) bird-migration clutter outliers
    let n = 40usize;
    let true_slope = 3.20_f64; // m/s per km
    let true_intercept = 4.00_f64;
    let outlier_gates = [1usize, 3, 6, 8, 11, 14, 17, 19, 22, 25, 28, 31, 35, 38]; // 14 / 40 = 35%
    let mut zs = Vec::with_capacity(n);
    let mut us = Vec::with_capacity(n);

    for i in 0..n {
        let z_km = 0.2 + (i as f64) * 0.2;
        let is_bird = outlier_gates.contains(&i);
        let u_ms = if is_bird {
            if i % 2 == 0 {
                true_intercept + true_slope * z_km - 18.5
            } else {
                true_intercept + true_slope * z_km + 21.0
            }
        } else {
            let deterministic_jitter = 0.04 * ((i as f64) * 1.3).sin();
            true_intercept + true_slope * z_km + deterministic_jitter
        };
        zs.push(z_km);
        us.push(u_ms);
    }

    let (slope, intercept, inlier_mask) = ransac_line_fit_2d(&zs, &us, 0.30, 300, 342).unwrap();
    let slope_err = (slope - true_slope).abs();
    let int_err = (intercept - true_intercept).abs();
    let all_outliers_rejected = outlier_gates.iter().all(|&idx| !inlier_mask[idx]);
    let inlier_count = inlier_mask.iter().filter(|&&m| m).count();

    let ok = slope.is_finite()
        && intercept.is_finite()
        && slope_err.is_finite()
        && int_err.is_finite()
        && slope_err < 0.05
        && int_err < 0.08
        && all_outliers_rejected
        && inlier_count == 26;

    UseCaseResult::new(
        "P342",
        CAT27,
        "RANSAC 강건 2D 직선 피팅 — 35% 철새 이동 레이더 클러터 이상치 완벽 배제 및 연직 윈드시어 복원",
        ok,
        format!(
            "복원 시어={slope:.4} (오차={slope_err:.4} < 0.05), 정상게이트={inlier_count}/26, 클러터배제=14/14"
        ),
    )
}

fn p343_pinball_quantile_asymmetric_wind_gust_envelopes() -> UseCaseResult {
    // Right-skewed asymmetric wind-gust distribution around 10m sustained wind u10 in [2, 18] m/s
    let n = 160usize;
    let mut rng = Philox4x32::new(343, 1);
    let mut u10 = Vec::with_capacity(n);
    let mut gusts = Vec::with_capacity(n);

    for i in 0..n {
        let x = 2.0 + 16.0 * (i as f64) / ((n - 1) as f64);
        let u_open = rng.next_uniform_f32x4()[0] as f64;
        // Exponential(1) - 1 right-skewed turbulence shock scaled by (0.6 + 0.14 * x)
        let skew_shock = -u_open.ln() - 1.0;
        let g = 1.50 + 1.35 * x + (0.60 + 0.14 * x) * skew_shock;
        u10.push(x);
        gusts.push(g);
    }

    let (a10, b10) = quantile_pinball_linear_fit(&u10, &gusts, 0.10, 0.25, 900).unwrap();
    let (a90, b90) = quantile_pinball_linear_fit(&u10, &gusts, 0.90, 0.25, 900).unwrap();

    let mut bracketed = 0usize;
    let mut gaps = Vec::with_capacity(n);
    for (&x, &y) in u10.iter().zip(gusts.iter()) {
        let q10 = a10 * x + b10;
        let q90 = a90 * x + b90;
        gaps.push(q90 - q10);
        if y >= q10 && y <= q90 {
            bracketed += 1;
        }
    }
    let min_gap = min_nan(gaps);
    let bracket_rate = (bracketed as f64) / (n as f64);

    let ok = a10.is_finite()
        && b10.is_finite()
        && a90.is_finite()
        && b90.is_finite()
        && min_gap.is_finite()
        && bracket_rate.is_finite()
        && min_gap > 0.5
        && a90 > a10
        && bracket_rate > 0.75;

    UseCaseResult::new(
        "P343",
        CAT27,
        "Pinball 비대칭 분위수 선형회귀(τ=0.10, 0.90) — 우편향 돌풍(Wind Gust) 상·하한 포락선 추정(>75% 포괄)",
        ok,
        format!(
            "포괄비율={:.1}%, q90 기울기={a90:.3} > q10 기울기={a10:.3}, 최소폭(q90-q10)={min_gap:.2}m/s",
            bracket_rate * 100.0
        ),
    )
}

fn p344_cqr_heteroscedastic_conformal_gust_intervals() -> UseCaseResult {
    // Heteroscedastic turbulence regime x in [0, 10]: y = 2.0*x + (0.35 + 0.55*x) * N(0, 1)
    let mut rng = Philox4x32::new(344, 1);
    let sample_pair = |r: &mut Philox4x32| -> (f64, f64) {
        let u = r.next_uniform_f32x4()[0] as f64;
        let z = r.next_normal_f32x4()[0] as f64;
        let x = 10.0 * u;
        let y = 2.0 * x + (0.35 + 0.55 * x) * z;
        (x, y)
    };

    let n_train = 240usize;
    let mut x_tr = Vec::with_capacity(n_train);
    let mut y_tr = Vec::with_capacity(n_train);
    for _ in 0..n_train {
        let (x, y) = sample_pair(&mut rng);
        x_tr.push(x);
        y_tr.push(y);
    }
    let (a_lo, b_lo) = quantile_pinball_linear_fit(&x_tr, &y_tr, 0.05, 0.25, 900).unwrap();
    let (a_hi, b_hi) = quantile_pinball_linear_fit(&x_tr, &y_tr, 0.95, 0.25, 900).unwrap();

    let n_cal = 249usize;
    let mut cal_lo = Vec::with_capacity(n_cal);
    let mut cal_hi = Vec::with_capacity(n_cal);
    let mut cal_y = Vec::with_capacity(n_cal);
    for _ in 0..n_cal {
        let (x, y) = sample_pair(&mut rng);
        cal_lo.push(a_lo * x + b_lo);
        cal_hi.push(a_hi * x + b_hi);
        cal_y.push(y);
    }

    let n_test = 360usize;
    let mut test_x = Vec::with_capacity(n_test);
    let mut test_lo = Vec::with_capacity(n_test);
    let mut test_hi = Vec::with_capacity(n_test);
    let mut test_y = Vec::with_capacity(n_test);
    for _ in 0..n_test {
        let (x, y) = sample_pair(&mut rng);
        test_x.push(x);
        test_lo.push(a_lo * x + b_lo);
        test_hi.push(a_hi * x + b_hi);
        test_y.push(y);
    }

    let (q_hat, intervals) =
        conformalized_quantile_regression_cqr(&cal_lo, &cal_hi, &cal_y, &test_lo, &test_hi, 0.08)
            .unwrap();

    let mut covered = 0usize;
    let mut calm_w_sum = 0.0_f64;
    let mut calm_cnt = 0usize;
    let mut turb_w_sum = 0.0_f64;
    let mut turb_cnt = 0usize;
    for ((&(lo, hi), &y), &x) in intervals.iter().zip(test_y.iter()).zip(test_x.iter()) {
        if y >= lo && y <= hi {
            covered += 1;
        }
        let w = hi - lo;
        if x < 2.5 {
            calm_w_sum += w;
            calm_cnt += 1;
        } else if x > 7.5 {
            turb_w_sum += w;
            turb_cnt += 1;
        }
    }
    let coverage = (covered as f64) / (n_test as f64);
    let width_calm = calm_w_sum / (calm_cnt.max(1) as f64);
    let width_turb = turb_w_sum / (turb_cnt.max(1) as f64);

    let ok = q_hat.is_finite()
        && coverage.is_finite()
        && width_calm.is_finite()
        && width_turb.is_finite()
        && calm_cnt >= 20
        && turb_cnt >= 20
        && coverage >= 0.90
        && width_turb > 2.2 * width_calm;

    UseCaseResult::new(
        "P344",
        CAT27,
        "Romano-Patterson-Candès 컨포멀 분위수 회귀(CQR) — 이분산 난류 돌풍 ≥90% 유효 커버리지 및 적응형 구간폭",
        ok,
        format!(
            "테스트 커버리지={:.1}% (≥90%), 고난류 구간폭={width_turb:.2} > 정온 구간폭={width_calm:.2}, q_hat={q_hat:.3}",
            coverage * 100.0
        ),
    )
}

fn p345_fisher_lda_dual_pol_hydrometeor_hail_vs_rain() -> UseCaseResult {
    // Dual-pol radar features (Z_H [dBZ], Z_DR [dB]): Heavy Rain (oblate, Z_DR ~ +2.4) vs Hail (tumbling, Z_DR ~ +0.1, high Z_H)
    let mut rng = Philox4x32::new(345, 1);
    let n_per_class = 30usize;
    let mut rain_x0 = Vec::with_capacity(n_per_class * 2);
    let mut hail_x1 = Vec::with_capacity(n_per_class * 2);

    for _ in 0..n_per_class {
        let z = rng.next_normal_f32x4();
        rain_x0.push(43.5 + 2.2 * (z[0] as f64));
        rain_x0.push(2.45 + 0.30 * (z[1] as f64));
        hail_x1.push(58.0 + 2.2 * (z[2] as f64));
        hail_x1.push(0.10 + 0.25 * (z[3] as f64));
    }

    let (w, threshold) =
        fisher_lda_binary_fit(n_per_class, &rain_x0, n_per_class, &hail_x1, 2, 1e-4).unwrap();

    let rain_max_proj = max_nan(
        (0..n_per_class).map(|i| w[0] * rain_x0[i * 2] + w[1] * rain_x0[i * 2 + 1]),
    );
    let hail_min_proj = min_nan(
        (0..n_per_class).map(|i| w[0] * hail_x1[i * 2] + w[1] * hail_x1[i * 2 + 1]),
    );
    let unit_norm_err = (l2_norm(&w) - 1.0).abs();

    let ok = w.iter().all(|v| v.is_finite())
        && threshold.is_finite()
        && rain_max_proj.is_finite()
        && hail_min_proj.is_finite()
        && unit_norm_err < 1e-12
        && rain_max_proj < threshold
        && hail_min_proj > threshold
        && w[0] > 0.0
        && w[1] < 0.0;

    UseCaseResult::new(
        "P345",
        CAT27,
        "Fisher LDA 선형판별분석 이중편파 기상레이더(Z_H, Z_DR) 우박(Hail) 대 강우(Rain) 수상체 100% 분리",
        ok,
        format!(
            "분리율=100% (강우최대={rain_max_proj:.2} < 임계={threshold:.2} < 우박최소={hail_min_proj:.2}), w=[{:.3}, {:.3}]",
            w[0], w[1]
        ),
    )
}

fn p346_silverman_kde_bimodal_seasonal_temperature_pdf() -> UseCaseResult {
    // Bimodal winter (-3.5 °C) and summer (+25.5 °C) daily mean temperature distribution
    let mut rng = Philox4x32::new(346, 1);
    let mut samples = Vec::with_capacity(160);
    for _ in 0..80 {
        let z = rng.next_normal_f32x4();
        samples.push(-3.5 + 1.8 * (z[0] as f64));
        samples.push(25.5 + 1.8 * (z[1] as f64));
    }

    let m = 601usize;
    let x_min = -22.0_f64;
    let x_max = 44.0_f64;
    let dx = (x_max - x_min) / ((m - 1) as f64);
    let grid: Vec<f64> = (0..m).map(|i| x_min + (i as f64) * dx).collect();

    let (bw, density) = kde_gaussian_1d(&samples, &grid, None).unwrap();
    let integral: f64 = density
        .windows(2)
        .map(|w| 0.5 * (w[0] + w[1]) * dx)
        .sum();

    let mut winter_peak = (0.0_f64, f64::NEG_INFINITY);
    let mut summer_peak = (0.0_f64, f64::NEG_INFINITY);
    let mut valley_dens = f64::INFINITY;
    for (&gx, &df) in grid.iter().zip(density.iter()) {
        if gx < 8.0 && df > winter_peak.1 {
            winter_peak = (gx, df);
        }
        if gx > 14.0 && df > summer_peak.1 {
            summer_peak = (gx, df);
        }
        if (gx - 11.0).abs() < 1.0 && df < valley_dens {
            valley_dens = df;
        }
    }

    let ok = bw.is_finite()
        && integral.is_finite()
        && winter_peak.1.is_finite()
        && summer_peak.1.is_finite()
        && valley_dens.is_finite()
        && (integral - 1.0).abs() < 0.03
        && (winter_peak.0 - (-3.5)).abs() < 1.5
        && (summer_peak.0 - 25.5).abs() < 1.5
        && winter_peak.1 > 3.0 * valley_dens
        && summer_peak.1 > 3.0 * valley_dens;

    UseCaseResult::new(
        "P346",
        CAT27,
        "Silverman 자동 대역폭 1D 가우시안 KDE 동계·하계 양봉 기온 확률밀도 첨두 분해 및 사다리꼴 적분(=1.0) 검증",
        ok,
        format!(
            "Silverman h={bw:.3}, 동계피크={:.1}°C/하계피크={:.1}°C, 확률밀도적분={integral:.5}",
            winter_peak.0, summer_peak.0
        ),
    )
}

fn p347_isolation_forest_malfunctioning_aws_detection() -> UseCaseResult {
    // 24 healthy synoptic AWS stations (T, P, RH) + 2 malfunctioning AWS stations
    let mut rng = Philox4x32::new(347, 1);
    let mut data = Vec::with_capacity(26 * 3);
    for _ in 0..24 {
        let z = rng.next_normal_f32x4();
        data.push(18.0 + 0.9 * (z[0] as f64));
        data.push(1013.2 + 1.4 * (z[1] as f64));
        data.push(62.0 + 3.0 * (z[2] as f64));
    }
    // 2 broken sensors (stuck cryo thermistor + barometer drop; solar-shield failure + pressure spike)
    data.extend_from_slice(&[-38.0, 945.0, 4.0, 59.0, 1072.0, 100.0]);

    let scores = isolation_forest_anomaly_scores(26, 3, &data, 160, 8, 347).unwrap();
    let healthy_mean: f64 = scores[..24].iter().sum::<f64>() / 24.0;
    let healthy_max = max_nan(scores[..24].iter().copied());
    let fault_0 = scores[24];
    let fault_1 = scores[25];

    let ok = scores.iter().all(|s| s.is_finite())
        && healthy_mean.is_finite()
        && healthy_max.is_finite()
        && fault_0 > 0.65
        && fault_1 > 0.65
        && healthy_mean < 0.52
        && fault_0 > healthy_max
        && fault_1 > healthy_max;

    UseCaseResult::new(
        "P347",
        CAT27,
        "Isolation Forest 무감독 경로깊이 이상탐지 — 24개 정상 종관 AWS 중 2개 고장 센서(점수 > 0.65) 고립",
        ok,
        format!(
            "고장AWS 점수=[{fault_0:.3}, {fault_1:.3}] (>0.65), 정상24개 평균={healthy_mean:.3} (<0.52, 최대={healthy_max:.3})"
        ),
    )
}

fn p348_breunig_lof_local_density_microburst_outlier() -> UseCaseResult {
    // 25 dense boundary-layer points around (0, 0) + 10 sparse convective points around (10, 10) + 1 local microburst at (1.45, 1.35)
    let mut data = Vec::with_capacity(36 * 2);
    for r in 0..5 {
        for c in 0..5 {
            let x = -0.32 + (r as f64) * 0.16;
            let y = -0.32 + (c as f64) * 0.16;
            data.push(x);
            data.push(y);
        }
    }
    for k in 0..10 {
        let ang = 2.0 * PI * (k as f64) / 10.0;
        data.push(10.0 + 2.2 * ang.cos());
        data.push(10.0 + 2.2 * ang.sin());
    }
    // Index 35: local density microburst outlier adjacent to dense fair-weather cluster
    data.extend_from_slice(&[1.45, 1.35]);

    let lof = local_outlier_factor_lof(36, 2, &data, 6).unwrap();
    let mut dense_lofs: Vec<f64> = lof[..25].to_vec();
    dense_lofs.sort_by(|a, b| a.total_cmp(b));
    let median_dense_lof = dense_lofs[12];
    let microburst_lof = lof[35];

    let ok = lof.iter().all(|v| v.is_finite())
        && median_dense_lof.is_finite()
        && microburst_lof.is_finite()
        && microburst_lof > 2.5
        && median_dense_lof < 1.25;

    UseCaseResult::new(
        "P348",
        CAT27,
        "Breunig 국소 이상치 인자(LOF) — 고밀도 정온 클러스터 인접 국소 밀도 마이크로버스트 이상치(LOF > 2.5) 검출",
        ok,
        format!(
            "마이크로버스트 LOF={microburst_lof:.2} (>2.5) vs 고밀도 클러스터 중앙값 LOF={median_dense_lof:.3} (<1.25)"
        ),
    )
}

fn p349_pearl_backdoor_ate_aerosol_rain_simpsons_paradox() -> UseCaseResult {
    // Z=0: Dry continental airmass (90 high-aerosol T=1 -> Y~2.2 mm/h, 10 clean T=0 -> Y~1.0 mm/h; true effect +1.2)
    // Z=1: Moist maritime monsoon (10 high-aerosol T=1 -> Y~9.2 mm/h, 90 clean T=0 -> Y~8.0 mm/h; true effect +1.2)
    let mut z_stratum = Vec::with_capacity(200);
    let mut treatment_t = Vec::with_capacity(200);
    let mut outcome_y = Vec::with_capacity(200);

    for i in 0..90 {
        let jitter = 0.05 * ((i as f64) * 0.7).sin();
        z_stratum.push(0);
        treatment_t.push(1);
        outcome_y.push(2.2 + jitter);
    }
    for i in 0..10 {
        let jitter = 0.05 * ((i as f64) * 0.7).sin();
        z_stratum.push(0);
        treatment_t.push(0);
        outcome_y.push(1.0 + jitter);
    }
    for i in 0..10 {
        let jitter = 0.05 * ((i as f64) * 0.7).sin();
        z_stratum.push(1);
        treatment_t.push(1);
        outcome_y.push(9.2 + jitter);
    }
    for i in 0..90 {
        let jitter = 0.05 * ((i as f64) * 0.7).sin();
        z_stratum.push(1);
        treatment_t.push(0);
        outcome_y.push(8.0 + jitter);
    }

    let (ate_backdoor, naive_diff) =
        pearl_backdoor_ate_discrete(&z_stratum, &treatment_t, &outcome_y, 2).unwrap();

    let ok = ate_backdoor.is_finite()
        && naive_diff.is_finite()
        && naive_diff < -0.3
        && ate_backdoor > 0.8;

    UseCaseResult::new(
        "P349",
        CAT27,
        "Pearl 백도어 보정 인과추론(ATE) — 종관 수증기 교란에 의한 에어로졸-강수 Simpson 역설 해소(음의 상관 -> 양의 인과)",
        ok,
        format!(
            "단순차이(교란편향)={naive_diff:+.3}mm/h (<-0.3) -> 백도어 인과 ATE={ate_backdoor:+.3}mm/h (>+0.8)"
        ),
    )
}

fn p350_granger_causality_enso_to_east_asian_summer_rainfall() -> UseCaseResult {
    // Directional lagged coupling: ENSO SST anomaly X -> East Asian summer rainfall anomaly Y (lag p = 2)
    let t_len = 180usize;
    let mut rng = Philox4x32::new(350, 1);
    let mut enso_x = vec![0.0_f64; t_len];
    let mut rain_y = vec![0.0_f64; t_len];

    for t in 2..t_len {
        let z = rng.next_normal_f32x4();
        enso_x[t] = 0.62 * enso_x[t - 1] - 0.12 * enso_x[t - 2] + 0.55 * (z[0] as f64);
        rain_y[t] = 0.35 * rain_y[t - 1]
            + 0.65 * enso_x[t - 1]
            + 0.35 * enso_x[t - 2]
            + 0.50 * (z[1] as f64);
    }

    let (rss_r_xy, rss_u_xy, f_x_to_y) = granger_causality_f_stat(&enso_x, &rain_y, 2).unwrap();
    let (_rss_r_yx, _rss_u_yx, f_y_to_x) = granger_causality_f_stat(&rain_y, &enso_x, 2).unwrap();

    let ok = rss_r_xy.is_finite()
        && rss_u_xy.is_finite()
        && f_x_to_y.is_finite()
        && f_y_to_x.is_finite()
        && rss_u_xy < rss_r_xy
        && f_x_to_y > 15.0
        && f_y_to_x < 2.5;

    UseCaseResult::new(
        "P350",
        CAT27,
        "Granger 인과성 VARX F-검정 — ENSO 해수면온도 -> 동아시아 여름 강수 단방향 지연 인과성 검출",
        ok,
        format!(
            "F(ENSO->강수)={f_x_to_y:.2} (>15.0) >> 역방향 F(강수->ENSO)={f_y_to_x:.3} (<2.5)"
        ),
    )
}

fn p351_kaplan_meier_right_censored_drought_persistence() -> UseCaseResult {
    // 10 watershed drought durations (weeks) with 4 right-censored ongoing drought events
    let times = [2.0, 2.0, 3.0, 5.0, 6.0, 8.0, 8.0, 10.0, 12.0, 15.0];
    let events = [true, true, false, true, false, true, true, false, true, false];

    let curve = kaplan_meier_survival(&times, &events).unwrap();
    let expected = [
        (2.0, 4.0 / 5.0),
        (5.0, 24.0 / 35.0),
        (8.0, 72.0 / 175.0),
        (12.0, 36.0 / 175.0),
    ];

    let len_ok = curve.len() == expected.len();
    let monotone_bounded = curve.iter().all(|&(t, s)| t.is_finite() && s.is_finite() && (0.0..=1.0).contains(&s))
        && curve.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 >= w[1].1);
    let checkpoint_err = if len_ok {
        max_nan(
            curve
                .iter()
                .zip(expected.iter())
                .map(|(&(t, s), &(et, es))| (t - et).abs().max((s - es).abs())),
        )
    } else {
        f64::INFINITY
    };

    let ok = len_ok && monotone_bounded && checkpoint_err.is_finite() && checkpoint_err < 1e-12;

    UseCaseResult::new(
        "P351",
        CAT27,
        "Kaplan-Meier 비모수 생존함수 추정 — 우측 중도절단(진행 중 가뭄) 포함 유역 가뭄 지속확률 곡선 검증",
        ok,
        format!(
            "체크포인트={}/4, 해석해 최대오차={checkpoint_err:.2e}, S(2주)={:.3}->S(12주)={:.3}",
            curve.len(),
            curve[0].1,
            curve[curve.len() - 1].1
        ),
    )
}

fn p352_ordinary_kriging_spherical_2d_watershed_precipitation() -> UseCaseResult {
    let sites = [
        (0.0, 0.0),
        (20.0, 0.0),
        (0.0, 20.0),
        (20.0, 20.0),
        (10.0, 12.0),
    ];
    let values = [32.0, 48.0, 44.0, 64.0, 51.5];
    let vario = SphericalVariogram {
        nugget: 0.0,
        sill: 25.0,
        range: 30.0,
    };

    let mut gauge_errs = Vec::with_capacity(sites.len());
    let mut gauge_vars = Vec::with_capacity(sites.len());
    for (&site, &val) in sites.iter().zip(values.iter()) {
        let (pred, var) = ordinary_kriging_spherical_2d(&sites, &values, vario, site).unwrap();
        gauge_errs.push((pred - val).abs());
        gauge_vars.push(var);
    }
    let max_gauge_err = max_nan(gauge_errs);
    let max_gauge_var = max_nan(gauge_vars);

    let (pred_near, var_near) =
        ordinary_kriging_spherical_2d(&sites, &values, vario, (10.0, 8.0)).unwrap();
    let (pred_far, var_far) =
        ordinary_kriging_spherical_2d(&sites, &values, vario, (120.0, 120.0)).unwrap();

    let ok = max_gauge_err.is_finite()
        && max_gauge_var.is_finite()
        && pred_near.is_finite()
        && var_near.is_finite()
        && pred_far.is_finite()
        && var_far.is_finite()
        && max_gauge_err < 1e-10
        && max_gauge_var < 1e-10
        && var_near > 0.5
        && var_near < vario.sill
        && var_far > vario.sill
        && var_far > 2.0 * var_near;

    UseCaseResult::new(
        "P352",
        CAT27,
        "2D 구형 배리오그램 보통 크리깅(Ordinary Kriging) 강수 공간추정 — 우량계 정확보간(분산=0) 및 상관거리 외 분산 증가",
        ok,
        format!(
            "관측점오차={max_gauge_err:.2e}(분산={max_gauge_var:.2e}), 유역내분산={var_near:.2} < 원거리분산={var_far:.2}"
        ),
    )
}

// ============================================================================
// Category 28 (`P353`..=`P368`): Frontier v0.8 DL, Physics-AI, Alignment & SecAgg
// ============================================================================

fn p353_mamba2_ssd_recurrent_vs_semiseparable_duality() -> UseCaseResult {
    let t_len = 32usize;
    let d_state = 8usize;
    let a_decay: Vec<f64> = (0..t_len)
        .map(|t| 0.72 + 0.25 * ((t as f64) * 0.37).sin().abs())
        .collect();
    let b_proj: Vec<f64> = (0..(t_len * d_state))
        .map(|i| 0.55 * ((i as f64) * 0.41).cos())
        .collect();
    let c_proj: Vec<f64> = (0..(t_len * d_state))
        .map(|i| 0.65 * ((i as f64) * 0.29).sin())
        .collect();
    let x_seq: Vec<f64> = (0..t_len)
        .map(|t| ((t as f64) * 0.47).sin() + 0.35 * ((t as f64) * 0.19).cos())
        .collect();

    let (y_rec, y_ssd) =
        mamba2_ssd_dual_forward(&a_decay, &b_proj, &c_proj, &x_seq, d_state).unwrap();
    let max_err = max_nan(
        y_rec
            .iter()
            .zip(y_ssd.iter())
            .map(|(&r, &q)| (r - q).abs()),
    );
    let peak_sig = max_nan(y_rec.iter().map(|v| v.abs()));

    let ok = max_err.is_finite()
        && peak_sig.is_finite()
        && peak_sig > 0.1
        && max_err < 1e-12;

    UseCaseResult::new(
        "P353",
        CAT28,
        "Mamba-2 구조적 상태공간 이중성(SSD) — O(TN) 순환 스캔과 1-준분리 이차 행렬 연산자 Y=(L∘CB^T)X 기계정밀도 일치",
        ok,
        format!(
            "T={t_len}, N={d_state}, 순환-행렬 이중성 최대오차={max_err:.2e} (<1e-12), 피크출력={peak_sig:.3}"
        ),
    )
}

fn p354_deepseek_aux_loss_free_moe_regime_load_balancing() -> UseCaseResult {
    let n_tokens = 32usize;
    let n_experts = 4usize;
    let top_k = 2usize;
    let mut scores = Vec::with_capacity(n_tokens * n_experts);
    for t in 0..n_tokens {
        let tf = (t as f64) * 0.57;
        scores.extend_from_slice(&[
            2.15 + 0.20 * tf.cos(),       // Expert 0 initially over-dominant
            0.40 * tf.sin(),              // Expert 1
            0.40 * (1.6 * tf).cos(),      // Expert 2
            -0.30 * (0.8 * tf).sin(),     // Expert 3
        ]);
    }

    let mut biases = vec![0.0_f64; n_experts];
    let (_routes_0, loads_0) =
        aux_loss_free_moe_route_and_adapt(n_tokens, n_experts, &scores, &mut biases, top_k, 0.06)
            .unwrap();
    let max_0 = *loads_0.iter().max().unwrap_or(&0) as f64;
    let min_0 = (*loads_0.iter().min().unwrap_or(&0)).max(1) as f64;
    let imbalance_0 = max_0 / min_0;

    let mut final_routes = Vec::new();
    let mut final_loads = loads_0.clone();
    for _ in 0..40 {
        let (r, l) = aux_loss_free_moe_route_and_adapt(
            n_tokens,
            n_experts,
            &scores,
            &mut biases,
            top_k,
            0.06,
        )
        .unwrap();
        final_routes = r;
        final_loads = l;
    }

    let max_f = *final_loads.iter().max().unwrap_or(&0) as f64;
    let min_f = (*final_loads.iter().min().unwrap_or(&0)).max(1) as f64;
    let imbalance_f = max_f / min_f;

    let mut gate_errs = Vec::with_capacity(n_tokens * 2);
    for (t, tok_route) in final_routes.iter().enumerate() {
        let sum_w: f64 = tok_route.iter().map(|&(_, w)| w).sum();
        gate_errs.push((sum_w - 1.0).abs());
        let (e0, w0) = tok_route[0];
        let (e1, w1) = tok_route[1];
        // Unbiased gating ratio must depend strictly on raw scores, free of routing biases
        let raw_ratio = (scores[t * n_experts + e0] - scores[t * n_experts + e1]).exp();
        gate_errs.push(((w0 / w1) - raw_ratio).abs());
    }
    let max_gate_err = max_nan(gate_errs);

    let ok = imbalance_0.is_finite()
        && imbalance_f.is_finite()
        && max_gate_err.is_finite()
        && biases.iter().all(|b| b.is_finite())
        && imbalance_0 >= 3.0
        && imbalance_f <= 1.8
        && imbalance_f < 0.5 * imbalance_0
        && max_gate_err < 1e-11;

    UseCaseResult::new(
        "P354",
        CAT28,
        "DeepSeek-V3 무보조손실(Aux-Loss-Free) MoE 동적 바이어스 라우팅 — 게이트 오염 없이 4개 기상 전문가 부하균형 달성",
        ok,
        format!(
            "부하불균형비 {imbalance_0:.2}->{imbalance_f:.2} (최종분포={final_loads:?}), 무편향 게이트오차={max_gate_err:.2e}"
        ),
    )
}

fn p355_conditional_ot_flow_matching_skewed_precipitation() -> UseCaseResult {
    // 1D monotone OT coupling from zero-mean Gaussian quantiles x0 to right-skewed log-normal precipitation x1
    let n = 64usize;
    let mut rng = Philox4x32::new(355, 1);
    let mut x0 = Vec::with_capacity(n);
    for _ in 0..(n / 4) {
        let z = rng.next_normal_f32x4();
        for &v in &z {
            x0.push((v as f64).clamp(-2.4, 2.4));
        }
    }
    x0.sort_by(|a, b| a.total_cmp(b));
    let mean_0: f64 = x0.iter().sum::<f64>() / (n as f64);
    for v in &mut x0 {
        *v -= mean_0;
    }
    let x1: Vec<f64> = x0.iter().map(|&z| (0.45 * z + 1.15).exp()).collect();

    let (loss_init, loss_final, transported) =
        conditional_ot_flow_matching_1d(&x0, &x1, 240, 0.25, 40, 355).unwrap();

    let target_mean: f64 = x1.iter().sum::<f64>() / (n as f64);
    let trans_mean: f64 = transported.iter().sum::<f64>() / (n as f64);
    let mean_err = (trans_mean - target_mean).abs();
    let mae: f64 = transported
        .iter()
        .zip(x1.iter())
        .map(|(&a, &b)| (a - b).abs())
        .sum::<f64>()
        / (n as f64);

    let ok = loss_init.is_finite()
        && loss_final.is_finite()
        && mean_err.is_finite()
        && mae.is_finite()
        && transported.iter().all(|v| v.is_finite())
        && loss_final < loss_init * 0.2
        && mean_err < 0.15
        && mae < 0.25;

    UseCaseResult::new(
        "P355",
        CAT28,
        "조건부 최적수송 플로우 매칭(OT-CFM) — 가우시안 잠재잡음에서 우편향 강수분포로의 연속 속도장 학습 및 RK2 수송",
        ok,
        format!(
            "CFM 손실 {loss_init:.3}->{loss_final:.4} ({:.1}% 감소), 목표평균={target_mean:.2}/수송평균={trans_mean:.2}mm",
            (1.0 - loss_final / loss_init) * 100.0
        ),
    )
}

fn p356_consistency_distillation_one_step_ode_generator() -> UseCaseResult {
    // Generate 50 multi-step (40-step RK2) nonlinear ODE trajectory pairs dx/dt = 0.75 + 0.40*x - 0.55*tanh(x) + 0.25*sin(x)
    let n = 50usize;
    let ode_steps = 40usize;
    let dt = 1.0 / (ode_steps as f64);
    let vel = |x: f64| 0.75 + 0.40 * x - 0.55 * x.tanh() + 0.25 * x.sin();

    let mut pairs = Vec::with_capacity(n);
    for i in 0..n {
        let x0 = -2.4 + 4.8 * (i as f64) / ((n - 1) as f64);
        let mut x = x0;
        for _ in 0..ode_steps {
            let k1 = vel(x);
            let k2 = vel(x + 0.5 * dt * k1);
            x += dt * k2;
        }
        pairs.push((x0, x));
    }

    let (final_mse, preds) = consistency_distill_one_step(&pairs, 200, 0.5).unwrap();
    let max_abs_err = max_nan(
        preds
            .iter()
            .zip(pairs.iter())
            .map(|(&p, &(_, x1))| (p - x1).abs()),
    );

    let ok = final_mse.is_finite()
        && max_abs_err.is_finite()
        && preds.iter().all(|v| v.is_finite())
        && preds.len() == n
        && final_mse < 0.02
        && max_abs_err < 0.10;

    UseCaseResult::new(
        "P356",
        CAT28,
        "일관성 증류(Consistency Distillation) — 40스텝 비선형 기상 ODE 궤적을 1-스텝 직접 생성기로 압축(MSE < 0.02)",
        ok,
        format!(
            "40스텝->1스텝 증류 MSE={final_mse:.2e} (<0.02), 최대궤적오차={max_abs_err:.4}"
        ),
    )
}

fn p357_fno_1d_spectral_conv_resolution_invariance() -> UseCaseResult {
    // Bandlimited planetary atmospheric wave evaluated on coarse N=16 vs fine N=32 grids
    let wave = |x: f64| {
        1.10 + 0.85 * (2.0 * PI * x).cos() - 0.55 * (4.0 * PI * x).sin()
            + 0.30 * (6.0 * PI * x).cos()
    };
    let u16: Vec<f64> = (0..16).map(|j| wave((j as f64) / 16.0)).collect();
    let u32: Vec<f64> = (0..32).map(|m| wave((m as f64) / 32.0)).collect();

    let w_re = [1.25, 0.90, -0.45, 0.60];
    let w_im = [0.00, -0.35, 0.50, -0.20];
    let y16 = fno_spectral_conv_1d(&u16, 4, &w_re, &w_im, 0.30).unwrap();
    let y32 = fno_spectral_conv_1d(&u32, 4, &w_re, &w_im, 0.30).unwrap();

    let max_err = max_nan((0..16).map(|j| (y16[j] - y32[2 * j]).abs()));

    let ok = y16.iter().all(|v| v.is_finite())
        && y32.iter().all(|v| v.is_finite())
        && max_err.is_finite()
        && max_err < 1e-12;

    UseCaseResult::new(
        "P357",
        CAT28,
        "1D 푸리에 신경 연산자(FNO) 스펙트럼 합성곱 — N=16 대 N=32 격자 해상도 불변성(Discretization Invariance) 검증",
        ok,
        format!(
            "유지모드=4, N=16 vs N=32 공점 최대오차={max_err:.2e} (<1e-12)"
        ),
    )
}

fn p358_pinn_1d_helmholtz_radiative_diffusive_collocation() -> UseCaseResult {
    let cfg = PinnHelmholtzConfig {
        n_colloc: 28,
        n_basis: 6,
        lambda: 3.2,
        bc_0: 1.2,
        bc_1: -0.4,
    };
    let exact_u = |x: f64| {
        (1.0 - x) * cfg.bc_0 + x * cfg.bc_1 + 0.95 * (PI * x).sin() - 0.40 * (2.0 * PI * x).sin()
            + 0.15 * (3.0 * PI * x).sin()
    };
    let rhs_f = |x: f64| {
        let neg_u_xx = 0.95 * PI * PI * (PI * x).sin()
            - 0.40 * 4.0 * PI * PI * (2.0 * PI * x).sin()
            + 0.15 * 9.0 * PI * PI * (3.0 * PI * x).sin();
        neg_u_xx + cfg.lambda * exact_u(x)
    };

    let (xs, us, pde_residual_rmse) = pinn_1d_helmholtz_collocation(cfg, rhs_f).unwrap();
    let max_analytic_err = max_nan(
        xs.iter()
            .zip(us.iter())
            .map(|(&x, &u)| (u - exact_u(x)).abs()),
    );

    let ok = pde_residual_rmse.is_finite()
        && max_analytic_err.is_finite()
        && us.iter().all(|v| v.is_finite())
        && pde_residual_rmse < 1e-10
        && max_analytic_err < 1e-10;

    UseCaseResult::new(
        "P358",
        CAT28,
        "물리정보 신경망(PINN) 1D Helmholtz(-u''+λu=f) 콜로케이션 해법 — 디리클레 경계 리프팅 및 해석해 일치(<1e-10)",
        ok,
        format!(
            "PDE 잔차 RMSE={pde_residual_rmse:.2e} (<1e-10), 내부 해석해 최대오차={max_analytic_err:.2e} (<1e-10)"
        ),
    )
}

fn p359_graphcast_mpnn_icosahedral_weather_mesh_propagation() -> UseCaseResult {
    // 6-node octahedral/icosahedral-like spherical mesh: 0=NorthPole, 1..=4=Equator ring, 5=SouthPole (24 directed edges)
    let n_nodes = 6usize;
    let d_feat = 3usize;
    let undirected_pairs = [
        (0usize, 1usize, 0.90),
        (0, 2, 0.90),
        (0, 3, 0.90),
        (0, 4, 0.90),
        (1, 2, 0.85),
        (2, 3, 0.85),
        (3, 4, 0.85),
        (4, 1, 0.85),
        (5, 1, 0.90),
        (5, 2, 0.90),
        (5, 3, 0.90),
        (5, 4, 0.90),
    ];
    let mut edges = Vec::with_capacity(24);
    for &(u, v, w) in &undirected_pairs {
        edges.push((u, v, w));
        edges.push((v, u, w));
    }

    // Polar pressure/temperature/vorticity anomaly at Node 0; zero elsewhere
    let mut state = vec![0.0_f64; n_nodes * d_feat];
    state[0] = 2.4;
    state[1] = -1.6;
    state[2] = 0.8;

    let w_msg = [0.45, -0.10, 0.05, 0.10, 0.40, -0.05, -0.05, 0.10, 0.35];
    let w_upd = [0.35, 0.05, 0.00, -0.05, 0.35, 0.05, 0.00, -0.05, 0.30];

    let step1 = mpnn_weather_mesh_step(n_nodes, d_feat, &state, &edges, &w_msg, &w_upd).unwrap();
    let eq_norm_step1 = l2_norm(&step1[d_feat..5 * d_feat]);

    state = step1;
    for _ in 1..8 {
        state = mpnn_weather_mesh_step(n_nodes, d_feat, &state, &edges, &w_msg, &w_upd).unwrap();
    }
    let south_pole_norm = l2_norm(&state[5 * d_feat..6 * d_feat]);
    let max_abs_state = max_nan(state.iter().map(|v| v.abs()));

    let ok = state.iter().all(|v| v.is_finite())
        && eq_norm_step1.is_finite()
        && south_pole_norm.is_finite()
        && max_abs_state.is_finite()
        && eq_norm_step1 > 0.10
        && south_pole_norm > 0.02
        && max_abs_state < 4.0;

    UseCaseResult::new(
        "P359",
        CAT28,
        "GraphCast형 기상 메쉬 메시지패싱 신경망(MPNN) — 6노드 구면 메쉬 기압·기온 아노말리 전파 및 잔차 유계 안정성",
        ok,
        format!(
            "1스텝 적도전파노름={eq_norm_step1:.3}, 8스텝 남극도달노름={south_pole_norm:.4}, 최대상태크기={max_abs_state:.3}"
        ),
    )
}

fn p360_rafailov_dpo_forecaster_bulletin_alignment_and_gradcheck() -> UseCaseResult {
    let ref_w = [-2.40, -1.90, -2.80, -2.10, -1.70, -2.50];
    let ref_l = [-2.20, -1.80, -2.50, -2.00, -1.90, -2.30];
    let mut pi_w = [-2.55, -2.05, -2.75, -2.25, -1.85, -2.60];
    let mut pi_l = [-2.10, -1.70, -2.55, -1.90, -1.80, -2.20];
    let beta = 0.35_f64;

    let (loss_0, gw_0, gl_0, acc_0) =
        dpo_preference_loss_and_grad(&pi_w, &pi_l, &ref_w, &ref_l, beta).unwrap();

    // Central finite-difference verification of analytical DPO gradients
    let eps = 1e-6_f64;
    let mut fd_errs = Vec::with_capacity(12);
    for i in 0..6 {
        let mut pw_p = pi_w;
        let mut pw_m = pi_w;
        pw_p[i] += eps;
        pw_m[i] -= eps;
        let (lp, _, _, _) = dpo_preference_loss_and_grad(&pw_p, &pi_l, &ref_w, &ref_l, beta).unwrap();
        let (lm, _, _, _) = dpo_preference_loss_and_grad(&pw_m, &pi_l, &ref_w, &ref_l, beta).unwrap();
        fd_errs.push((((lp - lm) / (2.0 * eps)) - gw_0[i]).abs());

        let mut pl_p = pi_l;
        let mut pl_m = pi_l;
        pl_p[i] += eps;
        pl_m[i] -= eps;
        let (lp2, _, _, _) = dpo_preference_loss_and_grad(&pi_w, &pl_p, &ref_w, &ref_l, beta).unwrap();
        let (lm2, _, _, _) = dpo_preference_loss_and_grad(&pi_w, &pl_m, &ref_w, &ref_l, beta).unwrap();
        fd_errs.push((((lp2 - lm2) / (2.0 * eps)) - gl_0[i]).abs());
    }
    let max_fd_err = max_nan(fd_errs);

    let lr = 3.0_f64;
    for _ in 0..40 {
        let (_l, gw, gl, _a) =
            dpo_preference_loss_and_grad(&pi_w, &pi_l, &ref_w, &ref_l, beta).unwrap();
        for i in 0..6 {
            pi_w[i] -= lr * gw[i];
            pi_l[i] -= lr * gl[i];
        }
    }
    let (loss_f, _, _, acc_f) =
        dpo_preference_loss_and_grad(&pi_w, &pi_l, &ref_w, &ref_l, beta).unwrap();

    let ok = loss_0.is_finite()
        && loss_f.is_finite()
        && acc_0.is_finite()
        && acc_f.is_finite()
        && max_fd_err.is_finite()
        && max_fd_err < 1e-7
        && (acc_f - 1.0).abs() < 1e-12
        && loss_f < 0.5 * loss_0;

    UseCaseResult::new(
        "P360",
        CAT28,
        "Rafailov 직접선호최적화(DPO) 예보관 특보 문안 정렬 — 해석적 그래디언트(<1e-7 FD 일치) 및 선호정확도 100% 달성",
        ok,
        format!(
            "FD 그래디언트오차={max_fd_err:.2e}, DPO 손실 {loss_0:.3}->{loss_f:.3}, 선호정확도 {:.0}%->{:.0}%",
            acc_0 * 100.0,
            acc_f * 100.0
        ),
    )
}

fn p361_lion_sign_momentum_anisotropic_ill_conditioned_quadratic() -> UseCaseResult {
    // Ill-conditioned anisotropic quadratic f(x, y) = 100 * x^2 + y^2 (condition number kappa = 100)
    let eval_f = |p: &[f64]| 100.0 * p[0] * p[0] + p[1] * p[1];
    let mut params = [1.45_f64, -1.65_f64];
    let mut momentum = [0.0_f64, 0.0_f64];
    let f_init = eval_f(&params);

    let total_steps = 260usize;
    for step in 0..total_steps {
        let progress = (step as f64) / (total_steps as f64);
        let lr = 0.0005 + 0.5 * (0.016 - 0.0005) * (1.0 + (PI * progress).cos());
        let cfg = LionConfig {
            lr,
            beta1: 0.90,
            beta2: 0.96,
            weight_decay: 0.02,
        };
        let grads = [200.0 * params[0], 2.0 * params[1]];
        lion_optimizer_step(&mut params, &mut momentum, &grads, cfg).unwrap();
    }

    let f_final = eval_f(&params);
    let dist_origin = l2_norm(&params);

    let ok = f_init.is_finite()
        && f_final.is_finite()
        && dist_origin.is_finite()
        && dist_origin < 0.02
        && f_final < 0.02;

    UseCaseResult::new(
        "P361",
        CAT28,
        "Chen Lion 부호 모멘텀(Sign-Momentum) 옵티마이저 — 조건수 κ=100 비등방 이차함수(100x²+y²) 원점 초고속 수렴",
        ok,
        format!(
            "목적함수 {f_init:.2}->{f_final:.5}, 최종 파라미터=({:.4}, {:.4}), 원점거리={dist_origin:.4}",
            params[0], params[1]
        ),
    )
}

fn p362_foret_sam_flat_vs_sharp_basin_generalization() -> UseCaseResult {
    // Twin-basin 2D loss: sharp narrow trap around (-1.0, 0) [sigma_s = 0.10] vs wide flat basin around (+1.0, 0) [sigma_f = 0.95]
    let loss_fn = |p: &[f64]| -> f64 {
        let x = p[0];
        let y = p[1];
        let sharp = -1.05 * (-((x + 1.0) * (x + 1.0)) / 0.02).exp();
        let flat = -(-((x - 1.0) * (x - 1.0)) / 1.805).exp();
        sharp + flat + 0.04 * x * x + 0.50 * y * y
    };
    let grad_fn = |p: &[f64]| -> Vec<f64> {
        let x = p[0];
        let y = p[1];
        let d_sharp = 1.05 * ((x + 1.0) / 0.01) * (-((x + 1.0) * (x + 1.0)) / 0.02).exp();
        let d_flat = ((x - 1.0) / 0.9025) * (-((x - 1.0) * (x - 1.0)) / 1.805).exp();
        vec![d_sharp + d_flat + 0.08 * x, y]
    };
    let hess_xx = |x: f64| -> f64 {
        let u_s = x + 1.0;
        let e_s = (-(u_s * u_s) / 0.02).exp();
        let h_sharp = (1.05 / 0.01) * (1.0 - (u_s * u_s) / 0.01) * e_s;
        let u_f = x - 1.0;
        let e_f = (-(u_f * u_f) / 1.805).exp();
        let h_flat = (1.00 / 0.9025) * (1.0 - (u_f * u_f) / 0.9025) * e_f;
        h_sharp + h_flat + 0.08
    };

    // Both start on the inner flank of the sharp trap: x0 = -0.92, y0 = 0.30
    let mut p_gd = [-0.92_f64, 0.30_f64];
    for _ in 0..80 {
        let g = grad_fn(&p_gd);
        p_gd[0] -= 0.008 * g[0];
        p_gd[1] -= 0.08 * g[1];
    }

    let rho = 0.35_f64;
    let mut p_sam = [-0.92_f64, 0.30_f64];
    for _ in 0..80 {
        let g0 = grad_fn(&p_sam);
        let _ = sam_perturbation_and_step(&mut p_sam, &g0, rho, 0.12, grad_fn).unwrap();
    }

    let curv_gd = hess_xx(p_gd[0]);
    let curv_sam = hess_xx(p_sam[0]);
    let robust_loss = |p: &[f64]| -> f64 {
        max_nan(
            (-10..=10).map(|k| {
                let dx = (k as f64) * (rho / 10.0);
                loss_fn(&[p[0] + dx, p[1]])
            }),
        )
    };
    let rob_gd = robust_loss(&p_gd);
    let rob_sam = robust_loss(&p_sam);

    let ok = curv_gd.is_finite()
        && curv_sam.is_finite()
        && rob_gd.is_finite()
        && rob_sam.is_finite()
        && p_gd[0] < -0.95
        && p_sam[0] > 0.75
        && curv_sam < 2.0
        && curv_gd > 80.0
        && rob_sam < rob_gd - 0.50;

    UseCaseResult::new(
        "P362",
        CAT28,
        "Foret 첨예도 인식 최소화(SAM) — 고곡률 첨예 함정 탈출 및 평탄 분지(Flat Basin) 수렴으로 섭동 일반화 손실 개선",
        ok,
        format!(
            "SAM 수렴점 x={:.2}(곡률={curv_sam:.2}, 섭동손실={rob_sam:.3}) vs 일반GD x={:.2}(곡률={curv_gd:.1}, 섭동손실={rob_gd:.3})",
            p_sam[0], p_gd[0]
        ),
    )
}

fn p363_fujimoto_twin_q_clipped_double_overestimation_mitigation() -> UseCaseResult {
    // True Q*(s', a) = 2.0 across 12 actions, r = 1.0, gamma = 0.95 -> y_true = 2.90
    let n_actions = 12usize;
    let n_trials = 200usize;
    let reward = 1.0_f64;
    let gamma = 0.95_f64;
    let y_true = reward + gamma * 2.0;

    let mut rng = Philox4x32::new(363, 1);
    let mut sum_clipped = 0.0_f64;
    let mut sum_naive = 0.0_f64;

    for _ in 0..n_trials {
        let mut q1 = Vec::with_capacity(n_actions);
        let mut q2 = Vec::with_capacity(n_actions);
        for _ in 0..(n_actions / 4) {
            let z1 = rng.next_normal_f32x4();
            let z2 = rng.next_normal_f32x4();
            for k in 0..4 {
                q1.push(2.0 + 0.55 * (z1[k] as f64));
                q2.push(2.0 + 0.55 * (z2[k] as f64));
            }
        }
        let (yc, yn) = twin_q_clipped_double_backup(&q1, &q2, reward, gamma).unwrap();
        sum_clipped += yc;
        sum_naive += yn;
    }

    let y_clipped = sum_clipped / (n_trials as f64);
    let y_naive = sum_naive / (n_trials as f64);

    let ok = y_clipped.is_finite()
        && y_naive.is_finite()
        && y_naive > y_true + 0.30
        && y_clipped <= y_true + 0.05;

    UseCaseResult::new(
        "P363",
        CAT28,
        "Fujimoto TD3 Twin-Q 클리핑 이중 벨만 백업 — 잡음 행동가치 max 연산자의 양(+)의 과대추정 편향 제거",
        ok,
        format!(
            "진값 y*={y_true:.2}, 단순 max 백업={y_naive:.3} (>y*+0.3) -> Twin-Q 클리핑={y_clipped:.3} (≤y*+0.05)"
        ),
    )
}

fn p364_yadav_ties_merging_regional_weather_lora_task_vectors() -> UseCaseResult {
    // 3 regional LoRA task vectors (Typhoon, Heavy-Snow, Heatwave) over d = 12 weights with sign conflict & noise
    let oracle = [
        2.4, -2.2, 2.0, -1.8, // Typhoon core
        2.3, 2.1, -2.4, 1.9, // Heavy-Snow core
        -2.2, 2.5, -2.0, 2.1, // Heatwave core
    ];
    let typhoon = vec![
        2.5, -2.2, 2.0, -1.8, // salient typhoon (4)
        2.2, -0.45, 0.40, -0.35, // 1 shared salient + 3 small opposite-sign drifts
        -2.1, -0.50, 0.35, -0.40, // 1 shared salient + 3 small opposite-sign drifts
    ];
    let heavy_snow = vec![
        2.3, 0.40, -0.45, 0.35, // 1 shared salient + 3 small opposite-sign drifts
        2.4, 2.1, -2.4, 1.9, // salient snow (4)
        0.45, 2.4, 0.35, -0.40, // 1 shared salient + 3 small opposite-sign drifts
    ];
    let heatwave = vec![
        -1.5, 0.35, -0.40, 0.30, // 1 direct top-k opposite-sign conflict (-1.5) + 3 small drifts
        -0.40, -0.35, 0.45, 1.9, // 1 shared salient + 3 small opposite-sign drifts
        -2.3, 2.6, -2.0, 2.1, // salient heatwave (4)
    ];

    let deltas = vec![typhoon, heavy_snow, heatwave];
    let ties = ties_merge_task_vectors(&deltas, 0.5).unwrap();

    let d = oracle.len();
    let naive: Vec<f64> = (0..d)
        .map(|i| (deltas[0][i] + deltas[1][i] + deltas[2][i]) / 3.0)
        .collect();

    let mse_ties: f64 = ties
        .iter()
        .zip(oracle.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f64>()
        / (d as f64);
    let mse_naive: f64 = naive
        .iter()
        .zip(oracle.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f64>()
        / (d as f64);

    let sign_matches = ties
        .iter()
        .zip(oracle.iter())
        .filter(|(&a, &b)| a * b > 0.0)
        .count();

    let ok = mse_ties.is_finite()
        && mse_naive.is_finite()
        && ties.iter().all(|v| v.is_finite())
        && sign_matches == d
        && mse_ties < 0.05
        && mse_naive > 1.0
        && mse_ties * 15.0 < mse_naive;

    UseCaseResult::new(
        "P364",
        CAT28,
        "Yadav TIES-Merging 다중 기상특화 LoRA 태스크 벡터(태풍·폭설·폭염) 병합 — 반대부호 간섭 해소로 단순평균 압도",
        ok,
        format!(
            "TIES 복원 MSE={mse_ties:.4} << 단순평균 MSE={mse_naive:.3} ({:.1}배 정밀), 부호일치={sign_matches}/{d}",
            mse_naive / mse_ties.max(1e-12)
        ),
    )
}

fn p365_lin_awq_salient_channel_quantize_int4_vs_naive_rtn_impl() -> (f64, f64, bool) {
    // 16 x 100 weight matrix with 1% (1 out of 100) heavy-tailed salient activation channel (act_rms = 50.0)
    let rows = 16usize;
    let cols = 100usize;
    let n_tok = 32usize;

    let mut weights = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let v = if c == 0 {
                // Salient channel weights sit mid-way between coarse RTN steps
                0.13 + 0.04 * ((r as f64) * 1.1).sin()
            } else {
                0.85 * (((r * 103 + c * 37) as f64) * 0.43).sin()
            };
            weights.push(v);
        }
    }

    // Build calibration activation matrix X [cols x n_tok] with exact empirical RMS = 50.0 on col 0 and 1.0 on cols 1..100
    let mut x_act = vec![0.0_f64; cols * n_tok];
    let mut act_rms = vec![0.0_f64; cols];
    for (c, rms_slot) in act_rms.iter_mut().enumerate() {
        let target_rms = if c == 0 { 50.0 } else { 1.0 };
        let mut sq_sum = 0.0_f64;
        for t in 0..n_tok {
            let raw = (((c * 19 + t * 7 + 3) as f64) * 0.61).cos() + 0.25;
            x_act[c * n_tok + t] = raw;
            sq_sum += raw * raw;
        }
        let cur_rms = (sq_sum / (n_tok as f64)).sqrt();
        let scale = target_rms / cur_rms;
        for t in 0..n_tok {
            x_act[c * n_tok + t] *= scale;
        }
        *rms_slot = target_rms;
    }

    let (awq_w, rtn_w) =
        awq_salient_channel_quantize_int4(rows, cols, &weights, &act_rms, 0.65).unwrap();

    let frob_out_mse = |w_hat: &[f64]| -> f64 {
        let mut total_sq = 0.0_f64;
        for r in 0..rows {
            for t in 0..n_tok {
                let mut diff_out = 0.0_f64;
                for c in 0..cols {
                    let dw = weights[r * cols + c] - w_hat[r * cols + c];
                    diff_out += dw * x_act[c * n_tok + t];
                }
                total_sq += diff_out * diff_out;
            }
        }
        total_sq / ((rows * n_tok) as f64)
    };

    let mse_awq = frob_out_mse(&awq_w);
    let mse_rtn = frob_out_mse(&rtn_w);
    let ok = mse_awq.is_finite()
        && mse_rtn.is_finite()
        && mse_awq > 0.0
        && mse_rtn > 3.0 * mse_awq;
    (mse_awq, mse_rtn, ok)
}

fn p365_lin_awq_salient_channel_int4_vs_naive_rtn() -> UseCaseResult {
    let (mse_awq, mse_rtn, ok) = p365_lin_awq_salient_channel_quantize_int4_vs_naive_rtn_impl();
    let gain = mse_rtn / mse_awq.max(1e-15);

    UseCaseResult::new(
        "P365",
        CAT28,
        "Lin 활성화 인식 가중치 양자화(AWQ INT4) — 상위 1% 고진폭 채널(RMS=50) 보호로 단순 RTN 대비 출력오차 >3배 절감",
        ok,
        format!(
            "출력 MSE ||(W-W_hat)X||_F^2: AWQ={mse_awq:.4} vs RTN={mse_rtn:.4} ({gain:.1}배 오차 감소 > 3x)"
        ),
    )
}

fn p366_matryoshka_nested_prefix_weather_analogue_retrieval() -> UseCaseResult {
    let d_full = 16usize;
    let prefix_dims = [4usize, 8, 16];
    let query = [
        0.92, -0.75, 0.64, 0.58, // d=1..4: planetary wave trough
        -0.48, 0.52, -0.39, 0.44, // d=5..8: upper-level jet streak
        0.31, -0.27, 0.22, -0.19, 0.25, -0.16, 0.18, 0.21, // d=9..16: mesoscale boundary layer
    ];
    let cand_list: [[f64; 16]; 6] = [
        [-0.80, 0.65, -0.50, -0.40, 0.30, -0.40, 0.20, -0.30, -0.20, 0.15, -0.10, 0.20, -0.15, 0.10, -0.10, -0.15],
        [0.55, 0.60, -0.45, 0.30, 0.40, -0.20, 0.35, -0.25, 0.10, 0.20, -0.15, 0.10, -0.20, 0.15, 0.05, -0.10],
        [0.10, -0.85, -0.60, 0.25, -0.30, -0.50, 0.40, 0.15, -0.25, 0.30, 0.10, -0.20, 0.10, -0.25, 0.15, -0.05],
        // Candidate 3: true historical recurving-typhoon analogue matching across all coarse-to-fine prefixes
        [0.90, -0.77, 0.62, 0.56, -0.46, 0.50, -0.41, 0.43, 0.29, -0.26, 0.23, -0.18, 0.24, -0.15, 0.19, 0.20],
        [0.70, -0.20, 0.15, -0.65, 0.50, 0.30, -0.20, -0.40, 0.15, -0.10, -0.25, 0.30, 0.05, 0.20, -0.15, 0.10],
        [-0.35, -0.45, 0.75, 0.10, -0.20, 0.15, 0.55, -0.35, 0.20, 0.25, -0.30, -0.10, 0.15, 0.10, -0.20, 0.05],
    ];
    let mut candidates = Vec::with_capacity(6 * d_full);
    for c in &cand_list {
        candidates.extend_from_slice(c);
    }

    let scores = matryoshka_prefix_cosine_scores(d_full, &query, &candidates, &prefix_dims).unwrap();
    let mem_compression = d_full / prefix_dims[0];

    let all_top1_match = scores.len() == 3
        && scores.iter().all(|tier| {
            tier.iter().all(|v| v.is_finite())
                && (0..6)
                    .filter(|&idx| idx != 3)
                    .all(|idx| tier[3] > tier[idx] + 0.15)
        });

    let ok = all_top1_match && mem_compression == 4;

    UseCaseResult::new(
        "P366",
        CAT28,
        "Matryoshka 다중 접두사(d=4, 8, 16) 표현학습 — 4배 메모리 압축(d=4) 하 전 계층 과거 유사기상 Top-1 검색 불변",
        ok,
        format!(
            "d=[4,8,16] Top-1 유사사례=#3 일치(cos=[{:.3}, {:.3}, {:.3}]), 메모리 절감={mem_compression}x",
            scores[0][3], scores[1][3], scores[2][3]
        ),
    )
}

fn p367_bonawitz_secure_aggregation_federated_observatories() -> UseCaseResult {
    // 5 regional observatories (Seoul, Busan, Gangneung, Gwangju, Jeju), d = 12 private gradient parameters
    let n_clients = 5usize;
    let d = 12usize;
    let client_grads: Vec<Vec<f64>> = (0..n_clients)
        .map(|i| {
            (0..d)
                .map(|c| 0.35 * (((i * 17 + c * 5 + 1) as f64) * 0.53).sin())
                .collect()
        })
        .collect();

    let (masked_uploads, server_sum) =
        bonawitz_secure_aggregation_round(&client_grads, 2027_0367).unwrap();

    let min_mask_dev = min_nan((0..n_clients).map(|i| {
        let diff: Vec<f64> = masked_uploads[i]
            .iter()
            .zip(client_grads[i].iter())
            .map(|(&u, &g)| u - g)
            .collect();
        l2_norm(&diff)
    }));

    let max_recon_err = max_nan((0..d).map(|c| {
        let exact_c: f64 = client_grads.iter().map(|g| g[c]).sum();
        (server_sum[c] - exact_c).abs()
    }));

    let ok = min_mask_dev.is_finite()
        && max_recon_err.is_finite()
        && server_sum.iter().all(|v| v.is_finite())
        && min_mask_dev > 1.0
        && max_recon_err < 1e-12;

    UseCaseResult::new(
        "P367",
        CAT28,
        "Bonawitz 쌍별 마스킹 연합 보안집계(SecAgg) — 5개 기상관측소 개별 그래디언트 완벽 은닉(||u-g||>1) 및 합계 무손실 복원(<1e-12)",
        ok,
        format!(
            "최소 마스크 편차 ||u_i-g_i||_2={min_mask_dev:.1} (>1.0), 서버 집계 복원오차={max_recon_err:.2e} (<1e-12)"
        ),
    )
}

fn p368_hybrid_mamba2_moe_awq_dpo_weather_agent_block() -> UseCaseResult {
    // Stage 1: Mamba-2 SSD temporal scan over T = 16 mesoscale weather frames (d_state = 4)
    let t_len = 16usize;
    let d_state = 4usize;
    let a_decay: Vec<f64> = (0..t_len)
        .map(|t| 0.80 + 0.15 * ((t as f64) * 0.45).cos().abs())
        .collect();
    let b_proj: Vec<f64> = (0..(t_len * d_state))
        .map(|i| 0.50 * ((i as f64) * 0.33).sin())
        .collect();
    let c_proj: Vec<f64> = (0..(t_len * d_state))
        .map(|i| 0.60 * ((i as f64) * 0.27).cos())
        .collect();
    let x_seq: Vec<f64> = (0..t_len).map(|t| 1.2 * ((t as f64) * 0.51).sin()).collect();

    let (y_rec, y_ssd) =
        mamba2_ssd_dual_forward(&a_decay, &b_proj, &c_proj, &x_seq, d_state).unwrap();
    let ssd_err = max_nan(y_rec.iter().zip(y_ssd.iter()).map(|(a, b)| (a - b).abs()));

    // Build 16 token representations of width cols = 16 (channel 0 = heavy-tailed 40x storm-surge salient feature)
    let cols = 16usize;
    let mut tok_acts = vec![0.0_f64; t_len * cols];
    for t in 0..t_len {
        tok_acts[t * cols] = 40.0 * (0.6 + 0.4 * y_rec[t].tanh());
        for c in 1..cols {
            tok_acts[t * cols + c] = y_rec[t] * (((c * 7 + t * 3) as f64) * 0.39).cos()
                + 0.4 * (((c + t) as f64) * 0.71).sin();
        }
    }

    // Stage 2: Aux-Loss-Free MoE routing (4 regime experts, top_k = 2) over 20 adaptation steps
    let n_experts = 4usize;
    let mut router_scores = Vec::with_capacity(t_len * n_experts);
    for (t, &s) in y_rec.iter().enumerate() {
        router_scores.extend_from_slice(&[
            1.8 + 0.3 * s,
            0.4 * ((t as f64) * 0.8).sin(),
            0.4 * ((t as f64) * 1.3).cos(),
            -0.2 * s,
        ]);
    }
    let mut biases = vec![0.0_f64; n_experts];
    let mut routes = Vec::new();
    let mut loads = Vec::new();
    for _ in 0..20 {
        let (r, l) = aux_loss_free_moe_route_and_adapt(
            t_len,
            n_experts,
            &router_scores,
            &mut biases,
            2,
            0.08,
        )
        .unwrap();
        routes = r;
        loads = l;
    }
    let min_expert_load = *loads.iter().min().unwrap_or(&0);
    let gate_sum_err = max_nan(
        routes
            .iter()
            .map(|r| (r.iter().map(|x| x.1).sum::<f64>() - 1.0).abs()),
    );

    // Stage 3: AWQ INT4 quantization of expert projection matrix [n_experts x cols]
    let mut act_rms = vec![0.0_f64; cols];
    for (c, rms_slot) in act_rms.iter_mut().enumerate() {
        let ms: f64 = (0..t_len)
            .map(|t| tok_acts[t * cols + c] * tok_acts[t * cols + c])
            .sum::<f64>()
            / (t_len as f64);
        *rms_slot = ms.sqrt().max(1e-6);
    }
    let w_expert: Vec<f64> = (0..(n_experts * cols))
        .map(|i| {
            if i % cols == 0 {
                0.14 + 0.03 * (i as f64).sin()
            } else {
                0.80 * ((i as f64) * 0.59).sin()
            }
        })
        .collect();
    let (awq_w, rtn_w) =
        awq_salient_channel_quantize_int4(n_experts, cols, &w_expert, &act_rms, 0.65).unwrap();

    let eval_moe_out = |w_mat: &[f64]| -> (Vec<f64>, f64) {
        let mut outs = Vec::with_capacity(t_len);
        let mut sq_err = 0.0_f64;
        for t in 0..t_len {
            let x_row = &tok_acts[t * cols..(t + 1) * cols];
            let mut y_hat = 0.0_f64;
            let mut y_fp = 0.0_f64;
            for &(eid, gw) in &routes[t] {
                let w_row_hat = &w_mat[eid * cols..(eid + 1) * cols];
                let w_row_fp = &w_expert[eid * cols..(eid + 1) * cols];
                let dot_hat: f64 = w_row_hat.iter().zip(x_row.iter()).map(|(a, b)| a * b).sum();
                let dot_fp: f64 = w_row_fp.iter().zip(x_row.iter()).map(|(a, b)| a * b).sum();
                y_hat += gw * dot_hat;
                y_fp += gw * dot_fp;
            }
            sq_err += (y_hat - y_fp) * (y_hat - y_fp);
            outs.push(y_hat);
        }
        (outs, sq_err / (t_len as f64))
    };
    let (awq_outs, mse_awq) = eval_moe_out(&awq_w);
    let (_rtn_outs, mse_rtn) = eval_moe_out(&rtn_w);

    // Stage 4: DPO forecaster alignment on 4 grouped bulletin candidate log-prob scores derived from AWQ MoE outputs
    let ref_w: Vec<f64> = (0..4).map(|k| -2.0 + 0.05 * awq_outs[k * 4].tanh()).collect();
    let ref_l: Vec<f64> = (0..4)
        .map(|k| -1.8 + 0.05 * awq_outs[k * 4 + 1].tanh())
        .collect();
    let mut pi_w = ref_w.clone();
    let mut pi_l = ref_l.clone();
    for k in 0..4 {
        pi_w[k] -= 0.15;
        pi_l[k] += 0.15;
    }
    let (dpo_loss_0, _, _, _) =
        dpo_preference_loss_and_grad(&pi_w, &pi_l, &ref_w, &ref_l, 0.40).unwrap();
    for _ in 0..25 {
        let (_, gw, gl, _) =
            dpo_preference_loss_and_grad(&pi_w, &pi_l, &ref_w, &ref_l, 0.40).unwrap();
        for k in 0..4 {
            pi_w[k] -= 2.5 * gw[k];
            pi_l[k] -= 2.5 * gl[k];
        }
    }
    let (dpo_loss_f, _, _, dpo_acc_f) =
        dpo_preference_loss_and_grad(&pi_w, &pi_l, &ref_w, &ref_l, 0.40).unwrap();

    let ok = ssd_err.is_finite()
        && gate_sum_err.is_finite()
        && mse_awq.is_finite()
        && mse_rtn.is_finite()
        && dpo_loss_0.is_finite()
        && dpo_loss_f.is_finite()
        && dpo_acc_f.is_finite()
        && ssd_err < 1e-12
        && min_expert_load >= 4
        && gate_sum_err < 1e-12
        && mse_rtn > 3.0 * mse_awq
        && (dpo_acc_f - 1.0).abs() < 1e-12
        && dpo_loss_f < 0.5 * dpo_loss_0;

    UseCaseResult::new(
        "P368",
        CAT28,
        "하이브리드 Mamba-2(SSD) + 무보조 MoE + AWQ INT4 + DPO 정렬 차세대 기상 에이전트 추론 블록 통합 검증",
        ok,
        format!(
            "SSD오차={ssd_err:.1e}, MoE부하={loads:?}, AWQ이득={:.1}x, DPO손실 {dpo_loss_0:.3}->{dpo_loss_f:.3}(정확도={:.0}%)",
            mse_rtn / mse_awq.max(1e-15),
            dpo_acc_f * 100.0
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_p336_to_p368() {
        let res = run_p336_to_p368();
        assert_eq!(res.len(), 33, "expected exactly 33 use cases for P336..=P368");
        let mut failures = Vec::new();
        for (offset, r) in res.iter().enumerate() {
            let num = 336 + offset;
            let expected_id = format!("P{num:03}");
            assert_eq!(r.id, expected_id, "out-of-order ID at offset {offset}");
            let expected_cat = if num <= 352 { CAT27 } else { CAT28 };
            assert_eq!(r.category, expected_cat, "category mismatch for {}", r.id);
            if !r.passed {
                failures.push(format!("{} ({}) -> {}", r.id, r.title, r.metric_summary));
            }
        }
        assert!(
            failures.is_empty(),
            "Failed use cases ({}/33):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }
}

