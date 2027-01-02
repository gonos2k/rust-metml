//! Categories 33 & 34 (`P436`..=`P468`):
//! - 33. 위상데이터분석(TDA)·그래프신호·변분베이지안·시계열분해·공정성ML (`P436`..=`P452`)
//! - 34. 테스트타임컴퓨트·뉴로심볼릭·메카니스틱해석·강건성검증·연속학습 (`P453`..=`P468`)

use super::UseCaseResult;
use core::f64::consts::PI;
use metml_nn::{
    belief_propagation_tree_chain, betti_curve_1d, burg_ar_psd_estimate,
    canonical_correlation_cca, causal_activation_patching_effect, chow_liu_tree_structure,
    classical_mds_and_isomap_1d, clifford_ga3_rotor_rotate, cql_conservative_q_loss,
    cusum_and_bocpd_changepoint, dynamic_mode_decomposition_dmd, egnn_equivariant_layer_3d,
    ewc_continual_learning_demo, fastica_symmetric_2ch, holt_winters_additive_forecast,
    hypernetwork_conditioned_linear, ibp_certified_linf_margin, kirchenbauer_watermark_score,
    laplace_logistic_evidence_bic, mondrian_group_conformal_intervals,
    orpo_reference_free_loss_and_grad, prm_best_of_n_step_verify,
    randomized_smoothing_certified_l2_radius, rvq_residual_vector_quantize,
    sac_maxent_backup_and_alpha_step, sindy_discover_ode, singular_spectrum_analysis_ssa,
    sparse_autoencoder_topk_step, temperature_scaling_and_ece, test_time_training_fast_weights_adapt,
    tweedie_denoising_score_step, variational_bayes_linear_regression,
    vietoris_rips_persistence_0d_1d,
};

const CAT33: &str = "33. 위상데이터분석(TDA)·그래프신호·변분베이지안·시계열분해·공정성ML";
const CAT34: &str = "34. 테스트타임컴퓨트·뉴로심볼릭·메카니스틱해석·강건성검증·연속학습";

#[inline]
fn max_nan(it: impl IntoIterator<Item = f64>) -> f64 {
    super::max_nan_f64(it)
}

pub fn run_p436_to_p468() -> Vec<UseCaseResult> {
    vec![
        p436_vietoris_rips_typhoon_eyewall_persistent_homology(),
        p437_betti_curve_multiscale_blocking_vortex_topology(),
        p438_ssa_hankel_svd_climate_trend_seasonality_extraction(),
        p439_burg_maximum_entropy_ar_enso_spectral_peak(),
        p440_exact_dmd_koopman_vortex_shedding_modes(),
        p441_sindy_stlsq_sparse_nonlinear_oscillator_discovery(),
        p442_variational_bayes_cavi_air_quality_regression(),
        p443_laplace_marginal_likelihood_occam_model_selection(),
        p444_belief_propagation_sum_product_rain_chain_exact(),
        p445_chow_liu_mutual_information_aws_dependence_tree(),
        p446_cusum_and_bocpd_sensor_regime_shift_detection(),
        p447_holt_winters_triple_smoothing_diurnal_warming_forecast(),
        p448_mds_vs_geodesic_isomap_curved_front_manifold(),
        p449_canonical_correlation_cca_sst_slp_teleconnection(),
        p450_fastica_blind_separation_thunder_vs_wind_hum(),
        p451_temperature_scaling_overconfident_rain_ece(),
        p452_mondrian_group_conformal_coastal_mountain_fairness(),
        p453_topk_sparse_autoencoder_superposition_dictionary(),
        p454_causal_activation_patching_warning_circuit(),
        p455_ibp_certified_linf_robust_severe_storm_mlp(),
        p456_randomized_smoothing_certified_l2_radius_bound(),
        p457_ewc_continual_learning_monsoon_to_blizzard(),
        p458_hypernetwork_terrain_conditioned_operator(),
        p459_test_time_training_fast_weights_regime_shift(),
        p460_prm_best_of_n_stepwise_physics_reasoning_verify(),
        p461_orpo_reference_free_odds_ratio_preference_step(),
        p462_sac_maxent_soft_bellman_and_auto_temperature(),
        p463_cql_conservative_offline_rl_ood_suppression(),
        p464_egnn_e3_equivariant_3d_cloud_droplet_graph(),
        p465_clifford_ga3_rotor_3d_wind_vector_rotation(),
        p466_rvq_multistage_residual_vector_quantization(),
        p467_tweedie_posterior_mean_single_step_denoising(),
        p468_kirchenbauer_greenlist_llm_bulletin_watermark(),
    ]
}

// ============================================================================
// Category 33: TDA, Spectral Time-Series, Variational Bayes & Fair Conformal ML
// ============================================================================

fn p436_vietoris_rips_typhoon_eyewall_persistent_homology() -> UseCaseResult {
    // 16 cloud-top points sampled around a radius-10 km typhoon eyewall ring vs a filled solid cluster
    let ring: Vec<(f64, f64)> = (0..16)
        .map(|k| {
            let th = 2.0 * PI * (k as f64) / 16.0;
            let r = 10.0 + 0.25 * ((k * 3) as f64).sin();
            (r * th.cos(), r * th.sin())
        })
        .collect();
    let (_, h1_ring) = vietoris_rips_persistence_0d_1d(&ring, 22.0).unwrap();
    let max_ring_life = max_nan(h1_ring.iter().map(|&(b, d)| d - b));

    let blob: Vec<(f64, f64)> = (0..16)
        .map(|k| ((k % 4) as f64 * 1.5, (k / 4) as f64 * 1.5))
        .collect();
    let (_, h1_blob) = vietoris_rips_persistence_0d_1d(&blob, 22.0).unwrap();
    let max_blob_life = max_nan(h1_blob.iter().map(|&(b, d)| d - b));

    let ok = max_ring_life > 10.0 && max_blob_life < 2.0;
    UseCaseResult::new(
        "P436",
        CAT33,
        "Vietoris-Rips 0D/1D 지속성 호몰로지(Z₂ 경계행렬 축소) 태풍 눈벽 고리 위상 루프(H₁) 검출",
        ok,
        format!("태풍 눈벽 H₁ 최대수명={max_ring_life:.2}km vs 단봉 구름군 H₁={max_blob_life:.2}km"),
    )
}

fn p437_betti_curve_multiscale_blocking_vortex_topology() -> UseCaseResult {
    let ring: Vec<(f64, f64)> = (0..12)
        .map(|k| {
            let th = 2.0 * PI * (k as f64) / 12.0;
            (8.0 * th.cos(), 8.0 * th.sin())
        })
        .collect();
    let (h0, h1) = vietoris_rips_persistence_0d_1d(&ring, 18.0).unwrap();
    let radii = [1.0, 5.0, 9.0, 17.5];
    let b0 = betti_curve_1d(&h0, &radii).unwrap();
    let b1 = betti_curve_1d(&h1, &radii).unwrap();
    // At r=1.0 edges haven't merged (many H0 bars alive, H1=0); at r=9.0 chordal ring forms 1 H1 loop; at r=17.5 loop fills!
    let ok = b0[0] >= 10 && b1[0] == 0 && b1[2] >= 1 && b1[3] == 0;
    UseCaseResult::new(
        "P437",
        CAT33,
        "다중 스케일 베티 곡선(Betti Curve β₀/β₁) 여과 반경별 블로킹 소용돌이 연결·루프 전이 진단",
        ok,
        format!("반경 [1,5,9,17.5]km: β₀={b0:?}, β₁={b1:?}"),
    )
}

fn p438_ssa_hankel_svd_climate_trend_seasonality_extraction() -> UseCaseResult {
    let n = 48usize;
    let clean: Vec<f64> = (0..n)
        .map(|t| 0.08 * (t as f64) + 2.5 * (2.0 * PI * (t as f64) / 12.0).sin())
        .collect();
    let noisy: Vec<f64> = clean
        .iter()
        .enumerate()
        .map(|(t, &v)| v + 0.65 * ((t as f64 * 2.7).cos() - 0.5 * (t as f64 * 4.3).sin()))
        .collect();
    // Top 3 singular components (1 trend + 2 seasonal quadrature modes) reconstruct clean signal!
    let (rec, svals) = singular_spectrum_analysis_ssa(&noisy, 16, &[0, 1, 2]).unwrap();
    let rmse_in = (noisy.iter().zip(&clean).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n as f64).sqrt();
    let rmse_ssa = (rec.iter().zip(&clean).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n as f64).sqrt();
    let ok = rmse_ssa < rmse_in * 0.45 && svals[0] > svals[3] * 2.5;
    UseCaseResult::new(
        "P438",
        CAT33,
        "특이 스펙트럼 분석(SSA, 한켈 궤적 SVD + 역대각 평균) 온난화 추세·연주기 신호 복원",
        ok,
        format!("잡음 RMSE={rmse_in:.3}K -> 상위 3모드 SSA 복원 RMSE={rmse_ssa:.3}K (σ₀={:.1})", svals[0]),
    )
}

fn p439_burg_maximum_entropy_ar_enso_spectral_peak() -> UseCaseResult {
    // True frequency f0 = 0.125 cycles/sample (8-sample period) in short 40-point record
    let f_true = 0.125_f64;
    let series: Vec<f64> = (0..40)
        .map(|t| {
            2.0 * (2.0 * PI * f_true * t as f64).cos()
                + 0.15 * ((t as f64 * 1.7).sin())
        })
        .collect();
    let freqs: Vec<f64> = (1..50).map(|k| k as f64 * 0.01).collect(); // 0.01..0.49
    let (ar, var_e, psd) = burg_ar_psd_estimate(&series, 4, &freqs).unwrap();
    let (peak_idx, &peak_psd) = psd
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let f_est = freqs[peak_idx];
    let mean_psd = psd.iter().sum::<f64>() / (psd.len() as f64);
    let ok = (f_est - f_true).abs() <= 0.015
        && var_e.is_finite()
        && peak_psd > mean_psd * 8.0
        && ar.len() == 4;
    UseCaseResult::new(
        "P439",
        CAT33,
        "Burg 최대엔트로피 격자 AR(4) 스펙트럼 추정 기반 단기 기후 진동 주 주파수 초고해상도 식별",
        ok,
        format!("추정 피크 주파수={f_est:.3} cyc/step (참값 {f_true:.3}), 피크/평균 PSD 비={:.1}x", peak_psd / mean_psd),
    )
}

fn p440_exact_dmd_koopman_vortex_shedding_modes() -> UseCaseResult {
    // Damped oscillatory 2-mode spatiotemporal snapshots x(s, t) with lambda = 0.96 * exp(±i * 0.35)
    let (n_space, n_snaps) = (16usize, 20usize);
    let r_decay = 0.96_f64;
    let omega = 0.35_f64;
    let mut snaps = vec![0.0_f64; n_space * n_snaps];
    for t in 0..n_snaps {
        let env = r_decay.powi(t as i32);
        let ct = (omega * t as f64).cos();
        let st = (omega * t as f64).sin();
        for s in 0..n_space {
            let xs = s as f64 / n_space as f64;
            let val = env * ((2.0 * PI * xs).sin() * ct + (2.0 * PI * xs).cos() * st);
            snaps[t * n_space + s] = val; // col-major: column t has length n_space!
        }
    }
    let (eigs, rmse) = dynamic_mode_decomposition_dmd(n_space, n_snaps, &snaps, 2).unwrap();
    let target_re = r_decay * omega.cos();
    let target_im = r_decay * omega.sin();
    let eig_err = ((eigs[0].0 - target_re).powi(2) + (eigs[0].1.abs() - target_im).powi(2)).sqrt();
    let ok = eig_err < 1e-10 && rmse < 1e-10;
    UseCaseResult::new(
        "P440",
        CAT33,
        "동적 모드 분해(Exact DMD) 시공간 와도 스냅샷 쿠프만 복소 고유값(감쇠율·진동수) 정확 복원",
        ok,
        format!("DMD 고유값={:.4}±{:.4}i (오차={eig_err:.2e}), 1-step 복원 RMSE={rmse:.2e}", eigs[0].0, eigs[0].1.abs()),
    )
}

fn p441_sindy_stlsq_sparse_nonlinear_oscillator_discovery() -> UseCaseResult {
    // True 2D ODE: dx0/dt = -0.5 * x0 + 2.0 * x1, dx1/dt = -2.0 * x0 - 0.5 * x1
    let n = 50usize;
    let mut states = Vec::with_capacity(2 * n);
    let mut derivs = Vec::with_capacity(2 * n);
    for k in 0..n {
        let t = k as f64 * 0.08;
        let x0 = (-0.5 * t).exp() * (2.0 * t).cos();
        let x1 = -(-0.5 * t).exp() * (2.0 * t).sin();
        states.push(x0);
        states.push(x1);
        derivs.push(-0.5 * x0 + 2.0 * x1);
        derivs.push(-2.0 * x0 - 0.5 * x1);
    }
    // Monomial library for d=2, deg=2: [1, x0, x1, x0^2, x0*x1, x1^2] (6 terms)
    let coeffs = sindy_discover_ode(n, 2, &states, &derivs, 2, 0.15, 1e-8).unwrap();
    let nnz0 = coeffs[0].iter().filter(|&&c| c.abs() > 1e-6).count();
    let nnz1 = coeffs[1].iter().filter(|&&c| c.abs() > 1e-6).count();
    let err = (coeffs[0][1] - (-0.5)).abs()
        + (coeffs[0][2] - 2.0).abs()
        + (coeffs[1][1] - (-2.0)).abs()
        + (coeffs[1][2] - (-0.5)).abs();
    let ok = nnz0 == 2 && nnz1 == 2 && err < 1e-4;
    UseCaseResult::new(
        "P441",
        CAT33,
        "SINDy 순차 임계 최소제곱(STLSQ) 2차 다항 후보군 중 감쇠 진동자 지배 미분방정식 희소 발견",
        ok,
        format!("발견 비영 항 수=({nnz0},{nnz1})/6개, 계수 합산오차={err:.2e}"),
    )
}

fn p442_variational_bayes_cavi_air_quality_regression() -> UseCaseResult {
    // True weights w = [2.5, -1.5, 0.0] over 36 samples with noise std ~ 0.1
    let (n, d) = (36usize, 3usize);
    let mut x = Vec::with_capacity(n * d);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let x0 = ((i as f64) * 0.37).sin();
        let x1 = ((i as f64) * 0.61).cos();
        let x2 = ((i as f64) * 1.13).sin() * 0.8;
        let noise = 0.08 * ((i as f64 * 2.3).cos());
        x.extend_from_slice(&[x0, x1, x2]);
        y.push(2.5 * x0 - 1.5 * x1 + noise);
    }
    let (w_mean, w_var, beta_prec, elbo) =
        variational_bayes_linear_regression(n, d, &x, &y, 40).unwrap();
    let w_err = (w_mean[0] - 2.5).abs() + (w_mean[1] + 1.5).abs() + w_mean[2].abs();
    let ok = w_err < 0.25 && w_var.iter().all(|&v| v > 0.0 && v < 0.1) && beta_prec > 20.0 && elbo.is_finite();
    UseCaseResult::new(
        "P442",
        CAT33,
        "평균장 변분 베이지안(CAVI) 선형회귀 사후평균·불확실성 분산·잡음정밀도 및 ELBO 추론",
        ok,
        format!("사후평균 w=[{:.2},{:.2},{:.2}], 잡음정밀도 E[β]={beta_prec:.1}, ELBO={elbo:.2}", w_mean[0], w_mean[1], w_mean[2]),
    )
}

fn p443_laplace_marginal_likelihood_occam_model_selection() -> UseCaseResult {
    // 1D true signal y = 1(x0 > 0); compare compact 1-feature model vs overparameterized 6-feature noise model
    let n = 32usize;
    let mut x1 = Vec::with_capacity(n);
    let mut x6 = Vec::with_capacity(n * 6);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let z = (i as f64 - 15.5) * 0.25;
        x1.push(z);
        x6.push(z);
        for k in 1..6 {
            x6.push(((i * (k + 3)) as f64 * 1.1).sin());
        }
        y.push(if z > 0.0 { 1.0 } else { 0.0 });
    }
    let (_, ev_1d, bic_1d) = laplace_logistic_evidence_bic(n, 1, &x1, &y, 0.5).unwrap();
    let (_, ev_6d, bic_6d) = laplace_logistic_evidence_bic(n, 6, &x6, &y, 0.5).unwrap();
    // Laplace marginal log-evidence is HIGHER (and BIC is LOWER) for parsimonious 1D model!
    let ok = ev_1d > ev_6d && bic_1d < bic_6d;
    UseCaseResult::new(
        "P443",
        CAT33,
        "라플라스 근사 로그 주변우도(Marginal Evidence) 및 BIC 오컴의 면도날 과적합 모형 기각",
        ok,
        format!("간결 1D logE={ev_1d:.2}(BIC={bic_1d:.1}) > 과잉 6D logE={ev_6d:.2}(BIC={bic_6d:.1})"),
    )
}

fn p444_belief_propagation_sum_product_rain_chain_exact() -> UseCaseResult {
    let unary = [[0.85, 0.15], [0.50, 0.50], [0.45, 0.55], [0.10, 0.90]];
    let pair = [[2.5, 0.4, 0.4, 2.5]; 3]; // spatial rain persistence coupling
    let marg = belief_propagation_tree_chain(&unary, &pair).unwrap();
    // Exact brute-force enumeration over 2^4 = 16 states
    let mut brute = [[0.0_f64; 2]; 4];
    let mut z_tot = 0.0_f64;
    for mask in 0..16usize {
        let s = [mask & 1, (mask >> 1) & 1, (mask >> 2) & 1, (mask >> 3) & 1];
        let mut w = 1.0_f64;
        for i in 0..4 {
            w *= unary[i][s[i]];
        }
        for i in 0..3 {
            w *= pair[i][s[i] * 2 + s[i + 1]];
        }
        z_tot += w;
        for i in 0..4 {
            brute[i][s[i]] += w;
        }
    }
    let max_err = max_nan((0..4).flat_map(|i| {
        let b0 = brute[i][0] / z_tot;
        let b1 = brute[i][1] / z_tot;
        [(marg[i][0] - b0).abs(), (marg[i][1] - b1).abs()]
    }));
    let ok = max_err < 1e-13 && marg[0][0] > 0.7 && marg[3][1] > 0.7;
    UseCaseResult::new(
        "P444",
        CAT33,
        "사슬 마르코프 확률장 Sum-Product 신뢰전파(Belief Propagation) 전수 열거 대비 기계정밀도 주변확률",
        ok,
        format!("전수 2⁴ 상태합 대비 최대오차={max_err:.2e}, P(비|역0)={:.3}, P(비|역3)={:.3}", marg[0][1], marg[3][1]),
    )
}

fn p445_chow_liu_mutual_information_aws_dependence_tree() -> UseCaseResult {
    // True generative chain 0 -> 1 -> 2 -> 3 with 90% copy fidelity across 120 storm episodes
    let (n_samples, n_vars) = (120usize, 4usize);
    let mut table = Vec::with_capacity(n_samples * n_vars);
    for t in 0..n_samples {
        let x0 = u8::from((t * 7 + 3) % 11 >= 5);
        let x1 = if t % 10 == 0 { 1 - x0 } else { x0 };
        let x2 = if (t + 3) % 10 == 0 { 1 - x1 } else { x1 };
        let x3 = if (t + 6) % 10 == 0 { 1 - x2 } else { x2 };
        table.extend_from_slice(&[x0, x1, x2, x3]);
    }
    let (edges, total_mi) = chow_liu_tree_structure(n_samples, n_vars, &table).unwrap();
    let has_edge = |a: usize, b: usize| {
        edges
            .iter()
            .any(|&(u, v, _)| (u == a && v == b) || (u == b && v == a))
    };
    let ok = edges.len() == 3 && has_edge(0, 1) && has_edge(1, 2) && has_edge(2, 3) && total_mi > 0.5;
    UseCaseResult::new(
        "P445",
        CAT33,
        "Chow-Liu 최대 상호정보량 생성트리 기반 다지점 AWS 강수경보 공간 전파 체인(0-1-2-3) 복원",
        ok,
        format!("복원 간선 수={}개(0-1, 1-2, 2-3 정확 복원), 총 상호정보량={total_mi:.3} nats", edges.len()),
    )
}

fn p446_cusum_and_bocpd_sensor_regime_shift_detection() -> UseCaseResult {
    // Mean jumps from 0.0 to +4.0 at t = 25 over 50 observations
    let series: Vec<f64> = (0..50)
        .map(|t| {
            let base = if t < 25 { 0.0 } else { 4.0 };
            base + 0.25 * ((t as f64 * 1.9).sin())
        })
        .collect();
    let (alarms, cp_probs) = cusum_and_bocpd_changepoint(&series, 25.0, 2.5).unwrap();
    let peak_cp_near_25 = max_nan(cp_probs[25..28].iter().copied());
    let quiet_cp = max_nan(cp_probs[10..24].iter().copied());
    let ok = !alarms.is_empty()
        && alarms.iter().any(|&idx| (25..=32).contains(&idx))
        && peak_cp_near_25 > quiet_cp * 3.0;
    UseCaseResult::new(
        "P446",
        CAT33,
        "Page CUSUM + Adams-MacKay 베이지안 온라인 변화점 탐지(BOCPD) 기상센서 급변(t=25) 동시 포착",
        ok,
        format!("CUSUM 최초경보 t={}, BOCPD 변화확률 피크={peak_cp_near_25:.3} (평온구간 {quiet_cp:.3})", alarms[0]),
    )
}

fn p447_holt_winters_triple_smoothing_diurnal_warming_forecast() -> UseCaseResult {
    let season = [-3.0_f64, -1.5, 2.5, 4.0, 0.5, -2.5];
    let history: Vec<f64> = (0..36)
        .map(|t| 15.0 + 0.12 * (t as f64) + season[t % 6])
        .collect();
    let truth_next6: Vec<f64> = (36..42)
        .map(|t| 15.0 + 0.12 * (t as f64) + season[t % 6])
        .collect();
    let fcst = holt_winters_additive_forecast(&history, 6, 0.45, 0.25, 0.45, 6).unwrap();
    let rmse = (fcst
        .iter()
        .zip(&truth_next6)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / 6.0)
        .sqrt();
    let ok = rmse < 0.25;
    UseCaseResult::new(
        "P447",
        CAT33,
        "가법 Holt-Winters 삼중 지수평활 기반 추세 상승 + 6시간 주기 일변화 기온 다단계 예측",
        ok,
        format!("6스텝 예측 RMSE={rmse:.4} K (추세+일변화 위상 정확 추적)"),
    )
}

fn p448_mds_vs_geodesic_isomap_curved_front_manifold() -> UseCaseResult {
    // 16-point spiral occluded front (theta in [0, 1.75 * pi]): Euclidean 1D MDS folds back, Geodesic Isomap unrolls monotonically!
    let n = 16usize;
    let mut pts = Vec::with_capacity(n * 2);
    for i in 0..n {
        let th = 1.75 * PI * (i as f64) / ((n - 1) as f64);
        let r = 1.0 + 0.35 * th;
        pts.push(r * th.cos());
        pts.push(r * th.sin());
    }
    let (mds_1d, iso_1d) = classical_mds_and_isomap_1d(n, 2, &pts, 2).unwrap();
    let iso_mono = iso_1d.windows(2).all(|w| w[1] > w[0]) || iso_1d.windows(2).all(|w| w[1] < w[0]);
    let mds_mono = mds_1d.windows(2).all(|w| w[1] > w[0]) || mds_1d.windows(2).all(|w| w[1] < w[0]);
    let ok = iso_mono && !mds_mono;
    UseCaseResult::new(
        "P448",
        CAT33,
        "측지선 다양체 학습 Isomap(k-NN 최단경로 + 이중중심화) 굴곡 전선 내재 1차원 파라미터 단조 복원",
        ok,
        format!("나선형 폐색전선 단조 복원: Isomap={iso_mono} vs 유클리드 MDS={mds_mono}"),
    )
}

fn p449_canonical_correlation_cca_sst_slp_teleconnection() -> UseCaseResult {
    let n = 40usize;
    let mut x_sst = Vec::with_capacity(n * 2);
    let mut y_slp = Vec::with_capacity(n * 2);
    for t in 0..n {
        let enso = ((t as f64) * 0.31).sin();
        let n1 = ((t as f64) * 1.17).cos();
        let n2 = ((t as f64) * 1.73).sin();
        x_sst.extend_from_slice(&[1.5 * enso + 0.2 * n1, 0.8 * n1]);
        y_slp.extend_from_slice(&[0.7 * n2, -1.4 * enso + 0.15 * n2]);
    }
    let (rho, wx, wy) = canonical_correlation_cca(n, 2, &x_sst, 2, &y_slp, 1e-4).unwrap();
    let ok = rho > 0.92 && wx.len() == 2 && wy.len() == 2;
    UseCaseResult::new(
        "P449",
        CAT33,
        "정칙화 정준상관분석(CCA) 적도 해수면온도(SST)와 동아시아 해면기압(SLP) 간 최대 원격상관 추출",
        ok,
        format!("제1 정준상관계수 ρ₁={rho:.4} (>0.92 강한 결합 모드 검출)"),
    )
}

fn p450_fastica_blind_separation_thunder_vs_wind_hum() -> UseCaseResult {
    let n = 128usize;
    // Source 1: super-Gaussian impulsive thunder clap train; Source 2: sub-Gaussian sawtooth/square wind hum
    let s1: Vec<f64> = (0..n)
        .map(|t| ((2.0 * PI * t as f64 / 16.0).sin()).powi(5))
        .collect();
    let s2: Vec<f64> = (0..n)
        .map(|t| if (t / 11) % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let mut mixed = vec![0.0_f64; 2 * n];
    for t in 0..n {
        mixed[t] = 0.8 * s1[t] + 0.6 * s2[t];
        mixed[n + t] = -0.5 * s1[t] + 0.85 * s2[t];
    }
    let (_, sep) = fastica_symmetric_2ch(&mixed, 120).unwrap();
    let abs_corr = |a: &[f64], b: &[f64]| -> f64 {
        let ma = a.iter().sum::<f64>() / a.len() as f64;
        let mb = b.iter().sum::<f64>() / b.len() as f64;
        let num: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
        let da = a.iter().map(|x| (x - ma).powi(2)).sum::<f64>().sqrt();
        let db = b.iter().map(|y| (y - mb).powi(2)).sum::<f64>().sqrt();
        (num / (da * db)).abs()
    };
    let c0 = &sep[..n];
    let c1 = &sep[n..];
    let match_a = abs_corr(c0, &s1).min(abs_corr(c1, &s2));
    let match_b = abs_corr(c0, &s2).min(abs_corr(c1, &s1));
    let best_min_corr = match_a.max(match_b);
    let ok = best_min_corr > 0.90;
    UseCaseResult::new(
        "P450",
        CAT33,
        "대칭 고정점 독립성분분석(FastICA) 혼합 음향으로부터 천둥 충격파·배경 풍잡음 블라인드 분리",
        ok,
        format!("분리 2채널-원음 최소 절대 상관계수={best_min_corr:.4} (>0.90 고순도 분리)"),
    )
}

fn p451_temperature_scaling_overconfident_rain_ece() -> UseCaseResult {
    // Overconfident logits multiplied by 4x relative to true calibrated log-odds -> T_opt ~ 4 reduces ECE sharply!
    let mut logits = Vec::with_capacity(80);
    let mut labels = Vec::with_capacity(80);
    for i in 0..80 {
        let true_logit = -1.5 + 3.0 * (i as f64) / 79.0;
        let p_true = 1.0 / (1.0 + (-true_logit).exp());
        // Deterministic stratified realization matching p_true on average
        let u = ((i * 37 + 11) % 80) as f64 / 80.0;
        labels.push(u8::from(u < p_true));
        logits.push(4.2 * true_logit);
    }
    let (t_opt, ece_before, ece_after) = temperature_scaling_and_ece(&logits, &labels, 8).unwrap();
    let ok = t_opt > 1.8 && ece_after < ece_before * 0.65;
    UseCaseResult::new(
        "P451",
        CAT33,
        "Temperature Scaling 사후 확률 보정을 통한 과신(Overconfident) 호우 로짓 ECE 보정오차 감축",
        ok,
        format!("최적 온도 T*={t_opt:.2} (>1.0 과신 완화), ECE: {ece_before:.4} -> {ece_after:.4}"),
    )
}

fn p452_mondrian_group_conformal_coastal_mountain_fairness() -> UseCaseResult {
    // Group 0 (coastal): small noise ±0.3 K; Group 1 (mountain): heteroscedastic large noise ±2.4 K
    let mut cal_p = Vec::new();
    let mut cal_y = Vec::new();
    let mut cal_g = Vec::new();
    for i in 0..40 {
        let base = 20.0;
        let e0 = 0.3 * (((i * 7 + 1) % 10) as f64 / 5.0 - 1.0);
        cal_p.push(base);
        cal_y.push(base + e0);
        cal_g.push(0);
        let e1 = 2.4 * (((i * 7 + 1) % 10) as f64 / 5.0 - 1.0);
        cal_p.push(base);
        cal_y.push(base + e1);
        cal_g.push(1);
    }
    let (qs, ivs) = mondrian_group_conformal_intervals(
        &cal_p,
        &cal_y,
        &cal_g,
        &[18.0, 18.0],
        &[0, 1],
        2,
        0.10,
    )
    .unwrap();
    let width_coastal = ivs[0].1 - ivs[0].0;
    let width_mountain = ivs[1].1 - ivs[1].0;
    let ok = qs[1] > qs[0] * 5.0 && width_coastal < 0.7 && width_mountain > 3.5;
    UseCaseResult::new(
        "P452",
        CAT33,
        "집단 조건부 Mondrian Conformal Prediction 해안·산악 이분산 권역별 맞춤형 공정 신뢰구간 산출",
        ok,
        format!("90% 예측구간 폭: 해안={width_coastal:.2}K vs 고변동 산악={width_mountain:.2}K (권역별 보장)"),
    )
}

// ============================================================================
// Category 34: Mechanistic Interp, Certified Robustness, Continual & TTT Frontier
// ============================================================================

fn p453_topk_sparse_autoencoder_superposition_dictionary() -> UseCaseResult {
    // 24 activation vectors generated as sparse 2-hot combinations of 6 dictionary directions in R^4
    let (n, d_in, d_dict) = (24usize, 4usize, 6usize);
    let dirs: [[f64; 4]; 6] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.707, 0.707, 0.0, 0.0],
        [0.0, 0.0, 0.707, 0.707],
    ];
    let mut acts = Vec::with_capacity(n * d_in);
    for i in 0..n {
        let a = dirs[i % 6];
        let b = dirs[(i + 2) % 6];
        for c in 0..4 {
            acts.push(1.2 * a[c] + 0.6 * b[c]);
        }
    }
    let (mse0, mse1, l0) =
        sparse_autoencoder_topk_step(n, d_in, d_dict, &acts, 2, 140, 0.08, 453).unwrap();
    let ok = mse1 < mse0 * 0.25 && l0 <= 2.0 + 1e-9 && l0 > 0.5;
    UseCaseResult::new(
        "P453",
        CAT34,
        "메카니스틱 해석 Top-K(k=2) 희소 오토인코더(SAE) 중첩 은닉표현 과완전 사전 분해",
        ok,
        format!("재구성 MSE: {mse0:.4} -> {mse1:.4}, 평균 활성 특징 수 L₀={l0:.2} (≤2)"),
    )
}

fn p454_causal_activation_patching_warning_circuit() -> UseCaseResult {
    let clean = [0.2_f64, 0.1, 3.8, -0.1, 0.3]; // unit #2 carries typhoon warning trigger!
    let corrupt = [0.18_f64, 0.12, -0.2, -0.08, 0.28];
    let readout = [0.4_f64, -0.3, 1.5, 0.2, 0.1];
    let (dom_idx, effects) =
        causal_activation_patching_effect(&clean, &corrupt, &readout).unwrap();
    let sum_ie: f64 = effects.iter().sum();
    let total_diff: f64 = clean
        .iter()
        .zip(&corrupt)
        .zip(&readout)
        .map(|((&c, &r), &w)| (c - r) * w)
        .sum();
    let ok = dom_idx == 2 && (sum_ie - total_diff).abs() < 1e-12 && effects[2] > 5.5;
    UseCaseResult::new(
        "P454",
        CAT34,
        "인과 활성 패칭(Causal Activation Patching) 정상·오염 문맥 대조 핵심 경보 회로 뉴런(#2) 특정",
        ok,
        format!("지배 뉴런=#{dom_idx}(간접효과={:.2}), 전체 로짓차 가법 보존 오차={:.2e}", effects[dom_idx], (sum_ie - total_diff).abs()),
    )
}

fn p455_ibp_certified_linf_robust_severe_storm_mlp() -> UseCaseResult {
    // 2-input -> 3-hidden -> 2-class storm classifier certified at eps = 0.15, uncertified at huge eps = 2.0
    let x0 = [1.0_f64, 1.0];
    let w1 = [1.0, 0.5, 0.5, 1.0, -1.0, -1.0]; // neuron 2 activates only when x drops negative!
    let b1 = [0.1, 0.1, 0.2];
    let w2 = [1.2, 1.0, -0.5, -0.8, -0.6, 2.0]; // neuron 2 strongly favors class 1 when triggered
    let b2 = [0.2, -0.2];
    let (margin_safe, cert_safe) =
        ibp_certified_linf_margin(&x0, 0.15, &w1, &b1, 3, &w2, &b2, 0).unwrap();
    let (margin_wide, cert_wide) =
        ibp_certified_linf_margin(&x0, 2.0, &w1, &b1, 3, &w2, &b2, 0).unwrap();
    let ok = cert_safe && margin_safe > 1.0 && !cert_wide && margin_wide < 0.0;
    UseCaseResult::new(
        "P455",
        CAT34,
        "구간 경계 전파(IBP) L_∞ 섭동(ε=0.15) 하 2층 ReLU 악기상 분류기 최악 로짓 마진 양수 인증",
        ok,
        format!("ε=0.15 인증마진=+{margin_safe:.3}(인증={cert_safe}) vs ε=2.0 마진={margin_wide:.3}(인증={cert_wide})"),
    )
}

fn p456_randomized_smoothing_certified_l2_radius_bound() -> UseCaseResult {
    // At p_A = 0.977249868, Phi^{-1}(p_A) = 2.0 -> with sigma = 0.50, certified L2 radius R = 1.0!
    let r_cert = randomized_smoothing_certified_l2_radius(0.977_249_868, 0.50).unwrap();
    let r_zero = randomized_smoothing_certified_l2_radius(0.45, 0.50).unwrap();
    let ok = (r_cert - 1.0).abs() < 1e-4 && r_zero == 0.0;
    UseCaseResult::new(
        "P456",
        CAT34,
        "확률적 평활화(Randomized Smoothing, σ=0.5) 가우시안 하한확률 기반 인증 L₂ 강건 반경(R=1.0) 산출",
        ok,
        format!("p_A=0.97725 -> 인증 L₂ 반경 R={r_cert:.5} (이론치 1.00000), p_A≤0.5 R={r_zero:.1}"),
    )
}

fn p457_ewc_continual_learning_monsoon_to_blizzard() -> UseCaseResult {
    // Task A (summer monsoon) strongly constrains parameters 0 & 1 (high Fisher); Task B pulls all 4 parameters
    let task_a = [2.0_f64, -1.5, 0.3, 0.2];
    let fisher_a = [40.0_f64, 35.0, 0.2, 0.2];
    let task_b = [-1.0_f64, 1.5, 2.5, -2.0];
    let mask_b = [1.0_f64, 1.0, 1.0, 1.0];
    let (forget_ewc, forget_sgd) =
        ewc_continual_learning_demo(&task_a, &fisher_a, &task_b, &mask_b, 8.0, 80, 0.01).unwrap();
    let ok = forget_ewc < forget_sgd * 0.05;
    UseCaseResult::new(
        "P457",
        CAT34,
        "탄성 가중치 통합(EWC) 피셔 정보 정칙화 기반 여름 장마->겨울 폭설 연속학습 파국적 망각 95% 억제",
        ok,
        format!("Task A 피셔 가중 망각오차: 순진 SGD={forget_sgd:.2} -> EWC={forget_ewc:.4}"),
    )
}

fn p458_hypernetwork_terrain_conditioned_operator() -> UseCaseResult {
    // Context [elevation, land_sea] dynamically flips sign/gain of 2x2 operator mapping wind -> local gust
    let d_ctx = 2usize;
    let (d_in, d_out) = (2usize, 2usize);
    // hyper_w shape (2*2) x 2 = 8
    let hyper_w = [
        1.5, 0.2, // W[0,0]
        0.0, 0.5, // W[0,1]
        0.0, -0.5, // W[1,0]
        1.2, 0.3, // W[1,1]
    ];
    let x_wind = [8.0_f64, 4.0];
    let y_ocean =
        hypernetwork_conditioned_linear(&[0.0, 1.0], d_ctx, &x_wind, d_in, d_out, &hyper_w)
            .unwrap();
    let y_alps =
        hypernetwork_conditioned_linear(&[2.5, 0.0], d_ctx, &x_wind, d_in, d_out, &hyper_w)
            .unwrap();
    let ok = y_alps[0] > y_ocean[0] * 5.0 && y_ocean.iter().all(|v| v.is_finite());
    UseCaseResult::new(
        "P458",
        CAT34,
        "지형·해양 컨텍스트 조건부 하이퍼네트워크(Hypernetwork) 동적 국지 돌풍 변환 가중치 실시간 생성",
        ok,
        format!("해양 돌풍응답=[{:.2},{:.2}] vs 고산지형 응답=[{:.2},{:.2}]", y_ocean[0], y_ocean[1], y_alps[0], y_alps[1]),
    )
}

fn p459_test_time_training_fast_weights_regime_shift() -> UseCaseResult {
    // Pretrained w_init = [0.5, 0.5], but shifted local microclimate follows y = 2.0 * x0 - 1.0 * x1
    let supp_x = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0];
    let supp_y = [2.0, -1.0, 1.0, 5.0];
    let query_x = [1.5, -0.5];
    let query_y = [3.5]; // 2*1.5 - 1*(-0.5) = 3.5
    let (w_ttt, loss_pre, loss_post) = test_time_training_fast_weights_adapt(
        &supp_x,
        &supp_y,
        &query_x,
        &query_y,
        4,
        2,
        &[0.5, 0.5],
        35,
        0.18,
    )
    .unwrap();
    let ok = loss_post < loss_pre * 0.01 && (w_ttt[0] - 2.0).abs() < 0.1;
    UseCaseResult::new(
        "P459",
        CAT34,
        "추론 시점 고속가중치 적응(Test-Time Training, TTT) 분포 이동 국지 미기후 스트림 온라인 보정",
        ok,
        format!("쿼리 MSE: 적응 전 {loss_pre:.3} -> TTT 35스텝 후 {loss_post:.6} (w=[{:.2},{:.2}])", w_ttt[0], w_ttt[1]),
    )
}

fn p460_prm_best_of_n_stepwise_physics_reasoning_verify() -> UseCaseResult {
    // 4 candidate Chain-of-Thought derivations: 2 noisy wrong answers (42) with low mid-step PRM scores, 2 sound derivations (1013)
    let step_scores = vec![
        vec![0.92, 0.08, 0.85], // fatal unit error at step 2 -> ans 42
        vec![0.91, 0.88, 0.94], // clean hydrostatic derivation -> ans 1013
        vec![0.80, 0.12, 0.75], // sign error at step 2 -> ans 42
        vec![0.86, 0.84, 0.89], // clean hypsometric derivation -> ans 1013
    ];
    let answers = [42_i32, 1013, 42, 1013];
    let (best_idx, voted_ans, geom_score) =
        prm_best_of_n_step_verify(&step_scores, &answers).unwrap();
    let ok = best_idx == 1 && voted_ans == 1013 && geom_score > 0.90;
    UseCaseResult::new(
        "P460",
        CAT34,
        "단계별 과정 보상 모델(PRM Best-of-N) 물리 유도 중간단계 오류 사슬 기각 및 가중 다수결 검증",
        ok,
        format!("최우수 추론사슬=#{best_idx}(기하평균 점수={geom_score:.3}), PRM 합의 정답={voted_ans} hPa"),
    )
}

fn p461_orpo_reference_free_odds_ratio_preference_step() -> UseCaseResult {
    let mut lp_w = [-1.4_f64, -1.2];
    let mut lp_l = [-1.3_f64, -1.1]; // initially losing response has higher log-prob!
    let (loss0, _, _) = orpo_reference_free_loss_and_grad(&lp_w, &lp_l, 0.8).unwrap();
    let mut loss1 = loss0;
    for _ in 0..25 {
        let (_, gw, gl) = orpo_reference_free_loss_and_grad(&lp_w, &lp_l, 0.8).unwrap();
        for i in 0..2 {
            lp_w[i] = (lp_w[i] - 0.12 * gw[i]).min(-1e-4);
            lp_l[i] = (lp_l[i] - 0.12 * gl[i]).min(-1e-4);
        }
        loss1 = orpo_reference_free_loss_and_grad(&lp_w, &lp_l, 0.8).unwrap().0;
    }
    let ok = loss1 < loss0 * 0.4 && lp_w[0] > lp_l[0] && lp_w[1] > lp_l[1];
    UseCaseResult::new(
        "P461",
        CAT34,
        "무참조 오즈비 선호도 최적화(ORPO) 단일 SFT+로그오즈비 손실 감소 및 선호 응답 확률 역전 검증",
        ok,
        format!("ORPO 손실: {loss0:.3} -> {loss1:.3}, 선호/비선호 평균 logP=({:.2} > {:.2})", lp_w[0], lp_l[0]),
    )
}

fn p462_sac_maxent_soft_bellman_and_auto_temperature() -> UseCaseResult {
    // Low-entropy peaky policy [0.92, 0.05, 0.03] below target_entropy = 0.80 -> SAC increases temperature alpha!
    let q1 = [4.2_f64, 3.8, 2.5];
    let q2 = [4.0_f64, 4.1, 2.3];
    let probs = [0.92_f64, 0.05, 0.03];
    let alpha0 = (-1.0_f64).exp();
    let (backup, ent, alpha1) =
        sac_maxent_backup_and_alpha_step(&q1, &q2, &probs, 1.5, 0.99, -1.0, 0.80, 0.25).unwrap();
    let ok = ent < 0.80 && alpha1 > alpha0 && backup.is_finite();
    UseCaseResult::new(
        "P462",
        CAT34,
        "최대 엔트로피 강화학습 SAC 이중 Q 소프트 벨만 백업 및 과소 엔트로피 탐험 온도(α) 자동 상향",
        ok,
        format!("소프트 타깃 y={backup:.3}, 정책 엔트로피 H={ent:.3}<0.80 -> α {alpha0:.3}->{alpha1:.3}"),
    )
}

fn p463_cql_conservative_offline_rl_ood_suppression() -> UseCaseResult {
    // Action 1 is in-dataset (true Bellman target = 2.0), Actions 0 & 2 have inflated OOD Q-values = 5.0!
    let mut q = [5.0_f64, 1.8, 5.0];
    let (l0, _) = cql_conservative_q_loss(&q, 1, 2.0, 1.5).unwrap();
    for _ in 0..45 {
        let (_, g) = cql_conservative_q_loss(&q, 1, 2.0, 1.5).unwrap();
        for i in 0..3 {
            q[i] -= 0.12 * g[i];
        }
    }
    let (l1, _) = cql_conservative_q_loss(&q, 1, 2.0, 1.5).unwrap();
    let ok = l1 < l0 && q[1] > q[0] && q[1] > q[2];
    UseCaseResult::new(
        "P463",
        CAT34,
        "오프라인 강화학습 Conservative Q-Learning(CQL) 미관측 OOD 행동 과대추정 Q값 억제 증명",
        ok,
        format!("과대추정 OOD Q=[5.0,1.8,5.0] -> CQL 보정 후 Q=[{:.2},{:.2},{:.2}] (데이터 행동 #1 우세)", q[0], q[1], q[2]),
    )
}

fn p464_egnn_e3_equivariant_3d_cloud_droplet_graph() -> UseCaseResult {
    let coords = [
        [0.0_f64, 0.0, 0.0],
        [1.2, 0.4, -0.3],
        [-0.5, 1.5, 0.8],
        [0.7, -0.9, 1.1],
    ];
    let scalars = [1.0_f64, 0.5, -0.4, 0.8];
    let (c_out, h_out) = egnn_equivariant_layer_3d(&coords, &scalars, 0.6, 0.4).unwrap();

    // Rotate 90 deg in XY + reflect Z + translate [+5, -3, +2] (full E(3) transformation!)
    let transform = |p: [f64; 3]| -> [f64; 3] { [-p[1] + 5.0, p[0] - 3.0, -p[2] + 2.0] };
    let coords_tf: Vec<[f64; 3]> = coords.iter().copied().map(transform).collect();
    let (c_tf_out, h_tf_out) = egnn_equivariant_layer_3d(&coords_tf, &scalars, 0.6, 0.4).unwrap();

    let coord_err = max_nan((0..4).flat_map(|i| {
        let exp = transform(c_out[i]);
        [
            (exp[0] - c_tf_out[i][0]).abs(),
            (exp[1] - c_tf_out[i][1]).abs(),
            (exp[2] - c_tf_out[i][2]).abs(),
        ]
    }));
    let scalar_err = max_nan(h_out.iter().zip(&h_tf_out).map(|(a, b)| (a - b).abs()));
    let ok = coord_err < 1e-13 && scalar_err < 1e-13;
    UseCaseResult::new(
        "P464",
        CAT34,
        "E(3)-등변 그래프 신경망(EGNN) 3D 구름입자 회전·반사·평행이동 등변성 및 스칼라 불변성 증명",
        ok,
        format!("좌표 E(3) 등변 오차={coord_err:.2e}, 스칼라 특징 불변 오차={scalar_err:.2e}"),
    )
}

fn p465_clifford_ga3_rotor_3d_wind_vector_rotation() -> UseCaseResult {
    // Rotate wind [10, 0, 3] by +90 deg in the XY plane (bivector e1^e2 = [0, 0, 1]) -> [0, 10, 3]
    let v = [10.0_f64, 0.0, 3.0];
    let v_rot = clifford_ga3_rotor_rotate(v, [0.0, 0.0, 1.0], PI / 2.0).unwrap();
    let norm_in = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let norm_out = (v_rot[0] * v_rot[0] + v_rot[1] * v_rot[1] + v_rot[2] * v_rot[2]).sqrt();
    let err = (v_rot[0] - 0.0).abs() + (v_rot[1] - 10.0).abs() + (v_rot[2] - 3.0).abs();
    let ok = err < 1e-12 && (norm_in - norm_out).abs() < 1e-13;
    UseCaseResult::new(
        "P465",
        CAT34,
        "클리포드 기하대수 G(3,0) 이벡터 로터(Rotor R v R̃) 3D 풍속 벡터 회전 및 유클리드 노름 보존",
        ok,
        format!("회전 결과=[{:.3}, {:.3}, {:.3}], 노름 보존 오차={:.2e}", v_rot[0], v_rot[1], v_rot[2], (norm_in - norm_out).abs()),
    )
}

fn p466_rvq_multistage_residual_vector_quantization() -> UseCaseResult {
    let inputs = [2.35_f64, -1.68, -0.92, 3.13, 1.15, 0.48]; // 3 vectors in R^2
    let cb1 = vec![2.0, -1.5, -1.0, 3.0, 1.0, 0.5]; // coarse centroids
    let cb2 = vec![0.3, -0.2, 0.1, 0.15, 0.15, 0.0, -0.1, -0.1]; // fine residual centroids
    let cb3 = vec![0.05, 0.02, -0.02, -0.01, 0.0, -0.02]; // ultra-fine stage 3
    let (codes, _, mses) =
        rvq_residual_vector_quantize(3, 2, &inputs, &[cb1, cb2, cb3]).unwrap();
    let ok = codes.len() == 3 && mses[2] < mses[1] && mses[1] < mses[0] && mses[2] < 5e-4;
    UseCaseResult::new(
        "P466",
        CAT34,
        "3단계 잔차 벡터 양자화(RVQ) 기상 잠재 임베딩 단계별 재구성 오차 엄격 단조 감소 증명",
        ok,
        format!("단계별 MSE: Stage1={:.4} -> Stage2={:.5} -> Stage3={:.6}", mses[0], mses[1], mses[2]),
    )
}

fn p467_tweedie_posterior_mean_single_step_denoising() -> UseCaseResult {
    // True x0 = [3.0, -2.0]; x_t = sqrt(alpha_bar)*x0 + sqrt(1-alpha_bar)*eps; exact score of N(sqrt(a)x0, (1-a)I) at x_t is -eps / sqrt(1-a)!
    let x0 = [3.0_f64, -2.0, 1.5];
    let alpha_bar = 0.36_f64;
    let eps = [0.8_f64, -1.1, 0.4];
    let sa = alpha_bar.sqrt();
    let s1ma = (1.0 - alpha_bar).sqrt();
    let x_noisy: Vec<f64> = x0.iter().zip(&eps).map(|(&x, &e)| sa * x + s1ma * e).collect();
    let exact_score: Vec<f64> = eps.iter().map(|&e| -e / s1ma).collect();
    let x0_hat = tweedie_denoising_score_step(&x_noisy, alpha_bar, &exact_score).unwrap();
    let err = max_nan(x0_hat.iter().zip(&x0).map(|(a, b)| (a - b).abs()));
    let ok = err < 1e-14;
    UseCaseResult::new(
        "P467",
        CAT34,
        "Tweedie 사후평균 디노이징 스코어 공식 확산모형 노이즈 상태로부터 원신호 x₀ 1스텝 정확 복원",
        ok,
        format!("ᾱ=0.36 단일 스텝 Tweedie x̂₀ 복원 최대오차={err:.2e}"),
    )
}

fn p468_kirchenbauer_greenlist_llm_bulletin_watermark() -> UseCaseResult {
    // Construct a 65-token watermarked sequence choosing green tokens under secret_key, vs unwatermarked stream
    let secret = 0x2027_0900_cafe_beef_u64;
    let vocab = 256_u32;
    let gamma = 0.25_f64;
    let mut wm_tokens = vec![7_u32];
    for step in 0..64u32 {
        let prev = *wm_tokens.last().unwrap();
        // Pick the first candidate token that increases green count with key `secret`
        let mut chosen = step % vocab;
        for cand in 0..vocab {
            let (gc, _) = kirchenbauer_watermark_score(&[prev, cand], vocab, gamma, secret).unwrap();
            if gc == 1 {
                chosen = cand;
                break;
            }
        }
        wm_tokens.push(chosen);
    }
    let plain_tokens: Vec<u32> = (0..65).map(|i| (i * 19 + 5) % vocab).collect();
    let (g_wm, z_wm) = kirchenbauer_watermark_score(&wm_tokens, vocab, gamma, secret).unwrap();
    let (_, z_plain) = kirchenbauer_watermark_score(&plain_tokens, vocab, gamma, secret).unwrap();
    let ok = g_wm == 64 && z_wm > 12.0 && z_plain.abs() < 3.5;
    UseCaseResult::new(
        "P468",
        CAT34,
        "Kirchenbauer 그린리스트 통계적 워터마킹 AI 생성 기상특보 고신뢰 z-검정(z>12) 식별",
        ok,
        format!("워터마크 텍스트 z={z_wm:.2}(그린토큰 {g_wm}/64) vs 일반 텍스트 z={z_plain:.2}"),
    )
}
