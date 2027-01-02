//! Use Cases `P269`..=`P300`:
//! - Category 23 (`P269`..=`P288`): High-Order NWP PDEs (WENO5, Rusanov SWE, Crank-Nicolson, FFT Poisson, Arakawa),
//!   Strong-Constraint 4D-Var, ETKF, Lyapunov, SVD EOF, Two-Stream Radiation, QG Omega, EP Flux, Ocean Gyres/Waves, Köhler, FSS & Rank Histogram
//! - Category 24 (`P289`..=`P300`): Multi-Algorithm Cross-Domain Fusion & `P300` Grand Unified 300-Problem Earth-System AI Pipeline

use super::UseCaseResult;
use core::f64::consts::PI;
use metml_core::{
    dinic_max_flow_min_cut, dwt_db4_1d, hungarian_min_cost_assignment, idwt_db4_1d, kruskal_mst,
    Philox4x32,
};
use metml_nn::{
    conformal_prediction_quantile, dp_sgd_clipped_noisy_step, exact_shapley_values,
    flash_attention_tiled_forward, gmm_em_1d, hmm_forward_and_viterbi, kernel_ridge_regression_rbf,
    kmeans_plusplus, particle_filter_smc_1d, prune_2_to_4_structured_matrix, rts_kalman_smoother_1d,
    sinkhorn_optimal_transport, slstm_stabilized_scan, tabular_q_learning_grid, BpeTokenizer,
    DpSgdConfig, FlashAttnConfig, KrrRbfConfig, LinearSsm1D, MetLm, MetLmConfig, PagedKvCache,
    QGridConfig,
};
use metml_tensor::{dlqr_gain_and_riccati, fista_lasso, simplex_lp_maximize};
use metml_weather::{
    arakawa_jacobian_2d_periodic, contingency_verification, crank_nicolson_diffusion_1d,
    eliassen_palm_flux, eof_teleconnection_svd, etkf_ensemble_update, fft_poisson_1d_periodic,
    fractions_skill_score_2d, gravity_wave_dispersion_wavenumber,
    kohler_critical_radius_and_supersat, lorenz63_maximal_lyapunov_exponent,
    lorenz96_4dvar_assimilate, lorenz96_rk4_step, pierson_moskowitz_wave_spectrum,
    qg_omega_vertical_velocity_1d, rossby_haurwitz_wave, rusanov_shallow_water_1d,
    stommel_western_boundary_meridional_velocity, talagrand_rank_histogram,
    thomas_tridiagonal_solve, two_stream_radiative_transfer, weno5_periodic_advect_rk3, LatLonGrid,
    Lorenz96FourDVarConfig, MultiChannelSfno, GRAVITY_G,
};

const CAT23: &str = "23. 고차수치해석·4D-Var·해양파랑·구름에어로졸";
const CAT24: &str = "24. 전지구 알고리즘 총동원 융합·마스터 파이프라인";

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

pub fn run_p269_to_p300() -> Vec<UseCaseResult> {
    vec![
        p269_weno5_ssp_rk3_shock_capturing_front_advection(),
        p270_rusanov_shallow_water_dam_break_gravity_wave(),
        p271_thomas_tridiagonal_implicit_pbl_profile(),
        p272_crank_nicolson_large_courant_unconditional_stability(),
        p273_fft_spectral_poisson_vorticity_streamfunction_inversion(),
        p274_arakawa_jacobian_energy_enstrophy_dual_conservation(),
        p275_lorenz96_40var_chaotic_midlatitude_wave_cascade(),
        p276_lorenz96_strong_constraint_4dvar_adjoint_assimilation(),
        p277_etkf_deterministic_square_root_ensemble_assimilation(),
        p278_benettin_lorenz63_maximal_lyapunov_exponent(),
        p279_svd_eof_pacific_enso_teleconnection_leading_mode(),
        p280_two_stream_cloud_radiative_transfer_energy_budget(),
        p281_qg_omega_equation_upward_synoptic_vertical_motion(),
        p282_eliassen_palm_flux_stratospheric_planetary_wave(),
        p283_stommel_western_boundary_current_kuroshio_intensification(),
        p284_ocean_gravity_wave_newton_raphson_full_dispersion(),
        p285_pierson_moskowitz_sea_spectrum_significant_wave_height(),
        p286_kohler_aerosol_ccn_critical_radius_and_supersaturation(),
        p287_fractions_skill_score_spatial_double_penalty_relief(),
        p288_talagrand_rank_histogram_underdispersed_vs_calibrated(),
        p289_fusion_db4_wavelet_and_fista_compressed_radiosonde(),
        p290_fusion_mst_dinic_and_simplex_disaster_network_dispatch(),
        p291_fusion_arakawa_fft_poisson_and_weno5_vortex_tracer(),
        p292_fusion_hybrid_etkf_4dvar_lorenz96_data_assimilation(),
        p293_fusion_ocean_wave_wbc_and_sea_salt_kohler_activation(),
        p294_fusion_kmeans_gmm_krr_and_conformal_temp_intervals(),
        p295_fusion_hmm_viterbi_smc_particle_and_rts_reanalysis(),
        p296_fusion_weno5_squall_sinkhorn_ot_and_multiscale_fss(),
        p297_fusion_flash_attention_slstm_and_2to4_sparse_hybrid(),
        p298_fusion_q_learning_typhoon_route_and_dlqr_drone_control(),
        p299_fusion_dp_sgd_privacy_and_exact_shapley_audit(),
        p300_metml_v07_grand_unified_300_problem_master_pipeline(),
    ]
}

// ============================================================================
// Category 23: P269..=P288
// ============================================================================

fn p269_weno5_ssp_rk3_shock_capturing_front_advection() -> UseCaseResult {
    // Discontinuous moisture front square pulse in [0.25, 0.55] advected 1 full period around periodic domain [0, 1]
    let n = 64usize;
    let dx = 1.0 / (n as f64);
    let u0: Vec<f64> = (0..n)
        .map(|i| {
            let x = (i as f64) * dx;
            if (0.25..=0.55).contains(&x) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let mass0: f64 = u0.iter().sum();
    // 160 steps of dt = 1/160 at c = 1.0 => exact 1 period T = 1.0!
    let u1 = weno5_periodic_advect_rk3(&u0, 1.0, dx, 1.0 / 160.0, 160).unwrap();
    let mass_err = (u1.iter().sum::<f64>() - mass0).abs();
    let max_val = u1.iter().copied().fold(f64::NEG_INFINITY, |acc, x| {
        if acc.is_nan() || x.is_nan() {
            f64::NAN
        } else {
            acc.max(x)
        }
    });
    let min_val = u1.iter().copied().fold(f64::INFINITY, |acc, x| {
        if acc.is_nan() || x.is_nan() {
            f64::NAN
        } else {
            acc.min(x)
        }
    });
    let l1_err: f64 = u1.iter().zip(u0.iter()).map(|(a, b)| (a - b).abs()).sum::<f64>() * dx;
    let core_preserved = u1[25] > 0.95;
    // WENO5 suppresses spurious Gibbs overshoots (< 1.5% vs > 10% for linear 5th-order upwind)!
    let ok = mass_err < 1e-12
        && max_val < 1.015
        && min_val > -0.015
        && core_preserved
        && l1_err < 0.08;
    UseCaseResult::new(
        "P269",
        CAT23,
        "Jiang-Shu 5차 WENO5 + SSP-RK3 불연속 수증기 전선 1주기 이류 무진동(Non-Oscillatory) 및 질량 보존",
        ok,
        format!("질량보존 오차={mass_err:.2e}, L1={l1_err:.4}, 범위=[{min_val:.4}, {max_val:.4}], 코어={:.3}", u1[25]),
    )
}

fn p270_rusanov_shallow_water_dam_break_gravity_wave() -> UseCaseResult {
    let n = 50usize;
    let h0: Vec<f64> = (0..n).map(|i| if i < 25 { 2.0 } else { 1.0 }).collect();
    let hu0 = vec![0.0; n];
    let mass0: f64 = h0.iter().sum();
    let (h1, hu1) = rusanov_shallow_water_1d(&h0, &hu0, 1.0, 0.04, 45).unwrap();
    let mass_err = (h1.iter().sum::<f64>() - mass0).abs();
    let max_mom = max_nan(hu1.iter().copied());
    // Dam break propagates shock rightward (h1[32] > 1.2) and rarefaction leftward (h1[18] < 1.8) with positive u!
    let ok = mass_err < 1e-12
        && h1.iter().all(|&h| (0.99..=2.01).contains(&h))
        && h1[30] > 1.3
        && h1[18] < 1.8
        && max_mom > 1.5;
    UseCaseResult::new(
        "P270",
        CAT23,
        "1D 유한체적 Rusanov 리만 솔버 천수방정식(Shallow-Water) 댐 붕괴 중력파·희박파 전파 및 질량 보존",
        ok,
        format!("수주 질량오차={mass_err:.2e}, 충격파 전면 h[30]={:.3}m, 최대 운동량 hu={max_mom:.2} m^2/s", h1[30]),
    )
}

fn p271_thomas_tridiagonal_implicit_pbl_profile() -> UseCaseResult {
    let n = 32usize;
    let sub = vec![-1.0; n];
    let diag = vec![3.5; n];
    let sup = vec![-1.2; n];
    let x_true: Vec<f64> = (0..n).map(|i| 290.0 - 0.3 * (i as f64)).collect();
    let mut rhs = vec![0.0; n];
    for i in 0..n {
        rhs[i] = diag[i] * x_true[i]
            + if i > 0 { sub[i] * x_true[i - 1] } else { 0.0 }
            + if i + 1 < n { sup[i] * x_true[i + 1] } else { 0.0 };
    }
    let x = thomas_tridiagonal_solve(&sub, &diag, &sup, &rhs).unwrap();
    let max_err = max_nan(x.iter().zip(x_true.iter()).map(|(a, b)| (a - b).abs()));
    let ok = max_err < 1e-12;
    UseCaseResult::new(
        "P271",
        CAT23,
        "O(N) Thomas 삼중대각 직접 해법 대기경계층(PBL) 연직 에디 확산 암시적 연립방정식 기계정밀도 해",
        ok,
        format!("32층 삼중대각 선형계 최대 복원오차={max_err:.2e} K"),
    )
}

fn p272_crank_nicolson_large_courant_unconditional_stability() -> UseCaseResult {
    // Diffusion Courant number mu = kappa * dt / dx^2 = 0.02 / (0.1^2) = 2.0 > 0.5!
    // Explicit FTCS amplifies 2*dx noise by (-6.8)^steps, while Crank-Nicolson damps noise and matches exp(-pi^2 kappa t)!
    let n = 11usize; // dx = 0.1 on [0, 1]
    let dx = 0.1;
    let dt = 0.02; // mu = 2.0 > 0.5 (FTCS unstable!)
    let u0: Vec<f64> = (0..n)
        .map(|i| {
            let base = (PI * (i as f64) * dx).sin();
            if i == 0 || i + 1 == n {
                0.0
            } else if i % 2 == 0 {
                base + 1e-3
            } else {
                base - 1e-3
            }
        })
        .collect();

    // 10 steps of explicit FTCS blows up due to unstable high-wavenumber amplification
    let mut u_ftcs = u0.clone();
    let mu = dt / (dx * dx);
    for _ in 0..10 {
        let prev = u_ftcs.clone();
        for i in 1..(n - 1) {
            u_ftcs[i] = prev[i] + mu * (prev[i - 1] - 2.0 * prev[i] + prev[i + 1]);
        }
    }
    let u_cn = crank_nicolson_diffusion_1d(&u0, 1.0, dx, dt, 10).unwrap();
    let exact_mid = (-PI * PI * 0.20).exp();
    let cn_err = (u_cn[5] - exact_mid).abs();
    let ok = u_ftcs[5].abs() > 1e4 && cn_err < 0.02;
    UseCaseResult::new(
        "P272",
        CAT23,
        "무조건 안정 Crank-Nicolson 암시적 확산 스킴 고쿠랑수(μ=2.0 > 0.5) 명시적 FTCS 수치 폭발 극복",
        ok,
        format!("명시적 FTCS |u_mid|={:.1e}(폭발) vs Crank-Nicolson u_mid={:.4}(해석해 {exact_mid:.4})", u_ftcs[5].abs(), u_cn[5]),
    )
}

fn p273_fft_spectral_poisson_vorticity_streamfunction_inversion() -> UseCaseResult {
    // Domain [0, 2*pi], psi_true(x) = sin(2x) - 0.5*cos(5x) => zeta = psi''(x) = -4*sin(2x) + 12.5*cos(5x)
    let n = 64usize;
    let l = 2.0 * PI;
    let psi_true: Vec<f64> = (0..n)
        .map(|i| {
            let x = l * (i as f64) / (n as f64);
            (2.0 * x).sin() - 0.5 * (5.0 * x).cos()
        })
        .collect();
    let zeta: Vec<f64> = (0..n)
        .map(|i| {
            let x = l * (i as f64) / (n as f64);
            -4.0 * (2.0 * x).sin() + 12.5 * (5.0 * x).cos()
        })
        .collect();
    let psi_hat = fft_poisson_1d_periodic(&zeta, l).unwrap();
    let max_err = max_nan(psi_hat.iter().zip(psi_true.iter()).map(|(a, b)| (a - b).abs()));
    let ok = max_err < 1e-13;
    UseCaseResult::new(
        "P273",
        CAT23,
        "FFT 스펙트럼 1D 주기적 포아송 역산(∂_xx ψ = ζ) 다중 파수 와도장으로부터 유선함수 기계정밀도 복원",
        ok,
        format!("N=64 스펙트럼 포아송 역산 최대 유선함수 오차={max_err:.2e}"),
    )
}

fn p274_arakawa_jacobian_energy_enstrophy_dual_conservation() -> UseCaseResult {
    let (nx, ny) = (48usize, 48usize);
    let dx = 2.0 * PI / (nx as f64);
    let dy = 2.0 * PI / (ny as f64);
    let mut psi = vec![0.0; nx * ny];
    let mut zeta = vec![0.0; nx * ny];
    for y in 0..ny {
        for x in 0..nx {
            let fx = (x as f64) * dx;
            let fy = (y as f64) * dy;
            psi[y * nx + x] = fx.sin() * (2.0 * fy).cos() + 0.6 * (2.0 * fx + fy).sin();
            zeta[y * nx + x] = -5.0 * fx.sin() * (2.0 * fy).cos() - 3.0 * (2.0 * fx + fy).sin()
                + 0.4 * (3.0 * fx - fy).cos();
        }
    }
    let jac = arakawa_jacobian_2d_periodic(nx, ny, &psi, &zeta, dx, dy).unwrap();
    let d_energy: f64 = psi.iter().zip(jac.iter()).map(|(p, j)| p * j).sum();
    let d_enstrophy: f64 = zeta.iter().zip(jac.iter()).map(|(z, j)| z * j).sum();
    let jac_rms = (jac.iter().map(|v| v * v).sum::<f64>() / ((nx * ny) as f64)).sqrt();

    // Analytical Jacobian J(psi, zeta) = psi_x zeta_y - psi_y zeta_x at interior point (ix=8, iy=4)
    let (ix, iy) = (8usize, 4usize);
    let (fx, fy) = ((ix as f64) * dx, (iy as f64) * dy);
    let psi_x = fx.cos() * (2.0 * fy).cos() + 1.2 * (2.0 * fx + fy).cos();
    let psi_y = -2.0 * fx.sin() * (2.0 * fy).sin() + 0.6 * (2.0 * fx + fy).cos();
    let zeta_x = -5.0 * fx.cos() * (2.0 * fy).cos()
        - 6.0 * (2.0 * fx + fy).cos()
        - 1.2 * (3.0 * fx - fy).sin();
    let zeta_y = 10.0 * fx.sin() * (2.0 * fy).sin() - 3.0 * (2.0 * fx + fy).cos()
        + 0.4 * (3.0 * fx - fy).sin();
    let j_exact = psi_x * zeta_y - psi_y * zeta_x;
    let j_num = jac[iy * nx + ix];
    let pt_err = (j_num - j_exact).abs();

    let ok = jac_rms > 0.1
        && j_num * j_exact > 0.0
        && pt_err < 0.08
        && d_energy.abs() < 1e-11
        && d_enstrophy.abs() < 1e-11;
    UseCaseResult::new(
        "P274",
        CAT23,
        "Arakawa (1966) 2D 야코비안 J(ψ,ζ) 비선형 와도이류 이산 운동에너지·엔스트로피 동시 보존 증명",
        ok,
        format!("|J|_rms={jac_rms:.3}, J_pt={j_num:.3}(해석해 {j_exact:.3}), ∑ψJ={d_energy:.2e}, ∑ζJ={d_enstrophy:.2e}"),
    )
}

fn p275_lorenz96_40var_chaotic_midlatitude_wave_cascade() -> UseCaseResult {
    // Classic 40-variable Lorenz (1996) chaotic ring with F = 8.0 and +0.01 perturbation on longitude k=19
    let mut x = vec![8.0; 40];
    x[19] += 0.01;
    let mut x_twin = x.clone();
    x_twin[19] += 1e-6;

    for _ in 0..300 {
        x = lorenz96_rk4_step(&x, 8.0, 0.05).unwrap();
        x_twin = lorenz96_rk4_step(&x_twin, 8.0, 0.05).unwrap();
    }
    let spread = (x.iter().zip(x_twin.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / 40.0).sqrt();
    let bounded = x.iter().all(|&v| v.is_finite() && v.abs() < 25.0);
    // Chaotic growth amplifies 1e-6 initial twin difference by > 10^4x over t = 15 time units (~75 days)!
    let ok = bounded && spread > 0.05;
    UseCaseResult::new(
        "P275",
        CAT23,
        "40변수 Lorenz-96 중위도 종관 대기 링 RK4 적분 및 혼돈 나비효과(10^-6 초기오차 증폭) 검증",
        ok,
        format!("유계 어트랙터 유지={bounded}, 15단위시간(75일) 쌍둥이 오차 1e-6 -> {spread:.3}"),
    )
}

fn p276_lorenz96_strong_constraint_4dvar_adjoint_assimilation() -> UseCaseResult {
    // 8-variable Lorenz-96 true trajectory observed at ONLY every EVEN grid point (50% unobserved!) over 6 time steps!
    let n = 8usize;
    let mut x_true0 = vec![8.2, 7.1, 8.9, 6.8, 8.5, 7.4, 8.1, 7.7];
    for _ in 0..10 {
        x_true0 = lorenz96_rk4_step(&x_true0, 8.0, 0.05).unwrap();
    }
    let mut obs_win = Vec::with_capacity(6);
    let mut cur = x_true0.clone();
    for t in 0..6 {
        let row: Vec<Option<f64>> = (0..n)
            .map(|i| if i % 2 == 0 { Some(cur[i]) } else { None })
            .collect();
        obs_win.push(row);
        if t < 5 {
            cur = lorenz96_rk4_step(&cur, 8.0, 0.05).unwrap();
        }
    }
    let xb: Vec<f64> = x_true0
        .iter()
        .enumerate()
        .map(|(i, &v)| v + if i % 2 == 0 { 0.8 } else { -0.9 })
        .collect();
    let rmse_bg = (xb.iter().zip(x_true0.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / (n as f64)).sqrt();

    let out = lorenz96_4dvar_assimilate(
        Lorenz96FourDVarConfig {
            forcing_f: 8.0,
            dt: 0.05,
            sigma_b: 2.0,
            sigma_o: 0.05,
            lbfgs_iters: 50,
        },
        &xb,
        &obs_win,
    )
    .unwrap();
    let rmse_an = (out
        .x0_analysis
        .iter()
        .zip(x_true0.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / (n as f64))
        .sqrt();
    // Notice: even the UNOBSERVED odd grid points are recovered via the nonlinear Lorenz-96 RK4 Adjoint coupling!
    let ok = out.final_cost < out.initial_cost * 0.02 && rmse_an < rmse_bg * 0.35;
    UseCaseResult::new(
        "P276",
        CAT23,
        "Lorenz-96 강제약 4D-Var(정확 RK4 수반모델 + L-BFGS) 50% 미관측 격자 비선형 역학 결합 복원",
        ok,
        format!("4D-Var 비용 {:.1} -> {:.3}, 전체(미관측 포함) 초기장 RMSE {rmse_bg:.3} -> {rmse_an:.3}", out.initial_cost, out.final_cost),
    )
}

fn p277_etkf_deterministic_square_root_ensemble_assimilation() -> UseCaseResult {
    // 6-member ensemble on 4-D correlated state: x0..x3 positively correlated, observe ONLY x0 and x2!
    let x_truth = [5.0, 4.8, -3.0, -2.9];
    let offsets = [-1.2, -0.7, -0.2, 0.3, 0.8, 1.3];
    let prior_ens: Vec<Vec<f64>> = offsets
        .iter()
        .map(|&d| vec![3.8 + d, 3.6 + 0.9 * d, -4.1 + 0.8 * d, -4.0 + 0.75 * d])
        .collect();
    let mean_vec = |ens: &[Vec<f64>]| -> Vec<f64> {
        let k = ens.len() as f64;
        (0..4).map(|i| ens.iter().map(|m| m[i]).sum::<f64>() / k).collect()
    };
    let spread_0 = {
        let mu = mean_vec(&prior_ens)[0];
        (prior_ens.iter().map(|m| (m[0] - mu).powi(2)).sum::<f64>() / 5.0).sqrt()
    };
    let rmse_prior = (mean_vec(&prior_ens)
        .iter()
        .zip(x_truth.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / 4.0)
        .sqrt();

    let post_ens = etkf_ensemble_update(&prior_ens, &[0, 2], &[5.0, -3.0], 0.08, 1.02).unwrap();
    let post_mean = mean_vec(&post_ens);
    let spread_post = (post_ens.iter().map(|m| (m[0] - post_mean[0]).powi(2)).sum::<f64>() / 5.0).sqrt();
    let rmse_post = (post_mean
        .iter()
        .zip(x_truth.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / 4.0)
        .sqrt();
    let ok = rmse_post < rmse_prior * 0.25 && spread_post < spread_0 * 0.6 && spread_post > 0.05;
    UseCaseResult::new(
        "P277",
        CAT23,
        "Hunt ETKF 대칭 제곱근 앙상블 변환 칼만 필터 무섭동 분석평균 오차 감소 및 후방 스프레드 수축 검증",
        ok,
        format!("4변수 평균 RMSE {rmse_prior:.3} -> {rmse_post:.3}, 앙상블 스프레드 {spread_0:.3} -> {spread_post:.3}"),
    )
}

fn p278_benettin_lorenz63_maximal_lyapunov_exponent() -> UseCaseResult {
    let lambda1 = lorenz63_maximal_lyapunov_exponent(0.01, 500, 4000).unwrap();
    let e_folding_time = 1.0 / lambda1;
    // Literature benchmark for Lorenz-63 (sigma=10, rho=28, beta=8/3): lambda_1 ~ 0.9056 (in [0.80, 1.02] over finite horizon)
    let ok = (0.78..=1.05).contains(&lambda1);
    UseCaseResult::new(
        "P278",
        CAT23,
        "Benettin 접선공간 재직교화 알고리즘을 통한 Lorenz-63 최대 리아푸노프 지수(λ1 ≈ 0.906) 산출",
        ok,
        format!("추정 최대 리아푸노프 지수 λ1={lambda1:.4} (문헌값 0.9056, e-폴딩 예측한계={e_folding_time:.2} 단위시간)"),
    )
}

fn p279_svd_eof_pacific_enso_teleconnection_leading_mode() -> UseCaseResult {
    // 20-season x 8-station Pacific SST anomaly matrix dominated by East-West ENSO dipole (EOF1 > 85% variance)
    let (nt, ns) = (20usize, 8usize);
    let dipole = [-0.45, -0.38, -0.20, 0.05, 0.25, 0.40, 0.45, 0.42];
    let mut sst = vec![0.0; nt * ns];
    for t in 0..nt {
        let enso_phase = (2.0 * PI * (t as f64) / 7.0).sin() * 2.4;
        let qbo_mode = (2.0 * PI * (t as f64) / 3.0).cos() * 0.35;
        for s in 0..ns {
            sst[t * ns + s] = enso_phase * dipole[s] + qbo_mode * (((s + 1) as f64) * 0.9).cos() * 0.3;
        }
    }
    let eof = eof_teleconnection_svd(nt, ns, &sst).unwrap();
    // EOF1 should capture > 88% of variance and exhibit opposite signs between West (idx 0) and East Pacific (idx 6)!
    let opposite_dipole = eof.eof1_spatial[0] * eof.eof1_spatial[6] < -0.10;
    let ok = eof.variance_fractions[0] > 0.88 && opposite_dipole;
    UseCaseResult::new(
        "P279",
        CAT23,
        "Jacobi SVD 경험적 직교함수(EOF) 분해 기반 열대 태평양 ENSO 동·서 쌍극자 제1원격상관 모드 추출",
        ok,
        format!("EOF1 설명분산={:.1}%, 서태평양={:+.3} vs 동태평양={:+.3} (쌍극자 역위상)", eof.variance_fractions[0] * 100.0, eof.eof1_spatial[0], eof.eof1_spatial[6]),
    )
}

fn p280_two_stream_cloud_radiative_transfer_energy_budget() -> UseCaseResult {
    // Compare thin cirrus (tau=0.5) vs thick stratocumulus (tau=16.0) with near-conservative (w0=0.9999),
    // exact conservative scattering (w0=1.0), and polluted absorbing cloud (w0=0.90)
    let (r_thin, t_thin, a_thin) = two_stream_radiative_transfer(0.5, 0.9999, 0.85).unwrap();
    let (r_thick, t_thick, a_thick) = two_stream_radiative_transfer(16.0, 0.9999, 0.85).unwrap();
    let (r_abs, t_abs, a_abs) = two_stream_radiative_transfer(16.0, 0.90, 0.85).unwrap();
    let (r_cons, t_cons, a_cons) = two_stream_radiative_transfer(16.0, 1.0, 0.85).unwrap();

    let budget_ok = ((r_thin + t_thin + a_thin) - 1.0).abs() < 1e-12
        && ((r_thick + t_thick + a_thick) - 1.0).abs() < 1e-12
        && ((r_abs + t_abs + a_abs) - 1.0).abs() < 1e-12
        && ((r_cons + t_cons + a_cons) - 1.0).abs() < 1e-12
        && a_cons == 0.0;
    let physics_ok =
        r_thick > 0.55 && r_thin < 0.12 && t_thin > 0.85 && a_abs > 0.35 && a_thick < 0.01;
    let ok = budget_ok && physics_ok;
    UseCaseResult::new(
        "P280",
        CAT23,
        "Eddington 2-류(Two-Stream) 구름 복사전달 권운·층적운·검댕흡수운 알베도 및 에너지 보존(R+T+A=1) 검증",
        ok,
        format!("권운 R={r_thin:.3}/T={t_thin:.3}, 층적운 R={r_thick:.3}(보존 R={r_cons:.3}), 오염흡수운 A={a_abs:.3}, R+T+A=1({budget_ok})"),
    )
}

fn p281_qg_omega_equation_upward_synoptic_vertical_motion() -> UseCaseResult {
    // Positive differential cyclonic vorticity advection + warm advection yields positive QG RHS forcing F > 0;
    // Since (-sigma k^2 + f0^2 d_pp) is a negative-definite operator, F > 0 MUST produce omega < 0 (upward motion in pressure coords)!
    let forcing = [1.5e-12, 3.2e-12, 4.5e-12, 3.0e-12, 1.2e-12]; // 850..300 hPa interior levels
    let omega = qg_omega_vertical_velocity_1d(&forcing, 2.0e-6, 1.0e-4, 1.0e-6, 15_000.0).unwrap();
    let mid_omega = omega[2]; // 500 hPa peak ascent (Pa/s < 0)
    let ok = omega.iter().all(|&w| w < 0.0) && mid_omega < omega[0] && mid_omega < omega[4];
    UseCaseResult::new(
        "P281",
        CAT23,
        "준지균 오메가 방정식(QG Omega) 삼중대각 역산 상층 와도·온난이류 강제에 의한 500hPa 상승류(ω<0) 진단",
        ok,
        format!("전 층 상승기류(ω<0) 확인, 500hPa 최대 상승속도 ω={mid_omega:.3} Pa/s"),
    )
}

fn p282_eliassen_palm_flux_stratospheric_planetary_wave() -> UseCaseResult {
    // Poleward eddy heat flux (v' theta' > 0) in NH (f0 > 0, dtheta/dz > 0) drives UPWARD planetary wave propagation (Fz > 0)!
    let n = 32usize;
    let v_p: Vec<f64> = (0..n).map(|i| 8.0 * (2.0 * PI * (i as f64) / (n as f64)).sin()).collect();
    let th_p: Vec<f64> = (0..n).map(|i| 4.5 * (2.0 * PI * (i as f64) / (n as f64)).sin()).collect();
    let u_p: Vec<f64> = (0..n).map(|i| 6.0 * (2.0 * PI * (i as f64) / (n as f64)).sin()).collect();
    let (fy, fz) = eliassen_palm_flux(&u_p, &v_p, &th_p, 0.005, 1.03e-4, 0.08).unwrap();
    let ok = fz > 0.02 && fy < -1.0;
    UseCaseResult::new(
        "P282",
        CAT23,
        "성층권 Eliassen-Palm (EP) 파동활동 플럭스 극향 에디 열속(v'θ'>0) 기반 행성파 상향 전파(Fz>0) 진단",
        ok,
        format!("EP 수평플럭스 Fy={fy:.3} Pa, 성층권 상향 전파 플럭스 Fz={fz:+.4} Pa (>0)"),
    )
}

fn p283_stommel_western_boundary_current_kuroshio_intensification() -> UseCaseResult {
    // Normalized basin x/L in [0, 1] with Stommel frictional boundary thickness eps = 0.04 (4% of basin width)
    let xs = [0.005, 0.02, 0.15, 0.50, 0.90];
    let v = stommel_western_boundary_meridional_velocity(&xs, 0.05, 0.04).unwrap();
    // Intense poleward Western Boundary Current v(0.005) > +1.0 m/s balancing broad gentle equatorward Sverdrup interior v(0.5) ~ -0.05 m/s!
    let asymmetry_ratio = v[0].abs() / v[3].abs();
    let ok = v[0] > 1.0 && v[3] < -0.04 && v[3] > -0.06 && asymmetry_ratio > 20.0;
    UseCaseResult::new(
        "P283",
        CAT23,
        "Stommel 서안경계류(β-평면 와도 균형) 쿠로시오·멕시코만류 서안 집중 제트(>1 m/s) 및 Sverdrup 내해 역류 재현",
        ok,
        format!("서안 제트 v(0.5%L)={:+.2}m/s vs 동쪽 Sverdrup 내해 v(50%L)={:+.3}m/s (비대칭 {asymmetry_ratio:.1}x)", v[0], v[3]),
    )
}

fn p284_ocean_gravity_wave_newton_raphson_full_dispersion() -> UseCaseResult {
    // T = 10 s swell: in deep water (H = 500 m) c ~ g T / (2 pi) = 15.61 m/s; in shallow water (H = 2.0 m) c ~ sqrt(g H) = 4.43 m/s!
    let (_, c_deep) = gravity_wave_dispersion_wavenumber(10.0, 500.0).unwrap();
    let (k_mid, c_mid) = gravity_wave_dispersion_wavenumber(10.0, 15.0).unwrap();
    let (_, c_shal) = gravity_wave_dispersion_wavenumber(10.0, 2.0).unwrap();

    let c_deep_theory = GRAVITY_G * 10.0 / (2.0 * PI);
    let c_shal_limit = (GRAVITY_G * 2.0).sqrt();
    let omega = 2.0 * PI / 10.0;
    let disp_res = (GRAVITY_G * k_mid * (k_mid * 15.0).tanh() - omega * omega).abs();
    let ok = (c_deep - c_deep_theory).abs() < 1e-3
        && c_shal < c_shal_limit
        && c_shal > 4.2
        && disp_res < 1e-12;
    UseCaseResult::new(
        "P284",
        CAT23,
        "해양 중력파 분산관계식(ω^2 = g k tanh kH) 뉴턴-랩슨 해법 심해(15.6m/s)->천해(4.3m/s) 위상속도 천이 검증",
        ok,
        format!("심해 c={c_deep:.2}m/s, 수심15m c={c_mid:.2}m/s(잔차 {disp_res:.1e}), 천해2m c={c_shal:.2}m/s"),
    )
}

fn p285_pierson_moskowitz_sea_spectrum_significant_wave_height() -> UseCaseResult {
    let freqs: Vec<f64> = (1..=200).map(|i| (i as f64) * 0.005).collect(); // 0.005 .. 1.0 Hz
    let (_, hs_10) = pierson_moskowitz_wave_spectrum(&freqs, 10.0).unwrap();
    let (_, hs_20) = pierson_moskowitz_wave_spectrum(&freqs, 20.0).unwrap();
    // Theoretical Pierson-Moskowitz Hs = (2 * sqrt(alpha / beta) / g) * U^2 ~ 0.0213 * U^2 => U=10 -> ~2.13m, U=20 -> ~8.53m (4x!)
    let quadratic_scaling = hs_20 / hs_10;
    let ok = (hs_10 - 2.13).abs() < 0.15 && (quadratic_scaling - 4.0).abs() < 0.08;
    UseCaseResult::new(
        "P285",
        CAT23,
        "Pierson-Moskowitz 완전 발달 해상 풍파 에너지 스펙트럼 적분 및 풍속 제곱(U^2) 유의파고(Hs) 법칙 검증",
        ok,
        format!("U=10m/s Hs={hs_10:.2}m, U=20m/s Hs={hs_20:.2}m (비율={quadratic_scaling:.2}x, 이론 4.00x)"),
    )
}

fn p286_kohler_aerosol_ccn_critical_radius_and_supersaturation() -> UseCaseResult {
    // NaCl sea-salt CCN (i=2, rho=2165 kg/m^3, M=0.05844 kg/mol) at T=293.15 K:
    // Dry radius r_d = 50 nm (0.05 um) vs giant sea-salt r_d = 150 nm (0.15 um) -> Sc scales as r_d^(-3/2)!
    let (rc_50, sc_50) =
        kohler_critical_radius_and_supersat(293.15, 50.0e-9, 2.0, 2165.0, 0.05844).unwrap();
    let (rc_150, sc_150) =
        kohler_critical_radius_and_supersat(293.15, 150.0e-9, 2.0, 2165.0, 0.05844).unwrap();
    let ratio_sc = sc_50 / sc_150; // 3^(3/2) = 5.19615!
    let sc_50_pct = sc_50 * 100.0;
    let ok = (0.10..=0.50).contains(&sc_50_pct)
        && rc_150 > rc_50 * 5.0
        && (ratio_sc - 3.0_f64.powf(1.5)).abs() < 1e-10;
    UseCaseResult::new(
        "P286",
        CAT23,
        "Seinfeld-Pandis Köhler 해염 에어로졸(NaCl) 구름응결핵 활성화 임계 반경(rc) 및 임계 과포화도(Sc ∝ r_d^-3/2)",
        ok,
        format!("50nm NaCl: rc={:.2}μm, Sc={sc_50_pct:.3}% | 150nm 대비 Sc비율={ratio_sc:.3}x(이론 3^1.5=5.196)", rc_50 * 1e6),
    )
}

fn p287_fractions_skill_score_spatial_double_penalty_relief() -> UseCaseResult {
    // 10x10 convective rain cell: observed 2x2 core at (4..=5, 4..=5), forecast shifted by 2 grid cells to (4..=5, 6..=7)
    let (rows, cols) = (10usize, 10usize);
    let mut obs = vec![0.0; rows * cols];
    let mut fcst = vec![0.0; rows * cols];
    for r in 4..=5 {
        for c in 4..=5 {
            obs[r * cols + c] = 35.0;
            fcst[r * cols + (c + 2)] = 35.0;
        }
    }
    let mut hits = 0usize;
    let mut fa = 0usize;
    let mut miss = 0usize;
    let mut cn = 0usize;
    for (&f, &o) in fcst.iter().zip(obs.iter()) {
        match (f >= 20.0, o >= 20.0) {
            (true, true) => hits += 1,
            (true, false) => fa += 1,
            (false, true) => miss += 1,
            (false, false) => cn += 1,
        }
    }
    let csi = contingency_verification(hits, fa, miss, cn).unwrap().csi; // 0 overlap -> CSI = 0.0!
    let fss_r0 = fractions_skill_score_2d(rows, cols, &fcst, &obs, 20.0, 0).unwrap();
    let fss_r2 = fractions_skill_score_2d(rows, cols, &fcst, &obs, 20.0, 2).unwrap();
    let ok = csi == 0.0 && fss_r0 == 0.0 && fss_r2 > 0.55;
    UseCaseResult::new(
        "P287",
        CAT23,
        "Roberts-Lean 공간 이웃 검증 Fractions Skill Score (FSS) 2격자 변위 국지성 호우 CSI=0 이중벌점 해소",
        ok,
        format!("격자점 CSI={csi:.2}, FSS(r=0)={fss_r0:.2} -> 이웃반경 r=2 FSS={fss_r2:.3} (유의미 예보스킬 복원)"),
    )
}

fn p288_talagrand_rank_histogram_underdispersed_vs_calibrated() -> UseCaseResult {
    let mut rng = Philox4x32::new(288, 7);
    let n_cases = 180usize;
    let m_ens = 8usize;
    let mut under_ens = Vec::with_capacity(n_cases);
    let mut calib_ens = Vec::with_capacity(n_cases);
    let mut obs = Vec::with_capacity(n_cases);

    for _ in 0..n_cases {
        let truth = rng.next_normal_f32x4()[0] as f64;
        obs.push(truth);
        let mut u_mem = Vec::with_capacity(m_ens);
        let mut c_mem = Vec::with_capacity(m_ens);
        for _ in 0..m_ens {
            let z = rng.next_normal_f32x4()[0] as f64;
            u_mem.push(0.25 * z); // severely under-dispersed!
            c_mem.push(1.0 * z); // well-calibrated matching N(0, 1)!
        }
        under_ens.push(u_mem);
        calib_ens.push(c_mem);
    }
    let (bins_u, chi2_u) = talagrand_rank_histogram(&under_ens, &obs).unwrap();
    let (bins_c, chi2_c) = talagrand_rank_histogram(&calib_ens, &obs).unwrap();
    let counts_ok = bins_u.len() == m_ens + 1
        && bins_u.iter().sum::<usize>() == n_cases
        && bins_c.len() == m_ens + 1
        && bins_c.iter().sum::<usize>() == n_cases;
    let u_shaped = bins_u[0] + bins_u[m_ens] > n_cases / 2;
    let ok = counts_ok && u_shaped && chi2_u > 80.0 && chi2_c < 25.0;
    UseCaseResult::new(
        "P288",
        CAT23,
        "Talagrand 앙상블 순위 히스토그램 및 χ^2 균일성 검정 과소분산(U자형) vs 보정 앙상블 정량 판별",
        ok,
        format!("과소분산 양끝단 빈도={}/180 (χ^2={chi2_u:.1}) vs 보정 앙상블 χ^2={chi2_c:.1}", bins_u[0] + bins_u[m_ens]),
    )
}

// ============================================================================
// Category 24: P289..=P300 (Cross-Domain Multi-Algorithm Fusion & Master Pipeline)
// ============================================================================

fn p289_fusion_db4_wavelet_and_fista_compressed_radiosonde() -> UseCaseResult {
    // Recover a 2-sparse Db4 wavelet 16-level atmospheric profile from 10 compressed measurements via FISTA!
    let n = 16usize;
    let m = 10usize;
    let mut w_true = vec![0.0; n];
    w_true[1] = 12.0;
    w_true[5] = -6.0;
    let clean = idwt_db4_1d(&w_true[..n / 2], &w_true[n / 2..]).unwrap();
    let (a_chk, _) = dwt_db4_1d(&clean).unwrap();

    let mut rng = Philox4x32::new(289, 1);
    let sense: Vec<f64> = (0..(m * n))
        .map(|_| (rng.next_normal_f32x4()[0] as f64) / (m as f64).sqrt())
        .collect();
    // Build measurement operator A = Sense * IDWT_Db4 columns
    let mut a_mat = vec![0.0; m * n];
    for col in 0..n {
        let mut e = vec![0.0; n];
        e[col] = 1.0;
        let sig_col = idwt_db4_1d(&e[..n / 2], &e[n / 2..]).unwrap();
        for row in 0..m {
            let mut s = 0.0;
            for k in 0..n {
                s += sense[row * n + k] * sig_col[k];
            }
            a_mat[row * n + col] = s;
        }
    }
    let mut y = vec![0.0; m];
    for row in 0..m {
        for k in 0..n {
            y[row] += sense[row * n + k] * clean[k];
        }
    }
    let w_hat = fista_lasso(m, n, &a_mat, &y, 0.01, 500).unwrap();
    let rec = idwt_db4_1d(&w_hat[..n / 2], &w_hat[n / 2..]).unwrap();
    let rmse = (rec.iter().zip(clean.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / (n as f64)).sqrt();
    let ok = (a_chk[1] - 12.0).abs() < 1e-12 && rmse < 0.5;
    UseCaseResult::new(
        "P289",
        CAT24,
        "[신호+최적화 융합] Db4 직교 웨이블릿 희소 기저 + FISTA L1 압축센싱 결측 라디오존데 프로파일 복원",
        ok,
        format!("10/16(62.5%) 압축 관측으로부터 16층 프로파일 복원 RMSE={rmse:.4} K"),
    )
}

fn p290_fusion_mst_dinic_and_simplex_disaster_network_dispatch() -> UseCaseResult {
    let links = vec![(0, 1, 3.0), (1, 2, 2.5), (0, 2, 7.0), (2, 3, 4.0), (1, 3, 9.0)];
    let mst = kruskal_mst(4, &links).unwrap();
    let flow_pipes = vec![(0, 1, 120.0), (0, 2, 90.0), (1, 2, 40.0), (1, 3, 100.0), (2, 3, 110.0)];
    let (cap_max, _) = dinic_max_flow_min_cut(4, &flow_pipes, 0, 3).unwrap();
    // Allocate emergency power & water dispatches within Dinic bottleneck capacity cap_max = 210
    let lp = simplex_lp_maximize(
        2,
        2,
        &[1.0, 1.0, 2.0, 0.5],
        &[cap_max, 300.0],
        &[15.0, 12.0],
    )
    .unwrap();
    let ok = (mst.total_weight - 9.5).abs() < 1e-9 && (cap_max - 210.0).abs() < 1e-9 && lp.objective > 2800.0;
    UseCaseResult::new(
        "P290",
        CAT24,
        "[그래프+LP 융합] Kruskal MST 통신복구 + Dinic 방재수송 병목 산출 + Simplex LP 구호자원 전역 배분",
        ok,
        format!("MST={:.1}km, Dinic 최대수송={cap_max:.0}톤 -> Simplex 최적효용={:.0}", mst.total_weight, lp.objective),
    )
}

fn p291_fusion_arakawa_fft_poisson_and_weno5_vortex_tracer() -> UseCaseResult {
    let n = 32usize;
    let l = 2.0 * PI;
    let zeta_1d: Vec<f64> = (0..n).map(|i| -4.0 * (2.0 * l * (i as f64) / (n as f64)).sin()).collect();
    let psi_1d = fft_poisson_1d_periodic(&zeta_1d, l).unwrap();

    // Build 2D streamfunction & vorticity from inverted mode and verify Arakawa + WENO5 tracer conservation
    let (nx, ny) = (8usize, 8usize);
    let mut psi2 = vec![0.0; nx * ny];
    let mut zeta2 = vec![0.0; nx * ny];
    for y in 0..ny {
        for x in 0..nx {
            psi2[y * nx + x] = psi_1d[x * 4] * (2.0 * PI * (y as f64) / (ny as f64)).cos();
            zeta2[y * nx + x] = zeta_1d[x * 4] * (2.0 * PI * (y as f64) / (ny as f64)).cos();
        }
    }
    let jac = arakawa_jacobian_2d_periodic(nx, ny, &psi2, &zeta2, 1.0, 1.0).unwrap();
    let de: f64 = psi2.iter().zip(jac.iter()).map(|(p, j)| p * j).sum();
    let tracer = weno5_periodic_advect_rk3(&psi_1d, 0.8, l / (n as f64), 0.01, 20).unwrap();
    let tracer_mass_err = tracer.iter().sum::<f64>().abs();
    let ok = de.abs() < 1e-12 && tracer_mass_err < 1e-12;
    UseCaseResult::new(
        "P291",
        CAT24,
        "[수치PDE+스펙트럼 융합] FFT 포아송 와도역산 + 2D Arakawa 에너지보존 야코비안 + WENO5 수증기 수송 결합",
        ok,
        format!("Arakawa 에너지 드리프트={de:.2e}, WENO5 수증기 추적자 질량오차={tracer_mass_err:.2e}"),
    )
}

fn p292_fusion_hybrid_etkf_4dvar_lorenz96_data_assimilation() -> UseCaseResult {
    // Cycle 1: ETKF updates 6-member Lorenz-96 ensemble at t=0 to produce flow-dependent analysis mean xb_hybrid;
    // Cycle 2: Strong-Constraint 4D-Var refines xb_hybrid across a 5-step future trajectory window!
    let x_true0 = vec![8.3, 7.2, 8.7, 6.9, 8.4, 7.5];
    let prior_ens: Vec<Vec<f64>> = [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0]
        .iter()
        .map(|&d| x_true0.iter().map(|&v| v - 0.9 + d).collect())
        .collect();
    let etkf_ens = etkf_ensemble_update(&prior_ens, &[0, 2, 4], &[x_true0[0], x_true0[2], x_true0[4]], 0.05, 1.02).unwrap();
    let xb_hybrid: Vec<f64> = (0..6)
        .map(|i| etkf_ens.iter().map(|m| m[i]).sum::<f64>() / 6.0)
        .collect();

    let mut obs_win = Vec::new();
    let mut cur = x_true0.clone();
    for t in 0..5 {
        obs_win.push((0..6).map(|i| if (i + t) % 2 == 0 { Some(cur[i]) } else { None }).collect());
        cur = lorenz96_rk4_step(&cur, 8.0, 0.05).unwrap();
    }
    let out = lorenz96_4dvar_assimilate(
        Lorenz96FourDVarConfig {
            forcing_f: 8.0,
            dt: 0.05,
            sigma_b: 1.2,
            sigma_o: 0.04,
            lbfgs_iters: 40,
        },
        &xb_hybrid,
        &obs_win,
    )
    .unwrap();
    let rmse_etkf = (xb_hybrid.iter().zip(x_true0.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / 6.0).sqrt();
    let rmse_hyb = (out.x0_analysis.iter().zip(x_true0.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / 6.0).sqrt();
    let ok = rmse_hyb < rmse_etkf * 0.4 && rmse_hyb < 0.08;
    UseCaseResult::new(
        "P292",
        CAT24,
        "[하이브리드 자료동화] Lorenz-96 ETKF 제곱근 앙상블 분석장 + 강제약 4D-Var 수반모델 결합 초정밀 동화",
        ok,
        format!("배경오차 0.900 -> ETKF={rmse_etkf:.3} -> Hybrid ETKF-4DVar={rmse_hyb:.4}"),
    )
}

fn p293_fusion_ocean_wave_wbc_and_sea_salt_kohler_activation() -> UseCaseResult {
    // Kuroshio WBC jet enhances surface wind-relative stress -> Pierson-Moskowitz sea state Hs -> sea-spray NaCl CCN Köhler activation + Two-Stream marine stratocumulus albedo!
    let v_wbc = stommel_western_boundary_meridional_velocity(&[0.01], 0.06, 0.04).unwrap()[0];
    let freqs: Vec<f64> = (1..=160).map(|i| (i as f64) * 0.006).collect();
    let u_eff = 14.0 + v_wbc;
    let (_, hs) = pierson_moskowitz_wave_spectrum(&freqs, u_eff).unwrap();
    let dry_r = (40.0 + 8.0 * hs) * 1e-9; // stronger wave breaking lofts larger sea-salt CCN
    let (_, sc) = kohler_critical_radius_and_supersat(291.15, dry_r, 2.0, 2165.0, 0.05844).unwrap();
    let tau_cloud = 4.0 + 0.008 / sc;
    let (albedo, _, _) = two_stream_radiative_transfer(tau_cloud, 0.999, 0.85).unwrap();
    let ok = v_wbc > 0.8 && hs > 4.0 && sc * 100.0 < 0.25 && albedo > 0.45;
    UseCaseResult::new(
        "P293",
        CAT24,
        "[해양-구름-복사 결합] Stommel 쿠로시오 해류 -> PM 파랑 스펙트럼 -> 해염 Köhler CCN -> 2-류 구름 알베도",
        ok,
        format!("해류={v_wbc:.2}m/s -> Hs={hs:.2}m -> CCN Sc={:.3}% -> 해양층적운 알베도={albedo:.3}", sc * 100.0),
    )
}

fn p294_fusion_kmeans_gmm_krr_and_conformal_temp_intervals() -> UseCaseResult {
    let x_tr: Vec<f64> = (0..30).map(|i| (i as f64) * 0.15).collect();
    let y_tr: Vec<f64> = x_tr.iter().map(|&x| 18.0 + 6.0 * x.sin() + 0.4 * x).collect();
    let km = kmeans_plusplus(30, 1, &x_tr, 2, 15, 294).unwrap();
    let gmm = gmm_em_1d(&y_tr, 2, 30).unwrap();

    let x_cal: Vec<f64> = (0..20).map(|i| (i as f64) * 0.2 + 0.07).collect();
    let y_cal: Vec<f64> = x_cal.iter().map(|&x| 18.0 + 6.0 * x.sin() + 0.4 * x + 0.18 * (3.0 * x).cos()).collect();
    let pred_cal = kernel_ridge_regression_rbf(
        KrrRbfConfig {
            d: 1,
            gamma: 1.2,
            alpha: 1e-3,
        },
        &x_tr,
        &y_tr,
        &x_cal,
    )
    .unwrap();
    let abs_res: Vec<f64> = pred_cal.iter().zip(y_cal.iter()).map(|(a, b)| (a - b).abs()).collect();
    let q90 = conformal_prediction_quantile(&abs_res, 0.10).unwrap();
    let ok = km.inertia > 0.0 && gmm.means[1] > gmm.means[0] && (0.10..0.45).contains(&q90);
    UseCaseResult::new(
        "P294",
        CAT24,
        "[통계ML+불확실성 융합] K-Means++/GMM 레짐 분해 + RBF KRR 비선형 기온예보 + Split Conformal 90% 구간",
        ok,
        format!("GMM 레짐평균=[{:.1}, {:.1}]C, KRR+Conformal 90% 예측반폭=±{q90:.3}C", gmm.means[0], gmm.means[1]),
    )
}

fn p295_fusion_hmm_viterbi_smc_particle_and_rts_reanalysis() -> UseCaseResult {
    let hmm = hmm_forward_and_viterbi(
        &[0.8, 0.2],
        &[0.85, 0.15, 0.15, 0.85],
        &[0.9, 0.1, 0.1, 0.9],
        &[0, 0, 1, 1, 1, 0],
    )
    .unwrap();
    let obs = [0.5, 0.9, 1.8, 2.3, 2.0, 1.1];
    let smc = particle_filter_smc_1d(&obs, 160, 0.35, 0.30, 295).unwrap();
    let (filt, smooth) = rts_kalman_smoother_1d(
        LinearSsm1D {
            f_trans: 0.9,
            q_var: 0.12,
            r_var: 0.20,
            x0: smc[0],
            p0: 0.3,
        },
        &smc,
    )
    .unwrap();
    let rough_filt: f64 = filt.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
    let rough_smooth: f64 = smooth.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
    let ok = hmm.viterbi_states[2..5] == [1, 1, 1] && rough_smooth <= rough_filt;
    UseCaseResult::new(
        "P295",
        CAT24,
        "[베이지안 시계열 융합] HMM Viterbi 레짐 전환 탐지 + SMC 입자필터 비선형 추적 + RTS 스무더 재분석",
        ok,
        format!("폭풍구간 Viterbi={:?}, 궤적 거칠기 필터={rough_filt:.3} -> RTS스무더={rough_smooth:.3}", &hmm.viterbi_states[2..5]),
    )
}

fn p296_fusion_weno5_squall_sinkhorn_ot_and_multiscale_fss() -> UseCaseResult {
    let n = 16usize;
    let mut u0 = vec![0.02; n];
    u0[4] = 0.80;
    u0[5] = 0.80;
    let adv_1 = weno5_periodic_advect_rk3(&u0, 1.0, 1.0, 0.1, 10).unwrap(); // shifts ~1 cell
    let adv_4 = weno5_periodic_advect_rk3(&u0, 1.0, 1.0, 0.1, 40).unwrap(); // shifts ~4 cells

    let normalize = |v: &[f64]| -> Vec<f64> {
        let p: Vec<f64> = v.iter().map(|&x| x.max(1e-4)).collect();
        let s: f64 = p.iter().sum();
        p.into_iter().map(|x| x / s).collect()
    };
    let p0 = normalize(&u0);
    let p1 = normalize(&adv_1);
    let p4 = normalize(&adv_4);
    let mut cost = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            cost[i * n + j] = ((i as f64) - (j as f64)).powi(2);
        }
    }
    let ot1 = sinkhorn_optimal_transport(&p0, &p1, &cost, 0.1, 60).unwrap();
    let ot4 = sinkhorn_optimal_transport(&p0, &p4, &cost, 0.1, 60).unwrap();
    let fss_near = fractions_skill_score_2d(1, n, &adv_1, &u0, 0.3, 2).unwrap();
    let fss_far = fractions_skill_score_2d(1, n, &adv_4, &u0, 0.3, 2).unwrap();
    let ok = ot1.transport_cost < ot4.transport_cost * 0.25 && fss_near > fss_far + 0.3;
    UseCaseResult::new(
        "P296",
        CAT24,
        "[이류+최적수송+공간검증 융합] WENO5 스콜선 예보 변위에 대한 Sinkhorn Wasserstein 비용 및 FSS 일관성",
        ok,
        format!("1격자 변위(OT={:.2}, FSS={fss_near:.2}) vs 4격자 변위(OT={:.1}, FSS={fss_far:.2})", ot1.transport_cost, ot4.transport_cost),
    )
}

fn p297_fusion_flash_attention_slstm_and_2to4_sparse_hybrid() -> UseCaseResult {
    let q = vec![0.4, -0.2, 0.5, 0.1, -0.3, 0.7, 0.2, 0.6]; // 4 x 2
    let k = vec![0.3, 0.1, -0.2, 0.5, 0.6, -0.1, 0.2, 0.4];
    let v = vec![1.0, 0.5, -0.5, 1.2, 0.8, -0.4, 0.3, 0.9];
    let attn = flash_attention_tiled_forward(
        FlashAttnConfig {
            seq_q: 4,
            seq_kv: 4,
            head_dim: 2,
            block_r: 2,
            block_c: 2,
            causal: true,
        },
        &q,
        &k,
        &v,
    )
    .unwrap();
    let z_seq: Vec<f64> = (0..4).map(|t| attn[t * 2]).collect();
    let slstm_out = slstm_stabilized_scan(&z_seq, &[40.0; 4], &[39.5; 4], &[1.5; 4]).unwrap();

    let proj_w = [0.9_f32, -0.1, 0.7, 0.2, -0.8, 0.6, 0.05, -0.15]; // 2 x 4
    let w_pruned = prune_2_to_4_structured_matrix(&proj_w, 2, 4, None).unwrap();
    let zeroed = w_pruned.iter().filter(|&&v| v == 0.0).count();
    let (quads, rem) = w_pruned.as_chunks::<4>();
    let per_quad_ok =
        rem.is_empty() && quads.iter().all(|c| c.iter().filter(|&&v| v == 0.0).count() == 2);
    let ok = slstm_out.iter().all(|x| x.is_finite()) && per_quad_ok && zeroed == 4;
    UseCaseResult::new(
        "P297",
        CAT24,
        "[프론티어 시퀀스+희소화 융합] FlashAttention-2 타일 어텐션 + xLSTM sLSTM 게이팅 + 2:4 행별 구조적 희소화",
        ok,
        format!("FlashAttn->sLSTM 출력={:.4}, 2:4 희소 투영 제거가중치={zeroed}/8 (정확히 50%)", slstm_out[3]),
    )
}

fn p298_fusion_q_learning_typhoon_route_and_dlqr_drone_control() -> UseCaseResult {
    let hazards = [(1, 1), (1, 2), (2, 2)];
    let q_route = tabular_q_learning_grid(
        QGridConfig {
            rows: 4,
            cols: 4,
            goal: (3, 3),
            episodes: 300,
            alpha: 0.3,
            gamma: 0.95,
            seed: 298,
        },
        &hazards,
    )
    .unwrap();
    let lqr = dlqr_gain_and_riccati(
        2,
        1,
        &[1.0, 0.05, 0.0, 0.99],
        &[0.00125, 0.05],
        &[8.0, 0.0, 0.0, 1.0],
        &[0.1],
        200,
    )
    .unwrap();
    // Simulate drone tracking each Q-learning waypoint while LQR suppresses crosswind gusts
    let max_residual_err = max_nan(q_route.greedy_path.iter().map(|&(wr, wc)| {
        let mut s = [0.4 + 0.05 * ((wr + wc) as f64), -0.3];
        for _ in 0..80 {
            let u = -(lqr.k_gain[0] * s[0] + lqr.k_gain[1] * s[1]);
            s = [s[0] + 0.05 * s[1] + 0.00125 * u, 0.99 * s[1] + 0.05 * u];
        }
        s[0].hypot(s[1])
    }));
    let ok = q_route.greedy_path.last() == Some(&(3, 3))
        && q_route.greedy_path.iter().all(|p| !hazards.contains(p))
        && max_residual_err < 1e-3;
    UseCaseResult::new(
        "P298",
        CAT24,
        "[강화학습+최적제어 융합] 테이블 Q-Learning 전역 태풍회피 경로계획 + 이산 LQR 리카티 로컬 자세제어",
        ok,
        format!("Q-경로 웨이포인트={}개(태풍충돌 0), LQR 돌풍제어 잔류오차={max_residual_err:.2e}", q_route.greedy_path.len()),
    )
}

fn p299_fusion_dp_sgd_privacy_and_exact_shapley_audit() -> UseCaseResult {
    // Train a 3-feature linear severe-wind risk model via DP-SGD, then audit learned weights via exact Shapley!
    let mut w = vec![0.0, 0.0, 0.0];
    let sample_grads = vec![
        vec![-1.2, -0.8, 0.0],
        vec![-1.1, -0.7, 0.01],
        vec![-1.3, -0.9, -0.01],
        vec![300.0, 300.0, 0.0], // 1 corrupted station clipped by DP-SGD!
    ];
    for step in 0..12 {
        let _ = dp_sgd_clipped_noisy_step(
            DpSgdConfig {
                lr: 0.25,
                max_grad_norm: 1.6,
                noise_multiplier: 0.05,
                seed: 2990 + step,
            },
            &mut w,
            &sample_grads,
        )
        .unwrap();
    }
    let x_event = [2.0, 1.5, 1.0];
    let phi = exact_shapley_values(3, |mask| {
        let mut s = 0.0;
        for i in 0..3 {
            if (mask >> i) & 1 == 1 {
                s += w[i] * x_event[i];
            }
        }
        s
    })
    .unwrap();
    let ok = w[0] > w[1] && w[1] > 0.5 && phi[0] > phi[1] && phi[2].abs() < 0.2;
    UseCaseResult::new(
        "P299",
        CAT24,
        "[프라이버시+설명가능AI 융합] DP-SGD 이상치 방어 학습 및 정확 Shapley Value 위험인자 기여도 감사",
        ok,
        format!("DP-SGD 학습가중치=[{:.2}, {:.2}, {:.2}], Shapley 기여도=[{:.2}, {:.2}, {:.2}]", w[0], w[1], w[2], phi[0], phi[1], phi[2]),
    )
}

fn p300_metml_v07_grand_unified_300_problem_master_pipeline() -> UseCaseResult {
    // Stage 1: Db4 Wavelet QC
    let raw_sig: Vec<f64> = (0..16).map(|i| (2.0 * PI * (i as f64) / 16.0).sin()).collect();
    let (a4, d4) = dwt_db4_1d(&raw_sig).unwrap();
    let qc_sig = idwt_db4_1d(&a4, &d4).unwrap();
    let qc_err = max_nan(qc_sig.iter().zip(raw_sig.iter()).map(|(a, b)| (a - b).abs()));

    // Stage 2: Hungarian Sensor-Sector Assignment
    let (assign_cost, _) = hungarian_min_cost_assignment(
        3,
        &[12.0, 4.0, 9.0, 7.0, 11.0, 3.0, 5.0, 8.0, 10.0],
    )
    .unwrap(); // 4 + 3 + 5 = 12.0

    // Stage 3: Lorenz-96 4D-Var + ETKF Assimilation
    let x_true = [8.2, 7.4, 8.6, 7.1, 8.3, 7.6];
    let prior_ens: Vec<Vec<f64>> = [-0.6, 0.0, 0.6]
        .iter()
        .map(|&d| x_true.iter().map(|&v| v - 0.5 + d).collect())
        .collect();
    let etkf = etkf_ensemble_update(&prior_ens, &[0, 2, 4], &[x_true[0], x_true[2], x_true[4]], 0.04, 1.01).unwrap();
    let xb: Vec<f64> = (0..6).map(|i| etkf.iter().map(|m| m[i]).sum::<f64>() / 3.0).collect();
    let obs_win = vec![x_true.iter().map(|&v| Some(v)).collect()];
    let var4d = lorenz96_4dvar_assimilate(
        Lorenz96FourDVarConfig {
            forcing_f: 8.0,
            dt: 0.05,
            sigma_b: 1.0,
            sigma_o: 0.05,
            lbfgs_iters: 25,
        },
        &xb,
        &obs_win,
    )
    .unwrap();
    let var4d_rmse = (var4d
        .x0_analysis
        .iter()
        .zip(x_true.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / (x_true.len() as f64))
        .sqrt();

    // Stage 4: 3D-SFNO + WENO5 Forecast & Stage 5: Sinkhorn OT + FSS + Conformal Bound
    let grid = LatLonGrid::gaussian(6, 12);
    let n_cells = grid.num_cells();
    let mut sfno3 = MultiChannelSfno::new(grid.clone(), 2, 3).unwrap();
    let mut x3 = Vec::with_capacity(2 * n_cells);
    let mut y3 = Vec::with_capacity(2 * n_cells);
    for ch in 0..2 {
        x3.extend(rossby_haurwitz_wave(&grid, 0.1 * (ch as f64), 3));
        y3.extend(rossby_haurwitz_wave(&grid, 0.1 * (ch as f64) + 0.15, 3));
    }
    let climo = vec![0.0; 2 * n_cells];
    let mut sfno_rmse = 1.0;
    for _ in 0..35 {
        sfno_rmse = sfno3.train_step(&x3, &y3, &climo, 0.55, 1.5).unwrap().mean_rmse;
    }
    let weno_front = weno5_periodic_advect_rk3(&[0.1, 0.2, 0.9, 0.9, 0.2, 0.1, 0.05, 0.05], 1.0, 1.0, 0.05, 4).unwrap();
    let ot = sinkhorn_optimal_transport(&[0.2, 0.8], &[0.22, 0.78], &[0.0, 1.0, 1.0, 0.0], 0.35, 200).unwrap();
    let fss = fractions_skill_score_2d(1, 8, &weno_front, &[0.1, 0.2, 0.9, 0.9, 0.2, 0.1, 0.05, 0.05], 0.5, 1).unwrap();
    let q90 = conformal_prediction_quantile(&[0.05, 0.08, 0.11, 0.14, 0.19, 0.22, 0.25, 0.31, 0.38], 0.10).unwrap();

    // Stage 6: FlashAttention-2 + Trained Korean BPE MetLm (RoPE + PagedKV + 2:4 Structured Sparsity)
    let fa = flash_attention_tiled_forward(
        FlashAttnConfig {
            seq_q: 4,
            seq_kv: 4,
            head_dim: 2,
            block_r: 2,
            block_c: 2,
            causal: true,
        },
        &[0.3; 8],
        &[0.2; 8],
        &[0.5; 8],
    )
    .unwrap();
    let corpus = "[MetML-v0.7 통합특보] 4D-Var·SFNO·WENO5·최적수송 검증 완료: 남해안 호우 LQR 수문제어 가동.";
    let tok = BpeTokenizer::train(&corpus.repeat(3), 276);
    let ids = tok.encode(corpus);
    let cfg = MetLmConfig {
        vocab_size: tok.vocab_size(),
        d_model: 24,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 2,
        ffn_dim: 48,
        max_seq_len: ids.len() + 16,
        rms_eps: 1e-5,
    };
    let mut lm = MetLm::new(cfg, 300);
    let mut opt = metml_nn::AdamW::new(&lm.param_sizes(), 2.5e-2, 0.01);
    let mut mon = metml_autograd::GradHealthMonitor::new();
    let mut lm_loss = 10.0_f32;
    for _ in 0..20 {
        lm_loss = lm
            .train_step(&ids[..ids.len() - 1], &ids[1..], &mut opt, &mut mon, 2.2e-2, 1.0)
            .unwrap()
            .0;
    }
    let mut kv = PagedKvCache::new(16, 8, cfg.d_model);
    let mut pages = Vec::new();
    let gen_ids = lm.generate_greedy(&ids[..4], 6, &mut kv, &mut pages).unwrap();
    let pruned_w = prune_2_to_4_structured_matrix(&[0.8_f32, -0.1, 0.5, 0.2], 1, 4, None).unwrap();
    let pruned = pruned_w.iter().filter(|&&v| v == 0.0).count();

    // Stage 7: Discrete LQR Floodgate Stabilization
    let lqr = dlqr_gain_and_riccati(2, 1, &[1.0, 0.1, 0.0, 0.98], &[0.005, 0.1], &[5.0, 0.0, 0.0, 1.0], &[0.1], 150).unwrap();

    let ok = qc_err < 1e-13
        && (assign_cost - 12.0).abs() < 1e-12
        && var4d.final_cost < var4d.initial_cost
        && var4d_rmse < 0.15
        && sfno_rmse < 0.03
        && ot.marginal_error < 1e-7
        && fss > 0.85
        && q90 > 0.2
        && fa.len() == 8
        && fa.iter().all(|v| v.is_finite())
        && lm_loss < 0.65
        && gen_ids.len() == 10
        && pruned == 2
        && lqr.k_gain[0] > 0.5;
    UseCaseResult::new(
        "P300",
        CAT24,
        "MetML v0.7 300문제 그랜드 마스터 통합(Db4·Hungarian·ETKF-4DVar·3D-SFNO·WENO5·Sinkhorn·FlashAttn·MetLm·LQR)",
        ok,
        format!(
            "4DVar({:.3},rmse={var4d_rmse:.4})->3D-SFNO({sfno_rmse:.4})->FSS({fss:.2})->Conformal(±{q90:.2})->MetLm(loss={lm_loss:.2})->LQR(K0={:.2})",
            var4d.final_cost, lqr.k_gain[0]
        ),
    )
}
