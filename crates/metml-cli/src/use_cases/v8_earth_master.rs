#![forbid(unsafe_code)]
//! Use Cases `P369`..=`P400`:
//! - Category 29 (`P369`..=`P388`): Weather Radar Dual-Pol & Doppler Unwrapping, Satellite Planck/SST & Rodgers OEM,
//!   Chapman/Leighton/Pasquill-Gifford Atmospheric Chemistry, Kessler Microphysics, FAO-56/Green-Ampt/Muskingum Hydrology,
//!   Snowpack/Stefan Sea-Ice Cryosphere, UNESCO Cabbeling/Munk Oceanography, Solar/Biometeorology, and Budyko-Sellers EBM
//! - Category 30 (`P389`..=`P400`): Cross-Domain Earth-System + Crypto + SciComp + Causal + Frontier v8 Fusion & `P400` Grand Master Pipeline

use super::UseCaseResult;
use core::f64::consts::PI;
use metml_autograd::GradHealthMonitor;
use metml_core::{
    convex_hull_monotone_chain, hamming84_secded_decode, hamming84_secded_encode, hmac_sha256,
    point_in_polygon_winding, polygon_area_and_centroid, shamir_reconstruct_gf_p,
    shamir_split_gf_p, sutherland_hodgman_clip_convex, KdTree2D,
};
use metml_nn::{
    aux_loss_free_moe_route_and_adapt, awq_salient_channel_quantize_int4,
    bonawitz_secure_aggregation_round, conditional_ot_flow_matching_1d,
    conformalized_quantile_regression_cqr, consistency_distill_one_step,
    dpo_preference_loss_and_grad, fno_spectral_conv_1d, gaussian_process_rbf_predict,
    isolation_forest_anomaly_scores, kaplan_meier_survival, linucb_select_arm,
    linucb_sherman_morrison_update, mamba2_ssd_dual_forward, ordinary_kriging_spherical_2d,
    pearl_backdoor_ate_discrete, pinn_1d_helmholtz_collocation, quantile_pinball_linear_fit,
    ransac_line_fit_2d, ties_merge_task_vectors, twin_q_clipped_double_backup, AdamW,
    BpeTokenizer, GprRbfConfig, MetLm, MetLmConfig, PagedKvCache, PinnHelmholtzConfig,
    SphericalVariogram,
};
use metml_tensor::{
    chebyshev_helmholtz_bvp_1d, dlqr_gain_and_riccati, nmf_lee_seung, velocity_verlet_symplectic,
};
use metml_weather::{
    apparent_windchill_and_wbgt, budyko_sellers_ebm_equilibrium, chapman_ozone_production_profile,
    degree_day_snowpack_balance, doppler_velocity_unwrap_1d, etkf_ensemble_update,
    gaussian_plume_ground_conc_ug_m3, green_ampt_infiltration_step,
    kessler_warm_rain_microphysics_step, leighton_nox_o3_implicit_step, lorenz96_4dvar_assimilate,
    lorenz96_rk4_step, munk_western_boundary_streamfunction, muskingum_channel_routing,
    penman_monteith_fao56_et0_mm_day, planck_radiance_and_brightness_temp,
    radar_zr_and_dualpol_rainrate, rodgers_optimal_estimation_retrieval, rossby_haurwitz_wave,
    seawater_unesco_density_kg_m3, solar_toa_daily_insolation_wm2, split_window_sst_retrieval,
    stefan_sea_ice_thickness_m, weno5_periodic_advect_rk3, ChapmanLayerConfig, LatLonGrid,
    Lorenz96FourDVarConfig, MultiChannelSfno,
};

const CAT29: &str = "29. 기상레이더·위성복사전달·대기화학·수문빙권·생물기상";
const CAT30: &str = "30. 지구시스템 초융합·보안원격탐사·400문제 그랜드 마스터";

#[inline]
fn max_nan(it: impl IntoIterator<Item = f64>) -> f64 {
    it.into_iter().fold(0.0_f64, |acc, x| {
        if acc.is_nan() || x.is_nan() {
            f64::NAN
        } else {
            acc.max(x)
        }
    })
}

pub fn run_p369_to_p400() -> Vec<UseCaseResult> {
    vec![
        p369_radar_zr_vs_dualpol_hail_core_qpe(),
        p370_dualpol_kdp_heavy_tropical_rainband_scaling(),
        p371_doppler_nyquist_tornado_mesocyclone_unwrapping(),
        p372_codata_planck_ir_window_radiance_inversion(),
        p373_geostationary_split_window_sst_moisture_correction(),
        p374_rodgers_oem_4layer_ir_sounder_temperature_retrieval(),
        p375_chapman_stratospheric_ozone_photolysis_zenith_shift(),
        p376_leighton_stiff_nox_o3_implicit_photostationary_conservation(),
        p377_pasquill_gifford_gaussian_plume_convective_vs_stable(),
        p378_kessler_warm_rain_microphysics_exact_water_conservation(),
        p379_fao56_penman_monteith_summer_drought_vs_winter_et0(),
        p380_green_ampt_cloudburst_infiltration_and_hortonian_runoff(),
        p381_muskingum_river_flood_wave_attenuation_and_volume_closure(),
        p382_degree_day_alpine_snowpack_accumulation_and_freshet_budget(),
        p383_stefan_arctic_sea_ice_sublinear_insulation_growth(),
        p384_unesco_eos80_seawater_isopycnal_cabbeling_densification(),
        p385_munk_western_boundary_current_transport_overshoot(),
        p386_solar_toa_solstice_arctic_midnight_sun_vs_polar_night(),
        p387_biometeorology_arctic_blizzard_windchill_and_tropical_wbgt(),
        p388_budyko_sellers_1d_ebm_ice_albedo_climate_bistability(),
        p389_fusion_dualpol_radar_doppler_unwrap_and_rodgers_oem(),
        p390_fusion_storm_hull_basin_clipping_hamming84_and_hmac_bulletin(),
        p391_fusion_chebyshev_helmholtz_and_symplectic_verlet_internal_wave(),
        p392_fusion_leighton_photochem_plume_and_nmf_aerosol_apportionment(),
        p393_fusion_snowmelt_et0_green_ampt_and_muskingum_catchment_closure(),
        p394_fusion_iforest_qc_ransac_shear_and_pearl_backdoor_aerosol_ate(),
        p395_fusion_kdtree_kriging_gpr_and_cqr_wind_gust_intervals(),
        p396_fusion_mamba2_ssd_aux_free_moe_and_awq_int4_quantization(),
        p397_fusion_fno_resolution_invariance_pinn_helmholtz_and_flow_matching(),
        p398_fusion_linucb_radar_twin_q_secagg_and_ties_adapter_merging(),
        p399_fusion_budyko_bistability_cabbeling_and_kaplan_meier_megadrought(),
        p400_metml_v08_grand_master_400_problem_earth_ai_pipeline(),
    ]
}

// ============================================================================
// Category 29: P369..=P388 (metml_weather::earth_system)
// ============================================================================

fn p369_radar_zr_vs_dualpol_hail_core_qpe() -> UseCaseResult {
    // Light stratiform rain (32 dBZ, Z_DR = 0.8 dB, K_DP = 0.05 deg/km) vs hail-contaminated 58 dBZ core
    let (r_zr_strat, r_dp_strat) = radar_zr_and_dualpol_rainrate(32.0, 0.8, 0.05).unwrap();
    let (r_zr_hail, r_dp_hail) = radar_zr_and_dualpol_rainrate(58.0, 0.3, 1.1).unwrap();

    let strat_diff = (r_zr_strat - r_dp_strat).abs();
    let all_finite = r_zr_strat.is_finite()
        && r_dp_strat.is_finite()
        && r_zr_hail.is_finite()
        && r_dp_hail.is_finite()
        && strat_diff.is_finite();
    let ok = all_finite
        && (2.0..=5.5).contains(&r_zr_strat)
        && strat_diff < 1.5
        && r_zr_hail > 120.0
        && (30.0..=60.0).contains(&r_dp_hail)
        && r_zr_hail > 3.0 * r_dp_hail;

    UseCaseResult::new(
        "P369",
        CAT29,
        "기상레이더 Marshall-Palmer Z-R vs 이중편파(Z_H, Z_DR, K_DP) 층운형 강우 일치 및 58dBZ 우박코어 과대추정 억제",
        ok,
        format!(
            "층운 32dBZ: Z-R={r_zr_strat:.2}/DualPol={r_dp_strat:.2}mm/h | 우박 58dBZ: Z-R={r_zr_hail:.1} vs DualPol={r_dp_hail:.1}mm/h"
        ),
    )
}

fn p370_dualpol_kdp_heavy_tropical_rainband_scaling() -> UseCaseResult {
    let kdps = [0.5, 1.5, 2.5, 3.5];
    let mut rates = Vec::with_capacity(kdps.len());
    for &kdp in &kdps {
        let (_, r_dp) = radar_zr_and_dualpol_rainrate(48.0, 1.5, kdp).unwrap();
        rates.push(r_dp);
    }
    // Positive oblate raindrop Z_DR correction at fixed K_DP = 2.0 deg/km
    let (_, r_zdr_small) = radar_zr_and_dualpol_rainrate(48.0, 0.8, 2.0).unwrap();
    let (_, r_zdr_oblate) = radar_zr_and_dualpol_rainrate(48.0, 2.8, 2.0).unwrap();

    let scaling_ratio = rates[3] / rates[0];
    let exact_ratio = (3.5_f64 / 0.5_f64).powf(0.822);
    let scaling_err = (scaling_ratio - exact_ratio).abs();
    let peak_rate = max_nan(rates.iter().copied());
    let all_finite = peak_rate.is_finite()
        && scaling_err.is_finite()
        && r_zdr_small.is_finite()
        && r_zdr_oblate.is_finite();
    let monotone = rates.windows(2).all(|w| w[1] > w[0]);
    let ok = all_finite
        && monotone
        && scaling_err < 1e-12
        && peak_rate > 90.0
        && r_zdr_oblate < r_zdr_small
        && r_zdr_oblate > 0.65 * r_zdr_small;

    UseCaseResult::new(
        "P370",
        CAT29,
        "이중편파 레이더 K_DP(0.5->3.5 deg/km) 열대 강우대 준선형 스케일링 및 편평 우적(Z_DR>0) 입경 보정 검증",
        ok,
        format!(
            "R(0.5)={:.1}->R(3.5)={peak_rate:.1}mm/h (배율={scaling_ratio:.3}x, 오차={scaling_err:.1e}), Z_DR보정 {r_zdr_small:.1}->{r_zdr_oblate:.1}mm/h",
            rates[0]
        ),
    )
}

fn p371_doppler_nyquist_tornado_mesocyclone_unwrapping() -> UseCaseResult {
    let v_nyq = 25.0_f64;
    let two_vn = 2.0 * v_nyq;
    let n_gates = 41usize;
    let v_true: Vec<f64> = (0..n_gates)
        .map(|i| {
            let theta = 2.0 * PI * (i as f64) / ((n_gates - 1) as f64);
            -48.0 * theta.sin()
        })
        .collect();
    let folded: Vec<f64> = v_true
        .iter()
        .map(|&v| v - two_vn * (v / two_vn).round())
        .collect();

    let unwrapped = doppler_velocity_unwrap_1d(&folded, v_nyq).unwrap();
    let max_folded_abs = max_nan(folded.iter().map(|v| v.abs()));
    let max_alias_jump = max_nan(
        folded
            .iter()
            .zip(v_true.iter())
            .map(|(vf, vt)| (vf - vt).abs()),
    );
    let max_err = max_nan(
        unwrapped
            .iter()
            .zip(v_true.iter())
            .map(|(vu, vt)| (vu - vt).abs()),
    );
    let peak_recovered = max_nan(unwrapped.iter().map(|v| v.abs()));

    let ok = max_folded_abs.is_finite()
        && max_alias_jump.is_finite()
        && max_err.is_finite()
        && peak_recovered.is_finite()
        && max_folded_abs <= v_nyq + 1e-12
        && max_alias_jump > 49.0
        && (peak_recovered - 48.0).abs() < 1e-12
        && max_err < 1e-12;

    UseCaseResult::new(
        "P371",
        CAT29,
        "S-밴드 도플러 기상레이더 나이퀴스트 속도 접힘(v_nyq=25m/s) Itoh 위상 언래핑 ±48m/s 토네이도 메소사이클론 복원",
        ok,
        format!(
            "접힘범위 |v_fold|<={max_folded_abs:.1}m/s -> 복원 최대속도 ±{peak_recovered:.1}m/s, 최대 복원오차={max_err:.2e} m/s"
        ),
    )
}

fn p372_codata_planck_ir_window_radiance_inversion() -> UseCaseResult {
    let wl_um = 10.8_f64;
    let temps_k = [210.0, 235.0, 260.0, 285.0, 310.0];
    let mut rads = Vec::with_capacity(temps_k.len());
    let mut tbs = Vec::with_capacity(temps_k.len());

    for &t in &temps_k {
        let rad = planck_radiance_and_brightness_temp(wl_um, t, false).unwrap();
        let tb = planck_radiance_and_brightness_temp(wl_um, rad, true).unwrap();
        rads.push(rad);
        tbs.push(tb);
    }

    let max_inv_err = max_nan(
        tbs.iter()
            .zip(temps_k.iter())
            .map(|(tb, t)| (tb - t).abs()),
    );
    let max_rad = max_nan(rads.iter().copied());
    let monotone = rads.windows(2).all(|w| w[1] > w[0]);
    let ok = max_inv_err.is_finite()
        && max_rad.is_finite()
        && rads.iter().all(|r| r.is_finite() && *r > 0.0)
        && monotone
        && max_inv_err < 1e-12;

    UseCaseResult::new(
        "P372",
        CAT29,
        "CODATA 정확 상수 10.8μm 적외 대기창 Planck 분광복사휘도 정방향 산출 및 밝기온도(T_b) 기계정밀도 역산",
        ok,
        format!(
            "210K..310K 분광복사휘도={:.2}..{max_rad:.2} W/(m^2·sr·μm), 최대 밝기온도 역산오차={max_inv_err:.2e} K",
            rads[0]
        ),
    )
}

fn p373_geostationary_split_window_sst_moisture_correction() -> UseCaseResult {
    // T_11 - T_12 = 1.8 K moist marine boundary-layer differential water-vapor depression
    let tb_11 = 297.2_f64;
    let tb_12 = 295.4_f64;
    let sst_nadir = split_window_sst_retrieval(tb_11, tb_12, 0.0).unwrap();
    let sst_slant45 = split_window_sst_retrieval(tb_11, tb_12, 45.0).unwrap();

    let nadir_corr = sst_nadir - tb_11;
    let slant_extra = sst_slant45 - sst_nadir;
    let ok = sst_nadir.is_finite()
        && sst_slant45.is_finite()
        && nadir_corr.is_finite()
        && slant_extra.is_finite()
        && sst_nadir > tb_11 + 3.5
        && sst_slant45 > sst_nadir + 0.35;

    UseCaseResult::new(
        "P373",
        CAT29,
        "정지궤도 위성 분리창(11μm/12μm, ΔT=1.8K) 해수면온도(SST) 습윤 경계층 수증기 감쇠 및 45° 경사경로 보정",
        ok,
        format!(
            "T11={tb_11:.2}K -> 직하점 SST={sst_nadir:.2}K(+{nadir_corr:.2}K), 45° 경사관측 SST={sst_slant45:.2}K(+{slant_extra:.2}K 추가보정)"
        ),
    )
}

fn p374_rodgers_oem_4layer_ir_sounder_temperature_retrieval() -> UseCaseResult {
    let n = 4usize;
    let m = 4usize;
    let x_true = [292.0, 274.0, 251.0, 224.0];
    let x_prior = [286.0, 279.0, 246.0, 229.0];
    let s_a_diag = [36.0, 36.0, 36.0, 36.0]; // prior std = 6.0 K
    let k_jac = [
        0.85, 0.20, 0.02, 0.00, //
        0.18, 0.78, 0.16, 0.02, //
        0.03, 0.18, 0.74, 0.15, //
        0.00, 0.04, 0.18, 0.68, //
    ];
    let s_eps_diag = [0.64, 0.64, 1.00, 1.44];
    let mut y_obs = [0.0_f64; 4];
    for (r, slot) in y_obs.iter_mut().enumerate() {
        let mut s = 0.0;
        for c in 0..n {
            s += k_jac[r * n + c] * x_true[c];
        }
        *slot = s;
    }

    let oem = rodgers_optimal_estimation_retrieval(
        n,
        m,
        &x_prior,
        &s_a_diag,
        &k_jac,
        &s_eps_diag,
        &y_obs,
    )
    .unwrap();

    let rmse_prior = (x_prior
        .iter()
        .zip(x_true.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / (n as f64))
        .sqrt();
    let rmse_post = (oem
        .x_hat
        .iter()
        .zip(x_true.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / (n as f64))
        .sqrt();
    let max_post_std = max_nan(oem.posterior_std.iter().copied());
    let layerwise_improved = (0..n).all(|i| {
        oem.posterior_std[i].is_finite()
            && oem.posterior_std[i] < s_a_diag[i].sqrt()
            && (oem.x_hat[i] - x_true[i]).abs() < (x_prior[i] - x_true[i]).abs()
    });
    let ok = oem.dfs_signal.is_finite()
        && rmse_prior.is_finite()
        && rmse_post.is_finite()
        && max_post_std.is_finite()
        && oem.dfs_signal > 2.0
        && oem.dfs_signal < 4.0
        && layerwise_improved
        && rmse_post < 0.25 * rmse_prior;

    UseCaseResult::new(
        "P374",
        CAT29,
        "Rodgers (2000) 최적추정법(OEM) 4층 위성 적외사운더 연직 기온 역산 불확실성 수축 및 신호자유도(DFS>2) 검증",
        ok,
        format!(
            "DFS={:.2}/4.0, 프로파일 RMSE {rmse_prior:.2}K -> {rmse_post:.3}K, 사후 표준편차 최대={max_post_std:.2}K (< 사전 6.0K)",
            oem.dfs_signal
        ),
    )
}

fn p375_chapman_stratospheric_ozone_photolysis_zenith_shift() -> UseCaseResult {
    let alts_km: Vec<f64> = (0..=600).map(|k| (k as f64) * 0.1).collect(); // 0.0..60.0 km
    let cfg_0 = ChapmanLayerConfig {
        scale_height_km: 7.2,
        surface_n0_cm3: 5.2e18,
        sigma_abs_cm2: 8.0e-24,
        solar_flux_inf: 1.5e13,
        zenith_deg: 0.0,
    };
    let cfg_60 = ChapmanLayerConfig {
        zenith_deg: 60.0,
        ..cfg_0
    };

    let (q_0, z_max_0) = chapman_ozone_production_profile(&alts_km, cfg_0).unwrap();
    let (q_60, z_max_60) = chapman_ozone_production_profile(&alts_km, cfg_60).unwrap();

    let (idx_0, _) = q_0
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let (idx_60, _) = q_60
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let q_peak_0 = max_nan(q_0.iter().copied());
    let q_peak_60 = max_nan(q_60.iter().copied());
    let expected_shift = 7.2 * 2.0_f64.ln(); // H * ln(sec 60°) = H * ln(2)
    let shift_err = ((z_max_60 - z_max_0) - expected_shift).abs();

    let ok = z_max_0.is_finite()
        && z_max_60.is_finite()
        && q_peak_0.is_finite()
        && q_peak_60.is_finite()
        && shift_err.is_finite()
        && (20.0..=30.0).contains(&z_max_0)
        && (20.0..=30.0).contains(&z_max_60)
        && z_max_60 > z_max_0 + 4.5
        && alts_km[idx_60] > alts_km[idx_0] + 4.5
        && q_peak_0 > q_peak_60
        && shift_err < 1e-12;

    UseCaseResult::new(
        "P375",
        CAT29,
        "Chapman 성층권 오존층 UV-C 산소 광해리 생성률 중부성층권(20–30km) 극대 및 태양천정각(0°->60°) 상향 이동",
        ok,
        format!(
            "천정각 0° z_max={z_max_0:.2}km -> 60° z_max={z_max_60:.2}km (+{:.2}km 상향, 이론 H·ln2 오차={shift_err:.1e})",
            z_max_60 - z_max_0
        ),
    )
}

fn p376_leighton_stiff_nox_o3_implicit_photostationary_conservation() -> UseCaseResult {
    let (no0, no2_0, o3_0) = (25.0_f64, 10.0_f64, 40.0_f64);
    let nox0 = no0 + no2_0;
    let ox0 = o3_0 + no2_0;
    let j_no2 = 0.008_f64;
    let k_no_o3 = 4.0e-4_f64;

    // Large stiff timestep dt = 600 s (>> chemical relaxation timescale ~60 s)
    let (no, no2, o3) =
        leighton_nox_o3_implicit_step(no0, no2_0, o3_0, j_no2, k_no_o3, 600.0, 12).unwrap();

    let nox_err = ((no + no2) - nox0).abs();
    let ox_err = ((o3 + no2) - ox0).abs();
    let phi = (k_no_o3 * no * o3) / (j_no2 * no2);
    let phi_err = (phi - 1.0).abs();

    let ok = no.is_finite()
        && no2.is_finite()
        && o3.is_finite()
        && nox_err.is_finite()
        && ox_err.is_finite()
        && phi_err.is_finite()
        && no > 0.0
        && no2 > 0.0
        && o3 > 0.0
        && nox_err < 1e-12
        && ox_err < 1e-12
        && phi_err < 1e-8;

    UseCaseResult::new(
        "P376",
        CAT29,
        "대류권 Leighton NO-NO2-O3 강성(Stiff, Δt=600s) 암시적 광화학 적분 NOx·Ox 보존 및 광정상비(Φ≈1.0) 수렴",
        ok,
        format!(
            "평형 [NO]={no:.2}, [NO2]={no2:.2}, [O3]={o3:.2}ppb | NOx오차={nox_err:.1e}, Ox오차={ox_err:.1e}, Φ={phi:.6}"
        ),
    )
}

fn p377_pasquill_gifford_gaussian_plume_convective_vs_stable() -> UseCaseResult {
    // Elevated 60 m stack SO2 emission (Q = 80 g/s, u = 4 m/s): scan downwind 50 m .. 15,000 m
    let xs: Vec<f64> = (1..=300).map(|k| (k as f64) * 50.0).collect();
    let mut conc_a = Vec::with_capacity(xs.len());
    let mut conc_f = Vec::with_capacity(xs.len());
    for &x in &xs {
        conc_a.push(gaussian_plume_ground_conc_ug_m3(x, 0.0, 80.0, 4.0, 60.0, 'A').unwrap());
        conc_f.push(gaussian_plume_ground_conc_ug_m3(x, 0.0, 80.0, 4.0, 60.0, 'F').unwrap());
    }

    let (idx_a, _) = conc_a
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let (idx_f, _) = conc_f
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let x_peak_a = xs[idx_a];
    let x_peak_f = xs[idx_f];
    let c_peak_a = max_nan(conc_a.iter().copied());
    let c_peak_f = max_nan(conc_f.iter().copied());

    let ok = x_peak_a.is_finite()
        && x_peak_f.is_finite()
        && c_peak_a.is_finite()
        && c_peak_f.is_finite()
        && x_peak_a <= 350.0
        && x_peak_f >= 4500.0
        && x_peak_f > 15.0 * x_peak_a
        && c_peak_a > c_peak_f;

    UseCaseResult::new(
        "P377",
        CAT29,
        "Briggs Pasquill-Gifford 가우시안 플룸 60m 굴뚝 SO2 주간 대류불안정('A') vs 야간 강안정('F') 지표 최대농도 풍하 이동",
        ok,
        format!(
            "불안정('A') 지표피크 x={x_peak_a:.0}m({c_peak_a:.1}μg/m^3) vs 야간안정('F') x={x_peak_f:.0}m({c_peak_f:.1}μg/m^3, {:.1}x 원거리)",
            x_peak_f / x_peak_a
        ),
    )
}

fn p378_kessler_warm_rain_microphysics_exact_water_conservation() -> UseCaseResult {
    let (mut qv, mut qc, mut qr) = (0.0175_f64, 0.0018_f64, 0.0002_f64);
    let q_tot0 = qv + qc + qr;
    let qvs_sat = 0.0140_f64;
    let mut neg_species = 0usize;
    let mut step_errs = Vec::with_capacity(15);

    for _ in 0..15 {
        let (nv, nc, nr) =
            kessler_warm_rain_microphysics_step(qv, qc, qr, qvs_sat, 20.0).unwrap();
        if nv < 0.0 || nc < 0.0 || nr < 0.0 {
            neg_species += 1;
        }
        step_errs.push(((nv + nc + nr) - q_tot0).abs());
        qv = nv;
        qc = nc;
        qr = nr;
    }

    // Also verify unsaturated sub-cloud rain evaporation branch
    let (qv_ev, qc_ev, qr_ev) =
        kessler_warm_rain_microphysics_step(0.0060, 0.0, 0.0025, 0.0150, 90.0).unwrap();
    if qv_ev < 0.0 || qc_ev < 0.0 || qr_ev < 0.0 {
        neg_species += 1;
    }
    step_errs.push(((qv_ev + qc_ev + qr_ev) - 0.0085).abs());

    let max_mass_err = max_nan(step_errs);
    let ok = qv.is_finite()
        && qc.is_finite()
        && qr.is_finite()
        && max_mass_err.is_finite()
        && neg_species == 0
        && qr > 0.0025
        && qv_ev > 0.0060
        && qr_ev < 0.0025
        && max_mass_err < 1e-15;

    UseCaseResult::new(
        "P378",
        CAT29,
        "Kessler 온난우 구름미세물리(과포화 응결·자동변환·포집·증발) 총수분 비습(q_v+q_c+q_r) 기계정밀도 보존",
        ok,
        format!(
            "빗물 q_r 0.20->={:.2}g/kg 성장, 음수 종={neg_species}건, 총수분 보존 최대오차={max_mass_err:.2e} kg/kg",
            qr * 1e3
        ),
    )
}

fn p379_fao56_penman_monteith_summer_drought_vs_winter_et0() -> UseCaseResult {
    let et0_summer =
        penman_monteith_fao56_et0_mm_day(18.5, 0.5, 33.0, 3.8, 28.0, 100.5).unwrap();
    let et0_winter =
        penman_monteith_fao56_et0_mm_day(3.2, 0.2, 4.0, 1.2, 88.0, 101.8).unwrap();

    let ok = et0_summer.is_finite()
        && et0_winter.is_finite()
        && et0_summer > 5.0
        && et0_winter < 1.5
        && et0_winter > 0.1;

    UseCaseResult::new(
        "P379",
        CAT29,
        "FAO-56 Penman-Monteith 기준작물 증발산량(ET0) 하계 복사-이류 가뭄(>5mm/day) vs 동계 저온습윤(<1.5mm/day)",
        ok,
        format!(
            "하계 폭염·건조풍 ET0={et0_summer:.2} mm/day (>5.0) vs 동계 저온습윤 ET0={et0_winter:.2} mm/day (<1.5)"
        ),
    )
}

fn p380_green_ampt_cloudburst_infiltration_and_hortonian_runoff() -> UseCaseResult {
    let dt_hr = 0.25_f64;
    let rain_step_mm = 18.0_f64; // 72 mm/hr cloudburst over sandy-loam soil (K_sat = 12 mm/hr)
    let mut cum_f = 2.0_f64;
    let f_init = cum_f;
    let mut tot_rain = 0.0_f64;
    let mut tot_runoff = 0.0_f64;
    let mut infil_rates = Vec::with_capacity(6);
    let mut partition_errs = Vec::with_capacity(6);

    for _ in 0..6 {
        let (f_next, df, ro) =
            green_ampt_infiltration_step(cum_f, 12.0, 110.0, 0.28, rain_step_mm, dt_hr).unwrap();
        partition_errs.push(((df + ro) - rain_step_mm).abs());
        infil_rates.push(df / dt_hr);
        cum_f = f_next;
        tot_rain += rain_step_mm;
        tot_runoff += ro;
    }

    let max_part_err = max_nan(partition_errs);
    let total_closure_err = (((cum_f - f_init) + tot_runoff) - tot_rain).abs();
    let rate_decreasing = infil_rates.windows(2).all(|w| w[1] < w[0]);

    let ok = cum_f.is_finite()
        && tot_runoff.is_finite()
        && max_part_err.is_finite()
        && total_closure_err.is_finite()
        && rate_decreasing
        && tot_runoff > 20.0
        && max_part_err < 1e-12
        && total_closure_err < 1e-12;

    UseCaseResult::new(
        "P380",
        CAT29,
        "암시적 뉴턴 Green-Ampt 집중호우 습윤전선 토양침투율 감쇠 및 Hortonian 지표 돌발홍수 유출 수지 보존",
        ok,
        format!(
            "침투율 {:.1}->{:.1}mm/h 단조감소, 누적침투={:.1}mm/유출={tot_runoff:.1}mm, 수지오차={max_part_err:.2e}mm",
            infil_rates[0],
            infil_rates[5],
            cum_f - f_init
        ),
    )
}

fn p381_muskingum_river_flood_wave_attenuation_and_volume_closure() -> UseCaseResult {
    let mut inflow = vec![15.0_f64; 72];
    let storm = [25.0, 60.0, 145.0, 240.0, 185.0, 115.0, 70.0, 42.0, 26.0, 19.0];
    for (offset, &q) in storm.iter().enumerate() {
        inflow[2 + offset] = q; // peak at index 5 (240 m^3/s)
    }

    let outflow = muskingum_channel_routing(&inflow, 3.0, 0.15, 1.0).unwrap();
    let max_in = max_nan(inflow.iter().copied());
    let max_out = max_nan(outflow.iter().copied());
    let (argmax_in, _) = inflow
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let (argmax_out, _) = outflow
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();

    let vol_in: f64 = inflow.iter().sum();
    let vol_out: f64 = outflow.iter().sum();
    let rel_vol_err = (vol_in - vol_out).abs() / vol_in;

    let ok = max_in.is_finite()
        && max_out.is_finite()
        && rel_vol_err.is_finite()
        && max_out < 0.85 * max_in
        && max_out > 100.0
        && argmax_out > argmax_in
        && rel_vol_err < 1e-4;

    UseCaseResult::new(
        "P381",
        CAT29,
        "Muskingum 하도 홍수파 추적 첨두유량 감쇠(max_out < max_in), 도달 지체시간 및 총 홍수체적 보존(<0.01%)",
        ok,
        format!(
            "첨두유량 {max_in:.1}(t={argmax_in}h) -> {max_out:.1}m^3/s(t={argmax_out}h), 총유출 체적오차={:.4}%",
            rel_vol_err * 100.0
        ),
    )
}

fn p382_degree_day_alpine_snowpack_accumulation_and_freshet_budget() -> UseCaseResult {
    let temps_c = [
        -8.0, -6.5, -5.0, -3.5, -4.0, -2.0, -1.0, 0.0, 1.8, 3.5, 5.2, 7.0, 8.5, 6.0, 9.5, 11.0,
        -1.5, 3.0, 6.5, 8.0,
    ];
    let precip_mm = [
        18.0, 24.0, 15.0, 30.0, 12.0, 22.0, 16.0, 8.0, 5.0, 0.0, 12.0, 0.0, 6.0, 0.0, 14.0, 0.0,
        9.0, 0.0, 4.0, 0.0,
    ];

    let (swe, runoff) = degree_day_snowpack_balance(&temps_c, &precip_mm, 3.8, 0.0).unwrap();
    let peak_swe = max_nan(swe.iter().copied());
    let peak_runoff = max_nan(runoff.iter().copied());
    let total_p: f64 = precip_mm.iter().sum();
    let total_q: f64 = runoff.iter().sum();
    let swe_end = *swe.last().unwrap();
    let budget_err = (total_p - (swe_end + total_q)).abs();

    let ok = peak_swe.is_finite()
        && peak_runoff.is_finite()
        && swe_end.is_finite()
        && budget_err.is_finite()
        && peak_swe >= 140.0
        && peak_runoff > 35.0
        && budget_err < 1e-12;

    UseCaseResult::new(
        "P382",
        CAT29,
        "온도지수(Degree-Day) 고산 동계 적설축적(SWE) 및 춘계 융설(Freshet) 유출 계절 물수지 기계정밀도 보존",
        ok,
        format!(
            "최대 적설수량 SWE={peak_swe:.1}mm, 최대 융설·강우유출={peak_runoff:.1}mm/day, 물수지 오차={budget_err:.2e}mm"
        ),
    )
}

fn p383_stefan_arctic_sea_ice_sublinear_insulation_growth() -> UseCaseResult {
    let h_fdd_300 = stefan_sea_ice_thickness_m(0.0, 300.0, 2.1, 917.0, 3.34e5).unwrap();
    let h_fdd_1200 = stefan_sea_ice_thickness_m(0.0, 1200.0, 2.1, 917.0, 3.34e5).unwrap();
    let h_multiyear = stefan_sea_ice_thickness_m(1.5, 1200.0, 2.1, 917.0, 3.34e5).unwrap();

    let ratio_4x = h_fdd_1200 / h_fdd_300;
    let ratio_err = (ratio_4x - 2.0).abs();
    let myi_gain = h_multiyear - 1.5;

    let ok = h_fdd_300.is_finite()
        && h_fdd_1200.is_finite()
        && h_multiyear.is_finite()
        && ratio_err.is_finite()
        && h_fdd_300 > 0.5
        && ratio_err < 1e-12
        && myi_gain < 0.45 * h_fdd_1200;

    UseCaseResult::new(
        "P383",
        CAT29,
        "Stefan 북극 해빙 열역학 성장 방정식 단열 음의 피드백(4배 동결도일 FDD -> 정확히 2배 해빙 두께) 검증",
        ok,
        format!(
            "FDD 300->1200: 두께 {h_fdd_300:.3}m->{h_fdd_1200:.3}m (배율={ratio_4x:.6}x, 오차={ratio_err:.1e}), 다년생빙 추가성장={myi_gain:.3}m"
        ),
    )
}

fn p384_unesco_eos80_seawater_isopycnal_cabbeling_densification() -> UseCaseResult {
    // Subpolar cold fresher water (S1 = 33.8 PSU, T1 = 1.0 C)
    let (s1, t1) = (33.8_f64, 1.0_f64);
    let rho1 = seawater_unesco_density_kg_m3(s1, t1).unwrap();

    // Find exact isopycnal warm salty subtropical end-member at T2 = 15.0 C via 60-step bisection
    let t2 = 15.0_f64;
    let mut lo_s = 33.8_f64;
    let mut hi_s = 40.0_f64;
    for _ in 0..60 {
        let mid_s = 0.5 * (lo_s + hi_s);
        let rho_mid = seawater_unesco_density_kg_m3(mid_s, t2).unwrap();
        if rho_mid < rho1 {
            lo_s = mid_s;
        } else {
            hi_s = mid_s;
        }
    }
    let s2 = 0.5 * (lo_s + hi_s);
    let rho2 = seawater_unesco_density_kg_m3(s2, t2).unwrap();

    // 50:50 isobaric mixing produces cabbeling densification strictly denser than BOTH parents!
    let rho_mix = seawater_unesco_density_kg_m3(0.5 * (s1 + s2), 0.5 * (t1 + t2)).unwrap();
    let parent_max = max_nan([rho1, rho2]);
    let parent_diff = (rho1 - rho2).abs();
    let cabbeling_excess = rho_mix - parent_max;

    let ok = rho1.is_finite()
        && rho2.is_finite()
        && rho_mix.is_finite()
        && parent_max.is_finite()
        && parent_diff.is_finite()
        && cabbeling_excess.is_finite()
        && parent_diff < 1e-11
        && cabbeling_excess > 0.12;

    UseCaseResult::new(
        "P384",
        CAT29,
        "UNESCO EOS-80 해수 상태방정식 등밀도 수괴(ρ1=ρ2) 50:50 혼합 비선형 고밀도화(Cabbeling, ρ_mix > max(ρ1,ρ2))",
        ok,
        format!(
            "수괴1({s1:.2}PSU,1C)=수괴2({s2:.2}PSU,15C)={rho1:.3}kg/m^3(|Δρ|={parent_diff:.1e}) -> 혼합수괴={rho_mix:.3}(+{cabbeling_excess:.3}kg/m^3 침강)"
        ),
    )
}

fn p385_munk_western_boundary_current_transport_overshoot() -> UseCaseResult {
    let xs: Vec<f64> = (0..=400).map(|i| (i as f64) * 0.0025).collect();
    let psi = munk_western_boundary_streamfunction(&xs, 0.015).unwrap();
    let psi_max = max_nan(psi.iter().copied());
    let (idx_peak, _) = psi
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    // Offshore recirculation counter-current: d(psi)/dx right after peak is more negative than Sverdrup -1.0
    let offshore_slope = (psi[idx_peak + 8] - psi[idx_peak]) / (xs[idx_peak + 8] - xs[idx_peak]);

    let ok = psi_max.is_finite()
        && offshore_slope.is_finite()
        && psi[0].abs() < 1e-12
        && psi[400].abs() < 1e-6
        && psi_max > 1.07
        && offshore_slope < -1.5;

    UseCaseResult::new(
        "P385",
        CAT29,
        "Munk (1950) 수평와점성 서안경계류 유선함수 연안 수송량 오버슈트(ψ_max > 1.07) 및 외해 재순환 역류 검증",
        ok,
        format!(
            "서안 최대 수송 유선함수 ψ_max={psi_max:.4}(x/L={:.3}) > Sverdrup 1.00, 외해 역류기울기 dψ/dx={offshore_slope:.2}",
            xs[idx_peak]
        ),
    )
}

fn p386_solar_toa_solstice_arctic_midnight_sun_vs_polar_night() -> UseCaseResult {
    let (q_arctic, hrs_arctic) = solar_toa_daily_insolation_wm2(85.0, 172, 1361.0).unwrap();
    let (q_eq, hrs_eq) = solar_toa_daily_insolation_wm2(0.0, 172, 1361.0).unwrap();
    let (q_antarctic, hrs_antarctic) = solar_toa_daily_insolation_wm2(-85.0, 172, 1361.0).unwrap();

    let ok = q_arctic.is_finite()
        && hrs_arctic.is_finite()
        && q_eq.is_finite()
        && hrs_eq.is_finite()
        && q_antarctic.is_finite()
        && hrs_antarctic.is_finite()
        && (hrs_arctic - 24.0).abs() < 1e-12
        && q_arctic > 500.0
        && q_arctic > q_eq
        && q_antarctic == 0.0
        && hrs_antarctic == 0.0;

    UseCaseResult::new(
        "P386",
        CAT29,
        "하지(Day=172) 대기상단(TOA) 일평균 태양복사 북극 백야(24.0h, 적도 초과 입사) vs 남극 극야(0.0h, 0 W/m^2)",
        ok,
        format!(
            "북위85° 백야={hrs_arctic:.1}h/Q={q_arctic:.1}W/m^2 (> 적도 {q_eq:.1}W/m^2) vs 남위85° 극야={hrs_antarctic:.1}h/Q={q_antarctic:.1}W/m^2"
        ),
    )
}

fn p387_biometeorology_arctic_blizzard_windchill_and_tropical_wbgt() -> UseCaseResult {
    let (wc_blizzard, _) = apparent_windchill_and_wbgt(-15.0, 65.0, 40.0, 50.0).unwrap();
    let (_, wbgt_tropical) = apparent_windchill_and_wbgt(35.0, 75.0, 7.2, 800.0).unwrap();

    let ok = wc_blizzard.is_finite()
        && wbgt_tropical.is_finite()
        && wc_blizzard < -25.0
        && wbgt_tropical > 31.0;

    UseCaseResult::new(
        "P387",
        CAT29,
        "생물기상 체감온도 북극 블리자드 풍속냉각지수(-15C, 40km/h -> WC<-25C) 및 열대 폭염 야외 WBGT(>31C) 경보",
        ok,
        format!(
            "혹한 블리자드 체감온도 Wind-Chill={wc_blizzard:.2}C (<-25C) | 열대 폭염 야외 WBGT={wbgt_tropical:.2}C (>31C)"
        ),
    )
}

fn p388_budyko_sellers_1d_ebm_ice_albedo_climate_bistability() -> UseCaseResult {
    let (t_warm, ice_free_warm) =
        budyko_sellers_ebm_equilibrium(36, 1361.0, 3.74, 15.0, 250).unwrap();
    let (t_cold, ice_free_cold) =
        budyko_sellers_ebm_equilibrium(36, 1361.0, 3.74, -40.0, 250).unwrap();

    let eq_temp_warm = t_warm[18];
    let eq_temp_cold = t_cold[18];
    let ok = ice_free_warm.is_finite()
        && ice_free_cold.is_finite()
        && eq_temp_warm.is_finite()
        && eq_temp_cold.is_finite()
        && ice_free_warm > 0.70
        && ice_free_cold == 0.0
        && eq_temp_warm > 20.0
        && eq_temp_cold < -25.0;

    UseCaseResult::new(
        "P388",
        CAT29,
        "1D 위도별 Budyko-Sellers 에너지균형모형(S0=1361W/m^2) 빙하-알베도 피드백 기후 쌍안정성(현대 온난지구 vs 눈덩이지구)",
        ok,
        format!(
            "+15C 초기장 -> 무빙면적={:.1}%(적도 {eq_temp_warm:.1}C) vs -40C 초기장 -> 눈덩이지구 무빙={:.1}%(적도 {eq_temp_cold:.1}C)",
            ice_free_warm * 100.0,
            ice_free_cold * 100.0
        ),
    )
}

// ============================================================================
// Category 30: P389..=P400 (Cross-Domain Earth-System + Crypto + SciComp + Causal + Frontier v8)
// ============================================================================

fn p389_fusion_dualpol_radar_doppler_unwrap_and_rodgers_oem() -> UseCaseResult {
    // 1. Dual-pol hail rejection in MCS core
    let (r_zr, r_dp) = radar_zr_and_dualpol_rainrate(59.0, 0.35, 1.8).unwrap();

    // 2. Doppler Nyquist unwrapping across 42 m/s inflow jet (v_nyq = 24 m/s)
    let v_nyq = 24.0_f64;
    let two_vn = 48.0_f64;
    let v_true: Vec<f64> = (0..=24)
        .map(|i| 42.0 * (PI * (i as f64) / 24.0).sin())
        .collect();
    let folded: Vec<f64> = v_true
        .iter()
        .map(|&v| v - two_vn * (v / two_vn).round())
        .collect();
    let unwrapped = doppler_velocity_unwrap_1d(&folded, v_nyq).unwrap();
    let unwrap_err = max_nan(
        unwrapped
            .iter()
            .zip(v_true.iter())
            .map(|(a, b)| (a - b).abs()),
    );

    // 3. Rodgers OEM 4-layer satellite thermodynamic retrieval in storm inflow
    let x_true = [295.0, 278.0, 254.0, 226.0];
    let x_prior = [289.0, 283.0, 249.0, 231.0];
    let k_jac = [
        0.88, 0.16, 0.02, 0.00, //
        0.15, 0.80, 0.15, 0.01, //
        0.02, 0.16, 0.76, 0.14, //
        0.00, 0.03, 0.16, 0.70, //
    ];
    let mut y_obs = [0.0_f64; 4];
    for (r, slot) in y_obs.iter_mut().enumerate() {
        *slot = (0..4).map(|c| k_jac[r * 4 + c] * x_true[c]).sum();
    }
    let oem = rodgers_optimal_estimation_retrieval(
        4,
        4,
        &x_prior,
        &[25.0; 4],
        &k_jac,
        &[0.64, 0.64, 0.81, 1.0],
        &y_obs,
    )
    .unwrap();
    let rmse_post = (oem
        .x_hat
        .iter()
        .zip(x_true.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / 4.0)
        .sqrt();

    let ok = r_zr.is_finite()
        && r_dp.is_finite()
        && unwrap_err.is_finite()
        && oem.dfs_signal.is_finite()
        && rmse_post.is_finite()
        && r_zr > 2.5 * r_dp
        && (50.0..=80.0).contains(&r_dp)
        && unwrap_err < 1e-12
        && oem.dfs_signal > 2.5
        && rmse_post < 1.2;

    UseCaseResult::new(
        "P389",
        CAT30,
        "[원격탐사+역문제 융합] 이중편파 레이더 K_DP 강우산출 + 도플러 나이퀴스트 언래핑 + Rodgers OEM 위성 온도역산",
        ok,
        format!(
            "DualPol={r_dp:.1}mm/h(Z-R {r_zr:.0} 억제), 도플러오차={unwrap_err:.1e}, OEM DFS={:.2}/RMSE={rmse_post:.3}K",
            oem.dfs_signal
        ),
    )
}

fn p390_fusion_storm_hull_basin_clipping_hamming84_and_hmac_bulletin() -> UseCaseResult {
    let storm_pts = [
        (1.0, 2.0),
        (5.5, 1.5),
        (6.5, 5.0),
        (3.0, 6.5),
        (0.5, 4.5),
        (3.2, 3.8),
        (4.1, 2.9),
    ];
    let hull = convex_hull_monotone_chain(&storm_pts).unwrap();
    let basin_ccw = [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)];
    let (basin_area, _) = polygon_area_and_centroid(&basin_ccw).unwrap();
    let clipped = sutherland_hodgman_clip_convex(&hull, &basin_ccw).unwrap();
    let (clip_area, centroid) = polygon_area_and_centroid(&clipped).unwrap();
    let centroid_inside = point_in_polygon_winding(&clipped, centroid).unwrap();

    // Encode warning payload via Hamming(8,4) SECDED, inject 1-bit flip in every codeword, heal & verify HMAC-SHA256
    let bulletin = format!("WARN:AREA={clip_area:.2};CX={:.2};CY={:.2}", centroid.0, centroid.1);
    let raw_bytes = bulletin.as_bytes();
    let mut recovered = Vec::with_capacity(raw_bytes.len());
    let mut corrected_total = 0usize;
    for (idx, &b) in raw_bytes.iter().enumerate() {
        let cw_lo = hamming84_secded_encode(b & 0x0F).unwrap() ^ (1u8 << (idx % 8));
        let cw_hi = hamming84_secded_encode(b >> 4).unwrap() ^ (1u8 << ((idx + 3) % 8));
        let (nib_lo, c1) = hamming84_secded_decode(cw_lo).unwrap();
        let (nib_hi, c2) = hamming84_secded_decode(cw_hi).unwrap();
        corrected_total += c1 + c2;
        recovered.push(nib_lo | (nib_hi << 4));
    }

    let key = b"MetML-v0.8-KMA-Emergency-Key";
    let tag_orig = hmac_sha256(key, raw_bytes);
    let tag_healed = hmac_sha256(key, &recovered);
    let mut tampered = recovered.clone();
    tampered[0] ^= 0x01;
    let tag_tampered = hmac_sha256(key, &tampered);

    let ok = basin_area.is_finite()
        && clip_area.is_finite()
        && centroid.0.is_finite()
        && centroid.1.is_finite()
        && hull.len() == 5
        && clip_area > 5.0
        && clip_area < basin_area
        && centroid_inside
        && recovered == raw_bytes
        && corrected_total == raw_bytes.len() * 2
        && tag_orig == tag_healed
        && tag_orig != tag_tampered;

    UseCaseResult::new(
        "P390",
        CAT30,
        "[기하+무결성 융합] 폭풍셀 볼록껍질 + Sutherland-Hodgman 유역 클리핑 + Hamming(8,4) SECDED 복원 + HMAC-SHA256 서명",
        ok,
        format!(
            "교차경보 면적={clip_area:.2}/{basin_area:.1}km^2(중심내부={centroid_inside}), SECDED 정정={corrected_total}비트, HMAC 일치=true"
        ),
    )
}

fn p391_fusion_chebyshev_helmholtz_and_symplectic_verlet_internal_wave() -> UseCaseResult {
    // 1. Chebyshev spectral Helmholtz BVP: -u''(z) + 4 u(z) = f(z) on [-1, 1], exact u(z) = sin(pi z) + 0.25*(1 - z^2)
    let lambda = 4.0_f64;
    let (z_nodes, u_num) = chebyshev_helmholtz_bvp_1d(20, lambda, 0.0, 0.0, |z| {
        (PI * PI + lambda) * (PI * z).sin() + 0.5 + 0.25 * lambda * (1.0 - z * z)
    })
    .unwrap();
    let cheb_err = max_nan(z_nodes.iter().zip(u_num.iter()).map(|(&z, &u)| {
        let u_ex = (PI * z).sin() + 0.25 * (1.0 - z * z);
        (u - u_ex).abs()
    }));

    // 2. Störmer-Verlet symplectic ray tracing of nonlinear internal gravity wave Hamiltonian H = 0.5*p^2 + 2*q^2 + 0.125*q^4
    let beta = 0.5_f64;
    let energy = |q: f64, p: f64| 0.5 * p * p + 0.5 * lambda * q * q + 0.25 * beta * q.powi(4);
    let e0 = energy(1.0, 0.0);
    let (q_verlet, p_verlet) =
        velocity_verlet_symplectic(&[1.0], &[0.0], 1.0, 0.01, 2000, |q| {
            vec![-lambda * q[0] - beta * q[0].powi(3)]
        })
        .unwrap();
    let e_verlet = energy(q_verlet[0], p_verlet[0]);
    let verlet_drift = (e_verlet - e0).abs();

    // Explicit Euler over same horizon exhibits secular energy blowup
    let (mut qe, mut pe) = (1.0_f64, 0.0_f64);
    for _ in 0..2000 {
        let f = -lambda * qe - beta * qe.powi(3);
        qe += 0.01 * pe;
        pe += 0.01 * f;
    }
    let euler_drift = (energy(qe, pe) - e0).abs();

    let ok = cheb_err.is_finite()
        && verlet_drift.is_finite()
        && euler_drift.is_finite()
        && cheb_err < 1e-11
        && verlet_drift < 5e-4
        && euler_drift > 0.35;

    UseCaseResult::new(
        "P391",
        CAT30,
        "[스펙트럼+심플렉틱 융합] Chebyshev 스펙트럼 Helmholtz 연직모드 해법 + Störmer-Verlet 내부중력파 해밀토니안 보존",
        ok,
        format!(
            "Chebyshev BVP 최대오차={cheb_err:.2e}, 2000스텝 에너지드리프트 Verlet={verlet_drift:.2e} vs 명시적Euler={euler_drift:.2}"
        ),
    )
}

fn p392_fusion_leighton_photochem_plume_and_nmf_aerosol_apportionment() -> UseCaseResult {
    let distances_m = [400.0, 700.0, 1100.0, 1600.0, 2200.0, 3000.0, 4000.0, 5200.0];
    let mut plume_ug = Vec::with_capacity(distances_m.len());
    let mut leighton_o3 = Vec::with_capacity(distances_m.len());
    let mut chem_errs = Vec::with_capacity(distances_m.len());

    for &x in &distances_m {
        let c_so2 = gaussian_plume_ground_conc_ug_m3(x, 0.0, 65.0, 3.5, 45.0, 'C').unwrap();
        plume_ug.push(c_so2);
        let no_init = 4.0 + 0.12 * c_so2;
        let (no, no2, o3) =
            leighton_nox_o3_implicit_step(no_init, 8.0, 38.0, 0.009, 4.2e-4, 300.0, 10).unwrap();
        chem_errs.push(((no + no2) - (no_init + 8.0)).abs());
        chem_errs.push(((o3 + no2) - 46.0).abs());
        leighton_o3.push(o3);
    }
    let max_chem_err = max_nan(chem_errs);

    // 8 receptor stations x 6 chemical species composed of 3 non-negative aerosol sources (industrial, traffic, sea-salt)
    let h_true = [
        0.55, 0.08, 0.12, 0.01, 0.22, 0.02, // Source 0: industrial SO4/V stack plume
        0.10, 0.48, 0.32, 0.02, 0.01, 0.07, // Source 1: urban traffic NO3/EC
        0.08, 0.03, 0.01, 0.72, 0.01, 0.15, // Source 2: marine sea-salt Na/K
    ];
    let mut v_mat = vec![0.0_f64; 8 * 6];
    for i in 0..8 {
        let w0 = 0.05 * plume_ug[i] + 0.4;
        let w1 = 1.2 + 0.03 * leighton_o3[i];
        let w2 = 0.8 + 0.25 * ((i as f64) * 0.6).cos().abs();
        let ws = [w0, w1, w2];
        for j in 0..6 {
            v_mat[i * 6 + j] = ws[0] * h_true[j] + ws[1] * h_true[6 + j] + ws[2] * h_true[12 + j];
        }
    }

    let (w_hat, h_hat, nmf_rmse) = nmf_lee_seung(8, 6, &v_mat, 3, 450, 392).unwrap();
    let v_rms = (v_mat.iter().map(|v| v * v).sum::<f64>() / 48.0).sqrt();
    let nonneg_factors =
        w_hat.iter().all(|&v| v.is_finite() && v >= 0.0) && h_hat.iter().all(|&v| v.is_finite() && v >= 0.0);

    let ok = max_chem_err.is_finite()
        && nmf_rmse.is_finite()
        && v_rms.is_finite()
        && max_chem_err < 1e-12
        && nonneg_factors
        && nmf_rmse < 0.04 * v_rms;

    UseCaseResult::new(
        "P392",
        CAT30,
        "[대기화학+강성수치 융합] Leighton 암시적 NOx-O3 광화학 + Pasquill-Gifford 플룸 + Lee-Seung NMF 에어로졸 오염원 분해",
        ok,
        format!(
            "광화학 보존오차={max_chem_err:.1e}, 8관측소×6종 에어로졸 3오염원 NMF 복원 RMSE={nmf_rmse:.4} (상대오차 {:.2}%)",
            (nmf_rmse / v_rms) * 100.0
        ),
    )
}

fn p393_fusion_snowmelt_et0_green_ampt_and_muskingum_catchment_closure() -> UseCaseResult {
    let temps = [
        -6.0, -4.0, -2.5, -1.0, 2.5, 5.5, 8.0, 9.5, 7.0, 4.5, 3.0, 2.0, 1.5, 1.5, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ];
    let precip = [
        20.0, 26.0, 18.0, 14.0, 10.0, 24.0, 32.0, 15.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let (swe, snow_plus_rain) =
        degree_day_snowpack_balance(&temps, &precip, 4.2, 0.0).unwrap();

    let mut cum_f = 4.0_f64;
    let f0 = cum_f;
    let mut tot_evap = 0.0_f64;
    let mut tot_quickflow = 0.0_f64;
    let mut inflow_m3s = Vec::with_capacity(48);

    for i in 0..temps.len() {
        let net_rad = (4.5 + 0.7 * temps[i]).max(1.5);
        let et0 =
            penman_monteith_fao56_et0_mm_day(net_rad, 0.1, temps[i], 2.2, 62.0, 98.5).unwrap();
        let evap = snow_plus_rain[i].min(0.4 * et0);
        let throughfall = snow_plus_rain[i] - evap;
        let (f_next, _df, ro_mm) =
            green_ampt_infiltration_step(cum_f, 9.0, 115.0, 0.26, throughfall, 1.0).unwrap();
        cum_f = f_next;
        tot_evap += evap;
        tot_quickflow += ro_mm;
        inflow_m3s.push(10.0 + 3.5 * ro_mm);
    }
    // Extend baseflow tail so flood wave drains completely through Muskingum reach
    inflow_m3s.resize(48, 10.0);

    let outflow_m3s = muskingum_channel_routing(&inflow_m3s, 2.5, 0.18, 1.0).unwrap();
    let total_p: f64 = precip.iter().sum();
    let swe_end = *swe.last().unwrap();
    let land_closure_err = (total_p - (swe_end + tot_evap + (cum_f - f0) + tot_quickflow)).abs();

    let peak_in = max_nan(inflow_m3s.iter().copied());
    let peak_out = max_nan(outflow_m3s.iter().copied());
    let vol_in: f64 = inflow_m3s.iter().sum();
    let vol_out: f64 = outflow_m3s.iter().sum();
    let channel_vol_err = (vol_in - vol_out).abs() / vol_in;

    let ok = land_closure_err.is_finite()
        && peak_in.is_finite()
        && peak_out.is_finite()
        && channel_vol_err.is_finite()
        && land_closure_err < 1e-11
        && peak_in > 50.0
        && peak_out < peak_in
        && channel_vol_err < 1e-4;

    UseCaseResult::new(
        "P393",
        CAT30,
        "[육상-수문-빙권 결합] 적설융해 + Penman-Monteith ET0 + Green-Ampt 침투 + Muskingum 홍수추적 유역 완전 물수지 폐합",
        ok,
        format!(
            "육상물수지 오차={land_closure_err:.2e}mm, 하도 첨두감쇠 {peak_in:.1}->{peak_out:.1}m^3/s, 하도체적오차={:.4}%",
            channel_vol_err * 100.0
        ),
    )
}

fn p394_fusion_iforest_qc_ransac_shear_and_pearl_backdoor_aerosol_ate() -> UseCaseResult {
    // 1. Isolation Forest QC on 36 sounding stations (34 normal + 2 severe telemetry glitches)
    let mut station_feats = Vec::with_capacity(36 * 2);
    for i in 0..34 {
        let ang = 2.0 * PI * (i as f64) / 34.0;
        station_feats.push(15.0 + 2.2 * ang.cos());
        station_feats.push(65.0 + 5.0 * ang.sin());
    }
    station_feats.extend_from_slice(&[88.0, -65.0, -82.0, 96.0]); // indices 34, 35 corrupted
    let if_scores = isolation_forest_anomaly_scores(36, 2, &station_feats, 64, 8, 394).unwrap();
    let max_clean_score = max_nan(if_scores[..34].iter().copied());

    // 2. RANSAC vertical wind-shear extraction resisting radar clutter bursts
    let alts_km: Vec<f64> = (0..20).map(|k| 0.2 + (k as f64) * 0.25).collect();
    let mut winds_ms: Vec<f64> = alts_km.iter().map(|&z| 4.0 + 6.5 * z).collect();
    winds_ms[4] = 58.0;
    winds_ms[11] = -32.0;
    winds_ms[16] = 64.0;
    let (shear_slope, shear_int, inliers) =
        ransac_line_fit_2d(&alts_km, &winds_ms, 0.5, 140, 394).unwrap();
    let inlier_cnt = inliers.iter().filter(|&&b| b).count();

    // 3. Pearl Backdoor Adjustment resolving synoptic-humidity confounding in aerosol-rain suppression
    // True causal effect of high CCN pollution (T=1) within every humidity stratum Z in {0,1,2} is -2.5 mm/day,
    // but polluted air masses co-occur heavily with moist cyclonic inflow (Z=2), flipping naive difference > +3.0!
    let mut z_strata = Vec::new();
    let mut treat = Vec::new();
    let mut rain_y = Vec::new();
    let base_rain = [3.5, 9.0, 18.0];
    let counts_t0 = [24usize, 12, 4];
    let counts_t1 = [4usize, 12, 24];
    for z in 0..3 {
        for k in 0..counts_t0[z] {
            z_strata.push(z);
            treat.push(0u8);
            rain_y.push(base_rain[z] + 0.1 * ((k as f64) % 3.0 - 1.0));
        }
        for k in 0..counts_t1[z] {
            z_strata.push(z);
            treat.push(1u8);
            rain_y.push(base_rain[z] - 2.5 + 0.1 * ((k as f64) % 3.0 - 1.0));
        }
    }
    let (ate_backdoor, naive_diff) =
        pearl_backdoor_ate_discrete(&z_strata, &treat, &rain_y, 3).unwrap();

    let ok = max_clean_score.is_finite()
        && shear_slope.is_finite()
        && shear_int.is_finite()
        && ate_backdoor.is_finite()
        && naive_diff.is_finite()
        && if_scores[34] > max_clean_score + 0.10
        && if_scores[35] > max_clean_score + 0.10
        && (shear_slope - 6.5).abs() < 0.05
        && inlier_cnt == 17
        && (ate_backdoor - (-2.5)).abs() < 0.10
        && naive_diff > 3.0;

    UseCaseResult::new(
        "P394",
        CAT30,
        "[인과추론+이상탐지 융합] Isolation Forest 관측QC + RANSAC 연직윈드시어 추출 + Pearl 백도어 에어로졸-강수 인과효과",
        ok,
        format!(
            "iForest 이상치={:.2}>{max_clean_score:.2}, RANSAC 시어={shear_slope:.2}m/s/km({inlier_cnt}/20), 인과ATE={ate_backdoor:+.2}(단순차이 {naive_diff:+.2} 역전해소)",
            if_scores[34]
        ),
    )
}

fn p395_fusion_kdtree_kriging_gpr_and_cqr_wind_gust_intervals() -> UseCaseResult {
    let stations = [
        (1.0, 1.5),
        (2.5, 4.0),
        (3.8, 3.2),
        (4.6, 4.1),
        (5.2, 2.5),
        (3.0, 5.5),
        (6.8, 6.2),
        (8.5, 1.2),
        (0.5, 7.8),
        (7.4, 3.9),
    ];
    let gust_obs = [12.4, 16.2, 18.5, 19.1, 17.0, 15.8, 14.2, 11.0, 10.5, 15.1];
    let kdtree = KdTree2D::build(&stations).unwrap();
    let airport = (4.2, 3.8);
    let (_nn_idx, _nn_pt, nn_dist) = kdtree.nearest(airport).unwrap();
    let local_idx = kdtree.radius_search(airport, 3.2).unwrap();
    let local_sites: Vec<(f64, f64)> = local_idx.iter().map(|&i| stations[i]).collect();
    let local_vals: Vec<f64> = local_idx.iter().map(|&i| gust_obs[i]).collect();

    let (krig_gust, krig_var) = ordinary_kriging_spherical_2d(
        &local_sites,
        &local_vals,
        SphericalVariogram {
            nugget: 0.05,
            sill: 4.5,
            range: 5.5,
        },
        airport,
    )
    .unwrap();

    // Temporal GPR + Pinball CQR 90% wind-gust prediction intervals
    let t_tr: Vec<f64> = (0..24).map(|i| (i as f64) * 0.25).collect();
    let y_tr: Vec<f64> = t_tr
        .iter()
        .enumerate()
        .map(|(i, &t)| krig_gust + 1.4 * t + (0.6 + 0.22 * t) * (((i * 7) as f64).sin()))
        .collect();
    let gpr = gaussian_process_rbf_predict(
        t_tr.len(),
        1,
        &t_tr,
        &y_tr,
        1,
        &[3.0],
        GprRbfConfig {
            length_scale: 1.1,
            signal_var: 6.0,
            noise_var: 0.5,
        },
    )
    .unwrap();

    let (a_lo, b_lo) = quantile_pinball_linear_fit(&t_tr, &y_tr, 0.10, 0.25, 450).unwrap();
    let (a_hi, b_hi) = quantile_pinball_linear_fit(&t_tr, &y_tr, 0.90, 0.25, 450).unwrap();

    let t_cal: Vec<f64> = (0..29).map(|i| 0.12 + (i as f64) * 0.20).collect();
    let y_cal: Vec<f64> = t_cal
        .iter()
        .enumerate()
        .map(|(i, &t)| krig_gust + 1.4 * t + (0.6 + 0.22 * t) * (((i * 5 + 2) as f64).cos()))
        .collect();
    let cal_lo: Vec<f64> = t_cal.iter().map(|&t| a_lo * t + b_lo).collect();
    let cal_hi: Vec<f64> = t_cal.iter().map(|&t| a_hi * t + b_hi).collect();

    let t_te: Vec<f64> = (0..40).map(|i| 0.08 + (i as f64) * 0.145).collect();
    let y_te: Vec<f64> = t_te
        .iter()
        .enumerate()
        .map(|(i, &t)| krig_gust + 1.4 * t + (0.6 + 0.22 * t) * (((i * 3 + 1) as f64).sin()))
        .collect();
    let te_lo: Vec<f64> = t_te.iter().map(|&t| a_lo * t + b_lo).collect();
    let te_hi: Vec<f64> = t_te.iter().map(|&t| a_hi * t + b_hi).collect();

    let (q_hat, intervals) =
        conformalized_quantile_regression_cqr(&cal_lo, &cal_hi, &y_cal, &te_lo, &te_hi, 0.10)
            .unwrap();
    let covered = intervals
        .iter()
        .zip(y_te.iter())
        .filter(|(&iv, &y)| y >= iv.0 && y <= iv.1)
        .count();
    let coverage = (covered as f64) / (y_te.len() as f64);

    let ok = nn_dist.is_finite()
        && krig_gust.is_finite()
        && krig_var.is_finite()
        && gpr.mean[0].is_finite()
        && q_hat.is_finite()
        && coverage.is_finite()
        && local_idx.len() >= 4
        && (16.5..=20.0).contains(&krig_gust)
        && krig_var > 0.0
        && krig_var < 4.5
        && coverage >= 0.85;

    UseCaseResult::new(
        "P395",
        CAT30,
        "[지구통계+분위수컨포멀 융합] 2D KD-Tree 관측소 탐색 + 구형 보통 크리깅 + 정확 GPR + CQR 90% 돌풍 예측구간",
        ok,
        format!(
            "반경내 관측소={}개 -> 크리깅 돌풍={krig_gust:.2}m/s(분산 {krig_var:.2}), GPR(3h)={:.2}m/s, CQR 피복률={:.1}%",
            local_idx.len(),
            gpr.mean[0],
            coverage * 100.0
        ),
    )
}

fn p396_fusion_mamba2_ssd_aux_free_moe_and_awq_int4_quantization() -> UseCaseResult {
    // 1. Mamba-2 SSD causal duality
    let t_len = 16usize;
    let d_state = 4usize;
    let a_decay: Vec<f64> = (0..t_len)
        .map(|t| 0.80 + 0.15 * ((t as f64) * 0.35).cos().abs())
        .collect();
    let b_proj: Vec<f64> = (0..(t_len * d_state))
        .map(|i| 0.45 * ((i as f64) * 0.41).sin())
        .collect();
    let c_proj: Vec<f64> = (0..(t_len * d_state))
        .map(|i| 0.55 * ((i as f64) * 0.27).cos())
        .collect();
    let x_seq: Vec<f64> = (0..t_len).map(|t| ((t as f64) * 0.48).sin()).collect();
    let (y_rec, y_ssd) =
        mamba2_ssd_dual_forward(&a_decay, &b_proj, &c_proj, &x_seq, d_state).unwrap();
    let ssd_err = max_nan(y_rec.iter().zip(y_ssd.iter()).map(|(a, b)| (a - b).abs()));

    // 2. DeepSeek Auxiliary-Loss-Free MoE load balancing
    let n_tokens = 24usize;
    let n_experts = 4usize;
    let mut scores = Vec::with_capacity(n_tokens * n_experts);
    for t in 0..n_tokens {
        let s = y_rec[t % t_len];
        let tf = (t as f64) * 0.63;
        scores.extend_from_slice(&[
            1.9 + 0.3 * s,
            0.35 * tf.sin(),
            0.35 * (1.6 * tf).cos(),
            -0.30 * (0.8 * tf).sin(),
        ]);
    }
    let mut biases = vec![0.0_f64; n_experts];
    let mut loads = vec![0usize; n_experts];
    let mut routes = Vec::new();
    for _ in 0..30 {
        let (r, l) =
            aux_loss_free_moe_route_and_adapt(n_tokens, n_experts, &scores, &mut biases, 2, 0.08)
                .unwrap();
        routes = r;
        loads = l;
    }
    let gate_err = max_nan(
        routes
            .iter()
            .map(|tok| (tok.iter().map(|x| x.1).sum::<f64>() - 1.0).abs()),
    );

    // 3. AWQ INT4 salient-channel protection on expert projection (8 x 8)
    let (rows, cols) = (8usize, 8usize);
    let mut weights = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            // Salient channel c=0 has small-to-medium subtle weights while c=7 has a large outlier weight
            weights[r * cols + c] = if c == 0 {
                0.18 * (((r + 1) as f64) * 0.9).sin()
            } else if c == 7 {
                1.8 * (((r + 2) as f64) * 0.7).cos()
            } else {
                0.25 * (((r * 3 + c) as f64) * 0.5).sin()
            };
        }
    }
    let act_rms = [28.0, 1.0, 1.1, 0.9, 1.0, 1.2, 0.8, 0.5];
    let (w_awq, w_rtn) =
        awq_salient_channel_quantize_int4(rows, cols, &weights, &act_rms, 0.75).unwrap();

    let weighted_err = |w_hat: &[f64]| -> f64 {
        let mut sq = 0.0;
        for r in 0..rows {
            for c in 0..cols {
                let dw = (weights[r * cols + c] - w_hat[r * cols + c]) * act_rms[c];
                sq += dw * dw;
            }
        }
        (sq / ((rows * cols) as f64)).sqrt()
    };
    let err_awq = weighted_err(&w_awq);
    let err_rtn = weighted_err(&w_rtn);

    let ok = ssd_err.is_finite()
        && gate_err.is_finite()
        && err_awq.is_finite()
        && err_rtn.is_finite()
        && ssd_err < 1e-13
        && loads.iter().all(|&c| c >= 6)
        && gate_err < 1e-12
        && err_awq < 0.55 * err_rtn;

    UseCaseResult::new(
        "P396",
        CAT30,
        "[차세대시퀀스+경량화 융합] Mamba-2 SSD 이중성 + DeepSeek 무보조손실 MoE 라우팅 + AWQ INT4 현저채널 양자화",
        ok,
        format!(
            "SSD 이중성오차={ssd_err:.2e}, MoE 전문가부하={loads:?}, AWQ 출력오차={err_awq:.4} vs RTN={err_rtn:.4} ({:.1}% 절감)",
            (1.0 - err_awq / err_rtn) * 100.0
        ),
    )
}

fn p397_fusion_fno_resolution_invariance_pinn_helmholtz_and_flow_matching() -> UseCaseResult {
    // 1. 1D FNO zero-shot resolution invariance (N = 16 coarse vs N = 64 fine)
    let wave = |x: f64| 0.6 + 1.1 * (2.0 * PI * x).cos() - 0.4 * (4.0 * PI * x).sin();
    let u16: Vec<f64> = (0..16).map(|j| wave((j as f64) / 16.0)).collect();
    let u64: Vec<f64> = (0..64).map(|j| wave((j as f64) / 64.0)).collect();
    let w_re = [1.3, 0.85, -0.35, 0.2];
    let w_im = [0.0, -0.25, 0.5, -0.15];
    let y16 = fno_spectral_conv_1d(&u16, 4, &w_re, &w_im, 0.30).unwrap();
    let y64 = fno_spectral_conv_1d(&u64, 4, &w_re, &w_im, 0.30).unwrap();
    let fno_invariance_err = max_nan((0..16).map(|j| (y16[j] - y64[4 * j]).abs()));

    // 2. PINN 1D Helmholtz collocation enforcing elliptic balance -u'' + 2.0 u = f on [0, 1]
    let pinn_cfg = PinnHelmholtzConfig {
        n_colloc: 24,
        n_basis: 6,
        lambda: 2.0,
        bc_0: 0.4,
        bc_1: 1.2,
    };
    let (_xp, u_pinn, pde_res_rmse) = pinn_1d_helmholtz_collocation(pinn_cfg, |x| {
        let lift = (1.0 - x) * 0.4 + x * 1.2;
        2.0 * lift
            + (PI * PI + 2.0) * 0.75 * (PI * x).sin()
            - (4.0 * PI * PI + 2.0) * 0.25 * (2.0 * PI * x).sin()
    })
    .unwrap();

    // 3. Conditional OT Flow Matching + 1-Step Consistency Distillation for subgrid downscaling
    let x0: Vec<f64> = u_pinn.iter().map(|&u| u - 0.8).collect();
    let x1: Vec<f64> = x0.iter().map(|&x| 1.45 * x + 1.8).collect();
    let (cfm_init, cfm_final, x1_flow) =
        conditional_ot_flow_matching_1d(&x0, &x1, 240, 0.15, 32, 397).unwrap();
    let pairs: Vec<(f64, f64)> = x0.iter().copied().zip(x1_flow.iter().copied()).collect();
    let (distill_mse, _one_step) = consistency_distill_one_step(&pairs, 240, 0.2).unwrap();

    let ok = fno_invariance_err.is_finite()
        && pde_res_rmse.is_finite()
        && cfm_init.is_finite()
        && cfm_final.is_finite()
        && distill_mse.is_finite()
        && fno_invariance_err < 1e-12
        && pde_res_rmse < 1e-10
        && cfm_final < 0.03 * cfm_init
        && distill_mse < 1e-4;

    UseCaseResult::new(
        "P397",
        CAT30,
        "[물리AI+생성모델 융합] 1D FNO 무격자 해상도불변 연산자 + PINN Helmholtz 물리제약 + OT 플로우매칭·1스텝 증류 다운스케일링",
        ok,
        format!(
            "FNO(16↔64) 불변오차={fno_invariance_err:.2e}, PINN 잔차={pde_res_rmse:.2e}, CFM손실 {cfm_init:.2}->{cfm_final:.4}, 1스텝증류 MSE={distill_mse:.2e}"
        ),
    )
}

fn p398_fusion_linucb_radar_twin_q_secagg_and_ties_adapter_merging() -> UseCaseResult {
    // 1. Contextual LinUCB adaptive phased-array radar sector scheduling (d = 3, 3 sectors)
    let d = 3usize;
    let mut a_invs = vec![
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        3
    ];
    let mut bs = vec![vec![0.0; d]; 3];
    let true_thetas = [[0.2, 0.1, 0.1], [1.4, 0.9, 0.6], [0.4, 0.2, 0.1]]; // arm 1 is severe storm sector
    let arm_ctx = [1.0, 0.5, 0.4, 1.0, 0.8, 0.6, 1.0, 0.6, 0.3];
    let mut severe_pulls = 0usize;
    for _ in 0..40 {
        let (chosen, _) = linucb_select_arm(d, &a_invs, &bs, &arm_ctx, 0.6).unwrap();
        if chosen == 1 {
            severe_pulls += 1;
        }
        let x_c = &arm_ctx[chosen * d..(chosen + 1) * d];
        let reward: f64 = x_c
            .iter()
            .zip(true_thetas[chosen].iter())
            .map(|(a, b)| a * b)
            .sum();
        linucb_sherman_morrison_update(d, &mut a_invs[chosen], &mut bs[chosen], x_c, reward)
            .unwrap();
    }

    // 2. Twin-Q Clipped Double Bellman backup mitigating action-value overestimation
    let (y_clipped, y_naive) =
        twin_q_clipped_double_backup(&[3.1, 4.8, 3.6], &[3.0, 3.9, 3.5], 2.0, 0.95).unwrap();

    // 3. Bonawitz Secure Aggregation across 4 regional forecast centers
    let client_grads = vec![
        vec![0.42, -0.18, 0.75, 0.10, -0.32, 0.55],
        vec![0.38, -0.22, 0.80, 0.06, -0.28, 0.51],
        vec![0.45, -0.15, 0.70, 0.12, -0.35, 0.60],
        vec![0.35, -0.25, 0.77, 0.08, -0.25, 0.54],
    ];
    let (masked_uploads, server_sum) =
        bonawitz_secure_aggregation_round(&client_grads, 398).unwrap();
    let mask_obfuscation = max_nan(
        masked_uploads[0]
            .iter()
            .zip(client_grads[0].iter())
            .map(|(m, g)| (m - g).abs()),
    );
    let secagg_err = max_nan((0..6).map(|c| {
        let exact: f64 = client_grads.iter().map(|g| g[c]).sum();
        (server_sum[c] - exact).abs()
    }));

    // 4. TIES-Merging of 3 regional weather LoRA task vectors
    let regional_deltas = vec![
        vec![0.85, -0.70, 0.02, 0.60, -0.01, 0.50],
        vec![0.75, -0.60, -0.03, -0.55, 0.02, 0.45],
        vec![0.80, 0.50, 0.01, 0.65, -0.02, 0.55],
    ];
    let merged = ties_merge_task_vectors(&regional_deltas, 0.67).unwrap();

    let ok = y_clipped.is_finite()
        && y_naive.is_finite()
        && mask_obfuscation.is_finite()
        && secagg_err.is_finite()
        && merged.iter().all(|v| v.is_finite())
        && severe_pulls >= 30
        && y_clipped < y_naive - 0.5
        && mask_obfuscation > 1.0
        && secagg_err < 1e-11
        && merged[0] > 0.75
        && merged[1] < -0.55
        && merged[3] > 0.55;

    UseCaseResult::new(
        "P398",
        CAT30,
        "[온라인의사결정+연합보안 융합] LinUCB 위상배열레이더 탐색 + Twin-Q 과대추정 억제 + Bonawitz 보안집계 + TIES 어댑터 병합",
        ok,
        format!(
            "LinUCB 악기상섹터={severe_pulls}/40회, TwinQ {y_naive:.2}->{y_clipped:.2}, SecAgg 마스킹={mask_obfuscation:.1}/합산오차={secagg_err:.1e}, TIES[0]={:.2}",
            merged[0]
        ),
    )
}

fn p399_fusion_budyko_bistability_cabbeling_and_kaplan_meier_megadrought() -> UseCaseResult {
    // 1. Budyko-Sellers climate bistability
    let (_tw, ice_free_warm) =
        budyko_sellers_ebm_equilibrium(36, 1361.0, 3.74, 15.0, 220).unwrap();
    let (_tc, ice_free_cold) =
        budyko_sellers_ebm_equilibrium(36, 1361.0, 3.74, -40.0, 220).unwrap();

    // 2. Polar marginal-ice-zone cabbeling convective densification
    let rho_polar = seawater_unesco_density_kg_m3(34.0, 0.5).unwrap();
    let rho_atlantic = seawater_unesco_density_kg_m3(35.2, 10.5).unwrap();
    let rho_mix = seawater_unesco_density_kg_m3(34.6, 5.5).unwrap();
    let cabbeling_gain = rho_mix - 0.5 * (rho_polar + rho_atlantic);

    // 3. Kaplan-Meier survival curve of multi-year megadrought durations (with right-censored ongoing spells)
    let durations_yr = [1.5, 2.0, 2.5, 3.0, 3.0, 4.5, 5.0, 6.0, 7.5, 8.0, 9.5, 11.0];
    let ended = [
        true, true, false, true, true, false, true, true, false, true, true, false,
    ];
    let km_curve = kaplan_meier_survival(&durations_yr, &ended).unwrap();
    let monotone_noninc = km_curve.windows(2).all(|w| w[1].0 > w[0].0 && w[1].1 <= w[0].1);
    let s_first = km_curve.first().unwrap().1;
    let s_last = km_curve.last().unwrap().1;

    let ok = ice_free_warm.is_finite()
        && ice_free_cold.is_finite()
        && cabbeling_gain.is_finite()
        && s_first.is_finite()
        && s_last.is_finite()
        && ice_free_warm > 0.80
        && ice_free_cold == 0.0
        && cabbeling_gain > 0.08
        && monotone_noninc
        && (0.0..1.0).contains(&s_first)
        && s_last < 0.25;

    UseCaseResult::new(
        "P399",
        CAT30,
        "[기후역학+생존분석 융합] Budyko-Sellers 기후쌍안정 + 북극전선 해수 Cabbeling 침강 + Kaplan-Meier 대가뭄 생존곡선",
        ok,
        format!(
            "EBM 무빙={:.1}%/0.0%, Cabbeling Δρ=+{cabbeling_gain:.3}kg/m^3, 대가뭄 생존율 S(1.5y)={s_first:.2}->S(9.5y)={s_last:.3}",
            ice_free_warm * 100.0
        ),
    )
}

fn p400_metml_v08_grand_master_400_problem_earth_ai_pipeline() -> UseCaseResult {
    // Stage 1: Shamir GF(2^61 - 1) Threshold Key + Hamming(8,4) SECDED + HMAC-SHA256 Telemetry Authentication
    let prime_p: u64 = (1u64 << 61) - 1; // 9th Mersenne prime M_61
    let master_secret: u64 = 0x0123_4567_89AB_CDEF;
    let shares = shamir_split_gf_p(master_secret, 3, 5, prime_p, 400).unwrap();
    let recon_secret = shamir_reconstruct_gf_p(&shares[1..4], prime_p).unwrap();

    let telemetry = *b"METML400";
    let mut healed = [0u8; 8];
    let mut healed_bits = 0usize;
    for (i, &b) in telemetry.iter().enumerate() {
        let cw0 = hamming84_secded_encode(b & 0x0F).unwrap() ^ (1u8 << (i % 8));
        let cw1 = hamming84_secded_encode(b >> 4).unwrap() ^ (1u8 << ((i + 5) % 8));
        let (n0, c0) = hamming84_secded_decode(cw0).unwrap();
        let (n1, c1) = hamming84_secded_decode(cw1).unwrap();
        healed_bits += c0 + c1;
        healed[i] = n0 | (n1 << 4);
    }
    let tag_tx = hmac_sha256(&master_secret.to_be_bytes(), &telemetry);
    let tag_rx = hmac_sha256(&recon_secret.to_be_bytes(), &healed);

    // Stage 2: KdTree2D Spatial Station Lookup + Rodgers OEM Satellite Profile Retrieval
    let aws_sites = [(126.9, 37.5), (129.0, 35.1), (127.4, 36.3), (128.6, 35.9), (126.5, 33.5)];
    let kdtree = KdTree2D::build(&aws_sites).unwrap();
    let (nearest_id, _, nearest_deg) = kdtree.nearest((127.0, 37.55)).unwrap();

    let x_true_oem = [294.0, 277.0, 253.0, 225.0];
    let x_prior_oem = [288.0, 282.0, 248.0, 230.0];
    let k_oem = [
        0.86, 0.18, 0.02, 0.00, //
        0.16, 0.79, 0.15, 0.02, //
        0.02, 0.17, 0.75, 0.15, //
        0.00, 0.03, 0.17, 0.69, //
    ];
    let mut y_oem = [0.0_f64; 4];
    for (r, slot) in y_oem.iter_mut().enumerate() {
        *slot = (0..4).map(|c| k_oem[r * 4 + c] * x_true_oem[c]).sum();
    }
    let oem = rodgers_optimal_estimation_retrieval(
        4,
        4,
        &x_prior_oem,
        &[25.0; 4],
        &k_oem,
        &[0.64, 0.64, 0.81, 1.0],
        &y_oem,
    )
    .unwrap();

    // Stage 3: Hybrid ETKF + Strong-Constraint Lorenz-96 4D-Var Data Assimilation
    let x_true_da = [8.2, 7.4, 8.6, 7.1, 8.3, 7.6];
    let prior_ens: Vec<Vec<f64>> = [-0.7, -0.2, 0.3, 0.8]
        .iter()
        .map(|&d| x_true_da.iter().map(|&v| v - 0.45 + d).collect())
        .collect();
    let etkf = etkf_ensemble_update(
        &prior_ens,
        &[0, 2, 4],
        &[x_true_da[0], x_true_da[2], x_true_da[4]],
        0.04,
        1.01,
    )
    .unwrap();
    let xb_hyb: Vec<f64> = (0..6)
        .map(|i| etkf.iter().map(|m| m[i]).sum::<f64>() / 4.0)
        .collect();
    let mut obs_win = Vec::with_capacity(3);
    let mut cur_da = x_true_da.to_vec();
    for _ in 0..3 {
        obs_win.push(cur_da.iter().map(|&v| Some(v)).collect());
        cur_da = lorenz96_rk4_step(&cur_da, 8.0, 0.05).unwrap();
    }
    let var4d = lorenz96_4dvar_assimilate(
        Lorenz96FourDVarConfig {
            forcing_f: 8.0,
            dt: 0.05,
            sigma_b: 1.0,
            sigma_o: 0.05,
            lbfgs_iters: 25,
        },
        &xb_hyb,
        &obs_win,
    )
    .unwrap();
    let da_rmse = (var4d
        .x0_analysis
        .iter()
        .zip(x_true_da.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / 6.0)
        .sqrt();

    // Stage 4: MultiChannelSfno + 1D FNO Spectral Operator + WENO5 Front Advection
    let grid = LatLonGrid::gaussian(6, 12);
    let n_cells = grid.num_cells();
    let mut sfno = MultiChannelSfno::new(grid.clone(), 2, 3).unwrap();
    let mut x_sfno = Vec::with_capacity(2 * n_cells);
    let mut y_sfno = Vec::with_capacity(2 * n_cells);
    for ch in 0..2 {
        x_sfno.extend(rossby_haurwitz_wave(&grid, 0.1 * (ch as f64), 3));
        y_sfno.extend(rossby_haurwitz_wave(&grid, 0.1 * (ch as f64) + 0.15, 3));
    }
    let climo = vec![0.0; 2 * n_cells];
    let mut sfno_rmse = 1.0_f64;
    for _ in 0..32 {
        sfno_rmse = sfno
            .train_step(&x_sfno, &y_sfno, &climo, 0.55, 1.5)
            .unwrap()
            .mean_rmse;
    }
    let fno_in: Vec<f64> = (0..16)
        .map(|j| 0.5 + (2.0 * PI * (j as f64) / 16.0).cos())
        .collect();
    let fno_in32: Vec<f64> = (0..32)
        .map(|j| 0.5 + (2.0 * PI * (j as f64) / 32.0).cos())
        .collect();
    let fno_out =
        fno_spectral_conv_1d(&fno_in, 4, &[1.2, 0.8, -0.3, 0.1], &[0.0, -0.2, 0.3, 0.0], 0.25)
            .unwrap();
    let fno_out32 =
        fno_spectral_conv_1d(&fno_in32, 4, &[1.2, 0.8, -0.3, 0.1], &[0.0, -0.2, 0.3, 0.0], 0.25)
            .unwrap();
    let fno_err = max_nan((0..16).map(|j| (fno_out[j] - fno_out32[2 * j]).abs()));
    let weno_in = [0.08, 0.15, 0.85, 0.90, 0.20, 0.10, 0.05, 0.05];
    let weno_out = weno5_periodic_advect_rk3(&weno_in, 1.0, 1.0, 0.05, 6).unwrap();
    let weno_mass_err = (weno_out.iter().sum::<f64>() - weno_in.iter().sum::<f64>()).abs();

    // Stage 5: Kessler Warm-Rain Microphysics -> Green-Ampt Infiltration -> Muskingum Flood Routing
    let (qv1, qc1, qr1) =
        kessler_warm_rain_microphysics_step(0.017, 0.002, 0.0004, 0.0135, 30.0).unwrap();
    let kessler_err = ((qv1 + qc1 + qr1) - 0.0194).abs();
    let storm_rain_mm = 50_000.0 * qr1; // column-integrated cloudburst mm exceeding 30-min infiltration capacity
    let (_f_new, df_mm, runoff_mm) =
        green_ampt_infiltration_step(4.0, 10.0, 110.0, 0.25, storm_rain_mm, 0.5).unwrap();
    let ga_err = ((df_mm + runoff_mm) - storm_rain_mm).abs();
    let mut hydro_in = vec![12.0_f64; 32];
    hydro_in[2] = 12.0 + 4.5 * runoff_mm;
    hydro_in[3] = 12.0 + 8.0 * runoff_mm;
    hydro_in[4] = 12.0 + 5.0 * runoff_mm;
    let hydro_out = muskingum_channel_routing(&hydro_in, 2.0, 0.20, 1.0).unwrap();
    let peak_in = max_nan(hydro_in.iter().copied());
    let peak_out = max_nan(hydro_out.iter().copied());

    // Stage 6: Mamba-2 SSD Causal Duality + DeepSeek Aux-Loss-Free MoE Routing
    let (m_rec, m_ssd) = mamba2_ssd_dual_forward(
        &[0.85; 8],
        &[0.4, -0.2, 0.3, 0.1].repeat(8),
        &[0.5, 0.3, -0.1, 0.2].repeat(8),
        &fno_out[..8],
        4,
    )
    .unwrap();
    let mamba_err = max_nan(m_rec.iter().zip(m_ssd.iter()).map(|(a, b)| (a - b).abs()));

    let mut moe_scores = Vec::with_capacity(16 * 4);
    for t in 0..16 {
        let tf = (t as f64) * 0.7;
        moe_scores.extend_from_slice(&[1.8, 0.3 * tf.sin(), 0.3 * tf.cos(), -0.2 * (2.0 * tf).sin()]);
    }
    let mut moe_biases = [0.0_f64; 4];
    let mut moe_loads = vec![0usize; 4];
    for _ in 0..24 {
        let (_, l) =
            aux_loss_free_moe_route_and_adapt(16, 4, &moe_scores, &mut moe_biases, 2, 0.09)
                .unwrap();
        moe_loads = l;
    }

    // Stage 7: Trained Korean BPE MetLm Bulletin Generation + DPO Safety Preference Alignment
    let corpus = "[MetML-v0.8 마스터특보] 보안원격탐사·4D-Var·SFNO·수문홍수추적·Mamba2·CQR·LQR 전계층 검증 완료.";
    let tok = BpeTokenizer::train(&corpus.repeat(3), 276);
    let ids = tok.encode(corpus);
    let lm_cfg = MetLmConfig {
        vocab_size: tok.vocab_size(),
        d_model: 24,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 2,
        ffn_dim: 48,
        max_seq_len: ids.len() + 16,
        rms_eps: 1e-5,
    };
    let mut lm = MetLm::new(lm_cfg, 400);
    let mut opt = AdamW::new(&lm.param_sizes(), 2.5e-2, 0.01);
    let mut mon = GradHealthMonitor::new();
    let mut lm_loss = 10.0_f32;
    for _ in 0..20 {
        lm_loss = lm
            .train_step(&ids[..ids.len() - 1], &ids[1..], &mut opt, &mut mon, 2.2e-2, 1.0)
            .unwrap()
            .0;
    }
    let mut kv = PagedKvCache::new(16, 8, lm_cfg.d_model);
    let mut pages = Vec::new();
    let gen_ids = lm.generate_greedy(&ids[..4], 6, &mut kv, &mut pages).unwrap();

    let (dpo_loss, dpo_gw, dpo_gl, dpo_acc) = dpo_preference_loss_and_grad(
        &[-0.32, -0.38, -0.29],
        &[-1.55, -1.48, -1.62],
        &[-0.82, -0.85, -0.79],
        &[-0.84, -0.81, -0.88],
        0.5,
    )
    .unwrap();

    // Stage 8: CQR Flood-Peak Interval + Bonawitz SecAgg + Discrete LQR Floodgate Stabilization
    let cal_lo = [80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0];
    let cal_hi = [92.0, 97.0, 102.0, 107.0, 112.0, 117.0, 122.0, 127.0, 132.0];
    let cal_y = [84.0, 99.0, 96.0, 101.0, 108.0, 119.5, 116.0, 121.0, 126.0];
    let (cqr_q, cqr_ivs) = conformalized_quantile_regression_cqr(
        &cal_lo,
        &cal_hi,
        &cal_y,
        &[peak_out - 6.0],
        &[peak_out + 6.0],
        0.10,
    )
    .unwrap();

    let sec_grads = vec![
        vec![cqr_ivs[0].0, cqr_ivs[0].1, da_rmse],
        vec![cqr_ivs[0].0 + 1.0, cqr_ivs[0].1 + 1.0, sfno_rmse],
        vec![cqr_ivs[0].0 - 1.0, cqr_ivs[0].1 - 1.0, oem.dfs_signal],
    ];
    let (_sec_up, sec_sum) = bonawitz_secure_aggregation_round(&sec_grads, 400).unwrap();
    let sec_err = (sec_sum[0] - 3.0 * cqr_ivs[0].0).abs();

    let lqr = dlqr_gain_and_riccati(
        2,
        1,
        &[1.0, 0.1, 0.0, 0.98],
        &[0.005, 0.1],
        &[6.0, 0.0, 0.0, 1.0],
        &[0.1],
        160,
    )
    .unwrap();
    let mut gate_state = [0.01 * (cqr_ivs[0].1 - 12.0), 0.25];
    for _ in 0..90 {
        let u = -(lqr.k_gain[0] * gate_state[0] + lqr.k_gain[1] * gate_state[1]);
        gate_state = [
            gate_state[0] + 0.1 * gate_state[1] + 0.005 * u,
            0.98 * gate_state[1] + 0.1 * u,
        ];
    }
    let gate_resid = gate_state[0].hypot(gate_state[1]);

    let all_finite = nearest_deg.is_finite()
        && oem.dfs_signal.is_finite()
        && da_rmse.is_finite()
        && sfno_rmse.is_finite()
        && fno_err.is_finite()
        && weno_mass_err.is_finite()
        && kessler_err.is_finite()
        && ga_err.is_finite()
        && runoff_mm.is_finite()
        && peak_in.is_finite()
        && peak_out.is_finite()
        && mamba_err.is_finite()
        && lm_loss.is_finite()
        && dpo_loss.is_finite()
        && dpo_acc.is_finite()
        && cqr_q.is_finite()
        && sec_err.is_finite()
        && gate_resid.is_finite();

    let ok = all_finite
        && recon_secret == master_secret
        && healed == telemetry
        && healed_bits == 16
        && tag_tx == tag_rx
        && nearest_id == 0
        && nearest_deg < 0.2
        && oem.dfs_signal > 2.5
        && var4d.final_cost < var4d.initial_cost
        && da_rmse < 0.10
        && sfno_rmse < 0.03
        && fno_err < 1e-12
        && weno_mass_err < 1e-12
        && kessler_err < 1e-15
        && ga_err < 1e-12
        && runoff_mm > 5.0
        && peak_out < peak_in
        && mamba_err < 1e-13
        && moe_loads.iter().all(|&c| c >= 4)
        && lm_loss < 0.65
        && gen_ids.len() == 10
        && (dpo_acc - 1.0).abs() < 1e-12
        && dpo_loss < 0.50
        && dpo_gw[0] < 0.0
        && dpo_gl[0] > 0.0
        && cqr_ivs[0].1 > cqr_ivs[0].0
        && sec_err < 1e-11
        && gate_resid < 1e-3;

    UseCaseResult::new(
        "P400",
        CAT30,
        "MetML v0.8 400문제 그랜드 마스터(Shamir·SECDED·HMAC·OEM·ETKF-4DVar·SFNO·FNO·WENO5·Kessler-수문·Mamba2-MoE·MetLm-DPO·CQR-SecAgg-LQR)",
        ok,
        format!(
            "Shamir+HMAC(OK)->OEM(DFS={:.2})+4DVar({da_rmse:.4})->SFNO({sfno_rmse:.4})->수문({peak_in:.0}->{peak_out:.0})->Mamba2({mamba_err:.1e})->MetLm({lm_loss:.2})/DPO(acc={dpo_acc:.1})->SecAgg({sec_err:.1e})+LQR({gate_resid:.1e})",
            oem.dfs_signal
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_p369_to_p400() {
        let res = run_p369_to_p400();
        assert_eq!(res.len(), 32, "expected exactly 32 use-case problems (P369..=P400)");
        for (idx, r) in res.iter().enumerate() {
            let expected_id = format!("P{:03}", 369 + idx);
            assert_eq!(r.id, expected_id, "unexpected ID at offset {idx}");
            let expected_cat = if 369 + idx <= 388 { CAT29 } else { CAT30 };
            assert_eq!(r.category, expected_cat, "unexpected category for {}", r.id);
            assert!(
                r.passed,
                "Use case {} ({}) FAILED: {}",
                r.id, r.title, r.metric_summary
            );
        }
    }
}
