//! Categories 35 & 36 (`P469`..=`P500`):
//! - 35. 우주환경·전리층·성층권역학·빙하조석·탄소순환·신재생기상 (`P469`..=`P488`)
//! - 36. 전우주-지구-문명 초융합·인증AI·500문제 그랜드 마스터 (`P489`..=`P500`)

use super::UseCaseResult;
use core::f64::consts::PI;
use metml_core::{
    chacha20_xor_stream, gf256_reed_solomon_reconstruct, gf256_reed_solomon_systematic_encode,
    lz77_compress, lz77_decompress, siphash24_mac,
};
use metml_nn::{
    clifford_ga3_rotor_rotate, cusum_and_bocpd_changepoint, dynamic_mode_decomposition_dmd,
    egnn_equivariant_layer_3d, holt_winters_additive_forecast, ibp_certified_linf_margin,
    kirchenbauer_watermark_score, mondrian_group_conformal_intervals, prm_best_of_n_step_verify,
    rvq_residual_vector_quantize, sindy_discover_ode, singular_spectrum_analysis_ssa,
    sparse_autoencoder_topk_step, temperature_scaling_and_ece, vietoris_rips_persistence_0d_1d,
    BpeTokenizer,
};
use metml_tensor::{
    fast_sweeping_eikonal_2d, hosvd_tucker_3d, interior_point_ineq_qp,
    kabsch_procrustes_align_3d,
};
use metml_weather::{
    acoustic_sound_speed_and_duct_gradient, aviation_icing_and_contrail_appleman,
    burton_dst_storm_integrate, canopy_vpd_and_gpp_umol_m2_s, carbon_cycle_3box_revelle_step,
    gps_dual_freq_tec_delay_m, harmonic_tide_4constituent_height_m,
    ionosphere_plasma_freq_and_muf_mhz, optical_turbulence_fried_r0_and_rytov,
    parker_spiral_garden_hose_angle_deg, pv_tilted_irradiance_and_noct_power,
    qbo_holton_lindzen_step, rossby_haurwitz_wave, shallow_ice_glen_dome_profile,
    ssw_polar_vortex_reversal_index, tem_brewer_dobson_residual_velocity,
    tsunami_greens_law_shoaling, urban_canyon_uhi_max_kelvin, weibull_mean_wind_power_density_wm2,
    wind_turbine_weibull_and_jensen_wake, CubedSphereGrid, LatLonGrid, MultiChannelSfno, GRAVITY_G,
};

const CAT35: &str = "35. 우주환경·전리층·성층권역학·빙하조석·탄소순환·신재생기상";
const CAT36: &str = "36. 전우주-지구-문명 초융합·인증AI·500문제 그랜드 마스터";

#[inline]
fn max_nan(it: impl IntoIterator<Item = f64>) -> f64 {
    super::max_nan_f64(it)
}

#[inline]
fn min_nan(it: impl IntoIterator<Item = f64>) -> f64 {
    super::min_nan_f64(it)
}

pub fn run_p469_to_p500() -> Vec<UseCaseResult> {
    vec![
        p469_ionosphere_f2_plasma_freq_and_hf_muf(),
        p470_gnss_dual_frequency_ionospheric_tec_elimination(),
        p471_burton_dst_geomagnetic_storm_main_and_recovery(),
        p472_parker_spiral_heliospheric_imf_garden_hose(),
        p473_tem_brewer_dobson_stratospheric_upwelling(),
        p474_qbo_holton_lindzen_wave_momentum_descent(),
        p475_wmo_major_vs_minor_sudden_stratospheric_warming(),
        p476_harmonic_4constituent_tide_and_courtier_factor(),
        p477_tsunami_greens_law_coastal_shoaling_amplification(),
        p478_vialov_glen_shallow_ice_sheet_dome_profile(),
        p479_three_box_carbon_cycle_revelle_buffer_effect(),
        p480_jensen_wind_farm_wake_deficit_and_power_loss(),
        p481_weibull_lanczos_wind_power_density_rayleigh(),
        p482_pv_poa_irradiance_and_noct_heatwave_derating(),
        p483_acoustic_sound_speed_nocturnal_inversion_duct(),
        p484_fried_r0_and_rytov_optical_turbulence_seeing(),
        p485_oke_urban_canyon_sky_view_heat_island(),
        p486_canopy_vpd_stomatal_closure_drought_gpp(),
        p487_aviation_supercooled_icing_and_appleman_contrail(),
        p488_compound_space_weather_and_spring_tide_hazard(),
        p489_cme_dst_storm_cusum_bocpd_online_alert(),
        p490_qbo_stratospheric_shear_exact_dmd_koopman(),
        p491_tidal_ssa_denoising_and_holt_winters_extrapolation(),
        p492_tsunami_bathymetry_fast_sweeping_eikonal_arrival(),
        p493_carbon_revelle_trajectory_sindy_rate_discovery(),
        p494_offshore_wind_wake_interior_point_qp_dispatch(),
        p495_contrail_hazard_ibp_certified_calibrated_classifier(),
        p496_typhoon_tda_loop_and_mondrian_regional_conformal(),
        p497_kabsch_egnn_clifford_3d_cloud_invariant_pipeline(),
        p498_reanalysis_hosvd_rvq_reed_solomon_space_codec(),
        p499_sae_prm_watermarked_authenticated_ai_advisory(),
        p500_metml_v09_500_problem_grand_master_pipeline(),
    ]
}

// ============================================================================
// Category 35: Space Weather, Stratosphere, Tides/Tsunami, Ice, Carbon & Energy
// ============================================================================

fn p469_ionosphere_f2_plasma_freq_and_hf_muf() -> UseCaseResult {
    // Daytime F2 peak Ne = 1.6e12 m^-3 vs nighttime Ne = 2.5e11 m^-3 at 60 deg oblique incidence
    let (fp_day, muf_day) = ionosphere_plasma_freq_and_muf_mhz(1.6e12, 60.0).unwrap();
    let (fp_night, muf_night) = ionosphere_plasma_freq_and_muf_mhz(2.5e11, 60.0).unwrap();
    let ok = (fp_day - 11.357).abs() < 0.05
        && (muf_day - 2.0 * fp_day).abs() < 1e-6
        && muf_day > muf_night * 2.5;
    UseCaseResult::new(
        "P469",
        CAT35,
        "전리층 F2층 플라즈마 주파수(f_p) 및 시컨트 법칙 단파 기상통신 최대사용주파수(MUF) 주야간 변동",
        ok,
        format!("주간 f_p={fp_day:.2}MHz(MUF={muf_day:.2}MHz) vs 야간 f_p={fp_night:.2}MHz(MUF={muf_night:.2}MHz)"),
    )
}

fn p470_gnss_dual_frequency_ionospheric_tec_elimination() -> UseCaseResult {
    let f1 = 1.575_42_f64; // GPS L1 GHz
    let f2 = 1.227_60_f64; // GPS L2 GHz
    let true_geo_range_m = 20_200_000.0_f64;
    let d1 = gps_dual_freq_tec_delay_m(65.0, f1).unwrap();
    let d2 = gps_dual_freq_tec_delay_m(65.0, f2).unwrap();
    let p1 = true_geo_range_m + d1;
    let p2 = true_geo_range_m + d2;
    // Ionosphere-free dual-frequency linear combination: (f1^2 P1 - f2^2 P2) / (f1^2 - f2^2) cancels 1/f^2 delay!
    let p_iono_free = (f1 * f1 * p1 - f2 * f2 * p2) / (f1 * f1 - f2 * f2);
    let residual_cm = (p_iono_free - true_geo_range_m).abs() * 100.0;
    let ok = d1 > 10.0 && d2 > 17.0 && residual_cm < 1e-6;
    UseCaseResult::new(
        "P470",
        CAT35,
        "GPS 이중주파수(L1/L2) 전리층 STEC(65 TECU) 군지연 산출 및 무전리층 선형결합 지연 완벽 소거",
        ok,
        format!("L1 지연={d1:.2}m, L2 지연={d2:.2}m -> 무전리층 결합 잔차={residual_cm:.2e} cm"),
    )
}

fn p471_burton_dst_geomagnetic_storm_main_and_recovery() -> UseCaseResult {
    // 4h quiet -> 8h intense CME southward Bz (VBs = 10 mV/m) -> 16h recovery (VBs = 0.2 mV/m)
    let mut vbs = vec![0.2_f64; 4];
    vbs.extend(vec![10.0_f64; 8]);
    vbs.extend(vec![0.2_f64; 16]);
    let dst = burton_dst_storm_integrate(&vbs, 1.0, -4.0).unwrap();
    let min_dst = min_nan(dst.iter().copied());
    let final_dst = *dst.last().unwrap();
    let ok = min_dst < -200.0 && final_dst > min_dst * 0.20;
    UseCaseResult::new(
        "P471",
        CAT35,
        "Burton-McPherron-Russell 지자기 폭풍 환전류 적분 CME 남향 자기장 유입 주상(Dst<-200nT) 및 지수 회복",
        ok,
        format!("주상 최저 Dst={min_dst:.1} nT (슈퍼스톰), 16시간 회복 후 Dst={final_dst:.1} nT"),
    )
}

fn p472_parker_spiral_heliospheric_imf_garden_hose() -> UseCaseResult {
    let psi_mercury = parker_spiral_garden_hose_angle_deg(0.39, 400.0).unwrap();
    let psi_earth = parker_spiral_garden_hose_angle_deg(1.00, 400.0).unwrap();
    let psi_jupiter = parker_spiral_garden_hose_angle_deg(5.20, 400.0).unwrap();
    let ok = psi_mercury < 25.0 && (44.0..=50.0).contains(&psi_earth) && psi_jupiter > 78.0;
    UseCaseResult::new(
        "P472",
        CAT35,
        "태양권 파커 나선(Parker Spiral) 행성간 자기장 각도 수성(0.39AU)·지구(1AU ~47°)·목성(5.2AU) 변화",
        ok,
        format!("나선각 ψ: 수성={psi_mercury:.1}°, 지구={psi_earth:.1}°, 목성={psi_jupiter:.1}°"),
    )
}

fn p473_tem_brewer_dobson_stratospheric_upwelling() -> UseCaseResult {
    // Eulerian mean w_bar is weakly negative (-0.15 mm/s), yet strong planetary-wave eddy heat flux divergence drives positive TEM w*!
    let (v_star, w_star) =
        tem_brewer_dobson_residual_velocity(-0.05, -0.000_15, -0.012, 0.000_028, 0.035).unwrap();
    let ok = v_star > 0.25 && w_star > 0.000_5;
    UseCaseResult::new(
        "P473",
        CAT35,
        "변환 오일러 평균(TEM) 성층권 Brewer-Dobson 잔차 순환(오일러 하강 역전 열대 순상승류 w*>0) 진단",
        ok,
        format!("오일러 w̄=-0.15 mm/s -> 에디 열속 보정 TEM w*=+{:.2} mm/s, v*=+{v_star:.2} m/s", w_star * 1e3),
    )
}

fn p474_qbo_holton_lindzen_wave_momentum_descent() -> UseCaseResult {
    let nz = 24usize;
    let u0: Vec<f64> = (0..nz)
        .map(|k| 16.0 * (2.0 * PI * (k as f64) / 18.0).sin())
        .collect();
    let mut u = u0.clone();
    for _ in 0..12 {
        u = qbo_holton_lindzen_step(&u, 1000.0, 0.05, 22.0, 0.25, 43_200.0).unwrap();
    }
    let delta_norm = (u.iter().zip(&u0).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / nz as f64).sqrt();
    let max_u = max_nan(u.iter().map(|v| v.abs()));
    let ok = delta_norm > 0.05 && max_u < 30.0 && u[0] == 0.0;
    UseCaseResult::new(
        "P474",
        CAT35,
        "Holton-Lindzen 적도 성층권 준2년주기진동(QBO) 켈빈·로스비중력파 임계고도 운동량 퇴적 적분",
        ok,
        format!("24층 성층권 풍속 변화 RMS={delta_norm:.3} m/s, 최대풍속={max_u:.2} m/s (수치안정)"),
    )
}

fn p475_wmo_major_vs_minor_sudden_stratospheric_warming() -> UseCaseResult {
    let (maj1, min1, sev1) = ssw_polar_vortex_reversal_index(-15.5, 24.0).unwrap();
    let (maj2, min2, sev2) = ssw_polar_vortex_reversal_index(8.0, 14.0).unwrap();
    let (maj3, min3, _) = ssw_polar_vortex_reversal_index(32.0, -25.0).unwrap();
    let ok = maj1 && !min1 && !maj2 && min2 && !maj3 && !min3 && sev1 > sev2;
    UseCaseResult::new(
        "P475",
        CAT35,
        "WMO 10hPa 돌연성층권승온(SSW) 분류: 극소용돌이 동풍 역전 Major SSW vs 온도역전 Minor SSW",
        ok,
        format!("Major SSW=(maj={maj1}, 강도={sev1:.1}), Minor SSW=(min={min2}, 강도={sev2:.1}), 정상극야=(maj={maj3})"),
    )
}

fn p476_harmonic_4constituent_tide_and_courtier_factor() -> UseCaseResult {
    // Incheon-like macro-tidal semidiurnal regime: M2=2.9m, S2=1.1m, K1=0.4m, O1=0.3m
    let hours: Vec<f64> = (0..360).map(|h| h as f64).collect(); // 15-day spring-neap cycle
    let (eta, form_f) =
        harmonic_tide_4constituent_height_m(&hours, [2.9, 1.1, 0.4, 0.3], [0.0, 0.0, 0.2, 0.4])
            .unwrap();
    let max_hw = max_nan(eta.iter().copied());
    let min_lw = min_nan(eta.iter().copied());
    let spring_range = max_hw - min_lw;
    let ok = form_f < 0.25 && spring_range > 8.0;
    UseCaseResult::new(
        "P476",
        CAT35,
        "4대 분조(M2·S2·K1·O1) 조화 조석 합성 서해안 대조기 조차(>8m) 및 반일주조 형태수(F<0.25) 검증",
        ok,
        format!("15일 대조기 최대조차={spring_range:.2} m, Courtier 조석형태수 F={form_f:.3} (반일주조)"),
    )
}

fn p477_tsunami_greens_law_coastal_shoaling_amplification() -> UseCaseResult {
    let bathy = [4000.0, 2000.0, 500.0, 100.0, 25.0, 8.0];
    let (amps, arrival_s) = tsunami_greens_law_shoaling(4000.0, 0.60, &bathy, 20_000.0).unwrap();
    let coastal_amp = *amps.last().unwrap();
    let expected_ratio = (4000.0_f64 / 8.0).powf(0.25);
    let monotone_shoal = amps.windows(2).all(|w| w[1] > w[0]);
    let ok = monotone_shoal
        && ((coastal_amp / 0.60) - expected_ratio).abs() < 1e-12
        && arrival_s > 900.0;
    UseCaseResult::new(
        "P477",
        CAT35,
        "Green의 법칙 쓰나미 천수 증폭(수심 4000m->8m 파고 4.73배 급증) 및 천수 도달시간 적분",
        ok,
        format!("심해 0.60m -> 연안 8m 수심 파고={coastal_amp:.2}m ({expected_ratio:.2}x), 도달시간={:.1}분", arrival_s / 60.0),
    )
}

fn p478_vialov_glen_shallow_ice_sheet_dome_profile() -> UseCaseResult {
    let radii = [0.0, 150_000.0, 300_000.0, 450_000.0, 600_000.0];
    let h_cold = shallow_ice_glen_dome_profile(&radii, 600_000.0, 0.25, 1.0e-24).unwrap();
    // Warmer softer ice (10x higher Glen fluidity A) yields thinner dome H0 ~ A^{-1/8}
    let h_warm = shallow_ice_glen_dome_profile(&radii, 600_000.0, 0.25, 1.0e-23).unwrap();
    let ok = h_cold[0] > 3200.0
        && h_cold[0] > h_warm[0] * 1.30
        && h_cold.windows(2).all(|w| w[1] < w[0])
        && h_cold[4] == 0.0;
    UseCaseResult::new(
        "P478",
        CAT35,
        "Glen 유동법칙(n=3) Vialov 대륙빙상 돔 두께 해석해 및 온난 연화(A×10)에 따른 빙상 박화 검증",
        ok,
        format!("한랭 빙상 정상두께={:.0}m -> 온난 연화 정상두께={:.0}m, 빙연 두께={:.1}m", h_cold[0], h_warm[0], h_cold[4]),
    )
}

fn p479_three_box_carbon_cycle_revelle_buffer_effect() -> UseCaseResult {
    let init_tot = 590.0 + 900.0 + 2000.0;
    let emitted = 10.0 * 0.5 * 60.0; // 300 PgC over 30 years
    let (ca_buffered, cs_buffered, cb_buffered) =
        carbon_cycle_3box_revelle_step(590.0, 900.0, 2000.0, 10.0, 10.5, 0.5, 60).unwrap();
    let (ca_unbuf, cs_unbuf, _) =
        carbon_cycle_3box_revelle_step(590.0, 900.0, 2000.0, 10.0, 1.0, 0.5, 60).unwrap();
    let mass_err = ((ca_buffered + cs_buffered + cb_buffered) - (init_tot + emitted)).abs();
    let airborne_frac = (ca_buffered - 590.0) / emitted;
    let ok = mass_err < 1e-9 && ca_buffered > ca_unbuf + 35.0 && cs_buffered < cs_unbuf;
    UseCaseResult::new(
        "P479",
        CAT35,
        "3박스 전구 탄소순환 Revelle 해양 완충계수(ξ=10.5) 대기 CO₂ 잔류율 증가 및 총탄소 보존 증명",
        ok,
        format!("300PgC 배출 대기잔류율={:.1}% (무완충 대비 +{:.1}PgC), 질량보존오차={mass_err:.2e}", airborne_frac * 100.0, ca_buffered - ca_unbuf),
    )
}

fn p480_jensen_wind_farm_wake_deficit_and_power_loss() -> UseCaseResult {
    let (u_near, p_near) =
        wind_turbine_weibull_and_jensen_wake(11.0, 126.0, 0.82, 3.0 * 126.0, 0.04).unwrap();
    let (u_far, p_far) =
        wind_turbine_weibull_and_jensen_wake(11.0, 126.0, 0.82, 10.0 * 126.0, 0.04).unwrap();
    let ok = u_near < u_far && p_near < 0.30 && p_far > 0.50 && p_far > p_near * 2.0;
    UseCaseResult::new(
        "P480",
        CAT35,
        "Jensen 해상풍력 단지 후류(Wake) 모델: 3D 근접 배치 vs 10D 이격 배치 시 후속 터빈 출력 회복",
        ok,
        format!("3D 이격 풍속={u_near:.2}m/s(출력비 {:.1}%) -> 10D 이격={u_far:.2}m/s(출력비 {:.1}%)", p_near * 100.0, p_far * 100.0),
    )
}

fn p481_weibull_lanczos_wind_power_density_rayleigh() -> UseCaseResult {
    // For Rayleigh distribution (shape k = 2), Gamma(1 + 3/2) = Gamma(2.5) = 0.75 * sqrt(pi) = 1.329340388179137!
    let rho = 1.225_f64;
    let c = 10.0_f64;
    let wpd = weibull_mean_wind_power_density_wm2(rho, c, 2.0).unwrap();
    let exact = 0.5 * rho * c.powi(3) * 0.75 * PI.sqrt();
    let rel_err = ((wpd - exact) / exact).abs();
    let ok = rel_err < 1e-12;
    UseCaseResult::new(
        "P481",
        CAT35,
        "Lanczos 감마함수 기반 Weibull(k=2 Rayleigh) 평균 풍력에너지 밀도 해석해 10⁻¹² 정밀도 일치",
        ok,
        format!("풍력에너지 밀도={wpd:.4} W/m² (해석해 {exact:.4}, 상대오차={rel_err:.2e})"),
    )
}

fn p482_pv_poa_irradiance_and_noct_heatwave_derating() -> UseCaseResult {
    let (poa, tc_cool, p_cool) =
        pv_tilted_irradiance_and_noct_power(900.0, 800.0, 140.0, 32.0, 32.0, 10.0, 45.0).unwrap();
    let (_, tc_hot, p_hot) =
        pv_tilted_irradiance_and_noct_power(900.0, 800.0, 140.0, 32.0, 32.0, 38.0, 45.0).unwrap();
    let loss_pct = (1.0 - p_hot / p_cool) * 100.0;
    let ok = poa > 920.0 && tc_hot > tc_cool + 27.9 && loss_pct > 10.0;
    UseCaseResult::new(
        "P482",
        CAT35,
        "Liu-Jordan 경사면 일사량(POA) 및 NOCT 태양광 셀 발열 모델 기반 폭염(38°C) 출력 감쇠 정량화",
        ok,
        format!("POA={poa:.0}W/m², 봄철(10°C) 셀 {tc_cool:.1}°C->{p_cool:.3}kW/kWp vs 폭염 셀 {tc_hot:.1}°C(-{loss_pct:.1}%)"),
    )
}

fn p483_acoustic_sound_speed_nocturnal_inversion_duct() -> UseCaseResult {
    // Daytime convective lapse (-0.009 K/m, calm) refracts upward; nocturnal inversion (+0.03 K/m + tailwind shear) forms downward duct!
    let (c_day, grad_day, duct_day) =
        acoustic_sound_speed_and_duct_gradient(300.0, 0.012, -0.009, 0.0).unwrap();
    let (_, grad_night, duct_night) =
        acoustic_sound_speed_and_duct_gradient(282.0, 0.006, 0.035, 0.025).unwrap();
    let ok = c_day > 347.0 && !duct_day && grad_day < 0.0 && duct_night && grad_night > 0.04;
    UseCaseResult::new(
        "P483",
        CAT35,
        "습윤 대기 음속 및 야간 복사역전+순풍 연직시어 결합 하향 굴절 음향 덕트(Acoustic Duct) 판별",
        ok,
        format!("주간 dc_eff/dz={grad_day:.4}/s(덕트={duct_day}) vs 야간역전 +{grad_night:.4}/s(덕트={duct_night})"),
    )
}

fn p484_fried_r0_and_rytov_optical_turbulence_seeing() -> UseCaseResult {
    let (r0_calm, ryt_calm) =
        optical_turbulence_fried_r0_and_rytov(1.0e-16, 550.0, 3000.0).unwrap();
    let (r0_turb, ryt_turb) =
        optical_turbulence_fried_r0_and_rytov(5.0e-14, 550.0, 3000.0).unwrap();
    let ok = r0_calm > r0_turb * 25.0 && ryt_calm < 0.1 && ryt_turb > 1.0;
    UseCaseResult::new(
        "P484",
        CAT35,
        "광학 난류 Fried 결맞음 직경(r₀) 및 Rytov 섬광 분산(σ_R²) 청명 야간 vs 주간 강난류 비교",
        ok,
        format!("청명 r₀={:.1}cm(σ_R²={ryt_calm:.3}) vs 강난류 r₀={:.2}cm(포화섬광 σ_R²={ryt_turb:.2})", r0_calm * 100.0, r0_turb * 100.0),
    )
}

fn p485_oke_urban_canyon_sky_view_heat_island() -> UseCaseResult {
    let uhi_downtown = urban_canyon_uhi_max_kelvin(0.28, 2000.0, 0.8).unwrap();
    let uhi_park = urban_canyon_uhi_max_kelvin(0.94, 850.0, 3.5).unwrap();
    let ok = uhi_downtown > 8.5 && uhi_park < 1.0;
    UseCaseResult::new(
        "P485",
        CAT35,
        "Oke 도시 협곡 하늘시계지수(SVF=0.28)·열어드미턴스 모델 야간 도심 열섬(UHI) vs 녹지 냉섬 대비",
        ok,
        format!("고층빌딩 협곡 ΔT_max=+{uhi_downtown:.2} K vs 도시공원 개방지 +{uhi_park:.2} K"),
    )
}

fn p486_canopy_vpd_stomatal_closure_drought_gpp() -> UseCaseResult {
    let (vpd_opt, gpp_opt) = canopy_vpd_and_gpp_umol_m2_s(24.0, 75.0, 1400.0, 0.055, 32.0).unwrap();
    let (vpd_hw, gpp_hw) = canopy_vpd_and_gpp_umol_m2_s(38.0, 18.0, 1400.0, 0.055, 32.0).unwrap();
    let ok = vpd_hw > 5.0 && vpd_opt < 1.0 && gpp_hw < gpp_opt * 0.25;
    UseCaseResult::new(
        "P486",
        CAT35,
        "생태기상 수증기압포차(VPD) 기공 폐쇄 모델: 동일 일사량 하 폭염·가뭄(38°C, RH 18%) 탄소흡수 급감",
        ok,
        format!("적정 VPD={vpd_opt:.2}kPa(GPP={gpp_opt:.1}) -> 폭염가뭄 VPD={vpd_hw:.2}kPa(GPP={gpp_hw:.1} μmol/m²/s)"),
    )
}

fn p487_aviation_supercooled_icing_and_appleman_contrail() -> UseCaseResult {
    // Lower-troposphere icing cloud (-8 C, RH 98%, 700 hPa) vs upper-troposphere cruise contrail (-54 C, RH 75%, 230 hPa)
    let (ice_low, _, contrail_low) =
        aviation_icing_and_contrail_appleman(-8.0, 98.0, 700.0, 0.35).unwrap();
    let (ice_high, t_crit_high, contrail_high) =
        aviation_icing_and_contrail_appleman(-54.0, 75.0, 230.0, 0.38).unwrap();
    let ok = ice_low > 0.90 && !contrail_low && ice_high == 0.0 && contrail_high && t_crit_high > -50.0;
    UseCaseResult::new(
        "P487",
        CAT35,
        "항공기상 과냉각 수적 착빙(700hPa) 및 성층권 하부(230hPa) Schmidt-Appleman 영구 비행운 판별",
        ok,
        format!("700hPa 착빙지수={ice_low:.2}(비행운={contrail_low}), 230hPa T_crit={t_crit_high:.1}°C(영구비행운={contrail_high})"),
    )
}

fn p488_compound_space_weather_and_spring_tide_hazard() -> UseCaseResult {
    // Simultaneous geomagnetic storm degrading GNSS L1 positioning + macro-tidal spring high water
    let dst = burton_dst_storm_integrate(&[12.0; 6], 1.0, -10.0).unwrap();
    let gnss_err_m = gps_dual_freq_tec_delay_m(110.0, 1.575_42).unwrap();
    let (tide, _) = harmonic_tide_4constituent_height_m(&[0.0], [2.8, 1.2, 0.4, 0.3], [0.0; 4]).unwrap();
    let ok = dst[5] < -140.0 && gnss_err_m > 17.5 && tide[0] > 4.5;
    UseCaseResult::new(
        "P488",
        CAT35,
        "태양폭풍 전리층 교란(110 TECU 단일주파수 GPS 오차) 및 대조기 만조 해수면 복합 재난 시나리오",
        ok,
        format!("Dst={:.1}nT, 단일주파수 GPS 오차={gnss_err_m:.2}m, 대조기 만조위=+{:.2}m", dst[5], tide[0]),
    )
}

// ============================================================================
// Category 36: Cosmos-Earth-Civilization Hyper-Fusion & P500 Grand Master
// ============================================================================

fn p489_cme_dst_storm_cusum_bocpd_online_alert() -> UseCaseResult {
    // 20h quiet solar wind followed by sudden CME sheath arrival at t = 20h
    let mut vbs = vec![0.15_f64; 20];
    vbs.extend(vec![11.0_f64; 15]);
    let dst = burton_dst_storm_integrate(&vbs, 0.5, -2.0).unwrap();
    let (alarms, cp_prob) = cusum_and_bocpd_changepoint(&dst, 20.0, 2.2).unwrap();
    let peak_storm_cp = max_nan(cp_prob[20..26].iter().copied());
    let ok = alarms.iter().any(|&t| (20..=27).contains(&t)) && peak_storm_cp > 0.15;
    UseCaseResult::new(
        "P489",
        CAT36,
        "지자기 폭풍 Burton Dst 궤적 + CUSUM/BOCPD 온라인 변화점 탐지 결합 CME 충격파 실시간 경보",
        ok,
        format!("CME 유입(t=20) 후 최초 경보 t={}, BOCPD 변화확률 피크={peak_storm_cp:.3}", alarms[0]),
    )
}

fn p490_qbo_stratospheric_shear_exact_dmd_koopman() -> UseCaseResult {
    let (nz, nt) = (12usize, 16usize);
    let mut u = (0..nz)
        .map(|k| 12.0 * (2.0 * PI * k as f64 / 10.0).sin())
        .collect::<Vec<f64>>();
    let mut snaps_col = Vec::with_capacity(nz * nt);
    for _ in 0..nt {
        snaps_col.extend_from_slice(&u);
        u = qbo_holton_lindzen_step(&u, 1200.0, 0.04, 24.0, 0.2, 21_600.0).unwrap();
    }
    let (eigs, rmse) = dynamic_mode_decomposition_dmd(nz, nt, &snaps_col, 3).unwrap();
    let max_mod = max_nan(eigs.iter().map(|&(r, im)| r.hypot(im)));
    let ok = eigs.len() == 3 && rmse < 0.05 && (0.90..=1.05).contains(&max_mod);
    UseCaseResult::new(
        "P490",
        CAT36,
        "성층권 QBO 파동-평균류 적분 스냅샷 + Exact DMD 쿠프만 저랭크 고유모드 분해",
        ok,
        format!("3모드 DMD 1-step RMSE={rmse:.4} m/s, 주 고유값 절대치 |λ|={max_mod:.4}"),
    )
}

fn p491_tidal_ssa_denoising_and_holt_winters_extrapolation() -> UseCaseResult {
    // 12.0h solar semidiurnal S2 tide + surge drift corrupted by wave gauge noise -> SSA denoise -> Holt-Winters 6h forecast
    let hours: Vec<f64> = (0..54).map(|h| h as f64).collect();
    let (clean_tide, _) =
        harmonic_tide_4constituent_height_m(&hours, [0.05, 1.8, 0.0, 0.0], [0.0; 4]).unwrap();
    let clean_all: Vec<f64> = clean_tide
        .iter()
        .enumerate()
        .map(|(t, &eta)| eta + 0.02 * t as f64)
        .collect();
    let noisy_hist: Vec<f64> = clean_all[..48]
        .iter()
        .enumerate()
        .map(|(t, &v)| v + 0.35 * ((t as f64 * 2.9).sin()))
        .collect();
    let (ssa_clean, _) = singular_spectrum_analysis_ssa(&noisy_hist, 16, &[0, 1, 2]).unwrap();
    let fcst = holt_winters_additive_forecast(&ssa_clean, 12, 0.4, 0.2, 0.4, 6).unwrap();
    let rmse = (fcst
        .iter()
        .zip(&clean_all[48..54])
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / 6.0)
        .sqrt();
    let ok = rmse < 0.35;
    UseCaseResult::new(
        "P491",
        CAT36,
        "4분조 조화 조석 + SSA 한켈 디노이징 + Holt-Winters 삼중평활 결합 연안 폭풍해일 수위 예보",
        ok,
        format!("6시간 선행 조위·해일 예측 RMSE={rmse:.3} m"),
    )
}

fn p492_tsunami_bathymetry_fast_sweeping_eikonal_arrival() -> UseCaseResult {
    // 15x15 coastal shelf where depth shallows eastward from 4000m to 100m -> slowness s = 1 / sqrt(g * h) increases nearshore!
    let (nx, ny) = (15usize, 15usize);
    let mut depths_row = Vec::with_capacity(nx);
    let mut slowness = vec![0.0_f64; nx * ny];
    for ix in 0..nx {
        let h = 4000.0 - 3900.0 * (ix as f64) / ((nx - 1) as f64);
        depths_row.push(h);
        let s_sec_per_km = 1000.0 / (GRAVITY_G * h).sqrt();
        for iy in 0..ny {
            slowness[iy * nx + ix] = s_sec_per_km;
        }
    }
    let (_, t_1d) = tsunami_greens_law_shoaling(4000.0, 0.5, &depths_row, 10_000.0).unwrap();
    let t_2d = fast_sweeping_eikonal_2d(nx, ny, &slowness, (0, 7), 10.0, 4).unwrap();
    let eikonal_coast_s = t_2d[7 * nx + (nx - 1)];
    let rel_diff = ((eikonal_coast_s - t_1d) / t_1d).abs();
    let ok = rel_diff < 0.05 && eikonal_coast_s > 900.0;
    UseCaseResult::new(
        "P492",
        CAT36,
        "쓰나미 천수 느리기장(1/√gh) + 2D Fast Sweeping Eikonal 대륙붕 파면 도달시간 1D 적분해 교차검증",
        ok,
        format!("2D Eikonal 도달시간={eikonal_coast_s:.1}s vs 1D Green 적분={t_1d:.1}s (차이 {:.2}%)", rel_diff * 100.0),
    )
}

fn p493_carbon_revelle_trajectory_sindy_rate_discovery() -> UseCaseResult {
    // 2-state [ΔC_a, ΔC_s] pulse relaxation: SINDy discovers negative atmospheric uptake AND positive Revelle ocean back-pressure!
    let mut ca = 670.0_f64;
    let mut cs = 900.0_f64;
    let mut cb = 2000.0_f64;
    let dt = 0.05_f64;
    let mut states_2d = Vec::with_capacity(80);
    let mut derivs_2d = Vec::with_capacity(80);
    for _ in 0..40 {
        let (na, ns, nb) = carbon_cycle_3box_revelle_step(ca, cs, cb, 0.0, 10.0, dt, 1).unwrap();
        states_2d.extend_from_slice(&[ca - 590.0, cs - 900.0]);
        derivs_2d.extend_from_slice(&[(na - ca) / dt, (ns - cs) / dt]);
        (ca, cs, cb) = (na, ns, nb);
    }
    let coefs = sindy_discover_ode(40, 2, &states_2d, &derivs_2d, 1, 0.02, 1e-6).unwrap();
    // Monomials [1, ΔC_a, ΔC_s]: d(ΔC_a)/dt has negative k_a ≈ -0.188 and positive Revelle back-pressure k_rev ≈ +1.00!
    let k_uptake = coefs[0][1];
    let k_revelle_back = coefs[0][2];
    let ok = (-0.30..=-0.10).contains(&k_uptake) && (0.75..=1.25).contains(&k_revelle_back);
    UseCaseResult::new(
        "P493",
        CAT36,
        "3박스 Revelle 탄소순환 펄스 완화 궤적 + SINDy(STLSQ) 결합 대기 흡수율·해양 완충 역압력 계수 동시 역식별",
        ok,
        format!("SINDy 식별 d(ΔC_a)/dt ≈ {k_uptake:.3}·ΔC_a + {k_revelle_back:.3}·ΔC_s yr⁻¹"),
    )
}

fn p494_offshore_wind_wake_interior_point_qp_dispatch() -> UseCaseResult {
    // Two turbines: upstream available 8.0 MW, waked downstream available via Jensen wake; grid cable cap P0 + P1 < 10.5 MW
    let (_, wake_pr) =
        wind_turbine_weibull_and_jensen_wake(11.0, 120.0, 0.80, 5.0 * 120.0, 0.04).unwrap();
    let avail = [8.0_f64, 8.0 * wake_pr];
    // Minimize 0.5 * ((p0 - avail0)^2 + (p1 - avail1)^2) s.t. p0 + p1 < 10.5, -p0 < 0, -p1 < 0
    let q = [1.0, 0.0, 0.0, 1.0];
    let c = [-avail[0], -avail[1]];
    let a = [1.0, 1.0, -1.0, 0.0, 0.0, -1.0];
    let b = [10.5, 0.0, 0.0];
    let p_opt = interior_point_ineq_qp(2, 3, &q, &c, &a, &b, &[2.0, 2.0]).unwrap();
    let total_mw = p_opt[0] + p_opt[1];
    let ok = total_mw <= 10.5 + 1e-4 && p_opt[0] > p_opt[1] && p_opt[1] > 1.0;
    UseCaseResult::new(
        "P494",
        CAT36,
        "해상풍력 Jensen 후류 가용출력 + 내부점 부등식 QP 결합 해저케이블 송전용량(10.5MW) 최적 급전",
        ok,
        format!("가용=[{:.2}, {:.2}]MW -> 최적급전=[{:.2}, {:.2}]MW (합계={total_mw:.2}MW≤10.5)", avail[0], avail[1], p_opt[0], p_opt[1]),
    )
}

fn p495_contrail_hazard_ibp_certified_calibrated_classifier() -> UseCaseResult {
    let (icing, t_crit, contrail) =
        aviation_icing_and_contrail_appleman(-55.0, 80.0, 240.0, 0.40).unwrap();
    let feat = [(t_crit - (-55.0)) * 0.2, 0.8 + icing]; // strongly positive contrail feature vector
    let w1 = [1.0, 0.6, 0.4, 1.1];
    let b1 = [0.1, 0.1];
    let w2 = [1.3, 1.0, -0.9, -0.7];
    let b2 = [0.2, -0.2];
    let (margin, certified) =
        ibp_certified_linf_margin(&feat, 0.10, &w1, &b1, 2, &w2, &b2, 0).unwrap();
    let logits = [-4.0, -2.5, -1.2, 1.5, 2.8, 4.5, -3.2, 3.6];
    let labels = [0u8, 0, 0, 1, 1, 1, 0, 1];
    let (t_cal, _, ece_cal) = temperature_scaling_and_ece(&logits, &labels, 4).unwrap();
    let ok = contrail && certified && margin > 0.8 && t_cal.is_finite() && ece_cal < 0.25;
    UseCaseResult::new(
        "P495",
        CAT36,
        "Appleman 비행운 물리특징 + IBP L_∞ 강건 인증 MLP + Temperature Scaling 항공 항로 위험 분류",
        ok,
        format!("비행운={contrail}, IBP 인증마진=+{margin:.2}(인증={certified}), 보정 ECE={ece_cal:.3}"),
    )
}

fn p496_typhoon_tda_loop_and_mondrian_regional_conformal() -> UseCaseResult {
    let eyewall: Vec<(f64, f64)> = (0..14)
        .map(|k| {
            let a = 2.0 * PI * k as f64 / 14.0;
            (12.0 * a.cos(), 12.0 * a.sin())
        })
        .collect();
    let (_, h1) = vietoris_rips_persistence_0d_1d(&eyewall, 25.0).unwrap();
    let eye_persistence = max_nan(h1.iter().map(|&(b, d)| d - b));
    let cal_p = [50.0; 12];
    let cal_y = [52.0, 48.5, 51.0, 49.0, 53.0, 47.5, 85.0, 20.0, 78.0, 25.0, 82.0, 22.0];
    let cal_g = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]; // 0=plain, 1=orographic eyewall landfall
    let (qs, ivs) = mondrian_group_conformal_intervals(
        &cal_p,
        &cal_y,
        &cal_g,
        &[60.0 + eye_persistence, 120.0 + eye_persistence],
        &[0, 1],
        2,
        0.20,
    )
    .unwrap();
    let ok = eye_persistence > 12.0 && qs[1] > qs[0] * 5.0 && ivs[1].1 > ivs[1].0;
    UseCaseResult::new(
        "P496",
        CAT36,
        "태풍 눈벽 Vietoris-Rips 위상 지속성(H₁) + Mondrian 지형별 컨포멀 구간 결합 호우 불확실성 예측",
        ok,
        format!("눈벽 H₁ 지속성={eye_persistence:.1}km, 평지 q₀=±{:.1}mm vs 산악 q₁=±{:.1}mm", qs[0], qs[1]),
    )
}

fn p497_kabsch_egnn_clifford_3d_cloud_invariant_pipeline() -> UseCaseResult {
    let cloud_a = [
        [0.0_f64, 0.0, 0.0],
        [1.5, 0.2, 0.0],
        [0.1, 1.8, 0.4],
        [0.8, 0.7, 1.6],
    ];
    // Rotate cloud_a via Clifford G(3,0) rotor by 0.7 rad in XY plane + translate by [4, -2, 1]
    let cloud_b: Vec<[f64; 3]> = cloud_a
        .iter()
        .map(|&p| {
            let r = clifford_ga3_rotor_rotate(p, [0.0, 0.0, 1.0], 0.7).unwrap();
            [r[0] + 4.0, r[1] - 2.0, r[2] + 1.0]
        })
        .collect();
    let (_, _, kabsch_rmsd) = kabsch_procrustes_align_3d(&cloud_a, &cloud_b).unwrap();
    let scalars = [1.0, 0.8, 1.2, 0.5];
    let (_, h_a) = egnn_equivariant_layer_3d(&cloud_a, &scalars, 0.5, 0.3).unwrap();
    let (_, h_b) = egnn_equivariant_layer_3d(&cloud_b, &scalars, 0.5, 0.3).unwrap();
    let inv_err = max_nan(h_a.iter().zip(&h_b).map(|(x, y)| (x - y).abs()));
    let ok = kabsch_rmsd < 1e-12 && inv_err < 1e-13;
    UseCaseResult::new(
        "P497",
        CAT36,
        "Clifford G(3,0) 로터 회전 + Kabsch SO(3) 정합 + EGNN E(3)-등변 신경망 3D 구름 불변성 파이프라인",
        ok,
        format!("Kabsch 정합 RMSD={kabsch_rmsd:.2e}, EGNN 스칼라 불변오차={inv_err:.2e}"),
    )
}

fn p498_reanalysis_hosvd_rvq_reed_solomon_space_codec() -> UseCaseResult {
    let (d0, d1, d2) = (4usize, 6usize, 4usize);
    let mut field = vec![0.0_f64; d0 * d1 * d2];
    for i in 0..d0 {
        for j in 0..d1 {
            for k in 0..d2 {
                field[(i * d1 + j) * d2 + k] =
                    ((i + 1) as f64 * 0.4).sin() * ((j + 1) as f64 * 0.5).cos() * (1.0 + 0.2 * k as f64);
            }
        }
    }
    let (core, _, tucker_rmse) = hosvd_tucker_3d(d0, d1, d2, &field, (2, 2, 2)).unwrap();
    // Quantize 8-element core (4 x 2D vectors) via 2-stage RVQ, then protect codes with GF(2^8) Reed-Solomon(6,4)!
    let cb1 = vec![core[0], core[1], core[2], core[3], 0.0, 0.0];
    let cb2 = vec![0.0, 0.0, core[4], core[5], core[6], core[7]];
    let (codes, _, mses) = rvq_residual_vector_quantize(4, 2, &core, &[cb1, cb2]).unwrap();
    let shards: Vec<Vec<u8>> = (0..4)
        .map(|i| vec![codes[0][i] as u8, codes[1][i] as u8, 0xA5, (i as u8) ^ 0x5A])
        .collect();
    let rs = gf256_reed_solomon_systematic_encode(&shards, 2).unwrap();
    let mut rx: Vec<Option<Vec<u8>>> = rs.into_iter().map(Some).collect();
    rx[0] = None;
    rx[2] = None;
    let rec = gf256_reed_solomon_reconstruct(&rx, 4).unwrap();
    let ok = tucker_rmse < 1e-10 && mses[1] <= mses[0] && rec == shards;
    UseCaseResult::new(
        "P498",
        CAT36,
        "3D 대기장 HOSVD 코어 압축 + 2단계 RVQ 벡터양자화 + GF(2⁸) Reed-Solomon 2샤드 소실 복구 코덱",
        ok,
        format!("HOSVD RMSE={tucker_rmse:.2e}, RVQ MSE {:.4}->{:.6}, RS(6,4) 복원일치={}", mses[0], mses[1], rec == shards),
    )
}

fn p499_sae_prm_watermarked_authenticated_ai_advisory() -> UseCaseResult {
    let acts = [
        1.2, 0.0, 0.8, 0.1, 0.0, 1.1, 0.1, 0.9, 1.1, 0.1, 0.9, 0.0, 0.1, 1.2, 0.0, 0.8,
    ];
    let (mse0, mse1, _) =
        sparse_autoencoder_topk_step(4, 4, 6, &acts, 2, 80, 0.08, 499).unwrap();
    let (best_trace, ans, prm_s) = prm_best_of_n_step_verify(
        &[vec![0.9, 0.1, 0.8], vec![0.93, 0.91, 0.95]],
        &[980, 935],
    )
    .unwrap();
    // Watermark 33-token advisory stream and authenticate with SipHash-2-4
    let secret = 0x5000_0900_1234_5678_u64;
    let mut toks = vec![3_u32];
    for s in 0..32u32 {
        let prev = *toks.last().unwrap();
        let mut pick = s;
        for c in 0..128u32 {
            if kirchenbauer_watermark_score(&[prev, c], 128, 0.25, secret).unwrap().0 == 1 {
                pick = c;
                break;
            }
        }
        toks.push(pick);
    }
    let (_, z_wm) = kirchenbauer_watermark_score(&toks, 128, 0.25, secret).unwrap();
    let payload: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
    let mac = siphash24_mac(&[secret, !secret], &payload);
    let ok = mse1 < mse0 * 0.5 && best_trace == 1 && ans == 935 && prm_s > 0.92 && z_wm > 8.0 && mac != 0;
    UseCaseResult::new(
        "P499",
        CAT36,
        "Top-K SAE 특징해석 + PRM 추론검증 + Kirchenbauer 워터마크 + SipHash-2-4 인증 신뢰형 AI 기상자문",
        ok,
        format!("SAE MSE {mse0:.3}->{mse1:.3}, PRM 중심기압={ans}hPa, 워터마크 z={z_wm:.2}, MAC=0x{mac:016x}"),
    )
}

fn p500_metml_v09_500_problem_grand_master_pipeline() -> UseCaseResult {
    // =========================================================================
    // MetML v0.9.0 500-Problem Grand Master End-to-End Verification Pipeline:
    // 1. Space Weather & Earth System Coupling: Parker Spiral + Burton Dst + TEM + Revelle Carbon + Tsunami Green
    // 2. KIM Cubed-Sphere -> Gaussian Grid + 3D MultiChannelSfno Forecast + HOSVD Tensor Compression
    // 3. Certified Safety Gate: IBP L_inf Certified Robustness Margin
    // 4. Secure Erasure-Resilient Telemetry: LZ77 + ChaCha20 + GF(2^8) Reed-Solomon(6,4) + SipHash-2-4
    // 5. Watermarked Korean UTF-8 Weather Advisory via BpeTokenizer + Kirchenbauer Green-List z-Score
    // =========================================================================
    let psi_imf = parker_spiral_garden_hose_angle_deg(1.0, 420.0).unwrap();
    let dst_seq = burton_dst_storm_integrate(&[9.5; 5], 1.0, -5.0).unwrap();
    let (_, w_tem) =
        tem_brewer_dobson_residual_velocity(0.02, -0.0001, -0.01, 0.00003, 0.035).unwrap();
    let (ca_next, cs_next, cb_next) =
        carbon_cycle_3box_revelle_step(595.0, 900.0, 2000.0, 9.0, 10.0, 0.5, 4).unwrap();
    let (shoal_amps, _) =
        tsunami_greens_law_shoaling(4000.0, 0.4, &[4000.0, 500.0, 15.0], 25_000.0).unwrap();

    // 3D Spherical AI-Weather Forecast + 3D HOSVD Compression
    let grid = LatLonGrid::gaussian(6, 12);
    let n = grid.num_cells();
    let cs = CubedSphereGrid::from_latlon(8, &grid, &rossby_haurwitz_wave(&grid, 0.0, 3));
    let x0 = [
        cs.to_latlon(&grid),
        rossby_haurwitz_wave(&grid, 0.2, 2),
        rossby_haurwitz_wave(&grid, -0.1, 2),
    ]
    .concat();
    let y1 = [
        rossby_haurwitz_wave(&grid, 0.2, 3),
        rossby_haurwitz_wave(&grid, 0.4, 2),
        rossby_haurwitz_wave(&grid, 0.1, 2),
    ]
    .concat();
    let climo = vec![0.0; 3 * n];
    let mut sfno = MultiChannelSfno::new(grid.clone(), 3, 4).unwrap();
    let m0 = sfno.train_step(&x0, &y1, &climo, 0.75, 2.0).unwrap();
    let mut m_final = m0.clone();
    for _ in 0..24 {
        m_final = sfno.train_step(&x0, &y1, &climo, 0.75, 2.0).unwrap();
    }
    let pred_3d = sfno.forward(&x0).unwrap(); // shape [3 x 6 x 12]
    let (_, _, hosvd_rmse) = hosvd_tucker_3d(3, 6, 12, &pred_3d, (3, 4, 6)).unwrap();

    // IBP Certified Hazard Gate
    let (ibp_margin, ibp_ok) = ibp_certified_linf_margin(
        &[1.2, 0.9],
        0.08,
        &[1.0, 0.5, 0.5, 1.0],
        &[0.1, 0.1],
        2,
        &[1.2, 1.0, -0.8, -0.7],
        &[0.2, -0.2],
        0,
    )
    .unwrap();

    // Korean Advisory -> BPE -> LZ77 -> ChaCha20 -> GF(2^8) RS(6,4) -> SipHash-2-4 + Watermark check
    let bulletin = "기상청-우주전파센터 통합특보 v0.9: 지자기폭풍·해일·전구SFNO 인증 완료!";
    let bpe = BpeTokenizer::train(&bulletin.repeat(3), 275);
    let bpe_ids = bpe.encode(bulletin);
    let bpe_roundtrip = bpe.decode_strict(&bpe_ids).unwrap();

    let lz = lz77_compress(bulletin.as_bytes(), 128).unwrap();
    let mut wire = Vec::new();
    for &(d, l, lit) in &lz {
        wire.extend_from_slice(&d.to_le_bytes());
        wire.extend_from_slice(&l.to_le_bytes());
        wire.push(u8::from(lit.is_some()));
        wire.push(lit.unwrap_or(0));
    }
    let orig_wire_len = wire.len();
    while wire.len() % 4 != 0 {
        wire.push(0);
    }
    let key = [0x90u8; 32];
    let nonce = [0x05u8; 12];
    let ct = chacha20_xor_stream(&key, &nonce, 1, &wire).unwrap();
    let slen = ct.len() / 4;
    let dshards: Vec<Vec<u8>> = (0..4)
        .map(|i| ct[i * slen..(i + 1) * slen].to_vec())
        .collect();
    let rs = gf256_reed_solomon_systematic_encode(&dshards, 2).unwrap();
    let mut rx: Vec<Option<Vec<u8>>> = rs.into_iter().map(Some).collect();
    rx[0] = None;
    rx[5] = None;
    let rec_ct: Vec<u8> = gf256_reed_solomon_reconstruct(&rx, 4)
        .unwrap()
        .into_iter()
        .flatten()
        .collect();
    let rec_wire = chacha20_xor_stream(&key, &nonce, 1, &rec_ct).unwrap();
    let mut rec_lz = Vec::new();
    for ch in rec_wire[..orig_wire_len].as_chunks::<6>().0 {
        rec_lz.push((
            u16::from_le_bytes([ch[0], ch[1]]),
            u16::from_le_bytes([ch[2], ch[3]]),
            (ch[4] == 1).then_some(ch[5]),
        ));
    }
    let rec_bytes = lz77_decompress(&rec_lz).unwrap();
    let mac_ok = siphash24_mac(&[0x500, 0x900], &rec_bytes)
        == siphash24_mac(&[0x500, 0x900], bulletin.as_bytes());

    let wm_secret = 0x0500_0500_2027_0900_u64;
    let mut wm_seq = vec![1_u32];
    for _ in 0..24 {
        let prev = *wm_seq.last().unwrap();
        let next = (0..128u32)
            .find(|&c| kirchenbauer_watermark_score(&[prev, c], 128, 0.25, wm_secret).unwrap().0 == 1)
            .unwrap();
        wm_seq.push(next);
    }
    let (_, wm_z) = kirchenbauer_watermark_score(&wm_seq, 128, 0.25, wm_secret).unwrap();

    let carbon_conserved =
        ((ca_next + cs_next + cb_next) - (595.0 + 900.0 + 2000.0 + 18.0)).abs() < 1e-9;
    let ok = (40.0..=52.0).contains(&psi_imf)
        && dst_seq[4] < -90.0
        && w_tem > 0.0
        && carbon_conserved
        && shoal_amps[2] > 1.5
        && m_final.mean_rmse < m0.mean_rmse * 0.35
        && hosvd_rmse < 0.08
        && ibp_ok
        && ibp_margin > 0.5
        && bpe_roundtrip == bulletin
        && rec_bytes == bulletin.as_bytes()
        && mac_ok
        && wm_z > 6.5;
    UseCaseResult::new(
        "P500",
        CAT36,
        "MetML v0.9 500문제 그랜드 마스터: 우주폭풍·성층권·탄소·해일·3D-SFNO·HOSVD·IBP인증·RS암호·워터마크 통합",
        ok,
        format!(
            "Dst={:.0}nT, SFNO RMSE {:.3}->{:.3}(HOSVD={hosvd_rmse:.3}), IBP=+{ibp_margin:.2}, RS복구=true, WM z={wm_z:.1}",
            dst_seq[4], m0.mean_rmse, m_final.mean_rmse
        ),
    )
}
