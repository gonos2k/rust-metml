//! Atmospheric Science Problems `P101`..=`P130`:
//! - Category 11 (`P101`..=`P115`): Boundary Layer, Turbulence, Severe Convection, Cloud/Ice/Radiation/Ozone, Biometeorology, Fire & Aviation Heuristics
//! - Category 12 (`P116`..=`P130`): Tropical Cyclones, Ocean-Atmosphere Climate Dynamics, Hydrometeorology & Advanced NWP Numerics

use super::UseCaseResult;
use metml_weather::{
    adaptive_cfl_timestep_heuristic, area_weighted_rmse_repro, barnes_successive_correction_2pass,
    bergeron_ice_vs_water_vapor_pa, budyko_ice_albedo_hysteresis, bulk_aerodynamic_fluxes_wm2,
    bunkers_storm_motion_and_srh, chapman_ozone_and_leighton_pss, convective_heuristic_indices,
    dvorak_ir_heuristic_intensity, ehi_and_significant_tornado_parameter,
    ellrod_cat_ti1_and_icing_potential, emanuel_mpi_ms, enso_recharge_oscillator_integrate,
    fosberg_fire_weather_index, gaspari_cohn_5th_order, gradient_richardson_number,
    heat_index_wind_chill_wbgt_c, holland_typhoon_profile, log_wind_profile_and_turbine_kw,
    lorenz63_rk4_twin_divergence, mann_kendall_and_sens_slope, marshall_palmer_lwc_and_rain_rate,
    monin_obukhov_length_m, priestley_taylor_et0_mm_day, robert_asselin_williams_filter,
    rossby_haurwitz_wave, scs_runoff_and_nse_kge, solar_insolation_and_two_stream_temp,
    stommel_amoc_equilibrium, LatLonGrid, SphericalHarmonics,
};

const CAT11: &str = "11. 경계층·악기상·항공·산불";
const CAT12: &str = "12. 태풍·해양기후·수문·고급수치예보";

pub fn run_p101_to_p130() -> Vec<UseCaseResult> {
    vec![
        p101_log_wind_and_offshore_turbine(),
        p102_gradient_richardson_kh_turbulence(),
        p103_monin_obukhov_pbl_regimes(),
        p104_bulk_sea_air_heat_fluxes(),
        p105_bunkers_supercell_and_srh(),
        p106_ehi_and_significant_tornado_parameter(),
        p107_thunderstorm_heuristic_indices(),
        p108_bergeron_findeisen_mixed_phase(),
        p109_marshall_palmer_dsd_rain_rate(),
        p110_solar_zenith_and_two_stream_greenhouse(),
        p111_chapman_ozone_and_leighton_pss(),
        p112_heat_index_wind_chill_wbgt(),
        p113_yanggan_wind_fosberg_fire_index(),
        p114_ellrod_jet_clear_air_turbulence(),
        p115_supercooled_aircraft_icing_heuristic(),
        p116_holland_typhoon_radial_profile(),
        p117_emanuel_mpi_sst_warming_sensitivity(),
        p118_dvorak_ir_satellite_typhoon_heuristic(),
        p119_lorenz63_chaos_predictability_horizon(),
        p120_enso_recharge_oscillator_cycle(),
        p121_stommel_amoc_freshwater_bistability(),
        p122_budyko_ice_albedo_hysteresis(),
        p123_mann_kendall_sens_warming_trend(),
        p124_priestley_taylor_evapotranspiration(),
        p125_scs_curve_number_and_nse_kge(),
        p126_adaptive_cfl_timestep_control(),
        p127_robert_asselin_williams_time_filter(),
        p128_gaspari_cohn_5th_order_localization(),
        p129_barnes_2pass_objective_analysis(),
        p130_spherical_biharmonic_hyperdiffusion(),
    ]
}

fn p101_log_wind_and_offshore_turbine() -> UseCaseResult {
    // Compare offshore (z0 = 0.0002 m) vs suburban (z0 = 0.5 m) at 100 m hub height for u* = 0.42 m/s
    let (u_off, kw_off) = log_wind_profile_and_turbine_kw(0.42, 0.0002, 100.0, 1.225, 60.0, 0.45);
    let (u_sub, kw_sub) = log_wind_profile_and_turbine_kw(0.42, 0.50, 100.0, 1.225, 60.0, 0.45);
    let ok = u_off > u_sub * 2.0 && kw_off > kw_sub * 8.0 && kw_off > 3000.0;
    UseCaseResult::new(
        "P101",
        CAT11,
        "중립 로그 바람 프로파일(z₀) 및 해상풍력 허브고도(100m) 발전 출력 추정",
        ok,
        format!("해상 u100={u_off:.2} m/s ({kw_off:.0} kW) vs 도심 u100={u_sub:.2} m/s ({kw_sub:.0} kW)"),
    )
}

fn p102_gradient_richardson_kh_turbulence() -> UseCaseResult {
    let (ri_turb, is_turb) =
        gradient_richardson_number((290.0, 290.4), (4.0, 0.0), (16.0, 4.0), 200.0);
    let (ri_lam, is_lam_turb) =
        gradient_richardson_number((290.0, 296.0), (4.0, 0.0), (6.0, 0.5), 200.0);
    let ok = is_turb && ri_turb < 0.25 && !is_lam_turb && ri_lam > 1.0;
    UseCaseResult::new(
        "P102",
        CAT11,
        "경도 리차드슨 수(Ri_g < 0.25) Kelvin-Helmholtz 전단 난류 발생 임계 진단",
        ok,
        format!("강한 시어 Ri_g={ri_turb:.3} (난류={is_turb}) vs 역전층 Ri_g={ri_lam:.2} (난류={is_lam_turb})"),
    )
}

fn p103_monin_obukhov_pbl_regimes() -> UseCaseResult {
    let (l_day, reg_day) = monin_obukhov_length_m(0.35, 300.0, 0.20);
    let (l_night, reg_night) = monin_obukhov_length_m(0.25, 290.0, -0.04);
    let ok = l_day < 0.0
        && reg_day == "unstable_convective"
        && l_night > 0.0
        && reg_night == "stable_nocturnal";
    UseCaseResult::new(
        "P103",
        CAT11,
        "Monin-Obukhov 유사성 길이(L_MO) 기반 주간 대류/야간 안정 경계층 레짐 분류",
        ok,
        format!("주간 L_MO={l_day:.1} m ({reg_day}) | 야간 L_MO=+{l_night:.1} m ({reg_night})"),
    )
}

fn p104_bulk_sea_air_heat_fluxes() -> UseCaseResult {
    // Winter Yellow Sea cold-air outbreak: SST = 283 K, Ta = 271 K, V10 = 14 m/s
    let (h, le, bowen) =
        bulk_aerodynamic_fluxes_wm2(1.25, (1.3e-3, 1.35e-3), 14.0, (283.15, 271.15), (0.0076, 0.0018));
    let ok = h > 200.0 && le > 300.0 && bowen > 0.4 && bowen < 1.0;
    UseCaseResult::new(
        "P104",
        CAT11,
        "겨울철 서해 한기 남하(해기차 12K) 벌크 현열(H)·잠열(LE) 플럭스 및 보웬비",
        ok,
        format!("현열 H={h:.1} W/m², 잠열 LE={le:.1} W/m², Bowen 비 B={bowen:.3}"),
    )
}

fn p105_bunkers_supercell_and_srh() -> UseCaseResult {
    // Clockwise curved hodograph: surface SE wind (-5, 8) -> 1km S (2, 14) -> 3km SW (16, 14) -> 6km W (28, 12)
    let z = [0.0, 500.0, 1000.0, 2000.0, 3000.0, 6000.0];
    let u = [-5.0, -1.0, 3.0, 10.0, 16.0, 28.0];
    let v = [8.0, 12.0, 15.0, 15.0, 14.0, 12.0];
    let ((cu, cv), srh) = bunkers_storm_motion_and_srh(&z, &u, &v);
    let ok = cu > 5.0 && cv < 12.0 && srh > 180.0;
    UseCaseResult::new(
        "P105",
        CAT11,
        "Bunkers 슈퍼셀 우편향 이동벡터 휴리스틱 및 0–3 km 폭풍상대헬리시티(SRH)",
        ok,
        format!("우편향 이동 V_RM=({cu:.1}, {cv:.1}) m/s, 0-3km SRH={srh:.1} m²/s² (>150 회전상승류)"),
    )
}

fn p106_ehi_and_significant_tornado_parameter() -> UseCaseResult {
    let (ehi_sev, stp_sev) =
        ehi_and_significant_tornado_parameter(2800.0, 260.0, 26.0, 750.0, -25.0);
    let (ehi_weak, stp_weak) =
        ehi_and_significant_tornado_parameter(400.0, 40.0, 9.0, 2200.0, -180.0);
    let ok = ehi_sev > 4.0 && stp_sev > 3.5 && stp_weak == 0.0 && ehi_weak < 0.2;
    UseCaseResult::new(
        "P106",
        CAT11,
        "에너지-헬리시티 지수(EHI) 및 유의토네이도 파라미터(STP) 악기상 판별 휴리스틱",
        ok,
        format!("강한 슈퍼셀 EHI={ehi_sev:.2}, STP={stp_sev:.2} vs 억제 환경 STP={stp_weak:.2}"),
    )
}

fn p107_thunderstorm_heuristic_indices() -> UseCaseResult {
    let (ki_wet, tt_wet, si_wet) = convective_heuristic_indices(20.0, 18.0, 9.0, 7.0, -10.0);
    let (ki_dry, tt_dry, si_dry) = convective_heuristic_indices(12.0, -4.0, 2.0, -18.0, -10.0);
    let ok = ki_wet > 35.0 && tt_wet > 50.0 && si_wet < 0.0 && ki_dry < 5.0 && si_dry > 5.0 && tt_wet > tt_dry;
    UseCaseResult::new(
        "P107",
        CAT11,
        "뇌우 휴리스틱 지수 3종(K-Index, Total Totals, Showalter) 집중호우 잠재력 분류",
        ok,
        format!("호우 기단 KI={ki_wet:.1}, TT={tt_wet:.1}, SI={si_wet:.1} vs 건조 기단 KI={ki_dry:.1}, SI=+{si_dry:.1}"),
    )
}

fn p108_bergeron_findeisen_mixed_phase() -> UseCaseResult {
    // Maximal Bergeron vapor diff occurs around -12 C ~ -15 C (258-261 K)
    let (e_sw, e_si, sup_12) = bergeron_ice_vs_water_vapor_pa(261.15);
    let (_, _, sup_01) = bergeron_ice_vs_water_vapor_pa(272.15);
    let ok = e_sw > e_si && sup_12 > 12.0 && sup_12 > sup_01 * 5.0;
    UseCaseResult::new(
        "P108",
        CAT11,
        "혼합상 구름(-12°C) 과냉각수-빙정 포화수증기압 차(Bergeron-Findeisen) 성장 검증",
        ok,
        format!("-12°C e_sw={e_sw:.1} Pa > e_si={e_si:.1} Pa (빙정 과포화도 +{sup_12:.1}%)"),
    )
}

fn p109_marshall_palmer_dsd_rain_rate() -> UseCaseResult {
    // Heavy rain (Lambda = 2.0 mm^-1) vs light rain (Lambda = 3.8 mm^-1) at N0 = 8000 m^-3 mm^-1
    let (lwc_heavy, r_heavy) = marshall_palmer_lwc_and_rain_rate(8000.0, 2.0);
    let (lwc_light, r_light) = marshall_palmer_lwc_and_rain_rate(8000.0, 3.8);
    let ok = lwc_heavy > lwc_light * 10.0 && r_heavy > 20.0 && r_light < 3.0;
    UseCaseResult::new(
        "P109",
        CAT11,
        "Marshall-Palmer 지수형 우적크기분포(DSD) 적분 액체수함량(LWC) 및 강우강도",
        ok,
        format!("호우(Λ=2.0): LWC={lwc_heavy:.2} g/m³, R={r_heavy:.1} mm/hr | 약우(Λ=3.8): R={r_light:.2} mm/hr"),
    )
}

fn p110_solar_zenith_and_two_stream_greenhouse() -> UseCaseResult {
    // Seoul (37.5N) summer solstice noon (decl +23.44, h=0) vs winter solstice noon (-23.44)
    let (mu_sum, sw_sum, t_ghg1) =
        solar_insolation_and_two_stream_temp(37.5, 23.44, 0.0, 0.30, 1.55);
    let (_mu_win, sw_win, t_ghg2) =
        solar_insolation_and_two_stream_temp(37.5, -23.44, 0.0, 0.30, 1.85);
    let ok = mu_sum > 0.90 && sw_sum > sw_win * 1.8 && t_ghg1 > 285.0 && t_ghg2 > t_ghg1;
    UseCaseResult::new(
        "P110",
        CAT11,
        "서울 하지/동지 태양 천정각 일사량 및 Schwarzschild 2-스트림 장파 광학두께 온실효과",
        ok,
        format!("하지 정오 SW={sw_sum:.0} vs 동지 {sw_win:.0} W/m² | τ_LW 1.55->1.85 지표온도 {t_ghg1:.2}->{t_ghg2:.2} K"),
    )
}

fn p111_chapman_ozone_and_leighton_pss() -> UseCaseResult {
    let (strat_o3, trop_o3_day) =
        chapman_ozone_and_leighton_pss((1.0e-10, 8.0e-46, 8.0e23), (0.008, 0.0004, 4.0, 12.0));
    let (_, trop_o3_no_titration) =
        chapman_ozone_and_leighton_pss((1.0e-10, 8.0e-46, 8.0e23), (0.008, 0.0004, 24.0, 12.0));
    let ok = strat_o3 > 1e18 && trop_o3_day > 50.0 && trop_o3_no_titration < trop_o3_day * 0.25;
    UseCaseResult::new(
        "P111",
        CAT11,
        "성층권 Chapman 오존 광화학 평형 및 도심 NO 적정(Titration) Leighton 광정상상태",
        ok,
        format!("성층권 [O₃]={strat_o3:.2e} m⁻³ | 대류권 주간 O₃={trop_o3_day:.1} ppb -> NO 배출시 {trop_o3_no_titration:.1} ppb"),
    )
}

fn p112_heat_index_wind_chill_wbgt() -> UseCaseResult {
    let (hi_summer, _, wbgt_summer) = heat_index_wind_chill_wbgt_c(35.0, 70.0, 1.5);
    let (_, wc_winter, _) = heat_index_wind_chill_wbgt_c(-12.0, 45.0, 10.0);
    let ok = hi_summer > 45.0 && wbgt_summer > 31.0 && wc_winter < -20.0;
    UseCaseResult::new(
        "P112",
        CAT11,
        "생명기상 열지수(Heat Index)·습구흑구온도(WBGT) 폭염 및 체감온도(Wind Chill) 한파 진단",
        ok,
        format!("35°C/70%RH -> 열지수={hi_summer:.1}°C, WBGT={wbgt_summer:.1}°C | -12°C/10m/s -> 체감 {wc_winter:.1}°C"),
    )
}

fn p113_yanggan_wind_fosberg_fire_index() -> UseCaseResult {
    // Gangwon East Coast Yanggan Foehn wind: T=27C, RH=12%, V=20 m/s
    let (emc_yanggan, ffwi_yanggan) = fosberg_fire_weather_index(27.0, 12.0, 20.0);
    let (emc_normal, ffwi_normal) = fosberg_fire_weather_index(20.0, 60.0, 4.0);
    let ok = emc_yanggan < 4.0 && ffwi_yanggan > 60.0 && ffwi_yanggan > ffwi_normal * 6.0 && emc_normal > 9.0;
    UseCaseResult::new(
        "P113",
        CAT11,
        "강원 영동 양간지풍(고온건조 강풍) 조건의 Fosberg 산불기상지수(FFWI) 휴리스틱 경보",
        ok,
        format!("양간지풍 EMC={emc_yanggan:.2}%, FFWI={ffwi_yanggan:.1} (극심) vs 평시 FFWI={ffwi_normal:.1}"),
    )
}

fn p114_ellrod_jet_clear_air_turbulence() -> UseCaseResult {
    // Upper-tropospheric jet streak frontogenesis zone: vertical shear 0.025 s^-1, deformation 6e-5 s^-1
    let (ti1_jet, _) = ellrod_cat_ti1_and_icing_potential((0.024, 0.010), (5.5e-5, 3.0e-5), (-45.0, 40.0));
    let (ti1_calm, _) = ellrod_cat_ti1_and_icing_potential((0.003, 0.001), (0.8e-5, 0.4e-5), (-45.0, 40.0));
    let ok = ti1_jet > 12.0 && ti1_calm < 1.0;
    UseCaseResult::new(
        "P114",
        CAT11,
        "상층 제트기류 연직시어·수평변형률 결합 Ellrod 청천난류(CAT TI1) 항공기상 휴리스틱",
        ok,
        format!("제트 전선대 Ellrod TI1={ti1_jet:.2} (>12 심한 CAT) vs 정온대 TI1={ti1_calm:.2}"),
    )
}

fn p115_supercooled_aircraft_icing_heuristic() -> UseCaseResult {
    let (_, ice_cloud) = ellrod_cat_ti1_and_icing_potential((0.005, 0.0), (1e-5, 0.0), (-8.0, 96.0));
    let (_, ice_cirrus) = ellrod_cat_ti1_and_icing_potential((0.005, 0.0), (1e-5, 0.0), (-38.0, 96.0));
    let ok = ice_cloud > 0.80 && ice_cirrus == 0.0;
    UseCaseResult::new(
        "P115",
        CAT11,
        "과냉각 액체운적(-8°C 고습도) 항공기 착빙 잠재력 vs 극저온 권운(-38°C) 판별 휴리스틱",
        ok,
        format!("-8°C/96%RH 과냉각 구름 착빙지수={ice_cloud:.3} vs -38°C 빙정 권운={ice_cirrus:.3}"),
    )
}

fn p116_holland_typhoon_radial_profile() -> UseCaseResult {
    let f = 7.2921e-5 * 2.0 * 28.0f64.to_radians().sin();
    let (p_eye, v_eye) = holland_typhoon_profile(3.0, 925.0, 1010.0, 32.0, 1.45, f);
    let (p_rmw, v_rmw) = holland_typhoon_profile(32.0, 925.0, 1010.0, 32.0, 1.45, f);
    let (p_far, v_far) = holland_typhoon_profile(250.0, 925.0, 1010.0, 32.0, 1.45, f);
    let ok = p_eye < 926.0 && v_eye < 10.0 && v_rmw > 55.0 && v_rmw > v_far * 2.5 && p_far > 995.0 && p_rmw > p_eye;
    UseCaseResult::new(
        "P116",
        CAT12,
        "Holland(1980) 태풍 반경별 기압·경도풍 해석 프로파일(태풍의 눈 정온·최대풍속반경 피크)",
        ok,
        format!("눈(3km) V={v_eye:.1}m/s({p_eye:.1}hPa) -> RMW(32km) Vmax={v_rmw:.1}m/s -> 외곽(250km) {v_far:.1}m/s"),
    )
}

fn p117_emanuel_mpi_sst_warming_sensitivity() -> UseCaseResult {
    // Compare SST 301.15 K (28C) vs warmed SST 303.65 K (30.5C) with T_outflow = 200 K
    let mpi_28c = emanuel_mpi_ms(301.15, 200.0, 0.95, 10_500.0);
    let mpi_305c = emanuel_mpi_ms(303.65, 200.0, 0.95, 12_800.0);
    let ok = mpi_28c > 65.0 && mpi_305c > mpi_28c + 6.0;
    UseCaseResult::new(
        "P117",
        CAT12,
        "해수면 온난화(28.0°C -> 30.5°C)에 따른 Emanuel 태풍 최대잠재강도(MPI) 열기관 증폭",
        ok,
        format!("SST 28.0°C MPI={mpi_28c:.1} m/s -> SST 30.5°C MPI={mpi_305c:.1} m/s (+{:.1} m/s)", mpi_305c - mpi_28c),
    )
}

fn p118_dvorak_ir_satellite_typhoon_heuristic() -> UseCaseResult {
    // Super typhoon: warm clear eye 288 K (+15C) surrounded by deep cold eyewall CDO 192 K (-81C)
    let (ci_super, vmax_super, p_super) = dvorak_ir_heuristic_intensity(288.0, 192.0);
    let (ci_ts, vmax_ts, p_ts) = dvorak_ir_heuristic_intensity(245.0, 222.0);
    let ok = ci_super > 6.0 && vmax_super > 55.0 && p_super < 925.0 && ci_ts < 3.0 && vmax_ts < 25.0 && p_ts > 990.0;
    UseCaseResult::new(
        "P118",
        CAT12,
        "정지위성 적외 운정 밝기온도(온난 눈 + 극저온 눈벽) Dvorak 태풍 강도 추정 휴리스틱",
        ok,
        format!("초강력 태풍 CI={ci_super:.2} (V={vmax_super:.1}m/s, {p_super:.0}hPa) vs 약한 열대폭풍 CI={ci_ts:.2} ({p_ts:.0}hPa)"),
    )
}

fn p119_lorenz63_chaos_predictability_horizon() -> UseCaseResult {
    let (final_a, d0, d_final) =
        lorenz63_rk4_twin_divergence([1.0, 1.0, 1.0], [1.0 + 1e-6, 1.0, 1.0], 0.01, 2800);
    let amp = d_final / d0;
    let ok = final_a.iter().all(|v| v.is_finite() && v.abs() < 60.0) && amp > 1.0e5;
    UseCaseResult::new(
        "P119",
        CAT12,
        "Lorenz-63 혼돈 대기대류 RK4 적분 및 10⁻⁶ 초기 섭동 리야푸노프 예측한계 증폭",
        ok,
        format!("초기 오차 {d0:.1e} -> t=28 후 {d_final:.2} ({amp:.2e}배 혼돈 증폭, 끌개 유계 유지)"),
    )
}

fn p120_enso_recharge_oscillator_cycle() -> UseCaseResult {
    // Start in warm El Niño (+1.8 K SST anomaly, +0.5 thermocline), evolve 48 months (dt=0.5 mo, 96 steps)
    let traj = enso_recharge_oscillator_integrate(1.8, 0.5, 0.5, 96);
    let min_t = traj.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let max_t = traj.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    // Must swing from El Niño (+1.8 K) into La Niña (< -0.8 K) due to thermocline discharge!
    let ok = max_t >= 1.8 && min_t < -0.8;
    UseCaseResult::new(
        "P120",
        CAT12,
        "Jin(1997) ENSO 수온약층 충전-방전(Recharge-Discharge) 진동자 엘니뇨→라니냐 천이",
        ok,
        format!("48개월 적분: 엘니뇨 피크 +{max_t:.2} K -> 수온약층 방전 후 라니냐 {min_t:.2} K 전환"),
    )
}

fn p121_stommel_amoc_freshwater_bistability() -> UseCaseResult {
    // Saddle-node bifurcation for mu_T = 3.0 occurs at F_S_crit = (1 + mu_T)^2 / 4 = 4.0:
    // F_S = 1.15 maintains thermally driven AMOC (q > 0), while F_S = 4.50 crosses tipping point into collapse (q < 0)!
    let (q_on, active_on) = stommel_amoc_equilibrium(3.0, 1.15, 0.3);
    let (q_off, active_off) = stommel_amoc_equilibrium(3.0, 4.50, 0.3);
    let ok = active_on && q_on > 1.5 && !active_off && q_off < 0.0;
    UseCaseResult::new(
        "P121",
        CAT12,
        "Stommel 2-박스 대서양 자오면 순환(AMOC) 담수 유입 임계점(F_S > 4.0) 붕괴 검증",
        ok,
        format!("현재 담수유입 q=+{q_on:.2} (열주도 순환) -> 임계 초과 융해시 q={q_off:.2} (역전/붕괴)"),
    )
}

fn p122_budyko_ice_albedo_hysteresis() -> UseCaseResult {
    let (t_warm, t_snowball) = budyko_ice_albedo_hysteresis(1.0);
    let ok = t_warm > 285.0 && t_snowball < 250.0 && (t_warm - t_snowball) > 40.0;
    UseCaseResult::new(
        "P122",
        CAT12,
        "Budyko 비선형 빙하-알베도 피드백 현재 태양상수 쌍안정성(온난 지구 vs 눈덩이 지구)",
        ok,
        format!("동일 태양복사(S₀) 이력 평형해: 온난 분지 {t_warm:.1} K vs 눈덩이 분지 {t_snowball:.1} K"),
    )
}

fn p123_mann_kendall_sens_warming_trend() -> UseCaseResult {
    // 40-year synthetic temperature anomaly series (+0.035 K/yr warming + seasonal/outlier spike)
    let mut series: Vec<f64> = (0..40)
        .map(|yr| 0.035 * (yr as f64) + 0.12 * ((yr as f64) * 1.3).sin())
        .collect();
    series[15] += 4.5; // extreme single-year outlier should not corrupt Sen's median slope!
    let (z_mk, sen_slope) = mann_kendall_and_sens_slope(&series);
    let ok = z_mk > 5.0 && (sen_slope - 0.035).abs() < 0.008;
    UseCaseResult::new(
        "P123",
        CAT12,
        "이상치 포함 40년 기온 시계열의 비모수 Mann-Kendall 추세 검정(Z) 및 강건 Sen 기울기",
        ok,
        format!("Mann-Kendall Z=+{z_mk:.2} (p<1e-6 유의), Sen 중앙기울기=+{:.3} K/decade (참값 +0.350)", sen_slope * 10.0),
    )
}

fn p124_priestley_taylor_evapotranspiration() -> UseCaseResult {
    let et_summer = priestley_taylor_et0_mm_day(18.5, 28.0, 101.0);
    let et_winter = priestley_taylor_et0_mm_day(4.5, 2.0, 102.0);
    let ok = et_summer > 6.0 && et_winter < 1.5 && et_summer > et_winter * 5.0;
    UseCaseResult::new(
        "P124",
        CAT12,
        "Priestley-Taylor 복사-열역학 기준 증발산량(ET₀) 여름철 가뭄 수분수지 산출",
        ok,
        format!("하계 고복사 ET₀={et_summer:.2} mm/day vs 동계 저복사 ET₀={et_winter:.2} mm/day"),
    )
}

fn p125_scs_curve_number_and_nse_kge() -> UseCaseResult {
    // 120 mm storm rainfall over urban impervious basin (CN=92) vs forest basin (CN=58)
    let obs_q = [5.0, 18.0, 62.0, 95.0, 54.0, 26.0, 11.0];
    let sim_q = [5.5, 19.5, 59.0, 92.0, 56.0, 25.0, 11.5];
    let (q_urban, nse, kge) = scs_runoff_and_nse_kge(120.0, 92.0, &sim_q, &obs_q);
    let (q_forest, _, _) = scs_runoff_and_nse_kge(120.0, 58.0, &sim_q, &obs_q);
    let ok = q_urban > 95.0 && q_forest < 45.0 && nse > 0.98 && kge > 0.95;
    UseCaseResult::new(
        "P125",
        CAT12,
        "SCS 유출곡선지수(도시 CN=92 vs 산림 CN=58) 직접유출고 및 수문 검증(NSE·KGE)",
        ok,
        format!("120mm 호우 유출: 도시={q_urban:.1}mm vs 산림={q_forest:.1}mm | 수문곡선 NSE={nse:.4}, KGE={kge:.4}"),
    )
}

fn p126_adaptive_cfl_timestep_control() -> UseCaseResult {
    // 3 km cloud-resolving grid: calm wind 15 m/s vs jet/typhoon core 85 m/s under target CFL = 0.75
    let (dt_calm, cfl_calm) = adaptive_cfl_timestep_heuristic(3000.0, 15.0, 0.75, (5.0, 120.0));
    let (dt_jet, cfl_jet) = adaptive_cfl_timestep_heuristic(3000.0, 85.0, 0.75, (5.0, 120.0));
    let ok = dt_jet < dt_calm * 0.3 && cfl_calm <= 0.75 + 1e-9 && cfl_jet <= 0.75 + 1e-9;
    UseCaseResult::new(
        "P126",
        CAT12,
        "수치예보 CFL 안정성 조건 기반 최대풍속 적응형 시간격자(Δt) 자동 축소 휴리스틱",
        ok,
        format!("약풍(15m/s) Δt={dt_calm:.1}s -> 강풍(85m/s) Δt={dt_jet:.1}s 자동 축소 (CFL={cfl_jet:.2}≤0.75)"),
    )
}

fn p127_robert_asselin_williams_time_filter() -> UseCaseResult {
    // Pure (-1)^n computational sawtooth mode (+1, -1, +1) is damped by RAW filter while constant physical mode is preserved
    let (c_saw, n_saw) = robert_asselin_williams_filter(1.0, -1.0, 1.0, 0.2, 0.53);
    let (c_phys, n_phys) = robert_asselin_williams_filter(5.0, 5.0, 5.0, 0.2, 0.53);
    let ok = c_saw.abs() < 1.0 && n_saw.abs() < 1.0 && (c_phys - 5.0).abs() < 1e-12 && (n_phys - 5.0).abs() < 1e-12;
    UseCaseResult::new(
        "P127",
        CAT12,
        "Robert-Asselin-Williams(RAW, α=0.53) 시간필터의 Leapfrog 톱니 계산모드 선택 감쇠",
        ok,
        format!("(-1)ⁿ 계산모드 진폭 1.000 -> ({:.3}, {:.3}) 감쇠 | 물리 정상모드 5.000 무손실 보존", c_saw.abs(), n_saw.abs()),
    )
}

fn p128_gaspari_cohn_5th_order_localization() -> UseCaseResult {
    let w0 = gaspari_cohn_5th_order(0.0, 600.0);
    let w_half = gaspari_cohn_5th_order(600.0, 600.0);
    let w_cut = gaspari_cohn_5th_order(1200.0, 600.0);
    let w_far = gaspari_cohn_5th_order(1800.0, 600.0);
    let ok = (w0 - 1.0).abs() < 1e-12 && w_half > 0.15 && w_half < 0.25 && w_cut == 0.0 && w_far == 0.0;
    UseCaseResult::new(
        "P128",
        CAT12,
        "Gaspari-Cohn 5차 유리함수 공분산 국소화(Localization) 2c 컴팩트 서포트 검증",
        ok,
        format!("r=0 -> {w0:.2}, r=c(600km) -> {w_half:.4}, r≥2c(1200km) -> {w_cut:.1} (원거리 의사상관 완전 차단)"),
    )
}

fn p129_barnes_2pass_objective_analysis() -> UseCaseResult {
    // True localized mesoscale cold pool centered at (0, 0) with peak +8.0 K anomaly
    let stns = [
        (0.0, 0.0, 8.0),
        (1.0, 0.0, 2.0),
        (-1.0, 0.0, 2.0),
        (0.0, 1.0, 2.0),
        (0.0, -1.0, 2.0),
    ];
    let (p1, p2) = barnes_successive_correction_2pass(&stns, (0.05, 0.0), 1.2, 0.20);
    let ok = (8.0 - p2).abs() < (8.0 - p1).abs() * 0.4 && p2 > 6.8;
    UseCaseResult::new(
        "P129",
        CAT12,
        "Barnes 2-패스 연속보정(γ=0.2) 객관분석 휴리스틱의 중규모 국지 극값 복원 향상",
        ok,
        format!("국지 극값(참값 8.0K): 1패스 과평활={p1:.2} K -> 2패스 세밀보정={p2:.2} K"),
    )
}

fn p130_spherical_biharmonic_hyperdiffusion() -> UseCaseResult {
    // Apply spectral hyperdiffusion exp(-nu * (l(l+1))^2) to damp pure grid-scale l=9 noise while preserving l=3 synoptic wave
    let grid = LatLonGrid::gaussian(16, 32);
    let sht = SphericalHarmonics::new(grid.clone(), 10);
    let clean = rossby_haurwitz_wave(&grid, 0.0, 3);
    let mut noise_spec = metml_weather::SpectralField::zeros(10);
    for m in 0..=9 {
        let idx = metml_weather::SpectralField::mode_idx(9, m);
        noise_spec.cos_coeff[idx] = 0.22;
    }
    let grid_noise = sht.inverse(&noise_spec);
    let noisy: Vec<f64> = clean.iter().zip(grid_noise.iter()).map(|(c, n)| c + n).collect();

    let mut spec = sht.forward(&noisy);
    for l in 0..=spec.l_max {
        let eig = (l * (l + 1)) as f64;
        let damp = (-0.0005 * eig * eig).exp();
        for m in 0..=l {
            let idx = metml_weather::SpectralField::mode_idx(l, m);
            spec.cos_coeff[idx] *= damp;
            spec.sin_coeff[idx] *= damp;
        }
    }
    let filtered = sht.inverse(&spec);
    let rmse_before = area_weighted_rmse_repro(&grid, &noisy, &clean).unwrap();
    let rmse_after = area_weighted_rmse_repro(&grid, &filtered, &clean).unwrap();
    let ok = rmse_after < rmse_before * 0.20;
    UseCaseResult::new(
        "P130",
        CAT12,
        "구면 스펙트럼 복조화 초점성(-ν∇⁴) 필터의 종관파(l=3) 보존 및 격자잡음(l=9) 선택 감쇠",
        ok,
        format!("종관장 대비 오차 RMSE: 초점성 적용 전 {rmse_before:.4} -> 적용 후 {rmse_after:.4}"),
    )
}
