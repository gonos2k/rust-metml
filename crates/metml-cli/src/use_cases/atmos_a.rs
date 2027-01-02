//! Atmospheric Science Use Cases `P001`..=`P025`:
//! - `P001`..=`P010`: Atmospheric Thermodynamics & Cloud Microphysics
//! - `P011`..=`P020`: Atmospheric Dynamics & Synoptic Meteorology
//! - `P021`..=`P025`: Global NWP Grids, Orthonormal SHT & KIM Cubed-Sphere

use super::UseCaseResult;
use metml_autograd::Dual;
use metml_core::repro_sum_f64;
use core::f64::consts::PI;
use metml_weather::{
    anomaly_correlation_acc_repro, area_weighted_rmse_repro, brunt_vaisala_freq_sq,
    compute_cape_cin_repro, coriolis_and_beta, dewpoint_from_vapor_pressure_k,
    eady_baroclinic_growth_and_deformation_radius, ekman_spiral_and_pumping,
    equivalent_potential_temperature_k, ertel_potential_vorticity_pvu, geostrophic_wind,
    gradient_wind_speed, hypsometric_thickness_m, kessler_warm_rain_tendency,
    kinematic_omega_from_divergence, lifting_condensation_level, moist_adiabatic_lapse_rate,
    potential_temperature_k, rossby_haurwitz_wave, rossby_phase_speed_and_stationary_k,
    saturation_mixing_ratio, saturation_vapor_pressure_pa, spherical_relative_vorticity,
    thermal_wind_shear, virtual_temperature_k, wet_bulb_temperature_k, CubedSphereGrid,
    LatLonGrid, SpectralField, SphericalHarmonics, DRY_ADIABATIC_LAPSE_RATE, EARTH_RADIUS_M,
    RD_DRY_AIR,
};

pub fn run_p001_to_p025() -> Vec<UseCaseResult> {
    vec![
        p001_bolton_vapor_pressure_and_dewpoint(),
        p002_potential_temp_and_brunt_vaisala(),
        p003_virtual_temperature_moist_buoyancy(),
        p004_foehn_mountain_warming_theta_e(),
        p005_lcl_and_moist_adiabatic_lapse_rate(),
        p006_cape_and_cin_severe_storm_sounding(),
        p007_hypsometric_snow_rain_thickness_line(),
        p008_clausius_clapeyron_dual_sensitivity(),
        p009_kessler_warm_rain_microphysics_budget(),
        p010_wet_bulb_heatwave_threshold(),
        p011_coriolis_beta_and_inertial_period(),
        p012_spherical_geostrophic_wind_balance(),
        p013_thermal_wind_upper_level_jet_streak(),
        p014_gradient_wind_typhoon_vs_anticyclone(),
        p015_spherical_relative_and_absolute_vorticity(),
        p016_kinematic_omega_vertical_motion(),
        p017_ertel_pv_tropopause_fold_detection(),
        p018_rossby_wave_dispersion_and_stationary_number(),
        p019_eady_baroclinic_cyclogenesis_timescale(),
        p020_ekman_spiral_and_pumping_upwelling(),
        p021_gauss_legendre_sphere_quadrature_exactness(),
        p022_sht_parseval_spectral_energy_conservation(),
        p023_poisson_streamfunction_inversion_on_sphere(),
        p024_spectral_truncation_and_hyperdiffusion_filter(),
        p025_kim_cubed_sphere_bidirectional_remapping(),
    ]
}

fn p001_bolton_vapor_pressure_and_dewpoint() -> UseCaseResult {
    let t_k = 303.15; // 30 C summer air mass
    let rh = 0.70;
    let es = saturation_vapor_pressure_pa(t_k);
    let e = rh * es;
    let td_k = dewpoint_from_vapor_pressure_k(e).unwrap();
    let e_back = saturation_vapor_pressure_pa(td_k);
    let err = (e_back - e).abs();
    UseCaseResult::new(
        "P001",
        "1. 대기열역학·구름물리",
        "Bolton 포화수증기압 및 이슬점 온도 정밀 역산",
        es > 4200.0 && td_k < t_k && err < 1e-9,
        format!("es(30C)={es:.1} Pa, Td={:.2} C, roundtrip_err={err:.2e} Pa", td_k - 273.15),
    )
}

fn p002_potential_temp_and_brunt_vaisala() -> UseCaseResult {
    let th_1000 = potential_temperature_k(288.15, 100_000.0);
    let th_850 = potential_temperature_k(281.15, 85_000.0);
    let n2 = brunt_vaisala_freq_sq(th_1000, th_850, 1450.0).unwrap();
    let period_min = (2.0 * PI / n2.sqrt()) / 60.0;
    UseCaseResult::new(
        "P002",
        "1. 대기열역학·구름물리",
        "온위(θ) 연직 경도와 Brunt-Väisälä 정적안정도(N²) 진단",
        n2 > 1e-5 && period_min > 5.0 && period_min < 20.0,
        format!("θ0={th_1000:.2} K, θ850={th_850:.2} K, N²={n2:.2e} s⁻², T_BV={period_min:.2} min"),
    )
}

fn p003_virtual_temperature_moist_buoyancy() -> UseCaseResult {
    let t_k = 300.0;
    let r = saturation_mixing_ratio(t_k, 100_000.0).unwrap() * 0.85;
    let tv = virtual_temperature_k(t_k, r);
    let rho_dry = 100_000.0 / (RD_DRY_AIR * t_k);
    let rho_moist = 100_000.0 / (RD_DRY_AIR * tv);
    UseCaseResult::new(
        "P003",
        "1. 대기열역학·구름물리",
        "습윤 공기 가온도(Tv) 및 건조 공기 대비 부력 밀도 감소",
        tv > t_k + 3.0 && rho_moist < rho_dry,
        format!("r={:.4} kg/kg, Tv-T=+{:.2} K, Δρ={:.4} kg/m³", r, tv - t_k, rho_moist - rho_dry),
    )
}

fn p004_foehn_mountain_warming_theta_e() -> UseCaseResult {
    // East Sea moist air (18 C, Td=15 C, 1000 hPa) crosses Taebaek mountains (800 hPa crest), rains out, descends dry-adiabatically to 1000 hPa
    let t_up0 = 291.15;
    let td_up0 = 288.15;
    let theta_e = equivalent_potential_temperature_k(t_up0, td_up0, 100_000.0).unwrap();
    let (t_lcl, _, z_lcl) = lifting_condensation_level(t_up0, td_up0, 100_000.0).unwrap();
    let z_crest = 2000.0;
    let gm = moist_adiabatic_lapse_rate(t_lcl, 88_000.0).unwrap();
    let t_crest = t_lcl - gm * (z_crest - z_lcl);
    let t_lee = t_crest + DRY_ADIABATIC_LAPSE_RATE * z_crest;
    let warming = t_lee - t_up0;
    UseCaseResult::new(
        "P004",
        "1. 대기열역학·구름물리",
        "태백산맥 높새바람(Foehn) 상당온위(θe) 및 풍하측 단열 승온",
        theta_e > 315.0 && warming > 4.0 && warming < 12.0,
        format!("θe={theta_e:.1} K, z_LCL={z_lcl:.0} m, 풍하측 승온=+{warming:.2} K ({:.1} C)", t_lee - 273.15),
    )
}

fn p005_lcl_and_moist_adiabatic_lapse_rate() -> UseCaseResult {
    let (t_lcl, p_lcl, z_lcl) = lifting_condensation_level(301.15, 293.15, 100_000.0).unwrap();
    let gm_warm = moist_adiabatic_lapse_rate(298.15, 95_000.0).unwrap() * 1e3;
    let gm_cold = moist_adiabatic_lapse_rate(240.15, 40_000.0).unwrap() * 1e3;
    let gd = DRY_ADIABATIC_LAPSE_RATE * 1e3;
    UseCaseResult::new(
        "P005",
        "1. 대기열역학·구름물리",
        "상승응결고도(LCL) 및 온도에 따른 습윤단열감률(Γm < Γd) 변화",
        z_lcl > 800.0 && z_lcl < 1200.0 && gm_warm < gm_cold && gm_cold < gd,
        format!("z_LCL={z_lcl:.0} m ({:.0} hPa, T={t_lcl:.1} K), Γm(25C)={gm_warm:.2} vs Γd={gd:.2} K/km", p_lcl / 100.0),
    )
}

fn p006_cape_and_cin_severe_storm_sounding() -> UseCaseResult {
    let z = [0.0, 500.0, 1000.0, 1500.0, 3000.0, 5000.0, 7000.0, 9000.0, 11_000.0, 13_000.0];
    let p = [
        100_000.0, 94_500.0, 89_500.0, 84_500.0, 70_000.0, 54_000.0, 41_000.0, 30_000.0, 22_000.0,
        16_000.0,
    ];
    // Capping inversion at 1 km (creates CIN), steep mid-level lapse rate (creates strong CAPE), stable tropopause at 13 km
    let t_env = [302.0, 298.5, 296.8, 292.5, 281.0, 266.0, 250.0, 233.0, 218.0, 216.0];
    let r_env = [0.017, 0.014, 0.011, 0.009, 0.005, 0.002, 0.0008, 0.0002, 0.00005, 0.00001];
    let (cape, cin) = compute_cape_cin_repro(&z, &p, &t_env, &r_env, 303.0, 296.5).unwrap();
    let w_max = (2.0 * cape).sqrt();
    UseCaseResult::new(
        "P006",
        "1. 대기열역학·구름물리",
        "집중호우 레윈존데 20m RK2 CAPE / 역전층 CIN(<0) 적분 및 최대 상승기류 추정",
        cape > 1500.0 && cin < -15.0 && w_max > 55.0,
        format!("CAPE={cape:.1} J/kg, 역전층 CIN={cin:.1} J/kg, 이론 최대상승속도 w_max={w_max:.1} m/s"),
    )
}

fn p007_hypsometric_snow_rain_thickness_line() -> UseCaseResult {
    // Critical 1000-500 hPa thickness ~5400 gpm (~265.7 K mean layer Tv) distinguishes rain vs snow
    let dz_cold = hypsometric_thickness_m(100_000.0, 50_000.0, 261.0).unwrap();
    let dz_warm = hypsometric_thickness_m(100_000.0, 50_000.0, 272.0).unwrap();
    UseCaseResult::new(
        "P007",
        "1. 대기열역학·구름물리",
        "1000–500 hPa 층후 방정식(5400 gpm 기준선) 강설/강우 상판별",
        dz_cold < 5400.0 && dz_warm > 5400.0,
        format!("한기단 ΔZ={dz_cold:.1} m (설상) < 5400 m < 난기단 ΔZ={dz_warm:.1} m (우상)"),
    )
}

fn p008_clausius_clapeyron_dual_sensitivity() -> UseCaseResult {
    // Forward-mode Dual JVP exact d(ln e_s)/dT at T = 288.15 K (15 C) -> ~6.8 % / K
    let t = Dual::variable(288.15, 1.0);
    let tc = t - Dual::constant(273.15);
    let es = Dual::constant(611.2)
        * ((Dual::constant(17.67) * tc) / (tc + Dual::constant(243.5))).exp();
    let pct_per_k = (es.dot / es.val) * 100.0;
    UseCaseResult::new(
        "P008",
        "1. 대기열역학·구름물리",
        "Clausius-Clapeyron 온난화 수증기 민감도(~7%/K) 이원수(Dual) 자동미분",
        (6.4..=7.3).contains(&pct_per_k),
        format!("es(15C)={:.1} Pa, exact JVP (1/es)(des/dT)={pct_per_k:.2}% / K", es.val),
    )
}

fn p009_kessler_warm_rain_microphysics_budget() -> UseCaseResult {
    let mut qc = 2.5e-3; // 2.5 g/kg super-threshold cloud liquid water
    let mut qr = 0.1e-3;
    let total0 = qc + qr;
    let dt = 10.0;
    for _ in 0..30 {
        let (dqc, dqr) = kessler_warm_rain_tendency(qc, qr, 1.0e-3, 1.0e-3, 2.2);
        qc = (qc + dt * dqc).max(0.0);
        qr = (qr + dt * dqr).max(0.0);
    }
    let mass_err = ((qc + qr) - total0).abs();
    UseCaseResult::new(
        "P009",
        "1. 대기열역학·구름물리",
        "Kessler 온난우 자동변환·포집 적분 및 총수물질(qc+qr) 질량 보존",
        qr > qc && mass_err < 1e-15,
        format!("300s 후 qc={:.3} g/kg -> qr={:.3} g/kg, 수물질 오차={mass_err:.2e}", qc * 1e3, qr * 1e3),
    )
}

fn p010_wet_bulb_heatwave_threshold() -> UseCaseResult {
    let t_k = 311.15; // 38 C extreme heatwave
    let td_k = 301.15; // 28 C humid monsoon air
    let tw_k = wet_bulb_temperature_k(t_k, td_k, 100_000.0).unwrap();
    let tw_c = tw_k - 273.15;
    UseCaseResult::new(
        "P010",
        "1. 대기열역학·구름물리",
        "폭염 습구온도(Tw) Newton-Raphson 역산 및 인체 열스트레스 진단",
        tw_k > td_k && tw_k < t_k && tw_c > 30.0,
        format!("T=38.0 C, Td=28.0 C -> 습구온도 Tw={tw_c:.2} C (고위험 열스트레스)"),
    )
}

fn p011_coriolis_beta_and_inertial_period() -> UseCaseResult {
    let seoul_lat = 37.5665_f64.to_radians();
    let (f, beta) = coriolis_and_beta(seoul_lat);
    let inertial_hours = (2.0 * PI / f) / 3600.0;
    UseCaseResult::new(
        "P011",
        "2. 대기역학·종관기상학",
        "서울 위도(37.6°N) 코리올리(f), 로스비 β 파라미터 및 관성진동 주기",
        (8.5e-5..=9.2e-5).contains(&f) && (19.0..=20.5).contains(&inertial_hours),
        format!("f={f:.3e} s⁻¹, β={beta:.3e} m⁻¹s⁻¹, 관성주기={inertial_hours:.2} hr"),
    )
}

fn p012_spherical_geostrophic_wind_balance() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(16, 32);
    // Zonal geopotential decreasing poleward: Phi(lat) = Phi0 - A * sin^2(lat) (A = 7500 m^2/s^2 ~ 765 gpm)
    let amp = 7_500.0;
    let phi: Vec<f64> = grid
        .lat_rad
        .iter()
        .flat_map(|&lat| vec![54_000.0 - amp * lat.sin().powi(2); grid.n_lon])
        .collect();
    let (ug, vg) = geostrophic_wind(&grid, &phi, 2e-5).unwrap();
    let nh_row = (0..grid.n_lat)
        .find(|&i| (0.5..0.9).contains(&grid.lat_rad[i]))
        .unwrap();
    let u_mid = ug[nh_row * grid.n_lon];
    let v_mid = vg[nh_row * grid.n_lon].abs();
    UseCaseResult::new(
        "P012",
        "2. 대기역학·종관기상학",
        "구면 등압면 지위고도 경도와 중위도 편서풍 지균풍(ug, vg) 평형",
        u_mid > 11.5 && v_mid < 1e-9,
        format!("lat={:.1}°N 지균 편서풍 ug={u_mid:.2} m/s, 남북성분 |vg|={v_mid:.2e} m/s", grid.lat_rad[nh_row].to_degrees()),
    )
}

fn p013_thermal_wind_upper_level_jet_streak() -> UseCaseResult {
    // Poleward cooling dT/dy = -12 K / 1000 km (-1.2e-5 K/m) from 850 hPa to 250 hPa at 38 N
    let (du, dv) =
        thermal_wind_shear(38.0_f64.to_radians(), 0.0, -1.2e-5, 85_000.0, 25_000.0).unwrap();
    UseCaseResult::new(
        "P013",
        "2. 대기역학·종관기상학",
        "온도풍 방정식 남북 온도경도(-12 K/1000km)와 상층 제트기류 연직 시어",
        du > 40.0 && dv.abs() < 1e-12,
        format!("850->250 hPa 온도풍 시어 Δug=+{du:.2} m/s, Δvg={dv:.1} m/s"),
    )
}

fn p014_gradient_wind_typhoon_vs_anticyclone() -> UseCaseResult {
    let f = 1.0e-4; // ~43 N
    let vg = 12.0;
    let r = 800_000.0; // 800 km synoptic curvature (> 4*Vg/f = 480 km anticyclonic limit)
    let v_cyc = gradient_wind_speed(f, vg, r).unwrap(); // Cyclonic: sub-geostrophic
    let v_anti = gradient_wind_speed(f, vg, -r).unwrap(); // Anticyclonic: super-geostrophic
    let tight_anti_forbidden = gradient_wind_speed(f, vg, -300_000.0).is_err();
    UseCaseResult::new(
        "P014",
        "2. 대기역학·종관기상학",
        "경도풍 평형: 저기압성(아지균) vs 고기압성(초지균) 풍속 비대칭 및 관성한계 검증",
        v_cyc < vg && vg < v_anti && tight_anti_forbidden,
        format!("V_cyc={v_cyc:.2} < V_geo={vg:.2} < V_anti={v_anti:.2} m/s, 고기압 한계차단={tight_anti_forbidden}"),
    )
}

fn p015_spherical_relative_and_absolute_vorticity() -> UseCaseResult {
    // Solid-body super-rotation u(phi) = u0 * cos(phi), v = 0 has exact relative vorticity zeta = (2 * u0 / R) * sin(phi)!
    let grid = LatLonGrid::gaussian(20, 40);
    let u0 = 20.0;
    let mut u = Vec::with_capacity(grid.num_cells());
    for &lat in &grid.lat_rad {
        for _ in 0..grid.n_lon {
            u.push(u0 * lat.cos());
        }
    }
    let v = vec![0.0; grid.num_cells()];
    let zeta = spherical_relative_vorticity(&grid, &u, &v).unwrap();
    let mid = grid.n_lat / 4; // interior latitude away from pole boundary difference
    let exact = (2.0 * u0 / EARTH_RADIUS_M) * grid.lat_rad[mid].sin();
    let rel_err = ((zeta[mid * grid.n_lon] - exact) / exact).abs();
    UseCaseResult::new(
        "P015",
        "2. 대기역학·종관기상학",
        "강체 초회전류 구면 상대와도(ζ) 수치 스텐실 vs 해석해 검증",
        rel_err < 0.03,
        format!("ζ_num={:.3e} vs ζ_exact={exact:.3e} s⁻¹ (상대오차 {:.2}%)", zeta[mid * grid.n_lon], rel_err * 100.0),
    )
}

fn p016_kinematic_omega_vertical_motion() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(16, 32);
    // Low-level wave convergence du/dlon != 0 generates alternating ascent (omega < 0) and subsidence (omega > 0)
    let mut u = Vec::with_capacity(grid.num_cells());
    for &lat in &grid.lat_rad {
        for &lon in &grid.lon_rad {
            u.push(8.0 * lat.cos() * (2.0 * lon).sin());
        }
    }
    let v = vec![0.0; grid.num_cells()];
    let omega = kinematic_omega_from_divergence(&grid, &u, &v, 30_000.0).unwrap();
    let min_om = omega.iter().copied().fold(f64::INFINITY, f64::min);
    let max_om = omega.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean_om = repro_sum_f64(&omega) / (omega.len() as f64);
    UseCaseResult::new(
        "P016",
        "2. 대기역학·종관기상학",
        "구면 수평발산 적분을 통한 운동학적 연직속도(ω = dp/dt) 상승·하강류 진단",
        min_om < -0.05 && max_om > 0.05 && mean_om.abs() < 1e-14,
        format!("상승극값 ω_min={min_om:.3} Pa/s, 하강극값 ω_max=+{max_om:.3} Pa/s, 전구평균={mean_om:.1e}"),
    )
}

fn p017_ertel_pv_tropopause_fold_detection() -> UseCaseResult {
    let lat = 40.0_f64.to_radians();
    // Troposphere (~0.5 PVU) vs Stratospheric intrusion (> 2.0 PVU dynamical tropopause threshold)
    let pv_tropo =
        ertel_potential_vorticity_pvu(1.0e-5, lat, 305.0, 315.0, 60_000.0, 40_000.0).unwrap();
    let pv_strato =
        ertel_potential_vorticity_pvu(8.0e-5, lat, 320.0, 385.0, 35_000.0, 20_000.0).unwrap();
    UseCaseResult::new(
        "P017",
        "2. 대기역학·종관기상학",
        "에르텔 위치와도(Ertel PV > 2 PVU) 성층권 공기 침투(대류권계면 접힘) 감지",
        pv_tropo < 1.5 && pv_strato > 2.0,
        format!("대류권 PV={pv_tropo:.2} PVU < 2.0 PVU(역학계면) < 성층권 접힘 PV={pv_strato:.2} PVU"),
    )
}

fn p018_rossby_wave_dispersion_and_stationary_number() -> UseCaseResult {
    let (_, beta) = coriolis_and_beta(45.0_f64.to_radians());
    let u_mean = 18.0;
    let k_long = 2.0 * PI / 10_000_000.0; // 10,000 km planetary wave (retrograde)
    let k_short = 2.0 * PI / 3_500_000.0; // 3,500 km synoptic wave (eastward)
    let (c_long, ks_opt) = rossby_phase_speed_and_stationary_k(u_mean, beta, k_long, 0.0);
    let (c_short, _) = rossby_phase_speed_and_stationary_k(u_mean, beta, k_short, 0.0);
    let ls_km = (2.0 * PI / ks_opt.unwrap()) * 1e-3;
    UseCaseResult::new(
        "P018",
        "2. 대기역학·종관기상학",
        "순압 로스비파 분산관계(장파 서진 vs 단파 동진) 및 정체파 파장 진단",
        c_long < 0.0 && c_short > 0.0 && (5000.0..=8000.0).contains(&ls_km),
        format!("c(10000km)={c_long:.2} m/s, c(3500km)=+{c_short:.2} m/s, 정체파장 L_s={ls_km:.0} km"),
    )
}

fn p019_eady_baroclinic_cyclogenesis_timescale() -> UseCaseResult {
    let (f, _) = coriolis_and_beta(42.0_f64.to_radians());
    let (sigma, lr_m) =
        eady_baroclinic_growth_and_deformation_radius(f, 3.5e-3, 1.1e-2, 8_500.0).unwrap();
    let e_folding_hours = (1.0 / sigma) / 3600.0;
    let lr_km = lr_m * 1e-3;
    UseCaseResult::new(
        "P019",
        "2. 대기역학·종관기상학",
        "Eady 경압 불안정 성장률 및 로스비 변형반경(온대저기압 발달 스케일)",
        (20.0..=40.0).contains(&e_folding_hours) && (700.0..=1200.0).contains(&lr_km),
        format!("e-folding 발달시간={e_folding_hours:.1} hr, 로스비 변형반경 L_R={lr_km:.0} km"),
    )
}

fn p020_ekman_spiral_and_pumping_upwelling() -> UseCaseResult {
    let f = 1.0e-4;
    let (u10, v10, w_ek) = ekman_spiral_and_pumping(12.0, f, 5.0, 20.0, 4.0e-5).unwrap();
    let cross_isobar_deg = v10.atan2(u10).to_degrees();
    UseCaseResult::new(
        "P020",
        "2. 대기역학·종관기상학",
        "행성경계층 에크만 나선 풍향 편향(~45°) 및 저기압 에크만 펌핑 상승류",
        (35.0..=45.0).contains(&cross_isobar_deg) && w_ek > 0.0,
        format!("z=20m 등압선 교차각={cross_isobar_deg:.1}°, 에크만 펌핑 w_E=+{:.3} cm/s", w_ek * 100.0),
    )
}

fn p021_gauss_legendre_sphere_quadrature_exactness() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(16, 32);
    // Integral of sin^4(lat) over unit sphere divided by 4*pi equals 1/5 = 0.2 exactly for 16-pt Gauss-Legendre!
    let cw = &grid.cell_weights;
    let n_lon = grid.n_lon;
    let sin_lat = &grid.sin_lat;
    let terms: Vec<f64> = (0..grid.n_lat)
        .flat_map(|i| {
            let s4 = sin_lat[i].powi(4);
            (0..n_lon).map(move |j| cw[i * n_lon + j] * s4)
        })
        .collect();
    let integral = repro_sum_f64(&terms);
    let err = (integral - 0.2).abs();
    UseCaseResult::new(
        "P021",
        "3. 수치예보 격자·SHT·KIM",
        "16점 Gauss-Legendre 구면 구적법 다항식 전구 적분 0-ULP 기계정밀도 검증",
        err < 1e-15,
        format!("∫ sin⁴(φ) dΩ / 4π = {integral:.16} (오차 {err:.2e})"),
    )
}

fn p022_sht_parseval_spectral_energy_conservation() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(16, 32);
    let sht = SphericalHarmonics::new(grid.clone(), 10);
    let field = rossby_haurwitz_wave(&grid, 0.35, 4);
    let spec = sht.forward(&field);
    // Grid integral int f^2 dOmega == Spectral energy sum_{l,m} (c_lm^2 + s_lm^2) by Parseval's theorem!
    let grid_e_terms: Vec<f64> = field
        .iter()
        .zip(grid.cell_weights.iter())
        .map(|(&f, &w)| (4.0 * PI * w) * f * f)
        .collect();
    let grid_energy = repro_sum_f64(&grid_e_terms);
    let spec_energy = repro_sum_f64(&spec.degree_spectrum());
    let rel_err = ((grid_energy - spec_energy) / grid_energy).abs();
    UseCaseResult::new(
        "P022",
        "3. 수치예보 격자·SHT·KIM",
        "실수 정규직교 구면조화변환(SHT) Parseval 격자-스펙트럼 에너지 등가성",
        rel_err < 1e-13,
        format!("E_grid={grid_energy:.8} vs E_spec={spec_energy:.8} (상대오차 {rel_err:.2e})"),
    )
}

fn p023_poisson_streamfunction_inversion_on_sphere() -> UseCaseResult {
    // Solve nabla^2 psi = zeta on the sphere in spectral space and verify forward Laplacian recovers zeta!
    let grid = LatLonGrid::gaussian(16, 32);
    let sht = SphericalHarmonics::new(grid.clone(), 10);
    let psi_true_raw = rossby_haurwitz_wave(&grid, 0.1, 4);
    // Remove global mean (l = 0 mode) since streamfunction is defined up to an additive constant
    let mut spec_psi = sht.forward(&psi_true_raw);
    spec_psi.cos_coeff[0] = 0.0;
    let psi_zero_mean = sht.inverse(&spec_psi);
    let spec_zeta = spec_psi.apply_spherical_laplacian();

    // Spectral Poisson inverse: divide each mode l >= 1 by -l*(l+1)/R^2
    let mut spec_inv = SpectralField::zeros(sht.l_max);
    for l in 1..=sht.l_max {
        let eig = -((l * (l + 1)) as f64) / (EARTH_RADIUS_M * EARTH_RADIUS_M);
        for m in 0..=l {
            let idx = SpectralField::mode_idx(l, m);
            spec_inv.cos_coeff[idx] = spec_zeta.cos_coeff[idx] / eig;
            spec_inv.sin_coeff[idx] = spec_zeta.sin_coeff[idx] / eig;
        }
    }
    let psi_rec = sht.inverse(&spec_inv);
    let rmse = area_weighted_rmse_repro(&grid, &psi_rec, &psi_zero_mean).unwrap();
    UseCaseResult::new(
        "P023",
        "3. 수치예보 격자·SHT·KIM",
        "구면 포아송 방정식(∇²ψ = ζ) 스펙트럼 유선함수 역산 정확도 검증",
        rmse < 1e-14,
        format!("유선함수 스펙트럼 역산 RMSE={rmse:.2e} (완전 복원)"),
    )
}

fn p024_spectral_truncation_and_hyperdiffusion_filter() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(20, 40);
    let sht = SphericalHarmonics::new(grid.clone(), 12);
    let low_wave = rossby_haurwitz_wave(&grid, 0.0, 2);
    // Pure zero-mean wavenumber-9 high-frequency grid noise (no l=0/2 zonal background shift)
    let mut high_noise = Vec::with_capacity(grid.num_cells());
    for &lat in &grid.lat_rad {
        let amp = lat.cos().powi(9);
        for &lon in &grid.lon_rad {
            high_noise.push(amp * (9.0 * lon).cos());
        }
    }
    let noisy: Vec<f64> = low_wave
        .iter()
        .zip(high_noise.iter())
        .map(|(&l, &h)| l + 0.50 * h)
        .collect();

    // Apply 4th-order spectral hyperdiffusion exp(-nu * (l(l+1))^2) targeting small-scale grid noise (l >= 8)
    let mut spec = sht.forward(&noisy);
    for l in 0..=sht.l_max {
        let damp = (-3.5e-4 * ((l * (l + 1)) as f64).powi(2)).exp();
        for m in 0..=l {
            let idx = SpectralField::mode_idx(l, m);
            spec.cos_coeff[idx] *= damp;
            spec.sin_coeff[idx] *= damp;
        }
    }
    let filtered = sht.inverse(&spec);
    let rmse_before = area_weighted_rmse_repro(&grid, &noisy, &low_wave).unwrap();
    let rmse_after = area_weighted_rmse_repro(&grid, &filtered, &low_wave).unwrap();
    UseCaseResult::new(
        "P024",
        "3. 수치예보 격자·SHT·KIM",
        "4차 스펙트럼 초확산(-ν∇⁴) 필터를 통한 격자규모 에일리어싱 잡음 억제",
        rmse_after < rmse_before * 0.25,
        format!("장파 기준 RMSE: 필터 전 {rmse_before:.4} -> 초확산 후 {rmse_after:.4}"),
    )
}

fn p025_kim_cubed_sphere_bidirectional_remapping() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(20, 40);
    let field = rossby_haurwitz_wave(&grid, 0.2, 3);
    let climo = vec![0.0; grid.num_cells()];
    let cs = CubedSphereGrid::from_latlon(24, &grid, &field);
    let back = cs.to_latlon(&grid);
    let acc = anomaly_correlation_acc_repro(&grid, &back, &field, &climo).unwrap();
    let rmse = area_weighted_rmse_repro(&grid, &back, &field).unwrap();
    UseCaseResult::new(
        "P025",
        "3. 수치예보 격자·SHT·KIM",
        "한국형수치예보모델(KIM) 호환 6면 큐브드스피어(6×24×24) 양방향 리매핑",
        acc > 0.9995 && rmse < 0.025,
        format!("6패널(3456셀) 왕복 RMSE={rmse:.4}, ACC={acc:.5}"),
    )
}
