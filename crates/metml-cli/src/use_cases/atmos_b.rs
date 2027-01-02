//! Atmospheric Science & AI-Weather Use Cases `P026`..=`P055`:
//! - `P026`..=`P030`: NWP Time-Stepping, Semi-Lagrangian & Sparse Helmholtz PDE Solvers
//! - `P031`..=`P040`: Data Assimilation (OI, 3D-Var Autograd, Kalman, EnKF, Huber QC) & WMO Verification
//! - `P041`..=`P055`: AI-Weather (1D/3D SFNO, Rectified Flow Weather, GraphCast Mesh GNN, ViT Patch,
//!   Mamba-2 AWS Nowcast, KAN Clausius-Clapeyron) & Climate/Satellite/Radar/Air-Quality/NetCDF-GRIB2

use super::UseCaseResult;
use metml_autograd::{Dual, Tape};
use metml_core::repro_sum_f64;
use metml_nn::{
    GraphMeshLayer, KanSplineLayer, PatchEmbed2D, RectifiedFlowMatcher, SelectiveSsm,
};
use metml_tensor::CooMatrix;
use core::f64::consts::PI;
use metml_weather::{
    anomaly_correlation_acc_repro, area_weighted_ensemble_crps_repro, area_weighted_rmse_repro,
    brier_and_skill_score_repro, contingency_verification, decode_grib2_message,
    decode_netcdf3_classic, encode_grib2_message, encode_netcdf3_classic, enkf_scalar_update,
    gaussian_plume_concentration, hydrostatic_balance_residual, kalman_filter_1d_cycle,
    optimal_interpolation_1d, planck_brightness_temperature_k, quality_control_huber,
    radar_dbz_to_rain_rate_mmhr, rossby_haurwitz_wave, semi_lagrangian_periodic_1d,
    zero_dim_ebm_equilibrium_temp_k, Grib2Message, Grib2Packing, LatLonGrid, MultiChannelSfno,
    NetCdfDataset, SfnoForecaster, SphericalHarmonics, EARTH_RADIUS_M, RD_DRY_AIR,
    STEFAN_BOLTZMANN,
};

pub fn run_p026_to_p055() -> Vec<UseCaseResult> {
    vec![
        p026_polar_cfl_singularity_vs_cubed_sphere(),
        p027_semi_lagrangian_large_cfl_advection(),
        p028_hydrostatic_vs_nonhydrostatic_anomaly(),
        p029_kinetic_energy_power_law_spectrum_slope(),
        p030_sparse_csr_helmholtz_semi_implicit_solver(),
        p031_wmo_area_weighted_rmse_vs_naive_polar_bias(),
        p032_wmo_acc_forecast_skill_horizon(),
        p033_ensemble_crps_and_spread_skill_calibration(),
        p034_brier_skill_score_precipitation_prob(),
        p035_heavy_rain_warning_csi_pod_far_ets(),
        p036_optimal_interpolation_radiosonde_fusion(),
        p037_variational_3dvar_tape_autograd_assimilation(),
        p038_kalman_filter_sequential_surface_temp(),
        p039_enkf_covariance_inflation_update(),
        p040_huber_and_gross_error_observation_qc(),
        p041_single_channel_sfno_z500_wave_forecast(),
        p042_physics_informed_mass_conservation_ablation(),
        p043_multichannel_3d_sfno_baroclinic_rollout(),
        p044_ai_ensemble_sfno_lead_time_crps_growth(),
        p045_zero_dim_ebm_climate_sensitivity_dual(),
        p046_two_layer_greenhouse_radiative_transfer(),
        p047_gaussian_plume_pm25_source_inversion_autograd(),
        p048_satellite_ir_brightness_temp_cloud_top(),
        p049_radar_marshall_palmer_zr_basin_rainfall(),
        p050_netcdf3_and_kma_grib2_archival_pipeline(),
        p051_rectified_flow_generative_weather_downscaling(),
        p052_graphcast_style_icosahedral_mesh_gnn_step(),
        p053_climax_aurora_2d_patch_vit_tokenization(),
        p054_mamba2_selective_ssm_aws_wind_nowcasting(),
        p055_kan_spline_symbolic_vapor_curve_discovery(),
    ]
}

fn p026_polar_cfl_singularity_vs_cubed_sphere() -> UseCaseResult {
    // Compare max permissible explicit Euler dt = dx_min / U at 1-deg Lat-Lon (up to 89 N) vs C90 Cubed-Sphere (~111 km quasi-uniform)
    let u_jet = 80.0;
    let dx_latlon_89n = EARTH_RADIUS_M * 89.0_f64.to_radians().cos() * 1.0_f64.to_radians();
    let dx_cubed_c90 = (0.5 * PI * EARTH_RADIUS_M) / 90.0;
    let dt_latlon = dx_latlon_89n / u_jet;
    let dt_cs = dx_cubed_c90 / u_jet;
    let speedup = dt_cs / dt_latlon;
    UseCaseResult::new(
        "P026",
        "3. 수치예보 격자·SHT·KIM",
        "위경도 극지방 격자 수렴 CFL 시간간격 병목 vs 큐브드스피어 시간간격 이득",
        speedup > 50.0,
        format!("89°N dt_max={dt_latlon:.1} s vs C90 큐브드스피어 dt_max={dt_cs:.0} s ({speedup:.1}x 향상)"),
    )
}

fn p027_semi_lagrangian_large_cfl_advection() -> UseCaseResult {
    // Advect smooth wave one full period at CFL = 2.5 (where explicit Euler explodes!)
    let n = 40;
    let dx = 1.0;
    let u = vec![2.5; n];
    let dt = 1.0; // CFL = u * dt / dx = 2.5 > 1
    let init: Vec<f64> = (0..n)
        .map(|i| (2.0 * PI * (i as f64) / (n as f64)).sin())
        .collect();
    let mut cur = init.clone();
    // 16 steps * 2.5 grid cells/step = 40 cells = exact 1 full revolution!
    for _ in 0..16 {
        cur = semi_lagrangian_periodic_1d(&cur, &u, dx, dt);
    }
    let max_val = cur.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    // Compute phase correlation with initial wave
    let corr: f64 = cur.iter().zip(init.iter()).map(|(a, b)| a * b).sum::<f64>()
        / (cur.iter().map(|a| a * a).sum::<f64>().sqrt()
            * init.iter().map(|b| b * b).sum::<f64>().sqrt());
    UseCaseResult::new(
        "P027",
        "3. 수치예보 격자·SHT·KIM",
        "반라그랑주(Semi-Lagrangian) 이류 해법의 초임계 CFL=2.5 무조건 안정성 검증",
        max_val <= 1.0001 && corr > 0.999,
        format!("CFL=2.5, 1주기 적분 후 max|q|={max_val:.4} (무발산), 위상상관={corr:.5}"),
    )
}

fn p028_hydrostatic_vs_nonhydrostatic_anomaly() -> UseCaseResult {
    let p: [f64; 4] = [100_000.0, 85_000.0, 70_000.0, 50_000.0];
    let tv = [275.0; 4];
    let phi_bal: Vec<f64> = p
        .iter()
        .map(|&pk| -RD_DRY_AIR * 275.0 * (pk / p[0]).ln())
        .collect();
    let res_bal = hydrostatic_balance_residual(&phi_bal, &tv, &p).unwrap();
    let mut tv_conv = tv;
    tv_conv[2] += 6.0; // +6 K non-hydrostatic convective warm core perturbation at 700 hPa
    let res_conv = hydrostatic_balance_residual(&phi_bal, &tv_conv, &p).unwrap();
    UseCaseResult::new(
        "P028",
        "3. 수치예보 격자·SHT·KIM",
        "정역학 평형 대기 vs 중규모 대류 온난핵(+6 K) 비정역학 잔차 비교",
        res_bal < 1e-18 && res_conv > 1e5,
        format!("정역학 잔차={res_bal:.2e} vs 대류 온난핵 비정역학 잔차={res_conv:.2e}"),
    )
}

fn p029_kinetic_energy_power_law_spectrum_slope() -> UseCaseResult {
    // Construct synthetic Nastrom-Gage k^-3 synoptic energy spectrum in SHT and fit log-log slope over l = 3..12
    let grid = LatLonGrid::gaussian(28, 56);
    let sht = SphericalHarmonics::new(grid, 14);
    let mut spec = metml_weather::SpectralField::zeros(14);
    for l in 2..=14 {
        let amp = (l as f64).powf(-1.5) / ((l + 1) as f64).sqrt(); // sum_{m=0}^l amp^2 ~ l^-3
        for m in 0..=l {
            spec.cos_coeff[metml_weather::SpectralField::mode_idx(l, m)] = amp;
        }
    }
    let field = sht.inverse(&spec);
    let rec_e = sht.forward(&field).degree_spectrum();
    let xs: Vec<f64> = (3usize..=12).map(|l| (l as f64).ln()).collect();
    let ys: Vec<f64> = (3usize..=12).map(|l| rec_e[l].ln()).collect();
    let xm = xs.iter().sum::<f64>() / (xs.len() as f64);
    let ym = ys.iter().sum::<f64>() / (ys.len() as f64);
    let slope = xs
        .iter()
        .zip(ys.iter())
        .map(|(x, y)| (x - xm) * (y - ym))
        .sum::<f64>()
        / xs.iter().map(|x| (x - xm).powi(2)).sum::<f64>();
    UseCaseResult::new(
        "P029",
        "3. 수치예보 격자·SHT·KIM",
        "종관규모 대기 난류 운동에너지 스펙트럼 E(l) ~ l⁻³ 멱법칙 기울기 추정",
        (-3.15..=-2.85).contains(&slope),
        format!("SHT 역변환·재분석 log-log 스펙트럼 기울기 = {slope:.3} (이론치 -3.000)"),
    )
}

fn p030_sparse_csr_helmholtz_semi_implicit_solver() -> UseCaseResult {
    // Solve 1D Semi-Implicit Helmholtz pressure equation (I - c^2 dt^2 d^2/dx^2) pi = rhs via Radix-CSR Conjugate Gradient!
    let n = 32usize;
    let alpha = 2.0f32; // c^2 dt^2 / dx^2
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for i in 0..n {
        rows.push(i as u32);
        cols.push(i as u32);
        vals.push(1.0 + 2.0 * alpha);
        if i > 0 {
            rows.push(i as u32);
            cols.push((i - 1) as u32);
            vals.push(-alpha);
        }
        if i + 1 < n {
            rows.push(i as u32);
            cols.push((i + 1) as u32);
            vals.push(-alpha);
        }
    }
    let a_csr = CooMatrix::new(n, n, rows, cols, vals).unwrap().to_csr_radix();
    let b: Vec<f32> = (0..n)
        .map(|i| ((i as f32 + 1.0) * core::f32::consts::PI / (n as f32 + 1.0)).sin())
        .collect();

    // Conjugate Gradient solver using CsrMatrix::spmv
    let mut x = vec![0.0f32; n];
    let mut r = b.clone();
    let mut p = r.clone();
    let mut rs_old: f32 = r.iter().map(|v| v * v).sum();
    for _ in 0..25 {
        let ap = a_csr.spmv(&p).unwrap();
        let p_ap: f32 = p.iter().zip(ap.iter()).map(|(u, v)| u * v).sum();
        let step = rs_old / p_ap.max(1e-12);
        for i in 0..n {
            x[i] += step * p[i];
            r[i] -= step * ap[i];
        }
        let rs_new: f32 = r.iter().map(|v| v * v).sum();
        if rs_new.sqrt() < 1e-6 {
            rs_old = rs_new;
            break;
        }
        let beta = rs_new / rs_old;
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
    }
    let res_norm = rs_old.sqrt();
    UseCaseResult::new(
        "P030",
        "3. 수치예보 격자·SHT·KIM",
        "Radix-CSR 희소행렬 켤레기울기법(CG) 기반 반암시적 헬름홀츠 기압방정식 해법",
        res_norm < 1e-5,
        format!("N={n}, nnz={}, CG 수렴 잔차 ||Ax-b||₂={res_norm:.2e}", a_csr.nnz()),
    )
}

fn p031_wmo_area_weighted_rmse_vs_naive_polar_bias() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(16, 32);
    let truth = vec![0.0; grid.num_cells()];
    // Error concentrated purely near poles (first & last latitude rings)
    let mut polar_err = vec![0.0; grid.num_cells()];
    for j in 0..grid.n_lon {
        polar_err[j] = 10.0;
        polar_err[(grid.n_lat - 1) * grid.n_lon + j] = 10.0;
    }
    let naive_rmse =
        (polar_err.iter().map(|e| e * e).sum::<f64>() / (polar_err.len() as f64)).sqrt();
    let wmo_rmse = area_weighted_rmse_repro(&grid, &polar_err, &truth).unwrap();
    UseCaseResult::new(
        "P031",
        "4. 자료동화·앙상블·기상검증",
        "WMO 0-ULP 면적가중 RMSE의 극지방 격자 과대가중 편향 제거 증명",
        wmo_rmse < naive_rmse * 0.5,
        format!("단순평균 RMSE={naive_rmse:.3} vs WMO 면적가중 RMSE={wmo_rmse:.3}"),
    )
}

fn p032_wmo_acc_forecast_skill_horizon() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(12, 24);
    let truth = rossby_haurwitz_wave(&grid, 0.0, 4);
    let climo = vec![0.5 * 0.5; grid.num_cells()];
    // Synoptic phase error growing 0.035 rad/day on wavenumber 4 -> ACC drops below 0.60 around Day 6-7
    let mut skillful_days = 0usize;
    let mut day5_acc = 0.0;
    for day in 1..=12 {
        let pred = rossby_haurwitz_wave(&grid, 0.035 * (day as f64), 4);
        let acc = anomaly_correlation_acc_repro(&grid, &pred, &truth, &climo).unwrap();
        if day == 5 {
            day5_acc = acc;
        }
        if acc >= 0.60 {
            skillful_days = day;
        }
    }
    UseCaseResult::new(
        "P032",
        "4. 자료동화·앙상블·기상검증",
        "WMO 아노말리 상관계수(ACC ≥ 0.60) 중기예보 유용성 한계일 산정",
        (5..=9).contains(&skillful_days) && day5_acc > 0.60,
        format!("Day-5 ACC={day5_acc:.3}, 유용 예보 한계(ACC≥0.60) = Day {skillful_days}"),
    )
}

fn p033_ensemble_crps_and_spread_skill_calibration() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(10, 20);
    let truth = rossby_haurwitz_wave(&grid, 0.0, 3);
    // Compare under-dispersive biased ensemble vs well-calibrated 5-member ensemble
    let under: Vec<Vec<f64>> = (0..5)
        .map(|m| truth.iter().map(|&v| v + 0.30 + 0.01 * (m as f64 - 2.0)).collect())
        .collect();
    let calib: Vec<Vec<f64>> = (0..5)
        .map(|m| truth.iter().map(|&v| v + 0.05 + 0.06 * (m as f64 - 2.0)).collect())
        .collect();
    let u_refs: Vec<&[f64]> = under.iter().map(Vec::as_slice).collect();
    let c_refs: Vec<&[f64]> = calib.iter().map(Vec::as_slice).collect();
    let rep_u = area_weighted_ensemble_crps_repro(&grid, &u_refs, &truth).unwrap();
    let rep_c = area_weighted_ensemble_crps_repro(&grid, &c_refs, &truth).unwrap();
    UseCaseResult::new(
        "P033",
        "4. 자료동화·앙상블·기상검증",
        "5멤버 앙상블 CRPS 및 과소분산 vs 보정 앙상블 Spread-Skill 진단",
        rep_c.crps < rep_u.crps && rep_c.spread_skill_ratio > rep_u.spread_skill_ratio,
        format!(
            "과소분산 CRPS={:.3}(SS={:.2}) -> 보정 후 CRPS={:.3}(SS={:.2})",
            rep_u.crps, rep_u.spread_skill_ratio, rep_c.crps, rep_c.spread_skill_ratio
        ),
    )
}

fn p034_brier_skill_score_precipitation_prob() -> UseCaseResult {
    let probs = [0.85, 0.90, 0.15, 0.10, 0.75, 0.20, 0.05, 0.80];
    let obs = [true, true, false, false, true, false, false, true];
    let (bs, bss) = brier_and_skill_score_repro(&probs, &obs).unwrap();
    UseCaseResult::new(
        "P034",
        "4. 자료동화·앙상블·기상검증",
        "강수 확률예보 Brier Score(BS) 및 기후값 대비 기술점수(BSS) 검증",
        bs < 0.05 && bss > 0.80,
        format!("BS={bs:.4}, 기후값 대비 Brier Skill Score BSS=+{bss:.3}"),
    )
}

fn p035_heavy_rain_warning_csi_pod_far_ets() -> UseCaseResult {
    let sc = contingency_verification(42, 10, 8, 140).unwrap();
    UseCaseResult::new(
        "P035",
        "4. 자료동화·앙상블·기상검증",
        "호우특보 2×2 분할표 검증(탐지율 POD, 오경보율 FAR, 임계성공지수 CSI, ETS)",
        sc.pod > 0.80 && sc.far < 0.25 && sc.csi > 0.65 && sc.ets > 0.55,
        format!("POD={:.2}, FAR={:.2}, CSI={:.3}, ETS={:.3}", sc.pod, sc.far, sc.csi, sc.ets),
    )
}

fn p036_optimal_interpolation_radiosonde_fusion() -> UseCaseResult {
    let grid_x: Vec<f64> = (0..21).map(|i| i as f64 * 50.0).collect(); // 0..1000 km
    let truth: Vec<f64> = grid_x.iter().map(|&x| 288.0 + 4.0 * (x / 300.0).sin()).collect();
    let xb: Vec<f64> = truth.iter().map(|&t| t - 2.0).collect(); // -2 K cold bias in background
    let obs_x = [150.0_f64, 450.0, 750.0];
    let obs_y: Vec<f64> = obs_x.iter().map(|&x| 288.0 + 4.0 * (x / 300.0).sin()).collect();
    let xa = optimal_interpolation_1d(&grid_x, &xb, &obs_x, &obs_y, 4.0, 0.25, 220.0).unwrap();
    let rmse_b = (xb.iter().zip(&truth).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / 21.0).sqrt();
    let rmse_a = (xa.iter().zip(&truth).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / 21.0).sqrt();
    UseCaseResult::new(
        "P036",
        "4. 자료동화·앙상블·기상검증",
        "가우시안 배경오차 공분산 최적내삽법(OI) 라디오존데 관측 융합",
        rmse_a < rmse_b * 0.25,
        format!("배경장 RMSE={rmse_b:.3} K -> OI 분석장 RMSE={rmse_a:.3} K"),
    )
}

fn p037_variational_3dvar_tape_autograd_assimilation() -> UseCaseResult {
    // Minimize 3D-Var cost J(x) = 0.5 ||(x - xb)/sigma_b||^2 + 0.5 ||(H x - y)/sigma_o||^2 using Reverse-Mode Tape!
    let xb = [285.0f32, 286.0, 287.0, 288.0];
    let y_obs = [288.5f32, 290.0]; // 2 sensors observing linear combinations H * x
    let h_t = [
        0.5f32, 0.0, // x0
        0.5, 0.0, // x1
        0.0, 0.5, // x2
        0.0, 0.5, // x3
    ];
    let mut x = xb.to_vec();
    let mut first_j = 0.0f32;
    let mut last_j = 0.0f32;
    for step in 0..55 {
        let mut tape = Tape::new();
        let vx = tape.leaf_vec(x.clone(), vec![1, 4]);
        let neg_xb = tape.leaf_vec(xb.iter().map(|v| -v).collect(), vec![1, 4]);
        let dx = tape.add(vx, neg_xb).unwrap();
        let dx2 = tape.mul(dx, dx).unwrap();
        let jb = tape.mean(dx2);

        let vh = tape.leaf_vec(h_t.to_vec(), vec![4, 2]);
        let hx = tape.matmul(vx, vh).unwrap();
        let neg_y = tape.leaf_vec(y_obs.iter().map(|v| -v).collect(), vec![1, 2]);
        let dy = tape.add(hx, neg_y).unwrap();
        let dy2 = tape.mul(dy, dy).unwrap();
        let dy_mean = tape.mean(dy2);
        let jo = tape.scale(dy_mean, 4.0); // R^-1 weight = 4x B^-1 -> exact analytical minimum J* = J(xb)/5 = 6.10, H0(xa) = 287.90 K!
        let j_tot = tape.add(jb, jo).unwrap();
        let j_val = tape.value(j_tot)[0];
        if step == 0 {
            first_j = j_val;
        }
        last_j = j_val;
        let grads = tape.backward(j_tot);
        for (xi, &gi) in x.iter_mut().zip(grads[vx.0].iter()) {
            *xi -= 0.15 * gi;
        }
    }
    let h0 = 0.5 * (x[0] + x[1]);
    UseCaseResult::new(
        "P037",
        "4. 자료동화·앙상블·기상검증",
        "3차원 변분 자료동화(3D-Var) 비용함수 J(x) 역모드 Tape 자동미분 최소화",
        (last_j - 6.10).abs() < 1e-2 && (h0 - 287.90).abs() < 1e-2,
        format!("3D-Var J(x): {first_j:.3} -> {last_j:.3}(해석해 6.100), H(xa)₀={h0:.2} K"),
    )
}

fn p038_kalman_filter_sequential_surface_temp() -> UseCaseResult {
    let obs = [15.8, 14.9, 15.2, 15.0, 15.1, 14.95, 15.02, 15.01];
    let trace = kalman_filter_1d_cycle(12.0, 9.0, 1.0, 0.02, 0.25, &obs);
    let (x_final, p_final) = *trace.last().unwrap();
    UseCaseResult::new(
        "P038",
        "4. 자료동화·앙상블·기상검증",
        "순차 칼만 필터(Kalman Filter) 지상기온 시계열 동화 및 오차분산 수렴",
        (x_final - 15.0).abs() < 0.2 && p_final < 0.15,
        format!("초기 12.0±3.0 C -> 8주기 동화 후 {x_final:.2} C (분산 P={p_final:.4})"),
    )
}

fn p039_enkf_covariance_inflation_update() -> UseCaseResult {
    let ens_f = [289.2, 289.8, 290.1, 290.5, 289.6, 290.3];
    let perts = [-0.2, 0.1, -0.15, 0.25, 0.05, -0.05];
    let ens_a = enkf_scalar_update(&ens_f, 292.0, &perts, 0.25, 1.08).unwrap();
    let mean_f = repro_sum_f64(&ens_f) / 6.0;
    let mean_a = repro_sum_f64(&ens_a) / 6.0;
    UseCaseResult::new(
        "P039",
        "4. 자료동화·앙상블·기상검증",
        "앙상블 칼만 필터(EnKF) 공분산 팽창(1.08x) 및 섭동 관측 업데이트",
        mean_a > mean_f + 0.8 && mean_a < 292.0,
        format!("배경 앙상블 평균 {mean_f:.2} K -> 관측(292.0 K) 동화 후 {mean_a:.2} K"),
    )
}

fn p040_huber_and_gross_error_observation_qc() -> UseCaseResult {
    let bg = [1013.0, 1012.5, 1014.0, 1011.8];
    // Obs[0]=clean, Obs[1]=moderate 2.5-sigma glitch (Huber downweighted), Obs[2]=sensor spike +45 hPa (rejected!)
    let obs = [1013.2, 1016.0, 1059.0, 1011.9];
    let qc = quality_control_huber(&obs, &bg, 1.0, 0.8, 5.0, 1.5);
    UseCaseResult::new(
        "P040",
        "4. 자료동화·앙상블·기상검증",
        "관측 품질관리(QC): Gross-Error 이상치 기각 및 변분 Huber 가중치 감쇠",
        qc[0].0 && qc[0].1 == 1.0 && qc[1].0 && qc[1].1 < 0.8 && !qc[2].0 && qc[2].1 == 0.0,
        format!("정상 w={:.2}, 중간오차 Huber w={:.2}, 센서스파이크(+45hPa) 기각={}", qc[0].1, qc[1].1, !qc[2].0),
    )
}

fn p041_single_channel_sfno_z500_wave_forecast() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(12, 24);
    let climo = vec![0.0; grid.num_cells()];
    let make_nonlinear_pair = |phase: f64| -> (Vec<f64>, Vec<f64>) {
        let x = rossby_haurwitz_wave(&grid, phase, 2);
        let x_shift = rossby_haurwitz_wave(&grid, phase + 0.22, 2);
        let x2: Vec<f64> = x.iter().map(|&v| v * v).collect();
        let mean_x2 = grid.global_mean_repro(&x2).unwrap();
        let y: Vec<f64> = x_shift
            .iter()
            .zip(x2.iter())
            .map(|(&xs, &sq)| xs + 0.40 * (sq - mean_x2))
            .collect();
        (x, y)
    };
    let train_set: Vec<(Vec<f64>, Vec<f64>)> = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
        .into_iter()
        .map(make_nonlinear_pair)
        .collect();
    let train_refs: Vec<(&[f64], &[f64])> = train_set
        .iter()
        .map(|(x, y)| (x.as_slice(), y.as_slice()))
        .collect();

    let mut sfno = SfnoForecaster::new(grid.clone(), 8);
    let m0 = sfno
        .train_batch_step(&train_refs, &climo, 0.75, 1.5)
        .unwrap();
    for _ in 0..85 {
        let _ = sfno
            .train_batch_step(&train_refs, &climo, 0.75, 1.5)
            .unwrap();
    }
    // Verify generalization on an UNSEEN held-out planetary wave phase (0.83 rad)!
    let (x_test, y_test) = make_nonlinear_pair(0.83);
    let pred_test = sfno.forward(&x_test);
    let persist_rmse = area_weighted_rmse_repro(&grid, &x_test, &y_test).unwrap();
    let heldout_rmse = area_weighted_rmse_repro(&grid, &pred_test, &y_test).unwrap();
    let heldout_acc = anomaly_correlation_acc_repro(&grid, &pred_test, &y_test, &climo).unwrap();
    UseCaseResult::new(
        "P041",
        "5. AI 기상예보·기후·환경",
        "다층 비선형 SFNO(공간 GELU MLP) 로스비파 비선형 급격화 및 미학습 위상 일반화",
        heldout_rmse < persist_rmse * 0.25 && heldout_rmse < m0.rmse * 0.3 && heldout_acc > 0.96,
        format!("미학습 위상 RMSE={heldout_rmse:.4} (지속예보 {persist_rmse:.4}), ACC={heldout_acc:.4}"),
    )
}

fn p042_physics_informed_mass_conservation_ablation() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(10, 20);
    let x0 = rossby_haurwitz_wave(&grid, 0.0, 3);
    // Target has an artificial +0.15 mass bias corruption; mass penalty lambda_mass=20 suppresses mass drift!
    let y_biased: Vec<f64> = rossby_haurwitz_wave(&grid, 0.2, 3)
        .into_iter()
        .map(|v| v + 0.15)
        .collect();
    let climo = vec![0.0; grid.num_cells()];
    let mut sfno_free = SfnoForecaster::new(grid.clone(), 6);
    let mut sfno_phys = SfnoForecaster::new(grid, 6);
    let mut drift_free = 0.0;
    let mut drift_phys = 0.0;
    for _ in 0..40 {
        drift_free = sfno_free
            .train_step(&x0, &y_biased, &climo, 0.5, 0.0)
            .unwrap()
            .loss
            .mass_drift_abs;
        drift_phys = sfno_phys
            .train_step(&x0, &y_biased, &climo, 0.5, 25.0)
            .unwrap()
            .loss
            .mass_drift_abs;
    }
    UseCaseResult::new(
        "P042",
        "5. AI 기상예보·기후·환경",
        "물리정보 질량보존 페널티(λ_mass) 적용에 따른 전구 대기 질량 드리프트 억제",
        drift_phys < drift_free * 0.15,
        format!("무제약 질량 드리프트={drift_free:.4} vs 물리제약 드리프트={drift_phys:.5}"),
    )
}

fn p043_multichannel_3d_sfno_baroclinic_rollout() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(12, 24);
    let n = grid.num_cells();
    let z0 = rossby_haurwitz_wave(&grid, 0.0, 4);
    let t0 = rossby_haurwitz_wave(&grid, 0.25, 3);
    let u0 = rossby_haurwitz_wave(&grid, -0.15, 2);
    let z1: Vec<f64> = rossby_haurwitz_wave(&grid, 0.2, 4)
        .iter()
        .zip(&t0)
        .map(|(&z, &t)| 0.85 * z + 0.15 * t)
        .collect();
    let t1 = rossby_haurwitz_wave(&grid, 0.45, 3);
    let u1 = rossby_haurwitz_wave(&grid, 0.05, 2);

    let x_in = [z0, t0, u0].concat();
    let y_out = [z1, t1, u1].concat();
    let climo = vec![0.0; 3 * n];
    let mut model = MultiChannelSfno::new(grid, 3, 7).unwrap();
    let mut last = model.train_step(&x_in, &y_out, &climo, 0.8, 2.0).unwrap();
    for _ in 0..65 {
        last = model.train_step(&x_in, &y_out, &climo, 0.8, 2.0).unwrap();
    }
    let traj = model.rollout(&x_in, 6).unwrap();
    UseCaseResult::new(
        "P043",
        "5. AI 기상예보·기후·환경",
        "3채널 경압 결합 MultiChannelSfno([Z500,T850,U850]) 학습 및 6스텝 롤아웃",
        last.mean_acc > 0.999 && traj.len() == 6 && traj[5].iter().all(|v| v.is_finite()),
        format!("3채널 평균 RMSE={:.5}, ACC={:.5}, 6-step 유한 롤아웃 완료", last.mean_rmse, last.mean_acc),
    )
}

fn p044_ai_ensemble_sfno_lead_time_crps_growth() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(10, 20);
    let mut sfno = SfnoForecaster::new(grid.clone(), 6);
    let x0 = rossby_haurwitz_wave(&grid, 0.0, 4);
    let x1 = rossby_haurwitz_wave(&grid, 0.2, 4);
    let climo = vec![0.0; grid.num_cells()];
    for _ in 0..50 {
        let _ = sfno.train_step(&x0, &x1, &climo, 0.8, 2.0).unwrap();
    }
    // Perturb initial states + accumulate stochastic physics tendency per rollout step -> chaotic CRPS growth!
    let truth_1 = rossby_haurwitz_wave(&grid, 0.2, 4);
    let truth_3 = rossby_haurwitz_wave(&grid, 0.6, 4);
    let offsets = [-0.03, -0.01, 0.01, 0.03];
    let mut ens1 = Vec::new();
    let mut ens3 = Vec::new();
    for &dp in &offsets {
        let p0 = rossby_haurwitz_wave(&grid, dp, 4);
        let f1: Vec<f64> = sfno.forward(&p0).into_iter().map(|v| v + dp * 0.5).collect();
        let f2: Vec<f64> = sfno.forward(&f1).into_iter().map(|v| v + dp * 0.8).collect();
        let f3: Vec<f64> = sfno.forward(&f2).into_iter().map(|v| v + dp * 1.1).collect();
        ens1.push(f1);
        ens3.push(f3);
    }
    let r1: Vec<&[f64]> = ens1.iter().map(Vec::as_slice).collect();
    let r3: Vec<&[f64]> = ens3.iter().map(Vec::as_slice).collect();
    let c1 = area_weighted_ensemble_crps_repro(&grid, &r1, &truth_1).unwrap().crps;
    let c3 = area_weighted_ensemble_crps_repro(&grid, &r3, &truth_3).unwrap().crps;
    UseCaseResult::new(
        "P044",
        "5. AI 기상예보·기후·환경",
        "초기장 및 확률물리 섭동 기반 4멤버 AI-SFNO 앙상블 리드타임별 CRPS 성장 추적",
        c1 < 0.03 && c3 > c1 * 1.5,
        format!("Lead+1 CRPS={c1:.5} -> Lead+3 CRPS={c3:.5}"),
    )
}

fn p045_zero_dim_ebm_climate_sensitivity_dual() -> UseCaseResult {
    let t_pre = zero_dim_ebm_equilibrium_temp_k(1361.0, 0.30, 0.612, 0.0).unwrap();
    let t_2xco2 = zero_dim_ebm_equilibrium_temp_k(1361.0, 0.30, 0.612, 3.7).unwrap(); // +3.7 W/m^2 2xCO2 forcing
    // Exact Planck sensitivity dT/dF via Dual numbers
    let f_dual = Dual::variable(0.0, 1.0);
    let absorbed = Dual::constant(0.25 * 1361.0 * 0.70) + f_dual;
    let ratio = absorbed / Dual::constant(0.612 * STEFAN_BOLTZMANN);
    let t_dual = ratio.sqrt().sqrt();
    let d_t_2x = t_2xco2 - t_pre;
    UseCaseResult::new(
        "P045",
        "5. AI 기상예보·기후·환경",
        "0차원 에너지균형 기후모델(EBM) 평형온도 및 2×CO₂(3.7 W/m²) 플랑크 민감도",
        (287.0..=290.0).contains(&t_pre) && (1.0..=1.4).contains(&d_t_2x) && t_dual.dot > 0.25,
        format!("T_eq={t_pre:.2} K, ΔT(2×CO₂)=+{d_t_2x:.2} K, dT/dF={:.3} K/(W/m²)", t_dual.dot),
    )
}

fn p046_two_layer_greenhouse_radiative_transfer() -> UseCaseResult {
    let t_eff = zero_dim_ebm_equilibrium_temp_k(1361.0, 0.30, 1.0, 0.0).unwrap(); // ~254.6 K
    let eps_a = 0.78_f64;
    let t_surf = t_eff * (2.0 / (2.0 - eps_a)).powf(0.25);
    let t_atm = t_surf / 2.0_f64.powf(0.25);
    let greenhouse_warming = t_surf - t_eff;
    UseCaseResult::new(
        "P046",
        "5. AI 기상예보·기후·환경",
        "온실효과 복사평형 해석(유효복사온도 255K vs 지표면 288K 온실 가열량)",
        (254.0..=256.0).contains(&t_eff) && (32.0..=35.0).contains(&greenhouse_warming),
        format!("T_eff={t_eff:.1} K, T_atm={t_atm:.1} K, T_surf={t_surf:.1} K (+{greenhouse_warming:.1} K 온실효과)"),
    )
}

fn p047_gaussian_plume_pm25_source_inversion_autograd() -> UseCaseResult {
    // True stack emission Q = 0.080 kg/s (80 g/s); invert Q from 3 downwind PM2.5 sensors using Tape VJP!
    let q_true = 0.080;
    let sensors = [(500.0, 0.0, 45.0, 25.0), (1000.0, 40.0, 80.0, 45.0), (1500.0, -30.0, 115.0, 65.0)];
    let mut unit_factors = Vec::new();
    let mut obs_ug_m3 = Vec::new();
    for &(x, y, sy, sz) in &sensors {
        let c_unit =
            gaussian_plume_concentration((x, y, 0.0), 1.0, 5.0, 40.0, sy, sz).unwrap() * 1e9;
        unit_factors.push(c_unit as f32);
        obs_ug_m3.push((c_unit * q_true) as f32);
    }
    let hess_scale: f32 =
        unit_factors.iter().map(|f| f * f).sum::<f32>() / (unit_factors.len() as f32);
    let lr = 0.35 / hess_scale.max(1.0);

    let mut q_est = 0.010f32;
    for _ in 0..30 {
        let mut tape = Tape::new();
        let vq = tape.leaf_vec(vec![q_est], vec![1, 1]);
        let vf = tape.leaf_vec(unit_factors.clone(), vec![1, 3]);
        let pred = tape.matmul(vq, vf).unwrap();
        let neg_obs = tape.leaf_vec(obs_ug_m3.iter().map(|v| -v).collect(), vec![1, 3]);
        let diff = tape.add(pred, neg_obs).unwrap();
        let diff2 = tape.mul(diff, diff).unwrap();
        let loss = tape.mean(diff2);
        let g = tape.backward(loss)[vq.0][0];
        q_est -= lr * g;
    }
    let rel_err = ((q_est as f64 - q_true) / q_true).abs();
    UseCaseResult::new(
        "P047",
        "5. AI 기상예보·기후·환경",
        "가우시안 플룸 대기확산 모델 및 역모드 자동미분 기반 미세먼지 배출원 역추정",
        rel_err < 1e-4,
        format!("실제 배출량 {:.1} g/s vs 센서 역추정 {:.2} g/s (오차 {:.4}%)", q_true * 1e3, q_est * 1e3, rel_err * 100.0),
    )
}

fn p048_satellite_ir_brightness_temp_cloud_top() -> UseCaseResult {
    // GK2A / Himawari 10.8 um IR window channel: low radiance over deep cumulonimbus anvil -> ~215 K cloud top!
    let tb_clear = planck_brightness_temperature_k(10.8e-6, 9.2e6).unwrap();
    let tb_anvil = planck_brightness_temperature_k(10.8e-6, 1.8e6).unwrap();
    let cloud_top_km = (295.0 - tb_anvil) / 6.5;
    UseCaseResult::new(
        "P048",
        "5. AI 기상예보·기후·환경",
        "천리안 2A호(10.8 μm 적외 창채널) 플랑크 역함수 휘도온도 및 적란운 운정고도 추정",
        tb_clear > 285.0 && tb_anvil < 230.0 && cloud_top_km > 10.0,
        format!("청천 Tb={tb_clear:.1} K, 적란운 모루 Tb={tb_anvil:.1} K (추정 운정고도 {cloud_top_km:.1} km)"),
    )
}

fn p049_radar_marshall_palmer_zr_basin_rainfall() -> UseCaseResult {
    let radar_cells_dbz = [25.0, 35.0, 42.0, 48.0, 53.0, 38.0];
    let rates: Vec<f64> = radar_cells_dbz
        .iter()
        .map(|&z| radar_dbz_to_rain_rate_mmhr(z, 200.0, 1.6))
        .collect();
    let mean_mmhr = repro_sum_f64(&rates) / (rates.len() as f64);
    let peak_mmhr = rates.iter().copied().fold(0.0, f64::max);
    UseCaseResult::new(
        "P049",
        "5. AI 기상예보·기후·환경",
        "기상레이더 반사도(dBZ) Marshall-Palmer Z-R 관계식 유역 강우강도 산출",
        peak_mmhr > 60.0 && mean_mmhr > 15.0,
        format!("최대 강우강도(53 dBZ)={peak_mmhr:.1} mm/hr, 유역 평균={mean_mmhr:.1} mm/hr"),
    )
}

fn p050_netcdf3_and_kma_grib2_archival_pipeline() -> UseCaseResult {
    let grid = LatLonGrid::gaussian(10, 20);
    let z500 = rossby_haurwitz_wave(&grid, 0.0, 4);
    let t850 = rossby_haurwitz_wave(&grid, 0.3, 3);
    let ds = NetCdfDataset::from_latlon_channels(
        &grid,
        "forecast",
        "m2 s-2",
        &[("z500", &z500), ("t850", &t850)],
    )
    .unwrap();
    let nc_raw = encode_netcdf3_classic(&ds).unwrap();
    let nc_dec = decode_netcdf3_classic(&nc_raw).unwrap();

    let grib = Grib2Message {
        centre_id: 40, // KMA
        discipline: 0,
        parameter_category: 3,
        parameter_number: 5,
        pressure_level_pa: 50_000,
        forecast_hour: 12,
        n_lat: grid.n_lat,
        n_lon: grid.n_lon,
        packing: Grib2Packing::SimplePacking { bits_per_value: 16 },
        values: z500.clone(),
    };
    let gr_raw = encode_grib2_message(&grib).unwrap();
    let gr_dec = decode_grib2_message(&gr_raw).unwrap();
    let gr_rmse = area_weighted_rmse_repro(&grid, &gr_dec.values, &z500).unwrap();
    let expected_wmo_octets = 16 + 21 + 72 + 34 + 21 + 6 + (5 + grid.num_cells() * 2) + 4;
    UseCaseResult::new(
        "P050",
        "5. AI 기상예보·기후·환경",
        "표준 CF-1.8 NetCDF-3 Classic 및 WMO FM-92 기상청(Centre=40) GRIB2 무의존성 코덱",
        &nc_raw[..4] == b"CDF\x01"
            && nc_dec.variable("forecast").unwrap().data == ds.variable("forecast").unwrap().data
            && gr_raw.len() == expected_wmo_octets
            && gr_dec.centre_id == 40
            && gr_rmse < 1e-4,
        format!("NetCDF-3={} B(무손실), WMO FM-92 GRIB2={} B(16-bit RMSE={gr_rmse:.2e})", nc_raw.len(), gr_raw.len()),
    )
}

fn p051_rectified_flow_generative_weather_downscaling() -> UseCaseResult {
    // Learn Optimal-Transport Rectified Flow mapping coarse synoptic features x0 -> fine local anomaly x1 (FlowCast/GenCast style)
    let mut rf = RectifiedFlowMatcher::new(4);
    let coarse = [0.2f32, -0.3, 0.5, 0.1];
    let fine_target = [1.4f32, -1.1, 1.8, -0.6];
    let mut l0 = 0.0;
    let mut l1 = 0.0;
    for step in 0..240 {
        let t = ((step % 16) as f32 + 0.5) / 16.0;
        let loss = rf.train_step(&coarse, &fine_target, t, 0.18);
        if step == 0 {
            l0 = loss;
        }
        l1 = loss;
    }
    let sampled = rf.sample_heun(&coarse, 12);
    let max_err = sampled
        .iter()
        .zip(&fine_target)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    UseCaseResult::new(
        "P051",
        "5. AI 기상예보·기후·환경",
        "Rectified Flow Matching(Heun 2차 ODE) 확률적 기상 다운스케일링 생성",
        l1 < l0 * 0.01 && max_err < 0.05,
        format!("Flow MSE {l0:.4} -> {l1:.6}, 12-step Heun 샘플 최대오차={max_err:.4}"),
    )
}

fn p052_graphcast_style_icosahedral_mesh_gnn_step() -> UseCaseResult {
    // 6-node octahedral global weather mesh (North/South poles + 4 equatorial vertices, 24 directed edges)
    let gnn = GraphMeshLayer::new(8, 4, 2027);
    let nodes: Vec<f32> = (0..6 * 8).map(|i| ((i as f32) * 0.13).sin()).collect();
    let mut edges = Vec::new();
    for eq in 2..6 {
        edges.extend_from_slice(&[(0, eq), (eq, 0), (1, eq), (eq, 1)]);
        let next_eq = 2 + ((eq - 2 + 1) % 4);
        edges.extend_from_slice(&[(eq, next_eq), (next_eq, eq)]);
    }
    let edge_attr = vec![0.2f32; edges.len() * 4];
    let (n_out, e_out) = gnn.forward(&nodes, 6, &edges, &edge_attr).unwrap();
    let changed = n_out.iter().zip(&nodes).any(|(a, b)| (a - b).abs() > 1e-4);
    UseCaseResult::new(
        "P052",
        "5. AI 기상예보·기후·환경",
        "GraphCast형 전구 다면체 메쉬 GNN(노드-엣지 메시지 패싱) 기상장 전파",
        changed && n_out.iter().all(|v| v.is_finite()) && e_out.len() == 24 * 4,
        format!("6노드·24방향성엣지 메쉬 GNN 업데이트 완료 (출력 노름={:.3})", n_out.iter().map(|v| v * v).sum::<f32>().sqrt()),
    )
}

fn p053_climax_aurora_2d_patch_vit_tokenization() -> UseCaseResult {
    // Tokenize [4 channels, 16 lat, 32 lon] weather tensor into 4x4 patches -> (16/4)*(32/4) = 32 tokens of dim 24
    let patcher = PatchEmbed2D::new(4, 4, 4, 24, 101);
    let field: Vec<f32> = (0..4 * 16 * 32).map(|i| ((i as f32) * 0.05).cos()).collect();
    let (tokens, n_patches) = patcher.forward(&field, 16, 32).unwrap();
    UseCaseResult::new(
        "P053",
        "5. AI 기상예보·기후·환경",
        "ClimaX / Aurora형 2D 시공간 기상 패치 토크나이저([4,16,32] -> 32 ViT 토큰)",
        n_patches == 32 && tokens.len() == 32 * 24 && tokens.iter().all(|v| v.is_finite()),
        format!("[4ch, 16×32] 기상장 -> {n_patches}개 2D 위치임베딩 패치 토큰(d=24)"),
    )
}

fn p054_mamba2_selective_ssm_aws_wind_nowcasting() -> UseCaseResult {
    // Process 64-step 1-minute AWS (Automatic Weather Station) wind gust vector stream in O(L) linear time
    let ssm = SelectiveSsm::new(8, 6, 303);
    let stream: Vec<f32> = (0..64 * 8)
        .map(|i| 0.6 * ((i as f32) * 0.1).sin() + if i > 32 * 8 { 0.8 } else { 0.0 })
        .collect();
    let out = ssm.forward(&stream, 64).unwrap();
    let pre_front = out[10 * 8].abs();
    let post_front = out[50 * 8].abs();
    UseCaseResult::new(
        "P054",
        "5. AI 기상예보·기후·환경",
        "Mamba-2 Selective SSM 기반 O(L) 방재기상관측(AWS) 돌풍 시계열 상태추적",
        out.len() == 64 * 8 && out.iter().all(|v| v.is_finite()) && (post_front - pre_front).abs() > 0.1,
        format!("64스텝 AWS 시계열 O(L) 스캔: 전선 통과 전 {pre_front:.3} -> 통과 후 {post_front:.3}"),
    )
}

fn p055_kan_spline_symbolic_vapor_curve_discovery() -> UseCaseResult {
    // Fit normalized Clausius-Clapeyron saturation vapor pressure curve e_s(T) / e_s(0C) over [-20C, +30C] with a 1->1 KAN spline layer!
    let mut kan = KanSplineLayer::new(1, 1, 10, -1.0, 1.0);
    let samples: Vec<(f32, f32)> = (-10..=10)
        .map(|k| {
            let xn = (k as f32) / 10.0; // [-1, 1] mapped to [-20C, +30C]
            let tc = 5.0 + 25.0 * (xn as f64);
            let y = (metml_weather::saturation_vapor_pressure_pa(tc + 273.15) / 611.2) as f32;
            (xn, y)
        })
        .collect();

    let mut mse = 1.0f32;
    for _ in 0..260 {
        let mut s = 0.0;
        for &(x, y) in &samples {
            s += kan.train_step(&[x], &[y], 0.16);
        }
        mse = s / (samples.len() as f32);
    }
    UseCaseResult::new(
        "P055",
        "5. AI 기상예보·기후·환경",
        "Kolmogorov-Arnold Network(KAN) 스플라인을 통한 비선형 포화수증기압 법칙 학습",
        mse < 5e-3,
        format!("10-노트 KAN 엣지 기저 학습 MSE={mse:.5} (-20°C~+30°C 수증기압 곡선)"),
    )
}
