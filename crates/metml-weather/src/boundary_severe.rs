//! Planetary Boundary Layer (PBL), Microphysics, Radiative/Photochemical, Severe Convection,
//! Biometeorological, Aviation, and Fire-Weather heuristics & physics (`metml-weather::boundary_severe`).

use crate::thermo::{saturation_vapor_pressure_pa, CP_DRY_AIR, GRAVITY_G, LV_VAPORIZATION};
use std::f64::consts::PI;

/// Von Kármán constant $\kappa \approx 0.40$.
pub const VON_KARMAN_K: f64 = 0.40;

/// Neutral logarithmic wind profile $u(z) = \frac{u_*}{\kappa} \ln(z / z_0)$ and wind-turbine electrical output (kW).
pub fn log_wind_profile_and_turbine_kw(
    u_star_ms: f64,
    z0_roughness_m: f64,
    z_hub_m: f64,
    air_density_kgm3: f64,
    rotor_radius_m: f64,
    cp_power_coeff: f64,
) -> (f64, f64) {
    let z0 = z0_roughness_m.max(1e-5);
    let u_hub = if z_hub_m > z0 {
        (u_star_ms / VON_KARMAN_K) * (z_hub_m / z0).ln()
    } else {
        0.0
    };
    let swept_area = PI * rotor_radius_m * rotor_radius_m;
    let power_w = 0.5 * air_density_kgm3 * swept_area * cp_power_coeff.clamp(0.0, 0.593) * u_hub.powi(3);
    (u_hub, power_w * 1e-3)
}

/// Gradient Richardson number $\text{Ri}_g = \frac{(g/\bar{\theta}) \Delta\theta / \Delta z}{(\Delta u/\Delta z)^2 + (\Delta v/\Delta z)^2}$
/// and Kelvin-Helmholtz shear turbulence onset flag ($\text{Ri}_g < 0.25$).
pub fn gradient_richardson_number(
    theta_low_high_k: (f64, f64),
    uv_low_ms: (f64, f64),
    uv_high_ms: (f64, f64),
    dz_m: f64,
) -> (f64, bool) {
    let dz = dz_m.max(1e-3);
    let theta_mean = 0.5 * (theta_low_high_k.0 + theta_low_high_k.1);
    let dtheta_dz = (theta_low_high_k.1 - theta_low_high_k.0) / dz;
    let du_dz = (uv_high_ms.0 - uv_low_ms.0) / dz;
    let dv_dz = (uv_high_ms.1 - uv_low_ms.1) / dz;
    let shear_sq = (du_dz * du_dz + dv_dz * dv_dz).max(1e-12);
    let n_sq = (GRAVITY_G / theta_mean.max(200.0)) * dtheta_dz;
    let ri_g = n_sq / shear_sq;
    (ri_g, ri_g < 0.25)
}

/// Monin-Obukhov similarity length $L_{\text{MO}} = -\frac{u_*^3 \theta_v}{\kappa g \overline{w'\theta_v'}}$
/// and PBL stability regime heuristic label.
pub fn monin_obukhov_length_m(
    u_star_ms: f64,
    theta_v_k: f64,
    kinematic_heat_flux_kms: f64,
) -> (f64, &'static str) {
    if kinematic_heat_flux_kms.abs() < 1e-6 {
        return (f64::INFINITY, "neutral");
    }
    let l_mo = -(u_star_ms.powi(3) * theta_v_k)
        / (VON_KARMAN_K * GRAVITY_G * kinematic_heat_flux_kms);
    let regime = if l_mo.abs() > 500.0 {
        "neutral"
    } else if l_mo < 0.0 {
        "unstable_convective"
    } else {
        "stable_nocturnal"
    };
    (l_mo, regime)
}

/// Bulk aerodynamic surface sensible heat flux $H$, latent heat flux $LE$ ($\text{W/m}^2$), and Bowen ratio $B = H / LE$.
pub fn bulk_aerodynamic_fluxes_wm2(
    air_density_kgm3: f64,
    ch_ce: (f64, f64),
    wind_10m_ms: f64,
    ts_ta_k: (f64, f64),
    qs_qa_kgkg: (f64, f64),
) -> (f64, f64, f64) {
    let h = air_density_kgm3 * CP_DRY_AIR * ch_ce.0 * wind_10m_ms * (ts_ta_k.0 - ts_ta_k.1);
    let le =
        air_density_kgm3 * LV_VAPORIZATION * ch_ce.1 * wind_10m_ms * (qs_qa_kgkg.0 - qs_qa_kgkg.1);
    let bowen = if le.abs() > 1e-6 { h / le } else { 0.0 };
    (h, le, bowen)
}

/// Bunkers right-moving supercell storm motion heuristic $\mathbf{V}_{\text{RM}}$ (m/s)
/// and 0–3 km Storm-Relative Helicity $\text{SRH}_{0-3\text{km}}$ ($\text{m}^2/\text{s}^2$).
pub fn bunkers_storm_motion_and_srh(
    z_m: &[f64],
    u_ms: &[f64],
    v_ms: &[f64],
) -> ((f64, f64), f64) {
    let n = z_m.len().min(u_ms.len()).min(v_ms.len());
    assert!(n >= 2);
    // Pressure-unweighted 0-6 km mean wind + 0-500m vs 5.5-6km shear vector orthogonal deviation (7.5 m/s)
    let mut sum_u = 0.0;
    let mut sum_v = 0.0;
    let mut cnt = 0.0f64;
    let mut u_low = 0.0f64;
    let mut v_low = 0.0f64;
    let mut cnt_low = 0.0f64;
    let mut u_high = 0.0f64;
    let mut v_high = 0.0f64;
    let mut cnt_high = 0.0f64;

    for i in 0..n {
        if z_m[i] <= 6000.0 {
            sum_u += u_ms[i];
            sum_v += v_ms[i];
            cnt += 1.0;
        }
        if z_m[i] <= 500.0 {
            u_low += u_ms[i];
            v_low += v_ms[i];
            cnt_low += 1.0;
        }
        if (5000.0..=6500.0).contains(&z_m[i]) {
            u_high += u_ms[i];
            v_high += v_ms[i];
            cnt_high += 1.0;
        }
    }
    let u_mean = sum_u / cnt.max(1.0);
    let v_mean = sum_v / cnt.max(1.0);
    let du = (u_high / cnt_high.max(1.0)) - (u_low / cnt_low.max(1.0));
    let dv = (v_high / cnt_high.max(1.0)) - (v_low / cnt_low.max(1.0));
    let shear_mag = (du * du + dv * dv).sqrt().max(1e-6);
    // Right-mover deviation: d * (shear x k) / |shear| = 7.5 * (dv, -du) / |shear|
    let d_dev = 7.5;
    let c_u = u_mean + d_dev * (dv / shear_mag);
    let c_v = v_mean - d_dev * (du / shear_mag);

    // 0-3 km SRH = - \int_0^{3km} [ (u - c_u) dv - (v - c_v) du ]
    // Wait: standard right-turning hodograph in NH has SRH = \int [(V - C) x dV/dz] . k dz
    // Note: (V - C) x dV/dz |_z = (u - c_u) dv/dz - (v - c_v) du/dz.
    // Wait: for clockwise turning hodograph (e.g. southerlies at surface v>0, westerlies aloft u>0):
    // V_0 = (0, 10), V_1 = (20, 10), C = (10, 2): V_avg - C = (0, 8), dV = (20, 0) => (u-cu)*dv - (v-cv)*du = 0 - 8*20 = -160,
    // so NH cyclonic SRH is -\int [(u - c_u) dv - (v - c_v) du] = \int [(v - c_v) du - (u - c_u) dv]!
    let mut srh = 0.0;
    for i in 0..(n - 1) {
        if z_m[i] >= 3000.0 {
            break;
        }
        let u_bar = 0.5 * (u_ms[i] + u_ms[i + 1]) - c_u;
        let v_bar = 0.5 * (v_ms[i] + v_ms[i + 1]) - c_v;
        let du_seg = u_ms[i + 1] - u_ms[i];
        let dv_seg = v_ms[i + 1] - v_ms[i];
        srh += v_bar * du_seg - u_bar * dv_seg;
    }
    ((c_u, c_v), srh)
}

/// Energy-Helicity Index ($\text{EHI}$) and SPC Significant Tornado Parameter ($\text{STP}$) severe-weather heuristics.
pub fn ehi_and_significant_tornado_parameter(
    mlcape_jkg: f64,
    srh_0_1km_m2s2: f64,
    bulk_shear_0_6km_ms: f64,
    mllcl_m: f64,
    mlcin_jkg: f64,
) -> (f64, f64) {
    let ehi = (mlcape_jkg * srh_0_1km_m2s2) / 160_000.0;
    let cape_term = (mlcape_jkg / 1500.0).max(0.0);
    let srh_term = (srh_0_1km_m2s2 / 150.0).max(0.0);
    let shear_term = if bulk_shear_0_6km_ms < 12.5 {
        0.0
    } else if bulk_shear_0_6km_ms > 30.0 {
        1.5
    } else {
        bulk_shear_0_6km_ms / 20.0
    };
    let lcl_term = if mllcl_m < 1000.0 {
        1.0
    } else if mllcl_m > 2000.0 {
        0.0
    } else {
        (2000.0 - mllcl_m) / 1000.0
    };
    let cin_val = -mlcin_jkg.abs();
    let cin_term = if cin_val > -50.0 {
        1.0
    } else if cin_val < -200.0 {
        0.0
    } else {
        (200.0 + cin_val) / 150.0
    };
    let stp = cape_term * lcl_term * srh_term * shear_term * cin_term;
    (ehi, stp)
}

/// Operational thunderstorm heuristic indices: `(K_Index, Total_Totals, Showalter_Approx_C)`.
pub fn convective_heuristic_indices(
    t850_c: f64,
    td850_c: f64,
    t700_c: f64,
    td700_c: f64,
    t500_c: f64,
) -> (f64, f64, f64) {
    let k_index = (t850_c - t500_c) + td850_c - (t700_c - td700_c);
    let total_totals = (t850_c - t500_c) + (td850_c - t500_c);
    // Approximate moist parcel lift from 850 hPa to 500 hPa (~3.9 km lift)
    let theta_e_proxy_500_c = (0.5 * (t850_c + td850_c)) - 19.5;
    let showalter = t500_c - theta_e_proxy_500_c;
    (k_index, total_totals, showalter)
}

/// Bergeron-Findeisen mixed-phase cloud vapor pressure comparison at `temp_k < 273.15 K`:
/// returns `(e_sw_supercooled_water_pa, e_si_ice_pa, ice_supersat_at_water_sat_pct)`.
pub fn bergeron_ice_vs_water_vapor_pa(temp_k: f64) -> (f64, f64, f64) {
    let e_sw = saturation_vapor_pressure_pa(temp_k);
    let tc = temp_k - 273.15;
    // Magnus-Tetens saturation vapor pressure over hexagonal ice (Pa)
    let e_si = 611.15 * ((22.452 * tc) / (tc + 272.55)).exp();
    let supersat_pct = ((e_sw - e_si) / e_si.max(1e-9)) * 100.0;
    (e_sw, e_si, supersat_pct)
}

/// Marshall-Palmer exponential raindrop size distribution $N(D) = N_0 e^{-\Lambda D}$ moments:
/// given $N_0$ ($\text{m}^{-3}\text{mm}^{-1}$, standard $8000$) and slope $\Lambda$ ($\text{mm}^{-1}$),
/// returns `(liquid_water_content_g_m3, rainfall_rate_mm_hr)` using $v(D) \approx 3.78 D^{0.67}\text{ m/s}$.
pub fn marshall_palmer_lwc_and_rain_rate(
    n0_m3_mm1: f64,
    lambda_inv_mm: f64,
) -> (f64, f64) {
    let lam = lambda_inv_mm.max(0.2);
    // Analytic LWC: (\pi \rho_w / 6) \int_0^\infty D^3 N_0 e^{-\Lambda D} dD, with D in mm => 1e-6 g per mm^3 water
    // \int_0^\infty D^3 e^{-\Lambda D} dD = 6 / \Lambda^4
    let lwc_g_m3 = (PI / 6.0) * 1.0e-3 * n0_m3_mm1 * (6.0 / lam.powi(4));
    // Numerical Midpoint quadrature over D in [0, 8 mm] for rain rate R (mm/hr)
    let bins = 160;
    let d_max = 8.0;
    let dd = d_max / (bins as f64);
    let mut rain_mm_hr = 0.0;
    for i in 0..bins {
        let d_mm = (i as f64 + 0.5) * dd;
        let nd = n0_m3_mm1 * (-lam * d_mm).exp();
        let vol_m3 = (PI / 6.0) * (d_mm * 1e-3).powi(3);
        let v_fall_ms = 3.78 * d_mm.powf(0.67);
        // Flux (m^3 water / m^2 / s) * 1000 mm/m * 3600 s/hr
        rain_mm_hr += nd * vol_m3 * v_fall_ms * dd * 3.6e6;
    }
    (lwc_g_m3, rain_mm_hr)
}

/// Top-of-atmosphere solar zenith angle & insolation + Schwarzschild two-stream greenhouse surface temperature (K).
/// Returns `(cos_zenith, clear_sky_surface_sw_wm2, two_stream_surface_temp_k)`.
pub fn solar_insolation_and_two_stream_temp(
    lat_deg: f64,
    declination_deg: f64,
    hour_angle_deg: f64,
    albedo: f64,
    lw_optical_depth: f64,
) -> (f64, f64, f64) {
    let phi = lat_deg.to_radians();
    let delta = declination_deg.to_radians();
    let h = hour_angle_deg.to_radians();
    let cos_z = (phi.sin() * delta.sin() + phi.cos() * delta.cos() * h.cos()).max(0.0);
    let s0 = 1361.0;
    let clear_sw = s0 * cos_z * (1.0 - albedo.clamp(0.0, 0.99));
    // Global mean effective emission temp T_e = ((S0*(1 - alpha)) / (4 * sigma))^0.25
    let t_eff = ((s0 * (1.0 - albedo.clamp(0.0, 0.99))) / (4.0 * 5.670_374_419e-8)).powf(0.25);
    let t_surf = t_eff * (1.0 + 0.5 * lw_optical_depth.max(0.0)).powf(0.25);
    (cos_z, clear_sw, t_surf)
}

/// Chapman stratospheric ozone steady-state $[\text{O}_3] \propto [M]\sqrt{J_{\text{O}_2}/k}$ and
/// tropospheric Leighton $\text{NO}_x\text{–O}_3$ photostationary state $[\text{O}_3]_{\text{ppb}} = \frac{J_{\text{NO}_2} [\text{NO}_2]}{k_3 [\text{NO}]}$.
pub fn chapman_ozone_and_leighton_pss(
    strat_j_o2_k_ratio_m: (f64, f64, f64),
    trop_jno2_k3_no_no2_ppb: (f64, f64, f64, f64),
) -> (f64, f64) {
    let (j_o2, k_eff, air_m) = strat_j_o2_k_ratio_m;
    let o2_m = 0.2095 * air_m;
    let strat_o3 = (j_o2 * o2_m * air_m / k_eff.max(1e-30)).sqrt();

    let (j_no2, k3_ppb_s, no_ppb, no2_ppb) = trop_jno2_k3_no_no2_ppb;
    let leighton_o3_ppb = (j_no2 * no2_ppb) / (k3_ppb_s * no_ppb).max(1e-12);
    (strat_o3, leighton_o3_ppb)
}

/// Biometeorological thermal-stress heuristics:
/// `(NWS_Heat_Index_C, NWS_Wind_Chill_C, Outdoor_WBGT_Approx_C)`.
pub fn heat_index_wind_chill_wbgt_c(temp_c: f64, rh_pct: f64, wind_10m_ms: f64) -> (f64, f64, f64) {
    let rh = rh_pct.clamp(1.0, 100.0);
    // NWS Rothfusz regression in Fahrenheit converted back to Celsius
    let tf = temp_c * 1.8 + 32.0;
    let hi_f = if tf >= 80.0 {
        -42.379
            + 2.049_015_23 * tf
            + 10.143_331_27 * rh
            - 0.224_755_41 * tf * rh
            - 0.006_837_83 * tf * tf
            - 0.054_817_17 * rh * rh
            + 0.001_228_74 * tf * tf * rh
            + 0.000_852_82 * tf * rh * rh
            - 0.000_001_99 * tf * tf * rh * rh
    } else {
        0.5 * (tf + 61.0 + (tf - 68.0) * 1.2 + rh * 0.094)
    };
    let heat_index_c = (hi_f - 32.0) / 1.8;

    // Environment Canada / NWS Wind Chill (valid for T <= 10 C and V >= 4.8 km/h)
    let v_kmh = (wind_10m_ms.max(0.0)) * 3.6;
    let wind_chill_c = if temp_c <= 10.0 && v_kmh >= 4.8 {
        let v16 = v_kmh.powf(0.16);
        13.12 + 0.6215 * temp_c - 11.37 * v16 + 0.3965 * temp_c * v16
    } else {
        temp_c
    };

    // Australian BOM / ACSM simplified WBGT = 0.567*T_c + 0.393*(e_hpa) + 3.94 (lightly damped by wind)
    let e_hpa = (rh / 100.0) * (saturation_vapor_pressure_pa(temp_c + 273.15) * 0.01);
    let wbgt_c = 0.567 * temp_c + 0.393 * e_hpa + 3.94 - 0.18 * wind_10m_ms.clamp(0.0, 10.0);
    (heat_index_c, wind_chill_c, wbgt_c)
}

/// Fosberg Fire Weather Index (FFWI, 0–100+ heuristic scale) from `temp_c`, `rh_pct`, and `wind_ms`.
/// Returns `(equilibrium_moisture_content_pct, ffwi)`.
pub fn fosberg_fire_weather_index(temp_c: f64, rh_pct: f64, wind_ms: f64) -> (f64, f64) {
    let tf = temp_c * 1.8 + 32.0;
    let h = rh_pct.clamp(1.0, 100.0);
    let emc = if h < 10.0 {
        0.03229 + 0.281073 * h - 0.000578 * h * tf
    } else if h <= 50.0 {
        2.22749 + 0.160107 * h - 0.01478 * tf
    } else {
        21.0606 + 0.005565 * h * h - 0.00035 * h * tf - 0.483199 * h
    }
    .clamp(0.5, 30.0);

    let x = emc / 30.0;
    let eta = 1.0 - 2.0 * x + 1.5 * x * x - 0.5 * x * x * x;
    let u_mph = (wind_ms.max(0.0)) * 2.236_936_3;
    let ffwi = (eta * (1.0 + u_mph * u_mph).sqrt()) / 0.3002;
    (emc, ffwi)
}

/// Aviation meteorology heuristics:
/// - Ellrod & Knapp Clear-Air Turbulence Index `TI1` (scaled by $10^7\text{ s}^{-2}$, severe CAT when $> 8\text{–}12$)
/// - Schultz supercooled liquid water Aircraft Icing Potential `[0.0, 1.0]` (peaks in $[-15^\circ\text{C}, 0^\circ\text{C}]$ at high RH).
pub fn ellrod_cat_ti1_and_icing_potential(
    vertical_wind_shear_s1: (f64, f64),
    horizontal_deformation_s1: (f64, f64),
    temp_c_rh_pct: (f64, f64),
) -> (f64, f64) {
    let vws = (vertical_wind_shear_s1.0.powi(2) + vertical_wind_shear_s1.1.powi(2)).sqrt();
    let def = (horizontal_deformation_s1.0.powi(2) + horizontal_deformation_s1.1.powi(2)).sqrt();
    let ti1_1e7 = vws * def * 1.0e7;

    let (tc, rh) = temp_c_rh_pct;
    let icing = if (-20.0..=0.0).contains(&tc) && rh >= 75.0 {
        // Supercooled liquid droplets peak around -8 C
        let temp_weight = (1.0 - ((tc + 8.0) / 12.0).powi(2)).clamp(0.0, 1.0);
        let rh_weight = ((rh - 75.0) / 25.0).clamp(0.0, 1.0);
        temp_weight * rh_weight
    } else {
        0.0
    };
    (ti1_1e7, icing)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn severe_and_pbl_and_fire_heuristics_are_physically_consistent() {
        let (u_hub, kw) = log_wind_profile_and_turbine_kw(0.45, 0.03, 90.0, 1.22, 50.0, 0.44);
        assert!(u_hub > 8.0 && kw > 1000.0);

        let (e_sw, e_si, sup) = bergeron_ice_vs_water_vapor_pa(261.15); // -12 C
        assert!(e_sw > e_si && sup > 10.0);

        let (_, ffwi_dry_windy) = fosberg_fire_weather_index(28.0, 14.0, 18.0);
        let (_, ffwi_humid_calm) = fosberg_fire_weather_index(18.0, 75.0, 2.0);
        assert!(ffwi_dry_windy > 40.0 && ffwi_dry_windy > ffwi_humid_calm * 5.0);
    }
}
