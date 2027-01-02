//! Space Weather, Ionosphere, Middle-Atmosphere Stratospheric Dynamics (`TEM`, `QBO`, `SSW`),
//! Harmonic Tides, Tsunami Green's Law Shoaling, Shallow-Ice Glen Rheology, Revelle Carbon Cycle,
//! Wind/Solar Renewable Meteorology, Acoustic/Optical Propagation, Urban Canyon UHI, Canopy GPP &
//! Schmidt-Appleman Aviation Contrails (`metml-weather::space_climate_energy`, MetML v0.9.0).
//!
//! Pure Rust `std`, `#![forbid(unsafe_code)]`, zero external dependencies, strict finite/domain guards.

use crate::physics::RD_DRY_AIR;
use crate::thermo::{CP_DRY_AIR, EPSILON_RD_RV, GRAVITY_G};
use core::f64::consts::PI;
use metml_core::{AxiomError, AxiomResult};

#[inline]
fn inv_arg(msg: &str) -> AxiomError {
    AxiomError::InvalidArgument(msg.to_string())
}

#[inline]
fn non_finite(detail: &str) -> AxiomError {
    AxiomError::NonFiniteDetected { index: 0, detail: detail.to_string() }
}

// ============================================================================
// 1. Space Weather & Ionosphere (Plasma MUF, GNSS TEC Delay, Burton Dst, Parker Spiral)
// ============================================================================

/// Computes ionospheric ordinary-wave plasma frequency $f_p$ (`MHz`) and oblique secant-law
/// Maximum Usable Frequency (`MUF`, `MHz`) from electron number density $N_e$ (`m^-3`).
pub fn ionosphere_plasma_freq_and_muf_mhz(
    ne_m3: f64,
    take_off_zenith_deg: f64,
) -> AxiomResult<(f64, f64)> {
    if !ne_m3.is_finite()
        || ne_m3 <= 0.0
        || !take_off_zenith_deg.is_finite()
        || !(0.0..=88.0).contains(&take_off_zenith_deg)
    {
        return Err(inv_arg(
            "ionosphere_plasma_freq_and_muf_mhz: requires ne_m3 > 0 and zenith in [0, 88] deg",
        ));
    }
    // f_p [Hz] = (1 / 2pi) * sqrt(N_e e^2 / (eps_0 m_e)) = 8.9786628 * sqrt(N_e)
    let fp_mhz = 8.978_662_8e-6 * ne_m3.sqrt();
    let cos_z = (take_off_zenith_deg * PI / 180.0).cos();
    let muf_mhz = fp_mhz / cos_z;
    if !fp_mhz.is_finite() || !muf_mhz.is_finite() {
        return Err(non_finite(
            "ionosphere_plasma_freq_and_muf_mhz: non-finite output",
        ));
    }
    Ok((fp_mhz, muf_mhz))
}

/// First-order GNSS/GPS ionospheric dispersive group delay (`m`) from Slant Total Electron Content
/// (`STEC`, in `TECU` where $1\text{ TECU} = 10^{16}\text{ el m}^{-2}$) and carrier frequency (`GHz`).
pub fn gps_dual_freq_tec_delay_m(stec_tecu: f64, freq_ghz: f64) -> AxiomResult<f64> {
    if !stec_tecu.is_finite()
        || stec_tecu < 0.0
        || !freq_ghz.is_finite()
        || freq_ghz < 0.05
    {
        return Err(inv_arg(
            "gps_dual_freq_tec_delay_m: requires stec_tecu >= 0 and freq_ghz >= 0.05",
        ));
    }
    // I = 40.308 * (STEC * 1e16) / (freq_ghz * 1e9)^2 = 0.40308 * stec_tecu / freq_ghz^2
    let delay_m = 0.403_08 * stec_tecu / (freq_ghz * freq_ghz);
    if !delay_m.is_finite() {
        return Err(non_finite(
            "gps_dual_freq_tec_delay_m: non-finite delay",
        ));
    }
    Ok(delay_m)
}

/// Burton-McPherron-Russell (1975) geomagnetic storm ring-current $Dst$ (`nT`) integrator
/// driven by rectified southward solar-wind dawn-dusk electric field $V B_s$ (`mV/m`).
pub fn burton_dst_storm_integrate(
    vbs_mv_m: &[f64],
    dt_hr: f64,
    dst0_nt: f64,
) -> AxiomResult<Vec<f64>> {
    if vbs_mv_m.is_empty()
        || !dt_hr.is_finite()
        || dt_hr <= 0.0
        || !dst0_nt.is_finite()
        || vbs_mv_m.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(inv_arg(
            "burton_dst_storm_integrate: requires non-empty finite vbs_mv_m >= 0 and dt_hr > 0",
        ));
    }
    let tau_hr = 7.7_f64;
    let decay = (-dt_hr / tau_hr).exp();
    let mut dst = dst0_nt;
    let mut out = Vec::with_capacity(vbs_mv_m.len());
    for &vbs in vbs_mv_m {
        // Empirical ring-current injection rate Q [nT/hr] for V*Bs > 0.49 mV/m
        let q_inj = if vbs > 0.49 {
            -4.4 * (vbs - 0.49)
        } else {
            0.0
        };
        // Exact analytical integration of d(Dst)/dt = Q - Dst/tau over constant-Q interval dt_hr
        let steady = q_inj * tau_hr;
        dst = steady + (dst - steady) * decay;
        if !dst.is_finite() {
            return Err(non_finite(
                "burton_dst_storm_integrate: non-finite Dst",
            ));
        }
        out.push(dst);
    }
    Ok(out)
}

/// Heliospheric Parker Spiral interplanetary magnetic field (IMF) garden-hose angle (`deg`)
/// at heliocentric radius `r_au` (`AU`) and radial solar-wind speed `v_sw_kms` (`km/s`).
pub fn parker_spiral_garden_hose_angle_deg(r_au: f64, v_sw_kms: f64) -> AxiomResult<f64> {
    if !r_au.is_finite() || r_au <= 0.0 || !v_sw_kms.is_finite() || v_sw_kms <= 0.0 {
        return Err(inv_arg(
            "parker_spiral_garden_hose_angle_deg: requires r_au > 0 and v_sw_kms > 0",
        ));
    }
    let omega_sun_rad_s = 2.865_33e-6_f64;
    let au_km = 149_597_870.7_f64;
    let psi_deg = ((omega_sun_rad_s * r_au * au_km) / v_sw_kms).atan() * 180.0 / PI;
    if !psi_deg.is_finite() {
        return Err(non_finite(
            "parker_spiral_garden_hose_angle_deg: non-finite angle",
        ));
    }
    Ok(psi_deg)
}

// ============================================================================
// 2. Stratospheric Dynamics (TEM Brewer-Dobson, Holton-Lindzen QBO, WMO SSW)
// ============================================================================

/// Transformed Eulerian Mean (TEM, Andrews & McIntyre) residual meridional circulation
/// $(\bar{v}^*, \bar{w}^*)$ driving stratospheric Brewer-Dobson ozone/tracer transport.
///
/// `dvtheta_dz` is $\partial_z \overline{v'\theta'}$, `dvtheta_dy_cos` is $\frac{1}{\cos\phi}\partial_y(\overline{v'\theta'}\cos\phi)$,
/// and `dtheta_dz` is static stability $\partial_z \bar{\theta} > 0$.
pub fn tem_brewer_dobson_residual_velocity(
    v_bar: f64,
    w_bar: f64,
    dvtheta_dz: f64,
    dvtheta_dy_cos: f64,
    dtheta_dz: f64,
) -> AxiomResult<(f64, f64)> {
    if ![v_bar, w_bar, dvtheta_dz, dvtheta_dy_cos, dtheta_dz]
        .iter()
        .all(|v| v.is_finite())
        || dtheta_dz <= 1e-9
    {
        return Err(inv_arg(
            "tem_brewer_dobson_residual_velocity: requires finite inputs and stable dtheta_dz > 1e-9",
        ));
    }
    let v_star = v_bar - dvtheta_dz / dtheta_dz;
    let w_star = w_bar + dvtheta_dy_cos / dtheta_dz;
    if !v_star.is_finite() || !w_star.is_finite() {
        return Err(non_finite(
            "tem_brewer_dobson_residual_velocity: non-finite residual velocity",
        ));
    }
    Ok((v_star, w_star))
}

/// 1D Holton-Lindzen / Plumb stratospheric Quasi-Biennial Oscillation (QBO) wave-mean flow step.
/// Integrates critical-level momentum deposition from upward-propagating eastward Kelvin (`+c_phase`)
/// and westward Rossby-gravity (`-c_phase`) equatorial waves plus vertical diffusivity `visc_kz`.
pub fn qbo_holton_lindzen_step(
    u_z: &[f64],
    dz_m: f64,
    wave_flux_amp: f64,
    c_phase: f64,
    visc_kz: f64,
    dt_s: f64,
) -> AxiomResult<Vec<f64>> {
    let nz = u_z.len();
    if nz < 5
        || !dz_m.is_finite()
        || dz_m <= 0.0
        || !wave_flux_amp.is_finite()
        || wave_flux_amp < 0.0
        || !c_phase.is_finite()
        || c_phase <= 0.0
        || !visc_kz.is_finite()
        || visc_kz < 0.0
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || u_z.iter().any(|u| !u.is_finite())
    {
        return Err(inv_arg(
            "qbo_holton_lindzen_step: invalid profile or physical wave parameters",
        ));
    }

    // Sub-step if explicit diffusion number exceeds 0.25
    let diff_num = visc_kz * dt_s / (dz_m * dz_m);
    let n_sub = (diff_num / 0.20).ceil().max(1.0) as usize;
    if n_sub > 10_000 {
        return Err(inv_arg(
            "qbo_holton_lindzen_step: dt_s too large for explicit diffusion stability",
        ));
    }
    let dt = dt_s / (n_sub as f64);
    let alpha_damp = 1.5e-2_f64; // m s^{-2} wave thermal damping scale parameter
    let eps_crit = 1.5_f64; // m/s critical-level regularization

    let mut u = u_z.to_vec();
    let mut f_plus = vec![0.0_f64; nz];
    let mut f_minus = vec![0.0_f64; nz];
    let mut next_u = u.clone();

    for _ in 0..n_sub {
        let mut tau_p = 0.0_f64;
        let mut tau_m = 0.0_f64;
        for k in 0..nz {
            f_plus[k] = wave_flux_amp * (-tau_p).exp();
            f_minus[k] = wave_flux_amp * (-tau_m).exp();
            let dp = alpha_damp * dz_m / ((u[k] - c_phase).powi(2) + eps_crit * eps_crit);
            let dm = alpha_damp * dz_m / ((u[k] + c_phase).powi(2) + eps_crit * eps_crit);
            tau_p += dp;
            tau_m += dm;
        }
        next_u[0] = 0.0; // lower stratospheric equatorial tropopause anchor
        for k in 1..(nz - 1) {
            let df_p = (f_plus[k + 1] - f_plus[k - 1]) / (2.0 * dz_m);
            let df_m = (f_minus[k + 1] - f_minus[k - 1]) / (2.0 * dz_m);
            // Eastward wave attenuation (-df_p > 0) accelerates eastward; westward wave attenuation (+df_m < 0) accelerates westward
            let wave_accel = -df_p + df_m;
            let diff_accel = visc_kz * (u[k + 1] - 2.0 * u[k] + u[k - 1]) / (dz_m * dz_m);
            next_u[k] = u[k] + dt * (wave_accel + diff_accel);
        }
        // Upper radiation/zero-shear sponge boundary
        next_u[nz - 1] = next_u[nz - 2];
        if next_u.iter().any(|v| !v.is_finite()) {
            return Err(non_finite(
                "qbo_holton_lindzen_step: non-finite wind tendency",
            ));
        }
        u.copy_from_slice(&next_u);
    }
    Ok(u)
}

/// WMO Sudden Stratospheric Warming (SSW) diagnostic at $10\text{ hPa}$:
/// `u_60n_10hpa_ms` is zonal-mean zonal wind at $60^\circ\text{N}$, and
/// `dtemp_60_to_90n_10hpa_k` is $T_{90^\circ\text{N}} - T_{60^\circ\text{N}}$.
/// Returns `(is_major_ssw, is_minor_ssw, ssw_severity_index)`.
pub fn ssw_polar_vortex_reversal_index(
    u_60n_10hpa_ms: f64,
    dtemp_60_to_90n_10hpa_k: f64,
) -> AxiomResult<(bool, bool, f64)> {
    if !u_60n_10hpa_ms.is_finite() || !dtemp_60_to_90n_10hpa_k.is_finite() {
        return Err(inv_arg(
            "ssw_polar_vortex_reversal_index: inputs must be finite",
        ));
    }
    let temp_reversed = dtemp_60_to_90n_10hpa_k > 0.0;
    let is_major = temp_reversed && u_60n_10hpa_ms < 0.0;
    let is_minor = temp_reversed && u_60n_10hpa_ms >= 0.0;
    let severity = (-u_60n_10hpa_ms).max(0.0) + 0.5 * dtemp_60_to_90n_10hpa_k.max(0.0);
    Ok((is_major, is_minor, severity))
}

// ============================================================================
// 3. Ocean Tides, Tsunami Shoaling, Cryosphere Glen Ice Dome & Carbon Cycle
// ============================================================================

/// Astronomical 4-constituent (`M2`, `S2`, `K1`, `O1`) harmonic tide prediction (`m`)
/// and Courtier tidal form factor $F = (A_{K1} + A_{O1}) / (A_{M2} + A_{S2})$.
pub fn harmonic_tide_4constituent_height_m(
    hours: &[f64],
    amps_m2_s2_k1_o1: [f64; 4],
    phases_rad: [f64; 4],
) -> AxiomResult<(Vec<f64>, f64)> {
    if hours.is_empty()
        || hours.iter().any(|h| !h.is_finite())
        || amps_m2_s2_k1_o1.iter().any(|a| !a.is_finite() || *a < 0.0)
        || phases_rad.iter().any(|p| !p.is_finite())
    {
        return Err(inv_arg(
            "harmonic_tide_4constituent_height_m: invalid time grid, negative amplitudes, or NaN",
        ));
    }
    let semi_sum = amps_m2_s2_k1_o1[0] + amps_m2_s2_k1_o1[1];
    if semi_sum <= 1e-12 {
        return Err(inv_arg(
            "harmonic_tide_4constituent_height_m: semidiurnal M2+S2 amplitude sum must be > 0",
        ));
    }
    let speeds_rad_hr = [
        28.984_104_2 * PI / 180.0, // M2
        30.000_000_0 * PI / 180.0, // S2
        15.041_068_6 * PI / 180.0, // K1
        13.943_035_6 * PI / 180.0, // O1
    ];
    let mut heights = Vec::with_capacity(hours.len());
    for &t in hours {
        let mut h = 0.0_f64;
        for k in 0..4 {
            h += amps_m2_s2_k1_o1[k] * (speeds_rad_hr[k] * t - phases_rad[k]).cos();
        }
        heights.push(h);
    }
    let form_factor = (amps_m2_s2_k1_o1[2] + amps_m2_s2_k1_o1[3]) / semi_sum;
    Ok((heights, form_factor))
}

/// Green's Law shallow-water tsunami shoaling $A(x) = A_0 (h_0 / h(x))^{1/4}$ and arrival travel
/// time $T = \int dx / \sqrt{g h(x)}$ along a coastal bathymetry transect spaced by `dx_m`.
pub fn tsunami_greens_law_shoaling(
    h_deep_m: f64,
    amp_deep_m: f64,
    depths_m: &[f64],
    dx_m: f64,
) -> AxiomResult<(Vec<f64>, f64)> {
    if depths_m.len() < 2
        || !h_deep_m.is_finite()
        || h_deep_m <= 0.0
        || !amp_deep_m.is_finite()
        || amp_deep_m <= 0.0
        || !dx_m.is_finite()
        || dx_m <= 0.0
        || depths_m.iter().any(|d| !d.is_finite() || *d <= 0.0)
    {
        return Err(inv_arg(
            "tsunami_greens_law_shoaling: requires positive finite depths and spacing (len >= 2)",
        ));
    }
    let amps: Vec<f64> = depths_m
        .iter()
        .map(|&h| amp_deep_m * (h_deep_m / h).powf(0.25))
        .collect();
    let mut travel_s = 0.0_f64;
    for w in depths_m.windows(2) {
        let s0 = 1.0 / (GRAVITY_G * w[0]).sqrt();
        let s1 = 1.0 / (GRAVITY_G * w[1]).sqrt();
        travel_s += 0.5 * (s0 + s1) * dx_m;
    }
    if amps.iter().any(|a| !a.is_finite()) || !travel_s.is_finite() {
        return Err(non_finite(
            "tsunami_greens_law_shoaling: non-finite shoaling amplitude or travel time",
        ));
    }
    Ok((amps, travel_s))
}

/// Vialov (1958) analytical steady-state Shallow-Ice Approximation (SIA) ice-sheet dome thickness
/// profile `H(r)` (`m`) under Glen's flow law ($n = 3$).
pub fn shallow_ice_glen_dome_profile(
    radii_m: &[f64],
    span_l_m: f64,
    accum_m_yr: f64,
    glen_a_pa3_s: f64,
) -> AxiomResult<Vec<f64>> {
    if radii_m.is_empty()
        || !span_l_m.is_finite()
        || span_l_m <= 0.0
        || !accum_m_yr.is_finite()
        || accum_m_yr <= 0.0
        || !glen_a_pa3_s.is_finite()
        || glen_a_pa3_s <= 0.0
        || radii_m.iter().any(|r| !r.is_finite() || *r < 0.0)
    {
        return Err(inv_arg(
            "shallow_ice_glen_dome_profile: invalid radii, span L, accumulation, or Glen parameter A",
        ));
    }
    let rho_ice = 917.0_f64;
    let sec_per_yr = 365.25 * 86_400.0;
    let accum_s = accum_m_yr / sec_per_yr;
    let gamma_flow = 0.4 * glen_a_pa3_s * (rho_ice * GRAVITY_G).powi(3);
    let h_summit = 2.0_f64.powf(0.375) * (accum_s / gamma_flow).powf(0.125) * span_l_m.sqrt();
    if !h_summit.is_finite() {
        return Err(non_finite(
            "shallow_ice_glen_dome_profile: non-finite summit thickness",
        ));
    }
    let mut profile = Vec::with_capacity(radii_m.len());
    for &r in radii_m {
        if r >= span_l_m {
            profile.push(0.0);
        } else {
            let xi = (r / span_l_m).powf(4.0 / 3.0);
            profile.push(h_summit * (1.0 - xi).max(0.0).powf(0.375));
        }
    }
    Ok(profile)
}

/// Mass-conserving 3-box global carbon cycle (Atmosphere, Surface Mixed-Layer Ocean, Terrestrial Biosphere)
/// incorporating the Revelle Ocean Carbonate Buffer Factor $\xi \ge 1.0$.
pub fn carbon_cycle_3box_revelle_step(
    c_atm_pg: f64,
    c_surf_pg: f64,
    c_bio_pg: f64,
    emissions_pg_yr: f64,
    revelle_factor: f64,
    dt_yr: f64,
    steps: usize,
) -> AxiomResult<(f64, f64, f64)> {
    if ![
        c_atm_pg,
        c_surf_pg,
        c_bio_pg,
        emissions_pg_yr,
        revelle_factor,
        dt_yr,
    ]
    .iter()
    .all(|v| v.is_finite())
        || c_atm_pg <= 10.0
        || c_surf_pg <= 10.0
        || c_bio_pg <= 10.0
        || emissions_pg_yr < 0.0
        || revelle_factor < 1.0
        || dt_yr <= 0.0
        || dt_yr > 2.0
        || steps == 0
    {
        return Err(inv_arg(
            "carbon_cycle_3box_revelle_step: invalid reservoir masses, Revelle factor, or timestep",
        ));
    }
    let ca0 = 590.0_f64;
    let cs0 = 900.0_f64;
    let cb0 = 2000.0_f64;
    let k_as = 90.0_f64;
    let k_ab = 60.0_f64;

    let (mut ca, mut cs, mut cb) = (c_atm_pg, c_surf_pg, c_bio_pg);
    for _ in 0..steps {
        let f_air_sea = k_as * ((ca - ca0) / ca0 - revelle_factor * (cs - cs0) / cs0);
        let f_air_bio = k_ab * (0.35 * (ca / ca0).ln() - (cb - cb0) / cb0);
        let next_ca = ca + dt_yr * (emissions_pg_yr - f_air_sea - f_air_bio);
        let next_cs = cs + dt_yr * f_air_sea;
        let next_cb = cb + dt_yr * f_air_bio;
        if !next_ca.is_finite()
            || !next_cs.is_finite()
            || !next_cb.is_finite()
            || next_ca <= 1.0
            || next_cs <= 1.0
            || next_cb <= 1.0
        {
            return Err(non_finite(
                "carbon_cycle_3box_revelle_step: reservoir depleted or diverged",
            ));
        }
        (ca, cs, cb) = (next_ca, next_cs, next_cb);
    }
    Ok((ca, cs, cb))
}

// ============================================================================
// 4. Renewable Energy Meteorology (Jensen Wind Wake, Weibull Power, PV NOCT)
// ============================================================================

/// Jensen (1983) top-hat wind-turbine wake model returning `(wake_wind_ms, downstream_power_ratio)`.
pub fn wind_turbine_weibull_and_jensen_wake(
    u_hub_ms: f64,
    rotor_d_m: f64,
    ct_thrust: f64,
    downwind_x_m: f64,
    wake_k: f64,
) -> AxiomResult<(f64, f64)> {
    if ![u_hub_ms, rotor_d_m, ct_thrust, downwind_x_m, wake_k]
        .iter()
        .all(|v| v.is_finite())
        || u_hub_ms <= 0.0
        || rotor_d_m <= 0.0
        || !(0.0..1.0).contains(&ct_thrust)
        || ct_thrust <= 0.0
        || downwind_x_m < 0.0
        || wake_k <= 0.0
    {
        return Err(inv_arg(
            "wind_turbine_weibull_and_jensen_wake: invalid turbine or wake parameters",
        ));
    }
    let expansion = 1.0 + 2.0 * wake_k * downwind_x_m / rotor_d_m;
    let deficit = (1.0 - (1.0 - ct_thrust).sqrt()) / (expansion * expansion);
    let ratio = (1.0 - deficit).clamp(0.0, 1.0);
    let u_wake = u_hub_ms * ratio;
    let power_ratio = ratio.powi(3);
    Ok((u_wake, power_ratio))
}

fn lanczos_gamma_pos(z: f64) -> f64 {
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let zm1 = z - 1.0;
    let mut x = P[0];
    for (i, &coef) in P.iter().enumerate().skip(1) {
        x += coef / (zm1 + (i as f64));
    }
    let t = zm1 + 7.5;
    (2.0 * PI).sqrt() * t.powf(zm1 + 0.5) * (-t).exp() * x
}

/// Exact Weibull mean wind power density $\overline{P}/A = \frac{1}{2} \rho c^3 \Gamma(1 + 3/k)$ (`W/m^2`).
pub fn weibull_mean_wind_power_density_wm2(
    rho_air: f64,
    scale_c_ms: f64,
    shape_k: f64,
) -> AxiomResult<f64> {
    if !rho_air.is_finite()
        || rho_air <= 0.0
        || !scale_c_ms.is_finite()
        || scale_c_ms <= 0.0
        || !shape_k.is_finite()
        || !(0.5..=20.0).contains(&shape_k)
    {
        return Err(inv_arg(
            "weibull_mean_wind_power_density_wm2: requires rho > 0, c > 0, k in [0.5, 20]",
        ));
    }
    let wpd = 0.5 * rho_air * scale_c_ms.powi(3) * lanczos_gamma_pos(1.0 + 3.0 / shape_k);
    if !wpd.is_finite() {
        return Err(non_finite(
            "weibull_mean_wind_power_density_wm2: non-finite power density",
        ));
    }
    Ok(wpd)
}

/// Liu-Jordan isotropic plane-of-array (POA) solar PV irradiance (`W/m^2`), NOCT cell temperature
/// (`C`), and temperature-derated specific power (`kW / kWp`).
pub fn pv_tilted_irradiance_and_noct_power(
    ghi_wm2: f64,
    dni_wm2: f64,
    dhi_wm2: f64,
    zenith_deg: f64,
    tilt_deg: f64,
    temp_amb_c: f64,
    noct_c: f64,
) -> AxiomResult<(f64, f64, f64)> {
    if ![
        ghi_wm2, dni_wm2, dhi_wm2, zenith_deg, tilt_deg, temp_amb_c, noct_c,
    ]
    .iter()
    .all(|v| v.is_finite())
        || ghi_wm2 < 0.0
        || dni_wm2 < 0.0
        || dhi_wm2 < 0.0
        || !(0.0..=90.0).contains(&zenith_deg)
        || !(0.0..=90.0).contains(&tilt_deg)
        || noct_c < 20.0
    {
        return Err(inv_arg(
            "pv_tilted_irradiance_and_noct_power: invalid irradiance, angles, or NOCT",
        ));
    }
    let deg2rad = PI / 180.0;
    let beta = tilt_deg * deg2rad;
    let inc = ((zenith_deg - tilt_deg) * deg2rad).cos().max(0.0);
    let albedo = 0.20_f64;
    let poa = dni_wm2 * inc
        + dhi_wm2 * 0.5 * (1.0 + beta.cos())
        + albedo * ghi_wm2 * 0.5 * (1.0 - beta.cos());
    let t_cell = temp_amb_c + ((noct_c - 20.0) / 800.0) * poa;
    let temp_derate = (1.0 - 0.004 * (t_cell - 25.0)).max(0.0);
    let p_norm = (poa / 1000.0) * temp_derate;
    Ok((poa, t_cell, p_norm))
}

// ============================================================================
// 5. Atmospheric Acoustics, Optical Turbulence, Urban UHI, Canopy GPP & Contrails
// ============================================================================

/// Moist-air acoustic sound speed (`m/s`), vertical effective sound-speed gradient (`s^-1`),
/// and nocturnal/wind-shear downward-refracting acoustic duct flag.
pub fn acoustic_sound_speed_and_duct_gradient(
    temp_k: f64,
    specific_hum_q: f64,
    dtemp_dz_k_m: f64,
    du_dz_s: f64,
) -> AxiomResult<(f64, f64, bool)> {
    if ![temp_k, specific_hum_q, dtemp_dz_k_m, du_dz_s]
        .iter()
        .all(|v| v.is_finite())
        || !(150.0..=360.0).contains(&temp_k)
        || !(0.0..=0.10).contains(&specific_hum_q)
    {
        return Err(inv_arg(
            "acoustic_sound_speed_and_duct_gradient: invalid temperature or humidity",
        ));
    }
    let gamma_dry = 1.40_f64;
    let c_sound = (gamma_dry * RD_DRY_AIR * temp_k * (1.0 + 0.51 * specific_hum_q)).sqrt();
    let dc_eff_dz = (0.5 * c_sound / temp_k) * dtemp_dz_k_m + du_dz_s;
    Ok((c_sound, dc_eff_dz, dc_eff_dz > 0.0))
}

/// Plane-wave optical turbulence Fried coherence diameter $r_0$ (`m`) and Rytov log-amplitude
/// scintillation variance $\sigma_R^2$ from refractive-index structure constant $C_n^2$ (`m^{-2/3}`).
pub fn optical_turbulence_fried_r0_and_rytov(
    cn2_m_neg23: f64,
    wavelength_nm: f64,
    path_len_m: f64,
) -> AxiomResult<(f64, f64)> {
    if ![cn2_m_neg23, wavelength_nm, path_len_m]
        .iter()
        .all(|v| v.is_finite())
        || cn2_m_neg23 <= 0.0
        || wavelength_nm <= 0.0
        || path_len_m <= 0.0
    {
        return Err(inv_arg(
            "optical_turbulence_fried_r0_and_rytov: requires positive finite Cn^2, wavelength, and path",
        ));
    }
    let lambda_m = wavelength_nm * 1e-9;
    let k = 2.0 * PI / lambda_m;
    let r0 = (0.423 * k * k * cn2_m_neg23 * path_len_m).powf(-0.6);
    let rytov_var = 1.23 * cn2_m_neg23 * k.powf(7.0 / 6.0) * path_len_m.powf(11.0 / 6.0);
    if !r0.is_finite() || !rytov_var.is_finite() {
        return Err(non_finite(
            "optical_turbulence_fried_r0_and_rytov: non-finite optical turbulence metrics",
        ));
    }
    Ok((r0, rytov_var))
}

/// Oke nocturnal urban street-canyon maximum Urban Heat Island intensity $\Delta T_{u-r,\max}$ (`K`)
/// parameterized by Sky-View Factor $\psi_{\text{sky}} \in (0, 1]$, thermal admittance $\mu_u$, and wind $U$.
pub fn urban_canyon_uhi_max_kelvin(
    sky_view_factor: f64,
    thermal_admittance_j_m2_s05_k: f64,
    wind_u_ms: f64,
) -> AxiomResult<f64> {
    if ![
        sky_view_factor,
        thermal_admittance_j_m2_s05_k,
        wind_u_ms,
    ]
    .iter()
    .all(|v| v.is_finite())
        || sky_view_factor <= 0.0
        || sky_view_factor > 1.0
        || thermal_admittance_j_m2_s05_k <= 0.0
        || wind_u_ms < 0.0
    {
        return Err(inv_arg(
            "urban_canyon_uhi_max_kelvin: invalid sky_view_factor, thermal_admittance, or wind",
        ));
    }
    let rad_trap = 1.0 - 0.85 * sky_view_factor;
    let adm_scale = thermal_admittance_j_m2_s05_k / 600.0;
    let uhi_k = 4.2 * rad_trap * adm_scale / (wind_u_ms + 0.5).sqrt();
    Ok(uhi_k)
}

/// Terrestrial ecosystem Vapor Pressure Deficit (`VPD`, `kPa`) and Jarvis/Michaelis-Menten
/// stomatal-modulated Gross Primary Productivity (`GPP`, `umol CO2 m^-2 s^-1`).
pub fn canopy_vpd_and_gpp_umol_m2_s(
    temp_c: f64,
    rh_percent: f64,
    par_umol_m2_s: f64,
    alpha_quantum: f64,
    pmax_umol_m2_s: f64,
) -> AxiomResult<(f64, f64)> {
    if ![
        temp_c,
        rh_percent,
        par_umol_m2_s,
        alpha_quantum,
        pmax_umol_m2_s,
    ]
    .iter()
    .all(|v| v.is_finite())
        || !(-50.0..=60.0).contains(&temp_c)
        || !(0.0..=100.0).contains(&rh_percent)
        || par_umol_m2_s < 0.0
        || alpha_quantum <= 0.0
        || pmax_umol_m2_s <= 0.0
    {
        return Err(inv_arg(
            "canopy_vpd_and_gpp_umol_m2_s: invalid meteorology or photosynthetic traits",
        ));
    }
    let es_kpa = 0.610_78 * ((17.27 * temp_c) / (temp_c + 237.3)).exp();
    let vpd_kpa = (es_kpa * (1.0 - rh_percent / 100.0)).max(0.0);
    let gpp_light = if par_umol_m2_s == 0.0 {
        0.0
    } else {
        (alpha_quantum * par_umol_m2_s * pmax_umol_m2_s)
            / (alpha_quantum * par_umol_m2_s + pmax_umol_m2_s)
    };
    let f_vpd = 1.0 / (1.0 + vpd_kpa / 1.5);
    let f_temp = (-((temp_c - 25.0) / 18.0).powi(2)).exp();
    let gpp = gpp_light * f_vpd * f_temp;
    Ok((vpd_kpa, gpp))
}

fn es_liquid_pa(temp_c: f64) -> f64 {
    611.2 * ((17.67 * temp_c) / (temp_c + 243.5)).exp()
}

fn des_dt_liquid_pa_k(temp_c: f64) -> f64 {
    let denom = temp_c + 243.5;
    es_liquid_pa(temp_c) * (17.67 * 243.5) / (denom * denom)
}

fn es_ice_pa(temp_c: f64) -> f64 {
    // Magnus-Tetens saturation vapor pressure over hexagonal ice
    611.15 * ((22.46 * temp_c) / (temp_c + 272.62)).exp()
}

/// Airframe supercooled-liquid icing severity `[0, 1]` and Schmidt-Appleman jet contrail
/// critical threshold temperature (`C`) + persistent ice-supersaturated contrail formation flag.
pub fn aviation_icing_and_contrail_appleman(
    temp_c: f64,
    rh_liquid_pct: f64,
    pressure_hpa: f64,
    propulsion_eta: f64,
) -> AxiomResult<(f64, f64, bool)> {
    if ![temp_c, rh_liquid_pct, pressure_hpa, propulsion_eta]
        .iter()
        .all(|v| v.is_finite())
        || !(-90.0..=50.0).contains(&temp_c)
        || !(0.0..=150.0).contains(&rh_liquid_pct)
        || !(50.0..=1100.0).contains(&pressure_hpa)
        || !(0.0..=0.80).contains(&propulsion_eta)
    {
        return Err(inv_arg(
            "aviation_icing_and_contrail_appleman: invalid atmospheric state or propulsion efficiency",
        ));
    }

    // Supercooled liquid icing index in [-40 C, 0 C], maximum near -8 C at high RH_w
    let icing_sev = if temp_c >= 0.0 || temp_c <= -40.0 || rh_liquid_pct <= 70.0 {
        0.0
    } else {
        let t_weight = (-((temp_c + 8.0) / 11.0).powi(2)).exp();
        let rh_weight = ((rh_liquid_pct - 70.0) / 30.0).clamp(0.0, 1.0);
        (t_weight * rh_weight).clamp(0.0, 1.0)
    };

    // Schmidt-Appleman contrail mixing-line slope G [Pa/K] for kerosene jet fuel
    let ei_h2o = 1.25_f64; // kg H2O / kg fuel
    let q_fuel = 43.2e6_f64; // J / kg fuel
    let p_pa = pressure_hpa * 100.0;
    let g_slope = (ei_h2o * CP_DRY_AIR * p_pa) / (EPSILON_RD_RV * q_fuel * (1.0 - propulsion_eta));

    // Bisection for tangent temperature T_tan where d e_{s,w}(T_tan)/dT == G on [-85 C, 20 C]
    let (mut lo, mut hi) = (-85.0_f64, 20.0_f64);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if des_dt_liquid_pa_k(mid) < g_slope {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t_tan = 0.5 * (lo + hi);
    // Ambient threshold temperature at ambient vapor pressure e_amb:
    // e_s(T_tan) - e_amb(T_crit) = G * (T_tan - T_crit)
    let rh_frac = (rh_liquid_pct / 100.0).clamp(0.0, 1.5);
    let (mut clo, mut chi) = (-85.0_f64, t_tan);
    for _ in 0..60 {
        let mid = 0.5 * (clo + chi);
        let lhs = es_liquid_pa(t_tan) - rh_frac * es_liquid_pa(mid);
        let rhs = g_slope * (t_tan - mid);
        // At mid = t_tan, lhs >= 0 = rhs; for very cold mid, rhs grows linearly -> lhs < rhs
        if lhs < rhs {
            clo = mid;
        } else {
            chi = mid;
        }
    }
    let t_crit_c = 0.5 * (clo + chi);

    // Persistent contrail requires both Appleman formation (T <= T_crit) AND ice supersaturation (e >= e_{s,ice})
    let e_amb_pa = rh_frac * es_liquid_pa(temp_c);
    let ice_supersat = temp_c < 0.0 && e_amb_pa >= es_ice_pa(temp_c);
    let persistent_contrail = temp_c <= t_crit_c && ice_supersat;
    Ok((icing_sev, t_crit_c, persistent_contrail))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn space_weather_ionosphere_dst_and_parker_spiral_match_physics() {
        let (fp, muf) = ionosphere_plasma_freq_and_muf_mhz(1.0e12, 60.0).unwrap();
        assert!((fp - 8.9787).abs() < 0.01);
        assert!((muf - 2.0 * fp).abs() < 1e-6);

        // Dual-frequency GPS L1 (1.57542 GHz) vs L2 (1.22760 GHz): L2 experiences ~1.65x larger delay
        let d_l1 = gps_dual_freq_tec_delay_m(50.0, 1.575_42).unwrap();
        let d_l2 = gps_dual_freq_tec_delay_m(50.0, 1.227_60).unwrap();
        assert!((d_l1 - 8.12).abs() < 0.05 && d_l2 > d_l1 * 1.60);

        // Burton Dst storm main phase (VBs = 8 mV/m for 6h) followed by quiet recovery (VBs = 0 for 12h)
        let mut vbs = vec![8.0; 6];
        vbs.extend(vec![0.0; 12]);
        let dst = burton_dst_storm_integrate(&vbs, 1.0, -5.0).unwrap();
        assert!(dst[5] < -110.0 && dst[17] > dst[5] + 60.0);

        let psi_1au = parker_spiral_garden_hose_angle_deg(1.0, 400.0).unwrap();
        assert!((psi_1au - 46.98).abs() < 0.5);
    }

    #[test]
    fn stratosphere_tides_tsunami_ice_carbon_renewables_and_contrails_verified() {
        let (vs, ws) = tem_brewer_dobson_residual_velocity(0.05, -0.0002, -0.008, 0.0003, 0.04).unwrap();
        assert!(vs > 0.2 && ws > 0.005);

        // QBO wave-mean flow step preserves finiteness and deposits momentum into lower shear zone
        let u0: Vec<f64> = (0..21).map(|k| 12.0 * ((k as f64) * 0.25).sin()).collect();
        let u1 = qbo_holton_lindzen_step(&u0, 1000.0, 0.04, 25.0, 0.3, 86_400.0).unwrap();
        assert_eq!(u1.len(), 21);
        assert!((u1[3] - u0[3]).abs() > 1e-4);

        let (maj, minr, sev) = ssw_polar_vortex_reversal_index(-12.0, 18.0).unwrap();
        assert!(maj && !minr && sev > 20.0);

        // Harmonic tides spring vs neap & form factor
        let hrs: Vec<f64> = (0..360).map(|h| h as f64).collect();
        let (eta, ff) =
            harmonic_tide_4constituent_height_m(&hrs, [1.4, 0.6, 0.25, 0.15], [0.0; 4]).unwrap();
        assert!((ff - 0.20).abs() < 1e-9 && eta[0] > 2.3);

        // Green's Law 4000m -> 10m amplifies amplitude by 400^{1/4} = 4.472x
        let depths = [4000.0, 1000.0, 200.0, 40.0, 10.0];
        let (amps, t_arr) = tsunami_greens_law_shoaling(4000.0, 0.5, &depths, 25_000.0).unwrap();
        assert!((amps[4] / 0.5 - 400.0_f64.powf(0.25)).abs() < 1e-9 && t_arr > 800.0);

        // Vialov ice dome monotonically decreases from ~3.3 km summit to 0 at margin
        let dome =
            shallow_ice_glen_dome_profile(&[0.0, 250_000.0, 500_000.0], 500_000.0, 0.3, 1e-24)
                .unwrap();
        assert!(dome[0] > 3000.0 && dome[0] > dome[1] && dome[2] == 0.0);

        // Carbon cycle exact mass conservation + Revelle buffer suppresses ocean uptake
        let (ca_hi_rev, cs_hi_rev, cb_hi_rev) =
            carbon_cycle_3box_revelle_step(590.0, 900.0, 2000.0, 10.0, 10.0, 0.5, 40).unwrap();
        let (ca_lo_rev, cs_lo_rev, _) =
            carbon_cycle_3box_revelle_step(590.0, 900.0, 2000.0, 10.0, 1.0, 0.5, 40).unwrap();
        let total = ca_hi_rev + cs_hi_rev + cb_hi_rev;
        assert!((total - (590.0 + 900.0 + 2000.0 + 200.0)).abs() < 1e-9);
        assert!(ca_hi_rev > ca_lo_rev && cs_hi_rev < cs_lo_rev);

        // Jensen wake, Weibull WPD, PV NOCT, Acoustic duct, Fried r0, UHI, Canopy GPP, Contrails
        let (uw, pr) = wind_turbine_weibull_and_jensen_wake(10.0, 120.0, 0.8, 600.0, 0.04).unwrap();
        assert!(uw < 10.0 && pr < 0.65);
        let wpd = weibull_mean_wind_power_density_wm2(1.225, 9.0, 2.0).unwrap();
        assert!(wpd > 550.0 && wpd < 620.0);
        let (poa, tc, pn) =
            pv_tilted_irradiance_and_noct_power(850.0, 750.0, 150.0, 35.0, 35.0, 25.0, 45.0)
                .unwrap();
        assert!(poa > 880.0 && tc > 45.0 && pn > 0.75);
        let (csnd, grad, duct) =
            acoustic_sound_speed_and_duct_gradient(285.0, 0.01, 0.04, 0.03).unwrap();
        assert!(csnd > 338.0 && grad > 0.0 && duct);
        let (r0, ryt) = optical_turbulence_fried_r0_and_rytov(1e-14, 532.0, 2000.0).unwrap();
        assert!(r0 > 0.01 && r0 < 0.20 && ryt > 0.1);
        let uhi_canyon = urban_canyon_uhi_max_kelvin(0.30, 1800.0, 1.0).unwrap();
        let uhi_open = urban_canyon_uhi_max_kelvin(0.92, 900.0, 5.0).unwrap();
        assert!(uhi_canyon > 5.0 * uhi_open);
        let (vpd, gpp) = canopy_vpd_and_gpp_umol_m2_s(25.0, 65.0, 1200.0, 0.05, 30.0).unwrap();
        let (vpd_dry, gpp_dry) =
            canopy_vpd_and_gpp_umol_m2_s(25.0, 20.0, 1200.0, 0.05, 30.0).unwrap();
        assert!(vpd > 1.0 && gpp > 11.0 && vpd_dry > vpd * 2.0 && gpp_dry < gpp * 0.75);
        // Modern high-efficiency turbofan (eta=0.40) forms contrails at warmer cruise T than old jet (eta=0.25)!
        let (_, tcrit_new, pers) =
            aviation_icing_and_contrail_appleman(-52.0, 72.0, 250.0, 0.40).unwrap();
        let (_, tcrit_old, _) =
            aviation_icing_and_contrail_appleman(-52.0, 72.0, 250.0, 0.25).unwrap();
        assert!(tcrit_new > tcrit_old && pers);
        assert!(ionosphere_plasma_freq_and_muf_mhz(f64::NAN, 30.0).is_err());
    }
}
