//! Atmospheric thermodynamics, cloud microphysics, radiative transfer, radar meteorology,
//! and air-quality dispersion primitives (`#![forbid(unsafe_code)]`, 0-ULP reproducible reductions).

use crate::physics::RD_DRY_AIR;
use metml_core::{repro_sum_f64, AxiomError, AxiomResult};
use core::f64::consts::PI;

/// Specific heat of dry air at constant pressure `c_p` in `J / (kg * K)`.
pub const CP_DRY_AIR: f64 = 1004.0;
/// Specific gas constant for water vapor `R_v` in `J / (kg * K)`.
pub const RV_WATER_VAPOR: f64 = 461.5;
/// Ratio of gas constants `epsilon = R_d / R_v`.
pub const EPSILON_RD_RV: f64 = RD_DRY_AIR / RV_WATER_VAPOR;
/// Latent heat of vaporization at 0 C `L_v` in `J / kg`.
pub const LV_VAPORIZATION: f64 = 2.501e6;
/// Standard WMO gravitational acceleration `g` in `m / s^2`.
pub const GRAVITY_G: f64 = 9.80665;
/// Reference surface pressure `p_0` in Pascals (`1000 hPa`).
pub const P0_REF_PA: f64 = 100_000.0;
/// Stefan-Boltzmann constant `sigma` in `W / (m^2 * K^4)`.
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;
/// Dry adiabatic lapse rate `g / c_p` in `K / m`.
pub const DRY_ADIABATIC_LAPSE_RATE: f64 = GRAVITY_G / CP_DRY_AIR;

/// Bolton (1980) saturation vapor pressure `e_s(T)` over liquid water in Pascals (`T` in Kelvin).
#[inline]
pub fn saturation_vapor_pressure_pa(temp_k: f64) -> f64 {
    let tc = temp_k - 273.15;
    611.2 * ((17.67 * tc) / (tc + 243.5)).exp()
}

/// Invert Bolton (1980) formula to recover dewpoint temperature `T_d` in Kelvin from vapor pressure `e` (`Pa`).
#[inline]
pub fn dewpoint_from_vapor_pressure_k(e_pa: f64) -> AxiomResult<f64> {
    if e_pa <= 0.0 || !e_pa.is_finite() {
        return Err(AxiomError::InvalidArgument(
            "vapor pressure must be finite and > 0 Pa".to_string(),
        ));
    }
    let gamma = (e_pa / 611.2).ln();
    let td_c = (243.5 * gamma) / (17.67 - gamma);
    Ok(td_c + 273.15)
}

/// Saturation mixing ratio `r_s(T, p)` in `kg / kg` (`T` in `K`, `p` in `Pa`).
#[inline]
pub fn saturation_mixing_ratio(temp_k: f64, pressure_pa: f64) -> AxiomResult<f64> {
    let es = saturation_vapor_pressure_pa(temp_k);
    if pressure_pa <= es {
        return Err(AxiomError::InvalidArgument(
            "total pressure must exceed saturation vapor pressure".to_string(),
        ));
    }
    Ok(EPSILON_RD_RV * es / (pressure_pa - es))
}

/// Potential temperature `theta = T * (p_0 / p)^(R_d / c_p)` in Kelvin.
#[inline]
pub fn potential_temperature_k(temp_k: f64, pressure_pa: f64) -> f64 {
    let kappa = RD_DRY_AIR / CP_DRY_AIR;
    temp_k * (P0_REF_PA / pressure_pa).powf(kappa)
}

/// Virtual temperature `T_v = T * (1 + 0.608 * r)` in Kelvin (`r` is water vapor mixing ratio in `kg/kg`).
#[inline]
pub fn virtual_temperature_k(temp_k: f64, mixing_ratio: f64) -> f64 {
    temp_k * (1.0 + 0.6078 * mixing_ratio)
}

/// Squared Brunt-Vaisala static stability frequency `N^2 = (g / theta) * (dtheta / dz)` in `s^-2`.
#[inline]
pub fn brunt_vaisala_freq_sq(theta_low_k: f64, theta_high_k: f64, dz_m: f64) -> AxiomResult<f64> {
    if dz_m <= 0.0 || theta_low_k <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "dz_m and theta_low_k must be > 0".to_string(),
        ));
    }
    let theta_mid = 0.5 * (theta_low_k + theta_high_k);
    Ok((GRAVITY_G / theta_mid) * ((theta_high_k - theta_low_k) / dz_m))
}

/// Bolton (1980) Lifting Condensation Level temperature `T_LCL` (`K`), pressure `p_LCL` (`Pa`),
/// and approximate height `z_LCL` (`m` AGL) from surface `(temp_k, dewpoint_k, pressure_pa)`.
pub fn lifting_condensation_level(
    temp_k: f64,
    dewpoint_k: f64,
    pressure_pa: f64,
) -> AxiomResult<(f64, f64, f64)> {
    if dewpoint_k > temp_k + 1e-9 || temp_k <= 100.0 || dewpoint_k <= 100.0 {
        return Err(AxiomError::InvalidArgument(
            "invalid surface (T, Td) for LCL calculation".to_string(),
        ));
    }
    // Bolton (1980) Eq. 15
    let denom = (1.0 / (dewpoint_k - 56.0)) + ((temp_k / dewpoint_k).ln() / 800.0);
    let t_lcl = (1.0 / denom) + 56.0;
    let p_lcl = pressure_pa * (t_lcl / temp_k).powf(CP_DRY_AIR / RD_DRY_AIR);
    let z_lcl = ((temp_k - t_lcl) / DRY_ADIABATIC_LAPSE_RATE).max(0.0);
    Ok((t_lcl, p_lcl, z_lcl))
}

/// Equivalent potential temperature `theta_e` in Kelvin using Bolton (1980) moist invariant.
pub fn equivalent_potential_temperature_k(
    temp_k: f64,
    dewpoint_k: f64,
    pressure_pa: f64,
) -> AxiomResult<f64> {
    let (t_lcl, _, _) = lifting_condensation_level(temp_k, dewpoint_k, pressure_pa)?;
    let e = saturation_vapor_pressure_pa(dewpoint_k);
    let r = EPSILON_RD_RV * e / (pressure_pa - e);
    let theta_dl = temp_k
        * (P0_REF_PA / (pressure_pa - e)).powf(RD_DRY_AIR / CP_DRY_AIR)
        * (temp_k / t_lcl).powf(0.28 * r);
    let exp_term = ((3036.0 / t_lcl - 1.78) * r * (1.0 + 0.448 * r)).exp();
    Ok(theta_dl * exp_term)
}

/// Moist pseudoadiabatic lapse rate `Gamma_m = -dT/dz` in `K / m` at `(temp_k, pressure_pa)`.
pub fn moist_adiabatic_lapse_rate(temp_k: f64, pressure_pa: f64) -> AxiomResult<f64> {
    let rs = saturation_mixing_ratio(temp_k, pressure_pa)?;
    let num = 1.0 + (LV_VAPORIZATION * rs) / (RD_DRY_AIR * temp_k);
    let den = 1.0
        + (LV_VAPORIZATION * LV_VAPORIZATION * rs)
            / (CP_DRY_AIR * RV_WATER_VAPOR * temp_k * temp_k);
    Ok(DRY_ADIABATIC_LAPSE_RATE * (num / den))
}

/// Convective Available Potential Energy (`CAPE >= 0`, `J/kg`) and Convective Inhibition (`CIN <= 0`, `J/kg`)
/// integrated with 106-bit `repro_sum_f64` over a vertical sounding `(z_m, pressure_pa, env_temp_k, env_mixing_ratio)`.
///
/// Uses `<= 20 m` RK2 (midpoint) pseudoadiabatic parcel sub-stepping with log-linear environmental
/// pressure interpolation and locates the true Level of Free Convection (`z_LFC`) at the upward
/// zero-crossing above any low-level capping inversion (fixing the shallow superadiabatic `buoy[0] > 0 -> CIN = 0` bug).
pub fn compute_cape_cin_repro(
    z_m: &[f64],
    pressure_pa: &[f64],
    env_temp_k: &[f64],
    env_mixing_ratio: &[f64],
    parcel_surface_temp_k: f64,
    parcel_surface_dewpoint_k: f64,
) -> AxiomResult<(f64, f64)> {
    let n = z_m.len();
    if n < 3
        || pressure_pa.len() != n
        || env_temp_k.len() != n
        || env_mixing_ratio.len() != n
    {
        return Err(AxiomError::InvalidArgument(
            "sounding arrays must have equal length >= 3".to_string(),
        ));
    }
    for k in 0..n {
        if !z_m[k].is_finite()
            || !pressure_pa[k].is_finite()
            || pressure_pa[k] <= 0.0
            || !env_temp_k[k].is_finite()
            || env_temp_k[k] <= 100.0
            || !env_mixing_ratio[k].is_finite()
            || env_mixing_ratio[k] < 0.0
        {
            return Err(AxiomError::InvalidArgument(
                "invalid thermodynamic value in vertical sounding".to_string(),
            ));
        }
        if k > 0 && (z_m[k] <= z_m[k - 1] || pressure_pa[k] >= pressure_pa[k - 1]) {
            return Err(AxiomError::InvalidArgument(
                "z_m must be strictly increasing and pressure_pa strictly decreasing".to_string(),
            ));
        }
    }

    let (_, _, z_lcl_agl) = lifting_condensation_level(
        parcel_surface_temp_k,
        parcel_surface_dewpoint_k,
        pressure_pa[0],
    )?;
    let z_lcl = z_m[0] + z_lcl_agl;
    let e0 = saturation_vapor_pressure_pa(parcel_surface_dewpoint_k);
    if pressure_pa[0] <= e0 {
        return Err(AxiomError::InvalidArgument(
            "surface pressure must exceed parcel vapor pressure".to_string(),
        ));
    }
    let r0 = EPSILON_RD_RV * e0 / (pressure_pa[0] - e0);

    // Build fine `<= 20 m` sub-stepped vertical mesh incorporating exact `z_lcl` if inside column
    const MAX_DZ_M: f64 = 20.0;
    let mut z_fine = Vec::with_capacity(((z_m[n - 1] - z_m[0]) / MAX_DZ_M) as usize + n + 4);
    let mut p_fine = Vec::new();
    let mut te_fine = Vec::new();
    let mut re_fine = Vec::new();

    z_fine.push(z_m[0]);
    p_fine.push(pressure_pa[0]);
    te_fine.push(env_temp_k[0]);
    re_fine.push(env_mixing_ratio[0]);

    for k in 1..n {
        let z0 = z_m[k - 1];
        let z1 = z_m[k];
        let lnp0 = pressure_pa[k - 1].ln();
        let lnp1 = pressure_pa[k].ln();
        let mut knots = vec![z0];
        if z_lcl > z0 + 1e-6 && z_lcl < z1 - 1e-6 {
            knots.push(z_lcl);
        }
        knots.push(z1);

        for seg in knots.windows(2) {
            let (za, zb) = (seg[0], seg[1]);
            let steps = (((zb - za) / MAX_DZ_M).ceil() as usize).max(1);
            for s in 1..=steps {
                let z = za + (zb - za) * (s as f64) / (steps as f64);
                let frac = ((z - z0) / (z1 - z0)).clamp(0.0, 1.0);
                z_fine.push(z);
                p_fine.push((lnp0 + frac * (lnp1 - lnp0)).exp());
                te_fine.push(env_temp_k[k - 1] + frac * (env_temp_k[k] - env_temp_k[k - 1]));
                re_fine.push(
                    env_mixing_ratio[k - 1]
                        + frac * (env_mixing_ratio[k] - env_mixing_ratio[k - 1]),
                );
            }
        }
    }

    let nf = z_fine.len();
    let mut tp = parcel_surface_temp_k;
    let mut buoy = Vec::with_capacity(nf);
    let tv_p0 = virtual_temperature_k(tp, r0);
    let tv_e0 = virtual_temperature_k(te_fine[0], re_fine[0]);
    buoy.push(GRAVITY_G * (tv_p0 - tv_e0) / tv_e0);

    for i in 1..nf {
        let dz = z_fine[i] - z_fine[i - 1];
        let rp = if z_fine[i] <= z_lcl + 1e-9 {
            tp -= DRY_ADIABATIC_LAPSE_RATE * dz;
            r0
        } else {
            // 2nd-order midpoint (RK2) moist pseudoadiabatic step
            let gm1 = moist_adiabatic_lapse_rate(tp, p_fine[i - 1])?;
            let t_mid = tp - 0.5 * gm1 * dz;
            let p_mid = (p_fine[i - 1] * p_fine[i]).sqrt();
            let gm_mid = moist_adiabatic_lapse_rate(t_mid, p_mid)?;
            tp -= gm_mid * dz;
            saturation_mixing_ratio(tp, p_fine[i])?.min(r0)
        };
        let tv_p = virtual_temperature_k(tp, rp);
        let tv_e = virtual_temperature_k(te_fine[i], re_fine[i]);
        buoy.push(GRAVITY_G * (tv_p - tv_e) / tv_e);
    }

    // Locate deep convective CAPE intervals (`buoy > 0` extending above `z_lcl`).
    // Distinguishes a shallow superadiabatic surface skin (`0..~200 m`) from the true LFC above a cap!
    let mut pos_layers: Vec<(usize, usize, f64)> = Vec::new();
    let mut idx = 0usize;
    while idx < nf {
        if buoy[idx] > 0.0 {
            let start = idx;
            let mut energy = 0.0;
            while idx + 1 < nf && buoy[idx + 1] > 0.0 {
                let dz = z_fine[idx + 1] - z_fine[idx];
                energy += 0.5 * (buoy[idx] + buoy[idx + 1]) * dz;
                idx += 1;
            }
            pos_layers.push((start, idx, energy));
        }
        idx += 1;
    }

    let deep_layers: Vec<(usize, usize, f64)> = pos_layers
        .into_iter()
        .filter(|&(_, end_i, e)| z_fine[end_i] > z_lcl && e > 1.0)
        .collect();
    if deep_layers.is_empty() {
        return Ok((0.0, 0.0));
    }

    // True LFC is the base of the primary deep convective layer above any low-level inhibition cap;
    // EL is the top of the highest deep positive-buoyancy layer.
    let lfc_idx = deep_layers[0].0;
    let el_idx = deep_layers.last().unwrap().1;

    let mut cape_terms = Vec::with_capacity(el_idx.saturating_sub(lfc_idx) + 2);
    let mut cin_terms = Vec::with_capacity(lfc_idx + 2);

    // Integrate CIN (< 0) over all negative-buoyancy segments from surface `0` up to `lfc_idx`
    for i in 1..=lfc_idx {
        let dz = z_fine[i] - z_fine[i - 1];
        let b0 = buoy[i - 1];
        let b1 = buoy[i];
        if b0 <= 0.0 && b1 <= 0.0 {
            cin_terms.push(0.5 * (b0 + b1) * dz);
        } else if b0 < 0.0 && b1 > 0.0 {
            let dz_neg = dz * (-b0 / (b1 - b0));
            cin_terms.push(0.5 * b0 * dz_neg);
            let dz_pos = dz - dz_neg;
            if i == lfc_idx {
                cape_terms.push(0.5 * b1 * dz_pos);
            }
        } else if b0 > 0.0 && b1 < 0.0 {
            let dz_neg = dz * (-b1 / (b0 - b1));
            cin_terms.push(0.5 * b1 * dz_neg);
        }
    }

    // Integrate CAPE (> 0) between `lfc_idx` and `el_idx` (including exact EL zero-crossing tail)
    for i in (lfc_idx + 1)..=el_idx {
        let dz = z_fine[i] - z_fine[i - 1];
        let b0 = buoy[i - 1];
        let b1 = buoy[i];
        if b0 >= 0.0 && b1 >= 0.0 {
            cape_terms.push(0.5 * (b0 + b1) * dz);
        } else if b0 < 0.0 && b1 > 0.0 {
            let dz_pos = dz * (b1 / (b1 - b0));
            cape_terms.push(0.5 * b1 * dz_pos);
        } else if b0 > 0.0 && b1 < 0.0 {
            let dz_pos = dz * (b0 / (b0 - b1));
            cape_terms.push(0.5 * b0 * dz_pos);
        }
    }
    if el_idx + 1 < nf && buoy[el_idx] > 0.0 && buoy[el_idx + 1] < 0.0 {
        let b0 = buoy[el_idx];
        let b1 = buoy[el_idx + 1];
        let dz = z_fine[el_idx + 1] - z_fine[el_idx];
        let dz_pos = dz * (b0 / (b0 - b1));
        cape_terms.push(0.5 * b0 * dz_pos);
    }

    Ok((repro_sum_f64(&cape_terms), repro_sum_f64(&cin_terms)))
}

/// Hypsometric thickness `Delta Z` in meters between `p_bottom_pa` and `p_top_pa` (`p_bottom > p_top`).
#[inline]
pub fn hypsometric_thickness_m(
    p_bottom_pa: f64,
    p_top_pa: f64,
    mean_virtual_temp_k: f64,
) -> AxiomResult<f64> {
    if p_bottom_pa <= p_top_pa || p_top_pa <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "p_bottom_pa must exceed p_top_pa > 0".to_string(),
        ));
    }
    Ok((RD_DRY_AIR * mean_virtual_temp_k / GRAVITY_G) * (p_bottom_pa / p_top_pa).ln())
}

/// Isobaric psychrometric wet-bulb temperature `T_w` in Kelvin solved via Newton-Raphson.
pub fn wet_bulb_temperature_k(
    temp_k: f64,
    dewpoint_k: f64,
    pressure_pa: f64,
) -> AxiomResult<f64> {
    if dewpoint_k > temp_k + 1e-9 {
        return Err(AxiomError::InvalidArgument(
            "dewpoint cannot exceed dry-bulb temperature".to_string(),
        ));
    }
    let e = saturation_vapor_pressure_pa(dewpoint_k);
    let psychro = (CP_DRY_AIR * pressure_pa) / (EPSILON_RD_RV * LV_VAPORIZATION);
    let mut tw = 0.5 * (temp_k + dewpoint_k);
    for _ in 0..25 {
        let es_tw = saturation_vapor_pressure_pa(tw);
        let tc = tw - 273.15;
        let des_dt = es_tw * (17.67 * 243.5) / ((tc + 243.5) * (tc + 243.5));
        let f = (es_tw - e) + psychro * (tw - temp_k);
        let df = des_dt + psychro;
        let step = f / df;
        tw -= step;
        if step.abs() < 1e-10 {
            break;
        }
    }
    Ok(tw)
}

/// Kessler (1969) warm-rain microphysics tendencies `(dq_c/dt, dq_r/dt)` in `(kg/kg)/s`
/// from autoconversion + rain accretion of cloud water (`q_c`, `q_r` in `kg/kg`).
pub fn kessler_warm_rain_tendency(
    qc: f64,
    qr: f64,
    qc_threshold: f64,
    k_autoconv: f64,
    k_accretion: f64,
) -> (f64, f64) {
    let autoconv = if qc > qc_threshold {
        k_autoconv * (qc - qc_threshold)
    } else {
        0.0
    };
    let accretion = if qc > 0.0 && qr > 0.0 {
        k_accretion * qc * qr.powf(0.875)
    } else {
        0.0
    };
    let rate = (autoconv + accretion).min(qc.max(0.0));
    (-rate, rate)
}

/// Zero-dimensional Energy Balance Climate Model equilibrium temperature `T_eq` (`K`)
/// solving `(1 - alpha) * S_0 / 4 + delta_forcing = epsilon_ir * sigma * T^4`.
pub fn zero_dim_ebm_equilibrium_temp_k(
    solar_constant_wm2: f64,
    planetary_albedo: f64,
    ir_emissivity: f64,
    radiative_forcing_wm2: f64,
) -> AxiomResult<f64> {
    let absorbed = 0.25 * solar_constant_wm2 * (1.0 - planetary_albedo) + radiative_forcing_wm2;
    if absorbed <= 0.0 || ir_emissivity <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "absorbed flux and IR emissivity must be > 0".to_string(),
        ));
    }
    Ok((absorbed / (ir_emissivity * STEFAN_BOLTZMANN)).powf(0.25))
}

/// Inverse Planck function returning satellite infrared brightness temperature `T_b` in Kelvin
/// from spectral radiance `radiance_w_m2_sr_m` (`W / (m^2 * sr * m)`) at wavelength `wavelength_m` (`m`).
pub fn planck_brightness_temperature_k(
    wavelength_m: f64,
    radiance_w_m2_sr_m: f64,
) -> AxiomResult<f64> {
    if wavelength_m <= 0.0 || radiance_w_m2_sr_m <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "wavelength and spectral radiance must be > 0".to_string(),
        ));
    }
    const H_PLANCK: f64 = 6.626_070_15e-34;
    const C_LIGHT: f64 = 2.997_924_58e8;
    const K_BOLTZ: f64 = 1.380_649e-23;
    let c1 = 2.0 * H_PLANCK * C_LIGHT * C_LIGHT;
    let c2 = (H_PLANCK * C_LIGHT) / K_BOLTZ;
    let denom = (1.0 + c1 / (wavelength_m.powi(5) * radiance_w_m2_sr_m)).ln();
    Ok(c2 / (wavelength_m * denom))
}

/// Weather radar Marshall-Palmer reflectivity-to-rain-rate conversion (`dBZ -> mm/hr`),
/// inverting `Z = a * R^b` where `Z = 10^(dBZ / 10)` (`a = 200`, `b = 1.6` for stratiform rain).
#[inline]
pub fn radar_dbz_to_rain_rate_mmhr(dbz: f64, coeff_a: f64, exp_b: f64) -> f64 {
    let z_linear = 10.0f64.powf(dbz / 10.0);
    (z_linear / coeff_a).powf(1.0 / exp_b)
}

/// Steady-state Pasquill-Gifford Gaussian Plume concentration `C(x, y, z)` in `kg / m^3`
/// with ground reflection at `z = 0` for stack emission `q_kg_s` (`kg/s`) at effective height `h_eff_m`.
pub fn gaussian_plume_concentration(
    receptor_xyz_m: (f64, f64, f64),
    q_kg_s: f64,
    wind_u_ms: f64,
    h_eff_m: f64,
    sigma_y_m: f64,
    sigma_z_m: f64,
) -> AxiomResult<f64> {
    let (x_m, y_m, z_m) = receptor_xyz_m;
    if x_m <= 0.0 || wind_u_ms <= 0.0 || sigma_y_m <= 0.0 || sigma_z_m <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "downwind x, wind speed, and dispersion sigmas must be > 0".to_string(),
        ));
    }
    let norm = q_kg_s / (2.0 * PI * wind_u_ms * sigma_y_m * sigma_z_m);
    let cross = (-0.5 * (y_m / sigma_y_m).powi(2)).exp();
    let vert = (-0.5 * ((z_m - h_eff_m) / sigma_z_m).powi(2)).exp()
        + (-0.5 * ((z_m + h_eff_m) / sigma_z_m).powi(2)).exp();
    Ok(norm * cross * vert)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cape_cin_recovers_negative_cin_despite_superadiabatic_surface_skin() {
        let z = [
            0.0, 500.0, 1000.0, 1500.0, 3000.0, 5000.0, 7000.0, 9000.0, 11_000.0, 13_000.0,
        ];
        let p = [
            100_000.0, 94_500.0, 89_500.0, 84_500.0, 70_000.0, 54_000.0, 41_000.0, 30_000.0,
            22_000.0, 16_000.0,
        ];
        // Parcel at surface (303.0 K) is +1.0 K warmer than env (302.0 K), so buoy[0] > 0,
        // but encounters a strong 1 km capping inversion (env 296.8 K) before LFC!
        let t_env = [
            302.0, 298.5, 296.8, 292.5, 281.0, 266.0, 250.0, 233.0, 218.0, 216.0,
        ];
        let r_env = [
            0.017, 0.014, 0.011, 0.009, 0.005, 0.002, 0.0008, 0.0002, 0.00005, 0.00001,
        ];
        let (cape, cin) = compute_cape_cin_repro(&z, &p, &t_env, &r_env, 303.0, 296.5).unwrap();
        assert!(cape > 1500.0, "expected strong CAPE > 1500 J/kg, got {cape}");
        assert!(
            cin < -15.0,
            "capping inversion must yield negative CIN < -15 J/kg (not 0.0!), got {cin}"
        );
    }
}

