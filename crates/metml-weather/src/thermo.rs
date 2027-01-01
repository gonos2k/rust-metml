//! Atmospheric thermodynamics, cloud microphysics, radiative transfer, radar meteorology,
//! and air-quality dispersion primitives (`#![forbid(unsafe_code)]`, 0-ULP reproducible reductions).

use crate::physics::RD_DRY_AIR;
use axiom_core::{repro_sum_f64, AxiomError, AxiomResult};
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
/// integrated with 0-ULP `repro_sum_f64` over a vertical sounding `(z_m, pressure_pa, env_temp_k, env_mixing_ratio)`.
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
    let (_, _, z_lcl_agl) = lifting_condensation_level(
        parcel_surface_temp_k,
        parcel_surface_dewpoint_k,
        pressure_pa[0],
    )?;
    let z_lcl = z_m[0] + z_lcl_agl;
    let e0 = saturation_vapor_pressure_pa(parcel_surface_dewpoint_k);
    let r0 = EPSILON_RD_RV * e0 / (pressure_pa[0] - e0);

    let mut parcel_t = vec![0.0f64; n];
    let mut parcel_r = vec![0.0f64; n];
    parcel_t[0] = parcel_surface_temp_k;
    parcel_r[0] = r0;

    for k in 1..n {
        let dz = z_m[k] - z_m[k - 1];
        if dz <= 0.0 {
            return Err(AxiomError::InvalidArgument(
                "z_m must be strictly increasing".to_string(),
            ));
        }
        if z_m[k] <= z_lcl {
            parcel_t[k] = parcel_t[k - 1] - DRY_ADIABATIC_LAPSE_RATE * dz;
            parcel_r[k] = r0;
        } else if z_m[k - 1] < z_lcl {
            let dz_dry = z_lcl - z_m[k - 1];
            let t_at_lcl = parcel_t[k - 1] - DRY_ADIABATIC_LAPSE_RATE * dz_dry;
            let dz_moist = z_m[k] - z_lcl;
            let gm = moist_adiabatic_lapse_rate(t_at_lcl, 0.5 * (pressure_pa[k - 1] + pressure_pa[k]))?;
            parcel_t[k] = t_at_lcl - gm * dz_moist;
            parcel_r[k] = saturation_mixing_ratio(parcel_t[k], pressure_pa[k])?.min(r0);
        } else {
            let gm = moist_adiabatic_lapse_rate(parcel_t[k - 1], pressure_pa[k - 1])?;
            parcel_t[k] = parcel_t[k - 1] - gm * dz;
            parcel_r[k] = saturation_mixing_ratio(parcel_t[k], pressure_pa[k])?.min(r0);
        }
    }

    let mut buoy = vec![0.0f64; n];
    for k in 0..n {
        let tv_p = virtual_temperature_k(parcel_t[k], parcel_r[k]);
        let tv_e = virtual_temperature_k(env_temp_k[k], env_mixing_ratio[k]);
        buoy[k] = GRAVITY_G * (tv_p - tv_e) / tv_e;
    }

    // Locate first Level of Free Convection (positive buoyancy above surface layer)
    let lfc_idx = buoy.iter().position(|&b| b > 0.0).unwrap_or(n);
    let mut cape_terms = Vec::with_capacity(n);
    let mut cin_terms = Vec::with_capacity(n);
    for k in 1..n {
        let dz = z_m[k] - z_m[k - 1];
        let b_mid = 0.5 * (buoy[k - 1] + buoy[k]);
        if b_mid > 0.0 {
            cape_terms.push(b_mid * dz);
        } else if k <= lfc_idx {
            cin_terms.push(b_mid * dz);
        }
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
