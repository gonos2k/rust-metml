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
///
/// Guards against Bolton's `29.65 K` (`T_c = -243.5 C`) pole: returns `NaN` for non-finite or `< 0 K`
/// temperatures and `0.0` for cryogenic temperatures `< 50.0 K`.
#[inline]
pub fn saturation_vapor_pressure_pa(temp_k: f64) -> f64 {
    if !temp_k.is_finite() || temp_k < 0.0 {
        return f64::NAN;
    }
    if temp_k < 50.0 {
        return 0.0;
    }
    let tc = temp_k - 273.15;
    611.2 * (17.67 * (tc / (tc + 243.5))).exp()
}

/// Invert Bolton (1980) formula to recover dewpoint temperature `T_d` in Kelvin from vapor pressure `e` (`Pa`).
#[inline]
pub fn dewpoint_from_vapor_pressure_k(e_pa: f64) -> AxiomResult<f64> {
    if !e_pa.is_finite() || e_pa <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "vapor pressure must be finite and > 0 Pa".to_string(),
        ));
    }
    let gamma = (e_pa / 611.2).ln();
    let denom = 17.67 - gamma;
    if !gamma.is_finite() || !denom.is_finite() || denom <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "vapor pressure exceeds Bolton liquid-water inversion domain".to_string(),
        ));
    }
    let td_k = (243.5 * gamma) / denom + 273.15;
    if !td_k.is_finite() || td_k < 50.0 {
        return Err(AxiomError::InvalidArgument(
            "inverted dewpoint outside valid >= 50 K Bolton domain".to_string(),
        ));
    }
    Ok(td_k)
}

/// Saturation mixing ratio `r_s(T, p)` in `kg / kg` (`T` in `K`, `p` in `Pa`).
#[inline]
pub fn saturation_mixing_ratio(temp_k: f64, pressure_pa: f64) -> AxiomResult<f64> {
    if !temp_k.is_finite() || temp_k < 50.0 || !pressure_pa.is_finite() || pressure_pa <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "saturation_mixing_ratio requires finite temp_k >= 50 K and pressure_pa > 0".to_string(),
        ));
    }
    let es = saturation_vapor_pressure_pa(temp_k);
    if !es.is_finite() || pressure_pa <= es {
        return Err(AxiomError::InvalidArgument(
            "total pressure must exceed saturation vapor pressure".to_string(),
        ));
    }
    let rs = EPSILON_RD_RV * es / (pressure_pa - es);
    if !rs.is_finite() || rs < 0.0 {
        return Err(AxiomError::InvalidArgument(
            "non-finite saturation mixing ratio".to_string(),
        ));
    }
    Ok(rs)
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
    if !theta_low_k.is_finite()
        || !theta_high_k.is_finite()
        || !dz_m.is_finite()
        || dz_m <= 0.0
        || theta_low_k <= 0.0
        || theta_high_k <= 0.0
    {
        return Err(AxiomError::InvalidArgument(
            "dz_m, theta_low_k, and theta_high_k must be finite and > 0".to_string(),
        ));
    }
    let theta_mid = 0.5 * theta_low_k + 0.5 * theta_high_k;
    let n2 = (GRAVITY_G / theta_mid) * ((theta_high_k - theta_low_k) / dz_m);
    if !n2.is_finite() {
        return Err(AxiomError::InvalidArgument(
            "non-finite Brunt-Vaisala N^2".to_string(),
        ));
    }
    Ok(n2)
}

/// Bolton (1980) Lifting Condensation Level temperature `T_LCL` (`K`), pressure `p_LCL` (`Pa`),
/// and approximate height `z_LCL` (`m` AGL) from surface `(temp_k, dewpoint_k, pressure_pa)`.
pub fn lifting_condensation_level(
    temp_k: f64,
    dewpoint_k: f64,
    pressure_pa: f64,
) -> AxiomResult<(f64, f64, f64)> {
    if !temp_k.is_finite()
        || !dewpoint_k.is_finite()
        || !pressure_pa.is_finite()
        || pressure_pa <= 0.0
        || dewpoint_k > temp_k + 1e-9
        || temp_k <= 100.0
        || dewpoint_k <= 100.0
    {
        return Err(AxiomError::InvalidArgument(
            "invalid surface (T, Td, p) for LCL calculation".to_string(),
        ));
    }
    // Bolton (1980) Eq. 15
    let denom = (1.0 / (dewpoint_k - 56.0)) + ((temp_k / dewpoint_k).ln() / 800.0);
    if !denom.is_finite() || denom <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "degenerate LCL denominator".to_string(),
        ));
    }
    let t_lcl = (1.0 / denom) + 56.0;
    let p_lcl = pressure_pa * (t_lcl / temp_k).powf(CP_DRY_AIR / RD_DRY_AIR);
    let z_lcl = if temp_k > t_lcl {
        (temp_k - t_lcl) / DRY_ADIABATIC_LAPSE_RATE
    } else {
        0.0
    };
    if !t_lcl.is_finite() || t_lcl <= 0.0 || !p_lcl.is_finite() || p_lcl <= 0.0 || !z_lcl.is_finite()
    {
        return Err(AxiomError::InvalidArgument(
            "non-finite LCL state".to_string(),
        ));
    }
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
    if !e.is_finite() || pressure_pa <= e {
        return Err(AxiomError::InvalidArgument(
            "pressure_pa must exceed vapor pressure e in equivalent_potential_temperature_k"
                .to_string(),
        ));
    }
    let r = EPSILON_RD_RV * e / (pressure_pa - e);
    let theta_dl = temp_k
        * (P0_REF_PA / (pressure_pa - e)).powf(RD_DRY_AIR / CP_DRY_AIR)
        * (temp_k / t_lcl).powf(0.28 * r);
    let exp_term = ((3036.0 / t_lcl - 1.78) * r * (1.0 + 0.448 * r)).exp();
    let theta_e = theta_dl * exp_term;
    if !theta_e.is_finite() || theta_e <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "non-finite equivalent potential temperature".to_string(),
        ));
    }
    Ok(theta_e)
}

/// Moist pseudoadiabatic lapse rate `Gamma_m = -dT/dz` in `K / m` at `(temp_k, pressure_pa)`.
pub fn moist_adiabatic_lapse_rate(temp_k: f64, pressure_pa: f64) -> AxiomResult<f64> {
    let rs = saturation_mixing_ratio(temp_k, pressure_pa)?;
    let num = 1.0 + (LV_VAPORIZATION * rs) / (RD_DRY_AIR * temp_k);
    let den = 1.0
        + (LV_VAPORIZATION * LV_VAPORIZATION * rs)
            / (CP_DRY_AIR * RV_WATER_VAPOR * temp_k * temp_k);
    if !num.is_finite() || !den.is_finite() || den <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "non-finite moist adiabatic lapse rate terms".to_string(),
        ));
    }
    let gamma_m = DRY_ADIABATIC_LAPSE_RATE * (num / den);
    if !gamma_m.is_finite() || gamma_m <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "non-finite moist adiabatic lapse rate".to_string(),
        ));
    }
    Ok(gamma_m)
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
        || !parcel_surface_temp_k.is_finite()
        || !parcel_surface_dewpoint_k.is_finite()
    {
        return Err(AxiomError::InvalidArgument(
            "sounding arrays must have equal length >= 3 and finite surface parcel state".to_string(),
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
    let total_span = z_m[n - 1] - z_m[0];
    if !total_span.is_finite() || total_span <= 0.0 || total_span > 200_000.0 {
        return Err(AxiomError::InvalidArgument(
            "sounding vertical depth must lie in (0, 200_000] m".to_string(),
        ));
    }

    let (_, _, z_lcl_agl) = lifting_condensation_level(
        parcel_surface_temp_k,
        parcel_surface_dewpoint_k,
        pressure_pa[0],
    )?;
    let z_lcl = z_m[0] + z_lcl_agl;
    let e0 = saturation_vapor_pressure_pa(parcel_surface_dewpoint_k);
    if !e0.is_finite() || pressure_pa[0] <= e0 {
        return Err(AxiomError::InvalidArgument(
            "surface pressure must exceed parcel vapor pressure".to_string(),
        ));
    }
    let r0 = EPSILON_RD_RV * e0 / (pressure_pa[0] - e0);

    // Build fine `<= 20 m` sub-stepped vertical mesh incorporating exact `z_lcl` if inside column
    const MAX_DZ_M: f64 = 20.0;
    let mut z_fine = Vec::with_capacity((total_span / MAX_DZ_M) as usize + n + 4);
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

    let cape = repro_sum_f64(&cape_terms);
    let cin = repro_sum_f64(&cin_terms);
    if !cape.is_finite() || !cin.is_finite() {
        return Err(AxiomError::InvalidArgument(
            "non-finite CAPE/CIN integral".to_string(),
        ));
    }
    Ok((cape, cin))
}

/// Hypsometric thickness `Delta Z` in meters between `p_bottom_pa` and `p_top_pa` (`p_bottom > p_top`).
#[inline]
pub fn hypsometric_thickness_m(
    p_bottom_pa: f64,
    p_top_pa: f64,
    mean_virtual_temp_k: f64,
) -> AxiomResult<f64> {
    if !p_bottom_pa.is_finite()
        || !p_top_pa.is_finite()
        || !mean_virtual_temp_k.is_finite()
        || mean_virtual_temp_k <= 0.0
        || p_bottom_pa <= p_top_pa
        || p_top_pa <= 0.0
    {
        return Err(AxiomError::InvalidArgument(
            "p_bottom_pa > p_top_pa > 0 and mean_virtual_temp_k > 0 must be finite".to_string(),
        ));
    }
    let dz = (RD_DRY_AIR * mean_virtual_temp_k / GRAVITY_G) * (p_bottom_pa / p_top_pa).ln();
    if !dz.is_finite() {
        return Err(AxiomError::InvalidArgument(
            "non-finite hypsometric thickness".to_string(),
        ));
    }
    Ok(dz)
}

/// Isobaric psychrometric wet-bulb temperature `T_w` in Kelvin solved via Newton-Raphson.
pub fn wet_bulb_temperature_k(
    temp_k: f64,
    dewpoint_k: f64,
    pressure_pa: f64,
) -> AxiomResult<f64> {
    if !temp_k.is_finite()
        || !dewpoint_k.is_finite()
        || !pressure_pa.is_finite()
        || temp_k < 50.0
        || dewpoint_k < 50.0
        || pressure_pa <= 0.0
        || dewpoint_k > temp_k + 1e-9
    {
        return Err(AxiomError::InvalidArgument(
            "wet_bulb_temperature_k requires finite T >= Td >= 50 K and pressure_pa > 0".to_string(),
        ));
    }
    let e = saturation_vapor_pressure_pa(dewpoint_k);
    let psychro = (CP_DRY_AIR * pressure_pa) / (EPSILON_RD_RV * LV_VAPORIZATION);
    if !e.is_finite() || !psychro.is_finite() || psychro <= 0.0 || pressure_pa <= e {
        return Err(AxiomError::InvalidArgument(
            "invalid psychrometric domain in wet_bulb_temperature_k".to_string(),
        ));
    }
    let lo = dewpoint_k.min(temp_k);
    let hi = temp_k;
    let mut tw = 0.5 * temp_k + 0.5 * dewpoint_k;
    for _ in 0..25 {
        let es_tw = saturation_vapor_pressure_pa(tw);
        let tc = tw - 273.15;
        let denom = tc + 243.5;
        let des_dt = es_tw * (17.67 * 243.5) / (denom * denom);
        let f = (es_tw - e) + psychro * (tw - temp_k);
        let df = des_dt + psychro;
        if !f.is_finite() || !df.is_finite() || df <= 0.0 {
            return Err(AxiomError::InvalidArgument(
                "wet_bulb_temperature_k Newton iteration diverged".to_string(),
            ));
        }
        let step = f / df;
        tw = (tw - step).clamp(lo, hi);
        if step.abs() < 1e-10 {
            break;
        }
    }
    if !tw.is_finite() {
        return Err(AxiomError::InvalidArgument(
            "non-finite wet-bulb temperature".to_string(),
        ));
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
    if !solar_constant_wm2.is_finite()
        || !planetary_albedo.is_finite()
        || !ir_emissivity.is_finite()
        || !radiative_forcing_wm2.is_finite()
    {
        return Err(AxiomError::InvalidArgument(
            "zero_dim_ebm_equilibrium_temp_k inputs must be finite".to_string(),
        ));
    }
    let absorbed = 0.25 * solar_constant_wm2 * (1.0 - planetary_albedo) + radiative_forcing_wm2;
    if !absorbed.is_finite() || absorbed <= 0.0 || ir_emissivity <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "absorbed flux and IR emissivity must be finite and > 0".to_string(),
        ));
    }
    let denom = ir_emissivity * STEFAN_BOLTZMANN;
    if !denom.is_finite() || denom <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "invalid Stefan-Boltzmann denominator".to_string(),
        ));
    }
    let t_eq = (absorbed / denom).powf(0.25);
    if !t_eq.is_finite() || t_eq <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "non-finite equilibrium temperature".to_string(),
        ));
    }
    Ok(t_eq)
}

/// Inverse Planck function returning satellite infrared brightness temperature `T_b` in Kelvin
/// from spectral radiance `radiance_w_m2_sr_m` (`W / (m^2 * sr * m)`) at wavelength `wavelength_m` (`m`).
pub fn planck_brightness_temperature_k(
    wavelength_m: f64,
    radiance_w_m2_sr_m: f64,
) -> AxiomResult<f64> {
    if !wavelength_m.is_finite()
        || !radiance_w_m2_sr_m.is_finite()
        || wavelength_m <= 0.0
        || radiance_w_m2_sr_m <= 0.0
    {
        return Err(AxiomError::InvalidArgument(
            "wavelength and spectral radiance must be finite and > 0".to_string(),
        ));
    }
    const H_PLANCK: f64 = 6.626_070_15e-34;
    const C_LIGHT: f64 = 2.997_924_58e8;
    const K_BOLTZ: f64 = 1.380_649e-23;
    let c1 = 2.0 * H_PLANCK * C_LIGHT * C_LIGHT;
    let c2 = (H_PLANCK * C_LIGHT) / K_BOLTZ;
    let wl5 = wavelength_m.powi(5);
    let prod = if wl5.is_finite() && wl5 >= f64::MIN_POSITIVE {
        wl5 * radiance_w_m2_sr_m
    } else {
        0.0
    };
    let denom = if prod.is_finite() && prod >= f64::MIN_POSITIVE {
        let ratio = c1 / prod;
        if ratio.is_finite() && ratio >= f64::MIN_POSITIVE {
            ratio.ln_1p()
        } else {
            let log_ratio = c1.ln() - 5.0 * wavelength_m.ln() - radiance_w_m2_sr_m.ln();
            if !log_ratio.is_finite() {
                return Err(AxiomError::InvalidArgument(
                    "Planck inverse log_ratio overflow".to_string(),
                ));
            }
            if log_ratio > 40.0 {
                log_ratio
            } else if log_ratio < -40.0 {
                log_ratio.exp()
            } else {
                log_ratio.exp().ln_1p()
            }
        }
    } else {
        let log_ratio = c1.ln() - 5.0 * wavelength_m.ln() - radiance_w_m2_sr_m.ln();
        if !log_ratio.is_finite() {
            return Err(AxiomError::InvalidArgument(
                "Planck inverse log_ratio overflow".to_string(),
            ));
        }
        if log_ratio > 40.0 {
            log_ratio
        } else if log_ratio < -40.0 {
            log_ratio.exp()
        } else {
            log_ratio.exp().ln_1p()
        }
    };
    if !denom.is_finite() || denom <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "Planck inverse logarithm degenerate".to_string(),
        ));
    }
    let tb = (c2 / wavelength_m) / denom;
    if !tb.is_finite() || tb <= 0.0 {
        return Err(AxiomError::InvalidArgument(
            "non-finite Planck brightness temperature".to_string(),
        ));
    }
    Ok(tb)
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
    if !x_m.is_finite()
        || !y_m.is_finite()
        || !z_m.is_finite()
        || !q_kg_s.is_finite()
        || !wind_u_ms.is_finite()
        || !h_eff_m.is_finite()
        || !sigma_y_m.is_finite()
        || !sigma_z_m.is_finite()
        || x_m <= 0.0
        || wind_u_ms <= 0.0
        || sigma_y_m <= 0.0
        || sigma_z_m <= 0.0
        || q_kg_s < 0.0
        || z_m < 0.0
        || h_eff_m < 0.0
    {
        return Err(AxiomError::InvalidArgument(
            "gaussian_plume_concentration requires finite x,u,sigma > 0 and Q,z,H >= 0".to_string(),
        ));
    }
    if q_kg_s == 0.0 {
        return Ok(0.0);
    }
    let log_pre =
        q_kg_s.ln() - (2.0 * PI).ln() - wind_u_ms.ln() - sigma_y_m.ln() - sigma_z_m.ln();
    if !log_pre.is_finite() {
        return Err(AxiomError::InvalidArgument(
            "gaussian_plume_concentration prefactor overflow".to_string(),
        ));
    }
    let half_y2 = if y_m == 0.0 {
        0.0
    } else {
        let log_yr = y_m.abs().ln() - sigma_y_m.ln();
        if log_yr > 20.0 {
            return Ok(0.0);
        }
        0.5 * (2.0 * log_yr).exp()
    };
    let eval_term = |dz: f64| -> AxiomResult<f64> {
        let half_z2 = if dz == 0.0 {
            0.0
        } else {
            let log_zr = dz.abs().ln() - sigma_z_m.ln();
            if log_zr > 20.0 {
                return Ok(0.0);
            }
            0.5 * (2.0 * log_zr).exp()
        };
        let log_t = log_pre - half_y2 - half_z2;
        if log_t < -745.0 {
            Ok(0.0)
        } else if log_t > f64::MAX.ln() {
            Err(AxiomError::InvalidArgument(
                "gaussian_plume_concentration overflow".to_string(),
            ))
        } else {
            Ok(log_t.exp())
        }
    };
    let conc = eval_term(z_m - h_eff_m)? + eval_term(z_m + h_eff_m)?;
    if !conc.is_finite() || conc < 0.0 {
        return Err(AxiomError::InvalidArgument(
            "gaussian_plume_concentration non-finite concentration".to_string(),
        ));
    }
    Ok(conc)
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

    #[test]
    fn adversarial_thermo_bolton_pole_nan_and_ln1p_guards() {
        // Bolton 29.65 K pole: T = 20 K must never explode to ~10^201 Pa!
        assert_eq!(saturation_vapor_pressure_pa(20.0), 0.0);
        assert!(saturation_vapor_pressure_pa(f64::NAN).is_nan());
        assert!(saturation_vapor_pressure_pa(-5.0).is_nan());
        assert!(saturation_mixing_ratio(20.0, 100_000.0).is_err());
        assert!(saturation_mixing_ratio(f64::NAN, 100_000.0).is_err());
        assert!(saturation_mixing_ratio(290.0, f64::NAN).is_err());

        // Brunt-Vaisala, LCL, theta_e, moist lapse rate, hypsometric, wet-bulb, EBM, Planck, plume
        assert!(brunt_vaisala_freq_sq(300.0, -10.0, 1000.0).is_err());
        assert!(brunt_vaisala_freq_sq(300.0, f64::NAN, 1000.0).is_err());
        assert!(lifting_condensation_level(300.0, 290.0, 0.0).is_err());
        assert!(lifting_condensation_level(300.0, 290.0, -100.0).is_err());
        assert!(lifting_condensation_level(f64::NAN, 290.0, 100_000.0).is_err());
        // Pressure below vapor pressure must return Err instead of NaN from negative.powf()
        assert!(equivalent_potential_temperature_k(310.0, 308.0, 1000.0).is_err());
        assert!(moist_adiabatic_lapse_rate(20.0, 100_000.0).is_err());
        assert!(hypsometric_thickness_m(100_000.0, 50_000.0, f64::NAN).is_err());
        assert!(hypsometric_thickness_m(100_000.0, 50_000.0, -250.0).is_err());
        assert!(wet_bulb_temperature_k(f64::NAN, 290.0, 100_000.0).is_err());
        assert!(wet_bulb_temperature_k(20.0, 15.0, 100_000.0).is_err());
        assert!(zero_dim_ebm_equilibrium_temp_k(f64::NAN, 0.3, 0.6, 0.0).is_err());

        // Rayleigh-Jeans high-radiance / long-wavelength Planck inversion requires ln_1p
        let tb_rj = planck_brightness_temperature_k(1.0e-2, 1.0e20).unwrap();
        assert!(tb_rj.is_finite() && tb_rj > 0.0);
        assert!(planck_brightness_temperature_k(f64::NAN, 1.0e6).is_err());

        // Gaussian plume log-space underflow & NaN guard
        assert_eq!(
            gaussian_plume_concentration((10.0, 0.0, 0.0), 1.0, 4.0, 50.0, 1.0e-150, 1.0e-150)
                .unwrap(),
            0.0
        );
        assert!(
            gaussian_plume_concentration((10.0, f64::NAN, 0.0), 1.0, 4.0, 50.0, 10.0, 10.0)
                .is_err()
        );
    }
}

