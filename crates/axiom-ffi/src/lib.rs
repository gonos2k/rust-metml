//! `axiom-ffi` (Layer 5): Panic-Firewalled C99 ABI for C, Python (`ctypes`), and Fortran (`iso_c_binding`).
//!
//! Strictly whitelisted `unsafe` boundary file. Every exported `extern "C"` symbol catches panics
//! across the FFI boundary and returns explicit `i32` status codes.

use axiom_core::repro_sum_f64;
use axiom_hal::{active_simd_isa, matmul_f32};
use axiom_tensor::{Tensor, Unchecked};
use core::ffi::c_char;
use core::panic::AssertUnwindSafe;
use metml_weather::{
    area_weighted_rmse_repro, rossby_haurwitz_wave, LatLonGrid, SphericalHarmonics,
};

pub const AXIOM_OK: i32 = 0;
pub const AXIOM_ERR_INVALID_ARG: i32 = -1;
pub const AXIOM_ERR_NON_FINITE: i32 = -2;
pub const AXIOM_ERR_PANIC: i32 = -99;

fn panic_firewall(f: impl FnOnce() -> i32) -> i32 {
    std::panic::catch_unwind(AssertUnwindSafe(f)).unwrap_or(AXIOM_ERR_PANIC)
}

/// Return packed ABI version `(major << 16) | (minor << 8) | patch` (`0x0000_0200` for v0.2.0).
#[no_mangle]
pub extern "C" fn axiom_abi_version() -> u32 {
    0x0000_0200
}

/// Write the active runtime-dispatched SIMD ISA string into `buf` (NUL-terminated).
///
/// # Safety
/// `buf` must be a valid writable buffer of at least `buf_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn axiom_active_simd_isa(buf: *mut c_char, buf_len: usize) -> i32 {
    panic_firewall(|| {
        if buf.is_null() || buf_len == 0 {
            return AXIOM_ERR_INVALID_ARG;
        }
        let isa = active_simd_isa().as_bytes();
        let copy_len = isa.len().min(buf_len - 1);
        let dst = core::slice::from_raw_parts_mut(buf as *mut u8, buf_len);
        dst[..copy_len].copy_from_slice(&isa[..copy_len]);
        dst[copy_len] = 0;
        copy_len as i32
    })
}

/// Deterministic 0-ULP Double-Double sum of `len` `f64` values.
///
/// # Safety
/// `ptr` must be valid for `len` `f64` elements and `out_sum` must be a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn axiom_repro_sum_f64(
    ptr: *const f64,
    len: usize,
    out_sum: *mut f64,
) -> i32 {
    panic_firewall(|| {
        if out_sum.is_null() || (len > 0 && ptr.is_null()) {
            return AXIOM_ERR_INVALID_ARG;
        }
        let slice = if len == 0 {
            &[]
        } else {
            core::slice::from_raw_parts(ptr, len)
        };
        *out_sum = repro_sum_f64(slice);
        AXIOM_OK
    })
}

/// Validate that all `len` `f32` elements are finite (zero NaN / zero Inf).
///
/// # Safety
/// `ptr` must be valid for `len` `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn axiom_tensor_check_finite_f32(ptr: *const f32, len: usize) -> i32 {
    panic_firewall(|| {
        if len > 0 && ptr.is_null() {
            return AXIOM_ERR_INVALID_ARG;
        }
        let slice = if len == 0 {
            &[]
        } else {
            core::slice::from_raw_parts(ptr, len)
        };
        match Tensor::<Unchecked>::from_vec_unchecked(slice.to_vec(), vec![len])
            .and_then(|t| t.ensure_finite())
        {
            Ok(_) => AXIOM_OK,
            Err(_) => AXIOM_ERR_NON_FINITE,
        }
    })
}

/// High-performance AVX-512F / AVX2+FMA multi-threaded GEMM `C[m, n] = A[m, k] * B[k, n]`.
///
/// # Safety
/// `a`, `b`, and `c` must point to valid buffers of `m*k`, `k*n`, and `m*n` `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn axiom_gemm_f32(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) -> i32 {
    panic_firewall(|| {
        if a.is_null() || b.is_null() || c.is_null() {
            return AXIOM_ERR_INVALID_ARG;
        }
        let a_s = core::slice::from_raw_parts(a, m * k);
        let b_s = core::slice::from_raw_parts(b, k * n);
        let c_s = core::slice::from_raw_parts_mut(c, m * n);
        matmul_f32(a_s, b_s, c_s, m, k, n);
        AXIOM_OK
    })
}

/// 0-ULP Area-Weighted Gaussian Lat-Lon RMSE (WMO/ECMWF verification metric).
///
/// # Safety
/// `pred` and `truth` must be valid for `n_lat * n_lon` `f64` elements; `out_rmse` writable.
#[no_mangle]
pub unsafe extern "C" fn axiom_weather_area_rmse_repro(
    n_lat: usize,
    n_lon: usize,
    pred: *const f64,
    truth: *const f64,
    out_rmse: *mut f64,
) -> i32 {
    panic_firewall(|| {
        if n_lat < 2 || n_lon < 2 || pred.is_null() || truth.is_null() || out_rmse.is_null() {
            return AXIOM_ERR_INVALID_ARG;
        }
        let grid = LatLonGrid::gaussian(n_lat, n_lon);
        let len = n_lat * n_lon;
        let p = core::slice::from_raw_parts(pred, len);
        let t = core::slice::from_raw_parts(truth, len);
        match area_weighted_rmse_repro(&grid, p, t) {
            Ok(val) => {
                *out_rmse = val;
                AXIOM_OK
            }
            Err(_) => AXIOM_ERR_INVALID_ARG,
        }
    })
}

/// Verify Spherical Harmonics Transform roundtrip error on a Rossby-Haurwitz wave field.
///
/// # Safety
/// `out_max_err` must be a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn axiom_weather_sht_roundtrip_err(
    n_lat: usize,
    n_lon: usize,
    l_max: usize,
    out_max_err: *mut f64,
) -> i32 {
    panic_firewall(|| {
        if n_lat < 4 || n_lon < 8 || out_max_err.is_null() {
            return AXIOM_ERR_INVALID_ARG;
        }
        let grid = LatLonGrid::gaussian(n_lat, n_lon);
        let field = rossby_haurwitz_wave(&grid, 0.2, 2);
        let sht = SphericalHarmonics::new(grid, l_max);
        let spec = sht.forward(&field);
        let rec = sht.inverse(&spec);
        let max_err = field
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        *out_max_err = max_err;
        AXIOM_OK
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c99_ffi_symbols_work_and_guard_null_and_nan() {
        assert_eq!(axiom_abi_version(), 0x0000_0200);
        let data = [1e16_f64, 1.0, 2.0, -1e16_f64];
        let mut out = 0.0;
        let rc = unsafe { axiom_repro_sum_f64(data.as_ptr(), data.len(), &mut out) };
        assert_eq!(rc, AXIOM_OK);
        assert_eq!(out, 3.0);

        let bad = [1.0f32, f32::NAN];
        let rc_nan = unsafe { axiom_tensor_check_finite_f32(bad.as_ptr(), bad.len()) };
        assert_eq!(rc_nan, AXIOM_ERR_NON_FINITE);
    }
}
