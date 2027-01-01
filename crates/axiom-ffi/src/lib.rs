//! `axiom-ffi` (Layer 5): Panic-Firewalled C99 ABI for C, Python (`ctypes`), and Fortran (`iso_c_binding`).
//!
//! Strictly whitelisted `unsafe` boundary file. Every exported `extern "C"` symbol catches panics
//! across the FFI boundary and returns explicit `i32` status codes.

use axiom_core::repro_sum_f64;
use axiom_hal::{active_simd_isa, matmul_f32};
use axiom_tensor::{Tensor, Unchecked};
use core::ffi::{c_char, CStr};
use core::panic::AssertUnwindSafe;
use metml_weather::{
    anomaly_correlation_acc_repro, area_weighted_rmse_repro, read_netcdf3_file,
    rossby_haurwitz_wave, write_netcdf3_file, LatLonGrid, MultiChannelSfno, NetCdfDataset,
    SphericalHarmonics,
};

pub const AXIOM_OK: i32 = 0;
pub const AXIOM_ERR_INVALID_ARG: i32 = -1;
pub const AXIOM_ERR_NON_FINITE: i32 = -2;
pub const AXIOM_ERR_IO: i32 = -3;
pub const AXIOM_ERR_PANIC: i32 = -99;

fn panic_firewall(f: impl FnOnce() -> i32) -> i32 {
    std::panic::catch_unwind(AssertUnwindSafe(f)).unwrap_or(AXIOM_ERR_PANIC)
}

unsafe fn cstr_to_str<'a>(ptr: *const c_char) -> Result<&'a str, i32> {
    if ptr.is_null() {
        return Err(AXIOM_ERR_INVALID_ARG);
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| AXIOM_ERR_INVALID_ARG)
}

/// Return packed ABI version `(major << 16) | (minor << 8) | patch` (`0x0000_0300` for v0.3.0).
#[no_mangle]
pub extern "C" fn axiom_abi_version() -> u32 {
    0x0000_0300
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
        let dst = unsafe { core::slice::from_raw_parts_mut(buf as *mut u8, buf_len) };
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
            unsafe { core::slice::from_raw_parts(ptr, len) }
        };
        unsafe { *out_sum = repro_sum_f64(slice) };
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
            unsafe { core::slice::from_raw_parts(ptr, len) }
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
        let a_s = unsafe { core::slice::from_raw_parts(a, m * k) };
        let b_s = unsafe { core::slice::from_raw_parts(b, k * n) };
        let c_s = unsafe { core::slice::from_raw_parts_mut(c, m * n) };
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
        let p = unsafe { core::slice::from_raw_parts(pred, len) };
        let t = unsafe { core::slice::from_raw_parts(truth, len) };
        match area_weighted_rmse_repro(&grid, p, t) {
            Ok(val) => {
                unsafe { *out_rmse = val };
                AXIOM_OK
            }
            Err(_) => AXIOM_ERR_INVALID_ARG,
        }
    })
}

/// 0-ULP Area-Weighted WMO Anomaly Correlation Coefficient (ACC).
///
/// # Safety
/// `pred`, `truth`, and `climatology` must be valid for `n_lat * n_lon` `f64` elements; `out_acc` writable.
#[no_mangle]
pub unsafe extern "C" fn axiom_weather_acc_repro(
    n_lat: usize,
    n_lon: usize,
    pred: *const f64,
    truth: *const f64,
    climatology: *const f64,
    out_acc: *mut f64,
) -> i32 {
    panic_firewall(|| {
        if n_lat < 2
            || n_lon < 2
            || pred.is_null()
            || truth.is_null()
            || climatology.is_null()
            || out_acc.is_null()
        {
            return AXIOM_ERR_INVALID_ARG;
        }
        let grid = LatLonGrid::gaussian(n_lat, n_lon);
        let len = n_lat * n_lon;
        let p = unsafe { core::slice::from_raw_parts(pred, len) };
        let t = unsafe { core::slice::from_raw_parts(truth, len) };
        let c = unsafe { core::slice::from_raw_parts(climatology, len) };
        match anomaly_correlation_acc_repro(&grid, p, t, c) {
            Ok(val) => {
                unsafe { *out_acc = val };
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
        unsafe { *out_max_err = max_err };
        AXIOM_OK
    })
}

/// Write a Gaussian Lat-Lon (or multi-channel `[n_channels, n_lat, n_lon]`) `f64` array to a
/// standard CF-1.8 NetCDF-3 Classic (`CDF\x01`) `.nc` file without `libnetcdf`.
///
/// # Safety
/// `path`, `var_name`, and `units` must be valid NUL-terminated UTF-8 strings, and `data` must
/// point to `n_channels * n_lat * n_lon` contiguous `f64` elements.
#[no_mangle]
pub unsafe extern "C" fn axiom_weather_netcdf_write_f64(
    path: *const c_char,
    var_name: *const c_char,
    units: *const c_char,
    n_channels: usize,
    n_lat: usize,
    n_lon: usize,
    data: *const f64,
) -> i32 {
    panic_firewall(|| {
        let Ok(path_s) = (unsafe { cstr_to_str(path) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Ok(var_s) = (unsafe { cstr_to_str(var_name) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Ok(units_s) = (unsafe { cstr_to_str(units) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        if n_channels == 0 || n_lat < 2 || n_lon < 2 || data.is_null() {
            return AXIOM_ERR_INVALID_ARG;
        }
        let n_cells = n_lat * n_lon;
        let total = n_channels * n_cells;
        let raw = unsafe { core::slice::from_raw_parts(data, total) };
        let grid = LatLonGrid::gaussian(n_lat, n_lon);
        let chan_slices: Vec<(&str, &[f64])> = (0..n_channels)
            .map(|c| ("ch", &raw[c * n_cells..(c + 1) * n_cells]))
            .collect();
        let Ok(ds) = NetCdfDataset::from_latlon_channels(&grid, var_s, units_s, &chan_slices)
        else {
            return AXIOM_ERR_INVALID_ARG;
        };
        match write_netcdf3_file(path_s, &ds) {
            Ok(()) => AXIOM_OK,
            Err(_) => AXIOM_ERR_IO,
        }
    })
}

/// Read a named variable from a NetCDF-3 Classic (`CDF\x01`) `.nc` file into `out_data`.
///
/// # Safety
/// `path` and `var_name` must be valid NUL-terminated UTF-8 strings; `out_data` must be writable
/// for `expected_len` `f64` values.
#[no_mangle]
pub unsafe extern "C" fn axiom_weather_netcdf_read_f64(
    path: *const c_char,
    var_name: *const c_char,
    expected_len: usize,
    out_data: *mut f64,
) -> i32 {
    panic_firewall(|| {
        let Ok(path_s) = (unsafe { cstr_to_str(path) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Ok(var_s) = (unsafe { cstr_to_str(var_name) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        if expected_len == 0 || out_data.is_null() {
            return AXIOM_ERR_INVALID_ARG;
        }
        let Ok(ds) = read_netcdf3_file(path_s) else {
            return AXIOM_ERR_IO;
        };
        let Some(var) = ds.variable(var_s) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        if var.data.len() != expected_len {
            return AXIOM_ERR_INVALID_ARG;
        }
        let dst = unsafe { core::slice::from_raw_parts_mut(out_data, expected_len) };
        dst.copy_from_slice(&var.data);
        AXIOM_OK
    })
}

/// Train & verify a coupled Multi-Channel 3D SFNO (`[n_channels, n_lat, n_lon]`) on baroclinic
/// Rossby-Haurwitz waves across the FFI boundary (for C99 / Python / Fortran NWP drivers).
///
/// # Safety
/// `out_initial_rmse`, `out_final_rmse`, and `out_final_acc` must be valid writable `f64` pointers.
#[no_mangle]
pub unsafe extern "C" fn axiom_weather_multichannel_sfno_demo(
    n_channels: usize,
    n_lat: usize,
    n_lon: usize,
    l_max: usize,
    steps: usize,
    out_initial_rmse: *mut f64,
    out_final_rmse: *mut f64,
    out_final_acc: *mut f64,
) -> i32 {
    panic_firewall(|| {
        if n_channels == 0
            || n_lat < 4
            || n_lon < 8
            || steps == 0
            || out_initial_rmse.is_null()
            || out_final_rmse.is_null()
            || out_final_acc.is_null()
        {
            return AXIOM_ERR_INVALID_ARG;
        }
        let grid = LatLonGrid::gaussian(n_lat, n_lon);
        let n_cells = grid.num_cells();
        let mut x_in = Vec::with_capacity(n_channels * n_cells);
        let mut y_out = Vec::with_capacity(n_channels * n_cells);
        for c in 0..n_channels {
            let phase0 = 0.2 * (c as f64);
            let wn = 2 + (c % 3);
            let f0 = rossby_haurwitz_wave(&grid, phase0, wn);
            let f1 = rossby_haurwitz_wave(&grid, phase0 + 0.2, wn);
            x_in.extend_from_slice(&f0);
            y_out.extend_from_slice(&f1);
        }
        let climo = vec![0.0f64; n_channels * n_cells];
        let Ok(mut model) = MultiChannelSfno::new(grid, n_channels, l_max) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Ok(first) = model.train_step(&x_in, &y_out, &climo, 0.8, 2.0) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let mut last = first.clone();
        for _ in 1..steps {
            match model.train_step(&x_in, &y_out, &climo, 0.8, 2.0) {
                Ok(m) => last = m,
                Err(_) => return AXIOM_ERR_INVALID_ARG,
            }
        }
        unsafe {
            *out_initial_rmse = first.mean_rmse;
            *out_final_rmse = last.mean_rmse;
            *out_final_acc = last.mean_acc;
        }
        AXIOM_OK
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn c99_ffi_symbols_work_and_guard_null_and_nan_and_netcdf() {
        assert_eq!(axiom_abi_version(), 0x0000_0300);
        let data = [1e16_f64, 1.0, 2.0, -1e16_f64];
        let mut out = 0.0;
        let rc = unsafe { axiom_repro_sum_f64(data.as_ptr(), data.len(), &mut out) };
        assert_eq!(rc, AXIOM_OK);
        assert_eq!(out, 3.0);

        let bad = [1.0f32, f32::NAN];
        let rc_nan = unsafe { axiom_tensor_check_finite_f32(bad.as_ptr(), bad.len()) };
        assert_eq!(rc_nan, AXIOM_ERR_NON_FINITE);

        let nc_path = std::env::temp_dir().join("axiom_ffi_v03_test.nc");
        let c_path = CString::new(nc_path.to_str().unwrap()).unwrap();
        let c_var = CString::new("z500").unwrap();
        let c_units = CString::new("m2 s-2").unwrap();
        let field: Vec<f64> = (0..32).map(|i| (i as f64) * 1.25).collect();
        let w_rc = unsafe {
            axiom_weather_netcdf_write_f64(
                c_path.as_ptr(),
                c_var.as_ptr(),
                c_units.as_ptr(),
                1,
                4,
                8,
                field.as_ptr(),
            )
        };
        assert_eq!(w_rc, AXIOM_OK);

        let mut loaded = vec![0.0f64; 32];
        let r_rc = unsafe {
            axiom_weather_netcdf_read_f64(
                c_path.as_ptr(),
                c_var.as_ptr(),
                32,
                loaded.as_mut_ptr(),
            )
        };
        let _ = std::fs::remove_file(&nc_path);
        assert_eq!(r_rc, AXIOM_OK);
        assert_eq!(loaded, field);
    }
}
