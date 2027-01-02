//! `metml-ffi` (Layer 5): Panic-Firewalled C99 ABI for C, Python (`ctypes`), and Fortran (`iso_c_binding`).
//!
//! Strictly whitelisted `unsafe` boundary file. Every exported `extern "C"` symbol validates nullness,
//! alignment, checked arithmetic bounds, `isize::MAX` slice limits, aliasing overlap, and dimension caps,
//! catching panics across the FFI boundary and returning explicit `i32` status codes.

use metml_core::{repro_sum_f64, AxiomError};
use metml_hal::{active_simd_isa, matmul_f32};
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

/// Sanity bounds preventing untrusted FFI callers from triggering process-aborting OOM allocations.
pub const MAX_FFI_LAT: usize = 4_096;
pub const MAX_FFI_LON: usize = 8_192;
pub const MAX_FFI_CHANNELS: usize = 1_024;
pub const MAX_FFI_LMAX: usize = 2_048;
pub const MAX_FFI_ELEMENTS: usize = 67_108_864; // 64M elements (~512 MiB f64)

const fn parse_ver_u32(s: &str) -> u32 {
    let bytes = s.as_bytes();
    let mut acc: u32 = 0;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b >= b'0' && b <= b'9' {
            acc = acc * 10 + (b - b'0') as u32;
        } else {
            break;
        }
        i += 1;
    }
    acc
}

/// Packed ABI version `(major << 16) | (minor << 8) | patch`, automatically synchronized with `Cargo.toml`.
pub const AXIOM_ABI_VERSION: u32 = (parse_ver_u32(env!("CARGO_PKG_VERSION_MAJOR")) << 16)
    | (parse_ver_u32(env!("CARGO_PKG_VERSION_MINOR")) << 8)
    | parse_ver_u32(env!("CARGO_PKG_VERSION_PATCH"));

fn panic_firewall(f: impl FnOnce() -> i32) -> i32 {
    std::panic::catch_unwind(AssertUnwindSafe(f)).unwrap_or(AXIOM_ERR_PANIC)
}

#[inline]
fn check_out_ptr<T>(ptr: *mut T) -> Result<(), i32> {
    if ptr.is_null() || !(ptr as usize).is_multiple_of(core::mem::align_of::<T>()) {
        Err(AXIOM_ERR_INVALID_ARG)
    } else {
        Ok(())
    }
}

/// Validate non-null, proper alignment of `T` (even for `len == 0`), and `len * size_of::<T>() <= isize::MAX`
/// before forming an immutable slice across FFI.
#[inline]
unsafe fn checked_slice<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], i32> {
    if ptr.is_null() || !(ptr as usize).is_multiple_of(core::mem::align_of::<T>()) {
        return Err(AXIOM_ERR_INVALID_ARG);
    }
    if len == 0 {
        return Ok(&[]);
    }
    let byte_len = len
        .checked_mul(core::mem::size_of::<T>())
        .ok_or(AXIOM_ERR_INVALID_ARG)?;
    if byte_len > isize::MAX as usize {
        return Err(AXIOM_ERR_INVALID_ARG);
    }
    Ok(unsafe { core::slice::from_raw_parts(ptr, len) })
}

/// Validate non-null, proper alignment of `T` (even for `len == 0`), and `len * size_of::<T>() <= isize::MAX`
/// before forming a mutable slice across FFI.
#[inline]
unsafe fn checked_slice_mut<'a, T>(ptr: *mut T, len: usize) -> Result<&'a mut [T], i32> {
    if ptr.is_null() || !(ptr as usize).is_multiple_of(core::mem::align_of::<T>()) {
        return Err(AXIOM_ERR_INVALID_ARG);
    }
    if len == 0 {
        return Ok(&mut []);
    }
    let byte_len = len
        .checked_mul(core::mem::size_of::<T>())
        .ok_or(AXIOM_ERR_INVALID_ARG)?;
    if byte_len > isize::MAX as usize {
        return Err(AXIOM_ERR_INVALID_ARG);
    }
    Ok(unsafe { core::slice::from_raw_parts_mut(ptr, len) })
}

/// Detect byte-range overlap between `[a_ptr, a_ptr + a_len)` and `[b_ptr, b_ptr + b_len)` to prevent
/// `&[T]` + `&mut [T]` aliasing UB across FFI calls.
#[inline]
fn ranges_overlap<T>(a_ptr: *const T, a_len: usize, b_ptr: *const T, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let elem = core::mem::size_of::<T>();
    let Some(a_bytes) = a_len.checked_mul(elem) else {
        return true;
    };
    let Some(b_bytes) = b_len.checked_mul(elem) else {
        return true;
    };
    let a_start = a_ptr as usize;
    let b_start = b_ptr as usize;
    let Some(a_end) = a_start.checked_add(a_bytes) else {
        return true;
    };
    let Some(b_end) = b_start.checked_add(b_bytes) else {
        return true;
    };
    a_start < b_end && b_start < a_end
}

#[inline]
fn validate_grid_dims(n_lat: usize, n_lon: usize, min_lat: usize, min_lon: usize) -> Result<usize, i32> {
    if n_lat < min_lat || n_lon < min_lon || n_lat > MAX_FFI_LAT || n_lon > MAX_FFI_LON {
        return Err(AXIOM_ERR_INVALID_ARG);
    }
    let cells = n_lat.checked_mul(n_lon).ok_or(AXIOM_ERR_INVALID_ARG)?;
    if cells > MAX_FFI_ELEMENTS {
        return Err(AXIOM_ERR_INVALID_ARG);
    }
    Ok(cells)
}

unsafe fn cstr_to_str<'a>(ptr: *const c_char) -> Result<&'a str, i32> {
    if ptr.is_null() {
        return Err(AXIOM_ERR_INVALID_ARG);
    }
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| AXIOM_ERR_INVALID_ARG)?;
    if s.is_empty() || s.len() > 4096 {
        return Err(AXIOM_ERR_INVALID_ARG);
    }
    Ok(s)
}

/// Return packed ABI version `(major << 16) | (minor << 8) | patch` (`0x0000_0900` for v0.9.0).
#[no_mangle]
pub extern "C" fn axiom_abi_version() -> u32 {
    AXIOM_ABI_VERSION
}

/// Write the active runtime-dispatched SIMD ISA string into `buf` (NUL-terminated).
///
/// # Safety
/// `buf` must be a valid writable buffer of at least `buf_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn axiom_active_simd_isa(buf: *mut c_char, buf_len: usize) -> i32 {
    panic_firewall(|| {
        if buf.is_null() || buf_len == 0 || buf_len > isize::MAX as usize {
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

/// Deterministic Double-Double sum of `len` `f64` values.
///
/// # Safety
/// `ptr` must be valid & aligned for `len` `f64` elements and `out_sum` must be a valid aligned writable pointer.
#[no_mangle]
pub unsafe extern "C" fn axiom_repro_sum_f64(
    ptr: *const f64,
    len: usize,
    out_sum: *mut f64,
) -> i32 {
    panic_firewall(|| {
        if check_out_ptr(out_sum).is_err() {
            return AXIOM_ERR_INVALID_ARG;
        }
        let Ok(slice) = (unsafe { checked_slice(ptr, len) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        if !slice.iter().all(|v| v.is_finite()) {
            return AXIOM_ERR_NON_FINITE;
        }
        let sum = repro_sum_f64(slice);
        if !sum.is_finite() {
            return AXIOM_ERR_NON_FINITE;
        }
        unsafe { core::ptr::write(out_sum, sum) };
        AXIOM_OK
    })
}

/// Zero-allocation validation that all `len` `f32` elements are finite (zero NaN / zero Inf).
///
/// # Safety
/// `ptr` must be valid & aligned for `len` `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn axiom_tensor_check_finite_f32(ptr: *const f32, len: usize) -> i32 {
    panic_firewall(|| {
        let Ok(slice) = (unsafe { checked_slice(ptr, len) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        if slice.iter().all(|v| v.is_finite()) {
            AXIOM_OK
        } else {
            AXIOM_ERR_NON_FINITE
        }
    })
}

/// High-performance AVX-512F / AVX2+FMA multi-threaded GEMM `C[m, n] = A[m, k] * B[k, n]`.
///
/// # Safety
/// `a`, `b`, and `c` must point to valid, properly aligned, non-aliasing (`c` disjoint from `a` and `b`)
/// buffers of `m*k`, `k*n`, and `m*n` `f32` elements.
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
        let Some(mk) = m.checked_mul(k) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Some(kn) = k.checked_mul(n) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Some(mn) = m.checked_mul(n) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        if mk > MAX_FFI_ELEMENTS || kn > MAX_FFI_ELEMENTS || mn > MAX_FFI_ELEMENTS {
            return AXIOM_ERR_INVALID_ARG;
        }
        // Reject output buffer aliasing either input matrix (prevents `&[f32]` + `&mut [f32]` UB).
        if ranges_overlap(a, mk, c as *const f32, mn) || ranges_overlap(b, kn, c as *const f32, mn) {
            return AXIOM_ERR_INVALID_ARG;
        }
        let Ok(a_s) = (unsafe { checked_slice(a, mk) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Ok(b_s) = (unsafe { checked_slice(b, kn) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Ok(c_s) = (unsafe { checked_slice_mut(c, mn) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        matmul_f32(a_s, b_s, c_s, m, k, n);
        AXIOM_OK
    })
}

/// Deterministic Area-Weighted Gaussian Lat-Lon RMSE (WMO/ECMWF verification metric).
///
/// # Safety
/// `pred` and `truth` must be valid & aligned for `n_lat * n_lon` `f64` elements; `out_rmse` writable.
#[no_mangle]
pub unsafe extern "C" fn axiom_weather_area_rmse_repro(
    n_lat: usize,
    n_lon: usize,
    pred: *const f64,
    truth: *const f64,
    out_rmse: *mut f64,
) -> i32 {
    panic_firewall(|| {
        if check_out_ptr(out_rmse).is_err() {
            return AXIOM_ERR_INVALID_ARG;
        }
        let Ok(len) = validate_grid_dims(n_lat, n_lon, 2, 2) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Ok(p) = (unsafe { checked_slice(pred, len) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Ok(t) = (unsafe { checked_slice(truth, len) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let grid = LatLonGrid::gaussian(n_lat, n_lon);
        match area_weighted_rmse_repro(&grid, p, t) {
            Ok(val) if val.is_finite() => {
                unsafe { core::ptr::write(out_rmse, val) };
                AXIOM_OK
            }
            Ok(_) | Err(AxiomError::NonFiniteDetected { .. }) => AXIOM_ERR_NON_FINITE,
            Err(_) => AXIOM_ERR_INVALID_ARG,
        }
    })
}

/// Deterministic Area-Weighted WMO Anomaly Correlation Coefficient (ACC).
///
/// # Safety
/// `pred`, `truth`, and `climatology` must be valid & aligned for `n_lat * n_lon` `f64` elements; `out_acc` writable.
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
        if check_out_ptr(out_acc).is_err() {
            return AXIOM_ERR_INVALID_ARG;
        }
        let Ok(len) = validate_grid_dims(n_lat, n_lon, 2, 2) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Ok(p) = (unsafe { checked_slice(pred, len) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Ok(t) = (unsafe { checked_slice(truth, len) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Ok(c) = (unsafe { checked_slice(climatology, len) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let grid = LatLonGrid::gaussian(n_lat, n_lon);
        match anomaly_correlation_acc_repro(&grid, p, t, c) {
            Ok(val) if val.is_finite() => {
                unsafe { core::ptr::write(out_acc, val) };
                AXIOM_OK
            }
            Ok(_) | Err(AxiomError::NonFiniteDetected { .. }) => AXIOM_ERR_NON_FINITE,
            Err(_) => AXIOM_ERR_INVALID_ARG,
        }
    })
}

/// Verify Spherical Harmonics Transform roundtrip error on a Rossby-Haurwitz wave field.
///
/// # Safety
/// `out_max_err` must be a valid aligned writable pointer.
#[no_mangle]
pub unsafe extern "C" fn axiom_weather_sht_roundtrip_err(
    n_lat: usize,
    n_lon: usize,
    l_max: usize,
    out_max_err: *mut f64,
) -> i32 {
    panic_firewall(|| {
        if check_out_ptr(out_max_err).is_err() {
            return AXIOM_ERR_INVALID_ARG;
        }
        if validate_grid_dims(n_lat, n_lon, 4, 8).is_err() || l_max > MAX_FFI_LMAX {
            return AXIOM_ERR_INVALID_ARG;
        }
        let grid = LatLonGrid::gaussian(n_lat, n_lon);
        let field = rossby_haurwitz_wave(&grid, 0.2, 2);
        let sht = SphericalHarmonics::new(grid, l_max);
        let spec = sht.forward(&field);
        let rec = sht.inverse(&spec);
        if !field.iter().all(|v| v.is_finite()) || !rec.iter().all(|v| v.is_finite()) {
            return AXIOM_ERR_NON_FINITE;
        }
        let max_err = field
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, |acc, x| {
                if acc.is_nan() || x.is_nan() {
                    f64::NAN
                } else {
                    acc.max(x)
                }
            });
        if !max_err.is_finite() {
            return AXIOM_ERR_NON_FINITE;
        }
        unsafe { core::ptr::write(out_max_err, max_err) };
        AXIOM_OK
    })
}

/// Write a Gaussian Lat-Lon (or multi-channel `[n_channels, n_lat, n_lon]`) `f64` array to a
/// standard CF-1.8 NetCDF-3 Classic (`CDF\x01`) `.nc` file without `libnetcdf`.
///
/// # Safety
/// `path`, `var_name`, and `units` must be valid NUL-terminated UTF-8 strings, and `data` must
/// point to `n_channels * n_lat * n_lon` contiguous, aligned `f64` elements.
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
        if n_channels == 0 || n_channels > MAX_FFI_CHANNELS {
            return AXIOM_ERR_INVALID_ARG;
        }
        let Ok(n_cells) = validate_grid_dims(n_lat, n_lon, 2, 2) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Some(total) = n_channels.checked_mul(n_cells) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        if total > MAX_FFI_ELEMENTS {
            return AXIOM_ERR_INVALID_ARG;
        }
        let Ok(raw) = (unsafe { checked_slice(data, total) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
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
/// `path` and `var_name` must be valid NUL-terminated UTF-8 strings; `out_data` must be aligned and
/// writable for `expected_len` `f64` values.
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
        if expected_len == 0 || expected_len > MAX_FFI_ELEMENTS {
            return AXIOM_ERR_INVALID_ARG;
        }
        let Ok(dst) = (unsafe { checked_slice_mut(out_data, expected_len) }) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Ok(ds) = read_netcdf3_file(path_s) else {
            return AXIOM_ERR_IO;
        };
        let Some(var) = ds.variable(var_s) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        if var.data.len() != expected_len {
            return AXIOM_ERR_INVALID_ARG;
        }
        dst.copy_from_slice(&var.data);
        AXIOM_OK
    })
}

/// Train & verify a coupled Multi-Channel 3D SFNO (`[n_channels, n_lat, n_lon]`) on baroclinic
/// Rossby-Haurwitz waves across the FFI boundary (for C99 / Python / Fortran NWP drivers).
///
/// # Safety
/// `out_initial_rmse`, `out_final_rmse`, and `out_final_acc` must be valid aligned, distinct writable `f64` pointers.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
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
        if check_out_ptr(out_initial_rmse).is_err()
            || check_out_ptr(out_final_rmse).is_err()
            || check_out_ptr(out_final_acc).is_err()
            || core::ptr::eq(out_initial_rmse, out_final_rmse)
            || core::ptr::eq(out_initial_rmse, out_final_acc)
            || core::ptr::eq(out_final_rmse, out_final_acc)
        {
            return AXIOM_ERR_INVALID_ARG;
        }
        if n_channels == 0
            || n_channels > 64
            || steps == 0
            || steps > 10_000
            || l_max > MAX_FFI_LMAX
        {
            return AXIOM_ERR_INVALID_ARG;
        }
        let Ok(n_cells) = validate_grid_dims(n_lat, n_lon, 4, 8) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        let Some(total) = n_channels.checked_mul(n_cells) else {
            return AXIOM_ERR_INVALID_ARG;
        };
        if total > MAX_FFI_ELEMENTS {
            return AXIOM_ERR_INVALID_ARG;
        }
        let grid = LatLonGrid::gaussian(n_lat, n_lon);
        let mut x_in = Vec::with_capacity(total);
        let mut y_out = Vec::with_capacity(total);
        for c in 0..n_channels {
            let phase0 = 0.2 * (c as f64);
            let wn = 2 + (c % 3);
            let f0 = rossby_haurwitz_wave(&grid, phase0, wn);
            let f1 = rossby_haurwitz_wave(&grid, phase0 + 0.2, wn);
            x_in.extend_from_slice(&f0);
            y_out.extend_from_slice(&f1);
        }
        let climo = vec![0.0f64; total];
        let run_res = (|| -> Result<(f64, f64, f64), AxiomError> {
            let mut model = MultiChannelSfno::new(grid, n_channels, l_max)?;
            let first = model.train_step(&x_in, &y_out, &climo, 0.8, 2.0)?;
            let mut last = first.clone();
            for _ in 1..steps {
                last = model.train_step(&x_in, &y_out, &climo, 0.8, 2.0)?;
            }
            Ok((first.mean_rmse, last.mean_rmse, last.mean_acc))
        })();
        let code = map_sfno_err_code(&run_res);
        if let (AXIOM_OK, Ok((r0, r1, acc))) = (code, run_res) {
            unsafe {
                core::ptr::write(out_initial_rmse, r0);
                core::ptr::write(out_final_rmse, r1);
                core::ptr::write(out_final_acc, acc);
            }
        }
        code
    })
}

#[inline]
fn map_sfno_err_code(res: &Result<(f64, f64, f64), AxiomError>) -> i32 {
    match res {
        Ok((r0, r1, acc)) if r0.is_finite() && r1.is_finite() && acc.is_finite() => AXIOM_OK,
        Ok(_) | Err(AxiomError::NonFiniteDetected { .. }) => AXIOM_ERR_NON_FINITE,
        Err(_) => AXIOM_ERR_INVALID_ARG,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    const _: () = assert!((AXIOM_ABI_VERSION >> 8) >= 7);

    #[test]
    fn c99_ffi_symbols_work_and_guard_null_alignment_aliasing_and_overflow() {
        let ver = axiom_abi_version();
        assert_eq!(ver, AXIOM_ABI_VERSION);
        assert!((ver >> 8) >= 7);
        let data = [1e16_f64, 1.0, 2.0, -1e16_f64];
        let mut out = 0.0;
        let rc = unsafe { axiom_repro_sum_f64(data.as_ptr(), data.len(), &mut out) };
        assert_eq!(rc, AXIOM_OK);
        assert_eq!(out, 3.0);

        // Adversarial: misaligned pointer must return AXIOM_ERR_INVALID_ARG instead of UB
        let raw_bytes = [0u64; 4];
        let misaligned = unsafe { (raw_bytes.as_ptr() as *const u8).add(1) as *const f64 };
        assert_eq!(
            unsafe { axiom_repro_sum_f64(misaligned, 2, &mut out) },
            AXIOM_ERR_INVALID_ARG
        );

        // Adversarial: oversized length > isize::MAX must return AXIOM_ERR_INVALID_ARG
        assert_eq!(
            unsafe { axiom_repro_sum_f64(data.as_ptr(), usize::MAX / 4, &mut out) },
            AXIOM_ERR_INVALID_ARG
        );

        // Adversarial: GEMM output aliasing input A or B must return AXIOM_ERR_INVALID_ARG
        let mut mat = [1.0f32, 2.0, 3.0, 4.0];
        let other = [1.0f32, 0.0, 0.0, 1.0];
        assert_eq!(
            unsafe { axiom_gemm_f32(mat.as_ptr(), other.as_ptr(), mat.as_mut_ptr(), 2, 2, 2) },
            AXIOM_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe { axiom_gemm_f32(mat.as_ptr(), other.as_ptr(), mat.as_mut_ptr(), usize::MAX, 2, 2) },
            AXIOM_ERR_INVALID_ARG
        );

        // Adversarial: untrusted huge grid dims must return AXIOM_ERR_INVALID_ARG without OOM
        assert_eq!(
            unsafe { axiom_weather_sht_roundtrip_err(1_000_000, 1_000_000, 8, &mut out) },
            AXIOM_ERR_INVALID_ARG
        );

        let bad = [1.0f32, f32::NAN];
        let rc_nan = unsafe { axiom_tensor_check_finite_f32(bad.as_ptr(), bad.len()) };
        assert_eq!(rc_nan, AXIOM_ERR_NON_FINITE);

        let pid = std::process::id();
        let nc_path = std::env::temp_dir().join(format!("axiom_ffi_v07_test_{pid}.nc"));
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

    #[test]
    fn adversarial_ffi_nan_null_zero_len_and_aliased_out_ptrs() {
        let mut out = 42.0_f64;

        // 1. Null & misaligned pointers MUST be rejected even when len == 0
        assert_eq!(
            unsafe { axiom_repro_sum_f64(core::ptr::null(), 0, &mut out) },
            AXIOM_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe { axiom_tensor_check_finite_f32(core::ptr::null(), 0) },
            AXIOM_ERR_INVALID_ARG
        );
        let raw_bytes = [0u64; 2];
        let misaligned = unsafe { (raw_bytes.as_ptr() as *const u8).add(1) as *const f64 };
        assert_eq!(
            unsafe { axiom_repro_sum_f64(misaligned, 0, &mut out) },
            AXIOM_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe { checked_slice_mut::<f64>(core::ptr::null_mut(), 0).unwrap_err() },
            AXIOM_ERR_INVALID_ARG
        );

        // 2. Non-finite inputs return AXIOM_ERR_NON_FINITE across repro_sum, RMSE, and ACC
        let nan_sum = [1.0_f64, f64::NAN, 3.0];
        assert_eq!(
            unsafe { axiom_repro_sum_f64(nan_sum.as_ptr(), nan_sum.len(), &mut out) },
            AXIOM_ERR_NON_FINITE
        );
        let mut nan_pred = [288.0_f64; 32];
        nan_pred[5] = f64::NAN;
        let truth = [288.0_f64; 32];
        let climo = [285.0_f64; 32];
        assert_eq!(
            unsafe {
                axiom_weather_area_rmse_repro(4, 8, nan_pred.as_ptr(), truth.as_ptr(), &mut out)
            },
            AXIOM_ERR_NON_FINITE
        );
        assert_eq!(
            unsafe {
                axiom_weather_acc_repro(
                    4,
                    8,
                    nan_pred.as_ptr(),
                    truth.as_ptr(),
                    climo.as_ptr(),
                    &mut out,
                )
            },
            AXIOM_ERR_NON_FINITE
        );
        assert_eq!(out, 42.0);

        // 3. Aliased output pointers in axiom_weather_multichannel_sfno_demo must be rejected
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let alias_ptr = &mut s1 as *mut f64;
        assert_eq!(
            unsafe {
                axiom_weather_multichannel_sfno_demo(2, 4, 8, 2, 2, alias_ptr, alias_ptr, &mut s2)
            },
            AXIOM_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe {
                axiom_weather_multichannel_sfno_demo(2, 4, 8, 2, 2, &mut s2, alias_ptr, alias_ptr)
            },
            AXIOM_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe {
                axiom_weather_multichannel_sfno_demo(2, 4, 8, 2, 2, alias_ptr, &mut s2, alias_ptr)
            },
            AXIOM_ERR_INVALID_ARG
        );
    }

    #[test]
    fn adversarial_ffi_sfno_demo_non_finite_mapping_and_metric_finiteness() {
        assert_eq!(
            map_sfno_err_code(&Err(AxiomError::NonFiniteDetected {
                index: 0,
                detail: "sfno".to_string(),
            })),
            AXIOM_ERR_NON_FINITE
        );
        assert_eq!(
            map_sfno_err_code(&Ok((1.0, f64::NAN, 0.9))),
            AXIOM_ERR_NON_FINITE
        );
        assert_eq!(
            map_sfno_err_code(&Ok((1.0, 0.5, f64::INFINITY))),
            AXIOM_ERR_NON_FINITE
        );
        assert_eq!(
            map_sfno_err_code(&Err(AxiomError::InvalidArgument("bad".to_string()))),
            AXIOM_ERR_INVALID_ARG
        );

        let (mut r0, mut r1, mut acc) = (f64::NAN, f64::NAN, f64::NAN);
        let rc = unsafe {
            axiom_weather_multichannel_sfno_demo(2, 8, 16, 4, 10, &mut r0, &mut r1, &mut acc)
        };
        assert_eq!(rc, AXIOM_OK);
        assert!(r0.is_finite() && r1.is_finite() && acc.is_finite());
        assert!(r1 < r0);
    }
}
