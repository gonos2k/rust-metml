#!/usr/bin/env python3
"""Zero-dependency Python 3 ctypes bridge for `rust-metml` (`libaxiom_ffi` v0.3)."""

from __future__ import annotations

import ctypes
import math
import pathlib
import platform
import sys
import tempfile


def _default_lib_path() -> pathlib.Path:
    root = pathlib.Path(__file__).resolve().parent.parent
    ext = {"Linux": "so", "Darwin": "dylib", "Windows": "dll"}.get(platform.system(), "so")
    prefix = "" if platform.system() == "Windows" else "lib"
    for profile in ("release", "debug"):
        cand = root / "target" / profile / f"{prefix}axiom_ffi.{ext}"
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Could not find {prefix}axiom_ffi.{ext}. Build first with: cargo build --release -p axiom-ffi"
    )


class MetMlNative:
    """Thin, zero-dependency Python binding to `libaxiom_ffi` (v0.3 ABI)."""

    def __init__(self, lib_path: pathlib.Path | None = None) -> None:
        path = lib_path or _default_lib_path()
        self._lib = ctypes.CDLL(str(path))
        self._lib.axiom_abi_version.restype = ctypes.c_uint32
        self._lib.axiom_active_simd_isa.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        self._lib.axiom_active_simd_isa.restype = ctypes.c_int32
        self._lib.axiom_repro_sum_f64.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.axiom_repro_sum_f64.restype = ctypes.c_int32
        self._lib.axiom_tensor_check_finite_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        self._lib.axiom_tensor_check_finite_f32.restype = ctypes.c_int32
        self._lib.axiom_gemm_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        self._lib.axiom_gemm_f32.restype = ctypes.c_int32
        self._lib.axiom_weather_acc_repro.argtypes = [
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.axiom_weather_acc_repro.restype = ctypes.c_int32
        self._lib.axiom_weather_sht_roundtrip_err.argtypes = [
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.axiom_weather_sht_roundtrip_err.restype = ctypes.c_int32
        self._lib.axiom_weather_netcdf_write_f64.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.axiom_weather_netcdf_write_f64.restype = ctypes.c_int32
        self._lib.axiom_weather_netcdf_read_f64.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.axiom_weather_netcdf_read_f64.restype = ctypes.c_int32
        self._lib.axiom_weather_multichannel_sfno_demo.argtypes = [
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.axiom_weather_multichannel_sfno_demo.restype = ctypes.c_int32

    def abi_version(self) -> int:
        return int(self._lib.axiom_abi_version())

    def active_simd_isa(self) -> str:
        buf = ctypes.create_string_buffer(128)
        n = self._lib.axiom_active_simd_isa(buf, len(buf))
        if n < 0:
            raise RuntimeError(f"axiom_active_simd_isa failed: {n}")
        return buf.value.decode("utf-8")

    def repro_sum_f64(self, values: list[float]) -> float:
        arr = (ctypes.c_double * len(values))(*values)
        out = ctypes.c_double(0.0)
        rc = self._lib.axiom_repro_sum_f64(arr, len(values), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"axiom_repro_sum_f64 failed: {rc}")
        return float(out.value)

    def check_finite_f32(self, values: list[float]) -> bool:
        arr = (ctypes.c_float * len(values))(*values)
        return self._lib.axiom_tensor_check_finite_f32(arr, len(values)) == 0

    def gemm_f32(self, a: list[float], b: list[float], m: int, k: int, n: int) -> list[float]:
        a_arr = (ctypes.c_float * (m * k))(*a)
        b_arr = (ctypes.c_float * (k * n))(*b)
        c_arr = (ctypes.c_float * (m * n))()
        rc = self._lib.axiom_gemm_f32(a_arr, b_arr, c_arr, m, k, n)
        if rc != 0:
            raise RuntimeError(f"axiom_gemm_f32 failed: {rc}")
        return list(c_arr)

    def weather_acc_repro(
        self, n_lat: int, n_lon: int, pred: list[float], truth: list[float], climo: list[float]
    ) -> float:
        n = n_lat * n_lon
        p_arr = (ctypes.c_double * n)(*pred)
        t_arr = (ctypes.c_double * n)(*truth)
        c_arr = (ctypes.c_double * n)(*climo)
        out = ctypes.c_double(0.0)
        rc = self._lib.axiom_weather_acc_repro(n_lat, n_lon, p_arr, t_arr, c_arr, ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"axiom_weather_acc_repro failed: {rc}")
        return float(out.value)

    def sht_roundtrip_err(self, n_lat: int, n_lon: int, l_max: int) -> float:
        out = ctypes.c_double(0.0)
        rc = self._lib.axiom_weather_sht_roundtrip_err(n_lat, n_lon, l_max, ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"axiom_weather_sht_roundtrip_err failed: {rc}")
        return float(out.value)

    def write_netcdf_f64(
        self,
        path: pathlib.Path,
        var_name: str,
        units: str,
        n_channels: int,
        n_lat: int,
        n_lon: int,
        values: list[float],
    ) -> None:
        arr = (ctypes.c_double * len(values))(*values)
        rc = self._lib.axiom_weather_netcdf_write_f64(
            str(path).encode("utf-8"),
            var_name.encode("utf-8"),
            units.encode("utf-8"),
            n_channels,
            n_lat,
            n_lon,
            arr,
        )
        if rc != 0:
            raise RuntimeError(f"axiom_weather_netcdf_write_f64 failed: {rc}")

    def read_netcdf_f64(self, path: pathlib.Path, var_name: str, expected_len: int) -> list[float]:
        out = (ctypes.c_double * expected_len)()
        rc = self._lib.axiom_weather_netcdf_read_f64(
            str(path).encode("utf-8"),
            var_name.encode("utf-8"),
            expected_len,
            out,
        )
        if rc != 0:
            raise RuntimeError(f"axiom_weather_netcdf_read_f64 failed: {rc}")
        return list(out)

    def multichannel_sfno_demo(
        self, n_channels: int, n_lat: int, n_lon: int, l_max: int, steps: int
    ) -> tuple[float, float, float]:
        r0 = ctypes.c_double(0.0)
        r1 = ctypes.c_double(0.0)
        acc = ctypes.c_double(0.0)
        rc = self._lib.axiom_weather_multichannel_sfno_demo(
            n_channels, n_lat, n_lon, l_max, steps, ctypes.byref(r0), ctypes.byref(r1), ctypes.byref(acc)
        )
        if rc != 0:
            raise RuntimeError(f"axiom_weather_multichannel_sfno_demo failed: {rc}")
        return float(r0.value), float(r1.value), float(acc.value)


def main() -> int:
    native = MetMlNative()
    ver = native.abi_version()
    isa = native.active_simd_isa()
    repro = native.repro_sum_f64([1e16, 1.0, 2.0, -1e16])
    assert ver == 0x0000_0300, f"unexpected ABI version {ver:#x}"
    assert repro == 3.0, f"expected 3.0, got {repro}"
    assert native.check_finite_f32([1.0, -2.5, 3.0]) is True
    assert native.check_finite_f32([1.0, float("nan")]) is False
    c = native.gemm_f32([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], 2, 2, 2)
    assert math.isclose(c[0], 19.0, rel_tol=1e-5) and math.isclose(c[3], 50.0, rel_tol=1e-5)
    sht_err = native.sht_roundtrip_err(16, 32, 8)
    assert sht_err < 1e-11, f"SHT error too high: {sht_err}"

    with tempfile.TemporaryDirectory() as tmpdir:
        nc_file = pathlib.Path(tmpdir) / "kim_state.nc"
        payload = [math.sin(0.1 * i) for i in range(2 * 8 * 16)]
        native.write_netcdf_f64(nc_file, "kim_3d", "m2 s-2", 2, 8, 16, payload)
        assert nc_file.read_bytes()[:4] == b"CDF\x01", "expected NetCDF-3 Classic header"
        restored = native.read_netcdf_f64(nc_file, "kim_3d", len(payload))
        assert restored == payload, "0-ULP NetCDF-3 FFI roundtrip mismatch"

    r0, r1, acc = native.multichannel_sfno_demo(3, 12, 24, 6, 60)
    assert r1 < r0 * 0.05 and acc > 0.999, f"SFNO FFI convergence unexpected: {r0} -> {r1}, acc={acc}"

    print(
        f"Python ctypes FFI PASSED | ABI=0x{ver:08x} | SIMD='{isa}' | "
        f"0-ULP repro_sum={repro} | NetCDF-3='CDF\\x01' lossless | "
        f"3D-SFNO RMSE={r0:.4f}->{r1:.6f} (ACC={acc:.6f}) | SHT err={sht_err:.2e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
