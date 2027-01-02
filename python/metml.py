#!/usr/bin/env python3
"""Zero-dependency Python 3 ctypes bridge for `rust-metml` (`libmetml_ffi` v0.9)."""

from __future__ import annotations

import ctypes
import math
import pathlib
import platform
import sys
import tempfile

AXIOM_ABI_VERSION = 0x0000_0900
METML_ABI_VERSION = AXIOM_ABI_VERSION


def _default_lib_path() -> pathlib.Path:
    root = pathlib.Path(__file__).resolve().parent.parent
    ext = {"Linux": "so", "Darwin": "dylib", "Windows": "dll"}.get(platform.system(), "so")
    prefix = "" if platform.system() == "Windows" else "lib"
    for profile in ("release", "debug"):
        cand = root / "target" / profile / f"{prefix}metml_ffi.{ext}"
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Could not find {prefix}metml_ffi.{ext}. Build first with: cargo build --release -p metml-ffi"
    )


def _require_non_neg_int(name: str, val: int, minimum: int = 0) -> int:
    if (
        not isinstance(val, int)
        or isinstance(val, bool)
        or val < minimum
        or not (val < (1 << (ctypes.sizeof(ctypes.c_size_t) * 8)))
    ):
        raise ValueError(
            f"{name} must be an int >= {minimum} fitting in c_size_t, got {val!r}"
        )
    return val


def _encode_c_str(name: str, val: str) -> bytes:
    if not isinstance(val, str) or not val or "\x00" in val:
        raise ValueError(f"{name} must be a non-empty UTF-8 string without embedded NUL bytes")
    return val.encode("utf-8")


class MetMlNative:
    """Thin, zero-dependency, memory-safe Python binding to `libmetml_ffi` (v0.7 ABI)."""

    def __init__(self, lib_path: pathlib.Path | None = None) -> None:
        path = lib_path or _default_lib_path()
        self._lib = ctypes.CDLL(str(path))
        self._lib.axiom_abi_version.argtypes = []
        self._lib.axiom_abi_version.restype = ctypes.c_uint32
        # Mutable output buffer MUST be POINTER(c_char), never c_char_p (prevents mutating Python bytes).
        self._lib.axiom_active_simd_isa.argtypes = [
            ctypes.POINTER(ctypes.c_char),
            ctypes.c_size_t,
        ]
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
        self._lib.axiom_weather_area_rmse_repro.argtypes = [
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.axiom_weather_area_rmse_repro.restype = ctypes.c_int32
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

        ver = self.abi_version()
        if ver != AXIOM_ABI_VERSION:
            raise RuntimeError(
                f"libmetml_ffi ABI mismatch: expected 0x{AXIOM_ABI_VERSION:08x}, loaded 0x{ver:08x}"
            )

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
        rc = self._lib.axiom_tensor_check_finite_f32(arr, len(values))
        if rc == 0:
            return True
        if rc == -2:
            return False
        raise RuntimeError(f"axiom_tensor_check_finite_f32 failed: {rc}")

    def gemm_f32(self, a: list[float], b: list[float], m: int, k: int, n: int) -> list[float]:
        _require_non_neg_int("m", m, 0)
        _require_non_neg_int("k", k, 0)
        _require_non_neg_int("n", n, 0)
        if len(a) != m * k:
            raise ValueError(f"gemm_f32 expected len(a) == m*k ({m * k}), got {len(a)}")
        if len(b) != k * n:
            raise ValueError(f"gemm_f32 expected len(b) == k*n ({k * n}), got {len(b)}")
        a_arr = (ctypes.c_float * (m * k))(*a)
        b_arr = (ctypes.c_float * (k * n))(*b)
        c_arr = (ctypes.c_float * (m * n))()
        rc = self._lib.axiom_gemm_f32(a_arr, b_arr, c_arr, m, k, n)
        if rc != 0:
            raise RuntimeError(f"axiom_gemm_f32 failed: {rc}")
        return list(c_arr)

    def weather_area_rmse_repro(
        self, n_lat: int, n_lon: int, pred: list[float], truth: list[float]
    ) -> float:
        _require_non_neg_int("n_lat", n_lat, 2)
        _require_non_neg_int("n_lon", n_lon, 2)
        n = n_lat * n_lon
        if len(pred) != n or len(truth) != n:
            raise ValueError(
                f"weather_area_rmse_repro expected pred/truth length {n}, got {len(pred)}/{len(truth)}"
            )
        p_arr = (ctypes.c_double * n)(*pred)
        t_arr = (ctypes.c_double * n)(*truth)
        out = ctypes.c_double(0.0)
        rc = self._lib.axiom_weather_area_rmse_repro(
            n_lat, n_lon, p_arr, t_arr, ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"axiom_weather_area_rmse_repro failed: {rc}")
        return float(out.value)

    def weather_acc_repro(
        self, n_lat: int, n_lon: int, pred: list[float], truth: list[float], climo: list[float]
    ) -> float:
        _require_non_neg_int("n_lat", n_lat, 2)
        _require_non_neg_int("n_lon", n_lon, 2)
        n = n_lat * n_lon
        if len(pred) != n or len(truth) != n or len(climo) != n:
            raise ValueError(
                f"weather_acc_repro expected pred/truth/climo length {n}, "
                f"got {len(pred)}/{len(truth)}/{len(climo)}"
            )
        p_arr = (ctypes.c_double * n)(*pred)
        t_arr = (ctypes.c_double * n)(*truth)
        c_arr = (ctypes.c_double * n)(*climo)
        out = ctypes.c_double(0.0)
        rc = self._lib.axiom_weather_acc_repro(n_lat, n_lon, p_arr, t_arr, c_arr, ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"axiom_weather_acc_repro failed: {rc}")
        return float(out.value)

    def sht_roundtrip_err(self, n_lat: int, n_lon: int, l_max: int) -> float:
        _require_non_neg_int("n_lat", n_lat, 4)
        _require_non_neg_int("n_lon", n_lon, 8)
        _require_non_neg_int("l_max", l_max, 0)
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
        _require_non_neg_int("n_channels", n_channels, 1)
        _require_non_neg_int("n_lat", n_lat, 2)
        _require_non_neg_int("n_lon", n_lon, 2)
        expected = n_channels * n_lat * n_lon
        if len(values) != expected:
            raise ValueError(
                f"write_netcdf_f64 expected len(values) == n_channels*n_lat*n_lon ({expected}), "
                f"got {len(values)}"
            )
        arr = (ctypes.c_double * expected)(*values)
        rc = self._lib.axiom_weather_netcdf_write_f64(
            _encode_c_str("path", str(path)),
            _encode_c_str("var_name", var_name),
            _encode_c_str("units", units),
            n_channels,
            n_lat,
            n_lon,
            arr,
        )
        if rc != 0:
            raise RuntimeError(f"axiom_weather_netcdf_write_f64 failed: {rc}")

    def read_netcdf_f64(self, path: pathlib.Path, var_name: str, expected_len: int) -> list[float]:
        _require_non_neg_int("expected_len", expected_len, 1)
        out = (ctypes.c_double * expected_len)()
        rc = self._lib.axiom_weather_netcdf_read_f64(
            _encode_c_str("path", str(path)),
            _encode_c_str("var_name", var_name),
            expected_len,
            out,
        )
        if rc != 0:
            raise RuntimeError(f"axiom_weather_netcdf_read_f64 failed: {rc}")
        return list(out)

    def multichannel_sfno_demo(
        self, n_channels: int, n_lat: int, n_lon: int, l_max: int, steps: int
    ) -> tuple[float, float, float]:
        _require_non_neg_int("n_channels", n_channels, 1)
        _require_non_neg_int("n_lat", n_lat, 4)
        _require_non_neg_int("n_lon", n_lon, 8)
        _require_non_neg_int("l_max", l_max, 0)
        _require_non_neg_int("steps", steps, 1)
        r0 = ctypes.c_double(0.0)
        r1 = ctypes.c_double(0.0)
        acc = ctypes.c_double(0.0)
        rc = self._lib.axiom_weather_multichannel_sfno_demo(
            n_channels,
            n_lat,
            n_lon,
            l_max,
            steps,
            ctypes.byref(r0),
            ctypes.byref(r1),
            ctypes.byref(acc),
        )
        if rc != 0:
            raise RuntimeError(f"axiom_weather_multichannel_sfno_demo failed: {rc}")
        return float(r0.value), float(r1.value), float(acc.value)


def main() -> int:
    native = MetMlNative()
    ver = native.abi_version()
    isa = native.active_simd_isa()
    repro = native.repro_sum_f64([1e16, 1.0, 2.0, -1e16])
    assert ver == AXIOM_ABI_VERSION, f"unexpected ABI version {ver:#x}"
    assert repro == 3.0, f"expected 3.0, got {repro}"
    assert native.check_finite_f32([1.0, -2.5, 3.0]) is True
    assert native.check_finite_f32([1.0, float("nan")]) is False
    c = native.gemm_f32([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], 2, 2, 2)
    assert math.isclose(c[0], 19.0, rel_tol=1e-5) and math.isclose(c[3], 50.0, rel_tol=1e-5)

    # Adversarial checks: negative dims, c_size_t overflow, and short buffers must raise ValueError before crossing FFI
    oversized_size_t = 1 << (ctypes.sizeof(ctypes.c_size_t) * 8)
    for bad_call in (
        lambda: native.gemm_f32([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], -2, -2, 1),
        lambda: native.sht_roundtrip_err(16, 32, oversized_size_t),
        lambda: native.weather_area_rmse_repro(4, 8, [1.0] * 32, [1.0] * 10),
    ):
        try:
            bad_call()
            raise AssertionError("expected ValueError on malformed FFI dimensions")
        except ValueError:
            pass

    rmse0 = native.weather_area_rmse_repro(4, 8, [280.0] * 32, [280.0] * 32)
    assert rmse0 == 0.0
    sht_err = native.sht_roundtrip_err(16, 32, 8)
    assert sht_err < 1e-11, f"SHT error too high: {sht_err}"

    with tempfile.TemporaryDirectory() as tmpdir:
        nc_file = pathlib.Path(tmpdir) / "kim_state.nc"
        # Adversarial check: short payload must be rejected before FFI (C-SYS-03 regression test)
        try:
            native.write_netcdf_f64(nc_file, "kim_3d", "m2 s-2", 2, 8, 16, [1.0, 2.0])
            raise AssertionError("expected ValueError on short NetCDF write buffer")
        except ValueError:
            pass

        payload = [math.sin(0.1 * i) for i in range(2 * 8 * 16)]
        native.write_netcdf_f64(nc_file, "kim_3d", "m2 s-2", 2, 8, 16, payload)
        assert nc_file.read_bytes()[:4] == b"CDF\x01", "expected NetCDF-3 Classic header"
        restored = native.read_netcdf_f64(nc_file, "kim_3d", len(payload))
        assert restored == payload, "NetCDF-3 FFI roundtrip mismatch"

    r0, r1, acc = native.multichannel_sfno_demo(3, 12, 24, 6, 60)
    assert r1 < r0 * 0.05 and acc > 0.999, f"SFNO FFI convergence unexpected: {r0} -> {r1}, acc={acc}"

    print(
        f"Python ctypes FFI PASSED | ABI=0x{ver:08x} | SIMD='{isa}' | "
        f"repro_sum={repro} | NetCDF-3='CDF\\x01' lossless | "
        f"3D-SFNO RMSE={r0:.4f}->{r1:.6f} (ACC={acc:.6f}) | SHT err={sht_err:.2e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
