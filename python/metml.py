#!/usr/bin/env python3
"""Zero-dependency Python 3 ctypes bridge for `rust-metml` (`libaxiom_ffi`)."""

from __future__ import annotations

import ctypes
import math
import pathlib
import platform
import sys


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
    """Thin, zero-dependency Python binding to `libaxiom_ffi`."""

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
        self._lib.axiom_weather_sht_roundtrip_err.argtypes = [
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.axiom_weather_sht_roundtrip_err.restype = ctypes.c_int32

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

    def sht_roundtrip_err(self, n_lat: int, n_lon: int, l_max: int) -> float:
        out = ctypes.c_double(0.0)
        rc = self._lib.axiom_weather_sht_roundtrip_err(n_lat, n_lon, l_max, ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"axiom_weather_sht_roundtrip_err failed: {rc}")
        return float(out.value)


def main() -> int:
    native = MetMlNative()
    ver = native.abi_version()
    isa = native.active_simd_isa()
    repro = native.repro_sum_f64([1e16, 1.0, 2.0, -1e16])
    assert ver == 0x0000_0200, f"unexpected ABI version {ver:#x}"
    assert repro == 3.0, f"expected 3.0, got {repro}"
    assert native.check_finite_f32([1.0, -2.5, 3.0]) is True
    assert native.check_finite_f32([1.0, float("nan")]) is False
    c = native.gemm_f32([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], 2, 2, 2)
    assert math.isclose(c[0], 19.0, rel_tol=1e-5) and math.isclose(c[3], 50.0, rel_tol=1e-5)
    sht_err = native.sht_roundtrip_err(16, 32, 8)
    assert sht_err < 1e-11, f"SHT error too high: {sht_err}"
    print(
        f"Python ctypes FFI PASSED | ABI=0x{ver:08x} | SIMD='{isa}' | "
        f"0-ULP repro_sum={repro} | GEMM 2x2={c} | SHT err={sht_err:.2e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
