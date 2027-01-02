/* Strict C99 ABI integration & adversarial test for `libmetml_ffi` (rust-metml v0.7). */
#include "../include/axiom_metml.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    uint32_t ver = axiom_abi_version();
    assert(ver == AXIOM_ABI_VERSION_0_7);

    char isa_buf[128];
    int32_t isa_len = axiom_active_simd_isa(isa_buf, sizeof(isa_buf));
    assert(isa_len > 0);
    assert(axiom_active_simd_isa(NULL, 16) == AXIOM_ERR_INVALID_ARG);
    assert(axiom_active_simd_isa(isa_buf, 0) == AXIOM_ERR_INVALID_ARG);

    const double ill[4] = {1e16, 1.0, 2.0, -1e16};
    double sum_out = 0.0;
    assert(axiom_repro_sum_f64(ill, 4, &sum_out) == AXIOM_OK);
    assert(sum_out == 3.0);
    assert(axiom_repro_sum_f64(NULL, 4, &sum_out) == AXIOM_ERR_INVALID_ARG);
    assert(axiom_repro_sum_f64(ill, SIZE_MAX / 2, &sum_out) == AXIOM_ERR_INVALID_ARG);

    const float ok_vec[3] = {1.0f, -2.0f, 3.5f};
    const float nan_vec[2] = {1.0f, (float)NAN};
    assert(axiom_tensor_check_finite_f32(ok_vec, 3) == AXIOM_OK);
    assert(axiom_tensor_check_finite_f32(nan_vec, 2) == AXIOM_ERR_NON_FINITE);

    const float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float b[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    assert(axiom_gemm_f32(a, b, c, 2, 2, 2) == AXIOM_OK);
    assert(fabsf(c[0] - 19.0f) < 1e-4f && fabsf(c[3] - 50.0f) < 1e-4f);
    /* Adversarial: output aliasing input A or B, and overflowing dimensions, must be rejected. */
    assert(axiom_gemm_f32(c, b, c, 2, 2, 2) == AXIOM_ERR_INVALID_ARG);
    assert(axiom_gemm_f32(a, c, c, 2, 2, 2) == AXIOM_ERR_INVALID_ARG);
    assert(axiom_gemm_f32(a, b, c, SIZE_MAX, 2, 2) == AXIOM_ERR_INVALID_ARG);

    double sht_err = 1.0;
    assert(axiom_weather_sht_roundtrip_err(16, 32, 8, &sht_err) == AXIOM_OK);
    assert(sht_err < 1e-11);
    assert(axiom_weather_sht_roundtrip_err(1000000, 1000000, 8, &sht_err) == AXIOM_ERR_INVALID_ARG);

    char nc_path[256];
    snprintf(nc_path, sizeof(nc_path), "/tmp/axiom_c99_bridge_v06_%p.nc", (void *)&ver);
    double field[32];
    double loaded[32];
    for (size_t i = 0; i < 32; ++i) {
        field[i] = 250.0 + 0.5 * (double)i;
        loaded[i] = 0.0;
    }
    double rmse_zero = 1.0;
    assert(axiom_weather_area_rmse_repro(4, 8, field, field, &rmse_zero) == AXIOM_OK);
    assert(rmse_zero == 0.0);

    assert(axiom_weather_netcdf_write_f64(nc_path, "t850", "K", 1, 4, 8, field) == AXIOM_OK);
    assert(axiom_weather_netcdf_read_f64(nc_path, "t850", 32, loaded) == AXIOM_OK);
    remove(nc_path);
    for (size_t i = 0; i < 32; ++i) {
        assert(loaded[i] == field[i]);
    }

    double r0 = 0.0, r1 = 0.0, acc = 0.0;
    assert(axiom_weather_multichannel_sfno_demo(3, 12, 24, 6, 60, &r0, &r1, &acc) == AXIOM_OK);
    assert(r1 < r0 * 0.05 && acc > 0.999);

    printf(
        "C99 FFI PASSED | ABI=0x%08x | SIMD='%s' | repro_sum=%.1f | NetCDF-3 OK | 3D-SFNO RMSE=%.4f->%.6f\n",
        ver, isa_buf, sum_out, r0, r1
    );
    return 0;
}
