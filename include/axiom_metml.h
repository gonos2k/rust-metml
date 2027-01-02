#ifndef AXIOM_METML_H
#define AXIOM_METML_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AXIOM_ABI_VERSION     0x00000700u
#define METML_ABI_VERSION     0x00000700u
#define AXIOM_ABI_VERSION_0_7 0x00000700u

#define AXIOM_OK              0
#define AXIOM_ERR_INVALID_ARG (-1)
#define AXIOM_ERR_NON_FINITE  (-2)
#define AXIOM_ERR_IO          (-3)
#define AXIOM_ERR_PANIC       (-99)

uint32_t axiom_abi_version(void);
int32_t  axiom_active_simd_isa(char *buf, size_t buf_len);
int32_t  axiom_repro_sum_f64(const double *ptr, size_t len, double *out_sum);
int32_t  axiom_tensor_check_finite_f32(const float *ptr, size_t len);
int32_t  axiom_gemm_f32(const float *a, const float *b, float *c, size_t m, size_t k, size_t n);

int32_t  axiom_weather_area_rmse_repro(
    size_t n_lat, size_t n_lon, const double *pred, const double *truth, double *out_rmse
);
int32_t  axiom_weather_acc_repro(
    size_t n_lat,
    size_t n_lon,
    const double *pred,
    const double *truth,
    const double *climatology,
    double *out_acc
);
int32_t  axiom_weather_sht_roundtrip_err(
    size_t n_lat, size_t n_lon, size_t l_max, double *out_max_err
);
int32_t  axiom_weather_netcdf_write_f64(
    const char *path,
    const char *var_name,
    const char *units,
    size_t n_channels,
    size_t n_lat,
    size_t n_lon,
    const double *data
);
int32_t  axiom_weather_netcdf_read_f64(
    const char *path,
    const char *var_name,
    size_t expected_len,
    double *out_data
);
int32_t  axiom_weather_multichannel_sfno_demo(
    size_t n_channels,
    size_t n_lat,
    size_t n_lon,
    size_t l_max,
    size_t steps,
    double *out_initial_rmse,
    double *out_final_rmse,
    double *out_final_acc
);

#ifdef __cplusplus
}
#endif

#endif /* AXIOM_METML_H */
