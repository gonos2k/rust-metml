! Fortran 2008 `iso_c_binding` interface module for `rust-metml` (`libmetml_ffi` v0.9).
! Designed for zero-copy integration with operational Fortran NWP models (e.g., KIM, WRF, MPAS).
module axiom_metml_mod
  use, intrinsic :: iso_c_binding
  implicit none
  public

  integer(c_int32_t), parameter :: AXIOM_ABI_VERSION_0_9 = int(z'00000900', c_int32_t)
  integer(c_int32_t), parameter :: METML_ABI_VERSION     = AXIOM_ABI_VERSION_0_9
  integer(c_int32_t), parameter :: AXIOM_OK              = 0_c_int32_t
  integer(c_int32_t), parameter :: AXIOM_ERR_INVALID_ARG = -1_c_int32_t
  integer(c_int32_t), parameter :: AXIOM_ERR_NON_FINITE  = -2_c_int32_t
  integer(c_int32_t), parameter :: AXIOM_ERR_IO          = -3_c_int32_t
  integer(c_int32_t), parameter :: AXIOM_ERR_PANIC       = -99_c_int32_t

  interface
    function axiom_abi_version() bind(C, name="axiom_abi_version") result(ver)
      import :: c_int32_t
      integer(c_int32_t) :: ver
    end function axiom_abi_version

    function axiom_active_simd_isa(buf, buf_len) bind(C, name="axiom_active_simd_isa") result(rc)
      import :: c_char, c_size_t, c_int32_t
      character(kind=c_char), intent(out) :: buf(*)
      integer(c_size_t), value            :: buf_len
      integer(c_int32_t)                  :: rc
    end function axiom_active_simd_isa

    function axiom_repro_sum_f64(ptr, len, out_sum) bind(C, name="axiom_repro_sum_f64") result(rc)
      import :: c_double, c_size_t, c_int32_t
      real(c_double), intent(in)      :: ptr(*)
      integer(c_size_t), value        :: len
      real(c_double), intent(out)     :: out_sum
      integer(c_int32_t)              :: rc
    end function axiom_repro_sum_f64

    function axiom_tensor_check_finite_f32(ptr, len) &
        bind(C, name="axiom_tensor_check_finite_f32") result(rc)
      import :: c_float, c_size_t, c_int32_t
      real(c_float), intent(in)  :: ptr(*)
      integer(c_size_t), value   :: len
      integer(c_int32_t)         :: rc
    end function axiom_tensor_check_finite_f32

    function axiom_gemm_f32(a, b, c, m, k, n) bind(C, name="axiom_gemm_f32") result(rc)
      import :: c_float, c_size_t, c_int32_t
      real(c_float), intent(in)  :: a(*), b(*)
      real(c_float), intent(out) :: c(*)
      integer(c_size_t), value   :: m, k, n
      integer(c_int32_t)         :: rc
    end function axiom_gemm_f32

    function axiom_weather_area_rmse_repro(n_lat, n_lon, pred, truth, out_rmse) &
        bind(C, name="axiom_weather_area_rmse_repro") result(rc)
      import :: c_double, c_size_t, c_int32_t
      integer(c_size_t), value    :: n_lat, n_lon
      real(c_double), intent(in)  :: pred(*), truth(*)
      real(c_double), intent(out) :: out_rmse
      integer(c_int32_t)          :: rc
    end function axiom_weather_area_rmse_repro

    function axiom_weather_acc_repro(n_lat, n_lon, pred, truth, climatology, out_acc) &
        bind(C, name="axiom_weather_acc_repro") result(rc)
      import :: c_double, c_size_t, c_int32_t
      integer(c_size_t), value    :: n_lat, n_lon
      real(c_double), intent(in)  :: pred(*), truth(*), climatology(*)
      real(c_double), intent(out) :: out_acc
      integer(c_int32_t)          :: rc
    end function axiom_weather_acc_repro

    function axiom_weather_sht_roundtrip_err(n_lat, n_lon, l_max, out_max_err) &
        bind(C, name="axiom_weather_sht_roundtrip_err") result(rc)
      import :: c_double, c_size_t, c_int32_t
      integer(c_size_t), value    :: n_lat, n_lon, l_max
      real(c_double), intent(out) :: out_max_err
      integer(c_int32_t)          :: rc
    end function axiom_weather_sht_roundtrip_err

    function axiom_weather_netcdf_write_f64(path, var_name, units, n_channels, n_lat, n_lon, data) &
        bind(C, name="axiom_weather_netcdf_write_f64") result(rc)
      import :: c_char, c_double, c_size_t, c_int32_t
      character(kind=c_char), intent(in) :: path(*), var_name(*), units(*)
      integer(c_size_t), value           :: n_channels, n_lat, n_lon
      real(c_double), intent(in)         :: data(*)
      integer(c_int32_t)                 :: rc
    end function axiom_weather_netcdf_write_f64

    function axiom_weather_netcdf_read_f64(path, var_name, expected_len, out_data) &
        bind(C, name="axiom_weather_netcdf_read_f64") result(rc)
      import :: c_char, c_double, c_size_t, c_int32_t
      character(kind=c_char), intent(in) :: path(*), var_name(*)
      integer(c_size_t), value           :: expected_len
      real(c_double), intent(out)        :: out_data(*)
      integer(c_int32_t)                 :: rc
    end function axiom_weather_netcdf_read_f64

    function axiom_weather_multichannel_sfno_demo( &
        n_channels, n_lat, n_lon, l_max, steps, out_initial_rmse, out_final_rmse, out_final_acc) &
        bind(C, name="axiom_weather_multichannel_sfno_demo") result(rc)
      import :: c_double, c_size_t, c_int32_t
      integer(c_size_t), value    :: n_channels, n_lat, n_lon, l_max, steps
      real(c_double), intent(out) :: out_initial_rmse, out_final_rmse, out_final_acc
      integer(c_int32_t)          :: rc
    end function axiom_weather_multichannel_sfno_demo
  end interface

contains

  ! Safe Fortran string wrapper automatically trimming trailing blanks and appending `c_null_char`.
  function axiom_f_netcdf_write_f64(path, var_name, units, n_channels, n_lat, n_lon, data) result(rc)
    character(len=*), intent(in)    :: path, var_name, units
    integer(c_size_t), intent(in)   :: n_channels, n_lat, n_lon
    real(c_double), intent(in)      :: data(*)
    integer(c_int32_t)              :: rc
    rc = axiom_weather_netcdf_write_f64( &
      trim(path) // c_null_char, &
      trim(var_name) // c_null_char, &
      trim(units) // c_null_char, &
      n_channels, n_lat, n_lon, data)
  end function axiom_f_netcdf_write_f64

  ! Safe Fortran string wrapper automatically trimming trailing blanks and appending `c_null_char`.
  function axiom_f_netcdf_read_f64(path, var_name, expected_len, out_data) result(rc)
    character(len=*), intent(in)    :: path, var_name
    integer(c_size_t), intent(in)   :: expected_len
    real(c_double), intent(out)     :: out_data(*)
    integer(c_int32_t)              :: rc
    rc = axiom_weather_netcdf_read_f64( &
      trim(path) // c_null_char, &
      trim(var_name) // c_null_char, &
      expected_len, out_data)
  end function axiom_f_netcdf_read_f64

end module axiom_metml_mod
