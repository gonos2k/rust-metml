! Fortran 2008 integration test verifying KIM-style NWP interoperability with `libaxiom_ffi`.
program test_kim_bridge
  use, intrinsic :: iso_c_binding
  use axiom_metml_mod
  implicit none

  integer(c_int32_t) :: ver, rc
  real(c_double)     :: ill(4), sum_out, sht_err, r0, r1, acc
  real(c_double)     :: field(32), loaded(32)
  integer            :: i

  ver = axiom_abi_version()
  if (ver /= AXIOM_ABI_VERSION_0_3) error stop "Fortran ABI version mismatch"

  ill = [1.0d16, 1.0d0, 2.0d0, -1.0d16]
  rc = axiom_repro_sum_f64(ill, 4_c_size_t, sum_out)
  if (rc /= AXIOM_OK .or. abs(sum_out - 3.0d0) > 1.0d-15) error stop "0-ULP repro_sum failed"

  rc = axiom_weather_sht_roundtrip_err(16_c_size_t, 32_c_size_t, 8_c_size_t, sht_err)
  if (rc /= AXIOM_OK .or. sht_err > 1.0d-11) error stop "SHT roundtrip failed"

  do i = 1, 32
    field(i) = 5000.0d0 + dble(i) * 1.5d0
    loaded(i) = 0.0d0
  end do

  rc = axiom_weather_netcdf_write_f64( &
    "/tmp/kim_fortran_test.nc" // c_null_char, &
    "z500" // c_null_char, &
    "m2 s-2" // c_null_char, &
    1_c_size_t, 4_c_size_t, 8_c_size_t, field)
  if (rc /= AXIOM_OK) error stop "Fortran NetCDF-3 write failed"

  rc = axiom_weather_netcdf_read_f64( &
    "/tmp/kim_fortran_test.nc" // c_null_char, &
    "z500" // c_null_char, 32_c_size_t, loaded)
  if (rc /= AXIOM_OK) error stop "Fortran NetCDF-3 read failed"

  if (maxval(abs(field - loaded)) > 0.0d0) error stop "Fortran NetCDF-3 roundtrip not lossless"

  rc = axiom_weather_multichannel_sfno_demo( &
    3_c_size_t, 12_c_size_t, 24_c_size_t, 6_c_size_t, 60_c_size_t, r0, r1, acc)
  if (rc /= AXIOM_OK .or. r1 >= r0 * 0.05d0 .or. acc < 0.999d0) then
    error stop "Fortran 3D-SFNO convergence check failed"
  end if

  write(*, '(A,Z8.8,A,F5.1,A,F7.4,A,F9.6,A,ES9.2)') &
    "Fortran 2008 KIM FFI PASSED | ABI=0x", ver, " | 0-ULP sum=", sum_out, &
    " | 3D-SFNO RMSE=", r0, "->", r1, " | SHT err=", sht_err
end program test_kim_bridge
