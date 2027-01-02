! Fortran 2008 integration test verifying KIM-style NWP interoperability with `libmetml_ffi` (v0.6).
program test_kim_bridge
  use, intrinsic :: iso_c_binding
  use axiom_metml_mod
  implicit none

  integer(c_int32_t) :: ver, rc
  real(c_double)     :: ill(4), sum_out, sht_err, r0, r1, acc
  real(c_double)     :: field(32), loaded(32)
  integer            :: i, unit_no
  character(len=128) :: nc_path

  ver = axiom_abi_version()
  if (ver /= AXIOM_ABI_VERSION_0_6) error stop "Fortran ABI version mismatch"

  ill = [1.0d16, 1.0d0, 2.0d0, -1.0d16]
  rc = axiom_repro_sum_f64(ill, 4_c_size_t, sum_out)
  if (rc /= AXIOM_OK .or. abs(sum_out - 3.0d0) > 1.0d-15) error stop "repro_sum failed"

  rc = axiom_weather_sht_roundtrip_err(16_c_size_t, 32_c_size_t, 8_c_size_t, sht_err)
  if (rc /= AXIOM_OK .or. sht_err > 1.0d-11) error stop "SHT roundtrip failed"

  do i = 1, 32
    field(i) = 5000.0d0 + dble(i) * 1.5d0
    loaded(i) = 0.0d0
  end do

  nc_path = "/tmp/kim_fortran_v06_test.nc"
  rc = axiom_f_netcdf_write_f64(nc_path, "z500", "m2 s-2", 1_c_size_t, 4_c_size_t, 8_c_size_t, field)
  if (rc /= AXIOM_OK) error stop "Fortran NetCDF-3 write failed"

  rc = axiom_f_netcdf_read_f64(nc_path, "z500", 32_c_size_t, loaded)
  open(newunit=unit_no, file=trim(nc_path), status="old", iostat=i)
  if (i == 0) close(unit_no, status="delete")
  if (rc /= AXIOM_OK) error stop "Fortran NetCDF-3 read failed"

  if (maxval(abs(field - loaded)) > 0.0d0) error stop "Fortran NetCDF-3 roundtrip not lossless"

  rc = axiom_weather_multichannel_sfno_demo( &
    3_c_size_t, 12_c_size_t, 24_c_size_t, 6_c_size_t, 60_c_size_t, r0, r1, acc)
  if (rc /= AXIOM_OK .or. r1 >= r0 * 0.05d0 .or. acc < 0.999d0) then
    error stop "Fortran 3D-SFNO convergence check failed"
  end if

  write(*, '(A,Z8.8,A,F5.1,A,F7.4,A,F9.6,A,ES9.2)') &
    "Fortran 2008 KIM FFI PASSED | ABI=0x", ver, " | repro_sum=", sum_out, &
    " | 3D-SFNO RMSE=", r0, "->", r1, " | SHT err=", sht_err
end program test_kim_bridge
