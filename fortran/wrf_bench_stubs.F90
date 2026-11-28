! Minimal WRF runtime stubs for standalone compiled Fortran-vs-Fortran benchmarking
! of WRF's native module_sf_bep_bem.F against module_sf_bep_bem_ml.F90.
module module_wrf_error
  implicit none
contains
  subroutine wrf_error_fatal(str)
    character(len=*), intent(in) :: str
    write(*, '(A)') 'WRF_ERROR_FATAL: ' // trim(str)
    stop 1
  end subroutine wrf_error_fatal

  subroutine wrf_message(str)
    character(len=*), intent(in) :: str
    if (len_trim(str) < 0) write(*, '(A)') trim(str)
  end subroutine wrf_message

  subroutine wrf_debug(level, str)
    integer, intent(in) :: level
    character(len=*), intent(in) :: str
    if (level < 0) write(*, '(A)') trim(str)
  end subroutine wrf_debug
end module module_wrf_error

module module_model_constants
  implicit none
  real, parameter :: piconst = 3.14159265358979323846
end module module_model_constants
