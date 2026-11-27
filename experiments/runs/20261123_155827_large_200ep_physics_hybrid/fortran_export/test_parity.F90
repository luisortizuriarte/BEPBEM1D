! Standalone Fortran 90 parity verification driver for module_sf_bep_bem_ml.
! Build on HPC / Linux / MSYS2 with gfortran or ifx:
!   gfortran -O3 module_sf_bep_bem_ml.F90 test_parity.F90 -o test_parity
!   ./test_parity bep_bem_ml_weights.bin parity_fixture.bin
program test_parity
  use, intrinsic :: iso_fortran_env, only: sp => real32, i4 => int32
  use module_sf_bep_bem_ml
  implicit none

  character(len=256) :: weights_file, fixture_file
  integer(i4) :: n_urb, n_steps
  integer :: iu, ierr, t
  real(sp), allocatable :: x_static(:,:), x_dyn(:,:,:), y_ref(:,:,:), y_got(:,:), h_state(:,:)
  real(sp) :: max_abs_err

  if (command_argument_count() < 2) then
    weights_file = 'bep_bem_ml_weights.bin'
    fixture_file = 'parity_fixture.bin'
  else
    call get_command_argument(1, weights_file)
    call get_command_argument(2, fixture_file)
  end if

  call bep_bem_ml_init(weights_file, ierr)
  if (ierr /= 0) then
    print *, 'ERROR: Failed to read weights file: ', trim(weights_file)
    stop 1
  end if

  open(newunit=iu, file=trim(fixture_file), access='stream', form='unformatted', status='old')
  read(iu) n_urb, n_steps
  allocate(x_static(n_urb, D_STATIC), x_dyn(n_urb, D_DYN, n_steps), &
           y_ref(n_urb, D_OUT, n_steps), y_got(n_urb, D_OUT), h_state(n_urb, D_STATE_ML))
  read(iu) x_static
  read(iu) x_dyn
  read(iu) y_ref
  close(iu)

  call bep_bem_ml_init_state(n_urb, x_static, x_dyn(:,:,1), h_state)
  max_abs_err = 0.0_sp
  do t = 1, n_steps
    call bep_bem_ml_step_tile(n_urb, x_static, x_dyn(:,:,t), h_state, y_got)
    max_abs_err = max(max_abs_err, maxval(abs(y_got - y_ref(:,:,t))))
  end do

  print '(A,ES12.4)', 'Fortran vs PyTorch max abs error = ', max_abs_err
  if (max_abs_err > 1.0e-3_sp) then
    print *, 'PARITY FAILED!'
    stop 2
  else
    print *, 'PARITY PASSED!'
  end if
end program test_parity
