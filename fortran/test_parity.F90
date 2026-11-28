! Standalone Fortran 90 parity verification & CPU latency benchmark for module_sf_bep_bem_ml.
! Build on HPC / Linux / MSYS2 with GNU, Intel, or Cray Fortran:
!   gfortran -O3 module_sf_bep_bem_ml.F90 test_parity.F90 -o test_parity
!   ifx      -O3 module_sf_bep_bem_ml.F90 test_parity.F90 -o test_parity
! Run parity check + 10,000-column throughput benchmark:
!   ./test_parity bep_bem_ml_weights.bin parity_fixture.bin
! Optional 3rd & 4th args: [bench_n_urb] [bench_n_steps] (default: 10000 50)
program test_parity
  use, intrinsic :: iso_fortran_env, only: sp => real32, dp => real64, i4 => int32, i8 => int64
  use module_sf_bep_bem_ml
  implicit none

  character(len=256) :: weights_file, fixture_file, arg_buf
  integer(i4) :: n_urb, n_steps
  integer :: iu, ierr, t, k, bench_n, bench_steps, n_warmup, src_idx, worst_ch, worst_t
  integer(i8) :: c_start, c_end, c_rate
  real(sp), allocatable :: x_static(:,:), x_dyn(:,:,:), y_ref(:,:,:), y_got(:,:), h_state(:,:)
  real(sp), allocatable :: bx_static(:,:), bx_dyn(:,:), by_out(:,:), bh_state(:,:)
  real(sp) :: y_std(D_OUT), diff_abs, diff_norm
  real(sp) :: step0_norm_err, max_norm_err, max_abs_err
  real(dp) :: elapsed_s, us_per_col, mcol_per_s, checksum

  weights_file = 'bep_bem_ml_weights.bin'
  fixture_file = 'parity_fixture.bin'
  bench_n      = 10000
  bench_steps  = 50

  if (command_argument_count() >= 1) call get_command_argument(1, weights_file)
  if (command_argument_count() >= 2) call get_command_argument(2, fixture_file)
  if (command_argument_count() >= 3) then
    call get_command_argument(3, arg_buf)
    read(arg_buf, *, iostat=ierr) bench_n
    if (ierr /= 0 .or. bench_n < 0) bench_n = 10000
  end if
  if (command_argument_count() >= 4) then
    call get_command_argument(4, arg_buf)
    read(arg_buf, *, iostat=ierr) bench_steps
    if (ierr /= 0 .or. bench_steps < 1) bench_steps = 50
  end if

  call bep_bem_ml_init(weights_file, ierr)
  if (ierr /= 0) then
    print *, 'ERROR: Failed to read weights file: ', trim(weights_file)
    stop 1
  end if
  call bep_bem_ml_get_y_std(y_std)

  open(newunit=iu, file=trim(fixture_file), access='stream', form='unformatted', &
       convert='little_endian', status='old', iostat=ierr)
  if (ierr /= 0) then
    print *, 'ERROR: Failed to read fixture file: ', trim(fixture_file)
    stop 1
  end if
  read(iu) n_urb, n_steps
  allocate(x_static(n_urb, D_STATIC), x_dyn(n_urb, D_DYN, n_steps), &
           y_ref(n_urb, D_OUT, n_steps), y_got(n_urb, D_OUT), h_state(n_urb, D_STATE_ML))
  read(iu) x_static
  read(iu) x_dyn
  read(iu) y_ref
  close(iu)

  ! --- 1. Multi-step autoregressive parity check against PyTorch reference ---
  call bep_bem_ml_init_state(n_urb, x_static, x_dyn(:,:,1), h_state)
  step0_norm_err = 0.0_sp
  max_norm_err   = 0.0_sp
  max_abs_err    = 0.0_sp
  worst_ch       = 1
  worst_t        = 1

  do t = 1, n_steps
    call bep_bem_ml_step_tile(n_urb, x_static, x_dyn(:,:,t), h_state, y_got)
    do k = 1, D_OUT
      diff_abs  = maxval(abs(y_got(:, k) - y_ref(:, k, t)))
      diff_norm = diff_abs / max(y_std(k), 1.0e-12_sp)
      if (t == 1) step0_norm_err = max(step0_norm_err, diff_norm)
      if (diff_norm > max_norm_err) then
        max_norm_err = diff_norm
        worst_ch     = k
        worst_t      = t
      end if
      max_abs_err = max(max_abs_err, diff_abs)
    end do
  end do

  print '(A,I0,A,I0,A)', 'Parity rollout: N_urb = ', n_urb, ', N_steps = ', n_steps, ' (32-bit IEEE-754)'
  print '(A,ES12.4)',    '  Step-0 max normalized error    = ', step0_norm_err
  print '(A,ES12.4,A,I0,A,I0,A)', '  Rollout max normalized error   = ', max_norm_err, &
        '  (channel ', worst_ch, ', step ', worst_t, ')'
  print '(A,ES12.4)',    '  Rollout max raw physical error = ', max_abs_err

  if (step0_norm_err > 5.0e-4_sp .or. max_norm_err > 2.0e-3_sp) then
    print *, 'PARITY FAILED!'
    stop 2
  else
    print *, 'PARITY PASSED!'
  end if

  ! --- 2. Native compiled Fortran tile-batched CPU latency benchmark ---
  if (bench_n > 0) then
    allocate(bx_static(bench_n, D_STATIC), bx_dyn(bench_n, D_DYN), &
             by_out(bench_n, D_OUT), bh_state(bench_n, D_STATE_ML))
    do k = 1, bench_n
      src_idx = mod(k - 1, n_urb) + 1
      bx_static(k, :) = x_static(src_idx, :)
      bx_dyn(k, :)    = x_dyn(src_idx, :, 1)
    end do
    call bep_bem_ml_init_state(bench_n, bx_static, bx_dyn, bh_state)

    n_warmup = 5
    do t = 1, n_warmup
      call bep_bem_ml_step_tile(bench_n, bx_static, bx_dyn, bh_state, by_out)
    end do

    checksum = 0.0_dp
    call system_clock(c_start, c_rate)
    do t = 1, bench_steps
      call bep_bem_ml_step_tile(bench_n, bx_static, bx_dyn, bh_state, by_out)
      checksum = checksum + real(by_out(1, D_OUT), dp)
    end do
    call system_clock(c_end)

    elapsed_s  = real(c_end - c_start, dp) / real(c_rate, dp)
    us_per_col = (elapsed_s * 1.0e6_dp) / (real(bench_n, dp) * real(bench_steps, dp))
    mcol_per_s = (real(bench_n, dp) * real(bench_steps, dp)) / max(elapsed_s, 1.0e-12_dp) / 1.0e6_dp

    print '(A)', ''
    print '(A,I0,A,I0,A)', 'Native Fortran Throughput Benchmark (N_urb = ', bench_n, ', steps = ', bench_steps, '):'
    print '(A,F10.3,A)',   '  Total elapsed time = ', elapsed_s * 1.0e3_dp, ' ms'
    print '(A,F10.4,A)',   '  Latency per column = ', us_per_col, ' us/col'
    print '(A,F10.4,A)',   '  Throughput         = ', mcol_per_s, ' Mcol/s'
    print '(A,ES12.4)',    '  Anti-DCE checksum  = ', checksum
    deallocate(bx_static, bx_dyn, by_out, bh_state)
  end if
end program test_parity
