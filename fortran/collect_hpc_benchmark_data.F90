! =============================================================================
! collect_hpc_benchmark_data.F90
!
! Generates structured CSV datasets for publication-grade HPC performance and
! WRF v4.7.1 hook validation figures:
!   1. <prefix>_lcz.csv     : All 10 WUDAPT LCZ classes + Mixed LCZ 1-10
!                             (WRF BEP_BEM vs BEP_BEM_ML kernel & hook)
!   2. <prefix>_scaling.csv : Tile-batch scaling N_urb = 16..10000
!   3. <prefix>_cadence.csv : End-to-end WRF BEP_BEM() hook latency across
!                             nested timesteps dt = 300, 60, 12, 2.4 s
!   4. <prefix>_diurnal.csv : 24-hour diurnal physical verification (after 24h
!                             spinup) for LCZ 1, 2, 6 (use_bep_bem_ml=0 vs 1)
! =============================================================================
program collect_hpc_benchmark_data
  use, intrinsic :: iso_fortran_env, only: sp => real32, dp => real64, i4 => int32, i8 => int64
  use module_bep_bem_helper, only: nurbm
  use module_sf_urban,       only: urban_param_init, urban_var_init
  use module_sf_bep_bem,     only: BEP_BEM
  use module_sf_bep_bem_ml
  implicit none

  integer, parameter :: num_soil_layers = 4
  integer, parameter :: num_urban_ndm   = 2
  integer, parameter :: num_urban_nz    = 18
  integer, parameter :: num_urban_nwr   = 10
  integer, parameter :: num_urban_ng    = 10
  integer, parameter :: num_urban_nf    = 10
  integer, parameter :: num_urban_ngb   = 10
  integer, parameter :: num_urban_ngr   = 10
  integer, parameter :: num_urban_nbui  = 15
  integer, parameter :: num_urban_hi    = 15

  integer, parameter :: urban_map_zrd  = num_urban_ndm * num_urban_nwr * num_urban_nz
  integer, parameter :: urban_map_zwd  = num_urban_ndm * num_urban_nwr * num_urban_nz * num_urban_nbui
  integer, parameter :: urban_map_gd   = num_urban_ndm * num_urban_ng
  integer, parameter :: urban_map_zd   = num_urban_ndm * num_urban_nz  * num_urban_nbui
  integer, parameter :: urban_map_zdf  = num_urban_ndm * num_urban_nz
  integer, parameter :: urban_map_bd   = num_urban_nz  * num_urban_nbui
  integer, parameter :: urban_map_wd   = num_urban_ndm * num_urban_nz  * num_urban_nbui
  integer, parameter :: urban_map_gbd  = num_urban_ndm * num_urban_ngb * num_urban_nbui
  integer, parameter :: urban_map_fbd  = num_urban_ndm * (num_urban_nz - 1) * num_urban_nf * num_urban_nbui
  integer, parameter :: urban_map_zgrd = num_urban_ndm * num_urban_ngr * num_urban_nz

  integer, parameter :: nx = 10, ny = 10, nz_m = 35
  integer, parameter :: ids = 1, ide = nx, jds = 1, jde = ny, kds = 1, kde = nz_m + 1
  integer, parameter :: ims = 1, ime = nx, jms = 1, jme = ny, kms = 1, kme = nz_m + 1
  integer, parameter :: its = 1, ite = nx, jts = 1, jte = ny, kts = 1, kte = nz_m
  integer, parameter :: n_tile = nx * ny

  character(len=256) :: weights_file, fixture_file, out_prefix
  integer :: do_full_hook

  real :: dzr(num_soil_layers), dzb(num_soil_layers), dzg(num_soil_layers)
  real :: tsk(ims:ime, jms:jme), tslb(ims:ime, num_soil_layers, jms:jme), tmn(ims:ime, jms:jme)
  integer :: ivgtyp(ims:ime, jms:jme), utype_urb2d(ims:ime, jms:jme)
  real :: frc_urb2d(ims:ime, jms:jme)

  real :: dz8w(ims:ime, kms:kme, jms:jme)
  real :: u_phy(ims:ime, kms:kme, jms:jme), v_phy(ims:ime, kms:kme, jms:jme)
  real :: th_phy(ims:ime, kms:kme, jms:jme), rho(ims:ime, kms:kme, jms:jme)
  real :: p_phy(ims:ime, kms:kme, jms:jme), qv_phy(ims:ime, kms:kme, jms:jme)
  real :: swdown(ims:ime, jms:jme), glw(ims:ime, jms:jme)
  real :: swddir(ims:ime, jms:jme), swddif(ims:ime, jms:jme), rainbl(ims:ime, jms:jme)
  real :: xlong(ims:ime, jms:jme), xlat(ims:ime, jms:jme)
  real :: cosz_urb2d(ims:ime, jms:jme), omg_urb2d(ims:ime, jms:jme)

  real :: xxxr_urb2d(ims:ime, jms:jme), xxxb_urb2d(ims:ime, jms:jme)
  real :: xxxg_urb2d(ims:ime, jms:jme), xxxc_urb2d(ims:ime, jms:jme)
  real :: tr_urb2d(ims:ime, jms:jme), tb_urb2d(ims:ime, jms:jme), tg_urb2d(ims:ime, jms:jme)
  real :: tc_urb2d(ims:ime, jms:jme), qc_urb2d(ims:ime, jms:jme)
  real :: trl_urb3d(ims:ime, num_soil_layers, jms:jme)
  real :: tbl_urb3d(ims:ime, num_soil_layers, jms:jme)
  real :: tgl_urb3d(ims:ime, num_soil_layers, jms:jme)
  real :: sh_urb2d(ims:ime, jms:jme), lh_urb2d(ims:ime, jms:jme), g_urb2d(ims:ime, jms:jme)
  real :: rn_urb2d(ims:ime, jms:jme), ts_urb2d(ims:ime, jms:jme)
  real :: smois_urb(ims:ime, num_soil_layers, jms:jme)
  real :: lp_urb2d(ims:ime, jms:jme), lb_urb2d(ims:ime, jms:jme), hgt_urb2d(ims:ime, jms:jme)
  real :: mh_urb2d(ims:ime, jms:jme), stdh_urb2d(ims:ime, jms:jme), lf_urb2d(ims:ime, jms:jme)
  real :: hi_urb2d(ims:ime, num_urban_hi, jms:jme)
  real :: cmcr_urb2d(ims:ime, jms:jme), tgr_urb2d(ims:ime, jms:jme)
  real :: tgrl_urb3d(ims:ime, num_soil_layers, jms:jme), smr_urb3d(ims:ime, num_soil_layers, jms:jme)
  real :: drelr_urb2d(ims:ime, jms:jme), drelb_urb2d(ims:ime, jms:jme), drelg_urb2d(ims:ime, jms:jme)
  real :: flxhumr_urb2d(ims:ime, jms:jme), flxhumb_urb2d(ims:ime, jms:jme), flxhumg_urb2d(ims:ime, jms:jme)

  real, allocatable :: trb_urb4d(:,:,:), tw1_urb4d(:,:,:), tw2_urb4d(:,:,:), tgb_urb4d(:,:,:)
  real, allocatable :: tlev_urb3d(:,:,:), qlev_urb3d(:,:,:), tw1lev_urb3d(:,:,:), tw2lev_urb3d(:,:,:)
  real, allocatable :: tglev_urb3d(:,:,:), tflev_urb3d(:,:,:)
  real, allocatable :: sf_ac_urb3d(:,:), lf_ac_urb3d(:,:), cm_ac_urb3d(:,:)
  real, allocatable :: sfvent_urb3d(:,:), lfvent_urb3d(:,:)
  real, allocatable :: sfwin1_urb3d(:,:,:), sfwin2_urb3d(:,:,:)
  real, allocatable :: sfw1_urb3d(:,:,:), sfw2_urb3d(:,:,:), sfr_urb3d(:,:,:), sfg_urb3d(:,:,:)
  real, allocatable :: ep_pv_urb3d(:,:), t_pv_urb3d(:,:,:)
  real, allocatable :: trv_urb4d(:,:,:), qr_urb4d(:,:,:), qgr_urb3d(:,:), tgr_urb3d(:,:)
  real, allocatable :: drain_urb4d(:,:,:), draingr_urb3d(:,:)
  real, allocatable :: sfrv_urb3d(:,:,:), lfrv_urb3d(:,:,:)
  real, allocatable :: dgr_urb3d(:,:,:), dg_urb3d(:,:,:), lfr_urb3d(:,:,:), lfg_urb3d(:,:,:)
  real, allocatable :: urb_ml_state(:,:,:)

  real :: a_u(ims:ime, kms:kme, jms:jme), a_v(ims:ime, kms:kme, jms:jme)
  real :: a_t(ims:ime, kms:kme, jms:jme), a_q(ims:ime, kms:kme, jms:jme), a_e(ims:ime, kms:kme, jms:jme)
  real :: b_u(ims:ime, kms:kme, jms:jme), b_v(ims:ime, kms:kme, jms:jme)
  real :: b_t(ims:ime, kms:kme, jms:jme), b_e(ims:ime, kms:kme, jms:jme), b_q(ims:ime, kms:kme, jms:jme)
  real :: dlg(ims:ime, kms:kme, jms:jme), dl_u(ims:ime, kms:kme, jms:jme)
  real :: sf(ims:ime, kms:kme, jms:jme), vl(ims:ime, kms:kme, jms:jme)
  real :: rl_up(its:ite, jts:jte), rs_abs(its:ite, jts:jte)
  real :: emiss(its:ite, jts:jte), grdflx_urb(its:ite, jts:jte)

  integer(i4) :: n_fix, n_fix_steps
  real(sp), allocatable :: fx_static(:,:), fx_dyn(:,:,:), fy_ref(:,:,:)
  real(sp), allocatable :: mx_static(:,:), mx_dyn(:,:), mh_state(:,:), my_out(:,:)

  integer :: i, j, k, step, iu, ierr, lcz_idx, src_idx, ns_idx, n_sz, n_rep, c_idx, d_idx, mode, n_sub_steps
  integer(i8) :: c0, c1, crate
  real(dp) :: us_wrf, us_ml_100, us_ml_10k, us_hook_300, us_scale, mcol_scale, us_cad, chk
  real :: dt, gmt, declin_urb, hr_local, t_diurn, hfx_col, cosz_v
  integer :: julday
  integer, parameter :: tile_sizes(10) = (/ 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 10000 /)
  real,    parameter :: dt_list(4)     = (/ 300.0, 60.0, 12.0, 2.4 /)
  integer, parameter :: cad_lcz(4)     = (/ 0, 1, 2, 6 /)
  integer, parameter :: diurn_lcz(3)   = (/ 1, 2, 6 /)
  character(len=24) :: lcz_names(0:10)

  weights_file = 'bep_bem_ml_weights.bin'
  fixture_file = 'parity_fixture.bin'
  out_prefix   = 'hpc_bench'
  do_full_hook = 1

  if (command_argument_count() >= 1) call get_command_argument(1, weights_file)
  if (command_argument_count() >= 2) call get_command_argument(2, fixture_file)
  if (command_argument_count() >= 3) call get_command_argument(3, out_prefix)

  lcz_names(0)  = 'Mixed LCZ 1-10'
  lcz_names(1)  = 'LCZ 1 Compact High-Rise'
  lcz_names(2)  = 'LCZ 2 Compact Mid-Rise'
  lcz_names(3)  = 'LCZ 3 Compact Low-Rise'
  lcz_names(4)  = 'LCZ 4 Open High-Rise'
  lcz_names(5)  = 'LCZ 5 Open Mid-Rise'
  lcz_names(6)  = 'LCZ 6 Open Low-Rise'
  lcz_names(7)  = 'LCZ 7 Lightweight Low'
  lcz_names(8)  = 'LCZ 8 Large Low-Rise'
  lcz_names(9)  = 'LCZ 9 Sparsely Built'
  lcz_names(10) = 'LCZ 10 Heavy Industry'

  allocate( &
    trb_urb4d(ims:ime, urban_map_zrd, jms:jme), tw1_urb4d(ims:ime, urban_map_zwd, jms:jme), &
    tw2_urb4d(ims:ime, urban_map_zwd, jms:jme), tgb_urb4d(ims:ime, urban_map_gd,  jms:jme), &
    tlev_urb3d(ims:ime, urban_map_bd, jms:jme), qlev_urb3d(ims:ime, urban_map_bd, jms:jme), &
    tw1lev_urb3d(ims:ime, urban_map_wd, jms:jme), tw2lev_urb3d(ims:ime, urban_map_wd, jms:jme), &
    tglev_urb3d(ims:ime, urban_map_gbd, jms:jme), tflev_urb3d(ims:ime, urban_map_fbd, jms:jme), &
    sf_ac_urb3d(ims:ime, jms:jme), lf_ac_urb3d(ims:ime, jms:jme), cm_ac_urb3d(ims:ime, jms:jme), &
    sfvent_urb3d(ims:ime, jms:jme), lfvent_urb3d(ims:ime, jms:jme), &
    sfwin1_urb3d(ims:ime, urban_map_wd, jms:jme), sfwin2_urb3d(ims:ime, urban_map_wd, jms:jme), &
    sfw1_urb3d(ims:ime, urban_map_zd, jms:jme), sfw2_urb3d(ims:ime, urban_map_zd, jms:jme), &
    sfr_urb3d(ims:ime, urban_map_zdf, jms:jme), sfg_urb3d(ims:ime, num_urban_ndm, jms:jme), &
    ep_pv_urb3d(ims:ime, jms:jme), t_pv_urb3d(ims:ime, urban_map_zdf, jms:jme), &
    trv_urb4d(ims:ime, urban_map_zgrd, jms:jme), qr_urb4d(ims:ime, urban_map_zgrd, jms:jme), &
    qgr_urb3d(ims:ime, jms:jme), tgr_urb3d(ims:ime, jms:jme), &
    drain_urb4d(ims:ime, urban_map_zdf, jms:jme), draingr_urb3d(ims:ime, jms:jme), &
    sfrv_urb3d(ims:ime, urban_map_zdf, jms:jme), lfrv_urb3d(ims:ime, urban_map_zdf, jms:jme), &
    dgr_urb3d(ims:ime, urban_map_zdf, jms:jme), dg_urb3d(ims:ime, num_urban_ndm, jms:jme), &
    lfr_urb3d(ims:ime, urban_map_zdf, jms:jme), lfg_urb3d(ims:ime, num_urban_ndm, jms:jme), &
    urb_ml_state(ims:ime, 1:64, jms:jme) )

  nurbm = 11
  dzr = 0.05; dzb = 0.05; dzg = 0.05
  call urban_param_init(dzr, dzb, dzg, num_soil_layers, 3, 1, .false.)
  call bep_bem_ml_init(weights_file, ierr)
  if (ierr /= 0) stop 1

  open(newunit=iu, file=trim(fixture_file), access='stream', form='unformatted', &
       convert='little_endian', status='old', iostat=ierr)
  if (ierr /= 0) stop 2
  read(iu) n_fix, n_fix_steps
  allocate(fx_static(n_fix, D_STATIC), fx_dyn(n_fix, D_DYN, n_fix_steps), fy_ref(n_fix, D_OUT, n_fix_steps))
  read(iu) fx_static
  read(iu) fx_dyn
  read(iu) fy_ref
  close(iu)

  ! -------------------------------------------------------------------------
  ! 1. Tile-size scaling sweep (N_urb = 16 .. 10,000)
  ! -------------------------------------------------------------------------
  open(newunit=iu, file=trim(out_prefix) // '_scaling.csv', status='replace')
  write(iu, '(A)') 'n_urb,us_per_col,mcol_per_s'
  chk = 0.0_dp
  us_ml_100 = 0.0_dp
  us_ml_10k = 0.0_dp

  do ns_idx = 1, 10
    n_sz  = tile_sizes(ns_idx)
    n_rep = max(40, 200000 / n_sz)
    allocate(mx_static(n_sz, D_STATIC), mx_dyn(n_sz, D_DYN), mh_state(n_sz, D_STATE_ML), my_out(n_sz, D_OUT))
    do i = 1, n_sz
      src_idx = mod(i - 1, n_fix) + 1
      mx_static(i, :) = fx_static(src_idx, :)
      mx_dyn(i, :)    = fx_dyn(src_idx, :, 1)
    end do
    call bep_bem_ml_init_state(n_sz, mx_static, mx_dyn, mh_state)
    do step = 1, 5
      call bep_bem_ml_step_tile(n_sz, mx_static, mx_dyn, mh_state, my_out)
    end do
    call system_clock(c0, crate)
    do step = 1, n_rep
      call bep_bem_ml_step_tile(n_sz, mx_static, mx_dyn, mh_state, my_out)
      chk = chk + real(my_out(1, 46), dp)
    end do
    call system_clock(c1)
    us_scale   = (real(c1 - c0, dp) / real(crate, dp)) * 1.0e6_dp / (real(n_sz, dp) * real(n_rep, dp))
    mcol_scale = 1.0_dp / max(us_scale, 1.0e-12_dp)
    write(iu, '(I0,A,F10.4,A,F10.5)') n_sz, ',', us_scale, ',', mcol_scale
    if (n_sz == 128)   us_ml_100 = us_scale
    if (n_sz == 10000) us_ml_10k = us_scale
    deallocate(mx_static, mx_dyn, mh_state, my_out)
  end do
  close(iu)

  ! Measure exact N=100 ML kernel latency to match N_tile=100 WRF tile
  allocate(mx_static(n_tile, D_STATIC), mx_dyn(n_tile, D_DYN), mh_state(n_tile, D_STATE_ML), my_out(n_tile, D_OUT))
  do i = 1, n_tile
    src_idx = mod(i - 1, n_fix) + 1
    mx_static(i, :) = fx_static(src_idx, :)
    mx_dyn(i, :)    = fx_dyn(src_idx, :, 1)
  end do
  call bep_bem_ml_init_state(n_tile, mx_static, mx_dyn, mh_state)
  do step = 1, 20
    call bep_bem_ml_step_tile(n_tile, mx_static, mx_dyn, mh_state, my_out)
  end do
  call system_clock(c0, crate)
  do step = 1, 1000
    call bep_bem_ml_step_tile(n_tile, mx_static, mx_dyn, mh_state, my_out)
    chk = chk + real(my_out(1, 46), dp)
  end do
  call system_clock(c1)
  us_ml_100 = (real(c1 - c0, dp) / real(crate, dp)) * 1.0e6_dp / (real(n_tile, dp) * 1000.0_dp)
  deallocate(mx_static, mx_dyn, mh_state, my_out)

  ! Standard atmospheric profile
  do j = jms, jme
    do i = ims, ime
      do k = kts, kte
        dz8w(i, k, j)   = 10.0 + 2.5 * real(k - 1)
        u_phy(i, k, j)  = 3.0 + 0.15 * real(k - 1)
        v_phy(i, k, j)  = 1.5
        th_phy(i, k, j) = 304.0 + 0.04 * real(k - 1)
        rho(i, k, j)    = 1.15 * exp(-real(k - 1) * 0.002)
        p_phy(i, k, j)  = 101000.0 - 150.0 * real(k - 1)
        qv_phy(i, k, j) = 0.011
      end do
      dz8w(i, kte + 1, j) = dz8w(i, kte, j)
      tsk(i, j)         = 301.0
      tslb(i, :, j)     = 297.0
      tmn(i, j)         = 293.0
      xlat(i, j)        = 39.74
      xlong(i, j)       = -104.99
      rainbl(i, j)      = 0.0
      lp_urb2d(i, j)    = 0.0
      lb_urb2d(i, j)    = 0.0
      hgt_urb2d(i, j)   = 0.0
      hi_urb2d(i, :, j) = 0.0
      smois_urb(i,:,j)  = 0.25
    end do
  end do

  dt = 300.0; gmt = 0.0; julday = 195; declin_urb = 0.38

  ! -------------------------------------------------------------------------
  ! 2. All 10 WUDAPT LCZ classes + Mixed LCZ 1-10 (WRF BEP_BEM vs ML)
  ! -------------------------------------------------------------------------
  open(newunit=iu, file=trim(out_prefix) // '_lcz.csv', status='replace')
  write(iu, '(A)') 'lcz_id,lcz_name,wrf_us_per_col,ml_n100_us,ml_n10k_us,hook_dt300_us,speedup_kernel_100,speedup_kernel_10k,speedup_hook_300'

  do lcz_idx = 0, 10
    do j = jms, jme
      do i = ims, ime
        if (lcz_idx == 0) then
          ivgtyp(i, j) = 50 + mod((j - 1) * nx + (i - 1), 10) + 1
        else
          ivgtyp(i, j) = 50 + lcz_idx
        end if
      end do
    end do

    ! Mode 0: Exact WRF BEP_BEM (24 steps covering full 24h diurnal cycle)
    frc_urb2d = 0.0; urb_ml_state = 0.0
    call init_tile_urban()
    call run_wrf_steps(0, 2, 300.0)
    call system_clock(c0, crate)
    call run_wrf_steps(0, 24, 300.0)
    call system_clock(c1)
    us_wrf = (real(c1 - c0, dp) / real(crate, dp)) * 1.0e6_dp / (real(n_tile, dp) * 24.0_dp)

    ! Mode 1: End-to-end WRF hook BEP_BEM(use_bep_bem_ml=1, dt=300s)
    frc_urb2d = 0.0; urb_ml_state = 0.0
    call init_tile_urban()
    call run_wrf_steps(1, 2, 300.0)
    call system_clock(c0, crate)
    call run_wrf_steps(1, 48, 300.0)
    call system_clock(c1)
    us_hook_300 = (real(c1 - c0, dp) / real(crate, dp)) * 1.0e6_dp / (real(n_tile, dp) * 48.0_dp)

    write(iu, '(I0,A,A,A,F10.3,A,F10.4,A,F10.4,A,F10.3,A,F8.2,A,F8.2,A,F8.2)') &
      lcz_idx, ',', trim(lcz_names(lcz_idx)), ',', us_wrf, ',', us_ml_100, ',', us_ml_10k, ',', us_hook_300, ',', &
      us_wrf / us_ml_100, ',', us_wrf / us_ml_10k, ',', us_wrf / us_hook_300
  end do
  close(iu)

  ! -------------------------------------------------------------------------
  ! 3. WRF nested-domain timestep cadence benchmark (dt = 300, 60, 12, 2.4 s)
  ! -------------------------------------------------------------------------
  open(newunit=iu, file=trim(out_prefix) // '_cadence.csv', status='replace')
  write(iu, '(A)') 'lcz_id,lcz_name,dt_s,wrf_us_per_col,hook_ml_us_per_col,speedup_end_to_end'

  do c_idx = 1, 4
    lcz_idx = cad_lcz(c_idx)
    do j = jms, jme
      do i = ims, ime
        if (lcz_idx == 0) then
          ivgtyp(i, j) = 50 + mod((j - 1) * nx + (i - 1), 10) + 1
        else
          ivgtyp(i, j) = 50 + lcz_idx
        end if
      end do
    end do

    ! Exact WRF baseline latency (per call, invariant to dt)
    frc_urb2d = 0.0; urb_ml_state = 0.0
    call init_tile_urban()
    call run_wrf_steps(0, 2, 300.0)
    call system_clock(c0, crate)
    call run_wrf_steps(0, 24, 300.0)
    call system_clock(c1)
    us_wrf = (real(c1 - c0, dp) / real(crate, dp)) * 1.0e6_dp / (real(n_tile, dp) * 24.0_dp)

    do d_idx = 1, 4
      dt = dt_list(d_idx)
      n_sub_steps = max(48, 3 * nint(300.0 / dt))
      frc_urb2d = 0.0; urb_ml_state = 0.0
      call init_tile_urban()
      call run_wrf_steps(1, 2, dt)
      call system_clock(c0, crate)
      call run_wrf_steps(1, n_sub_steps, dt)
      call system_clock(c1)
      us_cad = (real(c1 - c0, dp) / real(crate, dp)) * 1.0e6_dp / (real(n_tile, dp) * real(n_sub_steps, dp))
      write(iu, '(I0,A,A,A,F6.1,A,F10.3,A,F10.3,A,F8.2)') &
        lcz_idx, ',', trim(lcz_names(lcz_idx)), ',', dt, ',', us_wrf, ',', us_cad, ',', us_wrf / us_cad
    end do
  end do
  close(iu)

  ! -------------------------------------------------------------------------
  ! 4. 24-hour diurnal physical verification inside compiled WRF BEP_BEM()
  !    (24h spinup + 24h evaluation at dt = 300 s for LCZ 1, 2, 6)
  ! -------------------------------------------------------------------------
  open(newunit=iu, file=trim(out_prefix) // '_diurnal.csv', status='replace')
  write(iu, '(A)') 'lcz_id,mode,hour,rs_abs,rl_up,grdflx_urb,hfx_urb,cm_ac_urb3d,a_u_k1'

  dt = 300.0
  do c_idx = 1, 3
    lcz_idx = diurn_lcz(c_idx)
    ivgtyp  = 50 + lcz_idx
    do mode = 0, 1
      frc_urb2d = 0.0; urb_ml_state = 0.0
      call init_tile_urban()
      do step = 1, 576   ! 48 hours total (steps 1..288 spinup, 289..576 logged)
        hr_local = mod(real(step - 1) * (dt / 3600.0), 24.0)
        t_diurn  = 297.0 + 7.5 * sin(2.0 * 3.14159265 * (hr_local - 8.5) / 24.0)
        do j = jms, jme
          do i = ims, ime
            do k = kts, kte
              th_phy(i, k, j) = t_diurn + 0.04 * real(k - 1)
            end do
          end do
        end do
        omg_urb2d = (hr_local - 12.0) * 15.0 * 3.14159265 / 180.0
        if (hr_local >= 6.0 .and. hr_local <= 18.0) then
          cosz_v = max(0.02, sin(3.14159265 * (hr_local - 6.0) / 12.0) * 0.92)
          cosz_urb2d = cosz_v
          swddir = 750.0 * cosz_v
          swddif = 135.0 * cosz_v
          swdown = swddir + swddif
        else
          cosz_urb2d = 0.0
          swddir = 0.0; swddif = 0.0; swdown = 0.0
        end if
        glw = 345.0 + 45.0 * cosz_urb2d(1, 1)

        call BEP_BEM(frc_urb2d, utype_urb2d, step, dz8w, dt, u_phy, v_phy, &
          th_phy, rho, p_phy, swdown, glw, gmt, julday, xlong, xlat, &
          declin_urb, cosz_urb2d, omg_urb2d, &
          num_urban_ndm, urban_map_zrd, urban_map_zwd, urban_map_gd, &
          urban_map_zd, urban_map_zdf, urban_map_bd, urban_map_wd, &
          urban_map_gbd, urban_map_fbd, urban_map_zgrd, num_urban_hi, &
          trb_urb4d, tw1_urb4d, tw2_urb4d, tgb_urb4d, &
          tlev_urb3d, qlev_urb3d, tw1lev_urb3d, tw2lev_urb3d, &
          tglev_urb3d, tflev_urb3d, sf_ac_urb3d, lf_ac_urb3d, cm_ac_urb3d, &
          sfvent_urb3d, lfvent_urb3d, sfwin1_urb3d, sfwin2_urb3d, &
          sfw1_urb3d, sfw2_urb3d, sfr_urb3d, sfg_urb3d, &
          ep_pv_urb3d, t_pv_urb3d, trv_urb4d, qr_urb4d, qgr_urb3d, tgr_urb3d, &
          drain_urb4d, draingr_urb3d, sfrv_urb3d, lfrv_urb3d, &
          dgr_urb3d, dg_urb3d, lfr_urb3d, lfg_urb3d, rainbl, swddir, swddif, &
          lp_urb2d, hi_urb2d, lb_urb2d, hgt_urb2d, &
          a_u, a_v, a_t, a_e, b_u, b_v, b_t, b_e, b_q, dlg, dl_u, sf, vl, &
          rl_up, rs_abs, emiss, grdflx_urb, qv_phy, &
          ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
          its, ite, jts, jte, kts, kte, &
          use_bep_bem_ml=mode, urb_ml_state=urb_ml_state)

        if (step > 288) then
          hfx_col = 0.0
          do k = kts, kte
            hfx_col = hfx_col + b_t(1, k, 1) * rho(1, k, 1) * 1004.0 * dz8w(1, k, 1) * vl(1, k, 1)
          end do
          write(iu, '(I0,A,I0,A,F8.4,A,F10.3,A,F10.3,A,F10.3,A,F10.3,A,F10.3,A,ES13.5)') &
            lcz_idx, ',', mode, ',', hr_local, ',', rs_abs(1,1), ',', rl_up(1,1), ',', &
            grdflx_urb(1,1), ',', hfx_col, ',', cm_ac_urb3d(1,1), ',', a_u(1,1,1)
        end if
      end do
    end do
  end do
  close(iu)

  print '(A,A,A,ES12.4)', 'Wrote benchmark CSVs with prefix: ', trim(out_prefix), '  chk=', chk

contains

  subroutine init_tile_urban()
    call urban_var_init(13, tsk, tslb, tmn, ivgtyp, &
      ims, ime, jms, jme, kms, kme, num_soil_layers, &
      51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, &
      .false., 3, &
      xxxr_urb2d, xxxb_urb2d, xxxg_urb2d, xxxc_urb2d, &
      tr_urb2d, tb_urb2d, tg_urb2d, tc_urb2d, qc_urb2d, &
      trl_urb3d, tbl_urb3d, tgl_urb3d, &
      sh_urb2d, lh_urb2d, g_urb2d, rn_urb2d, ts_urb2d, &
      num_urban_ndm, urban_map_zrd, urban_map_zwd, urban_map_gd, &
      urban_map_zd, urban_map_zdf, urban_map_bd, urban_map_wd, &
      urban_map_gbd, urban_map_fbd, urban_map_zgrd, num_urban_hi, &
      trb_urb4d, tw1_urb4d, tw2_urb4d, tgb_urb4d, &
      tlev_urb3d, qlev_urb3d, tw1lev_urb3d, tw2lev_urb3d, &
      tglev_urb3d, tflev_urb3d, sf_ac_urb3d, lf_ac_urb3d, cm_ac_urb3d, &
      sfvent_urb3d, lfvent_urb3d, sfwin1_urb3d, sfwin2_urb3d, &
      sfw1_urb3d, sfw2_urb3d, sfr_urb3d, sfg_urb3d, &
      ep_pv_urb3d, t_pv_urb3d, trv_urb4d, qr_urb4d, qgr_urb3d, tgr_urb3d, &
      drain_urb4d, draingr_urb3d, sfrv_urb3d, lfrv_urb3d, &
      dgr_urb3d, dg_urb3d, lfr_urb3d, lfg_urb3d, smois_urb, &
      lp_urb2d, hi_urb2d, lb_urb2d, hgt_urb2d, mh_urb2d, stdh_urb2d, lf_urb2d, &
      cmcr_urb2d, tgr_urb2d, tgrl_urb3d, smr_urb3d, &
      drelr_urb2d, drelb_urb2d, drelg_urb2d, &
      flxhumr_urb2d, flxhumb_urb2d, flxhumg_urb2d, &
      a_u, a_v, a_t, a_q, a_e, b_u, b_v, b_t, b_q, b_e, &
      dlg, dl_u, sf, vl, frc_urb2d, utype_urb2d, 1)
  end subroutine init_tile_urban

  subroutine run_wrf_steps(ml_mode, n_st, dt_step)
    integer, intent(in) :: ml_mode, n_st
    real,    intent(in) :: dt_step
    integer :: s
    real :: hr_l, cz
    do s = 1, n_st
      hr_l = mod(real(s - 1), 24.0)
      omg_urb2d = (hr_l - 12.0) * 15.0 * 3.14159265 / 180.0
      if (hr_l >= 6.0 .and. hr_l <= 18.0) then
        cz = max(0.05, sin(3.14159265 * (hr_l - 6.0) / 12.0) * 0.90)
        cosz_urb2d = cz
        swddir = 700.0 * cz
        swddif = 140.0 * cz
        swdown = swddir + swddif
      else
        cosz_urb2d = 0.0; swddir = 0.0; swddif = 0.0; swdown = 0.0
      end if
      glw = 350.0 + 40.0 * cosz_urb2d(1, 1)

      call BEP_BEM(frc_urb2d, utype_urb2d, s, dz8w, dt_step, u_phy, v_phy, &
        th_phy, rho, p_phy, swdown, glw, gmt, julday, xlong, xlat, &
        declin_urb, cosz_urb2d, omg_urb2d, &
        num_urban_ndm, urban_map_zrd, urban_map_zwd, urban_map_gd, &
        urban_map_zd, urban_map_zdf, urban_map_bd, urban_map_wd, &
        urban_map_gbd, urban_map_fbd, urban_map_zgrd, num_urban_hi, &
        trb_urb4d, tw1_urb4d, tw2_urb4d, tgb_urb4d, &
        tlev_urb3d, qlev_urb3d, tw1lev_urb3d, tw2lev_urb3d, &
        tglev_urb3d, tflev_urb3d, sf_ac_urb3d, lf_ac_urb3d, cm_ac_urb3d, &
        sfvent_urb3d, lfvent_urb3d, sfwin1_urb3d, sfwin2_urb3d, &
        sfw1_urb3d, sfw2_urb3d, sfr_urb3d, sfg_urb3d, &
        ep_pv_urb3d, t_pv_urb3d, trv_urb4d, qr_urb4d, qgr_urb3d, tgr_urb3d, &
        drain_urb4d, draingr_urb3d, sfrv_urb3d, lfrv_urb3d, &
        dgr_urb3d, dg_urb3d, lfr_urb3d, lfg_urb3d, rainbl, swddir, swddif, &
        lp_urb2d, hi_urb2d, lb_urb2d, hgt_urb2d, &
        a_u, a_v, a_t, a_e, b_u, b_v, b_t, b_e, b_q, dlg, dl_u, sf, vl, &
        rl_up, rs_abs, emiss, grdflx_urb, qv_phy, &
        ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
        its, ite, jts, jte, kts, kte, &
        use_bep_bem_ml=ml_mode, urb_ml_state=urb_ml_state)
      chk = chk + real(rs_abs(1, 1) + abs(rl_up(1, 1)), dp)
    end do
  end subroutine run_wrf_steps

end program collect_hpc_benchmark_data
