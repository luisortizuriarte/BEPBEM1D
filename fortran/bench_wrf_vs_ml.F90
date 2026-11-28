! =============================================================================
! bench_wrf_vs_ml.F90
!
! Head-to-head compiled Fortran-vs-Fortran CPU latency benchmark comparing:
!   1. Official WRF v4.7.1 native Fortran BEP_BEM (module_sf_bep_bem.F +
!      module_sf_bem.F + module_sf_urban.F) initialized from URBPARM_LCZ.TBL
!   2. Pure-Fortran 90 ML emulator (module_sf_bep_bem_ml.F90, v3)
!
! Both schemes are compiled with identical compiler & optimization flags and
! timed on the exact same compute node across LCZ 1-10 urban categories.
! =============================================================================
program bench_wrf_vs_ml
  use, intrinsic :: iso_fortran_env, only: sp => real32, dp => real64, i4 => int32, i8 => int64
  use module_bep_bem_helper, only: nurbm
  use module_sf_urban,   only: urban_param_init, urban_var_init
  use module_sf_bep_bem, only: BEP_BEM
  use module_sf_bep_bem_ml
  implicit none

  ! WRF urban array dimensions matching WRF v4.7.1 defaults for BEP-BEM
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

  ! Tile grid: nx x ny columns, 35 vertical mesoscale levels (typical WRF urban domain)
  integer, parameter :: nx = 10, ny = 10, nz_m = 35
  integer, parameter :: ids = 1, ide = nx, jds = 1, jde = ny, kds = 1, kde = nz_m + 1
  integer, parameter :: ims = 1, ime = nx, jms = 1, jme = ny, kms = 1, kme = nz_m + 1
  integer, parameter :: its = 1, ite = nx, jts = 1, jte = ny, kts = 1, kte = nz_m
  integer, parameter :: n_tile = nx * ny

  ! Soil & urban init args
  real :: dzr(num_soil_layers), dzb(num_soil_layers), dzg(num_soil_layers)
  real :: tsk(ims:ime, jms:jme), tslb(ims:ime, num_soil_layers, jms:jme), tmn(ims:ime, jms:jme)
  integer :: ivgtyp(ims:ime, jms:jme), utype_urb2d(ims:ime, jms:jme)
  real :: frc_urb2d(ims:ime, jms:jme)

  ! 2D/3D meteorological inputs
  real :: dz8w(ims:ime, kms:kme, jms:jme)
  real :: u_phy(ims:ime, kms:kme, jms:jme), v_phy(ims:ime, kms:kme, jms:jme)
  real :: th_phy(ims:ime, kms:kme, jms:jme), rho(ims:ime, kms:kme, jms:jme)
  real :: p_phy(ims:ime, kms:kme, jms:jme), qv_phy(ims:ime, kms:kme, jms:jme)
  real :: swdown(ims:ime, jms:jme), glw(ims:ime, jms:jme)
  real :: swddir(ims:ime, jms:jme), swddif(ims:ime, jms:jme), rainbl(ims:ime, jms:jme)
  real :: xlong(ims:ime, jms:jme), xlat(ims:ime, jms:jme)
  real :: cosz_urb2d(ims:ime, jms:jme), omg_urb2d(ims:ime, jms:jme)

  ! SLUCM / shared urban_var_init arrays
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

  ! BEP-BEM state arrays (heap-allocated to avoid stack overflow)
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

  ! BEP-BEM output arrays
  real :: a_u(ims:ime, kms:kme, jms:jme), a_v(ims:ime, kms:kme, jms:jme)
  real :: a_t(ims:ime, kms:kme, jms:jme), a_q(ims:ime, kms:kme, jms:jme), a_e(ims:ime, kms:kme, jms:jme)
  real :: b_u(ims:ime, kms:kme, jms:jme), b_v(ims:ime, kms:kme, jms:jme)
  real :: b_t(ims:ime, kms:kme, jms:jme), b_e(ims:ime, kms:kme, jms:jme), b_q(ims:ime, kms:kme, jms:jme)
  real :: dlg(ims:ime, kms:kme, jms:jme), dl_u(ims:ime, kms:kme, jms:jme)
  real :: sf(ims:ime, kms:kme, jms:jme), vl(ims:ime, kms:kme, jms:jme)
  real :: rl_up(its:ite, jts:jte), rs_abs(its:ite, jts:jte)
  real :: emiss(its:ite, jts:jte), grdflx_urb(its:ite, jts:jte)

  ! ML benchmark arrays
  character(len=256) :: weights_file, fixture_file
  integer(i4) :: n_fix, n_fix_steps
  real(sp), allocatable :: fx_static(:,:), fx_dyn(:,:,:), fy_ref(:,:,:)
  real(sp), allocatable :: mx_static(:,:), mx_dyn(:,:), mh_state(:,:), my_out(:,:)

  integer :: i, j, k, step, n_steps_wrf, n_steps_ml, iu, ierr, lcz_case, src_idx, lcz_list(5)
  character(len=24) :: case_names(5)
  integer(i8) :: c0, c1, crate
  real(dp) :: dt_wrf_s, us_wrf, us_ml_tile, us_ml_10k, checksum_wrf, checksum_ml
  real :: dt, gmt, declin_urb, hr_local, zen_rad
  integer :: julday

  weights_file = 'bep_bem_ml_weights.bin'
  fixture_file = 'parity_fixture.bin'
  if (command_argument_count() >= 1) call get_command_argument(1, weights_file)
  if (command_argument_count() >= 2) call get_command_argument(2, fixture_file)

  allocate( &
    trb_urb4d(ims:ime, urban_map_zrd, jms:jme), &
    tw1_urb4d(ims:ime, urban_map_zwd, jms:jme), &
    tw2_urb4d(ims:ime, urban_map_zwd, jms:jme), &
    tgb_urb4d(ims:ime, urban_map_gd,  jms:jme), &
    tlev_urb3d(ims:ime, urban_map_bd, jms:jme), &
    qlev_urb3d(ims:ime, urban_map_bd, jms:jme), &
    tw1lev_urb3d(ims:ime, urban_map_wd, jms:jme), &
    tw2lev_urb3d(ims:ime, urban_map_wd, jms:jme), &
    tglev_urb3d(ims:ime, urban_map_gbd, jms:jme), &
    tflev_urb3d(ims:ime, urban_map_fbd, jms:jme), &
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
    lfr_urb3d(ims:ime, urban_map_zdf, jms:jme), lfg_urb3d(ims:ime, num_urban_ndm, jms:jme) )

  ! 1. Load WRF URBPARM_LCZ.TBL once (nurbm = 11 for WUDAPT LCZ)
  nurbm = 11
  dzr = 0.05; dzb = 0.05; dzg = 0.05
  call urban_param_init(dzr, dzb, dzg, num_soil_layers, 3, 1, .false.)

  ! Standard stretched WRF mesoscale vertical profile (10 m lowest layer)
  do j = jms, jme
    do i = ims, ime
      do k = kts, kte
        dz8w(i, k, j)   = 10.0 + 2.5 * real(k - 1)
        u_phy(i, k, j)  = 3.0 + 0.15 * real(k - 1)
        v_phy(i, k, j)  = 1.5
        th_phy(i, k, j) = 305.0 + 0.05 * real(k - 1)
        rho(i, k, j)    = 1.15 * exp(-real(k - 1) * 0.002)
        p_phy(i, k, j)  = 101000.0 - 150.0 * real(k - 1)
        qv_phy(i, k, j) = 0.012
      end do
      dz8w(i, kte+1, j) = dz8w(i, kte, j)
      tsk(i, j)         = 303.0
      tslb(i, :, j)     = 298.0
      tmn(i, j)         = 293.0
      xlat(i, j)        = 40.7
      xlong(i, j)       = -74.0
      rainbl(i, j)      = 0.0
      lp_urb2d(i, j)    = 0.0
      lb_urb2d(i, j)    = 0.0
      hgt_urb2d(i, j)   = 0.0
      hi_urb2d(i, :, j) = 0.0
      smois_urb(i,:,j)  = 0.25
    end do
  end do

  ! 2. Initialize ML emulator and load parity fixture inputs
  call bep_bem_ml_init(weights_file, ierr)
  if (ierr /= 0) then
    print *, 'ERROR: bep_bem_ml_init failed, ierr = ', ierr
    stop 1
  end if
  open(newunit=iu, file=trim(fixture_file), access='stream', form='unformatted', &
       convert='little_endian', status='old', iostat=ierr)
  if (ierr /= 0) then
    print *, 'ERROR: failed to open fixture: ', trim(fixture_file)
    stop 1
  end if
  read(iu) n_fix, n_fix_steps
  allocate(fx_static(n_fix, D_STATIC), fx_dyn(n_fix, D_DYN, n_fix_steps), fy_ref(n_fix, D_OUT, n_fix_steps))
  read(iu) fx_static
  read(iu) fx_dyn
  read(iu) fy_ref
  close(iu)

  ! 3. Time ML emulator at identical tile size (n_tile = 100) and large tile (10,000)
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
  n_steps_ml = 1000
  checksum_ml = 0.0_dp
  call system_clock(c0, crate)
  do step = 1, n_steps_ml
    call bep_bem_ml_step_tile(n_tile, mx_static, mx_dyn, mh_state, my_out)
    checksum_ml = checksum_ml + real(my_out(1, 46), dp)
  end do
  call system_clock(c1)
  us_ml_tile = (real(c1 - c0, dp) / real(crate, dp)) * 1.0e6_dp / (real(n_tile, dp) * real(n_steps_ml, dp))
  deallocate(mx_static, mx_dyn, mh_state, my_out)

  allocate(mx_static(10000, D_STATIC), mx_dyn(10000, D_DYN), mh_state(10000, D_STATE_ML), my_out(10000, D_OUT))
  do i = 1, 10000
    src_idx = mod(i - 1, n_fix) + 1
    mx_static(i, :) = fx_static(src_idx, :)
    mx_dyn(i, :)    = fx_dyn(src_idx, :, 1)
  end do
  call bep_bem_ml_init_state(10000, mx_static, mx_dyn, mh_state)
  do step = 1, 5
    call bep_bem_ml_step_tile(10000, mx_static, mx_dyn, mh_state, my_out)
  end do
  call system_clock(c0, crate)
  do step = 1, 50
    call bep_bem_ml_step_tile(10000, mx_static, mx_dyn, mh_state, my_out)
    checksum_ml = checksum_ml + real(my_out(1, 46), dp)
  end do
  call system_clock(c1)
  us_ml_10k = (real(c1 - c0, dp) / real(crate, dp)) * 1.0e6_dp / (10000.0_dp * 50.0_dp)
  deallocate(mx_static, mx_dyn, mh_state, my_out)

  print '(A)', '================================================================================'
  print '(A)', ' Compiled Fortran-vs-Fortran Benchmark: WRF v4.7.1 BEP_BEM vs BEP_BEM_ML v3'
  print '(A)', '================================================================================'
  print '(A,F10.4,A)', '  BEP_BEM_ML v3 (tile N=100,   1000 steps): ', us_ml_tile, ' us/col'
  print '(A,F10.4,A)', '  BEP_BEM_ML v3 (tile N=10000,   50 steps): ', us_ml_10k,  ' us/col'
  print '(A)', '--------------------------------------------------------------------------------'
  print '(A)', '  WRF BEP_BEM Case          |  WRF us/col  | Speedup (vs N=100) | Speedup (vs 10k)'
  print '(A)', '--------------------------------------------------------------------------------'

  ! 4. Benchmark WRF BEP_BEM across mixed LCZ 1-10 and individual LCZ categories
  lcz_list   = (/ 0, 1, 2, 6, 8 /)
  case_names = (/ 'Mixed LCZ 1-10          ', &
                  'LCZ 1 Compact High-Rise ', &
                  'LCZ 2 Compact Mid-Rise  ', &
                  'LCZ 6 Open Low-Rise     ', &
                  'LCZ 8 Large Low-Rise    ' /)

  dt = 300.0
  gmt = 12.0
  julday = 195
  declin_urb = 0.38
  n_steps_wrf = 24

  do lcz_case = 1, 5
    do j = jms, jme
      do i = ims, ime
        if (lcz_list(lcz_case) == 0) then
          ivgtyp(i, j) = 50 + mod((j - 1) * nx + (i - 1), 10) + 1  ! LCZ 1..10 -> 51..60
        else
          ivgtyp(i, j) = 50 + lcz_list(lcz_case)
        end if
      end do
    end do

    frc_urb2d = 0.0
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

    ! Warmup 2 steps (daytime + nighttime)
    do step = 1, 2
      hr_local = 12.0 + 0.5 * real(step)
      zen_rad  = 0.35
      cosz_urb2d = cos(zen_rad)
      omg_urb2d  = (hr_local - 12.0) * 15.0 * 3.14159265 / 180.0
      swddir     = 650.0
      swddif     = 150.0
      swdown     = 800.0
      glw        = 380.0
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
        its, ite, jts, jte, kts, kte)
    end do

    ! Timed diurnal cycle (24 steps spanning 00:00..23:00 local time = 50% day, 50% night)
    checksum_wrf = 0.0_dp
    call system_clock(c0, crate)
    do step = 1, n_steps_wrf
      hr_local = real(step - 1)
      omg_urb2d = (hr_local - 12.0) * 15.0 * 3.14159265 / 180.0
      if (hr_local >= 6.0 .and. hr_local <= 18.0) then
        cosz_urb2d = max(0.05, sin(3.14159265 * (hr_local - 6.0) / 12.0) * 0.90)
        swddir     = 700.0 * cosz_urb2d
        swddif     = 140.0 * cosz_urb2d
        swdown     = swddir + swddif
      else
        cosz_urb2d = 0.0
        swddir     = 0.0
        swddif     = 0.0
        swdown     = 0.0
      end if
      glw = 350.0 + 40.0 * cosz_urb2d

      call BEP_BEM(frc_urb2d, utype_urb2d, step + 2, dz8w, dt, u_phy, v_phy, &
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
        its, ite, jts, jte, kts, kte)
      checksum_wrf = checksum_wrf + real(rs_abs(1, 1) + abs(rl_up(1, 1)) + cm_ac_urb3d(1, 1), dp)
    end do
    call system_clock(c1)

    dt_wrf_s = real(c1 - c0, dp) / real(crate, dp)
    us_wrf   = dt_wrf_s * 1.0e6_dp / (real(n_tile, dp) * real(n_steps_wrf, dp))

    print '(2X,A24,A,F10.2,A,F10.2,A,F10.2,A,I2,A,F4.2,A,F7.1,A,F6.1)', &
          case_names(lcz_case), ' | ', us_wrf, ' | ', us_wrf / us_ml_tile, 'x | ', us_wrf / us_ml_10k, 'x | u=', &
          utype_urb2d(1,1), ' f=', frc_urb2d(1,1), ' rl=', rl_up(1,1), ' ac=', cm_ac_urb3d(1,1)
  end do
  print '(A)', '================================================================================'
  print '(A,ES12.4,A,ES12.4)', '  Anti-DCE checksums: WRF=', checksum_wrf, '  ML=', checksum_ml
end program bench_wrf_vs_ml
