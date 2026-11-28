# WRF v4.8.0 & HPC Fortran Integration Guide

This guide covers everything needed to move **BEPBEM1D**'s promoted Pure-Fortran 90 ML emulator (`ConservingPhysicsHybridModel v3`, zero external dependencies) onto a Linux/HPC cluster, verify native compiled Fortran parity and speed, and couple it directly into **WRF v4.8.0** alongside `BEP_BEM`.

---

## 1. Quick Start on HPC: Transfer, Compile & Benchmark (Zero Python Needed)

### 1.1 Transfer Repository + Binary Weights
On your HPC cluster:
```bash
git clone https://github.com/luisortizuriarte/BEPBEM1D.git
cd BEPBEM1D
```
From your local workstation, copy the compact binary bundle (created in the repo root) and unpack it on the HPC cluster:
```bash
# Minimal bundle (< 1 MB): weights, parity fixture, and v3 PyTorch checkpoint
scp hpc_fortran_binaries.tar.gz <user>@<hpc>:/path/to/BEPBEM1D/

# Optional full bundle (~115 MB): also includes dataset_large_consistent.npz
# scp hpc_full_binaries.tar.gz <user>@<hpc>:/path/to/BEPBEM1D/
```
Then on HPC:
```bash
tar -xzf hpc_fortran_binaries.tar.gz
ls -lh fortran/
# Expect: module_sf_bep_bem_ml.F90, test_parity.F90, Makefile,
#         bep_bem_ml_weights.bin (~275 KB), parity_fixture.bin (~537 KB), ACTIVE_EXPORT.json
```

### 1.2 Compile & Run Native Fortran Parity + 10,000-Column Speed Benchmark
Load your HPC Fortran compiler module (`module load gcc` or `module load intel-oneapi-compilers`) and run:
```bash
cd fortran

# GNU Fortran (default):
make

# Or Intel oneAPI Fortran (ifx) / Classic Intel (ifort) / Cray wrapper (ftn):
make FC=ifx
make FC=ifort
make FC=ftn FFLAGS="-O3"
```
Expected output:
- **`Step-0 max normalized error`** `~ 2.7e-5` (`< 5.0e-4` threshold)
- **`Rollout max normalized error`** (32 autoregressive steps) `~ 5.5e-4` (`< 2.0e-3` threshold)
- **`PARITY PASSED!`**
- **Native compiled CPU latency** (`us/col` and `Mcol/s` at `N_urb = 10,000` columns × 50 steps) — compare directly against WRF's native Fortran `BEP_BEM` cost on the same compute node!

*(Tip: Add `-march=native` or `-xHost` to `FFLAGS` to benchmark vectorized AVX2/AVX-512 `MATMUL` speed on your HPC CPU architecture; verify parity remains `PASS` if adding `-ffast-math` or stick to `-O3` for strict IEEE-754 reproducibility.)*

### 1.3 Optional: Python / Mamba Environment on HPC
Only needed if you plan to retrain (`v4`), run `pytest`, or re-export weights on HPC:
```bash
cd /path/to/BEPBEM1D
mamba env create -p ./env -f environment-ml.yml
mamba run -p ./env python -m pytest tests/ -v
```
With `gfortran` on `PATH`, `tests/test_ml_pipeline.py` automatically exercises real compiled Fortran parity in addition to the NumPy IEEE-754 mirror.

---

## 2. Public Fortran 90 API (`module_sf_bep_bem_ml`)

`fortran/module_sf_bep_bem_ml.F90` is standard Fortran 2008 (`iso_fortran_env`, `real32`), MPI-safe, and OpenMP thread-safe (all network weights are read-only module arrays after `bep_bem_ml_init`):

| Public Symbol | Signature / Value | Role |
| :--- | :--- | :--- |
| `NZ_CANOPY` | `15` | Canonical 5 m vertical urban canopy grid (`0..75 m`) |
| `D_STATIC` | `61` | Static urban geometry, materials, glazing & HVAC parameters |
| `D_DYN` | `86` | Dynamic 15-level atmospheric forcing + radiation + rainfall + time |
| `D_OUT` | `52` | Vertical heat/moisture/AC tendencies + Noah-LSM surface diagnostics |
| `D_STATE_ML` | `11` | Persistent urban thermal/moisture memory carried across time steps |
| `bep_bem_ml_init` | `(filename, ierr)` | Reads `bep_bem_ml_weights.bin` once per MPI rank at WRF startup |
| `bep_bem_ml_init_state` | `(n_urb, x_static, x_dyn0, h_state)` | Cold-start physical state estimator (`itimestep == 1`, non-restart) |
| `bep_bem_ml_step_tile` | `(n_urb, x_static, x_dyn, h_state, y_out)` | Advances `n_urb` columns by `dt = 300 s`, updating `h_state` in place |
| `bep_bem_ml_get_y_std` | `(y_std_out)` | Returns output normalization scales (used by `test_parity.F90`) |

---

## 3. Exact 1-Based Fortran Tensor Contract

All arrays passed to `bep_bem_ml_init_state` and `bep_bem_ml_step_tile` are single-precision `real(real32)` (`kind=4`, matching standard single-precision WRF builds).

### 3.1 `x_static(i, 1:61)` — Static Urban Features
| 1-Based Fortran Index | Variable | Units / Meaning (WRF v4.8.0 Source) |
| :---: | :--- | :--- |
| `1`, `2` | `B`, `W` | Building width `bs`, street width `ws` `[m]` (from `param()`) |
| `3`, `4` | `plan_frac`, `street_frac` | `B / (B + W)`, `W / (B + W)` `[-]` |
| `5`, `6` | `Z0R`, `Z0G` | Roof & road momentum roughness lengths `[m]` |
| `7` | `FRC_URB` | Grid-cell urban fraction `FRC_URB2D(i,j)` `[-]` |
| `8`, `9` | `cos_2dir`, `sin_2dir` | Mean street orientation encoding `mean(cos(2*dir))`, `mean(sin(2*dir))` |
| `10:24` | `ss(1:15)` | Building roof fraction histogram per 5 m level (`ss(iz)` from `param()`) |
| `25:39` | `pb(1:15)` | Probability of building reaching level `iz` (`pb(iz)` from `param()`) |
| `40:42` | `CAPR`, `CAPB`, `CAPG` | Volumetric heat capacities of roof, wall, road `[J m^-3 K^-1]` |
| `43:45` | `AKSR`, `AKSB`, `AKSG` | Thermal conductivities of roof, wall, road `[W m^-1 K^-1]` |
| `46:48` | `ALBR`, `ALBB`, `ALBG` | Surface albedos of roof, wall, road `[-]` |
| `49:51` | `EPSR`, `EPSB`, `EPSG` | Surface emissivities of roof, wall, road `[-]` |
| `52` | `TGLEND` | Deep road boundary temperature `[K]` |
| `53:57` | `PWIN`, `BETA`, `COP`, `SW_COND`, `ac_frac` | Glazing ratio, ventilation efficiency, AC COP, AC switch (`0/1`), `BLDAC_FRC * COOLED_FRC` |
| `58:61` | `TARGTEMP`, `GAPTEMP`, `PERFLO`, `HSEQUIP_SF` | Thermostat target `[K]`, deadband `[K]`, occupant density `[m^-2]`, peak equipment `[W m^-2]` |

### 3.2 `x_dyn(i, 1:86)` — Dynamic Atmospheric Forcing (on 5 m Grid `z_u = 0..75 m`)
| 1-Based Fortran Index | Variable | Units / Meaning |
| :---: | :--- | :--- |
| `1:15` | `u_u(1:15)` | Zonal wind interpolated via WRF `interpol()` `[m s^-1]` |
| `16:30` | `v_u(1:15)` | Meridional wind interpolated via WRF `interpol()` `[m s^-1]` |
| `31:45` | `th_u(1:15)` | Potential temperature `th_phy` interpolated via `interpol()` `[K]` |
| `46:60` | `q_u(1:15)` | Water vapor mixing ratio `qv_phy` interpolated via `interpol()` `[kg kg^-1]` |
| `61:75` | `rho_u(1:15)` | Air density `rho` interpolated via `interpol()` `[kg m^-3]` |
| `76` | `p_sfc` | Surface pressure `p_phy(i, kts, j)` `[Pa]` |
| `77`, `78` | `swddir`, `swddif` | Direct & diffuse downward shortwave `[W m^-2]` |
| `79` | `glw` | Downward longwave radiation `[W m^-2]` |
| `80` | `cos_zen` | `max(0.0, cosz_urb2d(i, j))` `[-]` |
| `81`, `82` | `sun_x`, `sun_y` | `sin(zen)*sin(az)`, `sin(zen)*cos(az)` (from `cosz_urb2d`, `omg_urb2d`, `declin_urb`) |
| `83`, `84` | `sin_hr`, `cos_hr` | `sin(2*pi*local_hr/24)`, `cos(2*pi*local_hr/24)` |
| `85` | `hsequip_mult` | Hourly diurnal equipment multiplier `hsequip(hour)` `[-]` |
| `86` | `rainbl` | Accumulated precipitation over the 300 s urban step `[mm]` |

### 3.3 `h_state(i, 1:11)` — Persistent Physical State (Saved in WRF Registry)
`1: T_road_skin [K]`, `2: T_road_deep [K]`, `3: T_roof_skin [K]`, `4: T_roof_inner [K]`, `5: T_wall_skin [K]`, `6: T_wall_inner [K]`, `7: T_win_mean [K]`, `8: T_in_mean [K]`, `9: q_in_mean [kg/kg]`, `10: dg_mean [mm]`, `11: dgr_mean [mm]`.

### 3.4 `y_out(i, 1:52)` — Predicted WRF Coupling Outputs
| 1-Based Fortran Index | Variable | Destination in WRF `BEP_BEM` / `noahdrv` |
| :---: | :--- | :--- |
| `1:15` | `b_t_u(1:15)` | Explicit canopy potential-temp tendency `[K s^-1]` → map via `urban_meso()` to `b_t` |
| `16:30` | `b_q_u(1:15)` | Explicit canopy moisture tendency `[kg kg^-1 s^-1]` → map via `urban_meso()` to `b_q` |
| `31:45` | `b_ac_u(1:15)` | AC anthropogenic sensible heat tendency `[K s^-1]` (diagnostic subset of `b_t_u`) |
| `46` | `rs_abs` | Total absorbed shortwave radiation `[W m^-2]` → `rs_abs(i,j)` |
| `47` | `rl_up` | Upward longwave radiation `[W m^-2]` → `rl_up(i,j)` |
| `48` | `grdflx_urb` | Urban ground/building heat storage flux `[W m^-2]` → `grdflx_urb(i,j)` |
| `49` | `ts_urb` | Composite urban radiative skin temperature `[K]` (consistent with `rl_up = eps*sigma*ts_urb^4`) |
| `50` | `cm_ac_urb` | Total AC/HVAC electric power demand `[W m^-2]` → `cm_ac_urb3d(i,j)` |
| `51`, `52` | `t_in_mean`, `q_in_mean` | Mean indoor air temperature `[K]` & humidity `[kg kg^-1]` (diagnostic) |

---

## 4. Wiring Into WRF v4.8.0 (Exact File-by-File Edits)

> **Design Principle:** Do **not** replace WRF's aerodynamic momentum drag, wake TKE, or vertical grid remapping. Keep `param()`, `interpol()`, `cdrag`, `interp_length()`, and `urban_meso()` from `module_sf_bep_bem.F` 100% analytical—only swap out the expensive street-canyon radiation, 10-layer conduction, and multi-floor BEM loops with a single tile-batched call to `bep_bem_ml_step_tile`.

### Step 1: Copy Source & Weights
```bash
cp BEPBEM1D/fortran/module_sf_bep_bem_ml.F90  $WRF_DIR/phys/
cp BEPBEM1D/fortran/bep_bem_ml_weights.bin    $WRF_DIR/run/
```

### Step 2: Register Module in `$WRF_DIR/phys/Makefile`
1. Add `module_sf_bep_bem_ml.o` to `MODULES` right before `module_sf_bep_bem.o`.
2. Add explicit module dependencies:
   ```makefile
   module_sf_bep_bem.o : module_sf_bep_bem_ml.o
   module_physics_init.o : module_sf_bep_bem_ml.o
   ```

### Step 3: Add 64-Slot ML State Array & Runtime Toggle to `$WRF_DIR/Registry/`
Adding a runtime namelist flag lets you switch between exact WRF `BEP_BEM` and `BEP_BEM_ML` in `namelist.input` for twin experiments without recompiling. Using 64 levels stores the 11 persistent states (`1:11`), the 52 cached outputs held between 300 s ML updates (`12:63`), and accumulated rainfall `rainbl` over the 300 s window (`64`):

In `$WRF_DIR/Registry/registry.dimspec`:
```text
dimspec    urbml   2     constant=64                       z     urb_ml_state_dim
```

In `$WRF_DIR/Registry/Registry.EM_COMMON` (and append `urb_ml_state` to `package bep_bemscheme`):
```text
state    real   URB_ML_STATE    i{urbml}j   misc       1         Z     r      "URB_ML_STATE" "BEP-BEM ML PHYSICAL STATE AND CACHED OUTPUTS" "K,kg/kg,mm"
rconfig  integer  use_bep_bem_ml  namelist,physics  max_domains  0  rh  "USE_BEP_BEM_ML"  "Enable BEP-BEM ML emulator (0=off, 1=on)"  ""
```
*(Remember to run `./clean` — without `-a` to keep `configure.wrf` — before `./compile em_real` whenever `Registry` changes.)*

> **Critical WRF Conventions Verified in v4.7.1 Integration:**
> - **Big-Endian `BYTESWAPIO`:** WRF compiles `phys/` with `-fconvert=big-endian`; `bep_bem_ml_init` explicitly opens `bep_bem_ml_weights.bin` with `convert='little_endian'`.
> - **1-Index Height Shift:** WRF `ss(2:16)` and `pb(2:16)` map to `x_static(:, 10:24)` and `x_static(:, 25:39)` (index 1 is ground `z = 0`).
> - **WRF Sign & Scaling Conventions:** Set `rl_up(ix,iy) = -y_out(m, 47)`, `grdflx_urb(ix,iy) = -y_out(m, 48)`, and `cm_ac_urb3d(ix,iy) = FRC_URB2D(ix,iy) * y_out(m, 50)`.
> - **Sub-300 s `rs_abs` / `albedo` Scaling:** `module_sf_noahdrv.F` computes `albedo = 1 - ((1-frc)*swdown*(1-albedo) + frc*rs_abs_urb) / swdown` on every timestep when `swdown > 0`. Never hold raw `rs_abs` [W/m²] fixed across `radt` transitions (stale `rs_abs = 0` at sunrise drives `albedo -> 1`; stale `rs_abs > swdown` during clouds/sunset drives `albedo < 0`). Cache dimensionless effective urban solar absorptivity `alpha_urb = clamp(y_out(46) / sw_tot, 0.05, 0.98)` in slot `57` (with geometric roof+road fallback on dark-to-lit transitions) and output `rs_abs(ix,iy) = alpha_urb * swdown(ix,iy)` on every substep.
> - **Dudhia SW Fallback:** When `ra_sw_physics = 1` leaves `swddir = swddif = 0` while `swdown > 0`, split `0.8 * swdown` / `0.2 * swdown`.

### Step 4: Initialize Weights Once in `$WRF_DIR/phys/module_physics_init.F`
Inside `phy_init` (where `sf_urban_physics == 3` initializes `urban_param_init`):
```fortran
USE module_sf_bep_bem_ml, ONLY : bep_bem_ml_init
...
IF ( sf_urban_physics == 3 .AND. config_flags%use_bep_bem_ml == 1 ) THEN
   CALL bep_bem_ml_init('bep_bem_ml_weights.bin', ml_ierr)
   IF ( ml_ierr /= 0 ) THEN
      CALL wrf_error_fatal('BEP_BEM_ML: Failed to load bep_bem_ml_weights.bin in run directory')
   END IF
END IF
```

### Step 5: Tile-Batched Call Inside `$WRF_DIR/phys/module_sf_bep_bem.F`
Inside `subroutine BEP_BEM(...)` (pass `urb_ml_state` and `use_bep_bem_ml` through `module_surface_driver.F` → `module_sf_noahdrv.F` → `BEP_BEM`):

1. **Important `dt` Handling (`DT_URB = 300 s`):**
   `module_sf_bep_bem_ml.F90` is trained and calibrated for an urban physics call interval of **`300 s` (5 minutes)**. In WRF, set `bldt` / urban call cadence or call `bep_bem_ml_step_tile` every `300 s` (e.g., accumulate `rainbl` over `300 s` and call `BEP_BEM_ML` when `mod(itimestep - 1, nint(300.0 / dt)) == 0`, holding `b_t`, `b_q`, `rs_abs`, `rl_up`, `grdflx_urb`, `cm_ac_urb3d` between 5-minute updates—the same strategy WRF uses for radiation `radt` and cumulus `cudt`).
2. **Gather urban columns `(i, j)` in tile `(its:ite, jts:jte)` where `FRC_URB2D(i, j) > 0.0`:**
   - Run WRF's existing `param()` and `interpol()` to obtain `ss`, `pb`, `bs`, `ws`, and the 15-level urban profiles `u_u, v_u, th_u, q_u, rho_u` (zero-padded / edge-extended to `NZ_CANOPY = 15`).
   - Pack `x_static(1:n_urb, 1:61)` and `x_dyn(1:n_urb, 1:86)` using the exact tables in Section 3.
   - On cold start (`itimestep == 1 .AND. .NOT. restart`), call:
     ```fortran
     CALL bep_bem_ml_init_state(n_urb, x_static, x_dyn, h_state)
     ```
     Otherwise copy `h_state(m, 1:11) = urb_ml_state(i, 1:11, j)`.
   - Advance the entire urban tile in one vectorized call:
     ```fortran
     CALL bep_bem_ml_step_tile(n_urb, x_static, x_dyn, h_state, y_out)
     ```
   - Save updated `urb_ml_state(i, 1:11, j) = h_state(m, 1:11)`.
   - Compute analytical BEP momentum drag (`a_u, a_v, b_u, b_v`), wake TKE (`b_e`), and mixing lengths (`dl_u, dlg, sf, vl`) using WRF's existing `cdrag` + `interp_length` formulas (exact, microseconds), and map `b_t_u = y_out(m, 1:15)` and `b_q_u = y_out(m, 16:30)` to the stretched WRF mesoscale grid via WRF's existing `urban_meso()`.
   - Copy surface scalars: `rs_abs(i,j) = alpha_urb * swdown(i,j)` (using cached dimensionless `alpha_urb` clamped to `[0.05, 0.98]`), `rl_up(i,j) = -y_out(m, 47)`, `grdflx_urb(i,j) = -y_out(m, 48)`, `cm_ac_urb3d(i,j) = FRC_URB2D(i,j) * y_out(m, 50)`, and set `emiss(i,j)` to the area-weighted urban emissivity `(epsr + epsb + epsg) / 3.0` (so Noah-LSM recovers `ts_urb = (-rl_up / (emiss * sigma))**0.25` identically).

---

## 5. Recommended HPC Verification Protocol

1. **Stage 1 — Standalone Parity & Speed (`5 min`):** Run `make` in `BEPBEM1D/fortran/`. Confirm `PARITY PASSED!` and record native compiled Fortran latency (`us/col`) on your target CPU.
2. **Stage 2 — 3D WRF Twin Experiment (`use_bep_bem_ml = 0` vs `1`):** Run a 48–72 hour urban domain case (e.g., summer heatwave with `sf_urban_physics = 3`, `bl_pbl_physics = 8` BouLac or `2` MYJ, `use_wudapt_lcz = 1`) twice:
   - Baseline: `use_bep_bem_ml = 0` (exact WRF `BEP_BEM`)
   - Emulator: `use_bep_bem_ml = 1` (`ConservingPhysicsHybridModel v3`)
3. **Stage 3 — Diagnostics to Compare:**
   - Urban grid-cell RMSE & diurnal bias in `T2`, `TSK`, `HFX`, `LH`, `GRDFLX`, `CM_AC_URB3D`, and lowest-3-level PBL `T`/`QVAPOR`.
   - Wall-clock time spent inside `surface_driver` / `BEP_BEM` (measured via WRF timing logs) to quantify the true **compiled Fortran-vs-Fortran speedup** in 3D WRF.
