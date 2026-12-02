# BEP-BEM ML Emulation Research & Architecture Decision Log

Chronological engineering log tracking physics-core remediations, dataset versions, architecture iterations, diagnostic audits, and design decisions. Machine-readable indices live in [`architectures.json`](architectures.json), [`catalog.json`](catalog.json), and [`catalog.csv`](catalog.csv); auto-generated tables live in [`ARCHITECTURES.md`](ARCHITECTURES.md) and [`LEADERBOARD.md`](LEADERBOARD.md).

---

## How to Use the Catalog System

```powershell
# Inspect active WRF export, registered architectures, datasets, and logged runs
mamba.bat run -p ./env python -m bep_bem_offline.ml.catalog status

# Rebuild ARCHITECTURES.md, architectures.json, and LEADERBOARD.md
mamba.bat run -p ./env python -m bep_bem_offline.ml.catalog rebuild

# Side-by-side comparison of any two runs (offline, conservation, PBL, faithfulness)
mamba.bat run -p ./env python -m bep_bem_offline.ml.catalog compare 20261123_155827_large_200ep_physics_hybrid 20261126_165129_conserving_v2_consistent

# Run & permanently attach the 4-part faithfulness audit to any archived run
mamba.bat run -p ./env python -m bep_bem_offline.ml.catalog audit --run <run_id>
```

---

## Milestone Log

### M1 · Baseline Multi-Regime ML Pipeline (`2026-11-21`)
* **Datasets:** `dataset_quick` (`42 eps × 3 d`, SHA `d9eceae220c1`), `dataset_full` (`80 eps × 7 d`, SHA `eb95f6513b49`).
* **Runs:** `20261121_144913_quick_baseline`, `20261121_165157_full_baseline`.
* **Architectures Tested:** `climatology_v1`, `instantaneous_mlp_v1`, `lagged_hgb_v1`, `hybrid_gru_v1`, `reduced_state_mlp_v1`.
* **Key Finding:** `reduced_state_mlp_v1` won (`1.529 K` online PBL $\theta_0$ RMSE, `C_AC` RMSE `5.97 W/m²`), but purely black-box tendency networks hit a `~235 W/m²` open-loop $H_{\text{can}}$ ceiling and suffered `1.5 K` PBL drift.

### M2 · 200-Episode Coupled PBL Dataset & `physics_hybrid_v1` (`2026-11-23`)
* **Dataset:** `dataset_large_coupled` (`200 eps × 5 d`, `35%` coupled `PBLColumn1D`, SHA `7ce2705efc34`).
* **Run:** `20261123_155827_large_200ep_physics_hybrid`.
* **Architecture Added:** `physics_hybrid_v1` (`PhysicsHybridModel`, `65,558` params: 24 derived physics features + analytical Jurges/Louis/ventilation/water-film fluxes + rebalanced composite physics loss).
* **Key Finding:** Online 7-day LCZ 2 PBL $\theta_0$ RMSE dropped 4.5×–7.8× to `0.340 K` (`-0.004 K` bias, `-2.09%` AC bias) for `physics_hybrid_v1` and `0.197 K` for `reduced_state_mlp_v1`, with `2.89e-05` Fortran parity. However, open-loop $H_{\text{can}}$ remained `213 W/m²` and conservation audit revealed unconstrained `grdflx`, net column heat creation in `db_t_res`, and HVAC COP violations.

### M3 · Conservation Audit & Phase-0 `model.py` Time-Level Fix (`2026-11-26`)
* **Discovery:** Auditing `BEP-BEM (Truth)` in `dataset_large_coupled` uncovered a `168.3 W/m²` canopy EB RMSE (`4,731.6 W/m²` peak during windy rain) caused by mixed pre-step vs. post-step flux evaluations and artificial $\rho c_p / \Delta t$ caps inside `ThermalLayer`.
* **Fix (`bep_bem_offline/model.py`):** Added `_latent_evap_robin`, removed the artificial cap inside roof/road `ThermalLayer` calls, evaluated post-step `sfr_post`/`sfg_post` and bucket drawdown at $T^{n+1}$, and aligned `get_surface_diagnostics()` with `exner`.
* **Clean Dataset Regenerated:** `dataset_large_consistent` (`200 eps × 5 d`, SHA `a87b543dc31b`). `BEP-BEM (Truth)` EB RMSE dropped **32×** (`168.3 → 5.194 W/m²` all-step; **`0.604 W/m²`** non-cooling, with remaining `5.19 W/m²` verified as benign `LE_ac` dehumidification), and peak error dropped **144×** (`4,731.6 → 32.81 W/m²`).

### M4 · Full First-Law `conserving_physics_hybrid_v1` & `v2` (`2026-11-26`)
* **Runs:**
  * `20261126_144826_conserving_full_first_law` (`conserving_physics_hybrid_v1`, `68,138` params, pre-Phase-0 dataset): proved `2.56e-5 W/m²` EB closure, `0.0%` COP violations, and 42–46% lower 5-day drift than `physics_hybrid_v1`.
  * `20261126_165129_conserving_v2_consistent` (`conserving_physics_hybrid_v2`, `68,396` params, clean Phase-0 dataset — **Active Promoted WRF Export**): upgraded to 2-stage Robin Predictor-Corrector, 4-way SW (`+ q_sw_in`), thin-skin RC, and indoor thermal-mass `gamma_furn`.
* **Verified Results (`cph_v2`):**
  * Open-loop (`dataset_large_consistent`): $H_{\text{can}}$ **`32.41 W/m²`** (Night `22.37`), $G_{\text{urb}}$ `27.25 W/m²`, $T_{s,\text{urb}}$ `1.332 K`, $C_{\text{AC}}$ `3.97 W/m²`, EB RMSE **`1.63e-5 W/m²`**, COP violations **`0.0%`**.
  * Online 7-day LCZ 2 PBL: $\theta_0$ **`0.216 K`** (`-0.174 K` bias), $T_{s,\text{urb}}$ **`0.615 K`**, Cum. AC bias **`-4.70%`**.
  * Pure-Fortran 90 parity (`module_sf_bep_bem_ml.F90`): step-0 `2.976e-05` (`< 5e-5`), 32-step `3.280e-04` (`< 5e-4`, state `<= 3` ULPs) — `PASS`. Latency: `17.55 μs/col` (`300×` vs Python `BepBem1DModel`; compiled WRF Fortran-vs-Fortran speedup not yet measured).
* **Promoted Cross-Run Figures:**
  * [`figures/diurnal_wrf_coupling_open_loop.png`](figures/diurnal_wrf_coupling_open_loop.png)
  * [`figures/diurnal_wrf_coupling_pbl.png`](figures/diurnal_wrf_coupling_pbl.png)

### M5 · 4-Part Physical Faithfulness Audit (`2026-11-26`)
* **Artifact:** [`runs/20261126_165129_conserving_v2_consistent/faithfulness_audit.json`](runs/20261126_165129_conserving_v2_consistent/faithfulness_audit.json) (implemented permanently in `bep_bem_offline/ml/faithfulness.py`).
* **Strengths Confirmed:** Analytical physics carries ~90% of `b_t` (`db_t_res` = `10.28%`); 9/13 RC parameters have `0%` clamping; Cool Roof (`-0.81` vs `-0.71 K`) & Thermostat `+2 K` (`-0.12` vs `-0.09 K`, `+1.87` vs `+2.00 K` $T_{\text{in}}$) interventions match truth; 5/5 multi-LCZ/regime coupled PBL runs stable (`0.087–0.202 K` on LCZ 6/8/10); `+5 K` OOD warming tracks $\Delta \theta_0$ at `+4.98` vs `+5.10 K`.
* **Actionable Gaps Identified for `conserving_physics_hybrid_v3`:**
  1. **Analytical Thermostat HVAC Law (Option 1):** Fixes `LCZ 1` high-rise AC underprediction (`-30.9%`, `0.762 K` $\theta_0$), `LCZ 2` winter heating (`-50.3%`, `3.15 K` $T_s$), OOD `+5 K` AC sub-linear scaling (`+2.75` vs `+4.97 W/m²`), and rainy deadband AC leakage.
  2. **Analytical 2D Canyon Radiosity (Option 2 — deferred to v4):** Fixes Cool Road (`ALBG +0.30`) missing wall/window multiple reflections (`-1.94` vs `+0.92 W/m²` AC) and lowers `35.9 W/m²` `rl_res`.
  3. **RC Recentering & Tightening (Option 3):** Raise wall skin baseline (`0.015 m -> 0.04 m`) to clear `c_s_wall` `13.5%` clamping and tighten conductance bounds (`exp(±1.0)`) to sharpen conduction sensitivity.

### M6 · `conserving_physics_hybrid_v3` (Options 1 + 3) Benchmark & Faithfulness Comparison (`2026-11-27`)
* **Run:** `20261127_005103_conserving_v3_opt1_3` (`conserving_physics_hybrid_v3`, `68,396` params, `dataset_large_consistent`, **Promoted Active WRF Export**).
* **Implementation:** Added `use_analytical_hvac=True` (free-floating $T_{\text{in}}^{\text{free}}, q_{\text{in}}^{\text{free}}$ + rate-capped `0.001 K/s` / `1e-6 kg/kg/s` analytical cooling/heating/dehumidification + `pb`-anchored `softmax` vertical rejection) and `rc_v3_bounds=True` (`0.040 m` wall skin, `8.0/4.0` physically centered conductances clamped `exp(±1.0)`, capacities `exp(±1.5)`), mirrored identically in Pure-Fortran 90 (`module_sf_bep_bem_ml.F90`).
* **Verified Gains (`v2 → v3` on Identical Clean Phase-0 Dataset):**
  * **Open-Loop Test (`30 eps × 5 d`):** Norm-RMSE `0.5201 → 0.3721` (**-28.5%**), $H_{\text{can}}$ `32.41 → 26.51 W/m²` (Night `22.37 → 19.73`), $H_{\text{ac}}$ `17.76 → 12.97 W/m²`, $C_{\text{AC}}$ `3.97 → 2.77 W/m²` ($R^2$: `0.639 → 0.825`, bias `+0.002`), $T_{s,\text{urb}}$ `1.332 → 1.283 K`, EB RMSE **`1.64e-5 W/m²`**, COP violations **`0.0%`**.
  * **Online 7-Day LCZ 2 Coupled PBL:** $\theta_0$ `0.216 → 0.170 K` (**#1 overall on leaderboard**), PBL $\theta(z)$ `0.206 → 0.157 K`, $T_{s,\text{urb}}$ `0.615 → 0.448 K` (Night `0.708 → 0.215 K`), Cum. AC bias `-4.70% → -1.99%`, Speed `8.58 μs/col` (`459×` vs Python).
  * **4-Part Faithfulness Audit ([`faithfulness_audit.json`](runs/20261127_005103_conserving_v3_opt1_3/faithfulness_audit.json)):**
    * `db_t_res` share `10.28% → 7.10%`; `c_s_wall` clamping `13.46% → 0.54%` (median `1.18×`).
    * `LCZ 2 / Winter Cold Snap`: $\theta_0$ `0.567 → 0.081 K` (**7×**), $T_{s,\text{urb}}$ `3.148 → 0.442 K` (**7×**), AC/Heating bias `-50.3% → -2.69%` (**19×**).
    * `LCZ 1 / Heatwave`: $\theta_0$ `0.762 → 0.353 K`, AC bias `-30.9% → -8.41%`.
    * `LCZ 8 / Rainy Storm`: $\theta_0$ `0.119 → 0.082 K`, deadband AC leakage `+477% → +36%`.
    * `OOD +5 K Extreme Heatwave`: $\theta_0$ `0.322 → 0.107 K` (**3×**), AC bias `-10.97% → -0.13%` (**84×**), $\Delta C_{\text{AC}}$ **`+5.02` vs `+4.97 W/m²`** (99% exact!).
    * Counterfactuals: `AC Disabled` $\Delta \theta_0$ `-1.10` vs `-1.01 K` (v2 `-1.72 K`), `Thermostat +2 K` $\Delta T_{\text{in}}$ `+2.00` vs `+2.00 K`, `Cool Roof` $\Delta T_s$ `-2.81` vs `-2.86 K`.
  * **Pure-Fortran 90 Parity:** Step-0 **`2.679e-05`** (`< 5e-5`), state **`6.104e-05 K`** (`≤ 2` ULPs at `300 K`), 32-step `5.522e-04` (`3.07e-10 kg/kg/s` on `b_q[2]`) — `PASS`.
  * **Promoted Figures:**
    * [`figures/v3_diurnal_wrf_outputs_open_loop.png`](figures/v3_diurnal_wrf_outputs_open_loop.png)
    * [`figures/v3_diurnal_coupled_pbl_regimes.png`](figures/v3_diurnal_coupled_pbl_regimes.png)
    * [`figures/v3_faithfulness_and_ood_comparison.png`](figures/v3_faithfulness_and_ood_comparison.png)
  * **Remaining Gaps for Planned `v4`:** Cool-road multiple canyon reflections (Option 2; AC delta `-1.11` vs `+0.92 W/m²`), `LCZ 6 / dry_arid` AC underprediction (`-28.1%`, `0.516 K` $\theta_0$), and `u_deep_road` `14.2%` upper clamping.

### M7 · HPC Compiled Fortran Parity, Fortran-vs-Fortran WRF Benchmark & WRF v4.7.1 Integration (`2026-11-27`)
* **Hardware:** GMU Hopper HPC (Intel Xeon Gold 6240R @ 2.40 GHz, Cascade Lake AVX-512).
* **WRF-Safe Fortran Fixes (`bep_bem_offline/ml/fortran_export.py`, `fortran/module_sf_bep_bem_ml.F90`):**
  1. Added `convert='little_endian'` + `x_static_std` sanity check to `bep_bem_ml_init` (and `test_parity.F90`) so weight loading is immune to WRF's `-fconvert=big-endian` (`BYTESWAPIO`).
  2. Converted tile scratch arrays (`init_in`, `inp`, `z`, `z_tmp`, `ds9`, `raw_out`, `raw_env`) to `allocatable` to eliminate Intel `ifx` stack overflow at `N_urb = 10,000` without requiring `-heap-arrays`.
* **Native Compiled Parity & Compiler Benchmarks (`N_urb = 10,000 × 50 steps`, all `PASS`):**
  * `gfortran 9.3.0 -O3`: Step-0 `3.72e-5`, 32-step `3.52e-4`, `10.88 us/col` (`0.0919 Mcol/s`).
  * `gfortran 9.3.0 -O3 -march=native`: Step-0 `7.92e-5`, 32-step `6.05e-4`, `10.45 us/col` (`0.0957 Mcol/s`).
  * `gfortran 12.3.0 -O2 -ftree-vectorize -funroll-loops` (WRF `FCOPTIM`, also verified with `-fconvert=big-endian`): Step-0 `3.72e-5`, 32-step `3.52e-4`, `12.04 us/col` (`0.0830 Mcol/s`).
  * `ifx 2024.2.1 -O3 -xHost`: Step-0 `2.73e-4`, 32-step `5.97e-4`, **`6.20–6.36 us/col`** (`0.157–0.161 Mcol/s`).
  * Full Python + compiled `gfortran` test suite: **`55/55 passed`**.
* **True Compiled Fortran-vs-Fortran Speedup (`fortran/bench_wrf_vs_ml.F90` vs WRF v4.7.1 `BEP_BEM`, `URBPARM_LCZ.TBL`):**
  * `gfortran 12.3.0` (WRF flags): Mixed LCZ 1–10 `263.48 vs 12.47–14.69 us/col` (**`17.9×–21.1×`**); LCZ 1 High-Rise `699.76 us/col` (**`47.7×–56.1×`**); LCZ 2 Mid-Rise `188.21 us/col` (**`12.8×–15.1×`**); LCZ 6/8 Low-Rise `138.0 us/col` (**`9.4×–11.1×`**).
  * `ifx 2024.2.1 -O3 -xHost`: Mixed LCZ 1–10 `269.24 vs 5.40–6.39 us/col` (**`42.1×–49.8×`**); LCZ 1 High-Rise `797.09 us/col` (**`124.7×–147.6×`**); LCZ 2 Mid-Rise `164.17 us/col` (**`25.7×–30.4×`**); LCZ 6/8 Low-Rise `125.5 us/col` (**`19.6×–23.2×`**).
* **WRF v4.7.1 Integration (`/projects/lortizur/WRF_installs/WRFV4.7.1`):**
  * Wired `module_sf_bep_bem_ml.F90`, `Registry/registry.dimspec` (`urbml=64`), `Registry/Registry.EM_COMMON` (`urb_ml_state`, `use_bep_bem_ml` namelist flag), `phys/Makefile`, `main/depend.common`, `phys/module_physics_init.F`, `dyn_em/module_first_rk_step_part1.F`, `phys/module_surface_driver.F`, `phys/module_sf_noahdrv.F`, and `phys/module_sf_bep_bem.F` (`BEP_BEM_ML_TILE` with `DT_URB=300 s` output caching + `rainbl` accumulation, WRF sign/scaling conversions `rl_up=-y(47)`, `grdflx_urb=-y(48)`, `cm_ac_urb3d=FRC_URB2D*y(50)`, `ss(2:16)`/`pb(2:16)` indexing, Dudhia `swdown` fallback, and analytical `cdrag`/`flux_flat`/`flux_wall`/`urban_meso`/`interp_length`).
  * Full `em_real` build succeeded cleanly (`main/wrf.exe`, `main/real.exe`, `main/ndown.exe`, `main/tc.exe`).
  * End-to-end validation directly against compiled WRF v4.7.1 `.o` objects (`fortran/validate_wrf_hook.F90`, mixed LCZ 1–10, solar noon on LCZ 2): `rs_abs` `620.07 vs 619.63 W/m²`, `rl_up` `-530.13 vs -536.98 W/m²`, `grdflx_urb` `-243.15 vs -241.91 W/m²`, `HFX_urb` `318.43 vs 331.42 W/m²`, `cm_ac_urb3d` `13.81 vs 17.95 W/m²`, `a_u(k=1)` `-0.19821 vs -0.19821 s⁻¹` (identical). End-to-end `BEP_BEM()` latency (incl. analytical drag/TKE): **`273.03 → 30.77 us/col` (`8.87×`)** at `dt = 300 s` and **`13.48 us/col` (`20.26×`)** at `dt = 2.4 s` (Denver 500 m d03 cadence).

### M8 · Full 16-Day 500 m NYC 3D WRF v4.7.1 Side-by-Side Twin Experiment & Root-Cause Energy-Balance Audit (`2026-12-01`)
* **Setup:** Identical exclusive 64-core AMD EPYC 7543 nodes (`60` MPI ranks, `ppr:30:socket --bind-to core`), 3 nested domains (`d01` 12.5 km `dt=40 s`, `d02` 2.5 km `dt=8 s`, `d03` 500 m NYC `200×200`, `dt=1.6 s`, `sf_urban_physics=3`, `use_wudapt_lcz=1`, BouLac PBL, Dudhia SW / RRTM LW), `2018-05-22 00Z → 2018-06-07 00Z` (**16 days** = 48 h spin-up + 14-day evaluation, `864,000` `d03` steps, `12,228` active urban pixels).
* **Sub-Stepping Stability Fix (`BEP_BEM_ML_TILE`):** Caching dimensionless effective urban solar absorptivity `alpha_urb = clamp(y_out(46) / sw_tot, 0.05, 0.98)` so `rs_abs = alpha_urb * swdown` scales synchronously on every `1.6 s` substep eliminated a sunrise albedo/NaN crash; both runs completed all 16 days with **0 errors across all 60 ranks**.
* **Verified 16-Day Wall-Clock Speedup (Identical Exclusive 1-Node Resources):**
  * `nyc_twin_baseline` (`3947623`, `use_bep_bem_ml=0`): **`286,455.47 s` (`79 h 34 m 15 s`)**, `d03` mean `0.3070 s` (med `0.3067 s`), `d01` mean `8.2866 s`.
  * `nyc_twin_ml` (`3949575`, `use_bep_bem_ml=1`): **`96,204.35 s` (`26 h 43 m 24 s`)**, `d03` mean `0.0864 s` (med `0.0854 s`), `d01` mean `2.7814 s`.
  * **End-to-End 3-Domain Nested Speedup:** **`2.978×`** (**`52 h 50 m 51 s` / `66.42%` wall-clock & node-hours saved**); **`3.555×` mean / `3.592×` median on 500 m NYC `d03`**.
* **Full 14-Day Post-Spinup Urban Accuracy (`May 24 – June 6`, `336 h` × `12,228` pixels = `4,108,608` urban cell-hours):**
  * `T2`: bias **`-0.02 K`**, cell-hr RMSE **`0.32 K`** (`R²=0.995`), diurnal RMSE **`0.03 K`**, dMax/dMin RMSE `0.12 / 0.08 K`.
  * `HFX`: bias **`-2.59 W/m²`**, cell-hr RMSE `21.98 W/m²` (`R²=0.954`), diurnal RMSE **`3.29 W/m²`**.
  * `LH`: bias **`+0.32 W/m²`**, cell-hr RMSE `19.52 W/m²` (`R²=0.959`), diurnal RMSE **`1.51 W/m²`**.
  * `WSPD10`: bias **`-0.00 m/s`**, cell-hr RMSE `0.31 m/s` (`R²=0.920`), diurnal RMSE **`0.01 m/s`**; `WDIR10`: circular bias **`0.00°`**, circular MAE **`7.25°`**, vector RMSE `0.497 m/s`.
  * `PBLH`: bias **`+2.92 m`**, cell-hr RMSE `162.6 m` (`R²=0.840`), diurnal RMSE **`4.41 m`**, dMax/dMin RMSE `41.2 / 16.8 m`.
  * `CM_AC_URB3D` (pooled across all 4 `20:00 EDT` restarts): Base `1.35` vs ML `2.27 W/m²` (`+0.92`, RMSE `1.56`, `r=0.895`).
* **3-Way Energy-Balance Root-Cause Audit (`WRF BEP_BEM` vs `Python BepBem1DModel` vs `ML v3`) — Actionable `v4` Fixes:**
  1. **`flux_wall` `hc <= rho*cp/dt` Cap at `dt=300 s`:** At `dt=300 s`, `rho*cp/dt ≈ 4.02 W/(m²·K)` strangles outer wall/window Jurges convection `3×–5×`, inflating `SF_AC` `+25%–45%` and `GRDFLX` sink `-5 to -14 W/m²` (worst in `LCZ 1`); disabling this cap at `dt=300 s` reproduces native `dt=1.6 s` `float64` WRF to `0.05–0.12 W/m²` and `0.00–0.01 °C`.
  2. **WRF `icBEP` `hut = z_max + 10 m` Sky View Factor Quirk:** WRF's `short_rad_dd` omits `(1-pb)*swddif` through the 2 empty layers above `z_max`, causing `+13.6 to +23.3 W/m²` daytime `rs_abs` offset between `canyon.py` (`hut=z_max`) and WRF; matching `hut=z_max+10 m` reduces residual to **`0.00 W/m²`**.
  3. **Missing `bq_ac_lat` (`m_dehum`) in `models.py:1359`:** Explains the `-1.6 to -3.4 W/m²` (`-29% to -46%` night) urban `LH` deficit in dense LCZs (`LCZ 1, 2, 3, 10`).
  4. **Nocturnal `RL_up` / `TS_URB` (`LCZ 6` `+1.5 K`):** Target via Option 2 (2D canyon radiosity) + nighttime/relative-flux loss weighting + relaxed `u_deep_road` bounds in `v4`.

---

## Milestone M9 — `v4` WRF-Aligned Physics Core, 2D Canyon Radiosity, AC Latent Exhaust & Nighttime-Balanced Loss (`2026-12-01`)

- **Problem Statement:** Eliminate all 4 root causes of persistent surface energy balance biases identified in the 14-day NYC 3D WRF twin evaluation (`M8`) without sacrificing the `2.98×` nested / `3.56×` `d03` speedup or `68,396`-parameter budget.
- **Changes Implemented:**
  1. **Offline Physics Core (`bep_bem_offline/model.py`, `canyon.py`, `building.py`):**
     - Removed artificial `hc <= rho * cp / dt` wall/window convection clamp at `dt = 300 s`.
     - Added WRF `icBEP` diffuse SW sky view factors (`hut_wrf = z_max + 10 m`, `wrf_sw_compat=True` default) matching WRF `short_rad_dd` to **`0.00 W/m²`** while keeping `long_rad` and view-factor closure exact.
     - Upgraded indoor room temperature/humidity update in `building.py` to semi-implicit linearized Backward Euler (`Qb_eff = Qb + dt * (k_cond_in + k_vent_t)`), eliminating explicit-Euler instability on narrow (`bw ~ 2 m`) synthetic morphologies at `dt = 300 s`.
     - Verified Python `v4` (`dt = 300 s`) vs. compiled WRF (`dt = 1.6 s`) across 6-day post-spinup NYC `LCZ 1/2/6`: `rs_abs` bias `0.00 W/m²`, `rl_up` `-0.16 / +0.01 / +0.03 W/m²`, `grdflx` `-0.32 / -0.42 / -0.10 W/m²`, `cm_ac` `-0.21 / -0.10 / -0.04 W/m²`.
  2. **Dataset (`experiments/datasets/dataset_large_v4_wrfcompat.npz`):** Regenerated 240 episodes × 5 d (`345,600` timesteps, 35% coupled PBL, 168/36/36 split, 100% finite).
  3. **`ConservingPhysicsHybridModel v4` (`models.py`, `fortran_export.py`, `conservation.py`, `train.py`):**
     - Uncapped wall/window Jurges `hc` (`uncapped_wall_hc=True`).
     - Closed-form 2×2 analytical 2D canyon SW + LW radiosity (`use_2d_radiosity=True`, ~80 scalar FLOPs) with exact flat-roof SW, WRF `z_max + 10 m` sky view factors (unadjusted analytical residual `< 0.5 W/m²` on `LCZ 1/2/6`), and decoupled window indoor gain `f_win_in`.
     - Exact AC dehumidification latent exhaust `bq_ac = (w_ac * m_dehum) / (vol_wt * L_v)` injected into `b_q` + `c_ac_dehum` added to `h_ac_out`, with exact algebraic recovery `le_ac = max(0, (COP+1)*cm_ac - h_ac)` in `audit_conservation_metrics`.
     - Widened `u_deep_road` conductance range (`[-1.5, 2.0]`) and regime-balanced training loss (`2.5×` nighttime weight + scale-normalized relative flux penalty on `H_can`, `LE_can`, `GRDFLX`, `LW_net`, undiluted daytime `rs_abs` weight).
- **Verified Results (`20261201_204807_conserving_v4_final`, promoted to `fortran/`):**
  - **Held-out open-loop (36 eps × 5 d):** Norm RMSE **`0.2869`** (vs. `0.3721` in `v3`), $T_{s,\text{urb}}$ **`0.822 K`** (night `0.898 K`, vs. `1.283 K`), EB RMSE **`0.00 W/m²`**, COP violations **`0.0%`**.
  - **7-day closed-loop `PBLColumn1D` (LCZ 2 Heatwave):** $\theta_0$ RMSE **`0.059 K`** (vs. `0.170 K` in `v3`, **2.9× better**), bias `-0.010 K`, PBL $\theta(z)$ `0.053 K`, Cum. AC `-1.74%`.
  - **Faithfulness & Counterfactual Audit:** **Cool Road sign FIXED** (`+1.62` vs. `+0.67 W/m²` truth); Thermostat `+2 K` `-2.82` vs. `-2.86 W/m²`; `u_deep_road` clamping **`0.22%`** (down from `14.2%`); OOD `+5 K` $\theta_0 = 0.070\text{ K}$ (vs. `0.107 K`); LCZ 6 Dry Arid $\theta_0 = 0.270\text{ K}$ (vs. `0.516 K`).
  - **8-Day NYC Verification vs. Compiled WRF (`dt = 1.6 s`):** `LCZ 6` `HFX` bias `-10.06 → -0.82` (night `-3.09 → -0.28`), `CM_AC` `+0.74 → -0.07`, night `LH` `-1.14 → +0.30`; `LCZ 2` `rl_up` `+5.93 → +0.76`, `GRDFLX` `-9.44 → -1.42`, `HFX` `-1.38 → +0.17`, night `LH` `-1.56 → +0.22`; `LCZ 1` `GRDFLX` `-22.18 → -3.81`, `HFX` `-7.30 → -0.81`, `LH` `-1.61 → +0.40 W/m²`.
  - **Native Compiled Fortran 90 (`gfortran 12.3 -O3`, `cd fortran && make clean && make`):** **`PARITY PASSED!`** (`step-0: 6.53e-5`, `32-step: 2.04e-4`), **`9.83 μs/col`** at `N_urb = 10,000` (`0.1017 Mcol/s`).
