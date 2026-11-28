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
