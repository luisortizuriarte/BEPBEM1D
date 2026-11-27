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
* **Actionable Gaps Identified for Planned `conserving_physics_hybrid_v3`:**
  1. **Analytical Thermostat HVAC Law:** Fixes `LCZ 1` high-rise AC underprediction (`-30.9%`, `0.762 K` $\theta_0$), `LCZ 2` winter heating (`-50.3%`, `3.15 K` $T_s$), OOD `+5 K` AC sub-linear scaling (`+2.75` vs `+4.97 W/m²`), and rainy deadband AC leakage.
  2. **Analytical 2D Canyon Radiosity:** Fixes Cool Road (`ALBG +0.30`) missing wall/window multiple reflections (`-1.94` vs `+0.92 W/m²` AC) and lowers `35.9 W/m²` `rl_res`.
  3. **RC Recentering & Tightening:** Raise wall skin baseline (`0.015 m -> 0.04 m`) to clear `c_s_wall` `13.5%` clamping and tighten conductance bounds to sharpen roof-insulation skin sensitivity.
