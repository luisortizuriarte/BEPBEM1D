# BEPBEM1D — Project Context & Agent Guidelines

This file provides persistent, cross-machine project context for Antigravity and coding agents across Windows and Linux/HPC workspaces.

---

## 1. Mission & Current State of the Art

**BEPBEM1D** is a standalone 1D offline Python implementation of WRF v4.8.0 **BEP-BEM** urban canopy physics paired with a **First-Law energy-conserving physics-hybrid ML emulator** that compiles to zero-dependency **Pure-Fortran 90** (`fortran/module_sf_bep_bem_ml.F90`) for drop-in WRF coupling.

- **Active SOTA Architecture:** `conserving_physics_hybrid_v4` (`ConservingPhysicsHybridModel`, 68,396 params)
- **Active Promoted Run:** `20261201_204807_conserving_v4_final` (promoted to `fortran/`, tracked in `fortran/ACTIVE_EXPORT.json`)
- **Active Benchmark Dataset:** `experiments/datasets/dataset_large_v4_wrfcompat.npz` (240 eps × 5 d, WRF-compatible uncapped wall/win `hc` + `icBEP` `z_max + 10 m` diffuse SW + semi-implicit indoor ODE, 35% coupled-PBL episodes, 7 weather regimes × LCZ 1–10 + 230 continuous morphologies; 168/36/36 split)
- **Key Verified Metrics (`v4`):**
  - **Open-loop (36 eps × 5 d):** Norm RMSE `0.2869` (vs. `0.3721` in `v3`), $T_{s,\text{urb}}$ `0.822 K` (night `0.898 K`, vs. `1.283 K` in `v3`), $G_{\text{urb}}$ `39.30 W/m²`, $T_{\text{in}}$ `3.659 K`.
  - **Exact Conservation:** Canopy EB RMSE `0.00 W/m²` (float32 floor, including exact AC latent recovery `le_ac = (COP+1)*cm_ac - h_ac`), COP violations `0.0%`, Stefan–Boltzmann exact.
  - **Closed-loop 7-day `PBLColumn1D` (LCZ 2 Heatwave):** $\theta_0$ RMSE `0.059 K` (#1 overall, vs. `0.170 K` in `v3`), bias `-0.010 K`, PBL $\theta(z)$ `0.053 K`, $T_{s,\text{urb}}$ `0.473 K`, Cum. AC bias `-1.74%`.
  - **Faithfulness & OOD Audit:** Cool Road counterfactual sign **FIXED** (`+1.62` vs. `+0.67 W/m²` truth; was `-1.11` in `v3`); Thermostat `+2 K` `-2.82` vs. `-2.86 W/m²`; `u_deep_road` clamping `0.22%` (was `14.2%`); OOD `+5 K` Heatwave $\theta_0 = 0.070\text{ K}$ (bias `+0.004 K`); LCZ 6 Dry Arid $\theta_0 = 0.270\text{ K}$ (was `0.516 K`); Winter Cold Snap (`LCZ 2`) $\theta_0 = 0.093\text{ K}$ / $T_s = 0.164\text{ K}$.
  - **8-Day NYC Verification vs. Compiled WRF (`dt = 1.6 s`):** Massive `2×–12×` energy-balance bias & RMSE cuts across `LCZ 1`, `LCZ 2`, and `LCZ 6` (e.g., `LCZ 6` `HFX` bias `-10.06 → -0.82 W/m²`, night `-3.09 → -0.28`, `CM_AC` `+0.74 → -0.07`, night `LH` `-1.14 → +0.30`; `LCZ 1` `GRDFLX` `-22.18 → -3.81`, `HFX` `-7.30 → -0.81`, `LH` `-1.61 → +0.40 W/m²`).
  - **Native Compiled Fortran 90 (`gfortran 12.3 -O3`):** `PARITY PASSED!` (`step-0: 6.53e-5`, `32-step: 2.04e-4`), **`9.83 μs/col`** at `N_urb = 10,000` (`0.1017 Mcol/s`).

---

## 2. Active HPC Priorities & Next Steps

1. **Re-run 3D WRF v4.7.1 NYC Twin Experiment with Promoted `v4`:**
   - Copy updated `fortran/module_sf_bep_bem_ml.F90` and `fortran/bep_bem_ml_weights.bin` into `$WRF_DIR/phys/` and `$WRF_DIR/run/`, recompile WRF, and run the 16-day 500 m NYC twin comparison against `nyc_twin_baseline` using our 6-figure full-diurnal energy-balance + weather-variable evaluation suite.
2. **Future `v5` / Physics Extensions (when ready):**
   - Investigate `LCZ 1` extreme heatwave `PBLColumn1D` (`-0.69 K`) and `c_s_wall` lower-bound clamping (`36.7%`) under uncapped `hc_wall` (e.g., implicit Stage-2 wall corrector so thinner wall skins remain unconditionally stable).
   - **Optional WRF v4.8.0 Physics Extensions:** Rooftop PV panels and vegetated green roofs remain unimplemented.

---

## 3. Essential Reading Map (Start Here Before Major Changes)

- `docs/SYSTEM_OVERVIEW.md` — High-level conceptual walkthrough of the entire physics + AI + `PBLColumn1D` + Fortran system.
- `experiments/RESEARCH_LOG.md` — Chronological R&D hypotheses, breakthroughs (`Phase-0`, `v2`, `v3`), and decisions.
- `experiments/ARCHITECTURES.md` & `experiments/LEADERBOARD.md` — Architecture lineage, constraints, known gaps, and ranked benchmarks.
- `bep_bem_offline/ml/README.md` — Exact tensor schema (`v1_nz15_s61_d86_o52_st11`), mathematical conservation layer equations, and training setup.
- `fortran/WRF_INTEGRATION_GUIDE.md` — Exact 1-based Fortran index tables, WRF `Makefile`, `Registry.EM_COMMON`, `phy_init`, and `module_sf_bep_bem.F` hooks.

---

## 4. Mandatory Working Rules & Conventions

1. **Python Environment:**
   - Always run Python, `pytest`, and scripts inside the project's local `./env` environment (never bare system Python):
     - **Linux / HPC:** `mamba run -p ./env python ...` (or `./env/bin/python ...` / `conda run -p ./env python ...`)
     - **Windows:** see local `.agents/AGENTS.md` (gitignored machine-specific paths).
2. **Always Maintain the Experiment Catalog:**
   - Never overwrite existing timestamped folders under `experiments/runs/`.
   - Register new architectures in `ARCHITECTURE_REGISTRY` (`bep_bem_offline/ml/catalog.py`), log runs/audits via `ExperimentCatalog`, append key findings to `experiments/RESEARCH_LOG.md`, and run `python -m bep_bem_offline.ml.catalog rebuild`.
3. **Fortran Parity & WRF Binary Integrity:**
   - Whenever modifying `bep_bem_offline/ml/models.py` or `fortran_export.py`, re-export, verify both PyTorch-vs-NumPy parity AND native compiled Fortran parity (`cd fortran && make clean && make`), and run `pytest tests/`.
   - Remember that `*.bin`, `*.pt`, `*.npz`, and `*.tar.gz` are intentionally gitignored; transfer binary artifacts via `scp`/`rsync` when syncing across machines.
4. **Honest Reporting:**
   - Never cite Python-vs-Python emulator speedup as compiled WRF Fortran-vs-Fortran speedup; always state which baseline was timed.
5. **3D WRF Twin Evaluation Standard (Full Diurnal Cycle × Energy Fluxes + Weather Variables):**
   - Always evaluate the **entire diurnal cycle** (daytime + nighttime, including relative magnitude of persistent biases against small nighttime fluxes) for **both complete surface energy balance components** (`SW_net`, `LW_net`, `R_net`, `HFX`, `LH`, `GRDFLX`, plus AC energy where available) **and coupled weather variables** (`T2`, `Q2`, `PBLH`, 10 m wind speed, 10 m wind direction).
   - Required standard figure suite for multi-day 3D WRF twin evaluations:
     1. **Daily Max & Daily Min Energy Flux Maps** (`Baseline | ML | Difference (ML − Base) | Per-Pixel Temporal RMSE`) for all surface energy balance components.
     2. **Daily Max & Daily Min Weather Variable Maps** (`T2`, `Q2`, `PBLH`, `WSPD10`, `WDIR10`; `Baseline | ML | Difference | RMSE`).
     3. **Diurnal Cycle of Heat Fluxes** for `All Urban` + 3 representative LCZ classes (e.g., `LCZ 1`, `LCZ 2`, `LCZ 6`).
     4. **Diurnal Cycle of Weather Variables** for `All Urban` + 3 representative LCZ classes.
   - **Map conventions:** Always **mask out ocean/water pixels** (`LANDMASK == 0` / `XLAND > 1.5`) and **omit lat/lon axis ticks**. Keep local WRF evaluation/catalog scripts gitignored (`examples/eval_*.py`, `examples/catalog_wrf_twin_runs.py`).
