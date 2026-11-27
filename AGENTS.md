# BEPBEM1D — Project Context & Agent Guidelines

This file provides persistent, cross-machine project context for Antigravity and coding agents across Windows and Linux/HPC workspaces.

---

## 1. Mission & Current State of the Art

**BEPBEM1D** is a standalone 1D offline Python implementation of WRF v4.8.0 **BEP-BEM** urban canopy physics paired with a **First-Law energy-conserving physics-hybrid ML emulator** that compiles to zero-dependency **Pure-Fortran 90** (`fortran/module_sf_bep_bem_ml.F90`) for drop-in WRF coupling.

- **Active SOTA Architecture:** `conserving_physics_hybrid_v3` (`ConservingPhysicsHybridModel`, 68,396 params)
- **Active Promoted Run:** `20261127_005103_conserving_v3_opt1_3` (promoted to `fortran/`, tracked in `fortran/ACTIVE_EXPORT.json`)
- **Active Benchmark Dataset:** `experiments/datasets/dataset_large_consistent.npz` (200 eps × 5 d, Phase-0 consistent physics core, 35% coupled-PBL episodes, 7 weather regimes × LCZ 1–10 + 190 continuous morphologies; 140/30/30 split)
- **Key Verified Metrics (`v3`):**
  - **Open-loop (30 eps × 5 d):** Norm RMSE `0.3721`, $H_{\text{can}}$ `26.51 W/m²`, $H_{\text{ac}}$ `12.97 W/m²` ($R^2 = 0.856$), $C_{\text{AC}}$ `2.77 W/m²` ($R^2 = 0.825$), $T_{s,\text{urb}}$ `1.283 K`.
  - **Exact Conservation:** Canopy EB RMSE `1.64e-5 W/m²` (float32 floor), COP violations `0.0%`, Stefan–Boltzmann `2.22e-5 K`.
  - **Closed-loop 7-day `PBLColumn1D` (LCZ 2 Heatwave):** $\theta_0$ RMSE `0.170 K` (#1 overall), $T_{s,\text{urb}}$ `0.448 K` (night `0.215 K`), Cum. AC bias `-1.99%`.
  - **Faithfulness & OOD Audit:** Winter Cold Snap (`LCZ 2`) $\theta_0 = 0.081\text{ K}$ / HVAC bias `-2.69%`; Compact High-Rise Heatwave (`LCZ 1`) $\theta_0 = 0.353\text{ K}$; OOD `+5 K` Heatwave $\theta_0 = 0.107\text{ K}$ / AC bias `-0.13%`; `c_s_wall` clamping `0.54%`; `db_t_res` share `7.10%`.
  - **Fortran 90 Parity:** PyTorch vs. float32 binary mirror `PASS` (`step-0: 2.68e-5`, `32-step: 5.52e-4`, `state: 6.10e-5 K`). Loop-2 stale `ac_frac` bug fixed in commit `d62a671`.

---

## 2. Active HPC Priorities & Planned `v4` Roadmap

1. **Native Compiled Fortran Parity & Speed Benchmarking (Immediate on HPC):**
   - Run `cd fortran && make clean && make` (supports `FC=gfortran`, `FC=ifx`, `FC=ifort`, `FC=ftn`) to verify `PARITY PASSED!` and record native compiled `us/col` at `N_urb = 10,000`.
   - Benchmark **true compiled Fortran-vs-Fortran speedup** against WRF v4.8.0 `module_sf_bep_bem.F` (note: previously reported `459×` at `8.58 μs/col` is against Python `BepBem1DModel`, not compiled WRF Fortran).
2. **3D WRF v4.8.0 Integration & Twin Experiment:**
   - Follow `fortran/WRF_INTEGRATION_GUIDE.md` to wire `module_sf_bep_bem_ml.F90` with the `use_bep_bem_ml` namelist toggle and run a 48–72 h twin comparison (`0` vs `1`).
3. **Planned `v4` Physics-Hybrid Refinements (when ready to iterate):**
   - **Option 2 — Lightweight 2D Canyon Radiosity:** Fixes the remaining `Cool Road` counterfactual sign error (`v3` predicts `-1.11 W/m²` $\Delta C_{\text{AC}}$ vs. `+0.92 W/m²` truth because bright roads bounce extra solar radiation onto walls/windows).
   - **Dry-Heatwave Latent Ventilation Cancellation:** In dry heatwave closed-loop timeseries, `BEP-BEM (Truth)` sits at `LE_can ≈ 0 W/m²` (ventilation drying cancels AC dehumidification exhaust), whereas `v3` shows a small negative offset (`~ -25 W/m²` in `LCZ 1`, `~ -3 W/m²` in `LCZ 6`).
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
