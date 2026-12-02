---
name: bep-bem-offline
description: >-
  Comprehensive guide and domain expert knowledge for the BEPBEM1D offline urban physics model,
  physics-hybrid ML emulation pipeline, and Pure-Fortran 90 WRF export. Use whenever working on
  the BEPBEM1D codebase, running tests, executing diurnal or coupled PBL simulations, modifying
  BEP/BEM physical parameterizations, updating ConservingPhysicsHybridModel, auditing faithfulness
  or conservation, benchmarking Fortran speed, or integrating with WRF v4.8.0.
---

# BEPBEM1D: Offline Urban Physics & Physics-Hybrid ML Guide

This skill equips agents with domain expertise, physical formulations, execution procedures, and codebase conventions for the **BEPBEM1D** project across both Linux/HPC and Windows environments.

---

## 1. Project Overview & Scientific Basis

`BEPBEM1D` is a standalone 1D Python implementation of WRF v4.8.0's multi-layer urban parameterization schemes coupled with a First-Law energy-conserving physics-hybrid ML emulator exported to Pure Fortran 90:
* **BEP (Building Effect Parameterization):** Multi-layer urban canopy scheme (Martilli et al., 2002) representing aerodynamic drag, wake/buoyancy TKE, Louis (1979) horizontal surface fluxes, and multi-direction street canyon radiation/shadowing across vertical levels.
* **BEM (Building Energy Model):** Multi-floor building energy model (Salamanca et al., 2010) calculating indoor room air temperature/humidity, multi-layer wall/roof/floor/ground thermal conduction, Karlsson–Roos glazing radiation, occupant/equipment internal loads, natural ventilation, and HVAC sensible/latent atmospheric rejection.
* **Physics-Hybrid ML Emulator (`ConservingPhysicsHybridModel v3`):** Combines a lightweight residual MLP (68k params estimating radiation splits, bounded 2-node RC thermal multipliers centered on a 4 cm wall skin baseline, zero-sum vertical redistributions, and window glass temperature) with a built-in deterministic **Robin Predictor-Corrector + analytical thermostat/humidistat HVAC solver** on 11 physical states, guaranteeing exact canopy energy closure (`~1.64e-5 W/m²`) and `0.0%` COP violations. Compiled to zero-dependency, MPI-safe Pure Fortran 90 (`fortran/module_sf_bep_bem_ml.F90`).

### Official WRF v4.8.0 Source Equivalents
* `WRF/phys/module_sf_bep.F`: Standalone BEP street canyon geometry, drag, and canyon radiation.
* `WRF/phys/module_sf_bem.F`: BEM indoor building energy balance, HVAC regulation, radiation matrix solvers.
* `WRF/phys/module_sf_bep_bem.F`: Coupled BEP+BEM orchestrator (`BEP_BEM`, `param`, `interpol`, `buildings`, `urban_meso`, `flux_flat`, `flux_wall`, `interp_length`, `upward_rad`).
* `WRF/run/URBPARM.TBL` & `WRF/run/URBPARM_LCZ.TBL`: Thermal properties, canyon morphology, building height histograms, and HVAC schedules for USGS categories 1–3 and WUDAPT LCZ urban categories 1–10 (+ 11 Asphalt).

*(Scope note: WUDAPT LCZ 1–11, continuous morphology, `upward_rad` diagnostics, Phase-0 time-level energy consistency, 1D coupled `PBLColumn1D`, and `ConservingPhysicsHybridModel v3` + Fortran 90 export are implemented and verified. Rooftop PV panels and vegetated green roofs remain unimplemented.)*

---

## 2. Execution Environments (OS-Portable)

Always run Python inside the project's `./env` environment (never bare system Python):

### Linux / HPC (Primary Development & Benchmarking)
```bash
# Run full pytest test suite (automatically runs compiled gfortran parity when gfortran is on PATH):
mamba run -p ./env python -m pytest tests/ -v

# Run 24-hour diurnal physics driver:
mamba run -p ./env python examples/run_sim.py

# Run cataloged ML training / evaluation pipeline:
mamba run -p ./env python examples/run_ml_pipeline.py --quick --tag quick_smoke

# Inspect or rebuild the experiment catalog:
mamba run -p ./env python -m bep_bem_offline.ml.catalog status
mamba run -p ./env python -m bep_bem_offline.ml.catalog compare <run_a> <run_b>

# Compile & run standalone Fortran parity + 10,000-column CPU latency benchmark:
cd fortran && make clean && make         # or: make FC=ifx / make FC=ifort / make FC=ftn
```

### Windows Workstation
Check the local gitignored `.agents/AGENTS.md` for machine-specific `mamba.bat` / `miniforge-pypy3` paths.

---

## 3. Codebase Architecture & Key Files

* **Core Physics (`bep_bem_offline/`):**
  * `solvers.py`: `thomas_solver` (with zero-pivot guard), `solve_linear_system`, `gauss_jordan_solver`.
  * `parameters.py`: `UrbanParameters` for USGS 1–3, WUDAPT LCZ 1–11, and `from_continuous_morphology(...)`.
  * `thermal_layer.py`: 10-layer fully implicit Backward Euler conduction (`solve_conduction_conductivity` with Robin damping, `solve_conduction_diffusivity`).
  * `radiation_helper.py`: Clarke view factors, Karlsson–Roos window albedo, 6-surface room SW/LW solvers.
  * `canyon.py`: Multi-direction BEP canyon shadowing, coupled SW/LW reflections, road conduction, and road rainwater film `dg`.
  * `building.py`: Multi-floor BEM interior radiation, ventilation, internal loads, signed rate-capped thermostat/humidistat, semi-implicit 6 mm windows, roof water film `dgr`.
  * `model.py`: `BepBem1DModel` orchestrator (with Phase-0 post-step Robin/evaporation time-level consistency), Louis (1979) `flux_flat`, `compute_cdrag`, `interp_length`, `get_surface_diagnostics()` (`upward_rad`), `get_reduced_state()`, and conservative mesoscale grid mapping (`interpol_meso_to_urban`, `compute_meso_geometry`, `map_urban_tendencies_to_meso`).
  * `pbl_column.py`: 28-layer (0–2000 m) BouLac-inspired `PBLColumn1D` closed-loop testbed with swappable physics/ML backends and upper-air synoptic nudging (zero below 150 m).
* **ML Emulation, Auditing & Fortran Export (`bep_bem_offline/ml/`):**
  * `schema.py`: Canonical 15-level (0–75 m) WRF contract `v1_nz15_s61_d86_o52_st11` & leak-free `FeatureScaler`.
  * `data_gen.py`: Multi-regime weather (7 regimes) + LCZ 1–10 / LHS continuous morphology + 35% coupled-PBL episode generator.
  * `baselines.py` & `models.py`: `Climatology`, `InstantaneousMLP`, `LaggedHGB`, `HybridPhysicsGRU`, `ReducedStateMLP`, `PhysicsHybridModel`, and `ConservingPhysicsHybridModel` (`v1–v3`) + `PBLColumn1D` wrappers.
  * `train.py`: 3-stage curriculum autoregressive rollout trainer & composite physics-informed loss.
  * `evaluate.py`, `conservation.py`, `faithfulness.py`: Open-loop, slice-based, conservation closure, 7-day coupled PBL, 4-part physical faithfulness & OOD `+5 K` audits, and CPU latency benchmarks.
  * `fortran_export.py`: Little-endian float32 weight serializer, Pure-Fortran 90 module + `test_parity.F90` generator, pure-NumPy IEEE-754 parity mirror, and `gfortran` runner.
  * `catalog.py`: `ARCHITECTURE_REGISTRY`, `ExperimentCatalog`, self-describing `.pt` checkpoints, dataset SHA-256 registry, `fortran/` promotion, and CLI (`status`, `rebuild`, `compare`, `audit`).
* **Documentation, Experiments & Active Fortran Export:**
  * `docs/SYSTEM_OVERVIEW.md` & `docs/urban_parameterization_doc.md`
  * `experiments/`: `ARCHITECTURES.md`, `LEADERBOARD.md`, `RESEARCH_LOG.md`, `catalog.{csv,json}`, `datasets/`, `figures/`, immutable `runs/<run_id>/`.
  * `fortran/`: Active promoted `module_sf_bep_bem_ml.F90`, `test_parity.F90`, `Makefile`, `ACTIVE_EXPORT.json`, `WRF_INTEGRATION_GUIDE.md`.

---

## 4. Critical Conventions & Implementation Pitfalls

1. **Floor Height `dzlev` vs. Canopy Height `ZR`:** Floor spacing is constant (`dzlev = 5.0 m`, matching `canyon.dz_u`). Never compute `dzlev = ZR / nlev`.
2. **`ThermalLayer` Ordering:** Index `0` (`flux_inner`) is deep/interior; index `N-1` (`flux_outer`) is the exposed skin (2.5 mm). Graded thicknesses go thick → thin (`[0.20, ..., 0.0025]`).
3. **6-Surface Room Area:** `Building.surwal` has 6 elements (4 walls + floor + ceiling) for exact interior shortwave conservation.
4. **Signed Thermostat/Humidistat & `air_cond` Ordering:** Cap cooling/heating rate at `temp_rat = 0.001 K/s` with proper sign; zero `hlneed = 0.0` whenever `hsneed <= 0.0` before updating `q_indoor`.
5. **Phase-0 Time-Level Consistency:** Always evaluate surface Robin damping, rain-bucket drawdown, and post-step diagnostic fluxes consistently at `T^{n+1}` to avoid transient storm energy-balance spikes.
6. **Fortran Loop-2 Variable Reloading:** Inside `module_sf_bep_bem_ml.F90`'s tile-batched `bep_bem_ml_step_tile`, Loop 1 builds MLP inputs and Loop 2 runs the physics solver—every per-column variable from `x_static(i, :)` or `x_dyn(i, :)` used in Loop 2 MUST be explicitly loaded inside Loop 2 (never assume Loop 1's scalar survived across columns!).
7. **Experiment Catalog Discipline:** Never overwrite `experiments/runs/<run_id>/`; always log new runs/audits through `catalog.py` and keep `experiments/RESEARCH_LOG.md` updated.
8. **3D WRF Twin Evaluation Protocol & Map Conventions:** Whenever evaluating 3D WRF baseline-vs-ML twin runs (after discarding spin-up):
   * Evaluate the **entire 24 h diurnal cycle** (explicitly checking both daytime peaks and nighttime/low-flux relative bias) across **both complete surface energy balance components** (`SW_net = (1 - ALBEDO)*SWDOWN`, `LW_net = EMISS*(GLW - σ*TSK⁴)`, `R_net = SW_net + LW_net`, `HFX`, `LH`, `GRDFLX`) **and coupled weather variables** (`T2`, `Q2`, `PBLH`, earth-rotated 10 m wind speed `WSPD10`, circular 10 m wind direction `WDIR10`).
   * Standard 6-figure evaluation suite:
     1. **Day Max Energy Flux Maps** (`Baseline`, `ML`, `Difference (ML − Base)`, `Per-Pixel Daily-Max RMSE`) across all energy balance components.
     2. **Day Min Energy Flux Maps** (`Baseline`, `ML`, `Difference (ML − Base)`, `Per-Pixel Daily-Min RMSE`) across all non-zero energy balance components.
     3. **Day Max Weather Maps** (`T2`, `Q2`, `PBLH`, `WSPD10`, daytime `WDIR10`).
     4. **Day Min Weather Maps** (`T2`, `Q2`, `PBLH`, `WSPD10`, nighttime `WDIR10`).
     5. **Diurnal Cycle of Energy Fluxes** for `All Urban` (`FRC_URB2D > 0`) plus 3 distinct LCZ classes (e.g., `LCZ 1`, `LCZ 2`, `LCZ 6`).
     6. **Diurnal Cycle of Weather Variables** for `All Urban` plus 3 distinct LCZ classes.
   * **Mandatory Map Styling:** Always **mask out ocean/water pixels** (`LANDMASK == 0`) with a crisp coastline contour (`LANDMASK = 0.5`), and **do not include lat/lon ticks or tick labels** on map axes. Keep local WRF evaluation scripts gitignored (`examples/eval_*.py`).

---

## 5. Reference Documentation

* [Physics & Formulation Guide](./references/physics_and_formulation.md)
* [Codebase Architecture & Data Flow](./references/codebase_architecture.md)
* High-level system overview: `docs/SYSTEM_OVERVIEW.md`
* WRF v4.8.0 coupling & HPC build guide: `fortran/WRF_INTEGRATION_GUIDE.md`
