# 1D Offline BEP/BEM Urban Canopy Model & ML Emulation Pipeline

A standalone, object-oriented 1D offline Python implementation of the **Building Effect Parameterization (BEP)** (Martilli et al., 2002) and **Building Energy Model (BEM)** (Salamanca et al., 2010) multi-layer urban canopy physics schemes from the Weather Research and Forecasting (WRF) model (v4.8.0), together with an end-to-end **Machine Learning (ML) emulation and Pure-Fortran 90 WRF export pipeline**.

This repository supports:
1. Standalone offline scientific experiments and WRF v4.8.0 validation across **USGS categories 1–3**, **WUDAPT Local Climate Zones (LCZ 1–10 + LCZ 11 Asphalt)**, and **continuous urban morphology** (`lp`, `lb`, `h_mean`, `h_std`, `FRC_URB`).
2. **Closed-loop online 1D coupled PBL testing** (`PBLColumn1D`) to verify multi-day numerical stability before deploying into 3D WRF.
3. **First-Law energy-conserving physics-hybrid ML emulators** (`ConservingPhysicsHybridModel` `v1–v3`, `PhysicsHybridModel`) benchmarked against stateful and stateless baselines (`HybridPhysicsGRU`, `ReducedStateMLP`, `InstantaneousMLP`, `LaggedTabular HGB`, `Climatology`) with curriculum multi-step rollout training, 4-part physical faithfulness auditing, and automatic export to **zero-dependency, MPI-safe, tile-batched Fortran 90** (`fortran/module_sf_bep_bem_ml.F90`).

> **New to this repository?** Start with the high-level conceptual guide in **[`docs/SYSTEM_OVERVIEW.md`](docs/SYSTEM_OVERVIEW.md)** for a plain-English walkthrough of both the physics-based modules and the AI emulation system.

---

## Directory Structure

```text
BEPBEM1D/
├── bep_bem_offline/          # Core urban physics & ML package
│   ├── __init__.py           # Public API exports
│   ├── solvers.py            # Thomas tridiagonal & Gauss-Jordan solvers
│   ├── parameters.py         # WRF URBPARM.TBL (USGS 1-3), URBPARM_LCZ.TBL (LCZ 1-11) & continuous morphology
│   ├── thermal_layer.py      # 1D implicit Backward Euler multi-layer conduction solver
│   ├── radiation_helper.py   # View factors, Karlsson-Roos window albedo, room radiosity
│   ├── canyon.py             # Multi-direction BEP street canyon radiation & road conduction
│   ├── building.py           # Multi-floor BEM envelope, indoor loads, ventilation & HVAC
│   ├── model.py              # BepBem1DModel, Louis (1979) fluxes, upward_rad & conservative grid mapping
│   ├── pbl_column.py         # 1D BouLac-inspired coupled PBL vertical diffusion testbed
│   └── ml/                   # End-to-end ML emulation, cataloging & Fortran export subpackage
│       ├── catalog.py        # Experiment catalog, architecture registry, dataset registry & leaderboard
│       ├── schema.py         # Canonical 15-level (0-75 m) WRF tensor contract & leak-free FeatureScaler
│       ├── data_gen.py       # Multi-regime weather + LCZ/LHS morphology generator & coupled-PBL episodes
│       ├── baselines.py      # Climatology, InstantaneousMLP, and Lagged HistGradientBoosting baselines
│       ├── models.py         # ConservingPhysicsHybridModel (v1-v3), PhysicsHybridModel, GRU/MLP & PBL wrappers
│       ├── conservation.py   # First-Law energy/mass/COP conservation auditing & Phase-0 diagnostics
│       ├── faithfulness.py   # 4-part parameter, counterfactual, multi-LCZ & OOD +5 K faithfulness audits
│       ├── train.py          # Curriculum multi-step autoregressive rollout trainer & physics-informed loss
│       ├── evaluate.py       # Open-loop, slice-based, bootstrap CI, 1D coupled PBL & CPU latency benchmarks
│       └── fortran_export.py # Flat IEEE-754 binary serializer, Fortran 90 generator & parity verifier
├── docs/                     # High-level conceptual & WRF technical documentation
│   ├── SYSTEM_OVERVIEW.md    # End-to-end conceptual guide (physics core -> AI hybrid -> WRF Fortran export)
│   └── urban_parameterization_doc.md # WRF v4.8.0 BEP & BEP_BEM equations and Fortran call flow
├── experiments/              # Structured ML experiment catalog (datasets, immutable runs, leaderboard)
│   ├── ARCHITECTURES.md      # Auto-generated architecture lineage, constraints & known gaps
│   ├── RESEARCH_LOG.md       # Chronological R&D hypotheses, milestones & decisions
│   ├── catalog.csv           # Append-only structured metrics, conservation & audit ledger
│   ├── catalog.json          # Machine-readable catalog index (datasets, runs, audits, active export)
│   ├── LEADERBOARD.md        # Auto-generated directory map, dataset table & ranked leaderboard
│   ├── datasets/             # Fingerprinted reusable .npz datasets (gitignored) + *_meta.json
│   ├── figures/              # Presentation & cross-run comparison figures
│   └── runs/                 # Immutable timestamped runs (<run_id>/checkpoints, plots, audits, fortran_export)
├── fortran/                  # Active/promoted pure-Fortran 90 WRF drop-in export + ACTIVE_EXPORT.json
│   ├── module_sf_bep_bem_ml.F90
│   ├── test_parity.F90
│   └── ACTIVE_EXPORT.json
├── tests/                    # Automated pytest verification suite (46 tests)
│   ├── test_solvers.py       # Linear algebra solver tests
│   ├── test_radiation.py     # View-factor closure, reciprocity, SW/LW conservation
│   ├── test_physics.py       # Conduction, thermostat/humidistat, window stability
│   ├── test_model.py         # Parameters, 24h diurnal runs, WRF coupling & rainfall tests
│   ├── test_lcz_and_pbl.py   # WUDAPT LCZ 1-11, continuous morphology, upward_rad, grid conservation & PBL column
│   ├── test_ml_pipeline.py   # Leakage-free splits, PhysicsOutputHead invariants, rollout training & Fortran parity
│   └── test_catalog.py       # Self-describing checkpoints, dataset registration, idempotent catalog & promotion
├── examples/                 # Clean runnable driver scripts
│   ├── run_sim.py            # 24-hour diurnal physics simulation driver
│   ├── run_ml_pipeline.py    # End-to-end cataloged ML training, benchmarking & Fortran 90 export driver
│   └── simulation_results.png
├── environment.yml           # Core Mamba environment specification
├── environment-ml.yml        # Full Mamba environment including PyTorch, scikit-learn, SciPy, Pandas
├── requirements.txt          # Core pip dependency list
├── pyproject.toml            # Packaging metadata (with [dev] and [ml] optional extras)
├── LICENSE                   # MIT License
└── README.md
```

---

## Installation

### Option 1: Mamba / Conda (Recommended)
Create a local environment for core physics only (`environment.yml`) or the full physics + ML pipeline (`environment-ml.yml`):
```bash
# Core physics only:
mamba env create -p ./env -f environment.yml

# Full physics + ML emulation pipeline (PyTorch, scikit-learn, SciPy, Pandas):
mamba env create -p ./env -f environment-ml.yml
```

### Option 2: Editable Pip Install
Requires Python >= 3.9:
```bash
pip install -e ".[dev]"      # Core physics + pytest
pip install -e ".[dev,ml]"   # Core physics + ML emulation stack
```

---

## Running Simulations, Tests & the ML Pipeline

### 1. Run Automated Tests (46 Tests)
```bash
mamba run -p ./env python -m pytest tests/ -v
```

### 2. Run the 24-Hour Offline Physics Driver
```bash
mamba run -p ./env python examples/run_sim.py
```
Runs a 24-hour synthetic diurnal cycle for USGS Category 3 (Commercial / Industrial) and saves **`examples/simulation_results.png`**.

### 3. Run the End-to-End ML Emulation & Fortran Export Pipeline
```bash
# Fast end-to-end verification run:
mamba run -p ./env python examples/run_ml_pipeline.py --quick --tag quick_smoke

# Full multi-LCZ, 7-day benchmark reusing a saved dataset:
mamba run -p ./env python examples/run_ml_pipeline.py --full --dataset experiments/datasets/dataset_full.npz --tag exp01 --notes "architecture comparison"
```
Every run automatically saves an immutable snapshot under **`experiments/runs/<timestamp>_<tag>/`** (self-describing `.pt` bundles, `scaler.json`, `run_manifest.json`, `benchmark_summary.{json,md}`, plots, and run-specific Fortran export), logs all trained models to **`experiments/catalog.csv`** and **`experiments/LEADERBOARD.md`**, and promotes the winning Fortran 90 module to **`fortran/`** with **`fortran/ACTIVE_EXPORT.json`** (pass `--no-promote` to keep `fortran/` unchanged).

---

## Core Physics & ML Modules

### `UrbanParameters`
Manages urban morphology, thermal/radiative properties, and HVAC schedules from WRF v4.8.0 `URBPARM.TBL` (USGS categories 1–3, `use_lcz=False`), `URBPARM_LCZ.TBL` (WUDAPT LCZ 1–11, `use_lcz=True`), and continuous morphology descriptors via `UrbanParameters.from_continuous_morphology(base_lcz, h_mean, h_std, lp, lb, frc_urb, overrides)` implementing WRF `param()` (`module_sf_bep_bem.F:2069-2070`).

### `ThermalLayer`, `Canyon`, `Building` & `BepBem1DModel`
* **`ThermalLayer`**: 1D fully implicit Backward Euler conduction (`thomas_solver`) with graded deep-to-skin layer meshes and exact discrete energy conservation.
* **`Canyon` (BEP)**: Multi-direction canyons (`[0°, 90°]`), Clarke view factors with exact reciprocity/closure, solar shadowing, coupled direct+diffuse shortwave and window-aware longwave reflections, and road water film `dg`.
* **`Building` (BEM)**: Multi-floor 6-surface interior radiation with Karlsson–Roos glazing albedo, moist-air ventilation, internal loads, signed rate-capped thermostat/humidistat controls, and semi-implicit 6 mm window thermal updates.
* **`BepBem1DModel`**: Computes Louis (1979) road/roof fluxes (`flux_flat`), height-dependent drag (`compute_cdrag`), turbulent mixing lengths (`interp_length`), WRF PBL coupling profiles (`get_wrf_coefficients`), Noah-LSM surface radiative diagnostics (`get_surface_diagnostics()` matching WRF `upward_rad`), conservative mesoscale grid mapping (`interpol_meso_to_urban`, `compute_meso_geometry`, `map_urban_tendencies_to_meso`), and the 11-element physical state summary (`get_reduced_state()`).

### `PBLColumn1D`
1D BouLac-inspired vertical eddy-diffusion column solving WRF's modified urban diffusion equation with `vl`, `sf`, `dl_u`, and `dlg`, supporting swappable `BepBem1DModel` or ML emulator backends (`HybridBEPBEMEmulator`, `ReducedStateBEPBEMEmulator`, `InstantaneousBEPBEMEmulator`) for fast online closed-loop validation.

### Pure-Fortran 90 WRF Substitution (`fortran/module_sf_bep_bem_ml.F90`)
Standalone, zero-dependency, MPI-safe Fortran 90 module exposing `bep_bem_ml_init`, `bep_bem_ml_init_state`, and tile-batched `bep_bem_ml_step_tile` (`MATMUL` + hard `PhysicsOutputHead` constraints), designed to pair with WRF's analytical BEP drag/geometry and conservative `interpol`/`urban_meso` grid mapping.

For a high-level conceptual walkthrough of the entire physics + AI system, see **[`docs/SYSTEM_OVERVIEW.md`](docs/SYSTEM_OVERVIEW.md)**. For full ML model architecture equations, tensor schemas, hard physical constraints, conservation analysis, curriculum rollout training, and Fortran export details, see **[`bep_bem_offline/ml/README.md`](bep_bem_offline/ml/README.md)** (and ranked run benchmarks in **[`experiments/LEADERBOARD.md`](experiments/LEADERBOARD.md)** and **[`experiments/ARCHITECTURES.md`](experiments/ARCHITECTURES.md)**).

*Note: Optional WRF v4.8.0 extensions—rooftop PV panels and vegetated green roofs—remain planned future extensions.*

---

## References

* Martilli, A., Clappier, A., Rotach, M.W., 2002. An urban surface exchange parameterisation for mesoscale models. *Boundary-Layer Meteorology* 104, 261–304. https://doi.org/10.1023/A:1016099921195
* Salamanca, F., Krpo, A., Martilli, A., Clappier, A., 2010. A new building energy model coupled with an urban canopy parameterization for urban climate simulations—Part I. Formulation, verification, and sensitivity analysis of the model. *Theoretical and Applied Climatology* 99, 331–344. https://doi.org/10.1007/s00704-009-0142-9
* Karlsson, J., Roos, A., 2000. Modelling the angular behaviour of the total solar energy transmittance of windows. *Solar Energy* 69(4), 321–329.
* Louis, J.-F., 1979. A parametric model of vertical eddy fluxes in the atmosphere. *Boundary-Layer Meteorology* 17, 187–202.

---

## License
Distributed under the MIT License. See `LICENSE` for details.
