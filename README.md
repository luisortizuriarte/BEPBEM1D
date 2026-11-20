# 1D Offline BEP/BEM Canopy Model in Python

A standalone, object-oriented 1D offline Python implementation of the **Building Effect Parameterization (BEP)** (Martilli et al., 2002) and **Building Energy Model (BEM)** (Salamanca et al., 2010) multi-layer urban canopy physics schemes from the Weather Research and Forecasting (WRF) model (v4.8.0).

This repository supports scientific research, sensitivity experiments, and validation of urban canopy–building–atmosphere exchanges without the overhead of running the full 3D WRF model.

---

## Directory Structure

```text
BEPBEM1D/
├── bep_bem_offline/          # Core package source code
│   ├── __init__.py           # Public API exports
│   ├── solvers.py            # Thomas tridiagonal & Gauss-Jordan solvers
│   ├── parameters.py         # WRF URBPARM.TBL parameter database (USGS categories 1-3)
│   ├── thermal_layer.py      # 1D implicit Backward Euler multi-layer conduction solver
│   ├── radiation_helper.py   # View factors, Karlsson-Roos window albedo, room radiosity
│   ├── canyon.py             # Multi-direction BEP street canyon radiation & road conduction
│   ├── building.py           # Multi-floor BEM envelope, indoor loads, ventilation & HVAC
│   └── model.py              # BepBem1DModel orchestrator, Louis (1979) fluxes & PBL coupling
├── tests/                    # Automated pytest verification suite
│   ├── test_solvers.py       # Linear algebra solver tests
│   ├── test_radiation.py     # View-factor closure, reciprocity, SW/LW conservation
│   ├── test_physics.py       # Conduction, thermostat/humidistat, window stability
│   └── test_model.py         # Parameters, 24h diurnal runs, WRF coupling & rainfall tests
├── examples/                 # Usage examples and drivers
│   ├── run_sim.py            # 24-hour diurnal simulation driver script
│   └── simulation_results.png
├── environment.yml           # Conda/Mamba environment specification
├── requirements.txt          # Pip dependency list
├── pyproject.toml            # Packaging metadata
├── LICENSE                   # MIT License
└── README.md
```

---

## Installation

### Option 1: Mamba / Conda (Recommended)
Create a local environment from `environment.yml`:
```bash
mamba env create -p ./env -f environment.yml
mamba activate ./env
```

### Option 2: Editable Pip Install
Requires Python >= 3.8, `numpy >= 1.20.0`, `matplotlib >= 3.4.0`, and `pytest >= 6.0.0` (for tests):
```bash
pip install -e ".[dev]"
```

---

## Running Simulations & Tests

### Run Automated Tests
```bash
mamba run -p ./env python -m pytest tests/ -v
```

### Run the 24-Hour Diurnal Simulation Driver
```bash
mamba run -p ./env python examples/run_sim.py
```

This runs a 24-hour synthetic diurnal cycle for Category 3 (Commercial / Industrial) and saves **`examples/simulation_results.png`** with three panels:
1. Outdoor air, sunlit canyon road, roof surface, and multi-floor indoor air temperatures (Floors 1, 3, and 6).
2. HVAC sensible heat rejection and electricity consumption per unit total conditioned floor area ($\text{W/m}^2$).
3. Bottom-layer net urban sensible heating tendency (`b_t`, K/s) and AC waste-heat contribution (`b_ac`, K/s).

---

## Core Classes

### `UrbanParameters`
Manages urban morphology, thermal/radiative properties, and HVAC schedules from WRF `URBPARM.TBL` for USGS categories 1 (Low-Density Residential), 2 (High-Density Residential), and 3 (Commercial / Industrial), with validation and JSON import/export (`to_json` / `from_json`).

### `ThermalLayer`
Solves 1D multi-layer heat diffusion:
$$C_s \frac{\partial T}{\partial t} = \frac{\partial}{\partial z} \left( k \frac{\partial T}{\partial z} \right)$$
using a fully implicit **Backward Euler** finite-volume discretization solved via the **Thomas Algorithm** (`thomas_solver`). Supports Neumann/Robin surface flux boundaries, Dirichlet deep-soil temperatures (`TGLEND`), and exact discrete energy conservation across heterogeneous layers.

### `Canyon` (BEP)
Models multi-direction street canyons (`[0°, 90°]` by default), computes Clarke rectangular view factors (with exact reciprocity and closure), projects direct solar shadows across building height histograms, solves coupled direct + diffuse shortwave and window-aware longwave multi-reflection systems, and steps multi-layer asphalt road conduction (20 cm deep → 2.5 mm surface skin) with rainfall water-film evaporation.

### `Building` (BEM)
Simulates multi-floor building energy balances, 6-surface interior shortwave/longwave radiosity with Karlsson–Roos glazing albedo ($\alpha_{\text{win}} \approx 0.1426$), moist-air natural ventilation, occupant/equipment heat loads, signed rate-capped thermostat/humidistat controls (`temp_rat = 0.001 K/s`, `hum_rat = 1e-6 kg/(kg·s)`), semi-implicit 6 mm window thermal updates, and graded multi-layer wall, roof, intermediate floor, and ground conduction.

### `BepBem1DModel`
Orchestrates multi-direction canyons and statistical building height bins, computes Louis (1979) stability-dependent horizontal road/roof fluxes (`flux_flat`), height-dependent drag (`cdrag`), rainfall reservoirs (`dg`, `dgr`), and WRF PBL coupling profiles via `get_wrf_coefficients()`:
* `a_t`, `b_t`, `b_ac`: Thermal coupling tendencies and AC waste-heat contribution ($\text{s}^{-1}$, $\text{K/s}$).
* `a_q`, `b_q`: Moisture coupling tendencies ($\text{s}^{-1}$, $\text{kg}\cdot\text{kg}^{-1}\cdot\text{s}^{-1}$).
* `a_u`, `b_u`, `a_v`, `b_v`: Directional aerodynamic drag tendencies ($\text{s}^{-1}$, $\text{m/s}^2$).
* `a_e`, `b_e`: Wake and buoyancy TKE tendencies ($\text{s}^{-1}$, $\text{m}^2/\text{s}^3$).
* `vl`, `sf`: Cell air volume fraction (length $N$) and vertical cell-interface open face fraction (length $N+1$).
* `dl_u`, `dlg`: Building and horizontal-surface turbulent mixing length scales ($\text{m}$).

*Note: Optional WRF v4.8.0 extensions—WUDAPT LCZ tables (`URBPARM_LCZ.TBL`), rooftop PV panels, and vegetated green roofs—are not yet implemented and remain planned future extensions.*

---

## References

* Martilli, A., Clappier, A., Rotach, M.W., 2002. An urban surface exchange parameterisation for mesoscale models. *Boundary-Layer Meteorology* 104, 261–304. https://doi.org/10.1023/A:1016099921195
* Salamanca, F., Krpo, A., Martilli, A., Clappier, A., 2010. A new building energy model coupled with an urban canopy parameterization for urban climate simulations—Part I. Formulation, verification, and sensitivity analysis of the model. *Theoretical and Applied Climatology* 99, 331–344. https://doi.org/10.1007/s00704-009-0142-9
* Karlsson, J., Roos, A., 2000. Modelling the angular behaviour of the total solar energy transmittance of windows. *Solar Energy* 69(4), 321–329.
* Louis, J.-F., 1979. A parametric model of vertical eddy fluxes in the atmosphere. *Boundary-Layer Meteorology* 17, 187–202.

---

## License
Distributed under the MIT License. See `LICENSE` for details.
