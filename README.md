# 1D Offline BEP/BEM Canopy Model in Python

A standalone, object-oriented, and optimized 1D offline implementation of the **Building Effect Parameterization (BEP)** and **Building Energy Model (BEM)** multi-layer urban canopy physics schemes from the Weather Research and Forecasting (WRF) model (version 4.8.0).

This standalone repository allows scientific research, model testing, and validation of urban canopy-building-atmosphere interactions without the computational overhead of running the full WRF 3D model.

---

## Features
* **Exact Physics Parity:** Translates the mathematical equations of WRF's [module_sf_bep.F](file:///c:/Users/lortizur/Documents/projects/BEPBEM1D/wrf_source/WRFV4.8.0/phys/module_sf_bep.F), [module_sf_bem.F](file:///c:/Users/lortizur/Documents/projects/BEPBEM1D/wrf_source/WRFV4.8.0/phys/module_sf_bem.F), and [module_sf_bep_bem.F](file:///c:/Users/lortizur/Documents/projects/BEPBEM1D/wrf_source/WRFV4.8.0/phys/module_sf_bep_bem.F) directly into clean Python code.
* **Object-Oriented Design:** Structured with modular classes (`Building`, `Canyon`, `ThermalLayer`, `UrbanParameters`) for ease of customization and extensibility.
* **Optimized Numerical Solvers:** 
  * Features a tridiagonal solver matching the direct Thomas Algorithm (`tridia`) for heat diffusion conduction.
  * Solves interior room and street canyon radiation multiple reflections using vectorized dense linear system solvers.
* **Flexible Parameter Configurations:** Automatically supports default configurations for Low Density Residential, High Density Residential, and Commercial categories, mirroring WRF's `URBPARM.TBL`. Can save and load configurations from JSON.
* **Coupling Diagnostics:** Computes and outputs the exact vertical coupling coefficients ($a_u, b_u, a_t, b_t, a_q, b_q, a_e, b_e$), volume factor ($vl$), and face area factor ($sf$) that are passed to WRF's Planetary Boundary Layer (PBL) schemes.

---

## Directory Structure
```text
BEPBEM1D/
├── .agents/               # Agent configuration and workspace rules
│   └── AGENTS.md
├── bep_bem_offline/       # Core package source code
│   ├── __init__.py
│   ├── solvers.py
│   ├── parameters.py
│   ├── thermal_layer.py
│   ├── building.py
│   ├── canyon.py
│   ├── radiation_helper.py
│   └── model.py
├── tests/                 # Unit tests
│   ├── __init__.py
│   ├── test_solvers.py
│   └── test_physics.py
├── examples/              # Usage examples and drivers
│   ├── run_sim.py         # Diurnal simulation driver script
│   └── simulation_results.png  # Generated simulation output plot
├── docs/                  # Documentation
│   ├── urban_parameterization_doc.md # General WRF BEP/BEM physics reference
│   └── images/
│       └── simulation_results.png    # Diurnal simulation output plot
├── wrf_source/            # Original WRF v4.8.0 source code
│   ├── v4.8.0.tar         # Tar archive
│   └── WRFV4.8.0/         # Extracted WRF source code folder
├── requirements.txt       # Dependencies
├── pyproject.toml         # Packaging configuration
├── LICENSE                # MIT License
└── README.md              # Project overview & quick start
```

---

## Installation

### Prerequisites
* Python 3.8 or higher
* `numpy` (>=1.20.0)
* `matplotlib` (>=3.4.0)
* `pytest` (>=6.0.0, for running tests)

### Quick Start
Clone the repository and install it in editable mode:
```bash
pip install -e .
```
Or install the dependencies directly:
```bash
pip install -r requirements.txt
```

---

## Running the Simulation

The repository includes a simulation driver `examples/run_sim.py` that prescribes a synthetic 24-hour diurnal cycle of meteorological conditions (air temperature, wind speed, solar and longwave radiation) and zenith angles to run the BEP/BEM column model.

To run the simulation:
```bash
python examples/run_sim.py
```

### Outputs
* **`examples/simulation_results.png`:** A three-panel plotting sheet showing:
  1. Outdoor temperature, road and roof surface temperatures, and indoor air temperatures across floors.
  2. HVAC sensible air conditioning load and electricity consumption.
  3. Vertical coupling explicit heat source coefficient ($b_t$) sent to the WRF PBL scheme.

---

## Core Classes Documentation

### `UrbanParameters`
Manages parameters from `URBPARM.TBL` (building heights, albedos, conductivities, specific heats, A/C comfort ranges). Supports loading/exporting configurations via JSON.

### `ThermalLayer`
Solves:
$$C_s \frac{\partial T}{\partial t} = \frac{\partial}{\partial z} \left( k \frac{\partial T}{\partial z} \right)$$
Using a fully implicit Crank-Nicolson/implicit scheme solved by the **Thomas Algorithm** (`thomas_solver`). Supports flux boundary conditions for walls/roofs and fixed deep-ground temperatures.

### `Building` (BEM)
Simulates building rooms (floors), internal sensible/latent loads from occupants/equipment, ventilation air exchanges, window temperatures, and HVAC thermostats/humidistats. Caps heating/cooling rate change by default to `temp_rat = 0.001 K/s`.

### `Canyon` (BEP)
Computes street view factors, projected shadow masks for left/right walls and street road based on solar geometry, and solves multi-reflection shortwave/longwave equations using dense solvers.

### `BepBem1DModel`
Main orchestrator. Combines canyon and statistical building bins (weighting building bins based on statistical percentages in building height histograms). Calculates the final boundary layer coupling arrays:
* `a_t_bep`, `b_t_bep`: Implicit/explicit thermal sources.
* `a_q_bep`, `b_q_bep`: Implicit/explicit moisture sources.
* `a_u_bep`, `b_u_bep`: Implicit/explicit momentum sinks.
* `vl_bep`, `sf_bep`: Grid cell volume and open face area fractions.

---

## License
Distributed under the MIT License. See `LICENSE` for details.
