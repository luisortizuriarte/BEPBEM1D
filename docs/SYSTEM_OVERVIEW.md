# BEPBEM1D: High-Level System Overview

> **Audience & Scope:** This document provides a conceptual, end-to-end guide to the entire **BEPBEM1D** system—from how the standalone urban physics model was built out of WRF v4.8.0 to how the physics-hybrid AI emulator is trained, audited for physical faithfulness, and exported back to WRF as Pure Fortran 90. It focuses on *how the pieces fit together and why design choices were made*, intentionally avoiding heavy mathematical derivations. For detailed equations and tensor contracts, see the [Reading Map](#reading-map) at the end.

---

## 1. The Big Picture: Why This System Exists

Modern weather and climate models like the **Weather Research and Forecasting (WRF)** model simulate cities using multi-layer urban canopy schemes—specifically the **Building Effect Parameterization (BEP)** coupled with the **Building Energy Model (BEM)**. Together, **BEP-BEM** capture how streets trap sunlight, how buildings slow the wind and generate turbulence, how heat conducts through roofs and walls, and how air conditioners pump waste heat back into the street canyon.

That realism comes with two practical challenges:
1. **Research friction inside WRF:** WRF's urban physics live inside tightly coupled Fortran subroutines (`module_sf_bep.F`, `module_sf_bem.F`, `module_sf_bep_bem.F`), making rapid physics experimentation, energy-budget auditing, and machine-learning data generation slow and cumbersome.
2. **Computational cost at scale:** Solving multi-reflection street-canyon radiation, 10-layer wall/roof/road heat conduction, and multi-floor building interiors at every urban grid cell and every time step is expensive for high-resolution or multi-decadal climate simulations.

**BEPBEM1D** solves both problems in two connected stages:
- **Part I — Offline Physics Core (`bep_bem_offline/`):** A clean, modular, standalone 1D Python replica of WRF v4.8.0 BEP-BEM, paired with a lightweight 1D atmospheric boundary-layer testbed (`PBLColumn1D`) for fast closed-loop experiments.
- **Part II — Physics-Hybrid AI Emulation & WRF Export (`bep_bem_offline/ml/`, `fortran/`):** A structured machine-learning pipeline that trains a fast, **First-Law energy-conserving** hybrid emulator on diverse synthetic urban climates, audits its physical reasoning, catalogs every experiment, and compiles the winning model into a zero-dependency **Pure-Fortran 90** module ready for WRF.

```mermaid
flowchart LR
    P["Part I: Offline Physics Core\n(bep_bem_offline/)\nWRF v4.8.0 BEP-BEM + 1D PBL"]
    D["Synthetic Climate Generator\n(data_gen.py)\n200 Episodes x 7 Regimes\nLCZ 1-10 + Continuous Cities"]
    M["Physics-Hybrid AI Model\n(ConservingPhysicsHybridModel v3)\nTiny MLP + Built-in Physics Solver"]
    A["Validation & Faithfulness Audit\nOpen-Loop + Closed-Loop PBL\nConservation + Counterfactuals + OOD"]
    F["WRF Fortran 90 Export\n(fortran/module_sf_bep_bem_ml.F90)\nZero-Dependency + Parity Verified"]

    P --> D --> M --> A --> F
    A -. "Tracked in experiments/\n(Catalog, Leaderboard, Log)" .-> M
```

---

## 2. Part I: The Physics-Based Modules

### 2.1 How a 3D City Is Represented in 1D

Rather than modeling every individual building in a city, BEP-BEM represents an urban grid cell statistically as a collection of infinitely long street canyons arranged along multiple compass orientations (typically North–South and East–West), lined by buildings whose heights follow a statistical histogram.

Within that idealized column, the model tracks three tightly coupled physical domains:
- **Outdoor surfaces (BEP):** Roads at street level, vertical sunlit/shaded walls at multiple heights, and flat roofs at each building-height level.
- **Indoor building envelopes (BEM):** Multi-floor rooms with windows, walls, internal heat/moisture loads from occupants and appliances, fresh-air ventilation, and active heating/cooling (HVAC) systems.
- **Urban canopy air:** The vertical stack of air layers weaving between buildings from street level up past the tallest rooftops, exchanging heat, moisture, momentum, and turbulence with the overlying atmosphere.

### 2.2 Modular Python Architecture (`bep_bem_offline/`)

Instead of reproducing WRF's monolithic Fortran routines line-for-line in a single file, the physics core is decomposed into clean, independently testable building blocks:

```mermaid
flowchart TD
    Params["parameters.py\nUrbanParameters\nUSGS 1-3, WUDAPT LCZ 1-11,\nContinuous Morphology"]
    Solvers["solvers.py\nTridiagonal & Linear\nSystem Solvers"]
    Rad["radiation_helper.py\nSky/Wall/Road View Factors,\nWindow Glazing & Room Radiosity"]
    Therm["thermal_layer.py\n10-Layer Solid Heat Conduction\n(Roofs, Walls, Roads)"]

    Canyon["canyon.py (BEP)\nStreet Shading, Multi-Reflection\nSW/LW Radiation, Road Rain Film"]
    Bldg["building.py (BEM)\nMulti-Floor Indoor Air, Windows,\nLoads, Ventilation & HVAC"]

    Model["model.py (BepBem1DModel)\nTurbulent Fluxes, Wind Drag, Mixing Lengths,\nSurface Diagnostics & WRF Grid Mapping"]
    PBL["pbl_column.py (PBLColumn1D)\n28-Layer Coupled Atmospheric Column\n(0-2000 m Closed-Loop Testbed)"]

    Params --> Canyon
    Params --> Bldg
    Params --> Model
    Solvers --> Therm
    Solvers --> Rad
    Rad --> Canyon
    Rad --> Bldg
    Therm --> Canyon
    Therm --> Bldg
    Canyon --> Model
    Bldg --> Model
    Model <-->|"2-Way Heat, Moisture,\nDrag & Turbulence"| PBL
```

| Module | Conceptual Role |
| :--- | :--- |
| `solvers.py` | Provides fast linear algebra helpers (tridiagonal and dense linear solvers) shared by heat conduction and multi-reflection radiation. |
| `parameters.py` | Stores urban geometry, material properties (albedo, emissivity, heat capacity, conductivity), and HVAC schedules. Supports classic **USGS classes 1–3**, **WUDAPT Local Climate Zones (LCZ 1–11)**, and **continuous urban morphology** (arbitrary building height distributions, building/plan area fractions, and urban cover). |
| `thermal_layer.py` | Models heat diffusing into and out of solid urban materials (concrete walls, asphalt roads, insulated roofs) using a graded 10-layer mesh—thin near the outer skin to capture rapid solar heating, thicker deeper inside to hold multi-day thermal memory. |
| `radiation_helper.py` | Computes geometric view factors (how much of the sky, street, or opposite wall each surface "sees"), angle-dependent window sunlight transmission/reflection, and indoor 6-surface radiation exchange. |
| `canyon.py` | Implements **BEP** street-canyon physics: solar shadowing by neighboring buildings, multiple bounces of shortwave (solar) and longwave (thermal) radiation inside the canyon, road heat conduction, and thin rainwater films on wet roads. |
| `building.py` | Implements **BEM** building-interior physics: multi-floor room temperature and humidity, window skin temperature, occupant/equipment heat loads, natural ventilation, and thermostat/humidistat-driven air conditioning and heating (including compressor waste heat rejected outdoors). |
| `model.py` | The top-level **`BepBem1DModel`** orchestrator. Combines `Canyon` and `Building`, computes aerodynamic heat/moisture transfer from horizontal roofs and roads, calculates height-dependent building wind drag and wake turbulence, computes upward surface radiation diagnostics for Noah-LSM, and conservatively maps quantities between the urban grid and WRF's atmospheric grid. |
| `pbl_column.py` | A standalone 28-layer (0–2000 m) 1D Planetary Boundary Layer column (**`PBLColumn1D`**) inspired by WRF's BouLac scheme. Lets us run multi-day **two-way coupled** simulations where the city warms the air above it and that warmed air feeds right back into the city—supporting either the physics model or any ML emulator as a drop-in backend. |

> *Note on WRF v4.8.0 scope:* The core BEP-BEM physics (canyon shading/radiosity, 10-layer conduction, road water film, multi-floor BEM, HVAC, WUDAPT LCZ, continuous morphology, and WRF coupling arrays) are implemented and verified by automated unit tests (`tests/`). Two optional WRF v4.8.0 extensions—rooftop photovoltaic (PV) panels and vegetated green roofs—remain planned future additions.

### 2.3 Lesson Zero: Auditing the Physics Before Training AI ("Phase-0 Remediation")

Before building a strictly energy-conserving AI emulator, we audited the physics model's own energy balance across all weather regimes. That audit uncovered a subtle **time-level accounting mismatch** inside the original solver: when rain fell on warm roads during windy storms, or when building air conditioning switched on, certain heat-exchange terms were logged using pre-step temperatures while surface updates used post-step temperatures.

Fixing that time-level consistency inside `model.py` (`Phase-0 Remediation`) had a dramatic effect on the ground-truth physics reference itself:
- All-step canopy energy-balance RMSE dropped **32×** (from `168.3 W/m²` down to `5.19 W/m²`, and just `0.60 W/m²` outside cooling transients).
- Peak single-step energy-balance error during windy storms dropped **144×** (from `4,731.6 W/m²` down to `32.81 W/m²`).

This established a core principle of the project: **an AI emulator can never be cleaner than the physics dataset it learns from.** Every modern dataset (`dataset_large_consistent.npz`) and model (`v2`, `v3`) is built on top of this verified, consistent physics core.

### 2.4 How BEP-BEM Connects to WRF

In a full 3D WRF simulation, BEP-BEM does not run in isolation—it sits at the intersection of four atmospheric subsystems:
1. **Atmospheric Forcing In:** WRF passes downward sunlight (direct + diffuse), downward thermal radiation, rainfall, solar geometry, and vertical profiles of wind, temperature, humidity, pressure, and air density.
2. **PBL Turbulence Coupling Out:** Instead of only heating the ground, BEP-BEM hands the Planetary Boundary Layer scheme vertical profiles of heat sources, moisture sources, wind drag, and wake turbulence distributed across all canyon air levels from street level up to the tallest roof.
3. **Radiation & Land-Surface (Noah-LSM) Coupling Out:** BEP-BEM reports effective urban skin temperature, upward thermal radiation, effective urban albedo, and net surface heat fluxes, which Noah-LSM blends with rural/vegetated fractions according to the grid cell's urban fraction (`FRC_URB`).
4. **Persistent State:** Between time steps, the urban scheme remembers its internal temperatures (walls, roofs, roads, indoor rooms, windows) and road moisture.

### 2.5 How the Coupled Atmospheric Testbed Works (`PBLColumn1D`)

Spinning up a full 3D WRF simulation every time we want to test a physics change or check whether an AI emulator drifts over a 7-day heatwave is far too slow. To solve this, we built **`PBLColumn1D`** (`bep_bem_offline/pbl_column.py`)—a self-contained, BouLac-inspired 1D atmospheric column that mirrors how WRF's Planetary Boundary Layer scheme couples to BEP-BEM and runs a 7-day simulation in seconds.

#### Vertical Grid & Atmospheric State
- **28-Layer Stretched Column (`0` to `2,000 m`):** The lowest **15 layers use fine 5-meter spacing (`0–75 m`)** so every WUDAPT LCZ building height (up to 60 m plus overhead roofs) is resolved cleanly. Above 75 m, **13 smoothly stretched layers** (growing from 15 m to 325 m thick) span the daytime mixed layer and lower free troposphere.
- **Five Prognostic Profiles:** At every layer, the column tracks **potential temperature**, **specific humidity**, **horizontal winds (`u`, `v`)**, and **Turbulent Kinetic Energy (TKE)** over a hydrostatic base pressure/density profile with a mildly stable atmosphere above 500 m.
- **Urban-Aware Air Volume:** Unlike a flat ground surface, buildings physically occupy part of the lower atmosphere. At initialization, `PBLColumn1D` computes WRF's static canopy geometry (`compute_meso_geometry`): the open-air volume fraction (`vl`), the vertical air-exchange fraction between layers (`sf`), and building-constrained turbulent length scales (`dl_u`, `dlg`).

#### The 4-Stage Coupling Loop (Per Time Step)

```mermaid
flowchart TD
    S1["1. Meso-to-Urban Mapping\nInterpolate 28-layer atmosphere\nonto the 5 m urban canopy grid"]
    S2["2. Pluggable Urban Step\nRun BepBem1DModel OR any ML emulator\nusing the exact same interface"]
    S3["3. Conservative Urban-to-Meso Mapping\nTransfer heat, moisture, wind drag & wake TKE\nback to the 28-layer grid scaled by FRC_URB"]
    S4["4. BouLac-Style Mixing & Implicit Diffusion\nUpdate eddy diffusivity & TKE, then solve\nvertical diffusion + upper-air nudging implicitly"]

    S1 --> S2 --> S3 --> S4
    S4 -. "Next 5-minute step\n(updated air temp, humidity, wind)" .-> S1
```

1. **Interpolate Atmosphere to Urban Grid:** Maps the column's current temperature, humidity, wind, pressure, and air density onto the 5 m urban grid (`interpol_meso_to_urban`).
2. **Run a Swappable Urban Backend:** Calls `.step()` on whatever urban model is plugged in—either the full physics `BepBem1DModel` or any ML emulator wrapper—without the atmosphere needing to know which one it is talking to.
3. **Map Urban Tendencies Back Conservatively:** Pulls the multi-level heat, moisture, momentum-drag, and building-wake turbulence tendencies (`get_wrf_coefficients`), maps them conservatively back onto the stretched mesoscale grid (`map_urban_tendencies_to_meso`), and scales them by the grid cell's urban cover (`FRC_URB`).
4. **Update Turbulence & Diffuse Vertically (Implicitly):**
   - **Regime-Aware Mixing:** Calculates vertical eddy diffusivity for momentum and heat from TKE and local atmospheric stability. At night (stable air), mixing is tightly constrained by stability and building length scales; on sunny afternoons (unstable air), the column diagnoses the convective boundary-layer depth and smoothly ramps up to plume-scale mixing so street-canyon heat vents naturally aloft.
   - **TKE Budget:** Combines wind-shear production, buoyancy production/suppression, building wake turbulence from the urban model, and turbulent dissipation.
   - **Unconditionally Stable Solver:** Solves vertical diffusion for temperature, humidity, winds, and TKE using an implicit Backward Euler tridiagonal solver (`thomas_solver`), treating damping/drag terms implicitly so 5-minute steps remain rock-solid without numerical blowups.
   - **Upper-Air Synoptic Nudging (Hands-Off Near the City):** Because a 1D column has no horizontal winds bringing in fresh air masses, the upper atmosphere gently relaxes toward large-scale synoptic weather targets (on a 3-hour timescale). Crucially, this nudging weight is **strictly zero below 150 m** and ramps smoothly to full strength only above **500 m**—leaving the entire urban canopy and lower boundary layer completely free to respond authentically to the city below.

`PBLColumn1D` plays two essential roles across the project: generating the **35% coupled-PBL training episodes** in `data_gen.py` so the AI experiences realistic city–atmosphere feedback during training, and powering all **7-day closed-loop online stability benchmarks** and multi-climate faithfulness stress tests.

---

## 3. Part II: The AI-Based Emulation System

### 3.1 Framing the Problem: The Canonical WRF Contract (`schema.py`)

WRF simulations can use different vertical atmospheric grids, and different cities have different building heights. To let a single neural emulator work across *any* city and *any* WRF setup, `schema.py` defines a **fixed, canonical 15-level urban grid** (5-meter spacing from 0 to 75 m, schema `v1_nz15_s61_d86_o52_st11`).

At every 5-minute time step, the emulator works with four standardized bundles of numbers:
- **Static Urban Features (61 values):** City geometry (building height histogram, street/building widths, urban fraction), material properties (albedos, emissivities, thermal inertia, wall/roof/road layers), glazing fraction, and HVAC setpoints/COP.
- **Dynamic Weather Forcing (86 values):** Incoming direct/diffuse sunlight, downward longwave radiation, rain rate, solar angles, time-of-day encodings, and the 15-level profiles of wind, air temperature, humidity, and air density.
- **Persistent Reduced Physical State (11 values):** Rather than tracking hundreds of individual 10-layer wall/roof/road/floor nodes, the emulator summarizes the city's thermal and moisture memory into **11 physical state variables**:
  - Skin and deep-core temperatures for **roofs**, **walls**, and **roads** (6 temperatures)
  - **Indoor air temperature**, **indoor humidity**, and **window temperature** (3 building states)
  - **Road rainwater film depth** and **building-height-averaged reference state** (remaining lumped state)
- **WRF Coupling Outputs (52 values):** Everything WRF needs from the urban scheme—15-level sensible heat profiles, 15-level moisture profiles, 15-level AC waste-heat profiles, plus surface diagnostics (effective urban skin temperature, upward thermal radiation, effective albedo, total canopy sensible/latent/ground heat fluxes, and AC electric power consumption).

Crucially, **momentum drag and turbulent mixing lengths are NOT learned by the AI**. In WRF, BEP's aerodynamic drag and mixing lengths are simple, exact, closed-form formulas that run in microseconds—so we keep them 100% analytical and focus the AI strictly on the expensive radiation, heat conduction, and building-energy physics.

### 3.2 Building a Diverse, Realistic Training Dataset (`data_gen.py`)

To ensure the emulator generalizes beyond a single city or season, the active benchmark dataset (`dataset_large_consistent.npz`, 114 MB) consists of **200 independent 5-day episodes** (split cleanly by episode into 140 training, 30 validation, and 30 held-out test episodes—preventing any temporal leakage):

- **7 Weather Regimes:** Clear summer, extreme heatwaves, winter cold snaps, heavy rainy storms, humid monsoons, dry arid conditions, and windy frontal passages.
- **Urban Diversity:** Covers all 10 standard WUDAPT urban Local Climate Zones (`LCZ 1–10`) plus **190 continuous-morphology cities** sampled via Latin Hypercube Sampling across realistic combinations of building heights, densities, roof/wall materials, and thermostat schedules.
- **Coupled-PBL Exposure (35% of episodes):** Roughly one-third of all training episodes are generated *inside* the two-way coupled `PBLColumn1D` atmosphere rather than under fixed prescribed weather. This exposes the AI to the subtle shifts in near-surface temperature and humidity caused by the city itself, preventing distribution shift during online atmospheric coupling.

### 3.3 The Architectural Evolution: Why Pure Black-Box AI Was Not Enough

We did not jump straight to the final architecture. Instead, we built and benchmarked a progression of increasingly physics-aware models, each solving a concrete failure mode discovered in the previous generation:

```mermaid
flowchart TD
    G0["Gen 0: Non-Sequential Baselines\nClimatology · InstantaneousMLP · LaggedHGB\nNo internal memory; misses thermal lag & multi-day storage"]
    G1["Gen 1: Stateful Black-Box Neural Nets\nHybridPhysicsGRU · ReducedStateMLP\nLearns thermal lag, but outputs raw fluxes directly\nViolates energy conservation & hits ~200+ W/m2 flux error ceiling"]
    G2["Gen 2: Soft Physics-Hybrid\nPhysicsHybridModel (v1)\nAdds explicit 11-state thermal evolution & analytical fluxes\nCuts flux error, but allows unconstrained residuals to leak energy"]
    G3["Gen 3: First-Law Conserving Hybrid\nConservingPhysicsHybridModel v1 -> v2\nEmbeds differentiable Robin Predictor-Corrector physics solver\nExact energy & COP closure (~1e-5 W/m2), cuts H_can RMSE to 32 W/m2"]
    G4["Gen 4: Active Production Model\nConservingPhysicsHybridModel v3\nAdds analytical BEM thermostat/humidistat HVAC\n+ recentered 4 cm wall skin & tight RC bounds\nH_can 26.5 W/m2 · PBL theta0 0.170 K · OOD +5 K 0.107 K"]

    G0 --> G1 --> G2 --> G3 --> G4
```

Key takeaways from that evolution:
1. **Why stateless models failed:** Cities act like giant thermal batteries. Concrete walls absorb sunlight at noon and release heat at midnight. Without persistent internal state, a model cannot tell whether a 25 °C evening is cooling down after a 40 °C heatwave or warming up after a cool morning.
2. **Why stateful black-box models (`GRU`, `ReducedStateMLP`) hit a wall:** Even with memory, asking a neural network to directly predict dozens of heat fluxes and temperatures independently lets it "cheat"—for instance, predicting realistic-looking air temperatures while inventing or destroying hundreds of watts per square meter of energy, or letting AC turn on during mild rainy weather.
3. **The breakthrough (`ConservingPhysicsHybridModel`):** Instead of asking a neural network to *replace* the laws of thermodynamics, we put a lightweight, differentiable **physical energy-and-moisture solver directly inside the model** and ask the neural network to estimate only the hard-to-compute *sub-grid parameters* (like canyon radiation absorption splits and lumped thermal inertia).

### 3.4 Inside the Winning Model (`conserving_physics_hybrid_v3`): What the AI Does vs. What Physics Does

The active model (`conserving_physics_hybrid_v3`, ~68,400 parameters) splits every 5-minute time step cleanly between a small **neural network** and a deterministic **Robin Predictor-Corrector physics solver**:

```mermaid
flowchart LR
    In["Inputs at Step t\n61 Static City Props\n86 Weather Forcing\n11 Physical States"]

    subgraph NN ["Lightweight Residual MLP (~68k params)"]
        direction TB
        N1["1. Radiation Splits\nEffective SW & LW absorbed\nby Roof, Wall, Road & Window"]
        N2["2. Bounded Lumped RC Multipliers\nSkin-to-core conductance &\nthermal capacitance (4 cm wall baseline)"]
        N3["3. Zero-Sum Vertical Redistribution\nSmall height-profile nudges\n(strictly zero net energy added)"]
        N4["4. Window Skin Estimate\n6 mm glass temperature"]
    end

    subgraph Phys ["Deterministic Physics Engine (Zero Free Energy Leaks)"]
        direction TB
        P1["Analytical Aerodynamics\nLouis-style surface exchange\n& BEP wind drag / turbulence"]
        P2["Implicit Robin Predictor-Corrector\nAdvances Roof, Wall, Road skins/cores\n& Road Rain Film evaporation"]
        P3["Analytical BEM HVAC Controller\nRate-capped Thermostat & Humidistat\nDeadband shutoff + exact COP waste heat"]
        P4["Exact Accounting & Diagnostics\nGuaranteed First-Law Energy Balance\nStefan-Boltzmann T_s & Albedo"]
    end

    Out["Outputs at Step t+1\n52 WRF Coupling Outputs\n11 Updated Physical States"]

    In --> NN
    In --> Phys
    NN -->|"Physically Bounded\nEffective Parameters"| Phys
    Phys --> Out
```

**In plain English, the neural network does NOT directly output heat fluxes, temperatures, or air-conditioning power.** Instead:
- **The Neural Network estimates four compact, physically bounded quantities:**
  1. *Effective Radiation Splits:* Because solving full 3D street-canyon multi-reflection shading and radiosity is slow, the neural network estimates how much net incoming solar and thermal radiation is effectively absorbed by roofs, walls, roads, and windows—while respecting total incoming radiation conservation.
  2. *Lumped Material Inertia & Conductance:* Replacing a 10-layer wall/roof/road mesh with a 2-layer (skin + deep core) representation requires effective heat capacities and conductances. Rather than letting the network pick arbitrary numbers, its predictions are tightly bounded multipliers centered around physical baselines (for example, a **4.0 cm wall skin baseline** derived from real thermal penetration depth, which prevents parameters from slamming against artificial bounds).
  3. *Zero-Sum Vertical Nudges:* Small adjustments to how sensible heat is distributed vertically across the 15 canyon air levels, mathematically constrained to sum to zero so they can redistribute heat between floors without ever creating or destroying energy.
  4. *Window Temperature:* The thin 6 mm glass skin temperature, which reacts almost instantaneously to sunlight and indoor/outdoor air.
- **The Deterministic Physics Engine computes everything WRF actually receives:**
  1. *Implicit Surface & Moisture Update (Robin Predictor-Corrector):* Given the absorbed radiation and lumped thermal properties, a built-in implicit solver steps roof, wall, and road temperatures forward stably—even during extreme rain or wind—and evaporates rainwater from wet roads without ever allowing negative water depths.
  2. *Analytical BEM HVAC Controller (Option 1 Upgrade in `v3`):* Indoor air temperature and humidity evolve from wall/window conduction, ventilation, and occupant loads. A hard-coded, rate-capped thermostat and humidistat decides when cooling, heating, or dehumidification activates—guaranteeing exact zero AC leakage inside the comfort deadband, exact heating behavior in winter, and exact compressor waste heat (`extracted heat + electrical work / COP`) placed at the building levels where AC units actually sit.
  3. *Guaranteed Conservation & Diagnostics:* Total sensible heat, latent heat, ground storage, and upward thermal radiation are assembled directly from the solved physical budget, guaranteeing First-Law energy balance to floating-point precision (`~1.64e-5 W/m²`), `0.0%` COP violations, and exact Stefan–Boltzmann surface-temperature consistency.

### 3.5 Training for Stability: Curriculum Multi-Step Rollout (`train.py`)

A classic trap in scientific machine learning is training a model to predict only **one time step ahead** (5 minutes). A model that looks great at 5 minutes often blows up or drifts wildly when chained together for 2,016 consecutive steps (7 days), because tiny errors feed back into its own state.

To prevent this, `train.py` uses **curriculum autoregressive rollout training**:
- Training starts with short rollouts (e.g., 1–4 steps) so the model learns basic instantaneous balances.
- As epochs progress, the rollout window steadily lengthens (up to multi-hour windows), forcing the emulator to live with its own predicted wall/roof/road/indoor temperatures and learn self-correcting dynamics.
- Loss terms balance normalized WRF output accuracy, state-tendency accuracy, and explicit conservation/physical regularization.

### 3.6 Open-Loop vs. Closed-Loop Evaluation (`evaluate.py`)

Evaluating an urban emulator requires two complementary tests that answer fundamentally different questions:

```mermaid
flowchart LR
    subgraph OL ["Open-Loop Evaluation (Fixed Weather)"]
        direction LR
        W1["Prescribed Weather\n(Held-out Test Episodes)"] --> U1["Urban Model\n(Truth or AI)"] --> F1["Compare Predicted Fluxes\nH_can, LE, G, T_s, C_AC"]
    end

    subgraph CL ["Closed-Loop Evaluation (Coupled 1D PBL)"]
        direction LR
        U2["Urban Model\n(Truth or AI)"] -->|"Heat, Moisture,\nDrag, TKE"| A2["PBLColumn1D\n(28-Layer Atmosphere)"]
        A2 -->|"Updated Air Temp,\nWind, Humidity"| U2
    end
```

- **Open-Loop (Offline):** Both the true physics model and the AI emulator receive the exact same fixed weather sequence over 30 unseen 5-day episodes. The emulator updates its own internal city temperatures, but its heat fluxes do *not* change the outdoor weather. This isolates pure urban-surface accuracy across every flux and season.
- **Closed-Loop (Online Coupled PBL):** The AI emulator is plugged directly into **`PBLColumn1D`** for 7-day simulations with **two-way feedback**—the emulator heats the atmosphere, the atmosphere shifts its temperature, humidity, and turbulence, and those changed conditions feed right back into the emulator on the next step. This tests whether the emulator stays stable, unbiased, and free of runaway feedback loops when coupled to a live weather model.

### 3.7 Testing Whether the AI Actually Understands Physics (`faithfulness.py`)

Good average error scores can hide brittle shortcuts. To verify that the emulator behaves like a genuine physical model rather than a curve-fitter, every major candidate undergoes a **4-Part Physical Faithfulness Audit**:

1. **Internal Parameter Sanity:** Inspects what the neural network's internal parameters are actually doing—checking that lumped thermal capacities aren't pegging against their min/max clamps and that vertical residual nudges stay small rather than overpowering the physics solver.
2. **Causal Counterfactual Interventions ("What-If" Tests):** Perturbs one physical lever at a time and compares the AI's response against the true physics model:
   - *Turn AC completely off:* Does the canyon cool down by the right amount without waste heat?
   - *Raise thermostat setpoint by `+2 K`:* Does indoor air track `+2.0 K` accurately and cut AC electricity?
   - *Install cool (high-albedo) roofs:* Do surface and near-surface air temperatures drop by the right amount?
   - *Install cool (high-albedo) roads:* Does reflected sunlight off the street warm surrounding walls and increase AC load (a subtle 2D canyon geometry effect)?
3. **Multi-LCZ & Multi-Season Closed-Loop Stress Tests:** Runs 7-day coupled PBL simulations across five contrasting cities and climates—compact high-rise heatwave (`LCZ 1`), mid-rise winter cold snap (`LCZ 2`), heavy industrial humid monsoon (`LCZ 10`), low-rise dry arid (`LCZ 6`), and large low-rise rainy storm (`LCZ 8`).
4. **Out-of-Distribution (OOD) Climate Extreme (`+5 K` Heatwave):** Pushes the city `5 K` hotter than standard heatwave regimes to verify whether the emulator extrapolates physical heat stress and AC demand safely into future climate extremes.

### 3.8 Key Verified Results (`v2` → Active `v3`)

Upgrading from `conserving_physics_hybrid_v2` to **`conserving_physics_hybrid_v3`** (adding the analytical BEM HVAC controller and the recentered 4 cm wall skin baseline) produced major improvements across open-loop accuracy, closed-loop stability, winter/storm fidelity, and OOD heatwave extrapolation—all while keeping strict First-Law energy conservation:

| Metric Category | Metric | `v2` (`conserving_v2`) | Active `v3` (`conserving_v3`) | Status / Target |
| :--- | :--- | :---: | :---: | :--- |
| **Open-Loop** *(30 eps × 5 d)* | Overall Normalized RMSE | `0.5201` | **`0.3721`** | **-28.5%** error reduction |
| | Canopy Sensible Heat $H_{\text{can}}$ RMSE | `32.41 W/m²` | **`26.51 W/m²`** | Meets `< 35 W/m²` target |
| | AC Heat Rejection $H_{\text{ac}}$ RMSE ($R^2$) | `17.76 W/m²` (`0.730`) | **`12.97 W/m²`** (`0.856`) | Strong HVAC fidelity |
| | AC Electricity $C_{\text{AC}}$ RMSE ($R^2$) | `3.97 W/m²` (`0.639`) | **`2.77 W/m²`** (`0.825`) | Bias `+0.002 W/m²` |
| | Urban Skin Temp $T_{s,\text{urb}}$ RMSE | `1.332 K` | **`1.283 K`** | Improved |
| **Conservation** | Canopy Energy-Balance RMSE | `~1.6e-5 W/m²` | **`1.64e-5 W/m²`** | Exact (float32 floor) |
| | Thermodynamic COP Violations | `0.0%` | **`0.0%`** | Exact |
| **Closed-Loop 7d PBL** *(LCZ 2 Heatwave)* | Street-Level Air Temp $\theta_0$ RMSE | `0.216 K` | **`0.170 K`** | **#1 overall** (`< 0.50 K` target) |
| | Surface Skin Temp $T_{s,\text{urb}}$ RMSE | `0.615 K` | **`0.448 K`** | Nighttime `0.708 → 0.215 K` |
| | Cumulative AC Electricity Bias | `-4.70%` | **`-1.99%`** | Meets `< 10%` target |
| **Faithfulness & OOD** | Wall Capacity Clamping Rate | `13.46%` | **`0.54%`** | Well-centered interior RC |
| | Vertical Residual Energy Share | `10.28%` | **`7.10%`** | Physics does ~93% of work |
| | Winter Cold Snap (`LCZ 2`) $\theta_0$ / HVAC Bias | `0.567 K` / `-50.3%` | **`0.081 K`** / **`-2.69%`** | **7×** temp, **19×** HVAC gain |
| | Compact High-Rise Heatwave (`LCZ 1`) $\theta_0$ | `0.762 K` | **`0.353 K`** | **2.2×** gain |
| | OOD `+5 K` Extreme Heatwave $\theta_0$ / AC Bias | `0.322 K` / `-10.97%` | **`0.107 K`** / **`-0.13%`** | **3×** temp, **84×** AC gain |
| **Speed** *(CPU, $N=10,000$ cols)* | Latency per Column | `17.55 μs/col` | **`8.58 μs/col`** | **459×** vs. Python `BepBem1DModel`* |

*\*Speed note: `459×` compares vectorized emulator inference (`8.58 μs/col`) against the offline Python `BepBem1DModel` (`3.934 ms/col`). Native compiled Fortran-vs-Fortran speedup inside 3D WRF remains to be benchmarked on a Linux/HPC build with `gfortran`/`ifort`.*

#### Visual Summary of Active `v3` Results

The figures below (archived in `experiments/figures/`) illustrate `v3` across open-loop diurnal fluxes, multi-regime closed-loop coupled PBL simulations, and the 4-part physical faithfulness audit:

![Open-loop diurnal WRF coupling outputs comparing Truth, v2, and v3](../experiments/figures/v3_diurnal_wrf_outputs_open_loop.png)

![Closed-loop 7-day coupled PBL diurnal cycles across contrasting climates and LCZs](../experiments/figures/v3_diurnal_coupled_pbl_regimes.png)

![Four-part physical faithfulness, counterfactual interventions, and OOD +5 K audit](../experiments/figures/v3_faithfulness_and_ood_comparison.png)

#### Honest Look at Remaining Gaps (Planned `v4` Roadmap)
- **Cool-Road Canyon Reflection Counterfactual:** While `v3` nails *AC Off*, *Thermostat `+2 K`*, and *Cool Roof* interventions, brightening the road (`Cool Road`) currently predicts slightly *less* AC (`-1.11 W/m²`) whereas true BEP-BEM predicts slightly *more* AC (`+0.92 W/m²`) because bright asphalt bounces extra sunlight onto neighboring windows and walls. Solving this cleanly is the target for a future `v4` upgrade—replacing the MLP's unconstrained radiation split with a lightweight analytical 2D canyon radiosity block.
- **Dry Arid (`LCZ 6`) Tradeoff:** In the low-rise dry arid stress test, `v3` improved skin temperature (`1.52 → 0.96 K`) while street-level $\theta_0$ rose modestly (`0.202 → 0.516 K`), still close to the `0.50 K` WRF target.
- **Compiled WRF Integration:** Native Fortran compilation and coupled 3D WRF timing benchmarks remain to be run on a Fortran-equipped target cluster (the current Windows workstation does not have `gfortran` installed).

---

## 4. Part III: Pure-Fortran 90 Deployment & Experiment Catalog

### 4.1 Dropping the AI Back Into WRF (`fortran_export.py`, `fortran/`)

Running PyTorch inside a massively parallel MPI Fortran weather model adds deployment friction, memory overhead, and build fragility. Instead, **`fortran_export.py`** compiles the trained PyTorch model into a **standalone, zero-dependency Pure-Fortran 90 module**:

1. **Flat Binary Weight Export (`bep_bem_ml_weights.bin`):** Serializes all scaler constants, architecture metadata, and neural network weights into a compact little-endian IEEE-754 float32 binary file.
2. **Code Generation (`module_sf_bep_bem_ml.F90`):** Generates clean, thread- and MPI-safe Fortran 90 routines (`bep_bem_ml_init`, `bep_bem_ml_init_state`, `bep_bem_ml_step_tile`) implementing the exact residual MLP (`MATMUL` over a tile of urban grid columns at once) and the complete Robin Predictor-Corrector + analytical HVAC physics engine.
3. **Automated Parity Verification:** Before promoting any export to `fortran/`, the pipeline runs a bit-faithful IEEE-754 float32 mirror of the Fortran code against PyTorch over a 32-step closed-loop rollout. The active promoted `v3` export (`20261127_005103_conserving_v3_opt1_3`) passed all parity checks (`step-0 max err: 2.679e-5`, `state err: 6.104e-5 K <= 2 ULPs`, `32-step rollout max err: 5.522e-4`), with full provenance recorded in `fortran/ACTIVE_EXPORT.json`.

### 4.2 Systematic Experiment & Architecture Catalog (`catalog.py`, `experiments/`)

Because scientific ML involves iterating across datasets, architectures, loss functions, and physics fixes, every experiment is automatically tracked in a structured, immutable catalog under `experiments/`:

- **Architecture Registry (`experiments/ARCHITECTURES.md` & `architectures.json`):** Documents every model family and version (`climatology_v1` through `conserving_physics_hybrid_v3`), its design, hard constraints, and known gaps.
- **Dataset Registry (`experiments/datasets/`):** Stores reusable `.npz` datasets with SHA-256 content hashes and lightweight metadata files so runs can be compared apples-to-apples.
- **Immutable Run Snapshots (`experiments/runs/<timestamp>_<tag>/`):** Every training run gets its own timestamped folder containing `run_manifest.json` (git SHA, dataset hash, hyperparameters), self-describing `.pt` checkpoints, `benchmark_summary.{json,md}`, optional `faithfulness_audit.json`, diagnostic plots, and its own Fortran export.
- **Global Ledger & Leaderboard (`experiments/catalog.csv`, `LEADERBOARD.md`, `RESEARCH_LOG.md`):** Auto-generated ranked tables and a chronological R&D log recording hypotheses, outcomes, and decisions.

Operators can inspect, rebuild, or compare runs anytime via the catalog CLI:
```bash
# View catalog status and active promoted Fortran export
python -m bep_bem_offline.ml.catalog status

# Compare two runs side by side across offline, conservation, PBL, and audit metrics
python -m bep_bem_offline.ml.catalog compare <run_a> <run_b>
```

---

## Reading Map

Use this guide as the high-level entry point, and dive deeper into the specialized docs as needed:

| Document | Best For |
| :--- | :--- |
| **[`README.md`](../README.md)** | Quickstart installation, directory tree, and commands to run tests, physics sims, and ML pipelines. |
| **[`docs/urban_parameterization_doc.md`](urban_parameterization_doc.md)** | Deep dive into WRF v4.8.0 BEP & BEM physical equations, Fortran subroutines, and WRF coupling architecture. |
| **[`bep_bem_offline/ml/README.md`](../bep_bem_offline/ml/README.md)** | Full ML engineering specification: exact tensor schemas, mathematical formulation of the conserving physics layer, training hyperparameters, and Fortran interface. |
| **[`experiments/ARCHITECTURES.md`](../experiments/ARCHITECTURES.md)** | Versioned genealogy of every baseline and physics-hybrid model architecture. |
| **[`experiments/LEADERBOARD.md`](../experiments/LEADERBOARD.md)** | Live auto-generated benchmark leaderboard, conservation metrics, and active promoted export status. |
| **[`experiments/RESEARCH_LOG.md`](../experiments/RESEARCH_LOG.md)** | Chronological engineering journal of hypotheses, breakthroughs (Phase-0, `v2`, `v3`), and next steps. |
