# BEPBEM1D: Codebase Architecture and Data Flow

This document details the software architecture, object graph, per-step execution flow, and module APIs for `BEPBEM1D`.

---

## 1. Class Hierarchy and Object Model

```text
BepBem1DModel (bep_bem_offline/model.py)
  +-- params: UrbanParameters (USGS categories 1, 2, 3; deep-copied & validated)
  +-- canyon: Canyon (bep_bem_offline/canyon.py)
  |     +-- street_directions: ndarray [rad] (nd orientations, default [0, pi/2])
  |     +-- roads: list[ThermalLayer] (one graded road column per street direction; .road alias -> roads[0])
  |     +-- dg: ndarray (road water film depth [mm] per direction)
  |     +-- view factors: fww, fwg, fgw, fsw, fws, fsg (dxy = 100 km)
  +-- buildings: list[Building] (one Building per non-zero height bin in histogram)
        +-- Building (bep_bem_offline/building.py)
              +-- walls: list[list[ThermalLayer]] (nlev x 4 orientations, graded 15.75 cm)
              +-- roof: ThermalLayer (graded 15.75 cm) + dgr (water film [mm])
              +-- ground: ThermalLayer (graded 0.20 m deep -> 2.5 mm surface, Dirichlet TGLEND)
              +-- floors: list[ThermalLayer] (nlev - 1 intermediate slabs, 20 cm)
              +-- windows_temp: ndarray (4 orientations x nlev, semi-implicit 6 mm glass)
              +-- indoor states: t_indoor, q_indoor, sensible_ac, latent_ac, electricity_ac, hsvent, hlvent
```

---

## 2. Step-by-Step Execution Flow

During each time step `dt` in `BepBem1DModel.step()`:

1. **Forcing & Radiation Partitioning:** Converts `t_air` between absolute and potential temperature via Exner factor (controlled by `is_potential_temp=False` default) and partitions `swdown` into direct `swddir` and diffuse `swddif` (default 80% / 20% if not supplied).
2. **Outer Wall/Window Transfer Coefficients:** Computes wind-dependent Jurges coefficients `hc_wall_out`, `hc_win_out` at each vertical level via `_jurges_wall_hc()`.
3. **Multi-Direction Canyon Radiation:** For each street orientation `id_dir`:
   - Calls `canyon.calculate_shadowing(solar_zenith, solar_azimuth, canyon_dir, sw_dir)`.
   - Averages outer wall and window temperatures across building bins weighted by `building_percentages`.
   - Calls `canyon.solve_radiation_reflections(...)` with diffuse shortwave (`swddif`) and window-aware longwave (`twin_*`, `pwin`, `emwin`, `albwin`).
4. **Building Stepping (BEM):** For each building height bin:
   - Maps canyon wall radiation (`dir 0` → walls 0, 1; `dir 1` → walls 2, 3).
   - Evaluates roof `flux_flat()` (Louis 1979) at the air level directly above that building's roof (`iz_r = min(b.nlev, N - 1)`) and updates roof water reservoir `b.dgr` with `rainbl` and evaporation `lfr`.
   - Calls `b.step(...)`: 6-surface interior SW/LW radiosity → moist-air ventilation & internal loads → signed rate-capped thermostat/humidistat → `air_cond` (zeroing `hlneed` when `hsneed <= 0`) → indoor state update → Robin-damped Backward Euler conduction for walls, roof, ground, intermediate floors, and semi-implicit windows.
5. **Road Stepping:** For each street direction `id_dir`, evaluates road `flux_flat()`, updates road water film `canyon.dg[id_dir]` with `rainbl` and `lfg`, and calls `canyon.step_road(...)`.
6. **PBL Coupling (`get_wrf_coefficients`):** Uses cached (or explicitly supplied) `u_air, v_air, p_air` and surface fluxes to compute exact WRF `buildings` + `urban_meso` + `interp_length` tendencies: `a_t, b_t, b_ac, a_q, b_q, a_u, b_u, a_v, b_v, a_e, b_e, sf, vl, dl_u, dlg`.

---

## 3. Module Breakdown

### `bep_bem_offline/__init__.py`
* Exports `BepBem1DModel`, `UrbanParameters`, `Building`, `Canyon`, `ThermalLayer`, and `__version__`.

### `bep_bem_offline/parameters.py`
* `UrbanParameters(urban_category=3, custom_params=None)` with `validate()`, `to_json()`, `from_json()`, and deep-copy isolation of `DEFAULTS`.

### `bep_bem_offline/solvers.py`
* `thomas_solver(a_lower, a_main, a_upper, b)` (with singular pivot guard), `solve_linear_system(A, B)`, and `gauss_jordan_solver(A, B)`.

### `bep_bem_offline/thermal_layer.py`
* `ThermalLayer`: `solve_conduction_conductivity(dt, flux_inner, flux_outer, h_inner=0.0, h_outer=0.0)` and `solve_conduction_diffusivity(dt, flux_surface, alb, rs, em, rl, sigma=5.67e-8, latent_flux=0.0, h_surface=0.0)`.

### `bep_bem_offline/radiation_helper.py`
* `compute_window_albedo(p_num=2, q_num=4)`, `fprl_ints`, `fnrm_ints`, `solve_interior_shortwave`, `solve_interior_longwave`, `fprls`, `fnrms`.

### `bep_bem_offline/canyon.py`
* `Canyon`: `precompute_view_factors(dxy=100000.0)`, `calculate_shadowing(...)`, `solve_radiation_reflections(...)`, `step_road(...)`.

### `bep_bem_offline/building.py`
* `Building`: `_is_hvac_active(hour)`, `calculate_internal_loads(hour)`, `step(...)`.

### `bep_bem_offline/model.py`
* Standalone functions `flux_flat(...)`, `compute_cdrag(...)`, `interp_length(...)`, and orchestrator `BepBem1DModel` with `step(...)` and `get_wrf_coefficients(...)`.

---

## 4. Verification Commands

```bash
# Run full test suite:
mamba run -p ./env python -m pytest tests/ -v

# Run 24-hour diurnal simulation driver:
mamba run -p ./env python examples/run_sim.py
```
