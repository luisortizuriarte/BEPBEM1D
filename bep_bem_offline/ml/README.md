# BEP-BEM Machine Learning Emulators: Architecture, Constraints & WRF Integration Reference

This document provides the complete technical specification of all ML architectures, physical constraints, analytical coupling layers, training objectives, conservation properties, and Pure-Fortran 90 export contracts implemented in `bep_bem_offline.ml`.

---

## 1. Canonical WRF-Compatible Tensor Contract (`schema.py`)

All models operate on a single canonical **15-level urban canopy grid** (`NZ_CANOPY = 15`, spanning `0–75 m` at uniform `DZ_U = 5.0 m` spacing) and fixed urban call interval **`DT_URB_DEFAULT = 300.0 s`**. This covers all 10 WUDAPT Local Climate Zones (LCZ 1–10, up to `60 m`) and continuous urban morphologies up to `70 m` (always leaving at least one air layer directly above the tallest roof) inside **one unified model**.

Coupling to arbitrary stretched WRF mesoscale grids (`dz8w`) is handled externally via WRF's exact conservative operators in [`model.py`](../model.py): `interpol_meso_to_urban()`, `compute_meso_geometry()`, and `map_urban_tendencies_to_meso()`.

* **Schema Version:** `v1_nz15_s61_d86_o52_st11`
* **Standardization (`FeatureScaler`):** Per-feature mean/std standardization fitted **exclusively on the training split** (zero leakage), with canopy-level variance floors for sparse upper levels (`>= 0.1 × max_level_std`) and JSON + IEEE-754 float32 binary serialization.

### 1.1 Static Inputs `x_static` (`D_STATIC = 61`)

| Index (0-based) | Count | Variables | Physical Description & Units |
| :--- | :---: | :--- | :--- |
| `0–8` | 9 | `B`, `W`, `plan_frac`, `street_frac`, `Z0R`, `Z0G`, `FRC_URB`, `cos_2dir`, `sin_2dir` | Building/street widths [m], $B/(W+B)$, $W/(W+B)$, roof/road roughness [m], urban fraction, rotation-invariant canyon orientation |
| `9–23` | 15 | `ss_1 .. ss_15` | Fraction of buildings terminating at height $z = 5, 10, \dots, 75\text{ m}$ ($\sum ss = 1$) |
| `24–38` | 15 | `pb_1 .. pb_15` | Fraction of buildings reaching at least height $z = 5, 10, \dots, 75\text{ m}$ |
| `39–51` | 13 | `CAPR/B/G`, `AKSR/B/G`, `ALBR/B/G`, `EPSR/B/G`, `TGLEND` | Volumetric heat capacity [J/(m³·K)], conductivity [W/(m·K)], albedo, emissivity (roof/wall/road), deep ground temp [K] |
| `52–60` | 9 | `PWIN`, `BETA`, `COP`, `SW_COND`, `ac_frac`, `TARGTEMP`, `GAPTEMP`, `PERFLO`, `HSEQUIP_SCALE_FACTOR` | Glazing fraction, air-exchange `1-BETA`, HVAC COP, AC on/off switch `{0,1}`, `BLDAC_FRC * COOLED_FRC`, thermostat setpoint & deadband [K], occupant density [m⁻²], peak equipment load [W/m²] |

### 1.2 Dynamic Forcing `x_dyn(t)` (`D_DYN = 86`)

| Index (0-based) | Count | Variables | Physical Description & Units |
| :--- | :---: | :--- | :--- |
| `0–14` | 15 | `u_0 .. u_14` | Zonal wind profile on 5 m grid [m/s] |
| `15–29` | 15 | `v_0 .. v_14` | Meridional wind profile on 5 m grid [m/s] |
| `30–44` | 15 | `pt_0 .. pt_14` | Atmospheric potential temperature $\theta(z)$ [K] |
| `45–59` | 15 | `q_0 .. q_14` | Atmospheric specific humidity $q(z)$ [kg/kg] |
| `60–74` | 15 | `rho_0 .. rho_14` | Air density profile $\rho(z)$ [kg/m³] |
| `75–81` | 7 | `p_sfc`, `swddir`, `swddif`, `glw`, `cos_zen`, `sun_x`, `sun_y` | Surface pressure [Pa], direct/diffuse SW & downwelling LW [W/m²], solar direction cosines ($\cos\theta_z$, $\sin\theta_z\cos\alpha$, $\sin\theta_z\sin\alpha$) |
| `82–85` | 4 | `sin_hr`, `cos_hr`, `hsequip_mult`, `rainbl` | Diurnal phase ($\sin/\cos(2\pi h/24)$), hourly equipment schedule multiplier, rainfall depth per step [mm] |

### 1.3 Target Outputs `y(t)` (`D_OUT = 52`)

| Index (0-based) | Count | Variables | Physical Description & Units |
| :--- | :---: | :--- | :--- |
| `0–14` | 15 | `b_t_0 .. b_t_14` | Total urban sensible heating tendency on 5 m grid [K/s] (walls, windows, road, roofs, ventilation, AC rejection) |
| `15–29` | 15 | `b_q_0 .. b_q_14` | Total urban moisture tendency [kg/(kg·s)] (road/roof evaporation, ventilation, latent AC) |
| `30–44` | 15 | `b_ac_0 .. b_ac_14` | AC sensible heat rejection tendency [K/s] ($\ge 0$) |
| `45–51` | 7 | `rs_abs`, `rl_up`, `grdflx_urb`, `ts_urb`, `cm_ac_urb`, `t_indoor_mean`, `q_indoor_mean` | Absorbed SW [W/m²], upward LW [W/m²], urban storage flux [W/m²], radiative skin temp [K], HVAC electrical demand [W/m²], building-mean indoor temp [K] & humidity [kg/kg] |

### 1.4 Explicit Physical Summary State `s(t)` (`D_STATE = 11`)

Used by `ReducedStateMLP` and `PhysicsHybridModel` (extracted from `BepBem1DModel.get_reduced_state()`):

`[T_road_skin, T_road_deep, T_roof_skin, T_roof_inner, T_wall_skin, T_wall_inner, T_win_mean, T_in_mean, q_in_mean, dg_mean, dgr_mean]`

* Indices `0–7`: solid skin/deep/inner & indoor air temperatures [K], clamped to `[200.0, 380.0] K`
* Index `8`: mean indoor specific humidity `q_in_mean` [kg/kg], clamped to `[0.0, 0.06]`
* Indices `9–10`: road (`dg`) and roof (`dgr`) surface water-film depths [mm], clamped to `[0.0, 1.0] mm` (WRF `dgmax = drmax = 1.0 mm`)

---

## 2. Architecture Overview & Comparison

```mermaid
flowchart LR
    XS["x_static (61)"] --> B1["Baseline 1: InstantaneousMLP (37.9k)"]
    XD["x_dyn(t) (86)"] --> B1
    B1 --> H1["PhysicsOutputHead"]

    XS --> CA["Candidate A: HybridPhysicsGRU (51.5k, latent h_t: 48)"]
    XD --> CA
    CA --> H2["PhysicsOutputHead"]

    XS --> CB["Candidate B: ReducedStateMLP (41.6k, physical s_t: 11)"]
    XD --> CB
    CB --> H3["PhysicsOutputHead"]

    XS --> CC["Candidate C: PhysicsHybridModel (65.6k, s_t: 11 + 24 phys feats)"]
    XD --> CC
    CC --> AN["Analytical Jurges + Louis + Vent + Water-Film + SB Closure"]

    XS --> CD["Candidate D: ConservingPhysicsHybridModel v2 (68.4k, s_t: 15, Robin PC)"]
    XD --> CD
    CD --> CON["First-Law Closure: D1 4-way SW/3-way LW + D2 RC Fabric + D3 Indoor ODE + A/B/C Exact Conservation"]

    H1 --> DRAG["Shared Analytical BEP Momentum Drag & Geometry (a_u, b_u, a_v, b_v, b_e, vl, sf, dl_u, dlg)"]
    H2 --> DRAG
    H3 --> DRAG
    AN --> DRAG
    CON --> DRAG
    DRAG --> PBL["PBLColumn1D / WRF"]
```

### Summary Comparison Table

| Model | Class & File | State Memory | Trainable Params | Dataset | Test $H_{\text{can}}$ RMSE [W/m²] | EB RMSE [W/m²] | Online PBL $\theta_0$ RMSE [K] | Online PBL Bias [K] | Cum. AC Bias | CPU Speed @ $N_{\text{urb}}=10^4$ |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 0** | `ClimatologyBaseline` (`baselines.py`) | None (lookup) | 0 | `dataset_large_coupled` | `277.03` | — | — | — | — | — |
| **Baseline 1** | `InstantaneousMLP` (`baselines.py`) | None | 37,876 | `dataset_large_coupled` | `218.61` | — | `0.478` | `-0.384` | `-0.83%` | `1.58 μs/col` |
| **Baseline 2** | `LaggedTabularBaseline` (`baselines.py`) | Causal 1–12 h lags | Trees (`HGB`) | `dataset_large_coupled` | `225.42` | — | — | — | — | — |
| **Candidate A** | `HybridPhysicsGRU` (`models.py`) | Latent $h_t \in \mathbb{R}^{48}$ | 51,508 | `dataset_large_coupled` | `204.71` | — | `0.528` | `-0.103` | `+0.50%` | `2.16 μs/col` |
| **Candidate B** | `ReducedStateMLP` (`models.py`) | Explicit $s_t \in \mathbb{R}^{11}$ | 41,627 | `dataset_large_coupled` | `219.71` | — | **`0.197`** | `-0.143` | `+6.36%` | `2.36 μs/col` |
| **Candidate C** | `PhysicsHybridModel` (`models.py`) | Explicit $s_t \in \mathbb{R}^{11}$ | 65,558 | `dataset_large_coupled` | `213.31` | — | `0.340` | **`-0.004`** | **`-2.09%`** | `8.50 μs/col` |
| **Candidate D (`v2`)** | `ConservingPhysicsHybridModel` (`models.py`) | Explicit $s_t \in \mathbb{R}^{11}$ (2-stage Robin PC + RC + ODE) | 68,396 | `dataset_large_consistent` *(Phase-0 clean)* | `32.41` *(Night `22.37`)* | **`1.63e-5`** (`0.0%` COP viol) | `0.216` *(PBL $\theta(z)$ `0.206`)* | `-0.174` | `-4.70%` | `17.55 μs/col` (`300×`) |
| **Candidate D (`v3`, Active WRF)** | `ConservingPhysicsHybridModel` (`models.py`) | `v2` + Analytical BEM HVAC (Opt 1) + Tightened RC (Opt 3) | 68,396 | `dataset_large_consistent` *(Phase-0 clean)* | **`26.51`** *(Night `19.73`)* | **`1.64e-5`** (`0.0%` COP viol) | **`0.170`** *(PBL $\theta(z)$ `0.157`)* | `-0.139` | **`-1.99%`** | **`8.58 μs/col` (`459×`)** |

*(Note: `dataset_large_coupled` pre-dated the Phase-0 `model.py` time-level fix and contained up to `4,731.6 W/m²` windy-rain target artifacts [`168.3 W/m²` Truth EB RMSE], whereas `dataset_large_consistent` reflects the time-consistent Phase-0 `BepBem1DModel` target. See [`experiments/LEADERBOARD.md`](../../experiments/LEADERBOARD.md) for full run history.)*

---

## 3. Detailed Architecture Specifications

### 3.1 Baselines (`baselines.py`)

1. **`ClimatologyBaseline` (Baseline 0):**
   * Stores training-set mean `y` indexed by `(lcz_id, local_hour_bin)` (`24` hourly bins), falling back to global hourly mean for unseen LCZ classes. Establishes the zero-skill floor.
2. **`InstantaneousMLP` (Baseline 1 — `37,876` params):**
   * Memoryless 3-layer residual MLP (`SiLU` activations):
     $$z_0 = \text{SiLU}(W_{\text{in}}[x_{s,n}, x_{d,n}] + b_{\text{in}}), \quad z_1 = z_0 + \text{SiLU}(W_1 z_0 + b_1), \quad z_2 = z_1 + \text{SiLU}(W_2 z_1 + b_2)$$
     with `hidden_dim = 96`, followed by `Linear(96, 52)` and `PhysicsOutputHead`.
   * Isolates the accuracy penalty of omitting solid/indoor thermal inertia.
3. **`LaggedTabularBaseline` (`LaggedHGB` — Baseline 2):**
   * Constructs causal rolling-mean forcing lags (`1 h, 3 h, 6 h, 12 h`) over 6 drivers (`sw_tot, glw, pt_0, q_0, wind_0, rainbl`) via prefix sums (strictly past/present steps, zero future leakage) concatenated with `(x_static, x_dyn)`.
   * Fits one `sklearn.ensemble.HistGradientBoostingRegressor` per non-constant target (skipping `ts_urb`, which is derived via Stefan–Boltzmann from `rl_up`) and applies exact canopy masks and physical bounds in post-processing.

### 3.2 Candidate A: `HybridPhysicsGRU` (`models.py` — `51,508` params)

Compact recurrent emulator encoding multi-timescale thermal memory in a 48-dimensional latent vector $h_t$:

1. **Static Encoder:** $e_s = \tanh(W_s x_{s,n} + b_s) \in \mathbb{R}^{32}$.
2. **Weather-Conditioned Cold Start:** $h_0 = \tanh(W_{h0} [x_{s,n}, x_{d,n}(0)] + b_{h0}) \in \mathbb{R}^{48}$ (allows immediate initialization to local season/temperature without waiting hours for spin-up).
3. **1-Layer GRU Core (`GRUCell(118, 48)`):**
   $$g_i = [x_{d,n}(t), e_s] W_{ih}^T + b_{ih}, \qquad g_h = h_{t-1} W_{hh}^T + b_{hh}$$
   $$r_t = \sigma(g_{ir} + g_{hr}), \qquad z_t = \sigma(g_{iz} + g_{hz}), \qquad n_t = \tanh(g_{in} + r_t \odot g_{hn})$$
   $$h_t = (1 - z_t) \odot n_t + z_t \odot h_{t-1}$$
4. **Instantaneous-Bypass Residual Readout:** Concatenates $[h_t, x_{d,n}(t), e_s] \in \mathbb{R}^{166}$ so instantaneous solar/wind changes bypass the recurrent bottleneck, passes through `Linear(166, 64) -> SiLU -> Residual(64, 64) -> Linear(64, 52)`, and maps to physical outputs via `PhysicsOutputHead`.

### 3.3 Candidate B: `ReducedStateMLP` (`models.py` — `41,627` params)

Interpretable physical-state emulator evolving the explicit 11-element summary state $s_t$:

1. **Cold-Start State Estimator:** $s_0 = \text{clamp}\!\left((W_{\text{init}}[x_{s,n}, x_{d,n}(0)] + b_{\text{init}})\odot \sigma_s + \mu_s\right)$ (also accepts exact physical `get_reduced_state()` for warm starts).
2. **Residual Backbone (`hidden_dim = 96`):** Input $[x_{s,n}, x_{d,n}(t), (s_{t-1}-\mu_s)/\sigma_s] \in \mathbb{R}^{158} \to \text{Linear}(158, 96) \to \text{SiLU} \to 2\times \text{Residual}(96, 96)$.
3. **Bounded State Increment:**
   $$\Delta s_{\text{norm}} = \delta_{\text{scale}} \tanh(W_{\text{st}} z + b_{\text{st}}), \qquad s_t = \text{clamp}(s_{t-1} + \Delta s_{\text{norm}} \odot \sigma_s)$$
   with `delta_scale = 0.15` preventing explosive single-step jumps during multi-day rollouts.
4. **Output Head:** `Linear(96, 52)` $\to$ `PhysicsOutputHead`.

### 3.4 Candidate C: `PhysicsHybridModel` (`models.py` — `65,558` params)

Physics-informed hybrid emulator combining **24 derived translation-invariant physics features**, **9 neural thermal/humidity states**, **exact analytical water-film conservation**, and **exact analytical WRF convective/evaporative/ventilation transfer laws**:

1. **24 Derived Relative Physics Features (`compute_physics_features_torch`):**
   Computed on-the-fly from raw `(x_static, x_dyn, s_{t-1})` (zero schema changes):
   * *Morphology (3):* mean height $\bar{H}/50$, vertical building sum $\sum p_b / 15$, canyon aspect ratio $\text{clip}(\bar{H}/W, 0, 8)/4$.
   * *Atmospheric gradients & wind (8):* $(\theta_{14} - \theta_0)/5$, wind speeds at $z = 2.5, 22.5, 72.5\text{ m}$, $S_\downarrow/1000$, $(\theta_0 - T_{\text{targ}})/20$, $(\theta_0 - T_{\text{glend}})/20$, near-surface saturation deficit $(q_{\text{sat}}(\theta_0, p_{\text{sfc}}) - q_0)/0.02$.
   * *Surface-to-air & internal conduction contrasts (6):* $(T_{\text{road,s}} - \theta_0)/20$, $(T_{\text{roof,s}} - \bar{\theta}_{\text{roof}})/20$, $(T_{\text{wall,s}} - \bar{\theta}_{\text{wall}})/20$, $(T_{\text{win}} - \bar{\theta}_{\text{wall}})/20$, $(T_{\text{road,s}} - T_{\text{road,d}})/20$, $(T_{\text{wall,s}} - T_{\text{wall,in}})/20$.
   * *Thermostat & HVAC scaling (5):* cooling margin $\text{ReLU}(T_{\text{in}} - (T_{\text{targ}} + T_{\text{gap}}))/5$, heating margin $\text{ReLU}((T_{\text{targ}} - T_{\text{gap}}) - T_{\text{in}})/5$, $(T_{\text{in}} - T_{\text{targ}})/10$, AC capacity proxy $(\lambda_p \sum p_b f_{\text{ac}} \text{SW\_COND} / \text{COP})/2$, mean wetness $0.5(d_g + d_{gr})$.
   * *Radiative anchors (2):* estimated absorbed SW and net road LW.
2. **Residual Backbone (`hidden_dim = 128`):** Input $[x_{s,n}, x_{d,n}, s_n, f_{\text{phys}}] \in \mathbb{R}^{182} \to \text{Linear}(182, 128) \to \text{SiLU} \to 2\times \text{Residual}(128, 128)$.
3. **State Update (9 Neural + 2 Exact Analytical Water Films):**
   * Neural residual update (`delta_scale = 0.20`) updates thermal/indoor states `s[0:9]` (`T_road/roof/wall/win/in`, `q_in`), clamped to physical bounds.
   * Water films `dg` (`s[9]`) and `dgr` (`s[10]`) evolve **analytically**:
     $$d_{\text{avail}} = \text{clip}(d_{t-1} + \text{rainbl}, 0, 1), \qquad LE = \mathbf{1}_{d_{\text{avail}}>0 \wedge LE_{\text{pot}}<0}\max\!\left(d_{\text{avail}}\,LE_{\text{pot}}, -\frac{d_{\text{avail}} L_v}{\Delta t}\right), \qquad d_t = \text{clip}\!\left(d_{\text{avail}} + \frac{LE\,\Delta t}{L_v}, 0, 1\right)$$
4. **Analytical WRF Convective, Evaporative & Ventilation Tendencies (`k = 0..14`):**
   * **Jurges wall/window transfer** (`bt_wall[k]`): exact piecewise Jurges correlation ($U < 4.88$ vs. $\ge 4.88\text{ m/s}$) capped by $\rho_k c_p / \Delta t$, scaled by $2 p_b[k] / ((W+B) V_l[k] \rho_k c_p)$.
   * **Louis (1979) road (`k = 0`) & multi-height roof (`k = 0..14`) fluxes** (`bt_road`, `bq_road`, `bt_roof`, `bq_roof`): exact bulk Richardson number $Ri_c$, Louis stability function $f_h(Ri_c)$ (with differentiable $\sqrt{\max(-Ri_c, 10^{-8})}$ guard), and Magnus–Tetens saturation specific humidity.
   * **Natural ventilation** (`bt_vent`, `bq_vent`): exact analytical exchange $-0.5 p_b[k] \frac{B}{W+B}\frac{1-\beta}{3600\,V_l[k]} (T_{\text{air},k} - T_{\text{in}})$ (and identically for $q_k - q_{\text{in}}$).
5. **Residual & Radiative/Storage Assembly:**
   * `b_ac` and `cm_ac` via `softplus4` strictly masked by `mask_ac` / `ac_enabled`.
   * `b_t = (bt_wall + bt_roof + bt_road + bt_vent + b_ac + db_t_res) * mask_tq` (residual head initialized with $\sigma = 0.02$ so epoch 0 starts near exact physics).
   * `b_q = (bq_roof + bq_road + bq_vent + db_q_res) * mask_tq`.
   * `rs_abs = sw_tot * sigmoid(raw_rs) * day_mask`.
   * `rl_up` anchored to $\bar{\varepsilon}\sigma T_{\text{eff,rad}}^4$ plus residual ($\ge 50\text{ W/m}^2$), with exact `ts_urb = (rl_up / (emiss * sigma))^0.25`.
   * `grdflx_urb` anchored to $R_{s,\text{abs}} + L_\downarrow - R_{L,\uparrow} - H_{\text{surf,anal}} - LE_{\text{surf,anal}} + \Delta G_{\text{res}}$.
   * `t_indoor_mean = s_t[7]` and `q_indoor_mean = s_t[8]` (exact consistency between internal state and outputs).

### 3.5 Candidate D: `ConservingPhysicsHybridModel` v2 (`models.py` — `68,396` params)

Full First-Law structurally conserving architecture using a **15-element explicit state vector** (the 11 canonical reduced states `[0..10]` plus 4 deep/skin envelope temperatures `[11..14]`, initialized via an auxiliary `fc_env` network from `22` derived environmental + initial features) and a **2-stage Robin Predictor-Corrector** (`use_envelope_rc=True`, `use_indoor_ode=True`) integrated over $\Delta t = 300\text{ s}$:

1. **D1 Conservative Radiative Partitioning (`softmax` Simplex):**
   * **Shortwave (`rs_abs`):** Normalized 4-way softmax partitions daytime absorbed solar energy strictly among road, roof, wall, and transmitted window solar gain `q_sw_in` ($R_{s,\text{abs}} = q_{\text{sw,road}} + q_{\text{sw,roof}} + q_{\text{sw,wall}} + q_{\text{sw,in}}$, $0$ at night).
   * **Longwave (`rl_up`, `net_lw`):** Downwelling/urban net LW is distributed conservatively via 3-way softmax over road, roof, and wall facets plus bounded surface emission closure ($\bar{\varepsilon}\sigma T_{\text{eff}}^4$), guaranteeing exact $T_{s,\text{urb}} = (R_{L,\uparrow}/(\bar{\varepsilon}\sigma))^{1/4}$.
2. **D2 + D3 Stage 1 (Robin Predictor):**
   * Evolves 2-node Backward Euler RC solid temperatures (`road`, `roof`, `wall` via `_solve_rc_2node_delta_torch` with learnable bounded thin-skin capacitance `0.015 * exp(clip(..., -2, 2))` clamped $\ge 1.5\times 10^3\text{ J/(m}^2\cdot\text{K)}$ and conductance) and window skin temperature to obtain predictor surface states $T^{*}_{s}$.
   * Couples the indoor air energy capacity $c_{\text{in,air}}\,\gamma_{\text{furn}}$ (capturing internal building thermal mass) and moisture budget with outdoor↔indoor natural ventilation exchange, internal/occupant/equipment loads, `q_sw_in`, and explicit HVAC sensible cooling/heating + latent dehumidification.
3. **D2 + D3 Stage 2 (Exact Conserving Corrector & Options A, B, C):**
   * Evaluates analytical Jurges wall/window heat transfer, Louis (1979) road & roof sensible/latent exchange (using float32-parity `exp(17.2693882 * T_c / denom)` matching NumPy/Fortran to `< 1` ULP), and natural ventilation fluxes using Stage-1 predictor skin temperatures and updated indoor state $T_{\text{in}}, q_{\text{in}}$.
   * Applies linearized Robin surface feedback to close the solid-facet heat storage change $\Delta E_{\text{solid}}$ and defines **`grdflx_urb` analytically from the First Law (Option A)**:
     $$G_{\text{urb}} \equiv R_{s,\text{abs}} + L_\downarrow - R_{L,\uparrow} - H_{\text{surf}} - LE_{\text{surf}}$$
   * **Option B (Zero-Column-Integral Residual Projection):** Neural tendency corrections $\Delta b_{t,\text{res}}[0:15]$ and $\Delta b_{q,\text{res}}[0:15]$ are projected orthogonally onto the active-canopy zero-mass-integral subspace (`_project_zero_col_integral`: $\sum_k \rho_k V_{l,k} \Delta b_k \equiv 0$), redistributing tendencies vertically without creating or destroying column heat/moisture.
   * **Option C (Exact HVAC First Law):** Total compressor electrical demand is tied identically to heat rejected and latent/heating loads:
     $$C_{\text{AC}} = \frac{H_{\text{AC,out}}}{\text{COP} + 1} + C_{\text{dehum}} + C_{\text{heat}} \ge 0$$
     eliminating unphysical COP violations (`0.0%`).
   * **Wrapper Parity (`ConservingPhysicsHybridBEPBEMEmulator`):** Exposes exact sub-step budgets via `step_cell_with_budgets()`.

---

## 4. Hard Physical Constraints & Shared Analytical Coupling

### 4.1 `PhysicsOutputHead` Hard Invariants (`models.py`)

Shared by `InstantaneousMLP`, `HybridPhysicsGRU`, and `ReducedStateMLP` (and mirrored identically in `PhysicsHybridModel` and Fortran 90):

| Constraint | Mathematical Enforcement | Guarantee |
| :--- | :--- | :--- |
| **Active canopy masking (`b_t`, `b_q`)** | `mask_tq[0] = 1`; for $k \ge 1$, `mask_tq[k] = 1` iff `pb[k] > 0` or `ss[k-1] > 0` | Exact `0.0` above the tallest roof (e.g., $k \ge 2$ for 5 m LCZ 7) |
| **AC vertical & switch masking (`b_ac`, `cm_ac`)** | `ac_en = (SW_COND > 0.5) & (ac_frac > 1e-8)`; `mask_ac[k] = (pb[k] > 0) * ac_en` | Exact `0.0` when AC is disabled or above buildings; strictly $\ge 0$ via `softplus(z, beta=4)` |
| **Absorbed shortwave (`rs_abs`)** | `sw_tot * sigmoid(z) * (sw_tot > 1e-6)` | Exact `0.0` at night; effective urban albedo $1 - R_{s,\text{abs}}/S_\downarrow \in [0, 1]$ always |
| **Upward longwave & skin temp (`rl_up`, `ts_urb`)** | `rl_up = 50 + 50 * softplus4((rl_lin - 50)/50)`; $T_{s,\text{urb}} = (R_{L,\uparrow}/(\bar{\varepsilon}\sigma))^{1/4}$ | Strictly positive $R_{L,\uparrow} \ge 50\text{ W/m}^2$; `0.000 K` Stefan–Boltzmann inconsistency |
| **Indoor humidity (`q_indoor_mean`)** | `q_scale * softplus4(q_lin / q_scale)` (or clamped `[0, 0.06]`) | Strictly non-negative |

### 4.2 Shared Analytical Momentum Drag & Canopy Geometry (`compute_analytical_drag_and_geom`)

Every neural emulator wrapper (`HybridBEPBEMEmulator`, `ReducedStateBEPBEMEmulator`, `PhysicsHybridBEPBEMEmulator`, `InstantaneousBEPBEMEmulator`) computes **100% analytical WRF BEP momentum drag and static canopy geometry**:
* Exact `vl`, `sf`, `dl_u`, `dlg` via `interp_length()`.
* Exact directional wall aerodynamic drag (`a_u, b_u, a_v, b_v, b_e`) using WRF's plan-density `compute_cdrag(pb, W, B)`.
* Exact Louis (1979) road and roof momentum/buoyancy drag using predicted skin temperatures (`T_road_skin`, `T_roof_skin`, or `ts_urb`).

This lets the neural network focus 100% of its capacity on coupled radiation/conduction/BEM-HVAC thermodynamics while momentum conservation remains exact.

---

## 5. Conservation Audit & Physics Core Remediation (`model.py` Phase 0 & `conservation.py`)

### 5.1 Phase-0 Time-Level Consistency Fix in `BepBem1DModel` (`model.py`)
Auditing the reference physics truth revealed up to `4,731.6 W/m²` transient canopy energy-balance mismatches during windy-rain episodes (`168.3 W/m²` dataset RMSE) caused by evaluating fluxes from mixed pre-step vs. post-step surface temperatures and capping conductances inside `ThermalLayer`. Fixing `model.py` (Robin latent heat `_latent_evap_robin`, post-step `sfr_post`/`sfg_post` at $T^{n+1}$, removal of artificial conductance cap inside `ThermalLayer`, and `exner` alignment for walls/windows in `get_surface_diagnostics()`) reduced `BEP-BEM (Truth)` canopy EB residuals by **32×** overall and **144×** in peak spikes:

| Configuration / Run (`audit_conservation_metrics`) | Dataset | Canopy EB RMSE [W/m²] | Non-Cooling EB RMSE [W/m²] | Peak `|EB Err|` [W/m²] | COP Viol [%] | SB Max Err [K] | 5d `H`/`G` Drift RMSE [MJ/m²] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BEP-BEM (Truth)`** *(pre-Phase-0)* | `dataset_large_coupled` | `168.3` | — | `4,731.6` | `0.0%` | — | — |
| **`PhysicsHybridModel`** *(Option 2+3+4)* | `dataset_large_coupled` | — | — | — | — | — | `68.9` / `74.4` |
| **`ConservingPhysicsHybridModel` v1** | `dataset_large_coupled` | `2.56e-5` | — | — | `0.0%` | — | `37.4` / `43.4` (-42%/-46%) |
| **`BEP-BEM (Truth)`** *(Phase-0 fixed)* | `dataset_large_consistent` | `5.194` *(benign `LE_ac`)* | **`0.604`** | `32.81` | `0.0%` | `2.11e-5` | — |
| **`ConservingPhysicsHybridModel` v2** *(Active)* | `dataset_large_consistent` | **`1.63e-5`** | **`1.63e-5`** | **`1.25e-4`** | **`0.0%`** | `2.19e-5` | **`10.32` / `8.01`** (`C_AC`: **`1.38`**) |

*(Note: On `dataset_large_consistent`, filtering non-cooling steps `H_ac < 0.1 W/m²` lowers `BEP-BEM (Truth)` EB RMSE to `0.604 W/m²`; the `5.194 W/m²` all-step residual reflects BEM latent dehumidification `LE_ac` [mean `6.62`, max `113.5 W/m²`] stored inside `b_q` rather than broken out separately.)*

### 5.2 Structural Conservation Matrix

| Conservation Law | `PhysicsHybridModel` | `ConservingPhysicsHybridModel` v2 | Enforcement Mechanism |
| :--- | :---: | :---: | :--- |
| **Urban $\to$ Mesoscale Grid Remapping** | **Strictly Conserved** | **Strictly Conserved** | `map_urban_tendencies_to_meso` preserves exact column integral to `1e-10` |
| **PBL Vertical Diffusion (`PBLColumn1D`)** | **Strictly Conserved** | **Strictly Conserved** | Implicit finite-volume flux divergence via `thomas_solver` |
| **Surface Water-Film Mass (`dg`, `dgr`)** | **Strictly Conserved** | **Strictly Conserved** | Exact rain addition minus Louis evaporation & bucket drawdown |
| **Radiative Skin Temp Closure** | **Strictly Conserved** | **Strictly Conserved** | $T_{s,\text{urb}} \equiv (R_{L,\uparrow}/(\bar{\varepsilon}\sigma))^{1/4}$ |
| **Canopy Surface Energy Balance (Option A)** | Softly Penalized (`w_eb=0.2`) | **Strictly Conserved (`1.63e-5 W/m²`)** | $G_{\text{urb}} \equiv R_{\text{net}} - H_{\text{surf}} - LE_{\text{surf}}$ |
| **Inter-Level Residual Conservation (Option B)** | Unconstrained | **Strictly Conserved** | `_project_zero_col_integral` on `db_t_res` & `db_q_res` |
| **Building Envelope & HVAC First Law (Options C, D1–D3)** | Unconstrained | **Strictly Conserved (`0.0%` COP viol)** | Softmax SW/LW + Backward Euler RC fabric + coupled indoor ODE + $C_{\text{AC}}$ identity |

---

## 6. Curriculum Rollout Training & Composite Loss (`train.py`)

Stateful candidates (`HybridPhysicsGRU`, `ReducedStateMLP`, `PhysicsHybridModel`, `ConservingPhysicsHybridModel`) are trained with **3-stage curriculum autoregressive rollout** (AdamW + cosine LR annealing + gradient clipping `max_norm = 1.0` + state-noise pushforward regularization; validation evaluates at epoch `0`, every 2 epochs in Stages 1–2, and every epoch in Stage 3 so `best_epoch` / `val_norm_rmse` are never `NaN`):

| Stage | Rollout Horizon `K` | Physical Duration (`dt = 300 s`) | State Noise $\sigma$ | Purpose |
| :---: | :---: | :---: | :---: | :--- |
| **Stage 1** | `16` steps | `1.3 hours` | `0.00` | Rapid convergence of short-term dynamics & cold-start state estimator |
| **Stage 2** | `48` steps | `4.0 hours` | `0.015–0.02` | Multi-hour thermal storage & pushforward stability |
| **Stage 3** | `120–144` steps | `10–12 hours` | `0.025–0.03` | Full diurnal storage/release cycle & nighttime UHI accuracy |

### Rebalanced Composite Physics-Informed Loss (`composite_physics_loss`)
$$\mathcal{L} = \mathcal{L}_{\text{tend}}^{\text{Huber}}(b_t, b_q, b_{\text{ac}}) + 2.0\,\mathcal{L}_{\text{surf}}^{\text{weighted}} + 0.8\,\mathcal{L}_{\text{col}}(H_{\text{can}}, LE_{\text{can}}, H_{\text{ac}}) + 0.2\,\mathcal{L}_{\text{eb}} + w_s\,\mathcal{L}_{\text{state}} + w_0\,\mathcal{L}_{\text{init}}$$
* **Huber-smoothed vertical tendencies** (threshold `4σ`) prevent rare intense rain-evaporation spikes from distorting thermal gradients.
* **Rebalanced surface scalar weights** `[rs_abs: 1.5, rl_up: 2.0, grdflx: 2.0, ts_urb: 2.5, cm_ac: 3.5, t_in: 2.5, q_in: 1.5]` prevent scalar diagnostics from being drowned out by the 45 tendency channels (`w_eb = 0.0` for `ConservingPhysicsHybridModel`, which enforces exact closure structurally).
* **Checkpoint selection** is performed strictly on **full-episode open-loop validation rollout RMSE** (never training or 1-step teacher-forced loss).

---

## 7. Pure-Fortran 90 Export & Catalog Provenance (`fortran_export.py`, `catalog.py`)

* **Binary Format:** Deterministic little-endian IEEE-754 `float32` stream (`.bin`) + JSON layout manifest (`*_manifest.json`). C-order PyTorch weight matrices `(out, in)` map directly to Fortran column-major `W_T(in, out)` with zero load-time transpose for tile-batched `MATMUL(X, W_T)`.
* **Generated Module (`fortran/module_sf_bep_bem_ml.F90`):** Zero external dependencies, MPI/thread-safe (read-only module weights after `bep_bem_ml_init`), supporting `HybridPhysicsGRU`, `ReducedStateMLP`, `PhysicsHybridModel`, and `ConservingPhysicsHybridModel` (`RAW_ENV_DIM = 22`, 2-stage Robin Predictor-Corrector, D1–D3 equations, `exp(17.2693882*...)` Magnus–Tetens alignment). Exposes:
  * `bep_bem_ml_init(filename, ierr)`
  * `bep_bem_ml_init_state(n_urb, x_static, x_dyn0, h_state)`
  * `bep_bem_ml_step_tile(n_urb, x_static, x_dyn, h_state, y_out)`
* **Parity Verification (`verify_binary_export_parity`):** Verified automatically via a pure-NumPy float32 binary mirror (and standalone compilable `fortran/test_parity.F90` + `parity_fixture.bin`). For `ConservingPhysicsHybridModel` (`20261126_165129_conserving_v2_consistent`), step-0 normalized parity is **`2.976e-05`** (`< 5e-5`), and 32-step coupled Robin/moisture autoregressive parity is **`3.280e-04`** (`< 5e-4`; state max abs `9.155e-05 K` `<= 3` ULPs at `300 K`; **PASS**).
* **Experiment Cataloging (`catalog.py`):** Every run writes an immutable snapshot under `experiments/runs/<YYYYMMDD_HHMMSS>_<tag>/` with self-describing `.pt` bundles (`save_model_checkpoint` / `load_model_checkpoint`), `run_manifest.json`, `catalog.csv` (including `test_eb_rmse`, `test_eb_bias`, `test_cop_viol_pct`), `LEADERBOARD.md`, and `fortran/ACTIVE_EXPORT.json`.
