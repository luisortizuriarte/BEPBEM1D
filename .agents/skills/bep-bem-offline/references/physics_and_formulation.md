# BEPBEM1D: Physical & Mathematical Formulations

This document specifies the mathematical and physical equations implemented in `BEPBEM1D`, cross-referenced with WRF v4.8.0 (`module_sf_bep.F`, `module_sf_bem.F`, `module_sf_bep_bem.F`).

---

## 1. Canyon Geometry & Radiative Transfer (BEP)

### 1.1 Clarke 3D Rectangular View Factors
In `Canyon.precompute_view_factors(dxy=100000.0)` (matching WRF `view_factors`, `fprls`, and `fnrms`), 2D infinite-canyon view factors are computed over an $N$-level vertical grid (`dz_u = 5.0 m`, street width $W$, canyon height $H = z_N$, street length $d_{xy} = 100\text{ km}$) using J.A. Clarke's parallel (`fprls`) and orthogonal (`fnrms`) rectangle formulas:
* Wall-to-wall: `fww[iz, jz]`
* Ground-to-wall and wall-to-ground: `fgw[jz] = (f12 - f1) * A_ground / A_wall`, satisfying exact reciprocity $A_{\text{wall}} F_{g \to w} = A_{\text{ground}} F_{w \to g}$
* Sky-to-wall and wall-to-sky: `fsw[jz]`, `fws[iz]`, satisfying $A_{\text{wall}} F_{s \to w} = A_{\text{sky}} F_{w \to s}$
* Sky-to-ground: `fsg = fprls(dxy, W, H)`
* Closure invariants: $F_{s \to g} + 2 \sum_j F_{w \to g, j} \approx 1$ and $F_{g \to w, i} + F_{s \to w, i} + \sum_j F_{w \to w, j \to i} \approx 1$.

### 1.2 Direct Solar Shadowing (`calculate_shadowing`)
For each street canyon orientation $\theta_{\text{can}}$ (default $[0^\circ, 90^\circ]$), solar zenith $\theta_z$, solar azimuth $\theta_s$, and direct horizontal shortwave $S_{\text{dir}}$:
* Night/horizon cutoff: $\theta_z \ge \pi/2$ or $\cos\theta_z \le 0 \Rightarrow R_{\text{road}} = R_{\text{wall}} = 0$.
* Overhead sun ($\theta_z = 0$): $R_{\text{road}} = S_{\text{dir}}$, $R_{\text{wall}} = 0$.
* Oblique sun: projects shadows from building height distribution $s_s(z_{j+1})$ onto road and opposite wall layers weighted by wall existence probability $p_b(z_{i+1})$, conserving $W S_{\text{dir}} = W R_{\text{road}} + \Delta z_u \sum_i p_b(z_{i+1}) (R_{w,i} + R_{e,i})$.

### 1.3 Multi-Reflection Canyon Radiation (`solve_radiation_reflections`)
Solves the $(2N + 1) \times (2N + 1)$ linear systems matching WRF `short_rad_dd` and `long_rad`:
* **Shortwave:** Uses effective wall+window albedo $\alpha_{w,\text{eff}} = (1 - P_{\text{win}})\alpha_w + P_{\text{win}}\alpha_{\text{win}}$ and adds sky-diffuse forcing $F_{s \to w} S_{\text{dif}}$ (walls) and $F_{s \to g} S_{\text{dif}}$ (road).
* **Longwave:** Uses effective emissivity $\varepsilon_{w,\text{eff}} = (1 - P_{\text{win}})\varepsilon_w + P_{\text{win}}\varepsilon_{\text{win}}$ and combines wall + window emission $(1 - P_{\text{win}})\varepsilon_w \sigma T_w^4 + P_{\text{win}}\varepsilon_{\text{win}} \sigma T_{\text{win}}^4$.

---

## 2. Multi-Layer 1D Heat Diffusion (`ThermalLayer`)

Solves the 1D Fourier diffusion equation:
$$C_s \frac{\partial T}{\partial t} = \frac{\partial}{\partial z} \left( k \frac{\partial T}{\partial z} \right)$$

### 2.1 Backward Euler Finite-Volume Discretization
Discretized implicitly on $N$ layers with face conductances $k_{f,i} = \frac{2 k_i}{\Delta z_i + \Delta z_{i-1}}$, $k_{c,i} = \frac{\Delta t}{\Delta z_i C_{s,i}}$, $k_{1,i} = k_{c,i} k_{f,i}$, and $k_{2,i} = k_{c,i} k_{f,i+1}$ (conserving total thermal energy $\sum C_{s,i} \Delta z_i T_i$ to machine precision even across heterogeneous layers), solved via the Thomas algorithm (`thomas_solver`).

Optional Robin surface conductances `h_inner`, `h_outer` linearize surface convection + Stefan–Boltzmann emission ($h_c + 4 \varepsilon \sigma T_n^3$) implicitly for unconditional stability on 2.5 mm exterior skin layers at large $\Delta t$.

### 2.2 Layer Grids & Boundary Mapping (WRF v4.8.0 Parity)

| Component | Layer 0 (`flux_inner`) | Layer `N-1` (`flux_outer`) | Thicknesses $\Delta z$ [m] (index `0` → `N-1`) |
| :--- | :--- | :--- | :--- |
| **Walls** | Indoor room face | Exterior canyon face | `[0.02×7, 0.01, 0.005, 0.0025]` (15.75 cm) |
| **Roof** | Top-floor ceiling | Exterior ambient face | `[0.02×7, 0.01, 0.005, 0.0025]` (15.75 cm) |
| **Ground / Road** | Deep soil (`TGLEND`, Dirichlet) | Floor-0 / canyon surface | `[0.20, 0.12, 0.08, 0.05, 0.03, 0.02, 0.02, 0.01, 0.005, 0.0025]` |
| **Intermediate Floors** | Ceiling of floor `i` | Floor of floor `i+1` | `[0.02×10]` (20 cm) |

---

## 3. Building Energy Model (BEM) Formulations

### 3.1 Room Interior Radiation & Glazing
* **Window Albedo:** Karlsson & Roos (2000) hemispherical integral (`compute_window_albedo(p_num=2, q_num=4) ≈ 0.1426`).
* **Interior Shortwave (`solve_interior_shortwave`):** Transmitted solar $\sum_{i=1}^4 A_i P_{\text{win}}(1-\alpha_{\text{win}}) R_{s,i}$ is distributed isotropically over all **6** interior surfaces (4 walls + floor + ceiling), then solved for multiple reflections.
* **Interior Longwave (`solve_interior_longwave`):** 6-surface radiosity matrix with walls ($\varepsilon_{\text{in}} = 0.9$) and windows ($\varepsilon_{\text{win}} = 0.9$).
* **Window Temperature:** 6 mm glass node ($C_s = 2.268 \times 10^6\text{ J/(m}^3\cdot\text{K)}$) updated with linearized semi-implicit Backward Euler.

### 3.2 Room Sensible & Latent Energy Balance
For each floor level `ilev` (room volume $V = B \cdot L \cdot \Delta z_{\text{lev}}$, moist air density $\rho_{\text{in}} = p / (R(1 + 0.61 q_d) T_{\text{in}})$, $c_{p,\text{in}} = c_p(1 + 0.84 q_d)$, $Q_b = \rho_{\text{in}} c_{p,\text{in}} V$, $Q_l = \rho_{\text{in}} L_v V$):
$$Q_b \frac{dT_{\text{in}}}{dt} = H_{s,\text{eqocc}} + H_{s,\text{vent}} + H_{s,\text{cond}} - H_{s,\text{need}}$$
$$Q_l \frac{dq_{\text{in}}}{dt} = H_{l,\text{eqocc}} + H_{l,\text{vent}} - H_{l,\text{need}}$$
* **Internal Loads:** Occupants ($160\text{ W}$ sensible, $1.96\times 10^6 / 86400\text{ W}$ latent per person) + diurnal equipment schedule `HSEQUIP[hour] * HSEQUIP_SCALE_FACTOR`.
* **Natural Ventilation:** $H_{s,\text{vent}} = (1 - \beta) c_{p,\text{in}} \rho_{\text{in}} (V / 3600)(T_{\text{out}} - T_{\text{in}})$ (and analogous latent exchange).

### 3.3 Signed Rate-Capped HVAC Control & Rejection
* Supports both daytime (`TIME_ON <= TIME_OFF`) and overnight wrap-around (`TIME_ON > TIME_OFF`) schedules.
* Computes unconditioned projection $T_{\text{hyp}} = T_{\text{in}}^n + (\Delta t / Q_b) H_{s,\text{lev}}$.
* **Cooling (`t_hyp > t_hi`):** Computes $H_{s,\text{need}}$ to hold $T_{\text{hi}} = T_{\text{target}} + T_{\text{gap}}$; caps downward cooling rate at `temp_rat = 0.001 K/s` *only* when $T_{\text{in}}^n > T_{\text{hi}}$ (preventing sign-reversal over-cooling at large $\Delta t$). Symmetric logic for heating (`t_hyp < t_lo`) and humidistat (`hum_rat = 1e-6 kg/(kg·s)`).
* **WRF `air_cond` Ordering:** When $H_{s,\text{need}} \le 0$ (deadband or heating), $H_{l,\text{need}}$ is zeroed **before** updating $q_{\text{in}}$. During cooling ($H_{s,\text{need}} > 0$):
  $$E_{\text{ac}} = \frac{|H_{s,\text{need}}| + |H_{l,\text{need}}|}{\text{COP}}, \quad H_{s,\text{out}} = H_{s,\text{need}} + E_{\text{ac}}, \quad H_{l,\text{out}} = H_{l,\text{need}}$$

---

## 4. Horizontal Fluxes, Moisture & WRF PBL Coupling (`model.py`)

* **Horizontal Surface Fluxes (`flux_flat`):** Louis (1979) bulk Richardson stability formulation over roads ($z_{0g}$) and roofs ($z_{0r}$), returning momentum drag (`uhb`, `vhb`), sensible heat (`sf`), potential latent heat (`lf`), buoyancy TKE (`ehb`), and effective $h_c$.
* **Surface Water Film (`rainbl`):** Updates road (`dg`, max 1.0 mm) and roof (`dgr`, max 1.0 mm) reservoirs with rainfall and water-limited evaporation.
* **Aerodynamic Drag & Wake TKE:** Height-dependent `cdrag(iz)` from plan area density $\alpha_p = \frac{B}{W+B} p_b$, projected onto street orientations via $u_{\perp} = |\cos\theta_{\text{can}} u - \sin\theta_{\text{can}} v|$.
* **Coupling Tendencies (`get_wrf_coefficients`):** Matches WRF `buildings` + `urban_meso` + `interp_length`, returning `a_t, b_t, b_ac, a_q, b_q, a_u, b_u, a_v, b_v, a_e, b_e, sf (len N+1), vl (len N), dl_u, dlg`. AC atmospheric rejection is scaled by `BLDAC_FRC * COOLED_FRC`; optional `apply_frc_urb=True` applies `FRC_URB`.
