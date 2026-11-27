# BEP-BEM ML Emulator Benchmark Summary (`20261126_165129_conserving_v2_consistent`)

**Run Configuration:** large_coupled (200 episodes x 5d, 1.5d spin-up, coupled=35%, dt=300s)
**Winning Stateful Architecture (selected by Val Rollout + Online PBL):** `ConservingPhysicsHybridModel`

## 1. Held-Out Test Open-Loop Rollout Comparison

| Model | Norm RMSE (95% CI) | H_can RMSE [W/m²] | Night H_can RMSE [W/m²] | T_s,urb RMSE [K] | Night T_s RMSE [K] | G_urb RMSE [W/m²] | C_AC RMSE [W/m²] | T_in RMSE [K] | EB RMSE [W/m²] | COP Viol [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | 0.5201 [0.2621, 0.7979] | 32.41 | 22.37 | 1.332 | 1.227 | 27.25 | 3.97 | 2.284 | 0.00 | 0.0% |

## 2. Online Closed-Loop 1D Coupled PBL Column Benchmark (Summer Heatwave, LCZ 2)

| Model | Stable? | θ₀ RMSE [K] | θ₀ Bias [K] | Diurnal Amp Err [K] | PBL θ(z) RMSE [K] | T_s,urb RMSE [K] | Night T_s RMSE [K] | Cum. AC Bias [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | YES | 0.216 | -0.174 | -0.316 | 0.206 | 0.615 | 0.708 | -4.70% |

## 3. CPU Tile-Batched Inference Latency (vs Python BEPBEM1D)
- Python `BepBem1DModel` single-column step time: **5.273 ms/col**

| Model | N_urb=1 [μs/col] | N_urb=100 [μs/col] | N_urb=1000 [μs/col] | N_urb=10000 [μs/col] | Speedup @ N_urb=10000 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | 6813.1 | 157.14 | 27.31 | 17.55 | **300x** |

## 4. Pure-Fortran 90 Binary Export & Parity Check
- Exported architecture: `ConservingPhysicsHybridModel`
- Binary vs PyTorch step-0 max normalized error: `2.976e-05` (`< 5e-5`), 32-step max norm err: `3.280e-04` (`< 5e-4`; max abs: `7.812e-03`, state max abs: `9.155e-05`)
- Parity passed (step-0 `< 5e-5`, 32-step `< 5e-4`): **PASS**
