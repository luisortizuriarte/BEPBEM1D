# BEP-BEM ML Emulator Benchmark Summary (`20261126_144826_conserving_full_first_law`)

**Run Configuration:** large_coupled (200 episodes x 5d, 1.5d spin-up, coupled=35%, dt=300s)
**Winning Stateful Architecture (selected by Val Rollout + Online PBL):** `ConservingPhysicsHybridModel`

## 1. Held-Out Test Open-Loop Rollout Comparison

| Model | Norm RMSE (95% CI) | H_can RMSE [W/m²] | Night H_can RMSE [W/m²] | T_s,urb RMSE [K] | Night T_s RMSE [K] | G_urb RMSE [W/m²] | C_AC RMSE [W/m²] | T_in RMSE [K] | EB RMSE [W/m²] | COP Viol [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | 0.6478 [0.4252, 0.8831] | 161.21 | 131.80 | 3.397 | 3.269 | 204.78 | 4.38 | 3.272 | 0.00 | 0.0% |

## 2. Online Closed-Loop 1D Coupled PBL Column Benchmark (Summer Heatwave, LCZ 2)

| Model | Stable? | θ₀ RMSE [K] | θ₀ Bias [K] | Diurnal Amp Err [K] | PBL θ(z) RMSE [K] | T_s,urb RMSE [K] | Night T_s RMSE [K] | Cum. AC Bias [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | YES | 0.959 | +0.679 | +1.698 | 0.931 | 2.448 | 1.311 | +7.24% |

## 3. CPU Tile-Batched Inference Latency (vs Python BEPBEM1D)
- Python `BepBem1DModel` single-column step time: **4.798 ms/col**

| Model | N_urb=1 [μs/col] | N_urb=100 [μs/col] | N_urb=1000 [μs/col] | N_urb=10000 [μs/col] | Speedup @ N_urb=10000 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | 3943.9 | 60.64 | 14.85 | 8.99 | **534x** |

## 4. Pure-Fortran 90 Binary Export & Parity Check
- Exported architecture: `ConservingPhysicsHybridModel`
- Binary vs PyTorch max normalized error: `1.165e-04` (max abs: `5.142e-03`, state max abs: `6.104e-05`)
- Parity passed (`< 5e-5`): **FAIL**
