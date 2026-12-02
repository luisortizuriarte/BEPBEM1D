# BEP-BEM ML Emulator Benchmark Summary (`20261201_202030_conserving_v4_radfix`)

**Run Configuration:** large_coupled (200 episodes x 5d, 1.5d spin-up, coupled=35%, dt=300s)
**Winning Stateful Architecture (selected by Val Rollout + Online PBL):** `ConservingPhysicsHybridModel`

## 1. Held-Out Test Open-Loop Rollout Comparison

| Model | Norm RMSE (95% CI) | H_can RMSE [W/m²] | Night H_can RMSE [W/m²] | T_s,urb RMSE [K] | Night T_s RMSE [K] | G_urb RMSE [W/m²] | C_AC RMSE [W/m²] | T_in RMSE [K] | EB RMSE [W/m²] | COP Viol [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | 0.3329 [0.2406, 0.4212] | 55.73 | 53.22 | 1.016 | 1.133 | 61.30 | 4.99 | 4.491 | 0.00 | 0.0% |

## 2. Online Closed-Loop 1D Coupled PBL Column Benchmark (Summer Heatwave, LCZ 2)

| Model | Stable? | θ₀ RMSE [K] | θ₀ Bias [K] | Diurnal Amp Err [K] | PBL θ(z) RMSE [K] | T_s,urb RMSE [K] | Night T_s RMSE [K] | Cum. AC Bias [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | YES | 0.141 | +0.056 | +0.171 | 0.128 | 1.166 | 1.155 | -8.58% |

## 3. CPU Tile-Batched Inference Latency (vs Python BEPBEM1D)
- Python `BepBem1DModel` single-column step time: **3.420 ms/col**

| Model | N_urb=1 [μs/col] | N_urb=100 [μs/col] | N_urb=1000 [μs/col] | N_urb=10000 [μs/col] | Speedup @ N_urb=10000 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | 3657.0 | 45.11 | 8.82 | 5.67 | **603x** |

## 4. Pure-Fortran 90 Binary Export & Parity Check
- Exported architecture: `ConservingPhysicsHybridModel`
- Binary vs PyTorch max normalized error: `3.599e-04` (step-0: `9.540e-05`, max abs: `1.044e-02`, state max abs: `6.104e-05`)
- Parity passed: **FAIL**
