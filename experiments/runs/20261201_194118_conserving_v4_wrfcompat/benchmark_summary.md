# BEP-BEM ML Emulator Benchmark Summary (`20261201_194118_conserving_v4_wrfcompat`)

**Run Configuration:** large_coupled (200 episodes x 5d, 1.5d spin-up, coupled=35%, dt=300s)
**Winning Stateful Architecture (selected by Val Rollout + Online PBL):** `ConservingPhysicsHybridModel`

## 1. Held-Out Test Open-Loop Rollout Comparison

| Model | Norm RMSE (95% CI) | H_can RMSE [W/m²] | Night H_can RMSE [W/m²] | T_s,urb RMSE [K] | Night T_s RMSE [K] | G_urb RMSE [W/m²] | C_AC RMSE [W/m²] | T_in RMSE [K] | EB RMSE [W/m²] | COP Viol [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | 0.2839 [0.2063, 0.3654] | 36.07 | 37.02 | 0.807 | 0.910 | 42.24 | 4.24 | 3.820 | 0.00 | 0.0% |

## 2. Online Closed-Loop 1D Coupled PBL Column Benchmark (Summer Heatwave, LCZ 2)

| Model | Stable? | θ₀ RMSE [K] | θ₀ Bias [K] | Diurnal Amp Err [K] | PBL θ(z) RMSE [K] | T_s,urb RMSE [K] | Night T_s RMSE [K] | Cum. AC Bias [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | YES | 0.072 | -0.021 | -0.158 | 0.066 | 0.503 | 0.529 | +0.54% |

## 3. CPU Tile-Batched Inference Latency (vs Python BEPBEM1D)
- Python `BepBem1DModel` single-column step time: **3.415 ms/col**

| Model | N_urb=1 [μs/col] | N_urb=100 [μs/col] | N_urb=1000 [μs/col] | N_urb=10000 [μs/col] | Speedup @ N_urb=10000 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | 3660.0 | 44.72 | 8.76 | 5.88 | **581x** |

## 4. Pure-Fortran 90 Binary Export & Parity Check
- Exported architecture: `ConservingPhysicsHybridModel`
- Binary vs PyTorch max normalized error: `3.304e-04` (step-0: `4.517e-05`, max abs: `5.581e-03`, state max abs: `1.221e-04`)
- Parity passed: **PASS**
