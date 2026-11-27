# BEP-BEM ML Emulator Benchmark Summary

**Run Configuration:** quick (42 episodes x 3d, 1d spin-up, dt=300s)
**Winning Stateful Architecture (selected by Val/Test Rollout + Online PBL):** `ReducedStateMLP`

## 1. Held-Out Test Open-Loop Rollout Comparison

| Model | Norm RMSE (95% CI) | H_can RMSE [W/m²] | Night H_can RMSE [W/m²] | T_s,urb RMSE [K] | Night T_s RMSE [K] | G_urb RMSE [W/m²] | C_AC RMSE [W/m²] | T_in RMSE [K] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Climatology** | 1.0597 [0.7796, 1.3418] | 394.35 | 219.39 | 22.988 | 20.939 | 383.83 | 12.15 | 5.716 |
| **InstantaneousMLP** | 0.6934 [0.3987, 0.9435] | 172.84 | 157.64 | 3.475 | 3.338 | 227.90 | 6.41 | 2.269 |
| **LaggedHGB** | 0.7453 [0.4024, 1.0194] | 136.54 | 55.64 | 2.980 | 1.485 | 399.45 | 5.47 | 0.932 |
| **HybridPhysicsGRU** | 0.7245 [0.4359, 0.9578] | 174.09 | 81.83 | 3.033 | 2.310 | 170.23 | 8.86 | 3.177 |
| **ReducedStateMLP** | 0.6925 [0.4137, 0.9421] | 135.51 | 89.92 | 2.682 | 2.161 | 167.51 | 10.22 | 2.990 |

## 2. Online Closed-Loop 1D Coupled PBL Column Benchmark (Summer Heatwave, LCZ 2)

| Model | Stable? | θ₀ RMSE [K] | θ₀ Bias [K] | Diurnal Amp Err [K] | PBL θ(z) RMSE [K] | T_s,urb RMSE [K] | Night T_s RMSE [K] | Cum. AC Bias [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **InstantaneousMLP** | YES | 2.371 | -2.245 | -0.180 | 1.589 | 4.250 | 2.620 | -57.95% |
| **HybridPhysicsGRU** | YES | 1.515 | -1.182 | +3.327 | 0.979 | 2.287 | 2.534 | -31.39% |
| **ReducedStateMLP** | YES | 0.910 | -0.570 | +2.424 | 0.629 | 2.851 | 3.715 | -47.25% |

## 3. CPU Tile-Batched Inference Latency (vs Python BEPBEM1D)
- Python `BepBem1DModel` single-column step time: **3.970 ms/col**

| Model | N_urb=1 [μs/col] | N_urb=100 [μs/col] | N_urb=1000 [μs/col] | N_urb=10000 [μs/col] | Speedup @ N_urb=10000 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **InstantaneousMLP** | 324.8 | 9.59 | 2.67 | 1.06 | **3756x** |
| **HybridPhysicsGRU** | 509.8 | 14.85 | 4.39 | 1.42 | **2795x** |
| **ReducedStateMLP** | 544.3 | 12.83 | 3.79 | 1.55 | **2561x** |

## 4. Pure-Fortran 90 Binary Export & Parity Check
- Exported architecture: `ReducedStateMLP`
- Binary vs PyTorch max normalized error: `4.674e-06` (max abs: `1.221e-04`, state max abs: `3.052e-05`)
- Parity passed (`< 1e-5`): **PASS**
