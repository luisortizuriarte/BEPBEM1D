# BEP-BEM ML Emulator Benchmark Summary

**Run Configuration:** full (80 episodes x 7d, 2d spin-up, dt=300s)
**Winning Stateful Architecture (selected by Val/Test Rollout + Online PBL):** `ReducedStateMLP`

## 1. Held-Out Test Open-Loop Rollout Comparison

| Model | Norm RMSE (95% CI) | H_can RMSE [W/m²] | Night H_can RMSE [W/m²] | T_s,urb RMSE [K] | Night T_s RMSE [K] | G_urb RMSE [W/m²] | C_AC RMSE [W/m²] | T_in RMSE [K] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Climatology** | 1.0494 [0.6180, 1.4882] | 311.85 | 183.54 | 15.610 | 13.922 | 298.44 | 9.61 | 10.814 |
| **InstantaneousMLP** | 0.8880 [0.4504, 1.3360] | 252.66 | 128.16 | 4.058 | 3.856 | 258.36 | 7.22 | 6.501 |
| **LaggedHGB** | 0.8334 [0.4373, 1.2436] | 234.46 | 128.03 | 3.628 | 2.987 | 256.78 | 8.83 | 6.331 |
| **HybridPhysicsGRU** | 0.9129 [0.4474, 1.3794] | 264.62 | 129.50 | 4.288 | 3.896 | 270.98 | 6.05 | 6.813 |
| **ReducedStateMLP** | 0.8829 [0.4241, 1.3389] | 235.40 | 142.33 | 3.934 | 3.760 | 228.40 | 5.97 | 6.558 |

## 2. Online Closed-Loop 1D Coupled PBL Column Benchmark (Summer Heatwave, LCZ 2)

| Model | Stable? | θ₀ RMSE [K] | θ₀ Bias [K] | Diurnal Amp Err [K] | PBL θ(z) RMSE [K] | T_s,urb RMSE [K] | Night T_s RMSE [K] | Cum. AC Bias [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **InstantaneousMLP** | YES | 2.047 | +1.678 | +3.372 | 1.914 | 3.077 | 3.656 | +7.07% |
| **HybridPhysicsGRU** | YES | 2.843 | +0.191 | +6.834 | 1.779 | 3.605 | 4.814 | +19.45% |
| **ReducedStateMLP** | YES | 1.529 | +1.185 | +2.423 | 1.447 | 3.902 | 4.694 | +11.69% |

## 3. CPU Tile-Batched Inference Latency (vs Python BEPBEM1D)
- Python `BepBem1DModel` single-column step time: **5.749 ms/col**

| Model | N_urb=1 [μs/col] | N_urb=100 [μs/col] | N_urb=1000 [μs/col] | N_urb=10000 [μs/col] | Speedup @ N_urb=10000 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **InstantaneousMLP** | 952.5 | 17.34 | 4.77 | 1.91 | **3004x** |
| **HybridPhysicsGRU** | 1111.7 | 34.79 | 5.36 | 2.13 | **2698x** |
| **ReducedStateMLP** | 1447.3 | 38.19 | 6.20 | 2.16 | **2660x** |

## 4. Pure-Fortran 90 Binary Export & Parity Check
- Exported architecture: `ReducedStateMLP`
- Binary vs PyTorch max normalized error: `4.089e-06` (max abs: `2.747e-04`, state max abs: `3.052e-05`)
- Parity passed (`< 1e-5`): **PASS**
