# BEP-BEM ML Emulator Benchmark Summary (`20261123_155827_large_200ep_physics_hybrid`)

**Run Configuration:** large_coupled (200 episodes x 5d, 1.5d spin-up, coupled=35%, dt=300s)
**Winning Stateful Architecture (selected by Val Rollout + Online PBL):** `PhysicsHybridModel`

## 1. Held-Out Test Open-Loop Rollout Comparison

| Model | Norm RMSE (95% CI) | H_can RMSE [W/m²] | Night H_can RMSE [W/m²] | T_s,urb RMSE [K] | Night T_s RMSE [K] | G_urb RMSE [W/m²] | C_AC RMSE [W/m²] | T_in RMSE [K] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Climatology** | 0.9455 [0.7003, 1.2298] | 277.03 | 190.48 | 12.157 | 10.873 | 241.32 | 6.79 | 6.095 |
| **InstantaneousMLP** | 0.8313 [0.5467, 1.1247] | 218.61 | 157.63 | 3.373 | 3.253 | 227.16 | 4.99 | 2.673 |
| **LaggedHGB** | 0.7814 [0.5016, 1.0878] | 225.42 | 152.22 | 2.549 | 2.273 | 202.96 | 4.40 | 2.397 |
| **HybridPhysicsGRU** | 0.8421 [0.5714, 1.1314] | 204.71 | 149.69 | 2.845 | 2.553 | 231.80 | 4.26 | 3.343 |
| **ReducedStateMLP** | 0.8535 [0.6060, 1.1416] | 219.71 | 168.33 | 3.666 | 3.163 | 237.65 | 3.62 | 4.181 |
| **PhysicsHybridModel** | 0.8219 [0.4516, 1.1819] | 213.31 | 218.01 | 2.791 | 2.472 | 248.36 | 3.65 | 3.366 |

## 2. Online Closed-Loop 1D Coupled PBL Column Benchmark (Summer Heatwave, LCZ 2)

| Model | Stable? | θ₀ RMSE [K] | θ₀ Bias [K] | Diurnal Amp Err [K] | PBL θ(z) RMSE [K] | T_s,urb RMSE [K] | Night T_s RMSE [K] | Cum. AC Bias [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **InstantaneousMLP** | YES | 0.478 | -0.384 | -0.312 | 0.422 | 1.385 | 1.768 | -0.83% |
| **HybridPhysicsGRU** | YES | 0.528 | -0.103 | +1.990 | 0.436 | 2.508 | 3.330 | +0.50% |
| **ReducedStateMLP** | YES | 0.197 | -0.143 | -0.034 | 0.194 | 1.982 | 2.716 | +6.36% |
| **PhysicsHybridModel** | YES | 0.340 | -0.004 | -1.004 | 0.328 | 1.994 | 2.698 | -2.09% |

## 3. CPU Tile-Batched Inference Latency (vs Python BEPBEM1D)
- Python `BepBem1DModel` single-column step time: **6.025 ms/col**

| Model | N_urb=1 [μs/col] | N_urb=100 [μs/col] | N_urb=1000 [μs/col] | N_urb=10000 [μs/col] | Speedup @ N_urb=10000 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **InstantaneousMLP** | 1372.2 | 20.49 | 4.67 | 1.58 | **3804x** |
| **HybridPhysicsGRU** | 1756.7 | 30.81 | 6.47 | 2.16 | **2791x** |
| **ReducedStateMLP** | 2448.4 | 40.41 | 6.57 | 2.36 | **2558x** |
| **PhysicsHybridModel** | 7085.2 | 93.63 | 20.91 | 8.50 | **708x** |

## 4. Pure-Fortran 90 Binary Export & Parity Check
- Exported architecture: `PhysicsHybridModel`
- Binary vs PyTorch max normalized error: `9.364e-05` (max abs: `3.510e-03`, state max abs: `6.104e-05`)
- Parity passed (`< 5e-5`): **FAIL**
