# BEP-BEM ML Emulator Benchmark Summary (`20261127_005103_conserving_v3_opt1_3`)

**Run Configuration:** large_coupled (200 episodes x 5d, 1.5d spin-up, coupled=35%, dt=300s)
**Winning Stateful Architecture (selected by Val Rollout + Online PBL):** `ConservingPhysicsHybridModel`

## 1. Held-Out Test Open-Loop Rollout Comparison

| Model | Norm RMSE (95% CI) | H_can RMSE [W/m²] | Night H_can RMSE [W/m²] | T_s,urb RMSE [K] | Night T_s RMSE [K] | G_urb RMSE [W/m²] | C_AC RMSE [W/m²] | T_in RMSE [K] | EB RMSE [W/m²] | COP Viol [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | 0.3721 [0.2116, 0.5547] | 26.51 | 19.73 | 1.283 | 1.309 | 28.65 | 2.77 | 2.817 | 0.00 | 0.0% |

## 2. Online Closed-Loop 1D Coupled PBL Column Benchmark (Summer Heatwave, LCZ 2)

| Model | Stable? | θ₀ RMSE [K] | θ₀ Bias [K] | Diurnal Amp Err [K] | PBL θ(z) RMSE [K] | T_s,urb RMSE [K] | Night T_s RMSE [K] | Cum. AC Bias [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | YES | 0.170 | -0.139 | +0.202 | 0.157 | 0.448 | 0.215 | -1.99% |

## 3. CPU Tile-Batched Inference Latency (vs Python BEPBEM1D)
- Python `BepBem1DModel` single-column step time: **3.934 ms/col**

| Model | N_urb=1 [μs/col] | N_urb=100 [μs/col] | N_urb=1000 [μs/col] | N_urb=10000 [μs/col] | Speedup @ N_urb=10000 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ConservingPhysicsHybridModel** | 4845.6 | 82.47 | 14.88 | 8.58 | **459x** |

## 4. Pure-Fortran 90 Binary Export & Parity Check
- Exported architecture: `ConservingPhysicsHybridModel`
- Binary vs PyTorch max normalized error: `5.522e-04` (step-0: `2.679e-05`, max abs: `1.030e-02`, state max abs: `6.104e-05`)
- Parity passed: **PASS**
