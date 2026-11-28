# NYC 3D WRF v4.7.1 Twin Experiment Timing Catalog

- **Updated (UTC):** `2026-11-28T02:07:26Z`
- **Simulation Window:** `2018-05-22_00:00:00` → `2018-06-07_00:00:00` (16 days = 48 h spin-up + 14-day evaluation)
- **Domains:** `d01` 12.5 km (`dt=40 s`), `d02` 2.5 km (`dt=8 s`), `d03` 500 m NYC (`dt=1.6 s`, `sf_urban_physics=3`, `use_wudapt_lcz=1`, hourly history)
- **Resources:** `60` MPI ranks on `1` exclusive AMD node (`64` alloc CPUs, `partition=normal`) (`ppr:30:socket --bind-to core`), identical for both runs

| Run | `use_bep_bem_ml` (d03) | Slurm Job | Node | State | Last Sim Time | Wall [s] | `d03` Steps | `d03` Mean [s] | `d03` Med [s] | `d01` Mean [s] | Complete |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `nyc_twin_baseline` | `0` | `3947623` | `amd019` | `RUNNING` | `2018-05-22_09:58:00` | `7409.0` | `22425` | `0.305127` | `0.30488` | `8.229122` | `False` |
| `nyc_twin_ml` | `1` | `3947624` | `amd020` | `FAILED` | `2018-05-22_09:46:00` | `2465.416` | `21975` | `0.086256` | `0.08444` | `2.769131` | `False` |

## Side-by-Side Speedup Summary
- **d01_mean_step_speedup:** `2.9717`
- **d01_median_step_speedup:** `2.9797`
- **d03_mean_step_speedup:** `3.5375`
- **d03_median_step_speedup:** `3.6106`
