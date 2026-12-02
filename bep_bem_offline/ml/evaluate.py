"""
Comprehensive offline, slice-based, closed-loop 1D PBL, and CPU latency
evaluation suite for BEP-BEM ML emulators.
"""

import os
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..model import BepBem1DModel
from ..parameters import UrbanParameters
from ..pbl_column import PBLColumn1D
from .schema import (
    NZ_CANOPY,
    DZ_U,
    DT_URB_DEFAULT,
    SLICE_STATIC_PB,
    IDX_STATIC_PLAN_FRAC,
    SLICE_DYN_U,
    SLICE_DYN_V,
    SLICE_DYN_PT,
    SLICE_DYN_RHO,
    IDX_DYN_SWDDIR,
    IDX_DYN_SWDDIF,
    IDX_DYN_RAINBL,
    SLICE_OUT_BT,
    SLICE_OUT_BQ,
    SLICE_OUT_BAC,
    IDX_OUT_RS_ABS,
    IDX_OUT_RL_UP,
    IDX_OUT_GRDFLX,
    IDX_OUT_TS_URB,
    IDX_OUT_CM_AC,
    IDX_OUT_T_IN,
)
from .data_gen import generate_synoptic_forcing
from .conservation import audit_conservation_metrics
from .models import (
    HybridPhysicsGRU,
    ReducedStateMLP,
    PhysicsHybridModel,
    ConservingPhysicsHybridModel,
    HybridBEPBEMEmulator,
    ReducedStateBEPBEMEmulator,
    InstantaneousBEPBEMEmulator,
)


def compute_column_fluxes_np(y, x_static, x_dyn):
    """Computes column-integrated H_can, LE_can, and H_ac [W/m^2] from canonical arrays."""
    cp_u = 1004.0
    latent = 2.45e+06
    pb = x_static[:, None, SLICE_STATIC_PB]
    plan_frac = x_static[:, None, IDX_STATIC_PLAN_FRAC:IDX_STATIC_PLAN_FRAC + 1]
    vl = 1.0 - pb * plan_frac
    rho = x_dyn[:, :, SLICE_DYN_RHO]
    vol_wt = rho * vl * DZ_U
    h_can = np.sum(y[:, :, SLICE_OUT_BT] * vol_wt * cp_u, axis=-1)
    le_can = np.sum(y[:, :, SLICE_OUT_BQ] * vol_wt * latent, axis=-1)
    h_ac = np.sum(y[:, :, SLICE_OUT_BAC] * vol_wt * cp_u, axis=-1)
    return h_can, le_can, h_ac


def _r2_score(y_true, y_pred):
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot < 1.0e-18:
        return 1.0 if ss_res < 1.0e-18 else 0.0
    return float(1.0 - ss_res / ss_tot)


def _episode_bootstrap_ci(ep_sq_errs, n_boot=400, seed=123):
    """Computes 95% bootstrap CI of RMSE by resampling episodes (preserving autocorrelation)."""
    rng = np.random.default_rng(seed)
    n_ep = len(ep_sq_errs)
    if n_ep <= 1:
        val = float(np.sqrt(np.mean(ep_sq_errs)))
        return val, val
    idx = rng.integers(0, n_ep, size=(n_boot, n_ep))
    boot_rmse = np.sqrt(np.mean(ep_sq_errs[idx], axis=1))
    return float(np.percentile(boot_rmse, 2.5)), float(np.percentile(boot_rmse, 97.5))


@torch.no_grad()
def predict_neural_split(model, split_data, scaler):
    """Runs full-episode open-loop inference for any PyTorch model on a dataset split."""
    model.eval()
    xs_raw = torch.as_tensor(split_data["x_static"], dtype=torch.float32)
    xd_raw = torch.as_tensor(split_data["x_dyn"], dtype=torch.float32)
    xs_norm = torch.as_tensor(scaler.transform_static(split_data["x_static"]), dtype=torch.float32)
    xd_norm = torch.as_tensor(scaler.transform_dyn(split_data["x_dyn"]), dtype=torch.float32)

    if isinstance(model, HybridPhysicsGRU):
        y_pred, _ = model.forward_sequence(xs_norm, xd_norm, xs_raw, xd_raw)
    elif isinstance(model, (ReducedStateMLP, PhysicsHybridModel, ConservingPhysicsHybridModel)):
        y_pred, _ = model.forward_sequence(xs_norm, xd_norm, xs_raw, xd_raw, s0_phys=None)
    else:
        y_pred = model.forward_sequence(xs_norm, xd_norm, xs_raw, xd_raw)
    return y_pred.cpu().numpy().astype(np.float64)


def evaluate_open_loop_metrics(y_pred, split_data, scaler, include_ac_latent=False):
    """
    Computes aggregate offline open-loop rollout metrics and 95% episode-level
    bootstrap confidence intervals.
    """
    y_true = split_data["y"].astype(np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    xs = split_data["x_static"].astype(np.float64)
    xd = split_data["x_dyn"].astype(np.float64)
    y_std = scaler.stats["y_std"]

    # Overall standardized RMSE across all 52 outputs
    norm_sq = ((y_p - y_true) / y_std[None, None, :]) ** 2
    norm_rmse = float(np.sqrt(np.mean(norm_sq)))
    ep_norm_mse = np.mean(norm_sq, axis=(1, 2))
    norm_ci = _episode_bootstrap_ci(ep_norm_mse)

    h_t, le_t, hac_t = compute_column_fluxes_np(y_true, xs, xd)
    h_p, le_p, hac_p = compute_column_fluxes_np(y_p, xs, xd)

    def _scalar_stats(true_arr, pred_arr):
        err = pred_arr - true_arr
        sq = err ** 2
        rmse = float(np.sqrt(np.mean(sq)))
        mae = float(np.mean(np.abs(err)))
        bias = float(np.mean(err))
        r2 = _r2_score(true_arr, pred_arr)
        ci_lo, ci_hi = _episode_bootstrap_ci(np.mean(sq, axis=1))
        return {
            "rmse": rmse, "mae": mae, "bias": bias, "r2": r2,
            "ci95_lo": ci_lo, "ci95_hi": ci_hi,
        }

    # Nighttime subset (sw_tot <= 10 W/m^2) where thermal inertia dominates
    sw_tot = xd[:, :, IDX_DYN_SWDDIR] + xd[:, :, IDX_DYN_SWDDIF]
    night_mask = sw_tot <= 10.0
    night_h_rmse = float(np.sqrt(np.mean((h_p[night_mask] - h_t[night_mask]) ** 2))) if np.any(night_mask) else 0.0
    night_ts_rmse = (
        float(np.sqrt(np.mean((y_p[:, :, IDX_OUT_TS_URB][night_mask] - y_true[:, :, IDX_OUT_TS_URB][night_mask]) ** 2)))
        if np.any(night_mask) else 0.0
    )

    conservation = audit_conservation_metrics(
        y_p, split_data, y_ref=y_true, include_ac_latent=include_ac_latent
    )
    return {
        "norm_rmse": norm_rmse,
        "norm_rmse_ci95": list(norm_ci),
        "H_can_Wm2": _scalar_stats(h_t, h_p),
        "LE_can_Wm2": _scalar_stats(le_t, le_p),
        "H_ac_Wm2": _scalar_stats(hac_t, hac_p),
        "rs_abs_Wm2": _scalar_stats(y_true[:, :, IDX_OUT_RS_ABS], y_p[:, :, IDX_OUT_RS_ABS]),
        "rl_up_Wm2": _scalar_stats(y_true[:, :, IDX_OUT_RL_UP], y_p[:, :, IDX_OUT_RL_UP]),
        "grdflx_Wm2": _scalar_stats(y_true[:, :, IDX_OUT_GRDFLX], y_p[:, :, IDX_OUT_GRDFLX]),
        "ts_urb_K": _scalar_stats(y_true[:, :, IDX_OUT_TS_URB], y_p[:, :, IDX_OUT_TS_URB]),
        "cm_ac_Wm2": _scalar_stats(y_true[:, :, IDX_OUT_CM_AC], y_p[:, :, IDX_OUT_CM_AC]),
        "t_indoor_K": _scalar_stats(y_true[:, :, IDX_OUT_T_IN], y_p[:, :, IDX_OUT_T_IN]),
        "night_H_can_rmse": night_h_rmse,
        "night_ts_urb_rmse": night_ts_rmse,
        "conservation": conservation,
    }


def evaluate_slices(y_pred, split_data):
    """
    Slice-based error analysis across atmospheric regimes, diurnal phases, wind
    speeds, rainfall, LCZ classes, and vertical canopy levels.
    """
    y_true = split_data["y"].astype(np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    xs = split_data["x_static"].astype(np.float64)
    xd = split_data["x_dyn"].astype(np.float64)

    h_t, _, _ = compute_column_fluxes_np(y_true, xs, xd)
    h_p, _, _ = compute_column_fluxes_np(y_p, xs, xd)
    ts_t, ts_p = y_true[:, :, IDX_OUT_TS_URB], y_p[:, :, IDX_OUT_TS_URB]
    g_t, g_p = y_true[:, :, IDX_OUT_GRDFLX], y_p[:, :, IDX_OUT_GRDFLX]
    cm_t, cm_p = y_true[:, :, IDX_OUT_CM_AC], y_p[:, :, IDX_OUT_CM_AC]

    sw_tot = xd[:, :, IDX_DYN_SWDDIR] + xd[:, :, IDX_DYN_SWDDIF]
    pt0 = xd[:, :, SLICE_DYN_PT.start]
    wind0 = np.sqrt(xd[:, :, SLICE_DYN_U.start] ** 2 + xd[:, :, SLICE_DYN_V.start] ** 2)
    rain = xd[:, :, IDX_DYN_RAINBL]

    slice_masks = {
        "day": sw_tot > 10.0,
        "night": sw_tot <= 10.0,
        "hot (>305K)": pt0 > 305.0,
        "cold (<280K)": pt0 < 280.0,
        "dry": rain <= 0.0,
        "rain": rain > 0.0,
        "low_wind (<2m/s)": wind0 < 2.0,
        "high_wind (>5m/s)": wind0 >= 5.0,
    }

    slices = {}
    for name, mask in slice_masks.items():
        n = int(np.sum(mask))
        if n == 0:
            slices[name] = {"count": 0, "H_can_rmse": None, "ts_urb_rmse": None, "grdflx_rmse": None, "cm_ac_rmse": None}
            continue
        slices[name] = {
            "count": n,
            "H_can_rmse": float(np.sqrt(np.mean((h_p[mask] - h_t[mask]) ** 2))),
            "ts_urb_rmse": float(np.sqrt(np.mean((ts_p[mask] - ts_t[mask]) ** 2))),
            "grdflx_rmse": float(np.sqrt(np.mean((g_p[mask] - g_t[mask]) ** 2))),
            "cm_ac_rmse": float(np.sqrt(np.mean((cm_p[mask] - cm_t[mask]) ** 2))),
        }

    # Per-LCZ class metrics
    per_lcz = {}
    lcz_ids = [int(m["lcz_id"]) for m in split_data["metadata"]]
    for lcz in sorted(set(lcz_ids)):
        idx = [i for i, cid in enumerate(lcz_ids) if cid == lcz]
        per_lcz[f"LCZ_{lcz}"] = {
            "n_episodes": len(idx),
            "H_can_rmse": float(np.sqrt(np.mean((h_p[idx] - h_t[idx]) ** 2))),
            "ts_urb_rmse": float(np.sqrt(np.mean((ts_p[idx] - ts_t[idx]) ** 2))),
            "cm_ac_rmse": float(np.sqrt(np.mean((cm_p[idx] - cm_t[idx]) ** 2))),
        }

    # Per-level b_t RMSE [K/s]
    bt_level_rmse = np.sqrt(np.mean((y_p[:, :, SLICE_OUT_BT] - y_true[:, :, SLICE_OUT_BT]) ** 2, axis=(0, 1)))

    return {
        "regimes": slices,
        "per_lcz": per_lcz,
        "bt_level_rmse": bt_level_rmse.tolist(),
    }


def run_coupled_pbl_benchmark(
    models_dict,
    scaler,
    lcz_category=2,
    regime="summer_heatwave",
    n_days=7,
    spinup_days=1,
    dt=DT_URB_DEFAULT,
    seed=2026,
):
    """
    Runs closed-loop online multi-day simulations inside PBLColumn1D comparing
    exact physics BepBem1DModel against each wrapped neural emulator.

    Parameters:
        models_dict: dict mapping model_name -> trained PyTorch model
                     (InstantaneousMLP, HybridPhysicsGRU, or ReducedStateMLP).
    Returns:
        (metrics_by_model, trajectories_by_model)
    """
    rng = np.random.default_rng(seed)
    n_steps = int(round(n_days * 86400.0 / dt))
    spinup_steps = int(round(spinup_days * 86400.0 / dt))
    total_steps = spinup_steps + n_steps

    forcing = generate_synoptic_forcing(total_steps, dt=dt, regime=regime, rng=rng)
    params = UrbanParameters(urban_category=lcz_category, use_lcz=True)
    t_init = float(forcing["pt"][0, 0])
    q_init = float(forcing["q"][0, 0])
    u_init = float(forcing["u"][0, -1])
    v_init = float(forcing["v"][0, -1])

    def _make_backend(name, ml_mod):
        if name == "BEP-BEM (Truth)":
            return BepBem1DModel(initial_temp=t_init, initial_humidity=q_init, params=params)
        if isinstance(ml_mod, HybridPhysicsGRU):
            return HybridBEPBEMEmulator(ml_mod, scaler, params, initial_temp=t_init, initial_humidity=q_init)
        if isinstance(ml_mod, (ReducedStateMLP, PhysicsHybridModel, ConservingPhysicsHybridModel)):
            return ReducedStateBEPBEMEmulator(ml_mod, scaler, params, initial_temp=t_init, initial_humidity=q_init)
        return InstantaneousBEPBEMEmulator(ml_mod, scaler, params, initial_temp=t_init, initial_humidity=q_init)

    all_entries = [("BEP-BEM (Truth)", None)] + list(models_dict.items())
    trajs = {}

    for name, ml_mod in all_entries:
        backend = _make_backend(name, ml_mod)
        col = PBLColumn1D(
            backend, initial_theta=t_init, initial_q=q_init,
            initial_u=u_init, initial_v=v_init, p_sfc=float(forcing["p"][0, 0]),
        )

        th_bot = np.zeros(n_steps, dtype=np.float64)
        ts_urb = np.zeros(n_steps, dtype=np.float64)
        cm_ac = np.zeros(n_steps, dtype=np.float64)
        rl_up = np.zeros(n_steps, dtype=np.float64)
        grdflx = np.zeros(n_steps, dtype=np.float64)
        th_prof_hist = np.zeros((n_steps, col.nz), dtype=np.float64)
        u_prof_hist = np.zeros((n_steps, col.nz), dtype=np.float64)
        blew_up = False

        for t in range(total_steps):
            out = col.step(
                dt=dt,
                hour=float(forcing["hour"][t]),
                swdown=float(forcing["swdown"][t]),
                glw=float(forcing["glw"][t]),
                solar_zenith=float(forcing["zenith"][t]),
                solar_azimuth=float(forcing["azimuth"][t]),
                theta_syn=float(forcing["theta_syn"][t]),
                q_syn=float(forcing["q_syn"][t]),
                u_g=float(forcing["u_g"][t]),
                v_g=float(forcing["v_g"][t]),
                rainbl=float(forcing["rainbl"][t]),
                swddir=float(forcing["swddir"][t]),
                swddif=float(forcing["swddif"][t]),
            )
            if not np.all(np.isfinite(col.theta)) or float(np.max(np.abs(col.theta - 295.0))) > 120.0:
                blew_up = True
            if t >= spinup_steps:
                k = t - spinup_steps
                th_bot[k] = out["theta_bot"]
                ts_urb[k] = out["ts_urb"]
                cm_ac[k] = out["cm_ac_urb"]
                rl_up[k] = out["rl_up"]
                grdflx[k] = out["grdflx_urb"]
                th_prof_hist[k] = col.theta
                u_prof_hist[k] = np.sqrt(col.u ** 2 + col.v ** 2)

        trajs[name] = {
            "time_hr": np.arange(n_steps, dtype=np.float64) * (dt / 3600.0),
            "z_mid": col.z_mid.copy(),
            "swdown": forcing["swdown"][spinup_steps:].copy(),
            "theta_bot": th_bot,
            "ts_urb": ts_urb,
            "cm_ac": cm_ac,
            "rl_up": rl_up,
            "grdflx": grdflx,
            "theta_prof": th_prof_hist,
            "wind_prof": u_prof_hist,
            "stable": not blew_up,
        }

    ref = trajs["BEP-BEM (Truth)"]
    low_pbl = ref["z_mid"] <= 500.0
    night = ref["swdown"] <= 10.0
    ref_amp = float(np.max(ref["theta_bot"]) - np.min(ref["theta_bot"]))
    ref_cum_ac = float(np.sum(ref["cm_ac"]) * dt / 3600.0)  # Wh/m^2

    metrics = {}
    for name, tr in trajs.items():
        if name == "BEP-BEM (Truth)":
            continue
        th_err = tr["theta_bot"] - ref["theta_bot"]
        amp = float(np.max(tr["theta_bot"]) - np.min(tr["theta_bot"]))
        cum_ac = float(np.sum(tr["cm_ac"]) * dt / 3600.0)
        ac_rel_bias = 100.0 * (cum_ac - ref_cum_ac) / max(ref_cum_ac, 1.0)
        max_abs_th = float(np.max(np.abs(th_err)))
        metrics[name] = {
            "stable": bool(tr["stable"] and max_abs_th < 15.0),
            "theta_bot_rmse_K": float(np.sqrt(np.mean(th_err ** 2))),
            "theta_bot_bias_K": float(np.mean(th_err)),
            "theta_bot_max_err_K": max_abs_th,
            "diurnal_amp_err_K": float(amp - ref_amp),
            "pbl_theta_rmse_K": float(np.sqrt(np.mean((tr["theta_prof"][:, low_pbl] - ref["theta_prof"][:, low_pbl]) ** 2))),
            "pbl_wind_rmse_ms": float(np.sqrt(np.mean((tr["wind_prof"][:, low_pbl] - ref["wind_prof"][:, low_pbl]) ** 2))),
            "ts_urb_rmse_K": float(np.sqrt(np.mean((tr["ts_urb"] - ref["ts_urb"]) ** 2))),
            "night_ts_urb_rmse_K": float(np.sqrt(np.mean((tr["ts_urb"][night] - ref["ts_urb"][night]) ** 2))) if np.any(night) else 0.0,
            "cum_ac_Wh_m2": cum_ac,
            "ref_cum_ac_Wh_m2": ref_cum_ac,
            "cum_ac_bias_pct": float(ac_rel_bias),
        }

    return metrics, trajs


def benchmark_cpu_latency(models_dict, scaler, batch_sizes=(1, 100, 1000, 10000), n_iters=20):
    """
    Measures per-step CPU latency (ms) and projected speedup vs Python BepBem1DModel
    for single-column and WRF-like tile-batched inference.
    """
    # 1. Measure Python BepBem1DModel single-column step time
    params = UrbanParameters(urban_category=2, use_lcz=True)
    phys = BepBem1DModel(initial_temp=295.0, initial_humidity=0.008, params=params)
    u = np.full(NZ_CANOPY, 3.0)
    v = np.zeros(NZ_CANOPY)
    pt = np.full(NZ_CANOPY, 297.0)
    q = np.full(NZ_CANOPY, 0.008)
    rho = np.full(NZ_CANOPY, 1.18)
    p = np.full(NZ_CANOPY, 101300.0)
    # Warmup
    phys.step(300.0, 12.0, u, v, pt, q, rho, p, 700.0, 380.0, 0.4, 2.5, is_potential_temp=True)
    t0 = time.perf_counter()
    n_phys_iters = 40
    for _ in range(n_phys_iters):
        phys.step(300.0, 12.0, u, v, pt, q, rho, p, 700.0, 380.0, 0.4, 2.5, is_potential_temp=True)
        phys.get_wrf_coefficients(pt, q, rho, u_air=u, v_air=v, p_air=p, n_levels=NZ_CANOPY)
        phys.get_surface_diagnostics()
    phys_ms_per_col = 1000.0 * (time.perf_counter() - t0) / n_phys_iters

    results = {"bep_bem_python_ms_per_col": phys_ms_per_col, "models": {}}

    for name, ml_mod in models_dict.items():
        ml_mod.eval()
        lat_map = {}
        for bs in batch_sizes:
            xs_r = torch.zeros((bs, len(scaler.stats["x_static_mean"])), dtype=torch.float32)
            xs_r[:, 0:4] = torch.tensor([20.0, 20.0, 0.5, 0.5])
            xs_r[:, 9:24] = 0.0
            xs_r[:, 12] = 1.0
            xs_r[:, 24:28] = 1.0
            xs_r[:, 48:51] = 0.9
            xd_r = torch.zeros((bs, len(scaler.stats["x_dyn_mean"])), dtype=torch.float32)
            xd_r[:, IDX_DYN_SWDDIR] = 500.0
            xs_n = torch.zeros_like(xs_r)
            xd_n = torch.zeros_like(xd_r)

            with torch.no_grad():
                if isinstance(ml_mod, HybridPhysicsGRU):
                    e_s = ml_mod.encode_static(xs_n)
                    h = ml_mod.initial_hidden(xs_n, xd_n)
                    # Warmup
                    _, h = ml_mod.step_cell(e_s, xd_n, h, xs_r, xd_r)
                    t_start = time.perf_counter()
                    for _ in range(n_iters):
                        _, h = ml_mod.step_cell(e_s, xd_n, h, xs_r, xd_r)
                    elapsed_ms = 1000.0 * (time.perf_counter() - t_start) / n_iters
                elif isinstance(ml_mod, (ReducedStateMLP, PhysicsHybridModel, ConservingPhysicsHybridModel)):
                    s = ml_mod.initial_state(xs_n, xd_n)
                    _, s = ml_mod.step_cell(xs_n, xd_n, s, xs_r, xd_r)
                    t_start = time.perf_counter()
                    for _ in range(n_iters):
                        _, s = ml_mod.step_cell(xs_n, xd_n, s, xs_r, xd_r)
                    elapsed_ms = 1000.0 * (time.perf_counter() - t_start) / n_iters
                else:
                    _ = ml_mod(xs_n, xd_n, xs_r, xd_r)
                    t_start = time.perf_counter()
                    for _ in range(n_iters):
                        _ = ml_mod(xs_n, xd_n, xs_r, xd_r)
                    elapsed_ms = 1000.0 * (time.perf_counter() - t_start) / n_iters

            lat_map[str(bs)] = {
                "batch_ms": float(elapsed_ms),
                "us_per_col": float(1000.0 * elapsed_ms / bs),
                "speedup_vs_python_bep_bem": float((phys_ms_per_col * bs) / max(elapsed_ms, 1.0e-9)),
            }
        results["models"][name] = lat_map
    return results


def generate_evaluation_plots(
    offline_metrics,
    slice_results,
    online_trajs,
    histories,
    latency_results,
    out_dir,
):
    """Generates and saves diagnostic comparison plots into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    saved = []

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # 1. Offline model comparison bar chart + slice error heatmap
    model_names = list(offline_metrics.keys())
    colors = ["#8d99ae", "#ef476f", "#f78c6b", "#118ab2", "#06d6a0", "#7b2cbf"][:len(model_names)]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160)
    metric_specs = [
        ("H_can_Wm2", "Canopy Sensible Heat H_can RMSE [W/m²]"),
        ("ts_urb_K", "Urban Skin Temperature T_s RMSE [K]"),
        ("grdflx_Wm2", "Urban Storage Flux G_urb RMSE [W/m²]"),
        ("cm_ac_Wm2", "AC Electricity C_AC RMSE [W/m²]"),
    ]
    x = np.arange(len(model_names))
    for ax, (key, title) in zip(axes.ravel(), metric_specs):
        vals = [offline_metrics[m][key]["rmse"] for m in model_names]
        lo = [max(0.0, offline_metrics[m][key]["rmse"] - offline_metrics[m][key]["ci95_lo"]) for m in model_names]
        hi = [max(0.0, offline_metrics[m][key]["ci95_hi"] - offline_metrics[m][key]["rmse"]) for m in model_names]
        bars = ax.bar(x, vals, yerr=[lo, hi], capsize=4, color=colors, alpha=0.9, edgecolor="none")
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=18, ha="right")
        ax.set_title(title, fontweight="bold")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle("Held-Out Test Open-Loop Rollout Comparison (with 95% Episode Bootstrap CIs)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p1 = os.path.join(out_dir, "model_comparison_summary.png")
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Closed-loop 1D PBL coupled trajectories
    if online_trajs and "BEP-BEM (Truth)" in online_trajs:
        ref = online_trajs["BEP-BEM (Truth)"]
        t_days = ref["time_hr"] / 24.0
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), dpi=160)

        style_map = {
            "BEP-BEM (Truth)": ("#1d3557", "-", 2.2),
            "InstantaneousMLP": ("#ef476f", "--", 1.4),
            "HybridPhysicsGRU": ("#118ab2", "-", 1.6),
            "ReducedStateMLP": ("#06d6a0", "-.", 1.6),
            "PhysicsHybridModel": ("#7b2cbf", "-", 1.9),
            "ConservingPhysicsHybridModel": ("#2a9d8f", "-", 2.1),
        }

        for name, tr in online_trajs.items():
            col_c, ls, lw = style_map.get(name, ("#555555", "-", 1.4))
            axes[0, 0].plot(t_days, tr["theta_bot"] - 273.15, label=name, color=col_c, linestyle=ls, linewidth=lw)
            axes[0, 1].plot(t_days, tr["ts_urb"] - 273.15, label=name, color=col_c, linestyle=ls, linewidth=lw)
            axes[1, 0].plot(t_days, tr["cm_ac"], label=name, color=col_c, linestyle=ls, linewidth=lw)
            if name != "BEP-BEM (Truth)":
                low_mask = tr["z_mid"] <= 500.0
                prof_rmse = np.sqrt(np.mean((tr["theta_prof"][:, low_mask] - ref["theta_prof"][:, low_mask]) ** 2, axis=0))
                axes[1, 1].plot(prof_rmse, tr["z_mid"][low_mask], label=name, color=col_c, linestyle=ls, linewidth=lw)

        axes[0, 0].set_title("Canyon-Bottom Potential Temp θ₀ [°C]", fontweight="bold")
        axes[0, 0].set_xlabel("Time [days]")
        axes[0, 0].legend(frameon=False, fontsize=8.5)
        axes[0, 1].set_title("Urban Radiative Skin Temp T_s,urb [°C]", fontweight="bold")
        axes[0, 1].set_xlabel("Time [days]")
        axes[1, 0].set_title("AC Electrical Consumption C_AC [W/m²]", fontweight="bold")
        axes[1, 0].set_xlabel("Time [days]")
        axes[1, 1].set_title("Vertical PBL θ(z) RMSE Profile (0–500 m)", fontweight="bold")
        axes[1, 1].set_xlabel("RMSE [K]")
        axes[1, 1].set_ylabel("Height z [m]")
        axes[1, 1].legend(frameon=False, fontsize=8.5)

        fig.suptitle("Online Closed-Loop 1D Coupled PBL Column Benchmark (BEP-BEM vs ML Emulators)", fontsize=13, fontweight="bold")
        fig.tight_layout()
        p2 = os.path.join(out_dir, "online_pbl_rollout.png")
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        saved.append(p2)

    # 3. Training rollout validation curves + slice breakdown + CPU speedup
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)

    # (a) Validation rollout RMSE curves
    for name, hist in histories.items():
        if hist and "val_rmse" in hist:
            axes[0].plot(hist["val_rmse"], label=name, linewidth=1.8)
    axes[0].set_title("Validation Rollout Norm-RMSE", fontweight="bold")
    axes[0].set_xlabel("Epoch (across curriculum stages)")
    axes[0].set_ylabel("Normalized RMSE")
    axes[0].legend(frameon=False, fontsize=8.5)

    # (b) Slice comparison (Day vs Night vs Hot vs Cold vs Rain) for winning candidates vs InstantaneousMLP
    slice_keys = ["day", "night", "hot (>305K)", "cold (<280K)", "rain"]
    plot_models = [
        m for m in (
            "InstantaneousMLP",
            "HybridPhysicsGRU",
            "ReducedStateMLP",
            "PhysicsHybridModel",
            "ConservingPhysicsHybridModel",
        )
        if m in slice_results
    ]
    valid_slices = [sk for sk in slice_keys if any(slice_results[m]["regimes"][sk]["count"] > 0 for m in plot_models)]
    if plot_models and valid_slices:
        sx = np.arange(len(valid_slices))
        w = 0.78 / len(plot_models)
        for i, m in enumerate(plot_models):
            vals = [slice_results[m]["regimes"][sk]["H_can_rmse"] or 0.0 for sk in valid_slices]
            axes[1].bar(sx + (i - 0.5 * (len(plot_models) - 1)) * w, vals, width=w, label=m, alpha=0.9)
        axes[1].set_xticks(sx)
        axes[1].set_xticklabels(valid_slices, rotation=20, ha="right")
        axes[1].set_title("Slice H_can RMSE [W/m²]", fontweight="bold")
        axes[1].legend(frameon=False, fontsize=8)

    # (c) Tile-batched CPU speedup vs Python BEP-BEM
    if latency_results and "models" in latency_results:
        bs_list = [1, 100, 1000, 10000]
        for m, lmap in latency_results["models"].items():
            sp = [lmap[str(b)]["speedup_vs_python_bep_bem"] for b in bs_list if str(b) in lmap]
            bs_avail = [b for b in bs_list if str(b) in lmap]
            axes[2].plot(bs_avail, sp, marker="o", linewidth=2.0, label=m)
        axes[2].set_xscale("log")
        axes[2].set_yscale("log")
        axes[2].set_title("CPU Tile-Batched Speedup vs BEPBEM1D", fontweight="bold")
        axes[2].set_xlabel("Urban Tile Batch Size N_urb")
        axes[2].set_ylabel("Speedup Factor (×)")
        axes[2].legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    p3 = os.path.join(out_dir, "training_slices_latency.png")
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    return saved
