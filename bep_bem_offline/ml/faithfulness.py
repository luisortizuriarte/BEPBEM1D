"""
Physical faithfulness & out-of-distribution audit suite for BEP-BEM ML emulators.

Evaluates whether a trained emulator genuinely behaves like `BepBem1DModel`
rather than merely minimizing aggregate open-loop RMSE:
  1. Internal parameter saturation & physics-vs-residual share (`diag1_params_residuals`)
  2. Counterfactual urban intervention sensitivities (`diag2_interventions`)
  3. Multi-LCZ x multi-regime 5-day closed-loop 1D PBL matrix (`diag3_multi_pbl`)
  4. Out-of-distribution +5 K extreme heatwave stress test (`diag4_ood_warming`)
"""

import copy
import datetime as dt_mod
import numpy as np
import torch
import torch.nn.functional as F

from ..model import BepBem1DModel
from ..parameters import UrbanParameters
from ..pbl_column import PBLColumn1D
from .data_gen import generate_synoptic_forcing
from .evaluate import run_coupled_pbl_benchmark
from .models import (
    HybridPhysicsGRU,
    ReducedStateMLP,
    PhysicsHybridModel,
    ConservingPhysicsHybridModel,
    HybridBEPBEMEmulator,
    ReducedStateBEPBEMEmulator,
    InstantaneousBEPBEMEmulator,
    compute_physics_features_torch,
    _project_zero_col_integral,
)
from .schema import (
    NZ_CANOPY,
    DZ_U,
    DT_URB_DEFAULT,
    SLICE_STATIC_PB,
    SLICE_STATIC_SS,
    IDX_STATIC_PLAN_FRAC,
    IDX_STATIC_PWIN,
    SLICE_DYN_RHO,
    SLICE_OUT_BT,
    SLICE_OUT_BQ,
    IDX_OUT_RL_UP,
)


def _wrap_backend(model, scaler, params, initial_temp, initial_humidity):
    if isinstance(model, HybridPhysicsGRU):
        return HybridBEPBEMEmulator(model, scaler, params, initial_temp=initial_temp, initial_humidity=initial_humidity)
    if isinstance(model, (ReducedStateMLP, PhysicsHybridModel, ConservingPhysicsHybridModel)):
        return ReducedStateBEPBEMEmulator(model, scaler, params, initial_temp=initial_temp, initial_humidity=initial_humidity)
    return InstantaneousBEPBEMEmulator(model, scaler, params, initial_temp=initial_temp, initial_humidity=initial_humidity)


def run_coupled_pbl_pair(model, scaler, params, forcing, dt=DT_URB_DEFAULT, spinup_days=1):
    """Runs identical coupled PBLColumn1D for BepBem1DModel (Truth) and an ML emulator."""
    total_steps = len(forcing["hour"])
    spinup_steps = int(round(spinup_days * 86400.0 / dt))
    n_steps = total_steps - spinup_steps
    t0 = float(forcing["pt"][0, 0])
    q0 = float(forcing["q"][0, 0])
    u0 = float(forcing["u"][0, -1])
    v0 = float(forcing["v"][0, -1])
    p0 = float(forcing["p"][0, 0])

    out_trajs = {}
    for label, backend in [
        ("truth", BepBem1DModel(initial_temp=t0, initial_humidity=q0, params=copy.deepcopy(params))),
        ("emu", _wrap_backend(model, scaler, copy.deepcopy(params), t0, q0)),
    ]:
        col = PBLColumn1D(
            backend, initial_theta=t0, initial_q=q0,
            initial_u=u0, initial_v=v0, p_sfc=p0,
        )
        th_bot = np.zeros(n_steps, dtype=np.float64)
        ts_urb = np.zeros(n_steps, dtype=np.float64)
        grdflx = np.zeros(n_steps, dtype=np.float64)
        cm_ac = np.zeros(n_steps, dtype=np.float64)
        t_in = np.zeros(n_steps, dtype=np.float64)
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
                grdflx[k] = out["grdflx_urb"]
                cm_ac[k] = out["cm_ac_urb"]
                t_in[k] = out.get("t_indoor_mean", backend.get_surface_diagnostics()["t_indoor_mean"])
        out_trajs[label] = {
            "stable": not blew_up,
            "theta_bot": th_bot,
            "ts_urb": ts_urb,
            "grdflx": grdflx,
            "cm_ac": cm_ac,
            "t_in": t_in,
        }
    return out_trajs["truth"], out_trajs["emu"]


@torch.no_grad()
def audit_internal_params_and_residuals(model, scaler, npz_path):
    """
    Inspects `fc_env` parameter clamping/distributions and physics-vs-residual share
    on the held-out test split (for ConservingPhysicsHybridModel).
    """
    if not isinstance(model, ConservingPhysicsHybridModel):
        return {"supported": False, "reason": f"Internal fc_env audit applies to ConservingPhysicsHybridModel, got {type(model).__name__}."}

    model.eval()
    with np.load(npz_path, allow_pickle=False) as d:
        te = d["splits"].astype(str) == "test"
        xs_np = d["x_static"][te].astype(np.float32)
        xd_np = d["x_dyn"][te].astype(np.float32)

    xs_r = torch.from_numpy(xs_np)
    xd_r = torch.from_numpy(xd_np)
    xs_n = torch.from_numpy(scaler.transform_static(xs_np).astype(np.float32))
    xd_n = torch.from_numpy(scaler.transform_dyn(xd_np).astype(np.float32))

    B, T, _ = xd_r.shape
    s = model.initial_state(xs_n, xd_n[:, 0])

    env_raw_list = []
    db_t_sq, bt_sq = 0.0, 0.0
    db_q_sq, bq_sq = 0.0, 0.0
    rl_res_sq, rl_up_sq = 0.0, 0.0
    max_col_res_Wm2 = 0.0
    w_sw_list, w_lw_list = [], []
    int_scale_list, gamma_furn_list = [], []

    pb = xs_r[:, SLICE_STATIC_PB]
    ss = xs_r[:, SLICE_STATIC_SS]
    plan_f = xs_r[:, IDX_STATIC_PLAN_FRAC:IDX_STATIC_PLAN_FRAC + 1]
    pwin = torch.clamp(xs_r[:, IDX_STATIC_PWIN:IDX_STATIC_PWIN + 1], min=1.0e-4)
    vl = torch.clamp(1.0 - pb * plan_f, min=0.05)
    ones_0 = torch.ones_like(pb[:, :1])
    mask_tq = torch.cat([ones_0, torch.maximum((pb[:, 1:] > 0.0).float(), (ss[:, :-1] > 0.0).float())], dim=-1)

    for t in range(T):
        xd_nt = xd_n[:, t]
        xd_rt = xd_r[:, t]
        s_norm = (s - model.state_mean) / model.state_std
        pf = compute_physics_features_torch(xs_r, xd_rt, s)
        inp = torch.cat([xs_n, xd_nt, s_norm, pf], dim=-1)
        z = F.silu(model.fc_in(inp))
        z = z + F.silu(model.fc_res1(z))
        z = z + F.silu(model.fc_res2(z))
        raw = model.fc_out(z)
        env_raw = model.fc_env(z)

        y_t, s = model.step_cell(xs_n, xd_nt, s, xs_r, xd_rt)

        rho = torch.clamp(xd_rt[:, SLICE_DYN_RHO], min=0.3)
        vol_wt = rho * vl * DZ_U
        db_t_res = _project_zero_col_integral(raw[:, 0:NZ_CANOPY] * model.y_std[SLICE_OUT_BT], mask_tq, vol_wt)
        db_q_res = _project_zero_col_integral(raw[:, NZ_CANOPY:2 * NZ_CANOPY] * model.y_std[SLICE_OUT_BQ], mask_tq, vol_wt)
        rl_res = raw[:, 3 * NZ_CANOPY + 1:3 * NZ_CANOPY + 2] * 50.0

        db_t_sq += float(torch.sum(db_t_res ** 2).item())
        bt_sq += float(torch.sum(y_t[:, SLICE_OUT_BT] ** 2).item())
        db_q_sq += float(torch.sum(db_q_res ** 2).item())
        bq_sq += float(torch.sum(y_t[:, SLICE_OUT_BQ] ** 2).item())
        rl_res_sq += float(torch.sum(rl_res ** 2).item())
        rl_up_sq += float(torch.sum(y_t[:, IDX_OUT_RL_UP:IDX_OUT_RL_UP + 1] ** 2).item())

        col_err = float(torch.max(torch.abs(torch.sum(db_t_res * vol_wt * 1004.0, dim=-1))).item())
        max_col_res_Wm2 = max(max_col_res_Wm2, col_err)

        if t % 6 == 0:
            env_raw_list.append(env_raw.numpy())
            sw_logits = torch.cat([env_raw[:, 0:3], env_raw[:, 3:4] + torch.log(pwin)], dim=-1)
            w_sw_list.append(F.softmax(sw_logits, dim=-1).numpy())
            w_lw_list.append(F.softmax(env_raw[:, 4:7], dim=-1).numpy())
            int_scale_list.append((0.5 + 1.0 * torch.sigmoid(env_raw[:, 20:21])).numpy())
            gamma_furn_list.append((1.0 + 15.0 * torch.sigmoid(env_raw[:, 21:22])).numpy())

    env_arr = np.concatenate(env_raw_list, axis=0)
    w_sw = np.concatenate(w_sw_list, axis=0)
    w_lw = np.concatenate(w_lw_list, axis=0)
    int_s = np.concatenate(int_scale_list, axis=0)
    gam_f = np.concatenate(gamma_furn_list, axis=0)

    skin_idx = [7, 11, 15]
    pos_idx = [8, 9, 10, 12, 13, 14, 16, 17, 18, 19]
    skin_names = ["c_s_road", "c_s_roof", "c_s_wall"]
    pos_names = [
        "c_d_road", "u_sd_road", "u_deep_road",
        "c_d_roof", "u_sd_roof", "u_in_roof",
        "c_d_wall", "u_sd_wall", "u_in_wall", "u_win_in",
    ]

    rc_v3 = bool(getattr(model, "rc_v3_bounds", False))
    rc_v4 = bool(getattr(model, "rc_v4_bounds", False))
    use_v3_like = rc_v3 or rc_v4
    cap_lim = 1.5 if use_v3_like else 2.0
    pos_lim = 1.0 if use_v3_like else 2.5
    d_cap_lim = 1.5 if use_v3_like else 2.5
    cap_names = {"c_d_road", "c_d_roof", "c_d_wall"}

    clamp_report = {}
    for idx, name in zip(skin_idx, skin_names):
        v = env_arr[:, idx]
        clamp_report[name] = {
            "pct_clamped": round(100.0 * float(np.mean(np.abs(v) >= (cap_lim - 0.05))), 2),
            "mult_p50": round(float(np.exp(np.clip(np.median(v), -cap_lim, cap_lim))), 3),
            "mult_p05": round(float(np.exp(np.clip(np.percentile(v, 5), -cap_lim, cap_lim))), 3),
            "mult_p95": round(float(np.exp(np.clip(np.percentile(v, 95), -cap_lim, cap_lim))), 3),
        }
    for idx, name in zip(pos_idx, pos_names):
        v = env_arr[:, idx]
        if rc_v4 and name == "u_deep_road":
            lo_lim, hi_lim = -1.5, 2.0
            pct_cl = 100.0 * float(np.mean((v <= lo_lim + 0.05) | (v >= hi_lim - 0.05)))
        else:
            lim = d_cap_lim if name in cap_names else pos_lim
            lo_lim, hi_lim = -lim, lim
            pct_cl = 100.0 * float(np.mean(np.abs(v) >= (lim - 0.05)))
        clamp_report[name] = {
            "pct_clamped": round(pct_cl, 2),
            "mult_p50": round(float(np.exp(np.clip(np.median(v), lo_lim, hi_lim))), 3),
            "mult_p05": round(float(np.exp(np.clip(np.percentile(v, 5), lo_lim, hi_lim))), 3),
            "mult_p95": round(float(np.exp(np.clip(np.percentile(v, 95), lo_lim, hi_lim))), 3),
        }

    return {
        "supported": True,
        "bt_res_rms_ratio_pct": round(100.0 * np.sqrt(db_t_sq / max(bt_sq, 1e-18)), 2),
        "bq_res_rms_ratio_pct": round(100.0 * np.sqrt(db_q_sq / max(bq_sq, 1e-18)), 2),
        "rl_res_rms_Wm2": round(float(np.sqrt(rl_res_sq / (B * T))), 2),
        "rl_res_ratio_pct": round(100.0 * np.sqrt(rl_res_sq / max(rl_up_sq, 1e-18)), 2),
        "max_zero_col_res_Wm2": max_col_res_Wm2,
        "w_sw_median": [round(float(x), 3) for x in np.median(w_sw, axis=0)],
        "w_lw_median": [round(float(x), 3) for x in np.median(w_lw, axis=0)],
        "int_scale_p50_p05_p95": [
            round(float(np.median(int_s)), 3),
            round(float(np.percentile(int_s, 5)), 3),
            round(float(np.percentile(int_s, 95)), 3),
        ],
        "gamma_furn_p50_p05_p95": [
            round(float(np.median(gam_f)), 3),
            round(float(np.percentile(gam_f, 5)), 3),
            round(float(np.percentile(gam_f, 95)), 3),
        ],
        "rc_clamps": clamp_report,
    }


def audit_counterfactual_interventions(model, scaler, n_days=4, spinup_days=1, seed=2026):
    """Tests whether emulator reproduces BEP-BEM intervention deltas (cool roof, cool road, HVAC, insulation)."""
    dt = DT_URB_DEFAULT
    total_steps = int(round(n_days * 86400.0 / dt))
    forcing = generate_synoptic_forcing(
        total_steps, dt=dt, regime="summer_heatwave", rng=np.random.default_rng(seed)
    )
    base_params = UrbanParameters(urban_category=2, use_lcz=True)
    tr_base, em_base = run_coupled_pbl_pair(model, scaler, base_params, forcing, dt=dt, spinup_days=spinup_days)

    interventions = {
        "Cool Roof (ALBR +0.40)": lambda p: p.__setitem__("ALBR", min(0.85, p["ALBR"] + 0.40)),
        "Cool Road (ALBG +0.30)": lambda p: p.__setitem__("ALBG", min(0.80, p["ALBG"] + 0.30)),
        "Thermostat +2K (TARGTEMP +2)": lambda p: p.__setitem__("TARGTEMP", p["TARGTEMP"] + 2.0),
        "AC Disabled (SW_COND = 0)": lambda p: p.__setitem__("SW_COND", 0),
        "Roof Insulation (AKSR x 0.3)": lambda p: p.__setitem__("AKSR", p["AKSR"] * 0.30),
    }

    results = {}
    for name, fn in interventions.items():
        p_mod = copy.deepcopy(base_params)
        fn(p_mod)
        tr_mod, em_mod = run_coupled_pbl_pair(model, scaler, p_mod, forcing, dt=dt, spinup_days=spinup_days)

        def _delta(mod_d, base_d, key):
            return float(np.mean(mod_d[key] - base_d[key]))

        results[name] = {
            "d_theta0_truth_K": round(_delta(tr_mod, tr_base, "theta_bot"), 3),
            "d_theta0_emu_K": round(_delta(em_mod, em_base, "theta_bot"), 3),
            "d_ts_truth_K": round(_delta(tr_mod, tr_base, "ts_urb"), 3),
            "d_ts_emu_K": round(_delta(em_mod, em_base, "ts_urb"), 3),
            "d_grdflx_truth_Wm2": round(_delta(tr_mod, tr_base, "grdflx"), 2),
            "d_grdflx_emu_Wm2": round(_delta(em_mod, em_base, "grdflx"), 2),
            "d_cmac_truth_Wm2": round(_delta(tr_mod, tr_base, "cm_ac"), 2),
            "d_cmac_emu_Wm2": round(_delta(em_mod, em_base, "cm_ac"), 2),
            "d_tin_truth_K": round(_delta(tr_mod, tr_base, "t_in"), 2),
            "d_tin_emu_K": round(_delta(em_mod, em_base, "t_in"), 2),
        }
    return results


def audit_multi_lcz_regime_pbl(model, scaler, n_days=5, spinup_days=1):
    """Tests closed-loop 1D PBL across 5 diverse LCZ classes and synoptic weather regimes."""
    cases = [
        ("LCZ1_heatwave", 1, "summer_heatwave", 101),
        ("LCZ2_cold_snap", 2, "winter_cold_snap", 102),
        ("LCZ6_dry_arid", 6, "dry_arid", 103),
        ("LCZ8_rainy_storm", 8, "rainy_storm", 104),
        ("LCZ10_humid_monsoon", 10, "humid_monsoon", 105),
    ]
    out = {}
    for label, lcz, regime, seed in cases:
        m_dict, _ = run_coupled_pbl_benchmark(
            {"Emulator": model}, scaler, lcz_category=lcz, regime=regime,
            n_days=n_days, spinup_days=spinup_days, seed=seed,
        )
        r = m_dict["Emulator"]
        out[label] = {
            "stable": bool(r["stable"]),
            "theta0_rmse_K": round(float(r["theta_bot_rmse_K"]), 3),
            "theta0_bias_K": round(float(r["theta_bot_bias_K"]), 3),
            "pbl_theta_rmse_K": round(float(r["pbl_theta_rmse_K"]), 3),
            "ts_urb_rmse_K": round(float(r["ts_urb_rmse_K"]), 3),
            "cum_ac_bias_pct": round(float(r["cum_ac_bias_pct"]), 2),
        }
    return out


def audit_ood_warming_stress(model, scaler, delta_t_K=5.0, delta_glw=25.0, n_days=5, spinup_days=1, seed=2026):
    """Out-of-distribution extreme warming stress test in closed-loop 1D PBL."""
    dt = DT_URB_DEFAULT
    total_steps = int(round(n_days * 86400.0 / dt))
    forcing_base = generate_synoptic_forcing(
        total_steps, dt=dt, regime="summer_heatwave", rng=np.random.default_rng(seed)
    )
    forcing_hot = copy.deepcopy(forcing_base)
    forcing_hot["theta_syn"] = forcing_hot["theta_syn"] + delta_t_K
    forcing_hot["pt"] = forcing_hot["pt"] + delta_t_K
    forcing_hot["glw"] = forcing_hot["glw"] + delta_glw

    params = UrbanParameters(urban_category=2, use_lcz=True)
    tr_base, em_base = run_coupled_pbl_pair(model, scaler, params, forcing_base, dt=dt, spinup_days=spinup_days)
    tr_hot, em_hot = run_coupled_pbl_pair(model, scaler, params, forcing_hot, dt=dt, spinup_days=spinup_days)

    return {
        "delta_t_K": float(delta_t_K),
        "stable_hot": bool(em_hot["stable"]),
        "hot_theta0_rmse_K": round(float(np.sqrt(np.mean((em_hot["theta_bot"] - tr_hot["theta_bot"]) ** 2))), 3),
        "hot_theta0_bias_K": round(float(np.mean(em_hot["theta_bot"] - tr_hot["theta_bot"])), 3),
        "hot_ts_urb_rmse_K": round(float(np.sqrt(np.mean((em_hot["ts_urb"] - tr_hot["ts_urb"]) ** 2))), 3),
        "hot_cmac_bias_pct": round(
            100.0 * float(np.sum(em_hot["cm_ac"]) - np.sum(tr_hot["cm_ac"])) / max(float(np.sum(tr_hot["cm_ac"])), 1.0),
            2,
        ),
        "warming_d_theta0_truth_K": round(float(np.mean(tr_hot["theta_bot"] - tr_base["theta_bot"])), 3),
        "warming_d_theta0_emu_K": round(float(np.mean(em_hot["theta_bot"] - em_base["theta_bot"])), 3),
        "warming_d_ts_truth_K": round(float(np.mean(tr_hot["ts_urb"] - tr_base["ts_urb"])), 3),
        "warming_d_ts_emu_K": round(float(np.mean(em_hot["ts_urb"] - em_base["ts_urb"])), 3),
        "warming_d_cmac_truth_Wm2": round(float(np.mean(tr_hot["cm_ac"] - tr_base["cm_ac"])), 2),
        "warming_d_cmac_emu_Wm2": round(float(np.mean(em_hot["cm_ac"] - em_base["cm_ac"])), 2),
    }


def run_faithfulness_audit(model, scaler, dataset_path, n_days_int=4, n_days_pbl=5):
    """Runs the complete 4-part physical faithfulness audit and returns a JSON-serializable report."""
    return {
        "audited_utc": dt_mod.datetime.now(dt_mod.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_path": str(dataset_path),
        "diag1_params_residuals": audit_internal_params_and_residuals(model, scaler, dataset_path),
        "diag2_interventions": audit_counterfactual_interventions(model, scaler, n_days=n_days_int),
        "diag3_multi_pbl": audit_multi_lcz_regime_pbl(model, scaler, n_days=n_days_pbl),
        "diag4_ood_warming": audit_ood_warming_stress(model, scaler, n_days=n_days_pbl),
    }
