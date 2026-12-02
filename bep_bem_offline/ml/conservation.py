"""
Permanent physical conservation audit module for BEP-BEM 1D and ML urban emulators.

Verifies exact physical closure metrics across evaluation trajectories (NumPy):
  1. Canopy Surface Energy Balance:
       eb_res = R_net - G_urb - H_surf - LE_surf  [W/m^2]
     where:
       R_net   = rs_abs + glw - rl_up
       H_surf  = H_can - H_ac - H_vent
       LE_surf = LE_can - LE_vent
  2. HVAC First Law / COP Conservation:
       C_ac_urb >= H_ac_out / (COP + 1)  [W/m^2]
     (with strict equality during pure sensible cooling and excess heating electricity >= 0)
  3. Stefan-Boltzmann Radiative Temperature Consistency:
       |ts_urb - (rl_up / (eps_mean * sigma))^(1/4)|  [K]
  4. Multi-Day Cumulative Energy Drift (when reference y_ref is supplied) [MJ/m^2].
"""

import numpy as np

from .schema import (
    NZ_CANOPY,
    DZ_U,
    SIGMA_SB,
    DT_URB_DEFAULT,
    IDX_STATIC_PLAN_FRAC,
    SLICE_STATIC_PB,
    IDX_STATIC_EPSR,
    IDX_STATIC_EPSB,
    IDX_STATIC_EPSG,
    IDX_STATIC_BETA,
    IDX_STATIC_COP,
    SLICE_DYN_PT,
    SLICE_DYN_Q,
    SLICE_DYN_RHO,
    IDX_DYN_P_SFC,
    IDX_DYN_GLW,
    SLICE_OUT_BT,
    SLICE_OUT_BQ,
    SLICE_OUT_BAC,
    IDX_OUT_RS_ABS,
    IDX_OUT_RL_UP,
    IDX_OUT_GRDFLX,
    IDX_OUT_TS_URB,
    IDX_OUT_CM_AC,
    IDX_OUT_T_IN,
    IDX_OUT_Q_IN,
)


def audit_conservation_metrics(y_pred, split_data, y_ref=None, include_ac_latent=False):
    """
    Audits physical conservation metrics for an array of predictions y_pred of shape (N, T, D_OUT).

    Parameters:
        y_pred (ndarray): Predicted trajectories, shape (N, T, D_OUT) or (T, D_OUT).
        split_data (dict): Dataset split dictionary containing x_static, x_dyn, and optional dt.
        y_ref (ndarray, optional): Ground-truth target trajectories for cumulative energy drift.
        include_ac_latent (bool): If True (v4 & WRF truth), recovers AC latent exhaust
            le_ac = max(0, (COP + 1) * cm_ac - h_ac) during active cooling (h_ac > 0)
            before evaluating canopy surface energy balance closure.

    Returns:
        dict: Summary conservation metrics (floats).
    """
    y_arr = np.asarray(y_pred, dtype=np.float64)
    if y_arr.ndim == 2:
        y_arr = y_arr[None, :, :]

    xs = np.asarray(split_data["x_static"], dtype=np.float64)
    if xs.ndim == 1:
        xs = xs[None, :]
    xd = np.asarray(split_data["x_dyn"], dtype=np.float64)
    if xd.ndim == 2:
        xd = xd[None, :, :]
    dt = float(split_data.get("dt", DT_URB_DEFAULT))

    cp_u = 1004.0
    latent = 2.45e6
    rcp_u = 287.0 / cp_u

    pb = xs[:, None, SLICE_STATIC_PB]
    plan_f = xs[:, None, IDX_STATIC_PLAN_FRAC : IDX_STATIC_PLAN_FRAC + 1]
    vl = np.maximum(1.0 - pb * plan_f, 0.05)
    rho = np.maximum(xd[:, :, SLICE_DYN_RHO], 0.5)
    vol_wt = rho * vl * DZ_U

    beta = xs[:, None, IDX_STATIC_BETA : IDX_STATIC_BETA + 1]
    cop = np.maximum(xs[:, None, IDX_STATIC_COP], 1.0)
    emiss = (
        xs[:, None, IDX_STATIC_EPSR]
        + xs[:, None, IDX_STATIC_EPSB]
        + xs[:, None, IDX_STATIC_EPSG]
    ) / 3.0

    z_mid = (np.arange(NZ_CANOPY, dtype=np.float64) + 0.5) * DZ_U
    p_lvl = xd[:, :, IDX_DYN_P_SFC : IDX_DYN_P_SFC + 1] * np.exp(-z_mid[None, None, :] / 8400.0)
    exner = (np.maximum(p_lvl, 10000.0) / 1.0e5) ** rcp_u
    pt = xd[:, :, SLICE_DYN_PT]
    q = xd[:, :, SLICE_DYN_Q]
    glw = xd[:, :, IDX_DYN_GLW]

    h_can = np.sum(y_arr[:, :, SLICE_OUT_BT] * vol_wt * cp_u, axis=-1)
    le_can = np.sum(y_arr[:, :, SLICE_OUT_BQ] * vol_wt * latent, axis=-1)
    h_ac = np.sum(y_arr[:, :, SLICE_OUT_BAC] * vol_wt * cp_u, axis=-1)

    t_in = y_arr[:, :, IDX_OUT_T_IN : IDX_OUT_T_IN + 1]
    q_in = y_arr[:, :, IDX_OUT_Q_IN : IDX_OUT_Q_IN + 1]
    vent_rate = 0.5 * pb * plan_f * (1.0 - beta) / (3600.0 * vl)
    bt_vent = -vent_rate * (pt * exner - t_in)
    bq_vent = -vent_rate * (q - q_in)
    h_vent = np.sum(bt_vent * vol_wt * cp_u, axis=-1)
    le_vent = np.sum(bq_vent * vol_wt * latent, axis=-1)

    rs_abs = y_arr[:, :, IDX_OUT_RS_ABS]
    rl_up = y_arr[:, :, IDX_OUT_RL_UP]
    grdflx = y_arr[:, :, IDX_OUT_GRDFLX]
    ts_urb = y_arr[:, :, IDX_OUT_TS_URB]
    cm_ac = y_arr[:, :, IDX_OUT_CM_AC]

    r_net = rs_abs + glw - rl_up
    if include_ac_latent:
        le_ac = np.where(h_ac > 1.0e-6, np.maximum(0.0, (cop + 1.0) * cm_ac - h_ac), 0.0)
    else:
        le_ac = 0.0
    eb_res = r_net - grdflx - (h_can - h_ac - h_vent) - (le_can - le_ac - le_vent)

    c_ac_cool_req = h_ac / (cop + 1.0)
    cop_violation = np.maximum(0.0, c_ac_cool_req - cm_ac)
    cooling_mask = h_ac > 1.0
    cop_diff_cool = (cm_ac - c_ac_cool_req)[cooling_mask] if np.any(cooling_mask) else np.array([0.0])

    sb_err = np.abs(ts_urb - (np.maximum(rl_up, 1.0) / (emiss * SIGMA_SB)) ** 0.25)

    res = {
        "eb_rmse_Wm2": float(np.sqrt(np.mean(eb_res ** 2))),
        "eb_mae_Wm2": float(np.mean(np.abs(eb_res))),
        "eb_bias_Wm2": float(np.mean(eb_res)),
        "eb_p95_abs_Wm2": float(np.percentile(np.abs(eb_res), 95)),
        "eb_max_abs_Wm2": float(np.max(np.abs(eb_res))),
        "cop_viol_pct": float(100.0 * np.mean(cop_violation > 0.05)),
        "cop_viol_rmse_Wm2": float(np.sqrt(np.mean(cop_violation ** 2))),
        "cop_viol_max_Wm2": float(np.max(cop_violation)),
        "cop_cool_rmse_Wm2": float(np.sqrt(np.mean(cop_diff_cool ** 2))),
        "cop_cool_bias_Wm2": float(np.mean(cop_diff_cool)),
        "sb_max_err_K": float(np.max(sb_err)),
    }

    if y_ref is not None:
        yr = np.asarray(y_ref, dtype=np.float64)
        if yr.ndim == 2:
            yr = yr[None, :, :]
        h_can_r = np.sum(yr[:, :, SLICE_OUT_BT] * vol_wt * cp_u, axis=-1)
        g_r = yr[:, :, IDX_OUT_GRDFLX]
        cm_r = yr[:, :, IDX_OUT_CM_AC]

        dh_mj = np.sum((h_can - h_can_r) * dt, axis=1) / 1.0e6
        dg_mj = np.sum((grdflx - g_r) * dt, axis=1) / 1.0e6
        dcm_mj = np.sum((cm_ac - cm_r) * dt, axis=1) / 1.0e6
        res["cum_H_drift_rmse_MJm2"] = float(np.sqrt(np.mean(dh_mj ** 2)))
        res["cum_H_drift_bias_MJm2"] = float(np.mean(dh_mj))
        res["cum_G_drift_rmse_MJm2"] = float(np.sqrt(np.mean(dg_mj ** 2)))
        res["cum_G_drift_bias_MJm2"] = float(np.mean(dg_mj))
        res["cum_CAC_drift_rmse_MJm2"] = float(np.sqrt(np.mean(dcm_mj ** 2)))

    return res
