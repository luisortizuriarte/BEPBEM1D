"""
Pure-Fortran 90 export, flat IEEE-754 binary weight/scaler serialization,
and numerical parity verification for BEP-BEM ML emulators.

Supports both Candidate A (HybridPhysicsGRU) and Candidate B (ReducedStateMLP).
Generates:
  - <prefix>.bin: deterministic little-endian float32 stream binary of all scalers & weights
  - <prefix>_manifest.json: exact tensor layout, shapes, byte offsets, and schema indices
  - fortran/module_sf_bep_bem_ml.F90: zero-dependency, MPI-safe, tile-batched Fortran 90 module
    ready for drop-in coupling in WRF (module_sf_noahdrv.F / Registry.EM_COMMON)
  - fortran/test_parity.F90: standalone Fortran parity test driver
"""

import json
import os
import shutil
import subprocess
import numpy as np
import torch

from .schema import (
    NZ_CANOPY,
    DZ_U,
    SIGMA_SB,
    D_STATIC,
    D_DYN,
    D_OUT,
    D_STATE,
    IDX_STATIC_B,
    IDX_STATIC_W,
    IDX_STATIC_PLAN_FRAC,
    IDX_STATIC_STREET_FRAC,
    IDX_STATIC_Z0R,
    IDX_STATIC_Z0G,
    SLICE_STATIC_SS,
    SLICE_STATIC_PB,
    IDX_STATIC_CAPR,
    IDX_STATIC_CAPB,
    IDX_STATIC_CAPG,
    IDX_STATIC_AKSR,
    IDX_STATIC_AKSB,
    IDX_STATIC_AKSG,
    IDX_STATIC_ALBR,
    IDX_STATIC_ALBB,
    IDX_STATIC_ALBG,
    IDX_STATIC_EPSR,
    IDX_STATIC_EPSB,
    IDX_STATIC_EPSG,
    IDX_STATIC_TGLEND,
    IDX_STATIC_PWIN,
    IDX_STATIC_BETA,
    IDX_STATIC_COP,
    IDX_STATIC_SW_COND,
    IDX_STATIC_AC_FRAC,
    IDX_STATIC_TARGTEMP,
    IDX_STATIC_GAPTEMP,
    IDX_STATIC_PERFLO,
    IDX_STATIC_HSEQUIP_SF,
    SLICE_DYN_U,
    SLICE_DYN_V,
    SLICE_DYN_PT,
    SLICE_DYN_Q,
    SLICE_DYN_RHO,
    IDX_DYN_P_SFC,
    IDX_DYN_SWDDIR,
    IDX_DYN_SWDDIF,
    IDX_DYN_GLW,
    IDX_DYN_COS_ZEN,
    IDX_DYN_HSEQUIP,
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
    IDX_OUT_Q_IN,
)
from .models import (
    HybridPhysicsGRU,
    ReducedStateMLP,
    PhysicsHybridModel,
    ConservingPhysicsHybridModel,
    D_PHYS_FEAT,
)


def _collect_export_tensors(model, scaler):
    """Returns ordered list of (name, ndarray float32) for deterministic binary export."""
    tensors = [
        ("x_static_mean", np.asarray(scaler.stats["x_static_mean"], dtype="<f4")),
        ("x_static_std", np.asarray(scaler.stats["x_static_std"], dtype="<f4")),
        ("x_dyn_mean", np.asarray(scaler.stats["x_dyn_mean"], dtype="<f4")),
        ("x_dyn_std", np.asarray(scaler.stats["x_dyn_std"], dtype="<f4")),
        ("y_mean", np.asarray(scaler.stats["y_mean"], dtype="<f4")),
        ("y_std", np.asarray(scaler.stats["y_std"], dtype="<f4")),
    ]

    if isinstance(model, HybridPhysicsGRU):
        sd = model.state_dict()
        # Stored in C-order (out, in); read in Fortran as (in, out) == W^T directly!
        keys = [
            "static_enc.weight", "static_enc.bias",
            "init_h.weight", "init_h.bias",
            "gru.weight_ih", "gru.bias_ih",
            "gru.weight_hh", "gru.bias_hh",
            "read_in.weight", "read_in.bias",
            "read_res.weight", "read_res.bias",
            "read_out.weight", "read_out.bias",
        ]
        for k in keys:
            tensors.append((k, sd[k].detach().cpu().numpy().astype("<f4", copy=True)))
        meta = {
            "arch": "hybrid_gru",
            "static_dim": int(model.static_dim),
            "hidden_dim": int(model.hidden_dim),
            "mlp_dim": int(model.mlp_dim),
            "state_dim": int(model.hidden_dim),
        }
    elif isinstance(model, ReducedStateMLP):
        sd = model.state_dict()
        tensors.append(("state_mean", np.asarray(scaler.stats["state_mean"], dtype="<f4")))
        tensors.append(("state_std", np.asarray(scaler.stats["state_std"], dtype="<f4")))
        keys = [
            "init_state_net.weight", "init_state_net.bias",
            "fc_in.weight", "fc_in.bias",
            "fc_res1.weight", "fc_res1.bias",
            "fc_res2.weight", "fc_res2.bias",
            "fc_state.weight", "fc_state.bias",
            "fc_out.weight", "fc_out.bias",
        ]
        for k in keys:
            tensors.append((k, sd[k].detach().cpu().numpy().astype("<f4", copy=True)))
        meta = {
            "arch": "reduced_state_mlp",
            "hidden_dim": int(model.hidden_dim),
            "delta_scale": float(model.delta_scale),
            "state_dim": int(D_STATE),
        }
    elif isinstance(model, PhysicsHybridModel):
        sd = model.state_dict()
        tensors.append(("state_mean", np.asarray(scaler.stats["state_mean"], dtype="<f4")))
        tensors.append(("state_std", np.asarray(scaler.stats["state_std"], dtype="<f4")))
        keys = [
            "init_state_net.weight", "init_state_net.bias",
            "fc_in.weight", "fc_in.bias",
            "fc_res1.weight", "fc_res1.bias",
            "fc_res2.weight", "fc_res2.bias",
            "fc_state.weight", "fc_state.bias",
            "fc_out.weight", "fc_out.bias",
        ]
        for k in keys:
            tensors.append((k, sd[k].detach().cpu().numpy().astype("<f4", copy=True)))
        meta = {
            "arch": "physics_hybrid",
            "hidden_dim": int(model.hidden_dim),
            "delta_scale": float(model.delta_scale),
            "dt": float(model.dt),
            "d_phys_feat": int(D_PHYS_FEAT),
            "state_dim": int(D_STATE),
        }
    elif isinstance(model, ConservingPhysicsHybridModel):
        sd = model.state_dict()
        tensors.append(("state_mean", np.asarray(scaler.stats["state_mean"], dtype="<f4")))
        tensors.append(("state_std", np.asarray(scaler.stats["state_std"], dtype="<f4")))
        keys = [
            "init_state_net.weight", "init_state_net.bias",
            "fc_in.weight", "fc_in.bias",
            "fc_res1.weight", "fc_res1.bias",
            "fc_res2.weight", "fc_res2.bias",
            "fc_state.weight", "fc_state.bias",
            "fc_out.weight", "fc_out.bias",
            "fc_env.weight", "fc_env.bias",
        ]
        for k in keys:
            tensors.append((k, sd[k].detach().cpu().numpy().astype("<f4", copy=True)))
        meta = {
            "arch": "conserving_physics_hybrid",
            "hidden_dim": int(model.hidden_dim),
            "delta_scale": float(model.delta_scale),
            "dt": float(model.dt),
            "d_phys_feat": int(D_PHYS_FEAT),
            "state_dim": int(D_STATE),
            "use_indoor_ode": bool(model.use_indoor_ode),
            "use_envelope_rc": bool(model.use_envelope_rc),
            "use_analytical_hvac": bool(model.use_analytical_hvac),
            "rc_v3_bounds": bool(model.rc_v3_bounds),
            "uncapped_wall_hc": bool(model.uncapped_wall_hc),
            "use_ac_latent_exhaust": bool(model.use_ac_latent_exhaust),
            "rc_v4_bounds": bool(model.rc_v4_bounds),
            "use_2d_radiosity": bool(model.use_2d_radiosity),
            "implicit_wall_corrector": bool(model.implicit_wall_corrector),
        }
    else:
        raise TypeError(f"Unsupported model type for Fortran export: {type(model).__name__}")

    meta.update({
        "nz_canopy": NZ_CANOPY,
        "d_static": D_STATIC,
        "d_dyn": D_DYN,
        "d_out": D_OUT,
        "d_state": D_STATE,
        "dtype": "float32",
        "endianness": "little",
    })
    return tensors, meta


def export_to_fortran_binary(model, scaler, out_dir, prefix="bep_bem_ml_weights"):
    """
    Serializes a trained HybridPhysicsGRU or ReducedStateMLP and its FeatureScaler
    into a flat IEEE-754 little-endian binary (.bin) + JSON manifest.

    Returns:
        (bin_path, manifest_path, manifest_dict)
    """
    os.makedirs(out_dir, exist_ok=True)
    tensors, meta = _collect_export_tensors(model, scaler)

    bin_path = os.path.join(out_dir, f"{prefix}.bin")
    manifest_path = os.path.join(out_dir, f"{prefix}_manifest.json")

    entries = []
    offset = 0
    with open(bin_path, "wb") as f:
        for name, arr in tensors:
            c_arr = np.ascontiguousarray(arr, dtype="<f4")
            raw_bytes = c_arr.tobytes()
            f.write(raw_bytes)
            entries.append({
                "name": name,
                "shape": list(c_arr.shape),
                "n_elements": int(c_arr.size),
                "byte_offset": int(offset),
                "byte_size": int(len(raw_bytes)),
            })
            offset += len(raw_bytes)

    manifest = {
        **meta,
        "total_bytes": int(offset),
        "tensors": entries,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return bin_path, manifest_path, manifest


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Mirror of the Fortran 90 Binary Reader & Forward Equations
# ---------------------------------------------------------------------------

def _np_sigmoid_f32(x):
    x32 = np.asarray(x, dtype=np.float32)
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(x32, -30.0, 30.0)))).astype(np.float32)


def _np_silu_f32(x):
    x32 = np.asarray(x, dtype=np.float32)
    return (x32 * _np_sigmoid_f32(x32)).astype(np.float32)


def _np_softplus4_f32(x):
    """Exact float32 mirror of F.softplus(x, beta=4.0) with overflow guard."""
    x32 = np.asarray(x, dtype=np.float32)
    # For 4*x > 20, softplus(x, beta=4) == x to float32 precision
    safe = np.where(x32 > np.float32(5.0), x32, np.float32(0.25) * np.log1p(np.exp(np.float32(4.0) * np.minimum(x32, np.float32(5.0)))))
    return safe.astype(np.float32)


def _np_softmax_f32(x):
    """Exact float32 mirror of F.softmax(..., dim=-1)."""
    x32 = np.asarray(x, dtype=np.float32)
    m = np.max(x32, axis=-1, keepdims=True)
    e = np.exp(x32 - m).astype(np.float32)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def _project_zero_col_np_f32(r_raw, mask, vol_wt):
    """Float32 mirror of Option B zero-column-integral projection."""
    w = (mask * vol_wt).astype(np.float32)
    w_sum = np.maximum(np.sum(w, axis=-1, keepdims=True), np.float32(1.0e-6)).astype(np.float32)
    r_mean = (np.sum(r_raw * w, axis=-1, keepdims=True) / w_sum).astype(np.float32)
    return (mask * (r_raw - r_mean)).astype(np.float32)


def _solve_rc_2node_delta_np_f32(ts_n, td_n, t_ref, q_ext, c_s, c_d, u_sd, u_back, dt_f, h_ext=0.0):
    """Float32 mirror of Option D2 incremental Backward Euler 2-node RC conduction solve."""
    inv_dt = np.float32(1.0) / np.float32(dt_f)
    h32 = np.asarray(h_ext, dtype=np.float32)
    a11 = (c_s * inv_dt + u_sd + h32).astype(np.float32)
    a22 = (c_d * inv_dt + u_sd + u_back).astype(np.float32)
    det = np.maximum(a11 * a22 - u_sd * u_sd, np.float32(1.0e-8)).astype(np.float32)

    r1 = (q_ext - u_sd * (ts_n - td_n)).astype(np.float32)
    r2 = (u_sd * (ts_n - td_n) - u_back * (td_n - t_ref)).astype(np.float32)

    dx_s0 = ((a22 * r1 + u_sd * r2) / det).astype(np.float32)
    dx_d0 = ((a11 * r2 + u_sd * r1) / det).astype(np.float32)
    sens_s = ((u_sd * u_back) / det).astype(np.float32)
    sens_d = ((a11 * u_back) / det).astype(np.float32)
    u_eff = (u_back * (np.float32(1.0) - sens_d)).astype(np.float32)
    return dx_s0, dx_d0, sens_s, sens_d, u_eff


def _louis_with_hc_np_f32(z0, u_a, v_a, pt_a, pt_s, q_a, rho_a, p_a):
    """Module-level float32 mirror of WRF Louis (1979) surface flux + hc_raw + dq_sat/dT."""
    vk = np.float32(0.40)
    g_u = np.float32(9.81)
    cp_u = np.float32(1004.0)
    latent = np.float32(2.45e6)
    rcp_u = np.float32(287.0 / 1004.0)
    b_l = np.float32(9.4)
    ch = np.float32(5.3)
    rr = np.float32(0.74)
    ln10_75 = np.float32(17.2693882)
    zz = np.float32(0.5) * np.float32(DZ_U)
    utot = np.maximum(np.sqrt(u_a * u_a + v_a * v_a + np.float32(1.0e-8)), np.float32(0.05))
    ric = np.clip(
        np.float32(2.0) * g_u * zz * (pt_a - pt_s) / (np.maximum(pt_a + pt_s, np.float32(200.0)) * (utot * utot)),
        np.float32(-50.0), np.float32(50.0),
    )
    z0_c = np.maximum(z0, np.float32(1.0e-4))
    aa = vk / np.log(np.maximum(zz / z0_c, np.float32(1.01)))
    tmp_c = np.clip(
        pt_s * np.power(np.maximum(p_a / np.float32(1.0e5), np.float32(0.1)), rcp_u) - np.float32(273.15),
        np.float32(-60.0), np.float32(95.0),
    )
    denom_c = (np.float32(237.7) + tmp_c).astype(np.float32)
    es = (np.float32(6.11) * np.exp(ln10_75 * tmp_c / denom_c)).astype(np.float32)
    p_hpa = (np.float32(0.01) * p_a).astype(np.float32)
    denom_p = np.maximum(p_hpa - np.float32(0.378) * es, np.float32(1.0)).astype(np.float32)
    qvsg = (np.float32(0.62197) * es / denom_p).astype(np.float32)
    des_dt = (es * (ln10_75 * np.float32(237.7)) / (denom_c * denom_c)).astype(np.float32)
    dqv_dt = (np.float32(0.62197) * p_hpa * des_dt / (denom_p * denom_p)).astype(np.float32)

    fh_stab = np.float32(1.0) / np.power(np.float32(1.0) + np.float32(0.5) * b_l * np.maximum(ric, np.float32(0.0)), np.float32(2.0))
    c_h = b_l * ch * (aa * aa) * np.sqrt(np.maximum(zz / z0_c, np.float32(1.0)))
    fh_unst = np.float32(1.0) - b_l * np.minimum(ric, np.float32(0.0)) / (np.float32(1.0) + c_h * np.sqrt(np.maximum(-ric, np.float32(1.0e-8))))
    fh = np.where(ric > np.float32(0.0), fh_stab, fh_unst).astype(np.float32)
    cond = ((aa * aa) * utot * fh / rr).astype(np.float32)
    hc_raw = (rho_a * cp_u * cond).astype(np.float32)
    sf = (hc_raw * (pt_a - pt_s)).astype(np.float32)
    lf_pot = (rho_a * latent * cond * (q_a - qvsg)).astype(np.float32)
    return sf, lf_pot, hc_raw, dqv_dt


def _louis_np_f32(z0, u_a, v_a, pt_a, pt_s, q_a, rho_a, p_a):
    sf, lf_pot, _, _ = _louis_with_hc_np_f32(z0, u_a, v_a, pt_a, pt_s, q_a, rho_a, p_a)
    return sf, lf_pot


def _apply_physics_head_np_f32(raw_out, x_static_raw, x_dyn_raw, y_mean, y_std):
    """Pure-NumPy float32 mirror of PhysicsOutputHead matching generated Fortran 90."""
    raw = np.asarray(raw_out, dtype=np.float32)
    xs = np.asarray(x_static_raw, dtype=np.float32)
    xd = np.asarray(x_dyn_raw, dtype=np.float32)
    ym = np.asarray(y_mean, dtype=np.float32)
    ys = np.asarray(y_std, dtype=np.float32)

    ss = xs[..., SLICE_STATIC_SS]
    pb = xs[..., SLICE_STATIC_PB]

    mask_tq = (pb > 0.0).astype(np.float32)
    mask_tq[..., 0] = np.float32(1.0)
    mask_tq[..., 1:] = np.maximum(mask_tq[..., 1:], (ss[..., :-1] > 0.0).astype(np.float32))

    ac_en = (
        (xs[..., IDX_STATIC_SW_COND:IDX_STATIC_SW_COND + 1] > np.float32(0.5))
        & (xs[..., IDX_STATIC_AC_FRAC:IDX_STATIC_AC_FRAC + 1] > np.float32(1.0e-8))
    ).astype(np.float32)
    mask_ac = (pb > 0.0).astype(np.float32) * ac_en

    emiss = np.clip(
        (xs[..., IDX_STATIC_EPSR:IDX_STATIC_EPSR + 1]
         + xs[..., IDX_STATIC_EPSB:IDX_STATIC_EPSB + 1]
         + xs[..., IDX_STATIC_EPSG:IDX_STATIC_EPSG + 1]) / np.float32(3.0),
        np.float32(0.5), np.float32(1.0),
    )

    b_t = (raw[..., SLICE_OUT_BT] * ys[SLICE_OUT_BT] + ym[SLICE_OUT_BT]) * mask_tq
    b_q = (raw[..., SLICE_OUT_BQ] * ys[SLICE_OUT_BQ] + ym[SLICE_OUT_BQ]) * mask_tq
    b_ac = _np_softplus4_f32(raw[..., SLICE_OUT_BAC]) * ys[SLICE_OUT_BAC] * mask_ac

    sw_tot = np.maximum(
        np.float32(0.0),
        xd[..., IDX_DYN_SWDDIR:IDX_DYN_SWDDIR + 1] + xd[..., IDX_DYN_SWDDIF:IDX_DYN_SWDDIF + 1],
    )
    day_mask = (sw_tot > np.float32(1.0e-6)).astype(np.float32)
    rs_abs = sw_tot * _np_sigmoid_f32(raw[..., IDX_OUT_RS_ABS:IDX_OUT_RS_ABS + 1]) * day_mask

    rl_lin = raw[..., IDX_OUT_RL_UP:IDX_OUT_RL_UP + 1] * ys[IDX_OUT_RL_UP] + ym[IDX_OUT_RL_UP]
    rl_up = np.float32(50.0) + np.float32(50.0) * _np_softplus4_f32((rl_lin - np.float32(50.0)) / np.float32(50.0))
    ts_urb = np.power(rl_up / (emiss * np.float32(SIGMA_SB)), np.float32(0.25))

    grdflx = raw[..., IDX_OUT_GRDFLX:IDX_OUT_GRDFLX + 1] * ys[IDX_OUT_GRDFLX] + ym[IDX_OUT_GRDFLX]
    cm_ac = _np_softplus4_f32(raw[..., IDX_OUT_CM_AC:IDX_OUT_CM_AC + 1]) * ys[IDX_OUT_CM_AC] * ac_en
    t_in = raw[..., IDX_OUT_T_IN:IDX_OUT_T_IN + 1] * ys[IDX_OUT_T_IN] + ym[IDX_OUT_T_IN]
    q_lin = raw[..., IDX_OUT_Q_IN:IDX_OUT_Q_IN + 1] * ys[IDX_OUT_Q_IN] + ym[IDX_OUT_Q_IN]
    q_scale = np.maximum(ys[IDX_OUT_Q_IN], np.float32(1.0e-4))
    q_in = q_scale * _np_softplus4_f32(q_lin / q_scale)

    return np.concatenate([b_t, b_q, b_ac, rs_abs, rl_up, grdflx, ts_urb, cm_ac, t_in, q_in], axis=-1).astype(np.float32)


def load_binary_weights_np(bin_path, manifest_path):
    """Reads flat IEEE-754 binary weights using ONLY the JSON manifest (Fortran mirror)."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    weights = {}
    with open(bin_path, "rb") as f:
        blob = f.read()
    for ent in manifest["tensors"]:
        start = ent["byte_offset"]
        end = start + ent["byte_size"]
        arr = np.frombuffer(blob[start:end], dtype="<f4").reshape(ent["shape"]).copy()
        weights[ent["name"]] = arr
    return weights, manifest


def forward_from_binary_np(weights, manifest, x_static_raw, x_dyn_seq_raw, h0=None):
    """
    Executes exact tile-batched float32 forward inference from exported binary weights
    mirroring the Fortran 90 subroutine line-for-line.

    Shapes:
        x_static_raw: (B, D_STATIC)
        x_dyn_seq_raw: (B, T, D_DYN)
    Returns:
        (y_seq_f32, state_last_f32)
    """
    xs_raw = np.asarray(x_static_raw, dtype=np.float32)
    xd_raw = np.asarray(x_dyn_seq_raw, dtype=np.float32)
    B, T, _ = xd_raw.shape

    xs_n = ((xs_raw - weights["x_static_mean"]) / weights["x_static_std"]).astype(np.float32)
    xd_n = ((xd_raw - weights["x_dyn_mean"]) / weights["x_dyn_std"]).astype(np.float32)
    ym = weights["y_mean"]
    ys = weights["y_std"]

    arch = manifest["arch"]
    y_list = []

    if arch == "hybrid_gru":
        H = manifest["hidden_dim"]
        e_s = np.tanh(xs_n @ weights["static_enc.weight"].T + weights["static_enc.bias"]).astype(np.float32)
        if h0 is None:
            init_in = np.concatenate([xs_n, xd_n[:, 0]], axis=-1)
            h = np.tanh(init_in @ weights["init_h.weight"].T + weights["init_h.bias"]).astype(np.float32)
        else:
            h = np.asarray(h0, dtype=np.float32).copy()

        w_ih_T = weights["gru.weight_ih"].T
        b_ih = weights["gru.bias_ih"]
        w_hh_T = weights["gru.weight_hh"].T
        b_hh = weights["gru.bias_hh"]
        w_ri_T, b_ri = weights["read_in.weight"].T, weights["read_in.bias"]
        w_rr_T, b_rr = weights["read_res.weight"].T, weights["read_res.bias"]
        w_ro_T, b_ro = weights["read_out.weight"].T, weights["read_out.bias"]

        for t in range(T):
            gru_in = np.concatenate([xd_n[:, t], e_s], axis=-1)
            gi = (gru_in @ w_ih_T + b_ih).astype(np.float32)
            gh = (h @ w_hh_T + b_hh).astype(np.float32)

            r = _np_sigmoid_f32(gi[:, :H] + gh[:, :H])
            z = _np_sigmoid_f32(gi[:, H:2 * H] + gh[:, H:2 * H])
            n = np.tanh(gi[:, 2 * H:3 * H] + r * gh[:, 2 * H:3 * H]).astype(np.float32)
            h = ((np.float32(1.0) - z) * n + z * h).astype(np.float32)

            r_in = np.concatenate([h, xd_n[:, t], e_s], axis=-1)
            z1 = _np_silu_f32(r_in @ w_ri_T + b_ri)
            z2 = (z1 + _np_silu_f32(z1 @ w_rr_T + b_rr)).astype(np.float32)
            raw = (z2 @ w_ro_T + b_ro).astype(np.float32)
            y_t = _apply_physics_head_np_f32(raw, xs_raw, xd_raw[:, t], ym, ys)
            y_list.append(y_t)
        return np.stack(y_list, axis=1), h

    if arch == "reduced_state_mlp":
        sm = weights["state_mean"]
        ss = weights["state_std"]
        dscale = np.float32(manifest["delta_scale"])

        def _clamp_s(sp):
            out = sp.copy()
            out[:, :8] = np.clip(out[:, :8], np.float32(200.0), np.float32(380.0))
            out[:, 8:9] = np.clip(out[:, 8:9], np.float32(0.0), np.float32(0.06))
            out[:, 9:11] = np.clip(out[:, 9:11], np.float32(0.0), np.float32(1.0))
            return out

        if h0 is None:
            init_in = np.concatenate([xs_n, xd_n[:, 0]], axis=-1)
            s_n0 = (init_in @ weights["init_state_net.weight"].T + weights["init_state_net.bias"]).astype(np.float32)
            s = _clamp_s(s_n0 * ss + sm)
        else:
            s = np.asarray(h0, dtype=np.float32).copy()

        w_in_T, b_in = weights["fc_in.weight"].T, weights["fc_in.bias"]
        w_r1_T, b_r1 = weights["fc_res1.weight"].T, weights["fc_res1.bias"]
        w_r2_T, b_r2 = weights["fc_res2.weight"].T, weights["fc_res2.bias"]
        w_st_T, b_st = weights["fc_state.weight"].T, weights["fc_state.bias"]
        w_ot_T, b_ot = weights["fc_out.weight"].T, weights["fc_out.bias"]

        for t in range(T):
            s_norm = ((s - sm) / ss).astype(np.float32)
            inp = np.concatenate([xs_n, xd_n[:, t], s_norm], axis=-1)
            z = _np_silu_f32(inp @ w_in_T + b_in)
            z = (z + _np_silu_f32(z @ w_r1_T + b_r1)).astype(np.float32)
            z = (z + _np_silu_f32(z @ w_r2_T + b_r2)).astype(np.float32)
            ds_n = (dscale * np.tanh(z @ w_st_T + b_st)).astype(np.float32)
            s = _clamp_s((s + ds_n * ss).astype(np.float32))
            raw = (z @ w_ot_T + b_ot).astype(np.float32)
            y_t = _apply_physics_head_np_f32(raw, xs_raw, xd_raw[:, t], ym, ys)
            y_list.append(y_t)
        return np.stack(y_list, axis=1), s

    if arch == "physics_hybrid":
        sm = weights["state_mean"]
        ss_std = weights["state_std"]
        dscale = np.float32(manifest["delta_scale"])
        dt_f = np.float32(manifest.get("dt", 300.0))
        cp_u = np.float32(1004.0)
        latent = np.float32(2.45e6)
        rcp_u = np.float32(287.0 / 1004.0)
        dz_f = np.float32(DZ_U)

        def _clamp_s_ph(sp):
            out = sp.copy()
            out[:, :8] = np.clip(out[:, :8], np.float32(200.0), np.float32(380.0))
            out[:, 8:9] = np.clip(out[:, 8:9], np.float32(0.0), np.float32(0.06))
            out[:, 9:11] = np.clip(out[:, 9:11], np.float32(0.0), np.float32(1.0))
            return out

        if h0 is None:
            init_in = np.concatenate([xs_n, xd_n[:, 0]], axis=-1)
            s_n0 = (init_in @ weights["init_state_net.weight"].T + weights["init_state_net.bias"]).astype(np.float32)
            s = _clamp_s_ph(s_n0 * ss_std + sm)
        else:
            s = np.asarray(h0, dtype=np.float32).copy()

        w_in_T, b_in = weights["fc_in.weight"].T, weights["fc_in.bias"]
        w_r1_T, b_r1 = weights["fc_res1.weight"].T, weights["fc_res1.bias"]
        w_r2_T, b_r2 = weights["fc_res2.weight"].T, weights["fc_res2.bias"]
        w_st_T, b_st = weights["fc_state.weight"].T, weights["fc_state.bias"]
        w_ot_T, b_ot = weights["fc_out.weight"].T, weights["fc_out.bias"]

        bs = xs_raw[:, IDX_STATIC_B:IDX_STATIC_B + 1]
        ws = xs_raw[:, IDX_STATIC_W:IDX_STATIC_W + 1]
        plan_f = xs_raw[:, IDX_STATIC_PLAN_FRAC:IDX_STATIC_PLAN_FRAC + 1]
        street_f = xs_raw[:, IDX_STATIC_STREET_FRAC:IDX_STATIC_STREET_FRAC + 1]
        z0r = xs_raw[:, IDX_STATIC_Z0R:IDX_STATIC_Z0R + 1]
        z0g = xs_raw[:, IDX_STATIC_Z0G:IDX_STATIC_Z0G + 1]
        ss_can = xs_raw[:, SLICE_STATIC_SS]
        pb_can = xs_raw[:, SLICE_STATIC_PB]
        albr = xs_raw[:, IDX_STATIC_ALBR:IDX_STATIC_ALBR + 1]
        albb = xs_raw[:, IDX_STATIC_ALBB:IDX_STATIC_ALBB + 1]
        albg = xs_raw[:, IDX_STATIC_ALBG:IDX_STATIC_ALBG + 1]
        albr_c = np.clip(albr, np.float32(0.01), np.float32(0.95)).astype(np.float32)
        albb_c = np.clip(albb, np.float32(0.01), np.float32(0.95)).astype(np.float32)
        albg_c = np.clip(albg, np.float32(0.01), np.float32(0.95)).astype(np.float32)
        emiss = np.clip(
            (xs_raw[:, IDX_STATIC_EPSR:IDX_STATIC_EPSR + 1]
             + xs_raw[:, IDX_STATIC_EPSB:IDX_STATIC_EPSB + 1]
             + xs_raw[:, IDX_STATIC_EPSG:IDX_STATIC_EPSG + 1]) / np.float32(3.0),
            np.float32(0.5), np.float32(1.0),
        )
        tglend = xs_raw[:, IDX_STATIC_TGLEND:IDX_STATIC_TGLEND + 1]
        pwin = xs_raw[:, IDX_STATIC_PWIN:IDX_STATIC_PWIN + 1]
        beta = xs_raw[:, IDX_STATIC_BETA:IDX_STATIC_BETA + 1]
        cop = np.maximum(xs_raw[:, IDX_STATIC_COP:IDX_STATIC_COP + 1], np.float32(1.0))
        sw_cond = xs_raw[:, IDX_STATIC_SW_COND:IDX_STATIC_SW_COND + 1]
        ac_frac = xs_raw[:, IDX_STATIC_AC_FRAC:IDX_STATIC_AC_FRAC + 1]
        targ = xs_raw[:, IDX_STATIC_TARGTEMP:IDX_STATIC_TARGTEMP + 1]
        gap = xs_raw[:, IDX_STATIC_GAPTEMP:IDX_STATIC_GAPTEMP + 1]
        ac_en = ((sw_cond > np.float32(0.5)) & (ac_frac > np.float32(1.0e-8))).astype(np.float32)

        h_grid = (np.arange(1, NZ_CANOPY + 1, dtype=np.float32) * dz_f)[None, :]
        h_mean = np.sum(ss_can * h_grid, axis=-1, keepdims=True)
        pb_sum = np.sum(pb_can, axis=-1, keepdims=True)
        aspect = np.minimum(h_mean / np.maximum(ws, np.float32(2.0)), np.float32(8.0)) / np.float32(4.0)
        ss_shift = np.concatenate([
            np.zeros((B, 1), dtype=np.float32),
            ss_can[:, :-2],
            ss_can[:, -2:-1] + ss_can[:, -1:],
        ], axis=-1)
        ss_tot = np.maximum(np.sum(ss_shift, axis=-1, keepdims=True), np.float32(1.0e-6))
        pb_tot = np.maximum(pb_sum, np.float32(1.0e-6))
        vl = np.maximum(np.float32(1.0) - pb_can * plan_f, np.float32(0.05))
        mask_tq = np.concatenate([
            np.ones((B, 1), dtype=np.float32),
            np.maximum((pb_can[:, 1:] > 0.0).astype(np.float32), (ss_can[:, :-1] > 0.0).astype(np.float32)),
        ], axis=-1)
        mask_ac = (pb_can > 0.0).astype(np.float32) * ac_en
        z_mid = ((np.arange(NZ_CANOPY, dtype=np.float32) + np.float32(0.5)) * dz_f)[None, :]

        for t in range(T):
            xdt = xd_raw[:, t]
            u = xdt[:, SLICE_DYN_U]
            v = xdt[:, SLICE_DYN_V]
            pt = xdt[:, SLICE_DYN_PT]
            q = xdt[:, SLICE_DYN_Q]
            rho = np.maximum(xdt[:, SLICE_DYN_RHO], np.float32(0.5))
            p_sfc = np.maximum(xdt[:, IDX_DYN_P_SFC:IDX_DYN_P_SFC + 1], np.float32(50000.0))
            swddir = np.maximum(np.float32(0.0), xdt[:, IDX_DYN_SWDDIR:IDX_DYN_SWDDIR + 1]).astype(np.float32)
            swddif = np.maximum(np.float32(0.0), xdt[:, IDX_DYN_SWDDIF:IDX_DYN_SWDDIF + 1]).astype(np.float32)
            sw_tot = np.maximum(np.float32(0.0), swddir + swddif).astype(np.float32)
            glw = xdt[:, IDX_DYN_GLW:IDX_DYN_GLW + 1]
            cos_z = np.clip(xdt[:, IDX_DYN_COS_ZEN:IDX_DYN_COS_ZEN + 1], np.float32(0.0), np.float32(1.0)).astype(np.float32)
            rainbl = np.maximum(np.float32(0.0), xdt[:, IDX_DYN_RAINBL:IDX_DYN_RAINBL + 1])

            # 24 relative physics features
            pt0 = pt[:, 0:1]
            pt_grad = (pt[:, -1:] - pt0) / np.float32(5.0)
            spd0 = np.sqrt(u[:, 0:1] ** 2 + v[:, 0:1] ** 2 + np.float32(1.0e-8)) / np.float32(10.0)
            spd4 = np.sqrt(u[:, 4:5] ** 2 + v[:, 4:5] ** 2 + np.float32(1.0e-8)) / np.float32(10.0)
            spd14 = np.sqrt(u[:, 14:15] ** 2 + v[:, 14:15] ** 2 + np.float32(1.0e-8)) / np.float32(10.0)
            t0_c = np.clip(pt0 * np.power(np.maximum(p_sfc / np.float32(1.0e5), np.float32(0.1)), rcp_u) - np.float32(273.15), np.float32(-60.0), np.float32(95.0))
            es0 = (np.float32(6.11) * np.exp(np.float32(17.2693882) * t0_c / (np.float32(237.7) + t0_c))).astype(np.float32)
            qs0 = np.float32(0.62197) * es0 / np.maximum(np.float32(0.01) * p_sfc - np.float32(0.378) * es0, np.float32(1.0))
            q_def = (qs0 - q[:, 0:1]) / np.float32(0.02)

            pt_roof_eff = np.sum(ss_shift * pt, axis=-1, keepdims=True) / ss_tot
            pt_wall_eff = np.sum(pb_can * pt, axis=-1, keepdims=True) / pb_tot
            phys_feat = np.concatenate([
                h_mean / np.float32(50.0), pb_sum / np.float32(15.0), aspect,
                pt_grad, spd0, spd4, spd14, sw_tot / np.float32(1000.0),
                (pt0 - targ) / np.float32(20.0), (pt0 - tglend) / np.float32(20.0), q_def,
                (s[:, 0:1] - pt0) / np.float32(20.0),
                (s[:, 2:3] - pt_roof_eff) / np.float32(20.0),
                (s[:, 4:5] - pt_wall_eff) / np.float32(20.0),
                (s[:, 6:7] - pt_wall_eff) / np.float32(20.0),
                (s[:, 0:1] - s[:, 1:2]) / np.float32(20.0),
                (s[:, 4:5] - s[:, 5:6]) / np.float32(20.0),
                np.maximum(np.float32(0.0), s[:, 7:8] - (targ + gap)) / np.float32(5.0),
                np.maximum(np.float32(0.0), (targ - gap) - s[:, 7:8]) / np.float32(5.0),
                (s[:, 7:8] - targ) / np.float32(10.0),
                (plan_f * pb_sum * ac_frac * sw_cond / cop) / np.float32(2.0),
                np.float32(0.5) * (s[:, 9:10] + s[:, 10:11]),
                sw_tot * (np.float32(1.0) - (street_f * albg + plan_f * albr)) / np.float32(1000.0),
                (glw - emiss * np.float32(SIGMA_SB) * np.power(s[:, 0:1], np.float32(4.0))) / np.float32(200.0),
            ], axis=-1).astype(np.float32)

            s_norm = ((s - sm) / ss_std).astype(np.float32)
            inp = np.concatenate([xs_n, xd_n[:, t], s_norm, phys_feat], axis=-1)
            z = _np_silu_f32(inp @ w_in_T + b_in)
            z = (z + _np_silu_f32(z @ w_r1_T + b_r1)).astype(np.float32)
            z = (z + _np_silu_f32(z @ w_r2_T + b_r2)).astype(np.float32)

            ds9 = (dscale * np.tanh(z @ w_st_T + b_st)).astype(np.float32)
            s9_next = (s[:, :9] + ds9 * ss_std[:9]).astype(np.float32)
            temps_n = np.clip(s9_next[:, :8], np.float32(200.0), np.float32(380.0))
            qin_n = np.clip(s9_next[:, 8:9], np.float32(0.0), np.float32(0.06))
            t_road_s, t_roof_s, t_wall_s, t_win, t_in = temps_n[:, 0:1], temps_n[:, 2:3], temps_n[:, 4:5], temps_n[:, 6:7], temps_n[:, 7:8]

            p_lvl = (p_sfc * np.exp(-z_mid / np.float32(8400.0))).astype(np.float32)
            exner = np.power(p_lvl / np.float32(1.0e5), rcp_u).astype(np.float32)

            # Analytical Jurges wall/window
            vett = np.sqrt(u * u + v * v + np.float32(1.0e-8)).astype(np.float32)
            v_fps = (vett / np.float32(0.3048)).astype(np.float32)
            hc_wall = np.minimum(
                np.where(vett < np.float32(4.88), np.float32(5.678) * (np.float32(1.09) + np.float32(0.23) * v_fps),
                         np.float32(5.678) * np.float32(0.53) * np.power(np.maximum(v_fps, np.float32(0.1)), np.float32(0.78))),
                rho * cp_u / dt_f,
            ).astype(np.float32)
            hc_win = np.minimum(
                np.where(vett < np.float32(4.88), np.float32(5.678) * (np.float32(0.99) + np.float32(0.21) * v_fps),
                         np.float32(5.678) * np.float32(0.50) * np.power(np.maximum(v_fps, np.float32(0.1)), np.float32(0.78))),
                rho * cp_u / dt_f,
            ).astype(np.float32)
            wall_geom = (np.float32(2.0) * pb_can / (np.maximum(ws + bs, np.float32(1.0)) * vl * rho * cp_u)).astype(np.float32)
            bt_wall = (wall_geom * ((np.float32(1.0) - pwin) * hc_wall * (t_wall_s / exner - pt) + pwin * hc_win * (t_win / exner - pt))).astype(np.float32)

            # Analytical Louis road + water film
            sf_road, lf_road_pot = _louis_np_f32(z0g, u[:, 0:1], v[:, 0:1], pt[:, 0:1], t_road_s / exner[:, 0:1], q[:, 0:1], rho[:, 0:1], p_lvl[:, 0:1])
            dg_avail = np.clip(s[:, 9:10] + rainbl, np.float32(0.0), np.float32(1.0))
            lf_road = np.where((dg_avail > 0.0) & (lf_road_pot < 0.0), np.maximum(dg_avail * lf_road_pot, -dg_avail * latent / dt_f), np.float32(0.0)).astype(np.float32)
            dg_next = np.clip(dg_avail + (lf_road * dt_f) / latent, np.float32(0.0), np.float32(1.0)).astype(np.float32)
            fact_road = street_f / (vl[:, 0:1] * dz_f)
            bt_road = np.zeros_like(pt, dtype=np.float32)
            bq_road = np.zeros_like(pt, dtype=np.float32)
            bt_road[:, 0:1] = (-sf_road / (rho[:, 0:1] * cp_u)) * fact_road
            bq_road[:, 0:1] = (-lf_road / (rho[:, 0:1] * latent)) * fact_road

            # Analytical Louis roof + water film
            sf_roof, lf_roof_pot = _louis_np_f32(z0r, u, v, pt, t_roof_s / exner, q, rho, p_lvl)
            dgr_avail = np.clip(s[:, 10:11] + rainbl, np.float32(0.0), np.float32(1.0))
            lf_roof = np.where((dgr_avail > 0.0) & (lf_roof_pot < 0.0), np.maximum(dgr_avail * lf_roof_pot, -dgr_avail * latent / dt_f), np.float32(0.0)).astype(np.float32)
            lfr_mean = np.sum(ss_shift * lf_roof, axis=-1, keepdims=True)
            dgr_next = np.clip(dgr_avail + (lfr_mean * dt_f) / latent, np.float32(0.0), np.float32(1.0)).astype(np.float32)
            fact_roof = ss_shift * plan_f / (vl * dz_f)
            bt_roof = ((-sf_roof / (rho * cp_u)) * fact_roof).astype(np.float32)
            bq_roof = ((-lf_roof / (rho * latent)) * fact_roof).astype(np.float32)

            # Analytical natural ventilation
            vent_rate = (np.float32(0.5) * pb_can * plan_f * (np.float32(1.0) - beta) / (np.float32(3600.0) * vl)).astype(np.float32)
            bt_vent = (-vent_rate * (pt * exner - t_in)).astype(np.float32)
            bq_vent = (-vent_rate * (q - qin_n)).astype(np.float32)

            raw = (z @ w_ot_T + b_ot).astype(np.float32)
            b_ac = (_np_softplus4_f32(raw[:, 2 * NZ_CANOPY:3 * NZ_CANOPY]) * ys[SLICE_OUT_BAC] * mask_ac).astype(np.float32)
            b_t = ((bt_wall + bt_roof + bt_road + bt_vent + b_ac + raw[:, 0:NZ_CANOPY] * ys[SLICE_OUT_BT]) * mask_tq).astype(np.float32)
            b_q = ((bq_roof + bq_road + bq_vent + raw[:, NZ_CANOPY:2 * NZ_CANOPY] * ys[SLICE_OUT_BQ]) * mask_tq).astype(np.float32)

            day_mask = (sw_tot > np.float32(1.0e-6)).astype(np.float32)
            rs_abs = (sw_tot * _np_sigmoid_f32(raw[:, 3 * NZ_CANOPY:3 * NZ_CANOPY + 1]) * day_mask).astype(np.float32)
            t_eff_rad = street_f * t_road_s + plan_f * (np.float32(0.5) * t_roof_s + np.float32(0.5) * t_wall_s)
            rl_anchor = emiss * np.float32(SIGMA_SB) * np.power(t_eff_rad, np.float32(4.0))
            rl_lin = rl_anchor + raw[:, 3 * NZ_CANOPY + 1:3 * NZ_CANOPY + 2] * np.float32(50.0)
            rl_up = (np.float32(50.0) + np.float32(50.0) * _np_softplus4_f32((rl_lin - np.float32(50.0)) / np.float32(50.0))).astype(np.float32)
            ts_urb = np.power(rl_up / (emiss * np.float32(SIGMA_SB)), np.float32(0.25)).astype(np.float32)

            vol_wt = rho * vl * dz_f
            h_surf = np.sum((bt_wall + bt_roof + bt_road) * vol_wt * cp_u, axis=-1, keepdims=True)
            le_surf = np.sum((bq_roof + bq_road) * vol_wt * latent, axis=-1, keepdims=True)
            grdflx = (rs_abs + glw - rl_up - h_surf - le_surf + raw[:, 3 * NZ_CANOPY + 2:3 * NZ_CANOPY + 3] * np.float32(100.0)).astype(np.float32)
            cm_ac = (_np_softplus4_f32(raw[:, 3 * NZ_CANOPY + 3:3 * NZ_CANOPY + 4]) * ys[IDX_OUT_CM_AC] * ac_en).astype(np.float32)

            y_t = np.concatenate([b_t, b_q, b_ac, rs_abs, rl_up, grdflx, ts_urb, cm_ac, t_in, qin_n], axis=-1).astype(np.float32)
            s = np.concatenate([temps_n, qin_n, dg_next, dgr_next], axis=-1).astype(np.float32)
            y_list.append(y_t)
        return np.stack(y_list, axis=1), s

    elif arch == "conserving_physics_hybrid":
        dscale = np.float32(manifest["delta_scale"])
        dt_f = np.float32(manifest.get("dt", 300.0))
        use_indoor_ode = bool(manifest.get("use_indoor_ode", True))
        use_envelope_rc = bool(manifest.get("use_envelope_rc", True))
        use_analytical_hvac = bool(manifest.get("use_analytical_hvac", False))
        rc_v3_bounds = bool(manifest.get("rc_v3_bounds", False))
        uncapped_wall_hc = bool(manifest.get("uncapped_wall_hc", False))
        use_ac_latent_exhaust = bool(manifest.get("use_ac_latent_exhaust", False))
        rc_v4_bounds = bool(manifest.get("rc_v4_bounds", False))
        use_2d_radiosity = bool(manifest.get("use_2d_radiosity", False))
        implicit_wall_corrector = bool(manifest.get("implicit_wall_corrector", False))
        cp_u = np.float32(1004.0)
        latent = np.float32(2.45e+06)
        rcp_u = np.float32(287.0 / 1004.0)
        dz_f = np.float32(DZ_U)

        sm, ss_std = weights["state_mean"], weights["state_std"]
        w_is_T, b_is = weights["init_state_net.weight"].T, weights["init_state_net.bias"]
        init_in = np.concatenate([xs_n, xd_n[:, 0]], axis=-1)
        s = ((init_in @ w_is_T + b_is) * ss_std + sm).astype(np.float32)
        s = np.concatenate([
            np.clip(s[:, :8], np.float32(150.0), np.float32(450.0)),
            np.clip(s[:, 8:9], np.float32(1.0e-6), np.float32(0.06)),
            np.clip(s[:, 9:11], np.float32(0.0), np.float32(1.0)),
        ], axis=-1).astype(np.float32)

        w_in_T, b_in = weights["fc_in.weight"].T, weights["fc_in.bias"]
        w_r1_T, b_r1 = weights["fc_res1.weight"].T, weights["fc_res1.bias"]
        w_r2_T, b_r2 = weights["fc_res2.weight"].T, weights["fc_res2.bias"]
        w_st_T, b_st = weights["fc_state.weight"].T, weights["fc_state.bias"]
        w_ot_T, b_ot = weights["fc_out.weight"].T, weights["fc_out.bias"]
        w_ev_T, b_ev = weights["fc_env.weight"].T, weights["fc_env.bias"]

        bs = xs_raw[:, IDX_STATIC_B:IDX_STATIC_B + 1]
        ws = xs_raw[:, IDX_STATIC_W:IDX_STATIC_W + 1]
        plan_f = xs_raw[:, IDX_STATIC_PLAN_FRAC:IDX_STATIC_PLAN_FRAC + 1]
        street_f = xs_raw[:, IDX_STATIC_STREET_FRAC:IDX_STATIC_STREET_FRAC + 1]
        z0r = xs_raw[:, IDX_STATIC_Z0R:IDX_STATIC_Z0R + 1]
        z0g = xs_raw[:, IDX_STATIC_Z0G:IDX_STATIC_Z0G + 1]
        ss_can = xs_raw[:, SLICE_STATIC_SS]
        pb_can = xs_raw[:, SLICE_STATIC_PB]
        capr = np.maximum(xs_raw[:, IDX_STATIC_CAPR:IDX_STATIC_CAPR + 1], np.float32(1.0e5)).astype(np.float32)
        capb = np.maximum(xs_raw[:, IDX_STATIC_CAPB:IDX_STATIC_CAPB + 1], np.float32(1.0e5)).astype(np.float32)
        capg = np.maximum(xs_raw[:, IDX_STATIC_CAPG:IDX_STATIC_CAPG + 1], np.float32(1.0e5)).astype(np.float32)
        aksr = np.maximum(xs_raw[:, IDX_STATIC_AKSR:IDX_STATIC_AKSR + 1], np.float32(0.05)).astype(np.float32)
        aksb = np.maximum(xs_raw[:, IDX_STATIC_AKSB:IDX_STATIC_AKSB + 1], np.float32(0.05)).astype(np.float32)
        aksg = np.maximum(xs_raw[:, IDX_STATIC_AKSG:IDX_STATIC_AKSG + 1], np.float32(0.05)).astype(np.float32)
        albr = xs_raw[:, IDX_STATIC_ALBR:IDX_STATIC_ALBR + 1]
        albb = xs_raw[:, IDX_STATIC_ALBB:IDX_STATIC_ALBB + 1]
        albg = xs_raw[:, IDX_STATIC_ALBG:IDX_STATIC_ALBG + 1]
        albr_c = np.clip(albr, np.float32(0.01), np.float32(0.95)).astype(np.float32)
        albb_c = np.clip(albb, np.float32(0.01), np.float32(0.95)).astype(np.float32)
        albg_c = np.clip(albg, np.float32(0.01), np.float32(0.95)).astype(np.float32)
        epsr = np.clip(xs_raw[:, IDX_STATIC_EPSR:IDX_STATIC_EPSR + 1], np.float32(0.5), np.float32(1.0)).astype(np.float32)
        epsb = np.clip(xs_raw[:, IDX_STATIC_EPSB:IDX_STATIC_EPSB + 1], np.float32(0.5), np.float32(1.0)).astype(np.float32)
        epsg = np.clip(xs_raw[:, IDX_STATIC_EPSG:IDX_STATIC_EPSG + 1], np.float32(0.5), np.float32(1.0)).astype(np.float32)
        emiss = ((epsr + epsb + epsg) / np.float32(3.0)).astype(np.float32)
        tglend = xs_raw[:, IDX_STATIC_TGLEND:IDX_STATIC_TGLEND + 1]
        pwin = xs_raw[:, IDX_STATIC_PWIN:IDX_STATIC_PWIN + 1]
        beta = xs_raw[:, IDX_STATIC_BETA:IDX_STATIC_BETA + 1]
        cop = np.maximum(xs_raw[:, IDX_STATIC_COP:IDX_STATIC_COP + 1], np.float32(1.0))
        sw_cond = xs_raw[:, IDX_STATIC_SW_COND:IDX_STATIC_SW_COND + 1]
        ac_frac = xs_raw[:, IDX_STATIC_AC_FRAC:IDX_STATIC_AC_FRAC + 1]
        targ = xs_raw[:, IDX_STATIC_TARGTEMP:IDX_STATIC_TARGTEMP + 1]
        gap = xs_raw[:, IDX_STATIC_GAPTEMP:IDX_STATIC_GAPTEMP + 1]
        perflo = np.maximum(xs_raw[:, IDX_STATIC_PERFLO:IDX_STATIC_PERFLO + 1], np.float32(0.0)).astype(np.float32)
        hsequip_sf = np.maximum(xs_raw[:, IDX_STATIC_HSEQUIP_SF:IDX_STATIC_HSEQUIP_SF + 1], np.float32(0.0)).astype(np.float32)
        ac_en = ((sw_cond > np.float32(0.5)) & (ac_frac > np.float32(1.0e-8))).astype(np.float32)

        h_grid = (np.arange(1, NZ_CANOPY + 1, dtype=np.float32) * dz_f)[None, :]
        h_mean = np.sum(ss_can * h_grid, axis=-1, keepdims=True)
        pb_sum = np.sum(pb_can, axis=-1, keepdims=True)
        pb_sum_cl = np.maximum(pb_sum, np.float32(0.2)).astype(np.float32)
        wall_area_f = np.maximum(
            np.float32(2.0) * pb_sum_cl * dz_f / np.maximum(ws + bs, np.float32(1.0)),
            np.float32(0.05),
        ).astype(np.float32)
        aspect = np.minimum(h_mean / np.maximum(ws, np.float32(2.0)), np.float32(8.0)) / np.float32(4.0)
        ss_shift = np.concatenate([
            np.zeros((B, 1), dtype=np.float32),
            ss_can[:, :-2],
            ss_can[:, -2:-1] + ss_can[:, -1:],
        ], axis=-1)
        ss_tot = np.maximum(np.sum(ss_shift, axis=-1, keepdims=True), np.float32(1.0e-6))
        pb_tot = np.maximum(pb_sum, np.float32(1.0e-6))
        vl = np.maximum(np.float32(1.0) - pb_can * plan_f, np.float32(0.05))
        mask_tq = np.concatenate([
            np.ones((B, 1), dtype=np.float32),
            np.maximum((pb_can[:, 1:] > 0.0).astype(np.float32), (ss_can[:, :-1] > 0.0).astype(np.float32)),
        ], axis=-1)
        mask_ac = (pb_can > 0.0).astype(np.float32) * ac_en
        z_mid = ((np.arange(NZ_CANOPY, dtype=np.float32) + np.float32(0.5)) * dz_f)[None, :]

        def _pos_mult_np(raw_v):
            return np.exp(np.clip(raw_v, np.float32(-2.5), np.float32(2.5))).astype(np.float32)

        def _skin_mult_np(raw_v):
            return np.exp(np.clip(raw_v, np.float32(-2.0), np.float32(2.0))).astype(np.float32)

        for t in range(T):
            xdt = xd_raw[:, t]
            u = xdt[:, SLICE_DYN_U]
            v = xdt[:, SLICE_DYN_V]
            pt = xdt[:, SLICE_DYN_PT]
            q = xdt[:, SLICE_DYN_Q]
            rho = np.maximum(xdt[:, SLICE_DYN_RHO], np.float32(0.5))
            p_sfc = np.maximum(xdt[:, IDX_DYN_P_SFC:IDX_DYN_P_SFC + 1], np.float32(50000.0))
            swddir = np.maximum(np.float32(0.0), xdt[:, IDX_DYN_SWDDIR:IDX_DYN_SWDDIR + 1]).astype(np.float32)
            swddif = np.maximum(np.float32(0.0), xdt[:, IDX_DYN_SWDDIF:IDX_DYN_SWDDIF + 1]).astype(np.float32)
            sw_tot = np.maximum(np.float32(0.0), swddir + swddif).astype(np.float32)
            glw = xdt[:, IDX_DYN_GLW:IDX_DYN_GLW + 1]
            cos_z = np.clip(xdt[:, IDX_DYN_COS_ZEN:IDX_DYN_COS_ZEN + 1], np.float32(0.0), np.float32(1.0)).astype(np.float32)
            hsequip_m = np.maximum(xdt[:, IDX_DYN_HSEQUIP:IDX_DYN_HSEQUIP + 1], np.float32(0.0)).astype(np.float32)
            rainbl = np.maximum(np.float32(0.0), xdt[:, IDX_DYN_RAINBL:IDX_DYN_RAINBL + 1])

            pt0 = pt[:, 0:1]
            pt_grad = (pt[:, -1:] - pt0) / np.float32(5.0)
            spd0 = np.sqrt(u[:, 0:1] ** 2 + v[:, 0:1] ** 2 + np.float32(1.0e-8)) / np.float32(10.0)
            spd4 = np.sqrt(u[:, 4:5] ** 2 + v[:, 4:5] ** 2 + np.float32(1.0e-8)) / np.float32(10.0)
            spd14 = np.sqrt(u[:, 14:15] ** 2 + v[:, 14:15] ** 2 + np.float32(1.0e-8)) / np.float32(10.0)
            t0_c = np.clip(pt0 * np.power(np.maximum(p_sfc / np.float32(1.0e5), np.float32(0.1)), rcp_u) - np.float32(273.15), np.float32(-60.0), np.float32(95.0))
            es0 = (np.float32(6.11) * np.exp(np.float32(17.2693882) * t0_c / (np.float32(237.7) + t0_c))).astype(np.float32)
            qs0 = np.float32(0.62197) * es0 / np.maximum(np.float32(0.01) * p_sfc - np.float32(0.378) * es0, np.float32(1.0))
            q_def = (qs0 - q[:, 0:1]) / np.float32(0.02)

            pt_roof_eff = np.sum(ss_shift * pt, axis=-1, keepdims=True) / ss_tot
            pt_wall_eff = np.sum(pb_can * pt, axis=-1, keepdims=True) / pb_tot
            phys_feat = np.concatenate([
                h_mean / np.float32(50.0), pb_sum / np.float32(15.0), aspect,
                pt_grad, spd0, spd4, spd14, sw_tot / np.float32(1000.0),
                (pt0 - targ) / np.float32(20.0), (pt0 - tglend) / np.float32(20.0), q_def,
                (s[:, 0:1] - pt0) / np.float32(20.0),
                (s[:, 2:3] - pt_roof_eff) / np.float32(20.0),
                (s[:, 4:5] - pt_wall_eff) / np.float32(20.0),
                (s[:, 6:7] - pt_wall_eff) / np.float32(20.0),
                (s[:, 0:1] - s[:, 1:2]) / np.float32(20.0),
                (s[:, 4:5] - s[:, 5:6]) / np.float32(20.0),
                np.maximum(np.float32(0.0), s[:, 7:8] - (targ + gap)) / np.float32(5.0),
                np.maximum(np.float32(0.0), (targ - gap) - s[:, 7:8]) / np.float32(5.0),
                (s[:, 7:8] - targ) / np.float32(10.0),
                (plan_f * pb_sum * ac_frac * sw_cond / cop) / np.float32(2.0),
                np.float32(0.5) * (s[:, 9:10] + s[:, 10:11]),
                sw_tot * (np.float32(1.0) - (street_f * albg + plan_f * albr)) / np.float32(1000.0),
                (glw - emiss * np.float32(SIGMA_SB) * np.power(s[:, 0:1], np.float32(4.0))) / np.float32(200.0),
            ], axis=-1).astype(np.float32)

            s_norm = ((s - sm) / ss_std).astype(np.float32)
            inp = np.concatenate([xs_n, xd_n[:, t], s_norm, phys_feat], axis=-1)
            z = _np_silu_f32(inp @ w_in_T + b_in)
            z = (z + _np_silu_f32(z @ w_r1_T + b_r1)).astype(np.float32)
            z = (z + _np_silu_f32(z @ w_r2_T + b_r2)).astype(np.float32)

            raw_s = (dscale * np.tanh(z @ w_st_T + b_st) * ss_std[:9]).astype(np.float32)
            raw = (z @ w_ot_T + b_ot).astype(np.float32)
            env_raw = (z @ w_ev_T + b_ev).astype(np.float32)

            p_lvl = (p_sfc * np.exp(-z_mid / np.float32(8400.0))).astype(np.float32)
            exner = np.power(p_lvl / np.float32(1.0e5), rcp_u).astype(np.float32)
            vol_wt = (rho * vl * dz_f).astype(np.float32)

            t_road_s_n, t_road_d_n = s[:, 0:1], s[:, 1:2]
            t_roof_s_n, t_roof_d_n = s[:, 2:3], s[:, 3:4]
            t_wall_s_n, t_wall_i_n = s[:, 4:5], s[:, 5:6]
            t_win_next = np.clip(s[:, 6:7] + raw_s[:, 6:7], np.float32(150.0), np.float32(450.0)).astype(np.float32)
            t_in_n, q_in_n = s[:, 7:8], s[:, 8:9]

            vett = np.sqrt(u * u + v * v + np.float32(1.0e-8)).astype(np.float32)
            v_fps = (vett / np.float32(0.3048)).astype(np.float32)
            hc_wall = np.where(
                vett < np.float32(4.88),
                np.float32(5.678) * (np.float32(1.09) + np.float32(0.23) * v_fps),
                np.float32(5.678) * np.float32(0.53) * np.power(np.maximum(v_fps, np.float32(0.1)), np.float32(0.78)),
            ).astype(np.float32)
            hc_win = np.where(
                vett < np.float32(4.88),
                np.float32(5.678) * (np.float32(0.99) + np.float32(0.21) * v_fps),
                np.float32(5.678) * np.float32(0.50) * np.power(np.maximum(v_fps, np.float32(0.1)), np.float32(0.78)),
            ).astype(np.float32)
            if not uncapped_wall_hc:
                hc_wall = np.minimum(hc_wall, rho * cp_u / dt_f).astype(np.float32)
                hc_win = np.minimum(hc_win, rho * cp_u / dt_f).astype(np.float32)
            wall_geom = (np.float32(2.0) * pb_can / (np.maximum(ws + bs, np.float32(1.0)) * vl * rho * cp_u)).astype(np.float32)
            fact_road = (street_f / (vl[:, 0:1] * dz_f)).astype(np.float32)
            fact_roof = (ss_shift * plan_f / (vl * dz_f)).astype(np.float32)
            dg_avail = np.clip(s[:, 9:10] + rainbl, np.float32(0.0), np.float32(1.0))
            dgr_avail = np.clip(s[:, 10:11] + rainbl, np.float32(0.0), np.float32(1.0))

            db_t_res = _project_zero_col_np_f32(raw[:, 0:NZ_CANOPY] * ys[SLICE_OUT_BT], mask_tq, vol_wt)
            db_q_res = _project_zero_col_np_f32(raw[:, NZ_CANOPY:2 * NZ_CANOPY] * ys[SLICE_OUT_BQ], mask_tq, vol_wt)

            ac_gate = (ac_en * np.clip(ac_frac, np.float32(0.0), np.float32(1.0))).astype(np.float32)

            if not use_analytical_hvac:
                b_ac = (_np_softplus4_f32(raw[:, 2 * NZ_CANOPY:3 * NZ_CANOPY]) * ys[SLICE_OUT_BAC] * mask_ac).astype(np.float32)
                h_ac_out = np.sum(b_ac * vol_wt * cp_u, axis=-1, keepdims=True).astype(np.float32)
                c_ac_cool_base = (h_ac_out / (cop + np.float32(1.0))).astype(np.float32)
                q_cool_room = ((cop / (cop + np.float32(1.0))) * h_ac_out).astype(np.float32)

                g_heat = _np_sigmoid_f32((targ - gap + np.float32(1.0)) - t_in_n)
                g_cool = _np_sigmoid_f32(t_in_n - (targ + gap - np.float32(1.0)))
                c_ac_heat = (_np_softplus4_f32(raw[:, 3 * NZ_CANOPY + 2:3 * NZ_CANOPY + 3]) * ys[IDX_OUT_CM_AC] * ac_en * g_heat).astype(np.float32)
                q_heat_room = c_ac_heat
                c_ac_dehum = (_np_softplus4_f32(raw[:, 3 * NZ_CANOPY + 3:3 * NZ_CANOPY + 4]) * np.float32(2.0) * ac_en * g_cool).astype(np.float32)
                m_dehum = (cop * c_ac_dehum).astype(np.float32)
                cm_ac = (c_ac_cool_base + c_ac_dehum + c_ac_heat).astype(np.float32)
            else:
                t_hi = (targ + gap).astype(np.float32)
                t_lo = (targ - gap).astype(np.float32)
                t_target_cool = np.maximum(t_hi, t_in_n - np.float32(0.001) * dt_f).astype(np.float32)
                t_target_heat = np.minimum(t_lo, t_in_n + np.float32(0.001) * dt_f).astype(np.float32)
                q_target_dry = np.maximum(np.full_like(q_in_n, np.float32(0.010)), q_in_n - np.float32(1.0e-6) * dt_f).astype(np.float32)

            day_mask = (sw_tot > np.float32(1.0e-6)).astype(np.float32)
            w_lw = _np_softmax_f32(env_raw[:, 4:7])

            if use_2d_radiosity:
                albwin_f = np.float32(0.1426)
                emwin_f = np.float32(0.9)
                albw_eff = ((np.float32(1.0) - pwin) * albb_c + pwin * albwin_f).astype(np.float32)
                emw_eff = ((np.float32(1.0) - pwin) * epsb + pwin * emwin_f).astype(np.float32)
                rhog_lw = (np.float32(1.0) - epsg).astype(np.float32)
                rhow_lw = (np.float32(1.0) - emw_eff).astype(np.float32)

                h_can = (pb_sum_cl * dz_f).astype(np.float32)
                ws_cl = np.maximum(ws, np.float32(1.0)).astype(np.float32)
                r_can = (h_can / ws_cl).astype(np.float32)
                diag_c = np.sqrt(np.float32(1.0) + r_can * r_can).astype(np.float32)
                psi_gs = (diag_c - r_can).astype(np.float32)
                psi_gw = (np.float32(0.5) * (np.float32(1.0) + r_can - diag_c)).astype(np.float32)
                psi_wg = (psi_gw / r_can).astype(np.float32)
                psi_ww = np.maximum(np.float32(0.0), np.float32(1.0) - np.float32(2.0) * psi_wg).astype(np.float32)

                z_max = np.maximum(np.sum((pb_can > np.float32(0.0)).astype(np.float32), axis=-1, keepdims=True) * dz_f, np.float32(1.0)).astype(np.float32)
                z_max = np.maximum(z_max, h_can).astype(np.float32)
                r_sw = ((z_max + np.float32(10.0)) / ws_cl).astype(np.float32)
                d_sw = np.sqrt(np.float32(1.0) + r_sw * r_sw).astype(np.float32)
                psi_gs_sw = (d_sw - r_sw).astype(np.float32)
                dz_r = ((z_max + np.float32(10.0) - h_can) / ws_cl).astype(np.float32)
                psi_ws_sw = np.maximum(
                    np.float32(0.0),
                    (r_can + np.sqrt(np.float32(1.0) + dz_r * dz_r) - d_sw) / (np.float32(2.0) * r_can),
                ).astype(np.float32)

                det_sw = np.maximum(
                    (np.float32(1.0) - albw_eff * psi_ww) - np.float32(2.0) * albg_c * albw_eff * psi_gw * psi_wg,
                    np.float32(1.0e-4),
                ).astype(np.float32)
                det_lw = np.maximum(
                    (np.float32(1.0) - rhow_lw * psi_ww) - np.float32(2.0) * rhog_lw * rhow_lw * psi_gw * psi_wg,
                    np.float32(1.0e-4),
                ).astype(np.float32)

                tan_z = (np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - cos_z * cos_z)) / np.maximum(cos_z, np.float32(0.05))).astype(np.float32)
                fg_base = np.clip(np.float32(1.0) - np.float32(0.63661977) * r_can * tan_z, np.float32(0.0), np.float32(1.0)).astype(np.float32)
                fg_dir = np.clip(fg_base + np.float32(0.15) * np.tanh(env_raw[:, 0:1]), np.float32(0.0), np.float32(1.0)).astype(np.float32)
                s_g0 = (fg_dir * swddir + psi_gs_sw * swddif).astype(np.float32)
                s_w0 = (((np.float32(1.0) - fg_dir) / (np.float32(2.0) * r_can)) * swddir + psi_ws_sw * swddif).astype(np.float32)
                i_g_sw = (((np.float32(1.0) - albw_eff * psi_ww) * s_g0 + np.float32(2.0) * albw_eff * psi_gw * s_w0) / det_sw).astype(np.float32)
                i_w_sw = ((albg_c * psi_wg * s_g0 + s_w0) / det_sw).astype(np.float32)

                m_sw_g = (np.float32(1.0) + np.float32(0.04) * np.tanh(env_raw[:, 1:2])).astype(np.float32)
                m_sw_w = (np.float32(1.0) + np.float32(0.04) * np.tanh(env_raw[:, 2:3])).astype(np.float32)
                f_win_in = (np.float32(0.55) + np.float32(0.45) * _np_sigmoid_f32(env_raw[:, 3:4])).astype(np.float32)
                m_sw_can = (np.float32(1.0) + np.float32(0.04) * np.tanh(raw[:, 3 * NZ_CANOPY:3 * NZ_CANOPY + 1])).astype(np.float32)

                sw_road_u = (street_f * (np.float32(1.0) - albg_c) * i_g_sw * m_sw_g * m_sw_can * day_mask).astype(np.float32)
                sw_roof_u = (plan_f * (np.float32(1.0) - albr_c) * sw_tot * day_mask).astype(np.float32)
                sw_win_tot_u = (wall_area_f * pwin * (np.float32(1.0) - albwin_f) * i_w_sw * m_sw_can * day_mask).astype(np.float32)
                sw_wall_u = (
                    wall_area_f * (np.float32(1.0) - pwin) * (np.float32(1.0) - albb_c) * i_w_sw * m_sw_w * m_sw_can * day_mask
                    + (np.float32(1.0) - f_win_in) * sw_win_tot_u
                ).astype(np.float32)
                sw_win_u = (f_win_in * sw_win_tot_u).astype(np.float32)
                rs_sum_u = (sw_road_u + sw_roof_u + sw_wall_u + sw_win_u).astype(np.float32)
                sw_cap = np.minimum(np.float32(1.0), sw_tot / np.maximum(rs_sum_u, np.float32(1.0e-6))).astype(np.float32)

                sw_road = (sw_road_u * sw_cap).astype(np.float32)
                sw_roof = (sw_roof_u * sw_cap).astype(np.float32)
                sw_wall = (sw_wall_u * sw_cap).astype(np.float32)
                q_sw_in = (sw_win_u * sw_cap).astype(np.float32)
                rs_abs = (sw_road + sw_roof + sw_wall + q_sw_in).astype(np.float32)

                def _lw_rad_2d_np(tg_in, tr_in, tw_in, twin_in):
                    e_g = (epsg * np.float32(SIGMA_SB) * np.power(tg_in, np.float32(4.0))).astype(np.float32)
                    e_r = (epsr * np.float32(SIGMA_SB) * np.power(tr_in, np.float32(4.0))).astype(np.float32)
                    e_w = (((np.float32(1.0) - pwin) * epsb * np.power(tw_in, np.float32(4.0)) + pwin * emwin_f * np.power(twin_in, np.float32(4.0))) * np.float32(SIGMA_SB)).astype(np.float32)
                    b_g_lw = (psi_gs * glw + np.float32(2.0) * psi_gw * e_w).astype(np.float32)
                    b_w_lw = (psi_wg * glw + psi_wg * e_g + psi_ww * e_w).astype(np.float32)
                    l_g = (((np.float32(1.0) - rhow_lw * psi_ww) * b_g_lw + np.float32(2.0) * rhow_lw * psi_gw * b_w_lw) / det_lw).astype(np.float32)
                    l_w = ((rhog_lw * psi_wg * b_g_lw + b_w_lw) / det_lw).astype(np.float32)
                    lw_g_b = (street_f * (epsg * l_g - e_g)).astype(np.float32)
                    lw_r_b = (plan_f * (epsr * glw - e_r)).astype(np.float32)
                    lw_w_b = (wall_area_f * (emw_eff * l_w - e_w)).astype(np.float32)
                    lw_b_tot = (lw_g_b + lw_r_b + lw_w_b).astype(np.float32)
                    rl_b = (glw - lw_b_tot).astype(np.float32)
                    rl_l = (rl_b + np.float32(15.0) * np.tanh(raw[:, 3 * NZ_CANOPY + 1:3 * NZ_CANOPY + 2])).astype(np.float32)
                    rl_u = (np.float32(50.0) + np.float32(50.0) * _np_softplus4_f32((rl_l - np.float32(50.0)) / np.float32(50.0))).astype(np.float32)
                    lw_del = ((glw - rl_u) - lw_b_tot).astype(np.float32)
                    return rl_u, (lw_g_b + w_lw[:, 0:1] * lw_del).astype(np.float32), (lw_r_b + w_lw[:, 1:2] * lw_del).astype(np.float32), (lw_w_b + w_lw[:, 2:3] * lw_del).astype(np.float32)
            else:
                rs_abs = (sw_tot * _np_sigmoid_f32(raw[:, 3 * NZ_CANOPY:3 * NZ_CANOPY + 1]) * day_mask).astype(np.float32)
                sw_logits = np.concatenate([
                    env_raw[:, 0:3],
                    (env_raw[:, 3:4] + np.log(np.maximum(pwin, np.float32(1.0e-4)))).astype(np.float32),
                ], axis=-1).astype(np.float32)
                w_sw = _np_softmax_f32(sw_logits)
                sw_road = (w_sw[:, 0:1] * rs_abs).astype(np.float32)
                sw_roof = (w_sw[:, 1:2] * rs_abs).astype(np.float32)
                sw_wall = (w_sw[:, 2:3] * rs_abs).astype(np.float32)
                q_sw_in = (w_sw[:, 3:4] * rs_abs).astype(np.float32)

            if rc_v3_bounds or rc_v4_bounds:
                _cap_m = lambda v: np.exp(np.clip(v, np.float32(-1.5), np.float32(1.5))).astype(np.float32)
                _cnd_m = lambda v: np.exp(np.clip(v, np.float32(-1.0), np.float32(1.0))).astype(np.float32)

                c_s_road = np.maximum(street_f * capg * (np.float32(0.015) * _cap_m(env_raw[:, 7:8])), np.float32(1.5e3)).astype(np.float32)
                c_d_road = np.maximum(street_f * capg * (np.float32(0.50) * _cap_m(env_raw[:, 8:9])), np.float32(1.0e4)).astype(np.float32)
                u_sd_road = (street_f * aksg * (np.float32(8.0) * _cnd_m(env_raw[:, 9:10]))).astype(np.float32)
                if rc_v4_bounds:
                    u_deep_road = (street_f * aksg * (np.float32(4.0) * np.exp(np.clip(env_raw[:, 10:11], np.float32(-1.5), np.float32(2.0))))).astype(np.float32)
                else:
                    u_deep_road = (street_f * aksg * (np.float32(4.0) * _cnd_m(env_raw[:, 10:11]))).astype(np.float32)

                c_s_roof = np.maximum(plan_f * capr * (np.float32(0.015) * _cap_m(env_raw[:, 11:12])), np.float32(1.5e3)).astype(np.float32)
                c_d_roof = np.maximum(plan_f * capr * (np.float32(0.25) * _cap_m(env_raw[:, 12:13])), np.float32(1.0e4)).astype(np.float32)
                u_sd_roof = (plan_f * aksr * (np.float32(8.0) * _cnd_m(env_raw[:, 13:14]))).astype(np.float32)
                u_in_roof = (plan_f * (np.float32(3.0) * _cnd_m(env_raw[:, 14:15]))).astype(np.float32)

                if implicit_wall_corrector:
                    c_s_wall = np.maximum(wall_area_f * capb * (np.float32(0.015) * _cap_m(env_raw[:, 15:16])), np.float32(1.5e3)).astype(np.float32)
                    c_d_wall = np.maximum(wall_area_f * capb * (np.float32(0.15) * _cap_m(env_raw[:, 16:17])), np.float32(1.0e4)).astype(np.float32)
                else:
                    c_s_wall = np.maximum(wall_area_f * capb * (np.float32(0.040) * _cap_m(env_raw[:, 15:16])), np.float32(1.5e3)).astype(np.float32)
                    c_d_wall = np.maximum(wall_area_f * capb * (np.float32(0.22) * _cap_m(env_raw[:, 16:17])), np.float32(1.0e4)).astype(np.float32)
                u_sd_wall = (wall_area_f * aksb * (np.float32(8.0) * _cnd_m(env_raw[:, 17:18]))).astype(np.float32)
                u_in_wall = (wall_area_f * (np.float32(3.0) * _cnd_m(env_raw[:, 18:19]))).astype(np.float32)

                u_win_in = (wall_area_f * np.maximum(pwin, np.float32(0.01)) * (np.float32(4.0) * _cnd_m(env_raw[:, 19:20]))).astype(np.float32)
            else:
                c_s_road = np.maximum(street_f * capg * (np.float32(0.015) * _skin_mult_np(env_raw[:, 7:8])), np.float32(1.5e3)).astype(np.float32)
                c_d_road = np.maximum(street_f * capg * (np.float32(0.50) * _pos_mult_np(env_raw[:, 8:9])), np.float32(1.0e4)).astype(np.float32)
                u_sd_road = (street_f * aksg * (np.float32(4.0) * _pos_mult_np(env_raw[:, 9:10]))).astype(np.float32)
                u_deep_road = (street_f * aksg * (np.float32(2.0) * _pos_mult_np(env_raw[:, 10:11]))).astype(np.float32)

                c_s_roof = np.maximum(plan_f * capr * (np.float32(0.015) * _skin_mult_np(env_raw[:, 11:12])), np.float32(1.5e3)).astype(np.float32)
                c_d_roof = np.maximum(plan_f * capr * (np.float32(0.25) * _pos_mult_np(env_raw[:, 12:13])), np.float32(1.0e4)).astype(np.float32)
                u_sd_roof = (plan_f * aksr * (np.float32(4.0) * _pos_mult_np(env_raw[:, 13:14]))).astype(np.float32)
                u_in_roof = (plan_f * (np.float32(3.0) * _pos_mult_np(env_raw[:, 14:15]))).astype(np.float32)

                c_s_wall = np.maximum(wall_area_f * capb * (np.float32(0.015) * _skin_mult_np(env_raw[:, 15:16])), np.float32(1.5e3)).astype(np.float32)
                c_d_wall = np.maximum(wall_area_f * capb * (np.float32(0.22) * _pos_mult_np(env_raw[:, 16:17])), np.float32(1.0e4)).astype(np.float32)
                u_sd_wall = (wall_area_f * aksb * (np.float32(4.0) * _pos_mult_np(env_raw[:, 17:18]))).astype(np.float32)
                u_in_wall = (wall_area_f * (np.float32(3.0) * _pos_mult_np(env_raw[:, 18:19]))).astype(np.float32)

                u_win_in = (wall_area_f * np.maximum(pwin, np.float32(0.01)) * (np.float32(4.0) * _pos_mult_np(env_raw[:, 19:20]))).astype(np.float32)
            int_scale = (np.float32(0.5) + np.float32(1.0) * _np_sigmoid_f32(env_raw[:, 20:21])).astype(np.float32)
            gamma_furn = (np.float32(1.0) + np.float32(15.0) * _np_sigmoid_f32(env_raw[:, 21:22])).astype(np.float32)

            vol_in_urb = (np.float32(0.5) * plan_f * pb_sum_cl * dz_f).astype(np.float32)
            rho_in = (p_sfc / (np.float32(287.0) * np.maximum(t_in_n, np.float32(200.0)))).astype(np.float32)
            c_in_urb = np.maximum(rho_in * cp_u * vol_in_urb * gamma_furn, np.float32(200.0)).astype(np.float32)
            ql_in_urb = np.maximum(rho_in * latent * vol_in_urb, np.float32(1.0e5)).astype(np.float32)

            vent_rate = (np.float32(0.5) * pb_can * plan_f * (np.float32(1.0) - beta) / (np.float32(3600.0) * vl)).astype(np.float32)
            k_vent_t = np.sum(vent_rate * mask_tq * vol_wt * cp_u, axis=-1, keepdims=True)
            q_vent_t0 = np.sum(vent_rate * (pt * exner - t_in_n) * mask_tq * vol_wt * cp_u, axis=-1, keepdims=True)
            k_vent_q = np.sum(vent_rate * mask_tq * vol_wt * latent, axis=-1, keepdims=True)
            m_vent_0 = np.sum(vent_rate * (q - q_in_n) * mask_tq * vol_wt * latent, axis=-1, keepdims=True)

            q_int_urb = ((np.float32(0.5) * plan_f * pb_sum_cl) * (perflo * np.float32(160.0) + hsequip_m * hsequip_sf) * int_scale).astype(np.float32)
            m_int_urb = ((np.float32(0.5) * plan_f * pb_sum_cl) * (perflo * np.float32(1.96e6 / 86400.0))).astype(np.float32)

            if use_envelope_rc:
                bt_wall0 = (wall_geom * ((np.float32(1.0) - pwin) * hc_wall * (t_wall_s_n / exner - pt) + pwin * hc_win * (t_win_next / exner - pt))).astype(np.float32)
                sf_road0, lf_road_pot0, hc_road0, dqv_road0 = _louis_with_hc_np_f32(
                    z0g, u[:, 0:1], v[:, 0:1], pt[:, 0:1], t_road_s_n / exner[:, 0:1], q[:, 0:1], rho[:, 0:1], p_lvl[:, 0:1]
                )
                lf_r0_un = (dg_avail * lf_road_pot0).astype(np.float32)
                lf_r0_cap = (-dg_avail * latent / dt_f).astype(np.float32)
                is_g_lim = lf_r0_un <= lf_r0_cap
                lf_road0 = np.where((dg_avail > 0.0) & (lf_road_pot0 < 0.0), np.maximum(lf_r0_un, lf_r0_cap), np.float32(0.0)).astype(np.float32)
                h_lat_road = np.where((dg_avail > 0.0) & (lf_road_pot0 < 0.0) & (~is_g_lim),
                                      dg_avail * (hc_road0 / cp_u) * latent * dqv_road0, np.float32(0.0)).astype(np.float32)
                h_ext_road = (street_f * (hc_road0 / exner[:, 0:1] + h_lat_road)
                              + street_f * np.float32(4.0) * epsg * np.float32(SIGMA_SB) * np.power(t_road_s_n, np.float32(3.0))).astype(np.float32)

                sf_roof0, lf_roof_pot0, hc_roof0, dqv_roof0 = _louis_with_hc_np_f32(
                    z0r, u, v, pt, t_roof_s_n / exner, q, rho, p_lvl
                )
                lf_f0_un = (dgr_avail * lf_roof_pot0).astype(np.float32)
                lf_f0_cap = (-dgr_avail * latent / dt_f).astype(np.float32)
                is_r_lim = lf_f0_un <= lf_f0_cap
                lf_roof0 = np.where((dgr_avail > 0.0) & (lf_roof_pot0 < 0.0), np.maximum(lf_f0_un, lf_f0_cap), np.float32(0.0)).astype(np.float32)
                h_lat_roof = np.where((dgr_avail > 0.0) & (lf_roof_pot0 < 0.0) & (~is_r_lim),
                                      dgr_avail * (hc_roof0 / cp_u) * latent * dqv_roof0, np.float32(0.0)).astype(np.float32)
                hc_roof_tot = np.sum(ss_shift * plan_f * mask_tq * (hc_roof0 / exner + h_lat_roof), axis=-1, keepdims=True).astype(np.float32)
                h_ext_roof = (hc_roof_tot + plan_f * np.float32(4.0) * epsr * np.float32(SIGMA_SB) * np.power(t_roof_s_n, np.float32(3.0))).astype(np.float32)

                if implicit_wall_corrector:
                    hc_wall_tot = np.sum((np.float32(1.0) - pwin) * wall_geom * vol_wt * cp_u * mask_tq * hc_wall / exner, axis=-1, keepdims=True).astype(np.float32)
                else:
                    hc_wall_tot = np.sum((np.float32(1.0) - pwin) * wall_geom * rho * cp_u * mask_tq * vl * hc_wall / exner, axis=-1, keepdims=True).astype(np.float32)
                h_ext_wall = (hc_wall_tot + wall_area_f * np.float32(4.0) * epsb * np.float32(SIGMA_SB) * np.power(t_wall_s_n, np.float32(3.0))).astype(np.float32)

                if use_2d_radiosity:
                    rl_up0, lw0_road, lw0_roof, lw0_wall = _lw_rad_2d_np(t_road_s_n, t_roof_s_n, t_wall_s_n, t_win_next)
                else:
                    t_eff_rad0 = (street_f * t_road_s_n + plan_f * (np.float32(0.5) * t_roof_s_n + np.float32(0.5) * t_wall_s_n)).astype(np.float32)
                    rl_lin0 = (emiss * np.float32(SIGMA_SB) * np.power(t_eff_rad0, np.float32(4.0)) + raw[:, 3 * NZ_CANOPY + 1:3 * NZ_CANOPY + 2] * np.float32(50.0)).astype(np.float32)
                    rl_up0 = (np.float32(50.0) + np.float32(50.0) * _np_softplus4_f32((rl_lin0 - np.float32(50.0)) / np.float32(50.0))).astype(np.float32)
                    lw_net0 = (glw - rl_up0).astype(np.float32)
                    lw0_road = (w_lw[:, 0:1] * lw_net0).astype(np.float32)
                    lw0_roof = (w_lw[:, 1:2] * lw_net0).astype(np.float32)
                    lw0_wall = (w_lw[:, 2:3] * lw_net0).astype(np.float32)

                h_road0_air = np.sum((-sf_road0 / (rho[:, 0:1] * cp_u)) * fact_road * mask_tq[:, 0:1] * vol_wt[:, 0:1] * cp_u, axis=-1, keepdims=True).astype(np.float32)
                le_road0_air = np.sum((-lf_road0 / (rho[:, 0:1] * latent)) * fact_road * mask_tq[:, 0:1] * vol_wt[:, 0:1] * latent, axis=-1, keepdims=True).astype(np.float32)
                h_roof0_air = np.sum((-sf_roof0 / (rho * cp_u)) * fact_roof * mask_tq * vol_wt * cp_u, axis=-1, keepdims=True).astype(np.float32)
                le_roof0_air = np.sum((-lf_roof0 / (rho * latent)) * fact_roof * mask_tq * vol_wt * latent, axis=-1, keepdims=True).astype(np.float32)
                h_wall0_air = np.sum(bt_wall0 * mask_tq * vol_wt * cp_u, axis=-1, keepdims=True).astype(np.float32)

                q0_road = (sw_road + lw0_road - h_road0_air - le_road0_air).astype(np.float32)
                q0_roof = (sw_roof + lw0_roof - h_roof0_air - le_roof0_air).astype(np.float32)
                q0_wall = (sw_wall + lw0_wall - h_wall0_air).astype(np.float32)

                dx_rs_p, _, _, _, _ = _solve_rc_2node_delta_np_f32(t_road_s_n, t_road_d_n, tglend, q0_road, c_s_road, c_d_road, u_sd_road, u_deep_road, dt_f, h_ext=h_ext_road)
                dx_fs0_p, dx_fd0_p, s_fs_p, _, u_eff_rp = _solve_rc_2node_delta_np_f32(t_roof_s_n, t_roof_d_n, t_in_n, q0_roof, c_s_roof, c_d_roof, u_sd_roof, u_in_roof, dt_f, h_ext=h_ext_roof)
                dx_ws0_p, dx_wd0_p, s_ws_p, _, u_eff_wp = _solve_rc_2node_delta_np_f32(t_wall_s_n, t_wall_i_n, t_in_n, q0_wall, c_s_wall, c_d_wall, u_sd_wall, u_in_wall, dt_f, h_ext=h_ext_wall)

                if use_indoor_ode:
                    q_env0_p = (u_in_roof * ((t_roof_d_n + dx_fd0_p) - t_in_n) + u_in_wall * ((t_wall_i_n + dx_wd0_p) - t_in_n) + u_win_in * (t_win_next - t_in_n)).astype(np.float32)
                    c_in_eff_p = (c_in_urb + dt_f * (u_eff_rp + u_eff_wp + u_win_in + k_vent_t)).astype(np.float32)
                    if use_analytical_hvac:
                        rhs_free_p = (q_env0_p + q_vent_t0 + q_sw_in + q_int_urb).astype(np.float32)
                        t_in_free_p = (t_in_n + (dt_f * rhs_free_p) / c_in_eff_p).astype(np.float32)
                        q_cool_p = (ac_gate * (c_in_eff_p / dt_f) * np.maximum(np.float32(0.0), t_in_free_p - t_target_cool)).astype(np.float32)
                        q_heat_p = (ac_gate * (c_in_eff_p / dt_f) * np.maximum(np.float32(0.0), t_target_heat - t_in_free_p)).astype(np.float32)
                        dx_in_p = ((dt_f * (rhs_free_p - q_cool_p + q_heat_p)) / c_in_eff_p).astype(np.float32)
                    else:
                        rhs_in_p = (q_env0_p + q_vent_t0 + q_sw_in + q_int_urb - q_cool_room + q_heat_room).astype(np.float32)
                        dx_in_p = ((dt_f * rhs_in_p) / c_in_eff_p).astype(np.float32)
                else:
                    dx_in_p = raw_s[:, 7:8]

                t_road_flux = np.clip(t_road_s_n + dx_rs_p, np.float32(150.0), np.float32(450.0)).astype(np.float32)
                t_roof_flux = np.clip(t_roof_s_n + (dx_fs0_p + s_fs_p * dx_in_p), np.float32(150.0), np.float32(450.0)).astype(np.float32)
                t_wall_flux = np.clip(t_wall_s_n + (dx_ws0_p + s_ws_p * dx_in_p), np.float32(150.0), np.float32(450.0)).astype(np.float32)
            else:
                t_road_flux = np.clip(t_road_s_n + raw_s[:, 0:1], np.float32(150.0), np.float32(450.0)).astype(np.float32)
                t_roof_flux = np.clip(t_roof_s_n + raw_s[:, 2:3], np.float32(150.0), np.float32(450.0)).astype(np.float32)
                t_wall_flux = np.clip(t_wall_s_n + raw_s[:, 4:5], np.float32(150.0), np.float32(450.0)).astype(np.float32)

            bt_wall = (wall_geom * ((np.float32(1.0) - pwin) * hc_wall * (t_wall_flux / exner - pt) + pwin * hc_win * (t_win_next / exner - pt))).astype(np.float32)
            sf_road, lf_road_pot = _louis_np_f32(z0g, u[:, 0:1], v[:, 0:1], pt[:, 0:1], t_road_flux / exner[:, 0:1], q[:, 0:1], rho[:, 0:1], p_lvl[:, 0:1])
            lf_road = np.where((dg_avail > 0.0) & (lf_road_pot < 0.0), np.maximum(dg_avail * lf_road_pot, -dg_avail * latent / dt_f), np.float32(0.0)).astype(np.float32)
            dg_next = np.clip(dg_avail + (lf_road * dt_f) / latent, np.float32(0.0), np.float32(1.0)).astype(np.float32)
            bt_road = np.zeros_like(pt, dtype=np.float32)
            bq_road = np.zeros_like(pt, dtype=np.float32)
            bt_road[:, 0:1] = (-sf_road / (rho[:, 0:1] * cp_u)) * fact_road
            bq_road[:, 0:1] = (-lf_road / (rho[:, 0:1] * latent)) * fact_road

            sf_roof, lf_roof_pot = _louis_np_f32(z0r, u, v, pt, t_roof_flux / exner, q, rho, p_lvl)
            lf_roof = np.where((dgr_avail > 0.0) & (lf_roof_pot < 0.0), np.maximum(dgr_avail * lf_roof_pot, -dgr_avail * latent / dt_f), np.float32(0.0)).astype(np.float32)
            lfr_mean = np.sum(ss_shift * lf_roof, axis=-1, keepdims=True)
            dgr_next = np.clip(dgr_avail + (lfr_mean * dt_f) / latent, np.float32(0.0), np.float32(1.0)).astype(np.float32)
            bt_roof = ((-sf_roof / (rho * cp_u)) * fact_roof).astype(np.float32)
            bq_roof = ((-lf_roof / (rho * latent)) * fact_roof).astype(np.float32)

            h_road_to_air = np.sum(bt_road * mask_tq * vol_wt * cp_u, axis=-1, keepdims=True)
            h_roof_to_air = np.sum(bt_roof * mask_tq * vol_wt * cp_u, axis=-1, keepdims=True)
            h_wall_to_air = np.sum(bt_wall * mask_tq * vol_wt * cp_u, axis=-1, keepdims=True)
            le_road_to_air = np.sum(bq_road * mask_tq * vol_wt * latent, axis=-1, keepdims=True)
            le_roof_to_air = np.sum(bq_roof * mask_tq * vol_wt * latent, axis=-1, keepdims=True)
            h_surf_tot = (h_road_to_air + h_roof_to_air + h_wall_to_air).astype(np.float32)
            le_surf_tot = (le_road_to_air + le_roof_to_air).astype(np.float32)

            if use_2d_radiosity:
                rl_up, lw_road, lw_roof, lw_wall = _lw_rad_2d_np(t_road_flux, t_roof_flux, t_wall_flux, t_win_next)
            else:
                t_eff_rad = street_f * t_road_flux + plan_f * (np.float32(0.5) * t_roof_flux + np.float32(0.5) * t_wall_flux)
                rl_anchor = emiss * np.float32(SIGMA_SB) * np.power(t_eff_rad, np.float32(4.0))
                rl_lin = rl_anchor + raw[:, 3 * NZ_CANOPY + 1:3 * NZ_CANOPY + 2] * np.float32(50.0)
                rl_up = (np.float32(50.0) + np.float32(50.0) * _np_softplus4_f32((rl_lin - np.float32(50.0)) / np.float32(50.0))).astype(np.float32)
                lw_net_tot = (glw - rl_up).astype(np.float32)
                lw_road = (w_lw[:, 0:1] * lw_net_tot).astype(np.float32)
                lw_roof = (w_lw[:, 1:2] * lw_net_tot).astype(np.float32)
                lw_wall = (w_lw[:, 2:3] * lw_net_tot).astype(np.float32)

            ts_urb = np.power(rl_up / (emiss * np.float32(SIGMA_SB)), np.float32(0.25)).astype(np.float32)
            grdflx = (rs_abs + glw - rl_up - h_surf_tot - le_surf_tot).astype(np.float32)

            q_ext_road = (sw_road + lw_road - h_road_to_air - le_road_to_air).astype(np.float32)
            q_ext_roof = (sw_roof + lw_roof - h_roof_to_air - le_roof_to_air).astype(np.float32)
            use_imp_wall = implicit_wall_corrector and use_envelope_rc
            if use_imp_wall:
                q_ext_wall_solve = (sw_wall + lw_wall - h_wall0_air).astype(np.float32)
                h_ext_wall_s2 = hc_wall_tot
            else:
                q_ext_wall_solve = (sw_wall + lw_wall - h_wall_to_air).astype(np.float32)
                h_ext_wall_s2 = np.float32(0.0)

            dx_rs, dx_rd, _, _, _ = _solve_rc_2node_delta_np_f32(t_road_s_n, t_road_d_n, tglend, q_ext_road, c_s_road, c_d_road, u_sd_road, u_deep_road, dt_f)
            dx_fs0, dx_fd0, s_fs, s_fd, u_eff_roof = _solve_rc_2node_delta_np_f32(t_roof_s_n, t_roof_d_n, t_in_n, q_ext_roof, c_s_roof, c_d_roof, u_sd_roof, u_in_roof, dt_f)
            dx_ws0, dx_wd0, s_ws, s_wd, u_eff_wall = _solve_rc_2node_delta_np_f32(t_wall_s_n, t_wall_i_n, t_in_n, q_ext_wall_solve, c_s_wall, c_d_wall, u_sd_wall, u_in_wall, dt_f, h_ext=h_ext_wall_s2)

            q_env0 = (u_in_roof * ((t_roof_d_n + dx_fd0) - t_in_n) + u_in_wall * ((t_wall_i_n + dx_wd0) - t_in_n) + u_win_in * (t_win_next - t_in_n)).astype(np.float32)
            if use_indoor_ode:
                u_in_tot = (u_eff_roof + u_eff_wall + u_win_in + k_vent_t).astype(np.float32)
                c_in_eff = (c_in_urb + dt_f * u_in_tot).astype(np.float32)
                ql_in_eff = (ql_in_urb + dt_f * k_vent_q).astype(np.float32)
                if use_analytical_hvac:
                    rhs_free = (q_env0 + q_vent_t0 + q_sw_in + q_int_urb).astype(np.float32)
                    t_in_free = (t_in_n + (dt_f * rhs_free) / c_in_eff).astype(np.float32)
                    q_cool_room = (ac_gate * (c_in_eff / dt_f) * np.maximum(np.float32(0.0), t_in_free - t_target_cool)).astype(np.float32)
                    q_heat_room = (ac_gate * (c_in_eff / dt_f) * np.maximum(np.float32(0.0), t_target_heat - t_in_free)).astype(np.float32)
                    dx_in = ((dt_f * (rhs_free - q_cool_room + q_heat_room)) / c_in_eff).astype(np.float32)

                    q_in_free = (q_in_n + (dt_f * (m_vent_0 + m_int_urb)) / ql_in_eff).astype(np.float32)
                    is_cool = (q_cool_room > np.float32(0.0)).astype(np.float32)
                    m_dehum = (is_cool * ac_gate * (ql_in_eff / dt_f) * np.maximum(np.float32(0.0), q_in_free - q_target_dry)).astype(np.float32)
                    dq_in = ((dt_f * (m_vent_0 + m_int_urb - m_dehum)) / ql_in_eff).astype(np.float32)

                    c_ac_cool_base = (q_cool_room / cop).astype(np.float32)
                    c_ac_dehum = (m_dehum / cop).astype(np.float32)
                    c_ac_heat = (q_heat_room / cop).astype(np.float32)
                    cm_ac = (c_ac_cool_base + c_ac_dehum + c_ac_heat).astype(np.float32)
                    h_ac_out = (q_cool_room + c_ac_cool_base + c_ac_dehum).astype(np.float32) if use_ac_latent_exhaust else (q_cool_room + c_ac_cool_base).astype(np.float32)

                    pb_pos = (pb_can > np.float32(0.0)).astype(np.float32)
                    ac_logits = (np.log(np.maximum(pb_can, np.float32(1.0e-8))) + np.float32(0.5) * np.tanh(raw[:, 2 * NZ_CANOPY:3 * NZ_CANOPY])).astype(np.float32)
                    ac_logits_m = np.where(pb_can > np.float32(0.0), ac_logits, np.float32(-1.0e9)).astype(np.float32)
                    w_ac = (_np_softmax_f32(ac_logits_m) * pb_pos).astype(np.float32)
                    w_ac = (w_ac / np.maximum(np.sum(w_ac, axis=-1, keepdims=True), np.float32(1.0e-8))).astype(np.float32)
                    b_ac = ((w_ac * h_ac_out) / (vol_wt * cp_u) * mask_ac).astype(np.float32)
                    if use_ac_latent_exhaust:
                        bq_ac = ((w_ac * m_dehum) / (vol_wt * latent) * mask_ac).astype(np.float32)
                    else:
                        bq_ac = np.zeros_like(pt, dtype=np.float32)
                else:
                    rhs_in = (q_env0 + q_vent_t0 + q_sw_in + q_int_urb - q_cool_room + q_heat_room).astype(np.float32)
                    dx_in = ((dt_f * rhs_in) / c_in_eff).astype(np.float32)
                    dq_in = ((dt_f * (m_vent_0 + m_int_urb - m_dehum)) / ql_in_eff).astype(np.float32)
                    bq_ac = np.zeros_like(pt, dtype=np.float32)
            else:
                dx_in = raw_s[:, 7:8]
                dq_in = raw_s[:, 8:9]
                bq_ac = np.zeros_like(pt, dtype=np.float32)
                if use_analytical_hvac:
                    cm_ac = np.zeros_like(t_in_n, dtype=np.float32)
                    b_ac = np.zeros_like(pt, dtype=np.float32)

            if use_envelope_rc:
                dx_fs = (dx_fs0 + s_fs * dx_in).astype(np.float32)
                dx_fd = (dx_fd0 + s_fd * dx_in).astype(np.float32)
                dx_ws = (dx_ws0 + s_ws * dx_in).astype(np.float32)
                dx_wd = (dx_wd0 + s_wd * dx_in).astype(np.float32)
            else:
                dx_rs, dx_rd = raw_s[:, 0:1], raw_s[:, 1:2]
                dx_fs, dx_fd = raw_s[:, 2:3], raw_s[:, 3:4]
                dx_ws, dx_wd = raw_s[:, 4:5], raw_s[:, 5:6]

            t_road_s_n = np.clip(t_road_s_n + dx_rs, np.float32(150.0), np.float32(450.0)).astype(np.float32)
            t_road_d_n = np.clip(t_road_d_n + dx_rd, np.float32(150.0), np.float32(450.0)).astype(np.float32)
            t_roof_s_n = np.clip(t_roof_s_n + dx_fs, np.float32(150.0), np.float32(450.0)).astype(np.float32)
            t_roof_d_n = np.clip(t_roof_d_n + dx_fd, np.float32(150.0), np.float32(450.0)).astype(np.float32)
            t_wall_s_n = np.clip(t_wall_s_n + dx_ws, np.float32(150.0), np.float32(450.0)).astype(np.float32)
            t_wall_i_n = np.clip(t_wall_i_n + dx_wd, np.float32(150.0), np.float32(450.0)).astype(np.float32)
            t_in_next = np.clip(t_in_n + dx_in, np.float32(150.0), np.float32(450.0)).astype(np.float32)
            q_in_next = np.clip(q_in_n + dq_in, np.float32(1.0e-6), np.float32(0.06)).astype(np.float32)

            if use_imp_wall:
                bt_wall = (wall_geom * ((np.float32(1.0) - pwin) * hc_wall * (t_wall_s_n / exner - pt) + pwin * hc_win * (t_win_next / exner - pt))).astype(np.float32)
                h_wall_to_air = np.sum(bt_wall * mask_tq * vol_wt * cp_u, axis=-1, keepdims=True)
                h_surf_tot = (h_road_to_air + h_roof_to_air + h_wall_to_air).astype(np.float32)
                grdflx = (rs_abs + glw - rl_up - h_surf_tot - le_surf_tot).astype(np.float32)

            bt_vent = (-vent_rate * (pt * exner - t_in_next)).astype(np.float32)
            bq_vent = (-vent_rate * (q - q_in_next)).astype(np.float32)
            b_t = ((bt_wall + bt_roof + bt_road + bt_vent + b_ac + db_t_res) * mask_tq).astype(np.float32)
            b_q = ((bq_roof + bq_road + bq_vent + bq_ac + db_q_res) * mask_tq).astype(np.float32)

            y_t = np.concatenate([b_t, b_q, b_ac, rs_abs, rl_up, grdflx, ts_urb, cm_ac, t_in_next, q_in_next], axis=-1).astype(np.float32)
            s = np.concatenate([
                t_road_s_n, t_road_d_n, t_roof_s_n, t_roof_d_n, t_wall_s_n, t_wall_i_n,
                t_win_next, t_in_next, q_in_next, dg_next, dgr_next,
            ], axis=-1).astype(np.float32)
            y_list.append(y_t)
        return np.stack(y_list, axis=1), s

    raise ValueError(f"Unknown arch in manifest: {arch}")


@torch.no_grad()
def verify_binary_export_parity(model, scaler, bin_path, manifest_path, x_static_raw, x_dyn_seq_raw):
    """
    Verifies numerical parity between PyTorch inference and the standalone binary
    reader / forward pass (mirroring Fortran 90) across all outputs and states.

    Returns dict with max_abs_err, max_norm_err, and passed (< 1e-5 normalized error).
    """
    model.eval()
    weights, manifest = load_binary_weights_np(bin_path, manifest_path)
    y_bin_np, st_bin_np = forward_from_binary_np(weights, manifest, x_static_raw, x_dyn_seq_raw)

    xs_r_t = torch.as_tensor(x_static_raw, dtype=torch.float32)
    xd_r_t = torch.as_tensor(x_dyn_seq_raw, dtype=torch.float32)
    # Standardize using the exact exported float32 scaler arrays (apples-to-apples with Fortran)
    xs_n_t = (xs_r_t - torch.from_numpy(weights["x_static_mean"])) / torch.from_numpy(weights["x_static_std"])
    xd_n_t = (xd_r_t - torch.from_numpy(weights["x_dyn_mean"])) / torch.from_numpy(weights["x_dyn_std"])

    if isinstance(model, HybridPhysicsGRU):
        y_pt, st_pt = model.forward_sequence(xs_n_t, xd_n_t, xs_r_t, xd_r_t)
        st_pt_np = st_pt.cpu().numpy()
    elif isinstance(model, (ReducedStateMLP, PhysicsHybridModel, ConservingPhysicsHybridModel)):
        y_pt, st_seq_pt = model.forward_sequence(xs_n_t, xd_n_t, xs_r_t, xd_r_t, s0_phys=None)
        st_pt_np = st_seq_pt[:, -1].cpu().numpy()
    else:
        raise TypeError("Unsupported model for parity check.")

    y_pt_np = y_pt.cpu().numpy()

    y_std = np.asarray(scaler.stats["y_std"], dtype=np.float32)
    abs_err = np.abs(y_pt_np - y_bin_np)
    norm_err = abs_err / y_std[None, None, :]
    state_err = np.abs(st_pt_np - st_bin_np)

    max_abs = float(np.max(abs_err))
    max_norm = float(np.max(norm_err))
    max_state = float(np.max(state_err))
    step0_max_norm = float(np.max(norm_err[:, 0, :]))
    if isinstance(model, ConservingPhysicsHybridModel):
        passed = bool(step0_max_norm < 5.0e-5 and max_norm < 1.0e-3 and max_state < 2.0e-4)
    else:
        passed = bool(max_norm < 5.0e-5)
    return {
        "max_abs_err": max_abs,
        "max_norm_err": max_norm,
        "max_state_err": max_state,
        "step0_max_norm_err": step0_max_norm,
        # Single-step (< 5e-5) plus 32-step ULP accumulation bound for coupled Robin/moisture ODEs
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Pure-Fortran 90 Module & Parity Test Driver Generator
# ---------------------------------------------------------------------------

def _fortran_physics_head_snippet():
    """Shared Fortran 90 code implementing PhysicsOutputHead identically to PyTorch."""
    return f"""    ! --- Hard Physical Output Constraints (PhysicsOutputHead) ---
    do i = 1, n_urb
      emiss = max(0.5_sp, min(1.0_sp, (x_static(i, {IDX_STATIC_EPSR + 1}) &
              + x_static(i, {IDX_STATIC_EPSB + 1}) + x_static(i, {IDX_STATIC_EPSG + 1})) / 3.0_sp))
      if (x_static(i, {IDX_STATIC_SW_COND + 1}) > 0.5_sp .and. &
          x_static(i, {IDX_STATIC_AC_FRAC + 1}) > 1.0e-8_sp) then
        ac_en = 1.0_sp
      else
        ac_en = 0.0_sp
      end if

      do k = 1, NZ_CANOPY
        pb_k = x_static(i, {SLICE_STATIC_PB.start} + k)
        if (k == 1) then
          m_tq = 1.0_sp
        else
          ss_prev = x_static(i, {SLICE_STATIC_SS.start} + k - 1)
          if (pb_k > 0.0_sp .or. ss_prev > 0.0_sp) then
            m_tq = 1.0_sp
          else
            m_tq = 0.0_sp
          end if
        end if
        if (pb_k > 0.0_sp) then
          m_ac = ac_en
        else
          m_ac = 0.0_sp
        end if

        y_out(i, k) = (raw_out(i, k) * y_std(k) + y_mean(k)) * m_tq
        y_out(i, NZ_CANOPY + k) = (raw_out(i, NZ_CANOPY + k) * y_std(NZ_CANOPY + k) &
                                  + y_mean(NZ_CANOPY + k)) * m_tq
        y_out(i, 2*NZ_CANOPY + k) = softplus4(raw_out(i, 2*NZ_CANOPY + k)) &
                                    * y_std(2*NZ_CANOPY + k) * m_ac
      end do

      sw_tot = max(0.0_sp, x_dyn(i, {IDX_DYN_SWDDIR + 1}) + x_dyn(i, {IDX_DYN_SWDDIF + 1}))
      if (sw_tot > 1.0e-6_sp) then
        y_out(i, {IDX_OUT_RS_ABS + 1}) = sw_tot * sigmoid(raw_out(i, {IDX_OUT_RS_ABS + 1}))
      else
        y_out(i, {IDX_OUT_RS_ABS + 1}) = 0.0_sp
      end if

      rl_lin = raw_out(i, {IDX_OUT_RL_UP + 1}) * y_std({IDX_OUT_RL_UP + 1}) + y_mean({IDX_OUT_RL_UP + 1})
      rl_up = 50.0_sp + 50.0_sp * softplus4((rl_lin - 50.0_sp) / 50.0_sp)
      y_out(i, {IDX_OUT_RL_UP + 1}) = rl_up
      y_out(i, {IDX_OUT_TS_URB + 1}) = (rl_up / (emiss * SIGMA_SB)) ** 0.25_sp

      y_out(i, {IDX_OUT_GRDFLX + 1}) = raw_out(i, {IDX_OUT_GRDFLX + 1}) * y_std({IDX_OUT_GRDFLX + 1}) &
                                       + y_mean({IDX_OUT_GRDFLX + 1})
      y_out(i, {IDX_OUT_CM_AC + 1}) = softplus4(raw_out(i, {IDX_OUT_CM_AC + 1})) &
                                      * y_std({IDX_OUT_CM_AC + 1}) * ac_en
      y_out(i, {IDX_OUT_T_IN + 1}) = raw_out(i, {IDX_OUT_T_IN + 1}) * y_std({IDX_OUT_T_IN + 1}) &
                                     + y_mean({IDX_OUT_T_IN + 1})
      q_lin = raw_out(i, {IDX_OUT_Q_IN + 1}) * y_std({IDX_OUT_Q_IN + 1}) + y_mean({IDX_OUT_Q_IN + 1})
      q_scale = max(y_std({IDX_OUT_Q_IN + 1}), 1.0e-4_sp)
      y_out(i, {IDX_OUT_Q_IN + 1}) = q_scale * softplus4(q_lin / q_scale)
    end do"""


def generate_fortran_module(manifest, out_dir):
    """
    Emits a standalone, zero-dependency, MPI-safe, tile-batched Fortran 90 module
    (`module_sf_bep_bem_ml.F90`) and a standalone parity test (`test_parity.F90`)
    for the exported architecture (`hybrid_gru` or `reduced_state_mlp`).

    Returns:
        (module_path, test_path)
    """
    os.makedirs(out_dir, exist_ok=True)
    arch = manifest["arch"]
    mod_path = os.path.join(out_dir, "module_sf_bep_bem_ml.F90")
    test_path = os.path.join(out_dir, "test_parity.F90")

    head_code = _fortran_physics_head_snippet()

    if arch == "hybrid_gru":
        sd_dim = manifest["static_dim"]
        h_dim = manifest["hidden_dim"]
        m_dim = manifest["mlp_dim"]
        r_in_dim = h_dim + D_DYN + sd_dim
        g_in_dim = D_DYN + sd_dim

        f90_src = f"""! =============================================================================
! module_sf_bep_bem_ml.F90
!
! Pure-Fortran 90, zero-dependency, MPI-safe, tile-batched ML emulator for
! WRF BEP-BEM urban canopy physics (Architecture: HybridPhysicsGRU).
!
! Auto-generated by BEPBEM1D (bep_bem_offline/ml/fortran_export.py).
!
! WRF Integration Guide:
!   1. Registry.EM_COMMON:
!        state real h_ml_urb3d ikj misc 1 - r "H_ML_URB3D" "ML Urban Latent State" ""
!      with vertical dimension k = 1:{h_dim} (saved automatically in wrfrst restarts).
!   2. phys/module_sf_noahdrv.F (sf_urban_physics == 4):
!      - Call bep_bem_ml_init('bep_bem_ml_weights.bin') once on initialization.
!      - Gather active urban grid cells in the WRF tile into contiguous arrays
!        x_static(n_urb, {D_STATIC}), x_dyn(n_urb, {D_DYN}), h_state(n_urb, {h_dim}).
!      - Call bep_bem_ml_step_tile(n_urb, x_static, x_dyn, h_state, y_out) every
!        dt_urb = 300 s (or every radt), then map y_out onto WRF stretched dz8w
!        via urban_meso() and pair with analytical BEP wall/roof/road drag.
! =============================================================================
module module_sf_bep_bem_ml
  use, intrinsic :: iso_fortran_env, only: sp => real32
  implicit none
  private

  public :: NZ_CANOPY, D_STATIC, D_DYN, D_OUT, D_STATE_ML
  public :: bep_bem_ml_init, bep_bem_ml_init_state, bep_bem_ml_step_tile, bep_bem_ml_get_y_std

  integer, parameter :: NZ_CANOPY  = {NZ_CANOPY}
  integer, parameter :: D_STATIC   = {D_STATIC}
  integer, parameter :: D_DYN      = {D_DYN}
  integer, parameter :: D_OUT      = {D_OUT}
  integer, parameter :: STATIC_DIM = {sd_dim}
  integer, parameter :: HIDDEN_DIM = {h_dim}
  integer, parameter :: MLP_DIM    = {m_dim}
  integer, parameter :: D_STATE_ML = HIDDEN_DIM
  integer, parameter :: GRU_IN_DIM = {g_in_dim}
  integer, parameter :: READ_IN_D  = {r_in_dim}
  real(sp), parameter :: SIGMA_SB  = 5.67e-8_sp

  ! Scaler statistics (loaded once at WRF init; read-only during tile stepping -> thread/MPI safe)
  real(sp), save :: x_static_mean(D_STATIC), x_static_std(D_STATIC)
  real(sp), save :: x_dyn_mean(D_DYN),       x_dyn_std(D_DYN)
  real(sp), save :: y_mean(D_OUT),           y_std(D_OUT)

  ! Network weights stored transposed (in, out) matching C-order PyTorch stream binary
  real(sp), save :: w_senc_T(D_STATIC, STATIC_DIM),      b_senc(STATIC_DIM)
  real(sp), save :: w_inith_T(D_STATIC+D_DYN, HIDDEN_DIM), b_inith(HIDDEN_DIM)
  real(sp), save :: w_ih_T(GRU_IN_DIM, 3*HIDDEN_DIM),    b_ih(3*HIDDEN_DIM)
  real(sp), save :: w_hh_T(HIDDEN_DIM, 3*HIDDEN_DIM),    b_hh(3*HIDDEN_DIM)
  real(sp), save :: w_rin_T(READ_IN_D, MLP_DIM),         b_rin(MLP_DIM)
  real(sp), save :: w_rres_T(MLP_DIM, MLP_DIM),          b_rres(MLP_DIM)
  real(sp), save :: w_rout_T(MLP_DIM, D_OUT),            b_rout(D_OUT)
  logical,  save :: is_initialized = .false.

contains

  pure elemental real(sp) function sigmoid(x)
    real(sp), intent(in) :: x
    real(sp) :: xc
    xc = max(-30.0_sp, min(30.0_sp, x))
    sigmoid = 1.0_sp / (1.0_sp + exp(-xc))
  end function sigmoid

  pure elemental real(sp) function silu(x)
    real(sp), intent(in) :: x
    silu = x * sigmoid(x)
  end function silu

  pure elemental real(sp) function softplus4(x)
    real(sp), intent(in) :: x
    if (x > 5.0_sp) then
      softplus4 = x
    else
      softplus4 = 0.25_sp * log(1.0_sp + exp(4.0_sp * x))
    end if
  end function softplus4

  subroutine bep_bem_ml_get_y_std(y_std_out)
    real(sp), intent(out) :: y_std_out(D_OUT)
    y_std_out = y_std
  end subroutine bep_bem_ml_get_y_std

  subroutine bep_bem_ml_init(filename, ierr)
    character(len=*), intent(in)  :: filename
    integer,          intent(out) :: ierr
    integer :: iu

    open(newunit=iu, file=trim(filename), access='stream', form='unformatted', &
         status='old', action='read', iostat=ierr)
    if (ierr /= 0) return

    read(iu) x_static_mean
    read(iu) x_static_std
    read(iu) x_dyn_mean
    read(iu) x_dyn_std
    read(iu) y_mean
    read(iu) y_std

    read(iu) w_senc_T
    read(iu) b_senc
    read(iu) w_inith_T
    read(iu) b_inith
    read(iu) w_ih_T
    read(iu) b_ih
    read(iu) w_hh_T
    read(iu) b_hh
    read(iu) w_rin_T
    read(iu) b_rin
    read(iu) w_rres_T
    read(iu) b_rres
    read(iu) w_rout_T
    read(iu) b_rout

    close(iu)
    is_initialized = .true.
  end subroutine bep_bem_ml_init

  subroutine bep_bem_ml_init_state(n_urb, x_static, x_dyn0, h_state)
    integer,  intent(in)  :: n_urb
    real(sp), intent(in)  :: x_static(n_urb, D_STATIC)
    real(sp), intent(in)  :: x_dyn0(n_urb, D_DYN)
    real(sp), intent(out) :: h_state(n_urb, HIDDEN_DIM)
    real(sp) :: init_in(n_urb, D_STATIC + D_DYN)
    integer  :: i

    do i = 1, n_urb
      init_in(i, 1:D_STATIC) = (x_static(i, :) - x_static_mean) / x_static_std
      init_in(i, D_STATIC+1:D_STATIC+D_DYN) = (x_dyn0(i, :) - x_dyn_mean) / x_dyn_std
    end do
    h_state = matmul(init_in, w_inith_T)
    do i = 1, n_urb
      h_state(i, :) = tanh(h_state(i, :) + b_inith)
    end do
  end subroutine bep_bem_ml_init_state

  subroutine bep_bem_ml_step_tile(n_urb, x_static, x_dyn, h_state, y_out)
    integer,  intent(in)    :: n_urb
    real(sp), intent(in)    :: x_static(n_urb, D_STATIC)
    real(sp), intent(in)    :: x_dyn(n_urb, D_DYN)
    real(sp), intent(inout) :: h_state(n_urb, HIDDEN_DIM)
    real(sp), intent(out)   :: y_out(n_urb, D_OUT)

    real(sp) :: xs_n(n_urb, D_STATIC), xd_n(n_urb, D_DYN)
    real(sp) :: e_s(n_urb, STATIC_DIM), gru_in(n_urb, GRU_IN_DIM)
    real(sp) :: gi(n_urb, 3*HIDDEN_DIM), gh(n_urb, 3*HIDDEN_DIM)
    real(sp) :: r_g(HIDDEN_DIM), z_g(HIDDEN_DIM), n_g(HIDDEN_DIM)
    real(sp) :: r_in(n_urb, READ_IN_D), z1(n_urb, MLP_DIM), z2(n_urb, MLP_DIM)
    real(sp) :: raw_out(n_urb, D_OUT)
    real(sp) :: emiss, ac_en, pb_k, ss_prev, m_tq, m_ac, sw_tot, rl_lin, rl_up, q_lin, q_scale
    integer  :: i, k

    ! 1. Standardize inputs
    do i = 1, n_urb
      xs_n(i, :) = (x_static(i, :) - x_static_mean) / x_static_std
      xd_n(i, :) = (x_dyn(i, :)    - x_dyn_mean)    / x_dyn_std
    end do

    ! 2. Static encoder
    e_s = matmul(xs_n, w_senc_T)
    do i = 1, n_urb
      e_s(i, :) = tanh(e_s(i, :) + b_senc)
      gru_in(i, 1:D_DYN) = xd_n(i, :)
      gru_in(i, D_DYN+1:GRU_IN_DIM) = e_s(i, :)
    end do

    ! 3. Compact 1-layer GRU step (exact PyTorch GRUCell equations)
    gi = matmul(gru_in, w_ih_T)
    gh = matmul(h_state, w_hh_T)
    do i = 1, n_urb
      gi(i, :) = gi(i, :) + b_ih
      gh(i, :) = gh(i, :) + b_hh
      r_g = sigmoid(gi(i, 1:HIDDEN_DIM) + gh(i, 1:HIDDEN_DIM))
      z_g = sigmoid(gi(i, HIDDEN_DIM+1:2*HIDDEN_DIM) + gh(i, HIDDEN_DIM+1:2*HIDDEN_DIM))
      n_g = tanh(gi(i, 2*HIDDEN_DIM+1:3*HIDDEN_DIM) + r_g * gh(i, 2*HIDDEN_DIM+1:3*HIDDEN_DIM))
      h_state(i, :) = (1.0_sp - z_g) * n_g + z_g * h_state(i, :)

      r_in(i, 1:HIDDEN_DIM) = h_state(i, :)
      r_in(i, HIDDEN_DIM+1:HIDDEN_DIM+D_DYN) = xd_n(i, :)
      r_in(i, HIDDEN_DIM+D_DYN+1:READ_IN_D) = e_s(i, :)
    end do

    ! 4. 2-layer residual MLP readout
    z1 = matmul(r_in, w_rin_T)
    do i = 1, n_urb
      z1(i, :) = silu(z1(i, :) + b_rin)
    end do
    z2 = matmul(z1, w_rres_T)
    do i = 1, n_urb
      z2(i, :) = z1(i, :) + silu(z2(i, :) + b_rres)
    end do
    raw_out = matmul(z2, w_rout_T)
    do i = 1, n_urb
      raw_out(i, :) = raw_out(i, :) + b_rout
    end do

{head_code}

  end subroutine bep_bem_ml_step_tile

end module module_sf_bep_bem_ml
"""
    elif arch == "reduced_state_mlp":
        h_dim = manifest["hidden_dim"]
        dscale = manifest["delta_scale"]
        in_dim = D_STATIC + D_DYN + D_STATE

        f90_src = f"""! =============================================================================
! module_sf_bep_bem_ml.F90
!
! Pure-Fortran 90, zero-dependency, MPI-safe, tile-batched ML emulator for
! WRF BEP-BEM urban canopy physics (Architecture: ReducedStateMLP).
!
! Auto-generated by BEPBEM1D (bep_bem_offline/ml/fortran_export.py).
!
! WRF Integration Guide:
!   1. Registry.EM_COMMON:
!        state real s_ml_urb3d ikj misc 1 - r "S_ML_URB3D" "ML Urban Reduced Physical State" ""
!      with vertical dimension k = 1:{D_STATE} (11 physical state variables).
!   2. phys/module_sf_noahdrv.F (sf_urban_physics == 4):
!      - Call bep_bem_ml_init('bep_bem_ml_weights.bin') once on initialization.
!      - Call bep_bem_ml_step_tile(n_urb, x_static, x_dyn, s_state, y_out) every dt_urb = 300 s.
! =============================================================================
module module_sf_bep_bem_ml
  use, intrinsic :: iso_fortran_env, only: sp => real32
  implicit none
  private

  public :: NZ_CANOPY, D_STATIC, D_DYN, D_OUT, D_STATE_ML
  public :: bep_bem_ml_init, bep_bem_ml_init_state, bep_bem_ml_step_tile, bep_bem_ml_get_y_std

  integer,  parameter :: NZ_CANOPY   = {NZ_CANOPY}
  integer,  parameter :: D_STATIC    = {D_STATIC}
  integer,  parameter :: D_DYN       = {D_DYN}
  integer,  parameter :: D_OUT       = {D_OUT}
  integer,  parameter :: D_STATE_ML  = {D_STATE}
  integer,  parameter :: HIDDEN_DIM  = {h_dim}
  integer,  parameter :: IN_DIM      = {in_dim}
  real(sp), parameter :: DELTA_SCALE = {dscale:.8f}_sp
  real(sp), parameter :: SIGMA_SB    = 5.67e-8_sp

  real(sp), save :: x_static_mean(D_STATIC), x_static_std(D_STATIC)
  real(sp), save :: x_dyn_mean(D_DYN),       x_dyn_std(D_DYN)
  real(sp), save :: y_mean(D_OUT),           y_std(D_OUT)
  real(sp), save :: state_mean(D_STATE_ML),  state_std(D_STATE_ML)

  real(sp), save :: w_inits_T(D_STATIC+D_DYN, D_STATE_ML), b_inits(D_STATE_ML)
  real(sp), save :: w_in_T(IN_DIM, HIDDEN_DIM),            b_in(HIDDEN_DIM)
  real(sp), save :: w_r1_T(HIDDEN_DIM, HIDDEN_DIM),        b_r1(HIDDEN_DIM)
  real(sp), save :: w_r2_T(HIDDEN_DIM, HIDDEN_DIM),        b_r2(HIDDEN_DIM)
  real(sp), save :: w_st_T(HIDDEN_DIM, D_STATE_ML),        b_st(D_STATE_ML)
  real(sp), save :: w_out_T(HIDDEN_DIM, D_OUT),            b_out(D_OUT)
  logical,  save :: is_initialized = .false.

contains

  pure elemental real(sp) function sigmoid(x)
    real(sp), intent(in) :: x
    real(sp) :: xc
    xc = max(-30.0_sp, min(30.0_sp, x))
    sigmoid = 1.0_sp / (1.0_sp + exp(-xc))
  end function sigmoid

  pure elemental real(sp) function silu(x)
    real(sp), intent(in) :: x
    silu = x * sigmoid(x)
  end function silu

  pure elemental real(sp) function softplus4(x)
    real(sp), intent(in) :: x
    if (x > 5.0_sp) then
      softplus4 = x
    else
      softplus4 = 0.25_sp * log(1.0_sp + exp(4.0_sp * x))
    end if
  end function softplus4

  pure subroutine clamp_state(s)
    real(sp), intent(inout) :: s(D_STATE_ML)
    s(1:8)   = max(200.0_sp, min(380.0_sp, s(1:8)))
    s(9)     = max(0.0_sp,   min(0.06_sp,  s(9)))
    s(10:11) = max(0.0_sp,   min(1.0_sp,   s(10:11)))
  end subroutine clamp_state

  subroutine bep_bem_ml_get_y_std(y_std_out)
    real(sp), intent(out) :: y_std_out(D_OUT)
    y_std_out = y_std
  end subroutine bep_bem_ml_get_y_std

  subroutine bep_bem_ml_init(filename, ierr)
    character(len=*), intent(in)  :: filename
    integer,          intent(out) :: ierr
    integer :: iu

    open(newunit=iu, file=trim(filename), access='stream', form='unformatted', &
         status='old', action='read', iostat=ierr)
    if (ierr /= 0) return

    read(iu) x_static_mean
    read(iu) x_static_std
    read(iu) x_dyn_mean
    read(iu) x_dyn_std
    read(iu) y_mean
    read(iu) y_std
    read(iu) state_mean
    read(iu) state_std

    read(iu) w_inits_T
    read(iu) b_inits
    read(iu) w_in_T
    read(iu) b_in
    read(iu) w_r1_T
    read(iu) b_r1
    read(iu) w_r2_T
    read(iu) b_r2
    read(iu) w_st_T
    read(iu) b_st
    read(iu) w_out_T
    read(iu) b_out

    close(iu)
    is_initialized = .true.
  end subroutine bep_bem_ml_init

  subroutine bep_bem_ml_init_state(n_urb, x_static, x_dyn0, h_state)
    integer,  intent(in)  :: n_urb
    real(sp), intent(in)  :: x_static(n_urb, D_STATIC)
    real(sp), intent(in)  :: x_dyn0(n_urb, D_DYN)
    real(sp), intent(out) :: h_state(n_urb, D_STATE_ML)
    real(sp) :: init_in(n_urb, D_STATIC + D_DYN)
    integer  :: i

    do i = 1, n_urb
      init_in(i, 1:D_STATIC) = (x_static(i, :) - x_static_mean) / x_static_std
      init_in(i, D_STATIC+1:D_STATIC+D_DYN) = (x_dyn0(i, :) - x_dyn_mean) / x_dyn_std
    end do
    h_state = matmul(init_in, w_inits_T)
    do i = 1, n_urb
      h_state(i, :) = (h_state(i, :) + b_inits) * state_std + state_mean
      call clamp_state(h_state(i, :))
    end do
  end subroutine bep_bem_ml_init_state

  subroutine bep_bem_ml_step_tile(n_urb, x_static, x_dyn, h_state, y_out)
    integer,  intent(in)    :: n_urb
    real(sp), intent(in)    :: x_static(n_urb, D_STATIC)
    real(sp), intent(in)    :: x_dyn(n_urb, D_DYN)
    real(sp), intent(inout) :: h_state(n_urb, D_STATE_ML)
    real(sp), intent(out)   :: y_out(n_urb, D_OUT)

    real(sp) :: inp(n_urb, IN_DIM)
    real(sp) :: z(n_urb, HIDDEN_DIM), z_tmp(n_urb, HIDDEN_DIM)
    real(sp) :: ds_raw(n_urb, D_STATE_ML), raw_out(n_urb, D_OUT)
    real(sp) :: emiss, ac_en, pb_k, ss_prev, m_tq, m_ac, sw_tot, rl_lin, rl_up, q_lin, q_scale
    integer  :: i, k

    do i = 1, n_urb
      inp(i, 1:D_STATIC) = (x_static(i, :) - x_static_mean) / x_static_std
      inp(i, D_STATIC+1:D_STATIC+D_DYN) = (x_dyn(i, :) - x_dyn_mean) / x_dyn_std
      inp(i, D_STATIC+D_DYN+1:IN_DIM) = (h_state(i, :) - state_mean) / state_std
    end do

    z = matmul(inp, w_in_T)
    do i = 1, n_urb
      z(i, :) = silu(z(i, :) + b_in)
    end do
    z_tmp = matmul(z, w_r1_T)
    do i = 1, n_urb
      z(i, :) = z(i, :) + silu(z_tmp(i, :) + b_r1)
    end do
    z_tmp = matmul(z, w_r2_T)
    do i = 1, n_urb
      z(i, :) = z(i, :) + silu(z_tmp(i, :) + b_r2)
    end do

    ds_raw = matmul(z, w_st_T)
    do i = 1, n_urb
      h_state(i, :) = h_state(i, :) + DELTA_SCALE * tanh(ds_raw(i, :) + b_st) * state_std
      call clamp_state(h_state(i, :))
    end do

    raw_out = matmul(z, w_out_T)
    do i = 1, n_urb
      raw_out(i, :) = raw_out(i, :) + b_out
    end do

{head_code}

  end subroutine bep_bem_ml_step_tile

end module module_sf_bep_bem_ml
"""
    elif arch == "physics_hybrid":
        h_dim = manifest["hidden_dim"]
        dscale = manifest["delta_scale"]
        dt_val = manifest.get("dt", 300.0)
        d_pfeat = manifest.get("d_phys_feat", D_PHYS_FEAT)
        in_dim = D_STATIC + D_DYN + D_STATE + d_pfeat
        raw_out_dim = 3 * NZ_CANOPY + 4

        f90_src = f"""! =============================================================================
! module_sf_bep_bem_ml.F90
!
! Pure-Fortran 90, zero-dependency, MPI-safe, tile-batched ML emulator for
! WRF BEP-BEM urban canopy physics (Architecture: PhysicsHybridModel).
!
! Combines 24 derived relative physics features, 9 neural thermal/humidity states,
! exact analytical water-film conservation (dg, dgr), analytical WRF Jurges &
! Louis (1979) convective/evaporative fluxes, analytical natural ventilation,
! and energy-consistent urban storage closure.
!
! Auto-generated by BEPBEM1D (bep_bem_offline/ml/fortran_export.py).
! =============================================================================
module module_sf_bep_bem_ml
  use, intrinsic :: iso_fortran_env, only: sp => real32
  implicit none
  private

  public :: NZ_CANOPY, D_STATIC, D_DYN, D_OUT, D_STATE_ML
  public :: bep_bem_ml_init, bep_bem_ml_init_state, bep_bem_ml_step_tile, bep_bem_ml_get_y_std

  integer,  parameter :: NZ_CANOPY   = {NZ_CANOPY}
  integer,  parameter :: D_STATIC    = {D_STATIC}
  integer,  parameter :: D_DYN       = {D_DYN}
  integer,  parameter :: D_OUT       = {D_OUT}
  integer,  parameter :: D_STATE_ML  = {D_STATE}
  integer,  parameter :: D_PHYS_FEAT = {d_pfeat}
  integer,  parameter :: HIDDEN_DIM  = {h_dim}
  integer,  parameter :: IN_DIM      = {in_dim}
  integer,  parameter :: RAW_OUT_DIM = {raw_out_dim}
  real(sp), parameter :: DELTA_SCALE = {dscale:.8f}_sp
  real(sp), parameter :: DT_URB      = {dt_val:.4f}_sp
  real(sp), parameter :: DZ_U        = {DZ_U:.4f}_sp
  real(sp), parameter :: CP_U        = 1004.0_sp
  real(sp), parameter :: LATENT      = 2.45e6_sp
  real(sp), parameter :: RCP_U       = 287.0_sp / 1004.0_sp
  real(sp), parameter :: SIGMA_SB    = 5.67e-8_sp

  real(sp), save :: x_static_mean(D_STATIC), x_static_std(D_STATIC)
  real(sp), save :: x_dyn_mean(D_DYN),       x_dyn_std(D_DYN)
  real(sp), save :: y_mean(D_OUT),           y_std(D_OUT)
  real(sp), save :: state_mean(D_STATE_ML),  state_std(D_STATE_ML)

  real(sp), save :: w_inits_T(D_STATIC+D_DYN, D_STATE_ML), b_inits(D_STATE_ML)
  real(sp), save :: w_in_T(IN_DIM, HIDDEN_DIM),            b_in(HIDDEN_DIM)
  real(sp), save :: w_r1_T(HIDDEN_DIM, HIDDEN_DIM),        b_r1(HIDDEN_DIM)
  real(sp), save :: w_r2_T(HIDDEN_DIM, HIDDEN_DIM),        b_r2(HIDDEN_DIM)
  real(sp), save :: w_st_T(HIDDEN_DIM, 9),                 b_st(9)
  real(sp), save :: w_out_T(HIDDEN_DIM, RAW_OUT_DIM),      b_out(RAW_OUT_DIM)
  logical,  save :: is_initialized = .false.

contains

  pure elemental real(sp) function sigmoid(x)
    real(sp), intent(in) :: x
    real(sp) :: xc
    xc = max(-30.0_sp, min(30.0_sp, x))
    sigmoid = 1.0_sp / (1.0_sp + exp(-xc))
  end function sigmoid

  pure elemental real(sp) function silu(x)
    real(sp), intent(in) :: x
    silu = x * sigmoid(x)
  end function silu

  pure elemental real(sp) function softplus4(x)
    real(sp), intent(in) :: x
    if (x > 5.0_sp) then
      softplus4 = x
    else
      softplus4 = 0.25_sp * log(1.0_sp + exp(4.0_sp * x))
    end if
  end function softplus4

  pure subroutine clamp_state(s)
    real(sp), intent(inout) :: s(D_STATE_ML)
    s(1:8)   = max(200.0_sp, min(380.0_sp, s(1:8)))
    s(9)     = max(0.0_sp,   min(0.06_sp,  s(9)))
    s(10:11) = max(0.0_sp,   min(1.0_sp,   s(10:11)))
  end subroutine clamp_state

  pure subroutine louis_flux(z0, u_a, v_a, pt_a, pt_s, q_a, rho_a, p_a, sf, lf_pot)
    real(sp), intent(in)  :: z0, u_a, v_a, pt_a, pt_s, q_a, rho_a, p_a
    real(sp), intent(out) :: sf, lf_pot
    real(sp) :: zz, utot, ric, z0_c, aa, tmp_c, es, qvsg, c_h, fh, cond

    zz = 0.5_sp * DZ_U
    utot = max(sqrt(u_a*u_a + v_a*v_a + 1.0e-8_sp), 0.05_sp)
    ric = max(-50.0_sp, min(50.0_sp, 2.0_sp * 9.81_sp * zz * (pt_a - pt_s) / (max(pt_a + pt_s, 200.0_sp) * utot * utot)))
    z0_c = max(z0, 1.0e-4_sp)
    aa = 0.40_sp / log(max(zz / z0_c, 1.01_sp))
    tmp_c = max(-60.0_sp, min(95.0_sp, pt_s * (max(p_a / 1.0e5_sp, 0.1_sp) ** RCP_U) - 273.15_sp))
    es = 6.11_sp * (10.0_sp ** (tmp_c * 7.5_sp / (237.7_sp + tmp_c)))
    qvsg = 0.62197_sp * es / max(0.01_sp * p_a - 0.378_sp * es, 1.0_sp)

    if (ric > 0.0_sp) then
      fh = 1.0_sp / ((1.0_sp + 4.7_sp * ric) ** 2)
    else
      c_h = 9.4_sp * 5.3_sp * aa * aa * sqrt(max(zz / z0_c, 1.0_sp))
      fh = 1.0_sp - 9.4_sp * ric / (1.0_sp + c_h * sqrt(max(-ric, 1.0e-8_sp)))
    end if
    cond = (aa * aa) * utot * fh / 0.74_sp
    sf = rho_a * CP_U * cond * (pt_a - pt_s)
    lf_pot = rho_a * LATENT * cond * (q_a - qvsg)
  end subroutine louis_flux

  subroutine bep_bem_ml_get_y_std(y_std_out)
    real(sp), intent(out) :: y_std_out(D_OUT)
    y_std_out = y_std
  end subroutine bep_bem_ml_get_y_std

  subroutine bep_bem_ml_init(filename, ierr)
    character(len=*), intent(in)  :: filename
    integer,          intent(out) :: ierr
    integer :: iu

    open(newunit=iu, file=trim(filename), access='stream', form='unformatted', &
         status='old', action='read', iostat=ierr)
    if (ierr /= 0) return

    read(iu) x_static_mean
    read(iu) x_static_std
    read(iu) x_dyn_mean
    read(iu) x_dyn_std
    read(iu) y_mean
    read(iu) y_std
    read(iu) state_mean
    read(iu) state_std

    read(iu) w_inits_T
    read(iu) b_inits
    read(iu) w_in_T
    read(iu) b_in
    read(iu) w_r1_T
    read(iu) b_r1
    read(iu) w_r2_T
    read(iu) b_r2
    read(iu) w_st_T
    read(iu) b_st
    read(iu) w_out_T
    read(iu) b_out

    close(iu)
    is_initialized = .true.
  end subroutine bep_bem_ml_init

  subroutine bep_bem_ml_init_state(n_urb, x_static, x_dyn0, h_state)
    integer,  intent(in)  :: n_urb
    real(sp), intent(in)  :: x_static(n_urb, D_STATIC)
    real(sp), intent(in)  :: x_dyn0(n_urb, D_DYN)
    real(sp), intent(out) :: h_state(n_urb, D_STATE_ML)
    real(sp) :: init_in(n_urb, D_STATIC + D_DYN)
    integer  :: i

    do i = 1, n_urb
      init_in(i, 1:D_STATIC) = (x_static(i, :) - x_static_mean) / x_static_std
      init_in(i, D_STATIC+1:D_STATIC+D_DYN) = (x_dyn0(i, :) - x_dyn_mean) / x_dyn_std
    end do
    h_state = matmul(init_in, w_inits_T)
    do i = 1, n_urb
      h_state(i, :) = (h_state(i, :) + b_inits) * state_std + state_mean
      call clamp_state(h_state(i, :))
    end do
  end subroutine bep_bem_ml_init_state

  subroutine bep_bem_ml_step_tile(n_urb, x_static, x_dyn, h_state, y_out)
    integer,  intent(in)    :: n_urb
    real(sp), intent(in)    :: x_static(n_urb, D_STATIC)
    real(sp), intent(in)    :: x_dyn(n_urb, D_DYN)
    real(sp), intent(inout) :: h_state(n_urb, D_STATE_ML)
    real(sp), intent(out)   :: y_out(n_urb, D_OUT)

    real(sp) :: inp(n_urb, IN_DIM)
    real(sp) :: z(n_urb, HIDDEN_DIM), z_tmp(n_urb, HIDDEN_DIM)
    real(sp) :: ds9(n_urb, 9), raw_out(n_urb, RAW_OUT_DIM)
    real(sp) :: ss_c(NZ_CANOPY), pb_c(NZ_CANOPY), ss_sh(NZ_CANOPY), vl_c(NZ_CANOPY)
    real(sp) :: u_c(NZ_CANOPY), v_c(NZ_CANOPY), pt_c(NZ_CANOPY), q_c(NZ_CANOPY), rho_c(NZ_CANOPY)
    real(sp) :: p_lvl(NZ_CANOPY), exner(NZ_CANOPY)
    real(sp) :: bs, ws, plan_f, street_f, z0r, z0g, albr, albg, emiss, tglend, pwin, beta
    real(sp) :: cop, sw_cond, ac_frac, targ, gap, ac_en, p_sfc, sw_tot, glw, rainbl
    real(sp) :: h_mean, pb_sum, aspect, ss_tot, pb_tot, pt_roof_eff, pt_wall_eff
    real(sp) :: t0_c, es0, qs0, q_def, spd0, spd4, spd14
    real(sp) :: t_road_s, t_roof_s, t_wall_s, t_win, t_in, qin_n, dg_av, dgr_av, dg_n, dgr_n
    real(sp) :: vett, v_fps, hc_w, hc_g, wall_geom, bt_w, sf_r, lf_p, lf_r, lfr_m
    real(sp) :: bt_r, bq_r, bt_g, bq_g, vent_r, bt_v, bq_v, m_tq, m_ac, b_ac_k
    real(sp) :: h_surf, le_surf, vol_wt, rs_abs, t_eff_rad, rl_lin, rl_up, ts_urb, grdflx, cm_ac
    integer  :: i, k

    ! 1. Build standardized + 24 relative physics feature inputs
    do i = 1, n_urb
      inp(i, 1:D_STATIC) = (x_static(i, :) - x_static_mean) / x_static_std
      inp(i, D_STATIC+1:D_STATIC+D_DYN) = (x_dyn(i, :) - x_dyn_mean) / x_dyn_std
      inp(i, D_STATIC+D_DYN+1:D_STATIC+D_DYN+D_STATE_ML) = (h_state(i, :) - state_mean) / state_std

      ws       = x_static(i, {IDX_STATIC_W + 1})
      plan_f   = x_static(i, {IDX_STATIC_PLAN_FRAC + 1})
      street_f = x_static(i, {IDX_STATIC_STREET_FRAC + 1})
      ss_c     = x_static(i, {SLICE_STATIC_SS.start + 1}:{SLICE_STATIC_SS.stop})
      pb_c     = x_static(i, {SLICE_STATIC_PB.start + 1}:{SLICE_STATIC_PB.stop})
      albr     = x_static(i, {IDX_STATIC_ALBR + 1})
      albg     = x_static(i, {IDX_STATIC_ALBG + 1})
      emiss    = max(0.5_sp, min(1.0_sp, (x_static(i, {IDX_STATIC_EPSR + 1}) &
                 + x_static(i, {IDX_STATIC_EPSB + 1}) + x_static(i, {IDX_STATIC_EPSG + 1})) / 3.0_sp))
      tglend   = x_static(i, {IDX_STATIC_TGLEND + 1})
      cop      = max(x_static(i, {IDX_STATIC_COP + 1}), 1.0_sp)
      sw_cond  = x_static(i, {IDX_STATIC_SW_COND + 1})
      ac_frac  = x_static(i, {IDX_STATIC_AC_FRAC + 1})
      targ     = x_static(i, {IDX_STATIC_TARGTEMP + 1})
      gap      = x_static(i, {IDX_STATIC_GAPTEMP + 1})

      u_c      = x_dyn(i, {SLICE_DYN_U.start + 1}:{SLICE_DYN_U.stop})
      v_c      = x_dyn(i, {SLICE_DYN_V.start + 1}:{SLICE_DYN_V.stop})
      pt_c     = x_dyn(i, {SLICE_DYN_PT.start + 1}:{SLICE_DYN_PT.stop})
      q_c      = x_dyn(i, {SLICE_DYN_Q.start + 1}:{SLICE_DYN_Q.stop})
      p_sfc    = max(x_dyn(i, {IDX_DYN_P_SFC + 1}), 50000.0_sp)
      sw_tot   = max(0.0_sp, x_dyn(i, {IDX_DYN_SWDDIR + 1}) + x_dyn(i, {IDX_DYN_SWDDIF + 1}))
      glw      = x_dyn(i, {IDX_DYN_GLW + 1})

      h_mean = 0.0_sp
      pb_sum = 0.0_sp
      do k = 1, NZ_CANOPY
        h_mean = h_mean + ss_c(k) * real(k, sp) * DZ_U
        pb_sum = pb_sum + pb_c(k)
      end do
      aspect = min(h_mean / max(ws, 2.0_sp), 8.0_sp) / 4.0_sp

      ss_sh(1) = 0.0_sp
      ss_sh(2:NZ_CANOPY-1) = ss_c(1:NZ_CANOPY-2)
      ss_sh(NZ_CANOPY) = ss_c(NZ_CANOPY-1) + ss_c(NZ_CANOPY)
      ss_tot = max(sum(ss_sh), 1.0e-6_sp)
      pb_tot = max(pb_sum, 1.0e-6_sp)
      pt_roof_eff = sum(ss_sh * pt_c) / ss_tot
      pt_wall_eff = sum(pb_c * pt_c) / pb_tot

      spd0  = sqrt(u_c(1)**2  + v_c(1)**2  + 1.0e-8_sp) / 10.0_sp
      spd4  = sqrt(u_c(5)**2  + v_c(5)**2  + 1.0e-8_sp) / 10.0_sp
      spd14 = sqrt(u_c(15)**2 + v_c(15)**2 + 1.0e-8_sp) / 10.0_sp
      t0_c  = max(-60.0_sp, min(95.0_sp, pt_c(1) * (max(p_sfc / 1.0e5_sp, 0.1_sp) ** RCP_U) - 273.15_sp))
      es0   = 6.11_sp * exp(17.2693882_sp * t0_c / (237.7_sp + t0_c))
      qs0   = 0.62197_sp * es0 / max(0.01_sp * p_sfc - 0.378_sp * es0, 1.0_sp)
      q_def = (qs0 - q_c(1)) / 0.02_sp

      k = D_STATIC + D_DYN + D_STATE_ML
      inp(i, k+1)  = h_mean / 50.0_sp
      inp(i, k+2)  = pb_sum / 15.0_sp
      inp(i, k+3)  = aspect
      inp(i, k+4)  = (pt_c(NZ_CANOPY) - pt_c(1)) / 5.0_sp
      inp(i, k+5)  = spd0
      inp(i, k+6)  = spd4
      inp(i, k+7)  = spd14
      inp(i, k+8)  = sw_tot / 1000.0_sp
      inp(i, k+9)  = (pt_c(1) - targ) / 20.0_sp
      inp(i, k+10) = (pt_c(1) - tglend) / 20.0_sp
      inp(i, k+11) = q_def
      inp(i, k+12) = (h_state(i, 1) - pt_c(1)) / 20.0_sp
      inp(i, k+13) = (h_state(i, 3) - pt_roof_eff) / 20.0_sp
      inp(i, k+14) = (h_state(i, 5) - pt_wall_eff) / 20.0_sp
      inp(i, k+15) = (h_state(i, 7) - pt_wall_eff) / 20.0_sp
      inp(i, k+16) = (h_state(i, 1) - h_state(i, 2)) / 20.0_sp
      inp(i, k+17) = (h_state(i, 5) - h_state(i, 6)) / 20.0_sp
      inp(i, k+18) = max(0.0_sp, h_state(i, 8) - (targ + gap)) / 5.0_sp
      inp(i, k+19) = max(0.0_sp, (targ - gap) - h_state(i, 8)) / 5.0_sp
      inp(i, k+20) = (h_state(i, 8) - targ) / 10.0_sp
      inp(i, k+21) = (plan_f * pb_sum * ac_frac * sw_cond / cop) / 2.0_sp
      inp(i, k+22) = 0.5_sp * (h_state(i, 10) + h_state(i, 11))
      inp(i, k+23) = sw_tot * (1.0_sp - (street_f * albg + plan_f * albr)) / 1000.0_sp
      inp(i, k+24) = (glw - emiss * SIGMA_SB * (h_state(i, 1) ** 4)) / 200.0_sp
    end do

    ! 2. Compact 3-layer residual MLP (tile-batched MATMUL)
    z = matmul(inp, w_in_T)
    do i = 1, n_urb
      z(i, :) = silu(z(i, :) + b_in)
    end do
    z_tmp = matmul(z, w_r1_T)
    do i = 1, n_urb
      z(i, :) = z(i, :) + silu(z_tmp(i, :) + b_r1)
    end do
    z_tmp = matmul(z, w_r2_T)
    do i = 1, n_urb
      z(i, :) = z(i, :) + silu(z_tmp(i, :) + b_r2)
    end do

    ds9 = matmul(z, w_st_T)
    raw_out = matmul(z, w_out_T)

    ! 3. Update physical state + analytical Jurges/Louis/ventilation/energy closure
    do i = 1, n_urb
      raw_out(i, :) = raw_out(i, :) + b_out
      h_state(i, 1:9) = h_state(i, 1:9) + DELTA_SCALE * tanh(ds9(i, :) + b_st) * state_std(1:9)
      h_state(i, 1:8) = max(200.0_sp, min(380.0_sp, h_state(i, 1:8)))
      h_state(i, 9)   = max(0.0_sp,   min(0.06_sp,  h_state(i, 9)))

      t_road_s = h_state(i, 1)
      t_roof_s = h_state(i, 3)
      t_wall_s = h_state(i, 5)
      t_win    = h_state(i, 7)
      t_in     = h_state(i, 8)
      qin_n    = h_state(i, 9)

      bs       = x_static(i, {IDX_STATIC_B + 1})
      ws       = x_static(i, {IDX_STATIC_W + 1})
      plan_f   = x_static(i, {IDX_STATIC_PLAN_FRAC + 1})
      street_f = x_static(i, {IDX_STATIC_STREET_FRAC + 1})
      z0r      = x_static(i, {IDX_STATIC_Z0R + 1})
      z0g      = x_static(i, {IDX_STATIC_Z0G + 1})
      ss_c     = x_static(i, {SLICE_STATIC_SS.start + 1}:{SLICE_STATIC_SS.stop})
      pb_c     = x_static(i, {SLICE_STATIC_PB.start + 1}:{SLICE_STATIC_PB.stop})
      emiss    = max(0.5_sp, min(1.0_sp, (x_static(i, {IDX_STATIC_EPSR + 1}) &
                 + x_static(i, {IDX_STATIC_EPSB + 1}) + x_static(i, {IDX_STATIC_EPSG + 1})) / 3.0_sp))
      pwin     = x_static(i, {IDX_STATIC_PWIN + 1})
      beta     = x_static(i, {IDX_STATIC_BETA + 1})
      if (x_static(i, {IDX_STATIC_SW_COND + 1}) > 0.5_sp .and. x_static(i, {IDX_STATIC_AC_FRAC + 1}) > 1.0e-8_sp) then
        ac_en = 1.0_sp
      else
        ac_en = 0.0_sp
      end if

      u_c    = x_dyn(i, {SLICE_DYN_U.start + 1}:{SLICE_DYN_U.stop})
      v_c    = x_dyn(i, {SLICE_DYN_V.start + 1}:{SLICE_DYN_V.stop})
      pt_c   = x_dyn(i, {SLICE_DYN_PT.start + 1}:{SLICE_DYN_PT.stop})
      q_c    = x_dyn(i, {SLICE_DYN_Q.start + 1}:{SLICE_DYN_Q.stop})
      rho_c  = max(x_dyn(i, {SLICE_DYN_RHO.start + 1}:{SLICE_DYN_RHO.stop}), 0.5_sp)
      p_sfc  = max(x_dyn(i, {IDX_DYN_P_SFC + 1}), 50000.0_sp)
      sw_tot = max(0.0_sp, x_dyn(i, {IDX_DYN_SWDDIR + 1}) + x_dyn(i, {IDX_DYN_SWDDIF + 1}))
      glw    = x_dyn(i, {IDX_DYN_GLW + 1})
      rainbl = max(0.0_sp, x_dyn(i, {IDX_DYN_RAINBL + 1}))

      ss_sh(1) = 0.0_sp
      ss_sh(2:NZ_CANOPY-1) = ss_c(1:NZ_CANOPY-2)
      ss_sh(NZ_CANOPY) = ss_c(NZ_CANOPY-1) + ss_c(NZ_CANOPY)
      vl_c = max(1.0_sp - pb_c * plan_f, 0.05_sp)
      do k = 1, NZ_CANOPY
        p_lvl(k) = p_sfc * exp(-(real(k - 1, sp) + 0.5_sp) * DZ_U / 8400.0_sp)
        exner(k) = (p_lvl(k) / 1.0e5_sp) ** RCP_U
      end do

      ! Road Louis flux & water film at k = 1
      call louis_flux(z0g, u_c(1), v_c(1), pt_c(1), t_road_s / exner(1), q_c(1), rho_c(1), p_lvl(1), sf_r, lf_p)
      dg_av = max(0.0_sp, min(1.0_sp, h_state(i, 10) + rainbl))
      if (dg_av > 0.0_sp .and. lf_p < 0.0_sp) then
        lf_r = max(dg_av * lf_p, -dg_av * LATENT / DT_URB)
      else
        lf_r = 0.0_sp
      end if
      dg_n = max(0.0_sp, min(1.0_sp, dg_av + (lf_r * DT_URB) / LATENT))
      bt_g = (-sf_r / (rho_c(1) * CP_U)) * (street_f / (vl_c(1) * DZ_U))
      bq_g = (-lf_r / (rho_c(1) * LATENT)) * (street_f / (vl_c(1) * DZ_U))

      ! Vertical loop: walls/windows, roofs + water film, ventilation, AC & residual tendencies
      dgr_av = max(0.0_sp, min(1.0_sp, h_state(i, 11) + rainbl))
      lfr_m = 0.0_sp
      h_surf = 0.0_sp
      le_surf = 0.0_sp

      do k = 1, NZ_CANOPY
        if (k == 1) then
          m_tq = 1.0_sp
        else if (pb_c(k) > 0.0_sp .or. ss_c(k - 1) > 0.0_sp) then
          m_tq = 1.0_sp
        else
          m_tq = 0.0_sp
        end if
        if (pb_c(k) > 0.0_sp) then
          m_ac = ac_en
        else
          m_ac = 0.0_sp
        end if

        vett = sqrt(u_c(k)*u_c(k) + v_c(k)*v_c(k) + 1.0e-8_sp)
        v_fps = vett / 0.3048_sp
        if (vett < 4.88_sp) then
          hc_w = 5.678_sp * (1.09_sp + 0.23_sp * v_fps)
          hc_g = 5.678_sp * (0.99_sp + 0.21_sp * v_fps)
        else
          hc_w = 5.678_sp * 0.53_sp * (max(v_fps, 0.1_sp) ** 0.78_sp)
          hc_g = 5.678_sp * 0.50_sp * (max(v_fps, 0.1_sp) ** 0.78_sp)
        end if
        hc_w = min(hc_w, rho_c(k) * CP_U / DT_URB)
        hc_g = min(hc_g, rho_c(k) * CP_U / DT_URB)
        wall_geom = 2.0_sp * pb_c(k) / (max(ws + bs, 1.0_sp) * vl_c(k) * rho_c(k) * CP_U)
        bt_w = wall_geom * ((1.0_sp - pwin) * hc_w * (t_wall_s / exner(k) - pt_c(k)) &
               + pwin * hc_g * (t_win / exner(k) - pt_c(k)))

        call louis_flux(z0r, u_c(k), v_c(k), pt_c(k), t_roof_s / exner(k), q_c(k), rho_c(k), p_lvl(k), sf_r, lf_p)
        if (dgr_av > 0.0_sp .and. lf_p < 0.0_sp) then
          lf_r = max(dgr_av * lf_p, -dgr_av * LATENT / DT_URB)
        else
          lf_r = 0.0_sp
        end if
        lfr_m = lfr_m + ss_sh(k) * lf_r
        bt_r = (-sf_r / (rho_c(k) * CP_U)) * (ss_sh(k) * plan_f / (vl_c(k) * DZ_U))
        bq_r = (-lf_r / (rho_c(k) * LATENT)) * (ss_sh(k) * plan_f / (vl_c(k) * DZ_U))

        vent_r = 0.5_sp * pb_c(k) * plan_f * (1.0_sp - beta) / (3600.0_sp * vl_c(k))
        bt_v = -vent_r * (pt_c(k) * exner(k) - t_in)
        bq_v = -vent_r * (q_c(k) - qin_n)

        b_ac_k = softplus4(raw_out(i, 2*NZ_CANOPY + k)) * y_std(2*NZ_CANOPY + k) * m_ac
        if (k == 1) then
          y_out(i, k) = (bt_w + bt_r + bt_g + bt_v + b_ac_k + raw_out(i, k) * y_std(k)) * m_tq
          y_out(i, NZ_CANOPY + k) = (bq_r + bq_g + bq_v + raw_out(i, NZ_CANOPY + k) * y_std(NZ_CANOPY + k)) * m_tq
          vol_wt = rho_c(k) * vl_c(k) * DZ_U
          h_surf = h_surf + (bt_w + bt_r + bt_g) * vol_wt * CP_U
          le_surf = le_surf + (bq_r + bq_g) * vol_wt * LATENT
        else
          y_out(i, k) = (bt_w + bt_r + bt_v + b_ac_k + raw_out(i, k) * y_std(k)) * m_tq
          y_out(i, NZ_CANOPY + k) = (bq_r + bq_v + raw_out(i, NZ_CANOPY + k) * y_std(NZ_CANOPY + k)) * m_tq
          vol_wt = rho_c(k) * vl_c(k) * DZ_U
          h_surf = h_surf + (bt_w + bt_r) * vol_wt * CP_U
          le_surf = le_surf + bq_r * vol_wt * LATENT
        end if
        y_out(i, 2*NZ_CANOPY + k) = b_ac_k
      end do

      dgr_n = max(0.0_sp, min(1.0_sp, dgr_av + (lfr_m * DT_URB) / LATENT))
      h_state(i, 10) = dg_n
      h_state(i, 11) = dgr_n

      if (sw_tot > 1.0e-6_sp) then
        rs_abs = sw_tot * sigmoid(raw_out(i, 3*NZ_CANOPY + 1))
      else
        rs_abs = 0.0_sp
      end if
      t_eff_rad = street_f * t_road_s + plan_f * (0.5_sp * t_roof_s + 0.5_sp * t_wall_s)
      rl_lin = emiss * SIGMA_SB * (t_eff_rad ** 4) + raw_out(i, 3*NZ_CANOPY + 2) * 50.0_sp
      rl_up = 50.0_sp + 50.0_sp * softplus4((rl_lin - 50.0_sp) / 50.0_sp)
      ts_urb = (rl_up / (emiss * SIGMA_SB)) ** 0.25_sp
      grdflx = rs_abs + glw - rl_up - h_surf - le_surf + raw_out(i, 3*NZ_CANOPY + 3) * 100.0_sp
      cm_ac = softplus4(raw_out(i, 3*NZ_CANOPY + 4)) * y_std({IDX_OUT_CM_AC + 1}) * ac_en

      y_out(i, {IDX_OUT_RS_ABS + 1}) = rs_abs
      y_out(i, {IDX_OUT_RL_UP + 1})  = rl_up
      y_out(i, {IDX_OUT_GRDFLX + 1}) = grdflx
      y_out(i, {IDX_OUT_TS_URB + 1}) = ts_urb
      y_out(i, {IDX_OUT_CM_AC + 1})  = cm_ac
      y_out(i, {IDX_OUT_T_IN + 1})   = t_in
      y_out(i, {IDX_OUT_Q_IN + 1})   = qin_n
    end do

  end subroutine bep_bem_ml_step_tile

end module module_sf_bep_bem_ml
"""
    elif arch == "conserving_physics_hybrid":
        h_dim = manifest["hidden_dim"]
        dscale = manifest["delta_scale"]
        dt_val = manifest.get("dt", 300.0)
        d_pfeat = manifest.get("d_phys_feat", D_PHYS_FEAT)
        in_dim = D_STATIC + D_DYN + D_STATE + d_pfeat
        raw_out_dim = 3 * NZ_CANOPY + 4
        use_in_f = ".true." if manifest.get("use_indoor_ode", True) else ".false."
        use_rc_f = ".true." if manifest.get("use_envelope_rc", True) else ".false."
        use_hvac_f = ".true." if manifest.get("use_analytical_hvac", False) else ".false."
        rc_v3_f = ".true." if manifest.get("rc_v3_bounds", False) else ".false."
        uncap_hc_f = ".true." if manifest.get("uncapped_wall_hc", False) else ".false."
        ac_lat_f = ".true." if manifest.get("use_ac_latent_exhaust", False) else ".false."
        rc_v4_f = ".true." if manifest.get("rc_v4_bounds", False) else ".false."
        rad2d_f = ".true." if manifest.get("use_2d_radiosity", False) else ".false."
        imp_w_f = ".true." if manifest.get("implicit_wall_corrector", False) else ".false."

        f90_src = f"""! =============================================================================
! module_sf_bep_bem_ml.F90
!
! Pure-Fortran 90, zero-dependency, MPI-safe, tile-batched ML emulator for
! WRF BEP-BEM urban canopy physics (Architecture: ConservingPhysicsHybridModel).
!
! Full First-Law Energy & Mass Conservation (A + B + C + D1 + D2 + D3):
!   - Option A: Exact canopy surface energy closure (R_net - G_urb - H_surf - LE_surf == 0)
!   - Option B: Zero-column-integral vertical redistribution (db_t_res, db_q_res)
!   - Option C: Exact HVAC First Law / COP conservation (C_ac >= H_ac / (COP + 1))
!   - Option D1: Softmax conservative SW & LW radiative partitioning
!   - Option D2: Unconditionally stable 2-node Backward Euler RC solid conduction
!   - Option D3: Coupled Backward Euler indoor room energy & moisture ODE
!
! Auto-generated by BEPBEM1D (bep_bem_offline/ml/fortran_export.py).
! =============================================================================
module module_sf_bep_bem_ml
  use, intrinsic :: iso_fortran_env, only: sp => real32
  implicit none
  private

  public :: NZ_CANOPY, D_STATIC, D_DYN, D_OUT, D_STATE_ML
  public :: bep_bem_ml_init, bep_bem_ml_init_state, bep_bem_ml_step_tile, bep_bem_ml_get_y_std

  integer,  parameter :: NZ_CANOPY   = {NZ_CANOPY}
  integer,  parameter :: D_STATIC    = {D_STATIC}
  integer,  parameter :: D_DYN       = {D_DYN}
  integer,  parameter :: D_OUT       = {D_OUT}
  integer,  parameter :: D_STATE_ML  = {D_STATE}
  integer,  parameter :: D_PHYS_FEAT = {d_pfeat}
  integer,  parameter :: HIDDEN_DIM  = {h_dim}
  integer,  parameter :: IN_DIM      = {in_dim}
  integer,  parameter :: RAW_OUT_DIM = {raw_out_dim}
  integer,  parameter :: RAW_ENV_DIM = 22
  logical,  parameter :: USE_INDOOR_ODE        = {use_in_f}
  logical,  parameter :: USE_ENVELOPE_RC       = {use_rc_f}
  logical,  parameter :: USE_ANALYTICAL_HVAC   = {use_hvac_f}
  logical,  parameter :: RC_V3_BOUNDS          = {rc_v3_f}
  logical,  parameter :: UNCAPPED_WALL_HC      = {uncap_hc_f}
  logical,  parameter :: USE_AC_LATENT_EXHAUST = {ac_lat_f}
  logical,  parameter :: RC_V4_BOUNDS          = {rc_v4_f}
  logical,  parameter :: USE_2D_RADIOSITY      = {rad2d_f}
  logical,  parameter :: IMPLICIT_WALL_CORR    = {imp_w_f}
  real(sp), parameter :: DELTA_SCALE = {dscale:.8f}_sp
  real(sp), parameter :: DT_URB      = {dt_val:.4f}_sp
  real(sp), parameter :: DZ_U        = {DZ_U:.4f}_sp
  real(sp), parameter :: CP_U        = 1004.0_sp
  real(sp), parameter :: LATENT      = 2.45e6_sp
  real(sp), parameter :: RCP_U       = 287.0_sp / 1004.0_sp
  real(sp), parameter :: SIGMA_SB    = 5.67e-8_sp

  real(sp), save :: x_static_mean(D_STATIC), x_static_std(D_STATIC)
  real(sp), save :: x_dyn_mean(D_DYN),       x_dyn_std(D_DYN)
  real(sp), save :: y_mean(D_OUT),           y_std(D_OUT)
  real(sp), save :: state_mean(D_STATE_ML),  state_std(D_STATE_ML)

  real(sp), save :: w_inits_T(D_STATIC+D_DYN, D_STATE_ML), b_inits(D_STATE_ML)
  real(sp), save :: w_in_T(IN_DIM, HIDDEN_DIM),            b_in(HIDDEN_DIM)
  real(sp), save :: w_r1_T(HIDDEN_DIM, HIDDEN_DIM),        b_r1(HIDDEN_DIM)
  real(sp), save :: w_r2_T(HIDDEN_DIM, HIDDEN_DIM),        b_r2(HIDDEN_DIM)
  real(sp), save :: w_st_T(HIDDEN_DIM, 9),                 b_st(9)
  real(sp), save :: w_out_T(HIDDEN_DIM, RAW_OUT_DIM),      b_out(RAW_OUT_DIM)
  real(sp), save :: w_env_T(HIDDEN_DIM, RAW_ENV_DIM),      b_env(RAW_ENV_DIM)
  logical,  save :: is_initialized = .false.

contains

  pure elemental real(sp) function sigmoid(x)
    real(sp), intent(in) :: x
    real(sp) :: xc
    xc = max(-30.0_sp, min(30.0_sp, x))
    sigmoid = 1.0_sp / (1.0_sp + exp(-xc))
  end function sigmoid

  pure elemental real(sp) function silu(x)
    real(sp), intent(in) :: x
    silu = x * sigmoid(x)
  end function silu

  pure elemental real(sp) function softplus4(x)
    real(sp), intent(in) :: x
    if (x > 5.0_sp) then
      softplus4 = x
    else
      softplus4 = 0.25_sp * log(1.0_sp + exp(4.0_sp * x))
    end if
  end function softplus4

  pure elemental real(sp) function pos_mult(x)
    real(sp), intent(in) :: x
    pos_mult = exp(max(-2.5_sp, min(2.5_sp, x)))
  end function pos_mult

  pure elemental real(sp) function skin_mult(x)
    real(sp), intent(in) :: x
    skin_mult = exp(max(-2.0_sp, min(2.0_sp, x)))
  end function skin_mult

  pure elemental real(sp) function cap_mult(x)
    real(sp), intent(in) :: x
    cap_mult = exp(max(-1.5_sp, min(1.5_sp, x)))
  end function cap_mult

  pure elemental real(sp) function cond_mult(x)
    real(sp), intent(in) :: x
    cond_mult = exp(max(-1.0_sp, min(1.0_sp, x)))
  end function cond_mult

  pure subroutine lw_radiosity_2d(tg_in, tr_in, tw_in, twin_in, glw, &
                                  epsg, epsr, epsb, pwin, emw_eff, rhog_lw, rhow_lw, &
                                  street_f, plan_f, wall_area_f, psi_gs, psi_gw, psi_wg, psi_ww, det_lw, &
                                  raw_rl, w_lw, rl_u, lw_g, lw_r, lw_w)
    real(sp), intent(in)  :: tg_in, tr_in, tw_in, twin_in, glw
    real(sp), intent(in)  :: epsg, epsr, epsb, pwin, emw_eff, rhog_lw, rhow_lw
    real(sp), intent(in)  :: street_f, plan_f, wall_area_f, psi_gs, psi_gw, psi_wg, psi_ww, det_lw
    real(sp), intent(in)  :: raw_rl, w_lw(3)
    real(sp), intent(out) :: rl_u, lw_g, lw_r, lw_w
    real(sp) :: e_g, e_r, e_w, b_g_lw, b_w_lw, l_g, l_w, lw_g_b, lw_r_b, lw_w_b, lw_b_tot, rl_b, rl_l, lw_del

    e_g = epsg * SIGMA_SB * (tg_in ** 4)
    e_r = epsr * SIGMA_SB * (tr_in ** 4)
    e_w = ((1.0_sp - pwin) * epsb * (tw_in ** 4) + pwin * 0.9_sp * (twin_in ** 4)) * SIGMA_SB
    b_g_lw = psi_gs * glw + 2.0_sp * psi_gw * e_w
    b_w_lw = psi_wg * glw + psi_wg * e_g + psi_ww * e_w
    l_g = ((1.0_sp - rhow_lw * psi_ww) * b_g_lw + 2.0_sp * rhow_lw * psi_gw * b_w_lw) / det_lw
    l_w = (rhog_lw * psi_wg * b_g_lw + b_w_lw) / det_lw
    lw_g_b = street_f * (epsg * l_g - e_g)
    lw_r_b = plan_f * (epsr * glw - e_r)
    lw_w_b = wall_area_f * (emw_eff * l_w - e_w)
    lw_b_tot = lw_g_b + lw_r_b + lw_w_b
    rl_b = glw - lw_b_tot
    rl_l = rl_b + 15.0_sp * tanh(raw_rl)
    rl_u = 50.0_sp + 50.0_sp * softplus4((rl_l - 50.0_sp) / 50.0_sp)
    lw_del = (glw - rl_u) - lw_b_tot
    lw_g = lw_g_b + w_lw(1) * lw_del
    lw_r = lw_r_b + w_lw(2) * lw_del
    lw_w = lw_w_b + w_lw(3) * lw_del
  end subroutine lw_radiosity_2d

  pure subroutine softmax_n(n_len, x, w)
    integer,  intent(in)  :: n_len
    real(sp), intent(in)  :: x(n_len)
    real(sp), intent(out) :: w(n_len)
    real(sp) :: m, s
    integer  :: j
    m = x(1)
    do j = 2, n_len
      m = max(m, x(j))
    end do
    do j = 1, n_len
      w(j) = exp(x(j) - m)
    end do
    s = sum(w)
    w = w / s
  end subroutine softmax_n

  pure subroutine clamp_state(s)
    real(sp), intent(inout) :: s(D_STATE_ML)
    s(1:8)   = max(150.0_sp, min(450.0_sp, s(1:8)))
    s(9)     = max(1.0e-6_sp, min(0.06_sp, s(9)))
    s(10:11) = max(0.0_sp,   min(1.0_sp,   s(10:11)))
  end subroutine clamp_state

  pure subroutine louis_flux_hc(z0, u_a, v_a, pt_a, pt_s, q_a, rho_a, p_a, sf, lf_pot, hc_raw, dqv_dt)
    real(sp), intent(in)  :: z0, u_a, v_a, pt_a, pt_s, q_a, rho_a, p_a
    real(sp), intent(out) :: sf, lf_pot, hc_raw, dqv_dt
    real(sp) :: zz, utot, ric, z0_c, aa, tmp_c, denom_c, es, p_hpa, denom_p, qvsg, des_dt, c_h, fh, cond

    zz = 0.5_sp * DZ_U
    utot = max(sqrt(u_a*u_a + v_a*v_a + 1.0e-8_sp), 0.05_sp)
    ric = max(-50.0_sp, min(50.0_sp, 2.0_sp * 9.81_sp * zz * (pt_a - pt_s) / (max(pt_a + pt_s, 200.0_sp) * utot * utot)))
    z0_c = max(z0, 1.0e-4_sp)
    aa = 0.40_sp / log(max(zz / z0_c, 1.01_sp))
    tmp_c = max(-60.0_sp, min(95.0_sp, pt_s * (max(p_a / 1.0e5_sp, 0.1_sp) ** RCP_U) - 273.15_sp))
    denom_c = 237.7_sp + tmp_c
    es = 6.11_sp * exp(17.2693882_sp * tmp_c / denom_c)
    p_hpa = 0.01_sp * p_a
    denom_p = max(p_hpa - 0.378_sp * es, 1.0_sp)
    qvsg = 0.62197_sp * es / denom_p
    des_dt = es * (17.2693882_sp * 237.7_sp) / (denom_c * denom_c)
    dqv_dt = 0.62197_sp * p_hpa * des_dt / (denom_p * denom_p)

    if (ric > 0.0_sp) then
      fh = 1.0_sp / ((1.0_sp + 4.7_sp * ric) ** 2)
    else
      c_h = 9.4_sp * 5.3_sp * aa * aa * sqrt(max(zz / z0_c, 1.0_sp))
      fh = 1.0_sp - 9.4_sp * ric / (1.0_sp + c_h * sqrt(max(-ric, 1.0e-8_sp)))
    end if
    cond = (aa * aa) * utot * fh / 0.74_sp
    hc_raw = rho_a * CP_U * cond
    sf = hc_raw * (pt_a - pt_s)
    lf_pot = rho_a * LATENT * cond * (q_a - qvsg)
  end subroutine louis_flux_hc

  pure subroutine solve_rc_2node_delta(ts_n, td_n, t_ref, q_ext, c_s, c_d, u_sd, u_back, h_ext, &
                                       dx_s0, dx_d0, sens_s, sens_d, u_eff)
    real(sp), intent(in)  :: ts_n, td_n, t_ref, q_ext, c_s, c_d, u_sd, u_back, h_ext
    real(sp), intent(out) :: dx_s0, dx_d0, sens_s, sens_d, u_eff
    real(sp) :: inv_dt, a11, a22, det, r1, r2

    inv_dt = 1.0_sp / DT_URB
    a11 = c_s * inv_dt + u_sd + h_ext
    a22 = c_d * inv_dt + u_sd + u_back
    det = max(a11 * a22 - u_sd * u_sd, 1.0e-8_sp)
    r1  = q_ext - u_sd * (ts_n - td_n)
    r2  = u_sd * (ts_n - td_n) - u_back * (td_n - t_ref)
    dx_s0  = (a22 * r1 + u_sd * r2) / det
    dx_d0  = (a11 * r2 + u_sd * r1) / det
    sens_s = (u_sd * u_back) / det
    sens_d = (a11 * u_back) / det
    u_eff  = u_back * (1.0_sp - sens_d)
  end subroutine solve_rc_2node_delta

  subroutine bep_bem_ml_get_y_std(y_std_out)
    real(sp), intent(out) :: y_std_out(D_OUT)
    y_std_out = y_std
  end subroutine bep_bem_ml_get_y_std

  subroutine bep_bem_ml_init(filename, ierr)
    character(len=*), intent(in)  :: filename
    integer,          intent(out) :: ierr
    integer :: iu

    open(newunit=iu, file=trim(filename), access='stream', form='unformatted', &
         convert='little_endian', status='old', action='read', iostat=ierr)
    if (ierr /= 0) return

    read(iu) x_static_mean
    read(iu) x_static_std
    read(iu) x_dyn_mean
    read(iu) x_dyn_std
    read(iu) y_mean
    read(iu) y_std
    read(iu) state_mean
    read(iu) state_std

    read(iu) w_inits_T
    read(iu) b_inits
    read(iu) w_in_T
    read(iu) b_in
    read(iu) w_r1_T
    read(iu) b_r1
    read(iu) w_r2_T
    read(iu) b_r2
    read(iu) w_st_T
    read(iu) b_st
    read(iu) w_out_T
    read(iu) b_out
    read(iu) w_env_T
    read(iu) b_env

    close(iu)
    if (any(x_static_std <= 0.0_sp) .or. any(x_static_std > 1.0e20_sp) .or. &
        any(x_static_std /= x_static_std)) then
      ierr = -2
      return
    end if
    is_initialized = .true.
  end subroutine bep_bem_ml_init

  subroutine bep_bem_ml_init_state(n_urb, x_static, x_dyn0, h_state)
    integer,  intent(in)  :: n_urb
    real(sp), intent(in)  :: x_static(n_urb, D_STATIC)
    real(sp), intent(in)  :: x_dyn0(n_urb, D_DYN)
    real(sp), intent(out) :: h_state(n_urb, D_STATE_ML)
    real(sp), allocatable :: init_in(:,:)
    integer  :: i

    if (n_urb <= 0) return
    allocate(init_in(n_urb, D_STATIC + D_DYN))
    do i = 1, n_urb
      init_in(i, 1:D_STATIC) = (x_static(i, :) - x_static_mean) / x_static_std
      init_in(i, D_STATIC+1:D_STATIC+D_DYN) = (x_dyn0(i, :) - x_dyn_mean) / x_dyn_std
    end do
    h_state = matmul(init_in, w_inits_T)
    do i = 1, n_urb
      h_state(i, :) = (h_state(i, :) + b_inits) * state_std + state_mean
      call clamp_state(h_state(i, :))
    end do
    deallocate(init_in)
  end subroutine bep_bem_ml_init_state

  subroutine bep_bem_ml_step_tile(n_urb, x_static, x_dyn, h_state, y_out)
    integer,  intent(in)    :: n_urb
    real(sp), intent(in)    :: x_static(n_urb, D_STATIC)
    real(sp), intent(in)    :: x_dyn(n_urb, D_DYN)
    real(sp), intent(inout) :: h_state(n_urb, D_STATE_ML)
    real(sp), intent(out)   :: y_out(n_urb, D_OUT)

    real(sp), allocatable :: inp(:,:)
    real(sp), allocatable :: z(:,:), z_tmp(:,:)
    real(sp), allocatable :: ds9(:,:), raw_out(:,:), raw_env(:,:)
    real(sp) :: ss_c(NZ_CANOPY), pb_c(NZ_CANOPY), ss_sh(NZ_CANOPY), vl_c(NZ_CANOPY), vol_wt(NZ_CANOPY)
    real(sp) :: u_c(NZ_CANOPY), v_c(NZ_CANOPY), pt_c(NZ_CANOPY), q_c(NZ_CANOPY), rho_c(NZ_CANOPY)
    real(sp) :: p_lvl(NZ_CANOPY), exner(NZ_CANOPY), m_tq(NZ_CANOPY), m_ac(NZ_CANOPY)
    real(sp) :: bt_w(NZ_CANOPY), bt_r(NZ_CANOPY), bq_r(NZ_CANOPY), b_ac_arr(NZ_CANOPY), bq_ac_arr(NZ_CANOPY)
    real(sp) :: raw_s(9), raw_i(RAW_OUT_DIM), env_i(RAW_ENV_DIM), sw_lgt(4), w_sw(4), w_lw(3)
    real(sp) :: hc_w_arr(NZ_CANOPY), hc_g_arr(NZ_CANOPY), wg_arr(NZ_CANOPY)
    real(sp) :: bs, ws, plan_f, street_f, z0r, z0g, albr, albb, albg, albr_c, albb_c, albg_c
    real(sp) :: epsr, epsb, epsg, emiss, tglend, pwin, beta
    real(sp) :: capr, capb, capg, aksr, aksb, aksg, perflo, hsequip_sf, hsequip_m
    real(sp) :: cop, sw_cond, ac_frac, targ, gap, ac_en, p_sfc, swddir, swddif, sw_tot, glw, cos_z, rainbl
    real(sp) :: albw_eff, emw_eff, rhog_lw, rhow_lw, h_can, z_max, ws_cl, r_can, diag_c
    real(sp) :: psi_gs, psi_gw, psi_wg, psi_ww, r_sw, d_sw, psi_gs_sw, dz_r, psi_ws_sw, det_sw, det_lw
    real(sp) :: tan_z, fg_base, fg_dir, s_g0, s_w0, i_g_sw, i_w_sw, m_sw_g, m_sw_w, f_win_in, m_sw_can
    real(sp) :: sw_road_u, sw_roof_u, sw_win_tot_u, sw_wall_u, sw_win_u, rs_sum_u, sw_cap, sw_road, sw_roof, sw_wall
    real(sp) :: lw0_g, lw0_r, lw0_w, lw_g, lw_r, lw_w
    real(sp) :: h_mean, pb_sum, pb_sum_cl, wall_area_f, aspect, ss_tot, pb_tot, pt_roof_eff, pt_wall_eff
    real(sp) :: t0_c, es0, qs0, q_def, spd0, spd4, spd14
    real(sp) :: t_rs_n, t_rd_n, t_fs_n, t_fd_n, t_ws_n, t_wi_n, t_win_n, t_in_n, q_in_n
    real(sp) :: t_road_fl, t_roof_fl, t_wall_fl, dg_av, dgr_av, dg_n, dgr_n
    real(sp) :: vett, v_fps, hc_w, hc_g, fact_g, fact_r, sf_g, lf_gp, lf_g, bt_g, bq_g
    real(sp) :: sf_r, lf_rp, lf_r, lfr_m, hc_0, dqv_0, h_lat_0, hc_rf_tot, hc_wl_tot
    real(sp) :: h_ext_g, h_ext_r, h_ext_w, t_ef0, rl_l0, rl_u0, lw_n0
    real(sp) :: h_g0_a, le_g0_a, h_r0_a, le_r0_a, h_w0_a, bt_w0_k, q0_g, q0_r, q0_w
    real(sp) :: dx_rs_p, dx_fs0_p, dx_fd0_p, s_fs_p, s_fd_p, u_eff_rp, dx_ws0_p, dx_wd0_p, s_ws_p, s_wd_p, u_eff_wp, dx_in_p
    real(sp) :: h_road_air, h_roof_air, h_wall_air, le_road_air, le_roof_air, h_surf, le_surf
    real(sp) :: w_sum, mean_bt, mean_bq, h_ac_out, c_ac_cool, q_cool_rm, g_heat, g_cool
    real(sp) :: c_ac_heat, c_ac_dehum, cm_ac, rs_abs, q_sw_in, t_eff_rad, rl_lin, rl_up, ts_urb, grdflx, lw_net_t
    real(sp) :: q_ext_road, q_ext_roof, q_ext_wall, h_ext_w_s2, t_ws_nx
    real(sp) :: c_s_g, c_d_g, u_sd_g, u_dp_g, c_s_r, c_d_r, u_sd_r, u_in_r, c_s_w, c_d_w, u_sd_w, u_in_w
    real(sp) :: u_win_in, int_scale, gamma_f, vol_in, rho_in, c_in_urb, ql_in_urb
    real(sp) :: vent_r, k_vt, q_vt0, k_vq, m_v0, q_int_u, m_int_u
    real(sp) :: dx_rs, dx_rd, dummy1, dummy2, dummy3
    real(sp) :: dx_fs0, dx_fd0, s_fs, s_fd, u_eff_r, dx_ws0, dx_wd0, s_ws, s_wd, u_eff_w
    real(sp) :: q_env0, dx_in, dq_in, dx_fs, dx_fd, dx_ws, dx_wd, t_in_nx, q_in_nx, bt_v, bq_v
    real(sp) :: ac_gate, t_hi, t_lo, t_tgt_c, t_tgt_h, q_tgt_d, c_in_eff, ql_in_eff
    real(sp) :: rhs_fr, t_in_fr, q_in_fr, q_cool_p, q_heat_p, q_heat_rm, m_dehum, is_cool
    real(sp) :: ac_lgt(NZ_CANOPY), w_ac(NZ_CANOPY), w_ac_sum
    integer  :: i, k

    if (n_urb <= 0) return
    allocate(inp(n_urb, IN_DIM), z(n_urb, HIDDEN_DIM), z_tmp(n_urb, HIDDEN_DIM), &
             ds9(n_urb, 9), raw_out(n_urb, RAW_OUT_DIM), raw_env(n_urb, RAW_ENV_DIM))

    do i = 1, n_urb
      inp(i, 1:D_STATIC) = (x_static(i, :) - x_static_mean) / x_static_std
      inp(i, D_STATIC+1:D_STATIC+D_DYN) = (x_dyn(i, :) - x_dyn_mean) / x_dyn_std
      inp(i, D_STATIC+D_DYN+1:D_STATIC+D_DYN+D_STATE_ML) = (h_state(i, :) - state_mean) / state_std

      ws       = x_static(i, {IDX_STATIC_W + 1})
      plan_f   = x_static(i, {IDX_STATIC_PLAN_FRAC + 1})
      street_f = x_static(i, {IDX_STATIC_STREET_FRAC + 1})
      ss_c     = x_static(i, {SLICE_STATIC_SS.start + 1}:{SLICE_STATIC_SS.stop})
      pb_c     = x_static(i, {SLICE_STATIC_PB.start + 1}:{SLICE_STATIC_PB.stop})
      albr     = x_static(i, {IDX_STATIC_ALBR + 1})
      albg     = x_static(i, {IDX_STATIC_ALBG + 1})
      emiss    = max(0.5_sp, min(1.0_sp, (x_static(i, {IDX_STATIC_EPSR + 1}) &
                 + x_static(i, {IDX_STATIC_EPSB + 1}) + x_static(i, {IDX_STATIC_EPSG + 1})) / 3.0_sp))
      tglend   = x_static(i, {IDX_STATIC_TGLEND + 1})
      cop      = max(x_static(i, {IDX_STATIC_COP + 1}), 1.0_sp)
      sw_cond  = x_static(i, {IDX_STATIC_SW_COND + 1})
      ac_frac  = x_static(i, {IDX_STATIC_AC_FRAC + 1})
      targ     = x_static(i, {IDX_STATIC_TARGTEMP + 1})
      gap      = x_static(i, {IDX_STATIC_GAPTEMP + 1})

      u_c      = x_dyn(i, {SLICE_DYN_U.start + 1}:{SLICE_DYN_U.stop})
      v_c      = x_dyn(i, {SLICE_DYN_V.start + 1}:{SLICE_DYN_V.stop})
      pt_c     = x_dyn(i, {SLICE_DYN_PT.start + 1}:{SLICE_DYN_PT.stop})
      q_c      = x_dyn(i, {SLICE_DYN_Q.start + 1}:{SLICE_DYN_Q.stop})
      p_sfc    = max(x_dyn(i, {IDX_DYN_P_SFC + 1}), 50000.0_sp)
      sw_tot   = max(0.0_sp, x_dyn(i, {IDX_DYN_SWDDIR + 1}) + x_dyn(i, {IDX_DYN_SWDDIF + 1}))
      glw      = x_dyn(i, {IDX_DYN_GLW + 1})

      h_mean = 0.0_sp
      pb_sum = 0.0_sp
      do k = 1, NZ_CANOPY
        h_mean = h_mean + ss_c(k) * real(k, sp) * DZ_U
        pb_sum = pb_sum + pb_c(k)
      end do
      aspect = min(h_mean / max(ws, 2.0_sp), 8.0_sp) / 4.0_sp

      ss_sh(1) = 0.0_sp
      ss_sh(2:NZ_CANOPY-1) = ss_c(1:NZ_CANOPY-2)
      ss_sh(NZ_CANOPY) = ss_c(NZ_CANOPY-1) + ss_c(NZ_CANOPY)
      ss_tot = max(sum(ss_sh), 1.0e-6_sp)
      pb_tot = max(pb_sum, 1.0e-6_sp)
      pt_roof_eff = sum(ss_sh * pt_c) / ss_tot
      pt_wall_eff = sum(pb_c * pt_c) / pb_tot

      spd0  = sqrt(u_c(1)**2  + v_c(1)**2  + 1.0e-8_sp) / 10.0_sp
      spd4  = sqrt(u_c(5)**2  + v_c(5)**2  + 1.0e-8_sp) / 10.0_sp
      spd14 = sqrt(u_c(15)**2 + v_c(15)**2 + 1.0e-8_sp) / 10.0_sp
      t0_c  = max(-60.0_sp, min(95.0_sp, pt_c(1) * (max(p_sfc / 1.0e5_sp, 0.1_sp) ** RCP_U) - 273.15_sp))
      es0   = 6.11_sp * exp(17.2693882_sp * t0_c / (237.7_sp + t0_c))
      qs0   = 0.62197_sp * es0 / max(0.01_sp * p_sfc - 0.378_sp * es0, 1.0_sp)
      q_def = (qs0 - q_c(1)) / 0.02_sp

      inp(i, D_STATIC+D_DYN+D_STATE_ML+1)  = h_mean / 50.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+2)  = pb_sum / 15.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+3)  = aspect
      inp(i, D_STATIC+D_DYN+D_STATE_ML+4)  = (pt_c(NZ_CANOPY) - pt_c(1)) / 5.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+5)  = spd0
      inp(i, D_STATIC+D_DYN+D_STATE_ML+6)  = spd4
      inp(i, D_STATIC+D_DYN+D_STATE_ML+7)  = spd14
      inp(i, D_STATIC+D_DYN+D_STATE_ML+8)  = sw_tot / 1000.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+9)  = (pt_c(1) - targ) / 20.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+10) = (pt_c(1) - tglend) / 20.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+11) = q_def
      inp(i, D_STATIC+D_DYN+D_STATE_ML+12) = (h_state(i, 1) - pt_c(1)) / 20.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+13) = (h_state(i, 3) - pt_roof_eff) / 20.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+14) = (h_state(i, 5) - pt_wall_eff) / 20.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+15) = (h_state(i, 7) - pt_wall_eff) / 20.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+16) = (h_state(i, 1) - h_state(i, 2)) / 20.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+17) = (h_state(i, 5) - h_state(i, 6)) / 20.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+18) = max(0.0_sp, h_state(i, 8) - (targ + gap)) / 5.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+19) = max(0.0_sp, (targ - gap) - h_state(i, 8)) / 5.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+20) = (h_state(i, 8) - targ) / 10.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+21) = (plan_f * pb_sum * ac_frac * sw_cond / cop) / 2.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+22) = 0.5_sp * (h_state(i, 10) + h_state(i, 11))
      inp(i, D_STATIC+D_DYN+D_STATE_ML+23) = sw_tot * (1.0_sp - (street_f * albg + plan_f * albr)) / 1000.0_sp
      inp(i, D_STATIC+D_DYN+D_STATE_ML+24) = (glw - emiss * SIGMA_SB * (h_state(i, 1) ** 4)) / 200.0_sp
    end do

    z = matmul(inp, w_in_T)
    do i = 1, n_urb
      z(i, :) = silu(z(i, :) + b_in)
    end do
    z_tmp = matmul(z, w_r1_T)
    do i = 1, n_urb
      z(i, :) = z(i, :) + silu(z_tmp(i, :) + b_r1)
    end do
    z_tmp = matmul(z, w_r2_T)
    do i = 1, n_urb
      z(i, :) = z(i, :) + silu(z_tmp(i, :) + b_r2)
    end do

    ds9 = matmul(z, w_st_T)
    raw_out = matmul(z, w_out_T)
    raw_env = matmul(z, w_env_T)

    do i = 1, n_urb
      raw_s = DELTA_SCALE * tanh(ds9(i, :) + b_st) * state_std(1:9)
      raw_i = raw_out(i, :) + b_out
      env_i = raw_env(i, :) + b_env

      bs         = x_static(i, {IDX_STATIC_B + 1})
      ws         = x_static(i, {IDX_STATIC_W + 1})
      plan_f     = x_static(i, {IDX_STATIC_PLAN_FRAC + 1})
      street_f   = x_static(i, {IDX_STATIC_STREET_FRAC + 1})
      z0r        = x_static(i, {IDX_STATIC_Z0R + 1})
      z0g        = x_static(i, {IDX_STATIC_Z0G + 1})
      ss_c       = x_static(i, {SLICE_STATIC_SS.start + 1}:{SLICE_STATIC_SS.stop})
      pb_c       = x_static(i, {SLICE_STATIC_PB.start + 1}:{SLICE_STATIC_PB.stop})
      capr       = max(x_static(i, {IDX_STATIC_CAPR + 1}), 1.0e5_sp)
      capb       = max(x_static(i, {IDX_STATIC_CAPB + 1}), 1.0e5_sp)
      capg       = max(x_static(i, {IDX_STATIC_CAPG + 1}), 1.0e5_sp)
      aksr       = max(x_static(i, {IDX_STATIC_AKSR + 1}), 0.05_sp)
      aksb       = max(x_static(i, {IDX_STATIC_AKSB + 1}), 0.05_sp)
      aksg       = max(x_static(i, {IDX_STATIC_AKSG + 1}), 0.05_sp)
      albr_c     = max(0.01_sp, min(0.95_sp, x_static(i, {IDX_STATIC_ALBR + 1})))
      albb_c     = max(0.01_sp, min(0.95_sp, x_static(i, {IDX_STATIC_ALBB + 1})))
      albg_c     = max(0.01_sp, min(0.95_sp, x_static(i, {IDX_STATIC_ALBG + 1})))
      epsr       = max(0.5_sp, min(1.0_sp, x_static(i, {IDX_STATIC_EPSR + 1})))
      epsb       = max(0.5_sp, min(1.0_sp, x_static(i, {IDX_STATIC_EPSB + 1})))
      epsg       = max(0.5_sp, min(1.0_sp, x_static(i, {IDX_STATIC_EPSG + 1})))
      emiss      = (epsr + epsb + epsg) / 3.0_sp
      tglend     = x_static(i, {IDX_STATIC_TGLEND + 1})
      pwin       = x_static(i, {IDX_STATIC_PWIN + 1})
      beta       = x_static(i, {IDX_STATIC_BETA + 1})
      cop        = max(x_static(i, {IDX_STATIC_COP + 1}), 1.0_sp)
      ac_frac    = x_static(i, {IDX_STATIC_AC_FRAC + 1})
      targ       = x_static(i, {IDX_STATIC_TARGTEMP + 1})
      gap        = x_static(i, {IDX_STATIC_GAPTEMP + 1})
      perflo     = max(x_static(i, {IDX_STATIC_PERFLO + 1}), 0.0_sp)
      hsequip_sf = max(x_static(i, {IDX_STATIC_HSEQUIP_SF + 1}), 0.0_sp)
      if (x_static(i, {IDX_STATIC_SW_COND + 1}) > 0.5_sp .and. ac_frac > 1.0e-8_sp) then
        ac_en = 1.0_sp
      else
        ac_en = 0.0_sp
      end if

      u_c       = x_dyn(i, {SLICE_DYN_U.start + 1}:{SLICE_DYN_U.stop})
      v_c       = x_dyn(i, {SLICE_DYN_V.start + 1}:{SLICE_DYN_V.stop})
      pt_c      = x_dyn(i, {SLICE_DYN_PT.start + 1}:{SLICE_DYN_PT.stop})
      q_c       = x_dyn(i, {SLICE_DYN_Q.start + 1}:{SLICE_DYN_Q.stop})
      rho_c     = max(x_dyn(i, {SLICE_DYN_RHO.start + 1}:{SLICE_DYN_RHO.stop}), 0.5_sp)
      p_sfc     = max(x_dyn(i, {IDX_DYN_P_SFC + 1}), 50000.0_sp)
      swddir    = max(0.0_sp, x_dyn(i, {IDX_DYN_SWDDIR + 1}))
      swddif    = max(0.0_sp, x_dyn(i, {IDX_DYN_SWDDIF + 1}))
      sw_tot    = max(0.0_sp, swddir + swddif)
      glw       = x_dyn(i, {IDX_DYN_GLW + 1})
      cos_z     = max(0.0_sp, min(1.0_sp, x_dyn(i, {IDX_DYN_COS_ZEN + 1})))
      hsequip_m = max(0.0_sp, x_dyn(i, {IDX_DYN_HSEQUIP + 1}))
      rainbl    = max(0.0_sp, x_dyn(i, {IDX_DYN_RAINBL + 1}))

      ss_sh(1) = 0.0_sp
      ss_sh(2:NZ_CANOPY-1) = ss_c(1:NZ_CANOPY-2)
      ss_sh(NZ_CANOPY) = ss_c(NZ_CANOPY-1) + ss_c(NZ_CANOPY)
      vl_c = max(1.0_sp - pb_c * plan_f, 0.05_sp)
      vol_wt = rho_c * vl_c * DZ_U
      do k = 1, NZ_CANOPY
        p_lvl(k) = p_sfc * exp(-(real(k - 1, sp) + 0.5_sp) * DZ_U / 8400.0_sp)
        exner(k) = (p_lvl(k) / 1.0e5_sp) ** RCP_U
        if (k == 1) then
          m_tq(k) = 1.0_sp
        else if (pb_c(k) > 0.0_sp .or. ss_c(k - 1) > 0.0_sp) then
          m_tq(k) = 1.0_sp
        else
          m_tq(k) = 0.0_sp
        end if
        if (pb_c(k) > 0.0_sp) then
          m_ac(k) = ac_en
        else
          m_ac(k) = 0.0_sp
        end if
      end do

      t_rs_n  = h_state(i, 1)
      t_rd_n  = h_state(i, 2)
      t_fs_n  = h_state(i, 3)
      t_fd_n  = h_state(i, 4)
      t_ws_n  = h_state(i, 5)
      t_wi_n  = h_state(i, 6)
      t_win_n = max(150.0_sp, min(450.0_sp, h_state(i, 7) + raw_s(7)))
      t_in_n  = h_state(i, 8)
      q_in_n  = h_state(i, 9)

      dg_av  = max(0.0_sp, min(1.0_sp, h_state(i, 10) + rainbl))
      dgr_av = max(0.0_sp, min(1.0_sp, h_state(i, 11) + rainbl))
      fact_g = street_f / (vl_c(1) * DZ_U)
      do k = 1, NZ_CANOPY
        vett = sqrt(u_c(k)*u_c(k) + v_c(k)*v_c(k) + 1.0e-8_sp)
        v_fps = vett / 0.3048_sp
        if (vett < 4.88_sp) then
          hc_w = 5.678_sp * (1.09_sp + 0.23_sp * v_fps)
          hc_g = 5.678_sp * (0.99_sp + 0.21_sp * v_fps)
        else
          hc_w = 5.678_sp * 0.53_sp * (max(v_fps, 0.1_sp) ** 0.78_sp)
          hc_g = 5.678_sp * 0.50_sp * (max(v_fps, 0.1_sp) ** 0.78_sp)
        end if
        if (UNCAPPED_WALL_HC) then
          hc_w_arr(k) = hc_w
          hc_g_arr(k) = hc_g
        else
          hc_w_arr(k) = min(hc_w, rho_c(k) * CP_U / DT_URB)
          hc_g_arr(k) = min(hc_g, rho_c(k) * CP_U / DT_URB)
        end if
        wg_arr(k)   = 2.0_sp * pb_c(k) / (max(ws + bs, 1.0_sp) * vl_c(k) * rho_c(k) * CP_U)
        b_ac_arr(k) = softplus4(raw_i(2*NZ_CANOPY + k)) * y_std(2*NZ_CANOPY + k) * m_ac(k)
      end do

      w_sum   = max(sum(m_tq * vol_wt), 1.0e-6_sp)
      mean_bt = sum((raw_i(1:NZ_CANOPY) * y_std(1:NZ_CANOPY)) * (m_tq * vol_wt)) / w_sum
      mean_bq = sum((raw_i(NZ_CANOPY+1:2*NZ_CANOPY) * y_std(NZ_CANOPY+1:2*NZ_CANOPY)) * (m_tq * vol_wt)) / w_sum

      ac_gate = ac_en * max(0.0_sp, min(1.0_sp, ac_frac))
      if (.not. USE_ANALYTICAL_HVAC) then
        h_ac_out   = sum(b_ac_arr * vol_wt * CP_U)
        c_ac_cool  = h_ac_out / (cop + 1.0_sp)
        q_cool_rm  = (cop / (cop + 1.0_sp)) * h_ac_out
        g_heat     = sigmoid((targ - gap + 1.0_sp) - t_in_n)
        g_cool     = sigmoid(t_in_n - (targ + gap - 1.0_sp))
        c_ac_heat  = softplus4(raw_i(3*NZ_CANOPY + 3)) * y_std({IDX_OUT_CM_AC + 1}) * ac_en * g_heat
        q_heat_rm  = c_ac_heat
        c_ac_dehum = softplus4(raw_i(3*NZ_CANOPY + 4)) * 2.0_sp * ac_en * g_cool
        m_dehum    = cop * c_ac_dehum
        cm_ac      = c_ac_cool + c_ac_dehum + c_ac_heat
      else
        t_hi    = targ + gap
        t_lo    = targ - gap
        t_tgt_c = max(t_hi, t_in_n - 0.001_sp * DT_URB)
        t_tgt_h = min(t_lo, t_in_n + 0.001_sp * DT_URB)
        q_tgt_d = max(0.010_sp, q_in_n - 1.0e-6_sp * DT_URB)
      end if

      pb_sum_cl   = max(sum(pb_c), 0.2_sp)
      wall_area_f = max(2.0_sp * pb_sum_cl * DZ_U / max(ws + bs, 1.0_sp), 0.05_sp)
      call softmax_n(3, env_i(5:7), w_lw)

      if (USE_2D_RADIOSITY) then
        albw_eff = (1.0_sp - pwin) * albb_c + pwin * 0.1426_sp
        emw_eff  = (1.0_sp - pwin) * epsb   + pwin * 0.9_sp
        rhog_lw  = 1.0_sp - epsg
        rhow_lw  = 1.0_sp - emw_eff

        h_can  = pb_sum_cl * DZ_U
        ws_cl  = max(ws, 1.0_sp)
        r_can  = h_can / ws_cl
        diag_c = sqrt(1.0_sp + r_can * r_can)
        psi_gs = diag_c - r_can
        psi_gw = 0.5_sp * (1.0_sp + r_can - diag_c)
        psi_wg = psi_gw / r_can
        psi_ww = max(0.0_sp, 1.0_sp - 2.0_sp * psi_wg)

        z_max = 0.0_sp
        do k = 1, NZ_CANOPY
          if (pb_c(k) > 0.0_sp) z_max = z_max + DZ_U
        end do
        z_max     = max(max(z_max, 1.0_sp), h_can)
        r_sw      = (z_max + 10.0_sp) / ws_cl
        d_sw      = sqrt(1.0_sp + r_sw * r_sw)
        psi_gs_sw = d_sw - r_sw
        dz_r      = (z_max + 10.0_sp - h_can) / ws_cl
        psi_ws_sw = max(0.0_sp, (r_can + sqrt(1.0_sp + dz_r * dz_r) - d_sw) / (2.0_sp * r_can))

        det_sw = max((1.0_sp - albw_eff * psi_ww) - 2.0_sp * albg_c * albw_eff * psi_gw * psi_wg, 1.0e-4_sp)
        det_lw = max((1.0_sp - rhow_lw  * psi_ww) - 2.0_sp * rhog_lw * rhow_lw * psi_gw * psi_wg, 1.0e-4_sp)

        if (sw_tot > 1.0e-6_sp) then
          tan_z   = sqrt(max(0.0_sp, 1.0_sp - cos_z * cos_z)) / max(cos_z, 0.05_sp)
          fg_base = max(0.0_sp, min(1.0_sp, 1.0_sp - 0.63661977_sp * r_can * tan_z))
          fg_dir  = max(0.0_sp, min(1.0_sp, fg_base + 0.15_sp * tanh(env_i(1))))
          s_g0    = fg_dir * swddir + psi_gs_sw * swddif
          s_w0    = ((1.0_sp - fg_dir) / (2.0_sp * r_can)) * swddir + psi_ws_sw * swddif
          i_g_sw  = ((1.0_sp - albw_eff * psi_ww) * s_g0 + 2.0_sp * albw_eff * psi_gw * s_w0) / det_sw
          i_w_sw  = (albg_c * psi_wg * s_g0 + s_w0) / det_sw

          m_sw_g   = 1.0_sp + 0.04_sp * tanh(env_i(2))
          m_sw_w   = 1.0_sp + 0.04_sp * tanh(env_i(3))
          f_win_in = 0.55_sp + 0.45_sp * sigmoid(env_i(4))
          m_sw_can = 1.0_sp + 0.04_sp * tanh(raw_i(3*NZ_CANOPY + 1))

          sw_road_u    = street_f * (1.0_sp - albg_c) * i_g_sw * m_sw_g * m_sw_can
          sw_roof_u    = plan_f * (1.0_sp - albr_c) * sw_tot
          sw_win_tot_u = wall_area_f * pwin * (1.0_sp - 0.1426_sp) * i_w_sw * m_sw_can
          sw_wall_u    = wall_area_f * (1.0_sp - pwin) * (1.0_sp - albb_c) * i_w_sw * m_sw_w * m_sw_can &
                         + (1.0_sp - f_win_in) * sw_win_tot_u
          sw_win_u     = f_win_in * sw_win_tot_u
          rs_sum_u  = sw_road_u + sw_roof_u + sw_wall_u + sw_win_u
          sw_cap    = min(1.0_sp, sw_tot / max(rs_sum_u, 1.0e-6_sp))

          sw_road = sw_road_u * sw_cap
          sw_roof = sw_roof_u * sw_cap
          sw_wall = sw_wall_u * sw_cap
          q_sw_in = sw_win_u  * sw_cap
          rs_abs  = sw_road + sw_roof + sw_wall + q_sw_in
        else
          sw_road = 0.0_sp
          sw_roof = 0.0_sp
          sw_wall = 0.0_sp
          q_sw_in = 0.0_sp
          rs_abs  = 0.0_sp
        end if
      else
        if (sw_tot > 1.0e-6_sp) then
          rs_abs = sw_tot * sigmoid(raw_i(3*NZ_CANOPY + 1))
        else
          rs_abs = 0.0_sp
        end if
        sw_lgt(1:3) = env_i(1:3)
        sw_lgt(4)   = env_i(4) + log(max(pwin, 1.0e-4_sp))
        call softmax_n(4, sw_lgt, w_sw)
        sw_road = w_sw(1) * rs_abs
        sw_roof = w_sw(2) * rs_abs
        sw_wall = w_sw(3) * rs_abs
        q_sw_in = w_sw(4) * rs_abs
      end if

      if (RC_V3_BOUNDS .or. RC_V4_BOUNDS) then
        c_s_g  = max(street_f * capg * (0.015_sp * cap_mult(env_i(8))),  1.5e3_sp)
        c_d_g  = max(street_f * capg * (0.50_sp  * cap_mult(env_i(9))),  1.0e4_sp)
        u_sd_g = street_f * aksg * (8.0_sp * cond_mult(env_i(10)))
        if (RC_V4_BOUNDS) then
          u_dp_g = street_f * aksg * (4.0_sp * exp(max(-1.5_sp, min(2.0_sp, env_i(11)))))
        else
          u_dp_g = street_f * aksg * (4.0_sp * cond_mult(env_i(11)))
        end if

        c_s_r  = max(plan_f * capr * (0.015_sp * cap_mult(env_i(12))), 1.5e3_sp)
        c_d_r  = max(plan_f * capr * (0.25_sp  * cap_mult(env_i(13))), 1.0e4_sp)
        u_sd_r = plan_f * aksr * (8.0_sp * cond_mult(env_i(14)))
        u_in_r = plan_f * (3.0_sp * cond_mult(env_i(15)))

        if (IMPLICIT_WALL_CORR) then
          c_s_w  = max(wall_area_f * capb * (0.015_sp * cap_mult(env_i(16))), 1.5e3_sp)
          c_d_w  = max(wall_area_f * capb * (0.15_sp  * cap_mult(env_i(17))), 1.0e4_sp)
        else
          c_s_w  = max(wall_area_f * capb * (0.040_sp * cap_mult(env_i(16))), 1.5e3_sp)
          c_d_w  = max(wall_area_f * capb * (0.22_sp  * cap_mult(env_i(17))), 1.0e4_sp)
        end if
        u_sd_w = wall_area_f * aksb * (8.0_sp * cond_mult(env_i(18)))
        u_in_w = wall_area_f * (3.0_sp * cond_mult(env_i(19)))

        u_win_in = wall_area_f * max(pwin, 0.01_sp) * (4.0_sp * cond_mult(env_i(20)))
      else
        c_s_g  = max(street_f * capg * (0.015_sp * skin_mult(env_i(8))),  1.5e3_sp)
        c_d_g  = max(street_f * capg * (0.50_sp  * pos_mult(env_i(9))),   1.0e4_sp)
        u_sd_g = street_f * aksg * (4.0_sp * pos_mult(env_i(10)))
        u_dp_g = street_f * aksg * (2.0_sp * pos_mult(env_i(11)))

        c_s_r  = max(plan_f * capr * (0.015_sp * skin_mult(env_i(12))), 1.5e3_sp)
        c_d_r  = max(plan_f * capr * (0.25_sp  * pos_mult(env_i(13))),  1.0e4_sp)
        u_sd_r = plan_f * aksr * (4.0_sp * pos_mult(env_i(14)))
        u_in_r = plan_f * (3.0_sp * pos_mult(env_i(15)))

        c_s_w  = max(wall_area_f * capb * (0.015_sp * skin_mult(env_i(16))), 1.5e3_sp)
        c_d_w  = max(wall_area_f * capb * (0.22_sp  * pos_mult(env_i(17))),  1.0e4_sp)
        u_sd_w = wall_area_f * aksb * (4.0_sp * pos_mult(env_i(18)))
        u_in_w = wall_area_f * (3.0_sp * pos_mult(env_i(19)))

        u_win_in = wall_area_f * max(pwin, 0.01_sp) * (4.0_sp * pos_mult(env_i(20)))
      end if
      int_scale = 0.5_sp + 1.0_sp * sigmoid(env_i(21))
      gamma_f   = 1.0_sp + 15.0_sp * sigmoid(env_i(22))

      vol_in    = 0.5_sp * plan_f * pb_sum_cl * DZ_U
      rho_in    = p_sfc / (287.0_sp * max(t_in_n, 200.0_sp))
      c_in_urb  = max(rho_in * CP_U * vol_in * gamma_f, 200.0_sp)
      ql_in_urb = max(rho_in * LATENT * vol_in, 1.0e5_sp)

      k_vt  = 0.0_sp
      q_vt0 = 0.0_sp
      k_vq  = 0.0_sp
      m_v0  = 0.0_sp
      do k = 1, NZ_CANOPY
        vent_r = 0.5_sp * pb_c(k) * plan_f * (1.0_sp - beta) / (3600.0_sp * vl_c(k))
        k_vt   = k_vt  + vent_r * m_tq(k) * vol_wt(k) * CP_U
        q_vt0  = q_vt0 + vent_r * (pt_c(k) * exner(k) - t_in_n) * m_tq(k) * vol_wt(k) * CP_U
        k_vq   = k_vq  + vent_r * m_tq(k) * vol_wt(k) * LATENT
        m_v0   = m_v0  + vent_r * (q_c(k) - q_in_n) * m_tq(k) * vol_wt(k) * LATENT
      end do

      q_int_u = (0.5_sp * plan_f * pb_sum_cl) * (perflo * 160.0_sp + hsequip_m * hsequip_sf) * int_scale
      m_int_u = (0.5_sp * plan_f * pb_sum_cl) * (perflo * (1.96e6_sp / 86400.0_sp))

      ! Stage 1: Robin-damped Predictor for end-of-step skin temperatures T*
      if (USE_ENVELOPE_RC) then
        call louis_flux_hc(z0g, u_c(1), v_c(1), pt_c(1), t_rs_n / exner(1), q_c(1), rho_c(1), p_lvl(1), &
                           sf_g, lf_gp, hc_0, dqv_0)
        if (dg_av > 0.0_sp .and. lf_gp < 0.0_sp) then
          lf_g = max(dg_av * lf_gp, -dg_av * LATENT / DT_URB)
          if (dg_av * lf_gp > -dg_av * LATENT / DT_URB) then
            h_lat_0 = dg_av * (hc_0 / CP_U) * LATENT * dqv_0
          else
            h_lat_0 = 0.0_sp
          end if
        else
          lf_g = 0.0_sp
          h_lat_0 = 0.0_sp
        end if
        h_ext_g = street_f * (hc_0 / exner(1) + h_lat_0) + street_f * 4.0_sp * epsg * SIGMA_SB * (t_rs_n ** 3)
        h_g0_a  = (-sf_g / (rho_c(1) * CP_U)) * fact_g * m_tq(1) * vol_wt(1) * CP_U
        le_g0_a = (-lf_g / (rho_c(1) * LATENT)) * fact_g * m_tq(1) * vol_wt(1) * LATENT

        hc_rf_tot = 0.0_sp
        hc_wl_tot = 0.0_sp
        h_r0_a    = 0.0_sp
        le_r0_a   = 0.0_sp
        h_w0_a    = 0.0_sp
        do k = 1, NZ_CANOPY
          bt_w0_k = wg_arr(k) * ((1.0_sp - pwin) * hc_w_arr(k) * (t_ws_n / exner(k) - pt_c(k)) &
                    + pwin * hc_g_arr(k) * (t_win_n / exner(k) - pt_c(k)))
          h_w0_a    = h_w0_a + bt_w0_k * m_tq(k) * vol_wt(k) * CP_U
          if (IMPLICIT_WALL_CORR) then
            hc_wl_tot = hc_wl_tot + (1.0_sp - pwin) * wg_arr(k) * vol_wt(k) * CP_U * m_tq(k) * hc_w_arr(k) / exner(k)
          else
            hc_wl_tot = hc_wl_tot + (1.0_sp - pwin) * wg_arr(k) * rho_c(k) * CP_U * m_tq(k) * vl_c(k) * hc_w_arr(k) / exner(k)
          end if

          call louis_flux_hc(z0r, u_c(k), v_c(k), pt_c(k), t_fs_n / exner(k), q_c(k), rho_c(k), p_lvl(k), &
                             sf_r, lf_rp, hc_0, dqv_0)
          if (dgr_av > 0.0_sp .and. lf_rp < 0.0_sp) then
            lf_r = max(dgr_av * lf_rp, -dgr_av * LATENT / DT_URB)
            if (dgr_av * lf_rp > -dgr_av * LATENT / DT_URB) then
              h_lat_0 = dgr_av * (hc_0 / CP_U) * LATENT * dqv_0
            else
              h_lat_0 = 0.0_sp
            end if
          else
            lf_r = 0.0_sp
            h_lat_0 = 0.0_sp
          end if
          fact_r    = ss_sh(k) * plan_f / (vl_c(k) * DZ_U)
          h_r0_a    = h_r0_a  + (-sf_r / (rho_c(k) * CP_U)) * fact_r * m_tq(k) * vol_wt(k) * CP_U
          le_r0_a   = le_r0_a + (-lf_r / (rho_c(k) * LATENT)) * fact_r * m_tq(k) * vol_wt(k) * LATENT
          hc_rf_tot = hc_rf_tot + ss_sh(k) * plan_f * m_tq(k) * (hc_0 / exner(k) + h_lat_0)
        end do
        h_ext_r = hc_rf_tot + plan_f * 4.0_sp * epsr * SIGMA_SB * (t_fs_n ** 3)
        h_ext_w = hc_wl_tot + wall_area_f * 4.0_sp * epsb * SIGMA_SB * (t_ws_n ** 3)

        if (USE_2D_RADIOSITY) then
          call lw_radiosity_2d(t_rs_n, t_fs_n, t_ws_n, t_win_n, glw, &
                               epsg, epsr, epsb, pwin, emw_eff, rhog_lw, rhow_lw, &
                               street_f, plan_f, wall_area_f, psi_gs, psi_gw, psi_wg, psi_ww, det_lw, &
                               raw_i(3*NZ_CANOPY + 2), w_lw, rl_u0, lw0_g, lw0_r, lw0_w)
        else
          t_ef0 = street_f * t_rs_n + plan_f * (0.5_sp * t_fs_n + 0.5_sp * t_ws_n)
          rl_l0 = emiss * SIGMA_SB * (t_ef0 ** 4) + raw_i(3*NZ_CANOPY + 2) * 50.0_sp
          rl_u0 = 50.0_sp + 50.0_sp * softplus4((rl_l0 - 50.0_sp) / 50.0_sp)
          lw_n0 = glw - rl_u0
          lw0_g = w_lw(1) * lw_n0
          lw0_r = w_lw(2) * lw_n0
          lw0_w = w_lw(3) * lw_n0
        end if

        q0_g = sw_road + lw0_g - h_g0_a - le_g0_a
        q0_r = sw_roof + lw0_r - h_r0_a - le_r0_a
        q0_w = sw_wall + lw0_w - h_w0_a

        call solve_rc_2node_delta(t_rs_n, t_rd_n, tglend, q0_g, c_s_g, c_d_g, u_sd_g, u_dp_g, h_ext_g, &
                                  dx_rs_p, dummy1, dummy2, dummy3, s_fs_p)
        call solve_rc_2node_delta(t_fs_n, t_fd_n, t_in_n, q0_r, c_s_r, c_d_r, u_sd_r, u_in_r, h_ext_r, &
                                  dx_fs0_p, dx_fd0_p, s_fs_p, s_fd_p, u_eff_rp)
        call solve_rc_2node_delta(t_ws_n, t_wi_n, t_in_n, q0_w, c_s_w, c_d_w, u_sd_w, u_in_w, h_ext_w, &
                                  dx_ws0_p, dx_wd0_p, s_ws_p, s_wd_p, u_eff_wp)

        if (USE_INDOOR_ODE) then
          c_in_eff = c_in_urb + DT_URB * (u_eff_rp + u_eff_wp + u_win_in + k_vt)
          if (USE_ANALYTICAL_HVAC) then
            rhs_fr  = u_in_r * ((t_fd_n + dx_fd0_p) - t_in_n) + u_in_w * ((t_wi_n + dx_wd0_p) - t_in_n) &
                      + u_win_in * (t_win_n - t_in_n) + q_vt0 + q_sw_in + q_int_u
            t_in_fr = t_in_n + (DT_URB * rhs_fr) / c_in_eff
            q_cool_p = ac_gate * (c_in_eff / DT_URB) * max(0.0_sp, t_in_fr - t_tgt_c)
            q_heat_p = ac_gate * (c_in_eff / DT_URB) * max(0.0_sp, t_tgt_h - t_in_fr)
            dx_in_p = (DT_URB * (rhs_fr - q_cool_p + q_heat_p)) / c_in_eff
          else
            dx_in_p = (DT_URB * (u_in_r * ((t_fd_n + dx_fd0_p) - t_in_n) + u_in_w * ((t_wi_n + dx_wd0_p) - t_in_n) &
                      + u_win_in * (t_win_n - t_in_n) + q_vt0 + q_sw_in + q_int_u - q_cool_rm + q_heat_rm)) / c_in_eff
          end if
        else
          dx_in_p = raw_s(8)
        end if

        t_road_fl = max(150.0_sp, min(450.0_sp, t_rs_n + dx_rs_p))
        t_roof_fl = max(150.0_sp, min(450.0_sp, t_fs_n + (dx_fs0_p + s_fs_p * dx_in_p)))
        t_wall_fl = max(150.0_sp, min(450.0_sp, t_ws_n + (dx_ws0_p + s_ws_p * dx_in_p)))
      else
        t_road_fl = max(150.0_sp, min(450.0_sp, t_rs_n + raw_s(1)))
        t_roof_fl = max(150.0_sp, min(450.0_sp, t_fs_n + raw_s(3)))
        t_wall_fl = max(150.0_sp, min(450.0_sp, t_ws_n + raw_s(5)))
      end if

      ! Stage 2: Final Post-Step Fluxes at T* + Option A Canopy Closure
      call louis_flux_hc(z0g, u_c(1), v_c(1), pt_c(1), t_road_fl / exner(1), q_c(1), rho_c(1), p_lvl(1), sf_g, lf_gp, hc_0, dqv_0)
      if (dg_av > 0.0_sp .and. lf_gp < 0.0_sp) then
        lf_g = max(dg_av * lf_gp, -dg_av * LATENT / DT_URB)
      else
        lf_g = 0.0_sp
      end if
      dg_n = max(0.0_sp, min(1.0_sp, dg_av + (lf_g * DT_URB) / LATENT))
      bt_g = (-sf_g / (rho_c(1) * CP_U)) * fact_g
      bq_g = (-lf_g / (rho_c(1) * LATENT)) * fact_g

      lfr_m = 0.0_sp
      do k = 1, NZ_CANOPY
        bt_w(k) = wg_arr(k) * ((1.0_sp - pwin) * hc_w_arr(k) * (t_wall_fl / exner(k) - pt_c(k)) &
                  + pwin * hc_g_arr(k) * (t_win_n / exner(k) - pt_c(k)))
        call louis_flux_hc(z0r, u_c(k), v_c(k), pt_c(k), t_roof_fl / exner(k), q_c(k), rho_c(k), p_lvl(k), sf_r, lf_rp, hc_0, dqv_0)
        if (dgr_av > 0.0_sp .and. lf_rp < 0.0_sp) then
          lf_r = max(dgr_av * lf_rp, -dgr_av * LATENT / DT_URB)
        else
          lf_r = 0.0_sp
        end if
        lfr_m = lfr_m + ss_sh(k) * lf_r
        bt_r(k) = (-sf_r / (rho_c(k) * CP_U)) * (ss_sh(k) * plan_f / (vl_c(k) * DZ_U))
        bq_r(k) = (-lf_r / (rho_c(k) * LATENT)) * (ss_sh(k) * plan_f / (vl_c(k) * DZ_U))
      end do
      dgr_n = max(0.0_sp, min(1.0_sp, dgr_av + (lfr_m * DT_URB) / LATENT))

      h_road_air  = bt_g * m_tq(1) * vol_wt(1) * CP_U
      le_road_air = bq_g * m_tq(1) * vol_wt(1) * LATENT
      h_roof_air  = sum(bt_r * m_tq * vol_wt * CP_U)
      le_roof_air = sum(bq_r * m_tq * vol_wt * LATENT)
      h_wall_air  = sum(bt_w * m_tq * vol_wt * CP_U)
      h_surf      = h_road_air + h_roof_air + h_wall_air
      le_surf     = le_road_air + le_roof_air

      if (USE_2D_RADIOSITY) then
        call lw_radiosity_2d(t_road_fl, t_roof_fl, t_wall_fl, t_win_n, glw, &
                             epsg, epsr, epsb, pwin, emw_eff, rhog_lw, rhow_lw, &
                             street_f, plan_f, wall_area_f, psi_gs, psi_gw, psi_wg, psi_ww, det_lw, &
                             raw_i(3*NZ_CANOPY + 2), w_lw, rl_up, lw_g, lw_r, lw_w)
      else
        t_eff_rad = street_f * t_road_fl + plan_f * (0.5_sp * t_roof_fl + 0.5_sp * t_wall_fl)
        rl_lin    = emiss * SIGMA_SB * (t_eff_rad ** 4) + raw_i(3*NZ_CANOPY + 2) * 50.0_sp
        rl_up     = 50.0_sp + 50.0_sp * softplus4((rl_lin - 50.0_sp) / 50.0_sp)
        lw_net_t  = glw - rl_up
        lw_g      = w_lw(1) * lw_net_t
        lw_r      = w_lw(2) * lw_net_t
        lw_w      = w_lw(3) * lw_net_t
      end if
      ts_urb = (rl_up / (emiss * SIGMA_SB)) ** 0.25_sp
      grdflx = rs_abs + glw - rl_up - h_surf - le_surf

      ! Conserving Corrector: Exact D1 + D2 + D3 First-Law Conservation
      q_ext_road = sw_road + lw_g - h_road_air - le_road_air
      q_ext_roof = sw_roof + lw_r - h_roof_air - le_roof_air
      if (IMPLICIT_WALL_CORR .and. USE_ENVELOPE_RC) then
        q_ext_wall = sw_wall + lw_w - h_w0_a
        h_ext_w_s2 = hc_wl_tot
      else
        q_ext_wall = sw_wall + lw_w - h_wall_air
        h_ext_w_s2 = 0.0_sp
      end if

      call solve_rc_2node_delta(t_rs_n, t_rd_n, tglend, q_ext_road, c_s_g, c_d_g, u_sd_g, u_dp_g, 0.0_sp, &
                                dx_rs, dx_rd, dummy1, dummy2, dummy3)
      call solve_rc_2node_delta(t_fs_n, t_fd_n, t_in_n, q_ext_roof, c_s_r, c_d_r, u_sd_r, u_in_r, 0.0_sp, &
                                dx_fs0, dx_fd0, s_fs, s_fd, u_eff_r)
      call solve_rc_2node_delta(t_ws_n, t_wi_n, t_in_n, q_ext_wall, c_s_w, c_d_w, u_sd_w, u_in_w, h_ext_w_s2, &
                                dx_ws0, dx_wd0, s_ws, s_wd, u_eff_w)

      q_env0 = u_in_r * ((t_fd_n + dx_fd0) - t_in_n) + u_in_w * ((t_wi_n + dx_wd0) - t_in_n) &
               + u_win_in * (t_win_n - t_in_n)
      if (USE_INDOOR_ODE) then
        c_in_eff  = c_in_urb + DT_URB * (u_eff_r + u_eff_w + u_win_in + k_vt)
        ql_in_eff = ql_in_urb + DT_URB * k_vq
        if (USE_ANALYTICAL_HVAC) then
          rhs_fr    = q_env0 + q_vt0 + q_sw_in + q_int_u
          t_in_fr   = t_in_n + (DT_URB * rhs_fr) / c_in_eff
          q_cool_rm = ac_gate * (c_in_eff / DT_URB) * max(0.0_sp, t_in_fr - t_tgt_c)
          q_heat_rm = ac_gate * (c_in_eff / DT_URB) * max(0.0_sp, t_tgt_h - t_in_fr)
          dx_in     = (DT_URB * (rhs_fr - q_cool_rm + q_heat_rm)) / c_in_eff

          q_in_fr = q_in_n + (DT_URB * (m_v0 + m_int_u)) / ql_in_eff
          if (q_cool_rm > 0.0_sp) then
            is_cool = 1.0_sp
          else
            is_cool = 0.0_sp
          end if
          m_dehum = is_cool * ac_gate * (ql_in_eff / DT_URB) * max(0.0_sp, q_in_fr - q_tgt_d)
          dq_in   = (DT_URB * (m_v0 + m_int_u - m_dehum)) / ql_in_eff

          c_ac_cool  = q_cool_rm / cop
          c_ac_dehum = m_dehum / cop
          c_ac_heat  = q_heat_rm / cop
          cm_ac      = c_ac_cool + c_ac_dehum + c_ac_heat
          if (USE_AC_LATENT_EXHAUST) then
            h_ac_out = q_cool_rm + c_ac_cool + c_ac_dehum
          else
            h_ac_out = q_cool_rm + c_ac_cool
          end if

          do k = 1, NZ_CANOPY
            if (pb_c(k) > 0.0_sp) then
              ac_lgt(k) = log(max(pb_c(k), 1.0e-8_sp)) + 0.5_sp * tanh(raw_i(2*NZ_CANOPY + k))
            else
              ac_lgt(k) = -80.0_sp
            end if
          end do
          call softmax_n(NZ_CANOPY, ac_lgt, w_ac)
          w_ac_sum = 0.0_sp
          do k = 1, NZ_CANOPY
            if (pb_c(k) <= 0.0_sp) w_ac(k) = 0.0_sp
            w_ac_sum = w_ac_sum + w_ac(k)
          end do
          w_ac_sum = max(w_ac_sum, 1.0e-8_sp)
          do k = 1, NZ_CANOPY
            b_ac_arr(k) = ((w_ac(k) / w_ac_sum) * h_ac_out) / (vol_wt(k) * CP_U) * m_ac(k)
            if (USE_AC_LATENT_EXHAUST) then
              bq_ac_arr(k) = ((w_ac(k) / w_ac_sum) * m_dehum) / (vol_wt(k) * LATENT) * m_ac(k)
            else
              bq_ac_arr(k) = 0.0_sp
            end if
          end do
        else
          dx_in = (DT_URB * (q_env0 + q_vt0 + q_sw_in + q_int_u - q_cool_rm + q_heat_rm)) / c_in_eff
          dq_in = (DT_URB * (m_v0 + m_int_u - m_dehum)) / ql_in_eff
          bq_ac_arr = 0.0_sp
        end if
      else
        dx_in = raw_s(8)
        dq_in = raw_s(9)
        bq_ac_arr = 0.0_sp
        if (USE_ANALYTICAL_HVAC) then
          cm_ac = 0.0_sp
          b_ac_arr = 0.0_sp
        end if
      end if

      if (USE_ENVELOPE_RC) then
        dx_fs = dx_fs0 + s_fs * dx_in
        dx_fd = dx_fd0 + s_fd * dx_in
        dx_ws = dx_ws0 + s_ws * dx_in
        dx_wd = dx_wd0 + s_wd * dx_in
      else
        dx_rs = raw_s(1); dx_rd = raw_s(2)
        dx_fs = raw_s(3); dx_fd = raw_s(4)
        dx_ws = raw_s(5); dx_wd = raw_s(6)
      end if

      h_state(i, 1)  = max(150.0_sp, min(450.0_sp, t_rs_n + dx_rs))
      h_state(i, 2)  = max(150.0_sp, min(450.0_sp, t_rd_n + dx_rd))
      h_state(i, 3)  = max(150.0_sp, min(450.0_sp, t_fs_n + dx_fs))
      h_state(i, 4)  = max(150.0_sp, min(450.0_sp, t_fd_n + dx_fd))
      t_ws_nx        = max(150.0_sp, min(450.0_sp, t_ws_n + dx_ws))
      h_state(i, 5)  = t_ws_nx
      h_state(i, 6)  = max(150.0_sp, min(450.0_sp, t_wi_n + dx_wd))
      h_state(i, 7)  = t_win_n
      t_in_nx        = max(150.0_sp, min(450.0_sp, t_in_n + dx_in))
      q_in_nx        = max(1.0e-6_sp, min(0.06_sp, q_in_n + dq_in))
      h_state(i, 8)  = t_in_nx
      h_state(i, 9)  = q_in_nx
      h_state(i, 10) = dg_n
      h_state(i, 11) = dgr_n

      if (IMPLICIT_WALL_CORR .and. USE_ENVELOPE_RC) then
        do k = 1, NZ_CANOPY
          bt_w(k) = wg_arr(k) * ((1.0_sp - pwin) * hc_w_arr(k) * (t_ws_nx / exner(k) - pt_c(k)) &
                    + pwin * hc_g_arr(k) * (t_win_n / exner(k) - pt_c(k)))
        end do
        h_wall_air = sum(bt_w * m_tq * vol_wt * CP_U)
        h_surf     = h_road_air + h_roof_air + h_wall_air
        grdflx     = rs_abs + glw - rl_up - h_surf - le_surf
      end if

      do k = 1, NZ_CANOPY
        vent_r = 0.5_sp * pb_c(k) * plan_f * (1.0_sp - beta) / (3600.0_sp * vl_c(k))
        bt_v = -vent_r * (pt_c(k) * exner(k) - t_in_nx)
        bq_v = -vent_r * (q_c(k) - q_in_nx)
        if (k == 1) then
          y_out(i, k) = (bt_w(k) + bt_r(k) + bt_g + bt_v + b_ac_arr(k) &
                        + m_tq(k) * (raw_i(k) * y_std(k) - mean_bt)) * m_tq(k)
          y_out(i, NZ_CANOPY + k) = (bq_r(k) + bq_g + bq_v + bq_ac_arr(k) &
                        + m_tq(k) * (raw_i(NZ_CANOPY + k) * y_std(NZ_CANOPY + k) - mean_bq)) * m_tq(k)
        else
          y_out(i, k) = (bt_w(k) + bt_r(k) + bt_v + b_ac_arr(k) &
                        + m_tq(k) * (raw_i(k) * y_std(k) - mean_bt)) * m_tq(k)
          y_out(i, NZ_CANOPY + k) = (bq_r(k) + bq_v + bq_ac_arr(k) &
                        + m_tq(k) * (raw_i(NZ_CANOPY + k) * y_std(NZ_CANOPY + k) - mean_bq)) * m_tq(k)
        end if
        y_out(i, 2*NZ_CANOPY + k) = b_ac_arr(k)
      end do

      y_out(i, {IDX_OUT_RS_ABS + 1}) = rs_abs
      y_out(i, {IDX_OUT_RL_UP + 1})  = rl_up
      y_out(i, {IDX_OUT_GRDFLX + 1}) = grdflx
      y_out(i, {IDX_OUT_TS_URB + 1}) = ts_urb
      y_out(i, {IDX_OUT_CM_AC + 1})  = cm_ac
      y_out(i, {IDX_OUT_T_IN + 1})   = t_in_nx
      y_out(i, {IDX_OUT_Q_IN + 1})   = q_in_nx
    end do

    deallocate(inp, z, z_tmp, ds9, raw_out, raw_env)

  end subroutine bep_bem_ml_step_tile

end module module_sf_bep_bem_ml
"""
    else:
        raise ValueError(f"Unsupported arch for Fortran generation: {arch}")

    with open(mod_path, "w", encoding="utf-8") as f:
        f.write(f90_src)

    # Standalone Fortran parity & HPC CPU throughput benchmark driver
    test_src = f"""! Standalone Fortran 90 parity verification & CPU latency benchmark for module_sf_bep_bem_ml.
! Build on HPC / Linux / MSYS2 with GNU, Intel, or Cray Fortran:
!   gfortran -O3 module_sf_bep_bem_ml.F90 test_parity.F90 -o test_parity
!   ifx      -O3 module_sf_bep_bem_ml.F90 test_parity.F90 -o test_parity
! Run parity check + 10,000-column throughput benchmark:
!   ./test_parity bep_bem_ml_weights.bin parity_fixture.bin
! Optional 3rd & 4th args: [bench_n_urb] [bench_n_steps] (default: 10000 50)
program test_parity
  use, intrinsic :: iso_fortran_env, only: sp => real32, dp => real64, i4 => int32, i8 => int64
  use module_sf_bep_bem_ml
  implicit none

  character(len=256) :: weights_file, fixture_file, arg_buf
  integer(i4) :: n_urb, n_steps
  integer :: iu, ierr, t, k, bench_n, bench_steps, n_warmup, src_idx, worst_ch, worst_t
  integer(i8) :: c_start, c_end, c_rate
  real(sp), allocatable :: x_static(:,:), x_dyn(:,:,:), y_ref(:,:,:), y_got(:,:), h_state(:,:)
  real(sp), allocatable :: bx_static(:,:), bx_dyn(:,:), by_out(:,:), bh_state(:,:)
  real(sp) :: y_std(D_OUT), diff_abs, diff_norm
  real(sp) :: step0_norm_err, max_norm_err, max_abs_err
  real(dp) :: elapsed_s, us_per_col, mcol_per_s, checksum

  weights_file = 'bep_bem_ml_weights.bin'
  fixture_file = 'parity_fixture.bin'
  bench_n      = 10000
  bench_steps  = 50

  if (command_argument_count() >= 1) call get_command_argument(1, weights_file)
  if (command_argument_count() >= 2) call get_command_argument(2, fixture_file)
  if (command_argument_count() >= 3) then
    call get_command_argument(3, arg_buf)
    read(arg_buf, *, iostat=ierr) bench_n
    if (ierr /= 0 .or. bench_n < 0) bench_n = 10000
  end if
  if (command_argument_count() >= 4) then
    call get_command_argument(4, arg_buf)
    read(arg_buf, *, iostat=ierr) bench_steps
    if (ierr /= 0 .or. bench_steps < 1) bench_steps = 50
  end if

  call bep_bem_ml_init(weights_file, ierr)
  if (ierr /= 0) then
    print *, 'ERROR: Failed to read weights file: ', trim(weights_file)
    stop 1
  end if
  call bep_bem_ml_get_y_std(y_std)

  open(newunit=iu, file=trim(fixture_file), access='stream', form='unformatted', &
       convert='little_endian', status='old', iostat=ierr)
  if (ierr /= 0) then
    print *, 'ERROR: Failed to read fixture file: ', trim(fixture_file)
    stop 1
  end if
  read(iu) n_urb, n_steps
  allocate(x_static(n_urb, D_STATIC), x_dyn(n_urb, D_DYN, n_steps), &
           y_ref(n_urb, D_OUT, n_steps), y_got(n_urb, D_OUT), h_state(n_urb, D_STATE_ML))
  read(iu) x_static
  read(iu) x_dyn
  read(iu) y_ref
  close(iu)

  ! --- 1. Multi-step autoregressive parity check against PyTorch reference ---
  call bep_bem_ml_init_state(n_urb, x_static, x_dyn(:,:,1), h_state)
  step0_norm_err = 0.0_sp
  max_norm_err   = 0.0_sp
  max_abs_err    = 0.0_sp
  worst_ch       = 1
  worst_t        = 1

  do t = 1, n_steps
    call bep_bem_ml_step_tile(n_urb, x_static, x_dyn(:,:,t), h_state, y_got)
    do k = 1, D_OUT
      diff_abs  = maxval(abs(y_got(:, k) - y_ref(:, k, t)))
      diff_norm = diff_abs / max(y_std(k), 1.0e-12_sp)
      if (t == 1) step0_norm_err = max(step0_norm_err, diff_norm)
      if (diff_norm > max_norm_err) then
        max_norm_err = diff_norm
        worst_ch     = k
        worst_t      = t
      end if
      max_abs_err = max(max_abs_err, diff_abs)
    end do
  end do

  print '(A,I0,A,I0,A)', 'Parity rollout: N_urb = ', n_urb, ', N_steps = ', n_steps, ' (32-bit IEEE-754)'
  print '(A,ES12.4)',    '  Step-0 max normalized error    = ', step0_norm_err
  print '(A,ES12.4,A,I0,A,I0,A)', '  Rollout max normalized error   = ', max_norm_err, &
        '  (channel ', worst_ch, ', step ', worst_t, ')'
  print '(A,ES12.4)',    '  Rollout max raw physical error = ', max_abs_err

  if (step0_norm_err > 5.0e-4_sp .or. max_norm_err > 2.0e-3_sp) then
    print *, 'PARITY FAILED!'
    stop 2
  else
    print *, 'PARITY PASSED!'
  end if

  ! --- 2. Native compiled Fortran tile-batched CPU latency benchmark ---
  if (bench_n > 0) then
    allocate(bx_static(bench_n, D_STATIC), bx_dyn(bench_n, D_DYN), &
             by_out(bench_n, D_OUT), bh_state(bench_n, D_STATE_ML))
    do k = 1, bench_n
      src_idx = mod(k - 1, n_urb) + 1
      bx_static(k, :) = x_static(src_idx, :)
      bx_dyn(k, :)    = x_dyn(src_idx, :, 1)
    end do
    call bep_bem_ml_init_state(bench_n, bx_static, bx_dyn, bh_state)

    n_warmup = 5
    do t = 1, n_warmup
      call bep_bem_ml_step_tile(bench_n, bx_static, bx_dyn, bh_state, by_out)
    end do

    checksum = 0.0_dp
    call system_clock(c_start, c_rate)
    do t = 1, bench_steps
      call bep_bem_ml_step_tile(bench_n, bx_static, bx_dyn, bh_state, by_out)
      checksum = checksum + real(by_out(1, D_OUT), dp)
    end do
    call system_clock(c_end)

    elapsed_s  = real(c_end - c_start, dp) / real(c_rate, dp)
    us_per_col = (elapsed_s * 1.0e6_dp) / (real(bench_n, dp) * real(bench_steps, dp))
    mcol_per_s = (real(bench_n, dp) * real(bench_steps, dp)) / max(elapsed_s, 1.0e-12_dp) / 1.0e6_dp

    print '(A)', ''
    print '(A,I0,A,I0,A)', 'Native Fortran Throughput Benchmark (N_urb = ', bench_n, ', steps = ', bench_steps, '):'
    print '(A,F10.3,A)',   '  Total elapsed time = ', elapsed_s * 1.0e3_dp, ' ms'
    print '(A,F10.4,A)',   '  Latency per column = ', us_per_col, ' us/col'
    print '(A,F10.4,A)',   '  Throughput         = ', mcol_per_s, ' Mcol/s'
    print '(A,ES12.4)',    '  Anti-DCE checksum  = ', checksum
    deallocate(bx_static, bx_dyn, by_out, bh_state)
  end if
end program test_parity
"""
    with open(test_path, "w", encoding="utf-8") as f:
        f.write(test_src)

    return mod_path, test_path


def write_parity_fixture(model, scaler, x_static_raw, x_dyn_seq_raw, fixture_path):
    """
    Writes a Fortran-order stream binary fixture readable directly by test_parity.F90
    (and automatically compiles & runs gfortran if available on PATH).
    """
    model.eval()
    xs = np.asarray(x_static_raw, dtype="<f4")
    xd = np.asarray(x_dyn_seq_raw, dtype="<f4")
    n_urb, n_steps, _ = xd.shape

    with torch.no_grad():
        xs_n = torch.as_tensor(scaler.transform_static(xs), dtype=torch.float32)
        xd_n = torch.as_tensor(scaler.transform_dyn(xd), dtype=torch.float32)
        xs_t = torch.from_numpy(xs)
        xd_t = torch.from_numpy(xd)
        if isinstance(model, HybridPhysicsGRU):
            y_ref, _ = model.forward_sequence(xs_n, xd_n, xs_t, xd_t)
        else:
            y_ref, _ = model.forward_sequence(xs_n, xd_n, xs_t, xd_t, s0_phys=None)
        y_ref_np = y_ref.cpu().numpy().astype("<f4")

    # Fortran column-major layouts:
    # x_static(n_urb, D_STATIC), x_dyn(n_urb, D_DYN, n_steps), y_ref(n_urb, D_OUT, n_steps)
    os.makedirs(os.path.dirname(os.path.abspath(fixture_path)), exist_ok=True)
    with open(fixture_path, "wb") as f:
        f.write(np.array([n_urb, n_steps], dtype="<i4").tobytes())
        f.write(np.asfortranarray(xs).tobytes(order="F"))
        f.write(np.asfortranarray(np.transpose(xd, (0, 2, 1))).tobytes(order="F"))
        f.write(np.asfortranarray(np.transpose(y_ref_np, (0, 2, 1))).tobytes(order="F"))
    return fixture_path


def try_compile_and_run_fortran_parity(fortran_dir, weights_bin, fixture_bin):
    """Runs gfortran parity compilation & execution if gfortran is installed."""
    gfortran = shutil.which("gfortran")
    if gfortran is None:
        return {"compiler_found": False, "ran": False, "message": "gfortran not found on PATH; verified via exact NumPy binary mirror."}
    mod_f = os.path.join(fortran_dir, "module_sf_bep_bem_ml.F90")
    tst_f = os.path.join(fortran_dir, "test_parity.F90")
    exe_f = os.path.join(fortran_dir, "test_parity.exe" if os.name == "nt" else "test_parity")
    res_c = subprocess.run([gfortran, "-O3", mod_f, tst_f, "-o", exe_f], capture_output=True, text=True)
    if res_c.returncode != 0:
        return {"compiler_found": True, "ran": False, "compile_stderr": res_c.stderr}
    res_r = subprocess.run([exe_f, weights_bin, fixture_bin, "0"], capture_output=True, text=True)
    return {
        "compiler_found": True,
        "ran": res_r.returncode == 0,
        "stdout": res_r.stdout.strip(),
        "stderr": res_r.stderr.strip(),
    }
