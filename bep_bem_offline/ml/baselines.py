"""
Benchmark baseline models for BEP-BEM ML emulation:
  - Baseline 0 (ClimatologyBaseline): per-LCZ / hourly training-set mean.
  - Baseline 1 (InstantaneousMLP): memoryless PyTorch residual MLP + PhysicsOutputHead.
  - Baseline 2 (LaggedTabularBaseline): HistGradientBoostingRegressor on instantaneous
    features + causal 1h, 3h, 6h, 12h rolling-mean forcing lags.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor

from .schema import (
    D_STATIC,
    D_DYN,
    D_OUT,
    NZ_CANOPY,
    SLICE_DYN_U,
    SLICE_DYN_V,
    SLICE_DYN_PT,
    SLICE_DYN_Q,
    IDX_DYN_SWDDIR,
    IDX_DYN_SWDDIF,
    IDX_DYN_GLW,
    IDX_DYN_SIN_HR,
    IDX_DYN_COS_HR,
    IDX_DYN_RAINBL,
    SLICE_OUT_BT,
    SLICE_OUT_BQ,
    SLICE_OUT_BAC,
    IDX_OUT_RS_ABS,
    IDX_OUT_RL_UP,
    IDX_OUT_TS_URB,
    IDX_OUT_CM_AC,
    SIGMA_SB,
    compute_canopy_masks_np,
)
from .models import PhysicsOutputHead


def _hour_bin_from_dyn(x_dyn):
    """Recovers integer local hour [0..23] from (sin_hr, cos_hr) in x_dyn."""
    s = x_dyn[..., IDX_DYN_SIN_HR]
    c = x_dyn[..., IDX_DYN_COS_HR]
    ang = np.mod(np.arctan2(s, c), 2.0 * np.pi)
    return (np.floor(ang * 24.0 / (2.0 * np.pi) + 1.0e-6).astype(int)) % 24


class ClimatologyBaseline:
    """
    Baseline 0: predicts the training-split mean output conditioned on (lcz_id, hour_bin),
    falling back to global hourly mean if an LCZ class was unseen.
    """

    def __init__(self):
        self.hourly_global = None
        self.lcz_hourly = {}

    def fit(self, train_split):
        y = train_split["y"]
        x_dyn = train_split["x_dyn"]
        meta = train_split["metadata"]
        hrs = _hour_bin_from_dyn(x_dyn)

        self.hourly_global = np.zeros((24, D_OUT), dtype=np.float64)
        global_mean = np.mean(y.reshape(-1, D_OUT), axis=0)
        for h in range(24):
            mask = hrs == h
            self.hourly_global[h] = np.mean(y[mask], axis=0) if np.any(mask) else global_mean

        self.lcz_hourly = {}
        lcz_ids = np.array([m["lcz_id"] for m in meta])
        for lcz in np.unique(lcz_ids):
            ep_idx = np.where(lcz_ids == lcz)[0]
            arr = np.zeros((24, D_OUT), dtype=np.float64)
            y_sub = y[ep_idx]
            h_sub = hrs[ep_idx]
            for h in range(24):
                m = h_sub == h
                arr[h] = np.mean(y_sub[m], axis=0) if np.any(m) else self.hourly_global[h]
            self.lcz_hourly[int(lcz)] = arr
        return self

    def predict(self, split_data):
        x_dyn = split_data["x_dyn"]
        meta = split_data["metadata"]
        N, T, _ = x_dyn.shape
        hrs = _hour_bin_from_dyn(x_dyn)
        y_pred = np.zeros((N, T, D_OUT), dtype=np.float64)
        for i in range(N):
            table = self.lcz_hourly.get(int(meta[i]["lcz_id"]), self.hourly_global)
            y_pred[i] = table[hrs[i]]
        return y_pred


class InstantaneousMLP(nn.Module):
    """
    Baseline 1: Memoryless residual MLP mapping (x_static, x_dyn(t)) -> y(t)
    through the identical PhysicsOutputHead used by the stateful candidates.
    Quantifies the exact accuracy ceiling without solid/indoor thermal memory.
    """

    def __init__(self, y_mean, y_std, hidden_dim=96):
        super().__init__()
        self.arch_name = "instantaneous_mlp"
        self.hidden_dim = int(hidden_dim)
        self.fc_in = nn.Linear(D_STATIC + D_DYN, self.hidden_dim)
        self.fc_res1 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc_res2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc_out = nn.Linear(self.hidden_dim, D_OUT)
        self.head = PhysicsOutputHead(y_mean, y_std)

    def forward(self, x_static_norm, x_dyn_norm, x_static_raw, x_dyn_raw):
        inp = torch.cat([x_static_norm, x_dyn_norm], dim=-1)
        z = F.silu(self.fc_in(inp))
        z = z + F.silu(self.fc_res1(z))
        z = z + F.silu(self.fc_res2(z))
        raw = self.fc_out(z)
        return self.head(raw, x_static_raw, x_dyn_raw)

    def forward_sequence(self, x_static_norm, x_dyn_norm, x_static_raw, x_dyn_raw):
        B, T, _ = x_dyn_norm.shape
        xs_n = x_static_norm.unsqueeze(1).expand(B, T, D_STATIC)
        xs_r = x_static_raw.unsqueeze(1).expand(B, T, D_STATIC)
        return self.forward(xs_n, x_dyn_norm, xs_r, x_dyn_raw)


def build_lagged_features(x_static, x_dyn, dt=300.0, lag_hours=(1.0, 3.0, 6.0, 12.0)):
    """
    Builds causal rolling-mean forcing lags (strictly past & current steps, zero
    future leakage) concatenated with instantaneous (x_static, x_dyn) for tabular ML.
    """
    N, T, _ = x_dyn.shape
    # Extract 6 key thermal/radiative/moisture drivers per step:
    # sw_tot, glw, pt_0, q_0, wind_0, rainbl
    sw_tot = x_dyn[:, :, IDX_DYN_SWDDIR] + x_dyn[:, :, IDX_DYN_SWDDIF]
    glw = x_dyn[:, :, IDX_DYN_GLW]
    pt0 = x_dyn[:, :, SLICE_DYN_PT.start]
    q0 = x_dyn[:, :, SLICE_DYN_Q.start]
    w0 = np.sqrt(x_dyn[:, :, SLICE_DYN_U.start] ** 2 + x_dyn[:, :, SLICE_DYN_V.start] ** 2)
    rain = x_dyn[:, :, IDX_DYN_RAINBL]

    drivers = np.stack([sw_tot, glw, pt0, q0, w0, rain], axis=-1)  # (N, T, 6)
    lag_blocks = []

    # Fast causal prefix sums along time axis
    cs = np.concatenate([np.zeros((N, 1, 6), dtype=np.float64), np.cumsum(drivers, axis=1)], axis=1)
    t_idx = np.arange(1, T + 1)

    for hr in lag_hours:
        win = max(1, int(round(hr * 3600.0 / dt)))
        start = np.maximum(0, t_idx - win)
        lengths = (t_idx - start).astype(np.float64)[None, :, None]
        # Sum over [start, t_idx)
        window_sum = cs[:, t_idx, :] - cs[:, start, :]
        lag_blocks.append((window_sum / lengths).astype(np.float32))

    x_static_rep = np.broadcast_to(x_static[:, None, :], (N, T, D_STATIC))
    feats = np.concatenate([x_static_rep, x_dyn] + lag_blocks, axis=-1)
    return feats.astype(np.float32)


class LaggedTabularBaseline:
    """
    Baseline 2: Multi-output HistGradientBoostingRegressor operating on instantaneous
    features plus causal 1h/3h/6h/12h rolling forcing averages, post-processed with
    exact canopy masks and physical constraints.
    """

    def __init__(self, dt=300.0, max_iter=60, max_leaf_nodes=31, max_train_samples=35000, random_state=42):
        self.dt = float(dt)
        self.max_iter = int(max_iter)
        self.max_leaf_nodes = int(max_leaf_nodes)
        self.max_train_samples = int(max_train_samples)
        self.random_state = int(random_state)
        self.models = {}
        self.const_values = {}

    def fit(self, train_split):
        x_feat = build_lagged_features(train_split["x_static"], train_split["x_dyn"], dt=self.dt)
        X = x_feat.reshape(-1, x_feat.shape[-1])
        Y = train_split["y"].reshape(-1, D_OUT).astype(np.float64)

        rng = np.random.default_rng(self.random_state)
        if len(X) > self.max_train_samples:
            idx = rng.choice(len(X), size=self.max_train_samples, replace=False)
            X_sub = X[idx]
            Y_sub = Y[idx]
        else:
            X_sub = X
            Y_sub = Y

        self.models = {}
        self.const_values = {}
        for j in range(D_OUT):
            # ts_urb is derived analytically from rl_up for Stefan-Boltzmann consistency
            if j == IDX_OUT_TS_URB:
                continue
            yj = Y_sub[:, j]
            if float(np.std(yj)) < 1.0e-11:
                self.const_values[j] = float(np.mean(yj))
                continue
            reg = HistGradientBoostingRegressor(
                max_iter=self.max_iter,
                max_leaf_nodes=self.max_leaf_nodes,
                learning_rate=0.08,
                random_state=self.random_state + j,
            )
            reg.fit(X_sub, yj)
            self.models[j] = reg
        return self

    def predict(self, split_data):
        x_static = split_data["x_static"]
        x_dyn = split_data["x_dyn"]
        N, T, _ = x_dyn.shape
        x_feat = build_lagged_features(x_static, x_dyn, dt=self.dt)
        X = x_feat.reshape(-1, x_feat.shape[-1])

        Y_pred = np.zeros((len(X), D_OUT), dtype=np.float64)
        for j in range(D_OUT):
            if j == IDX_OUT_TS_URB:
                continue
            if j in self.const_values:
                Y_pred[:, j] = self.const_values[j]
            else:
                Y_pred[:, j] = self.models[j].predict(X)

        Y_pred = Y_pred.reshape(N, T, D_OUT)

        # Enforce exact physical post-processing matching PhysicsOutputHead
        mask_tq, mask_ac, ac_enabled, emiss = compute_canopy_masks_np(x_static[:, None, :])
        Y_pred[:, :, SLICE_OUT_BT] *= mask_tq
        Y_pred[:, :, SLICE_OUT_BQ] *= mask_tq
        Y_pred[:, :, SLICE_OUT_BAC] = np.maximum(0.0, Y_pred[:, :, SLICE_OUT_BAC]) * mask_ac

        sw_tot = np.maximum(0.0, x_dyn[:, :, IDX_DYN_SWDDIR] + x_dyn[:, :, IDX_DYN_SWDDIF])
        Y_pred[:, :, IDX_OUT_RS_ABS] = np.where(
            sw_tot > 1.0e-6,
            np.clip(Y_pred[:, :, IDX_OUT_RS_ABS], 0.0, sw_tot),
            0.0,
        )
        Y_pred[:, :, IDX_OUT_RL_UP] = np.maximum(50.0, Y_pred[:, :, IDX_OUT_RL_UP])
        Y_pred[:, :, IDX_OUT_TS_URB] = (Y_pred[:, :, IDX_OUT_RL_UP] / (emiss[:, :, 0] * SIGMA_SB)) ** 0.25
        Y_pred[:, :, IDX_OUT_CM_AC] = np.maximum(0.0, Y_pred[:, :, IDX_OUT_CM_AC]) * ac_enabled[:, :, 0]
        Y_pred[:, :, -1] = np.maximum(0.0, Y_pred[:, :, -1])
        return Y_pred
