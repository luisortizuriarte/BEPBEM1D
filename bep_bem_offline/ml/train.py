"""
Curriculum multi-step autoregressive rollout training and physics-informed loss
functions for BEP-BEM neural emulators.

Supports:
  - Baseline 1: InstantaneousMLP (single-step supervised)
  - Candidate A: HybridPhysicsGRU (3-stage curriculum rollout + pushforward noise)
  - Candidate B: ReducedStateMLP (3-stage curriculum rollout + explicit physical state loss)

Model checkpoint selection is performed strictly on validation full-episode
open-loop rollout RMSE (never training loss or teacher-forced 1-step loss).
"""

import copy
import time
import numpy as np
import torch
import torch.nn as nn

from .schema import (
    NZ_CANOPY,
    DZ_U,
    SLICE_STATIC_PB,
    IDX_STATIC_PLAN_FRAC,
    SLICE_DYN_RHO,
    IDX_DYN_SWDDIR,
    IDX_DYN_SWDDIF,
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
from .models import (
    HybridPhysicsGRU,
    ReducedStateMLP,
    PhysicsHybridModel,
    ConservingPhysicsHybridModel,
)
from .baselines import InstantaneousMLP


def _prepare_split_tensors(split_data, scaler):
    """Transforms a split dictionary into float32 PyTorch tensors using a train-fitted scaler."""
    xs_raw = torch.as_tensor(split_data["x_static"], dtype=torch.float32)
    xd_raw = torch.as_tensor(split_data["x_dyn"], dtype=torch.float32)
    y_raw = torch.as_tensor(split_data["y"], dtype=torch.float32)
    s_raw = torch.as_tensor(split_data["states"], dtype=torch.float32)

    xs_norm = torch.as_tensor(scaler.transform_static(split_data["x_static"]), dtype=torch.float32)
    xd_norm = torch.as_tensor(scaler.transform_dyn(split_data["x_dyn"]), dtype=torch.float32)
    return {
        "xs_raw": xs_raw,
        "xd_raw": xd_raw,
        "y_raw": y_raw,
        "s_raw": s_raw,
        "xs_norm": xs_norm,
        "xd_norm": xd_norm,
    }


def _energy_balance_terms(y, xs_raw, xd_raw):
    """
    Computes column-integrated sensible heat H_can [W/m^2], latent heat LE_can [W/m^2],
    AC rejection H_ac [W/m^2], and canopy energy-balance residual E_res [W/m^2].
    """
    cp_u = 1004.0
    latent = 2.45e+06

    pb = xs_raw[..., SLICE_STATIC_PB]
    plan_frac = xs_raw[..., IDX_STATIC_PLAN_FRAC:IDX_STATIC_PLAN_FRAC + 1]
    vl = 1.0 - pb * plan_frac  # (..., NZ_CANOPY)
    if xd_raw.ndim == 3 and vl.ndim == 2:
        vl = vl.unsqueeze(1)

    rho = xd_raw[..., SLICE_DYN_RHO]
    vol_wt = rho * vl * DZ_U

    h_can = torch.sum(y[..., SLICE_OUT_BT] * vol_wt * cp_u, dim=-1)
    le_can = torch.sum(y[..., SLICE_OUT_BQ] * vol_wt * latent, dim=-1)
    h_ac = torch.sum(y[..., SLICE_OUT_BAC] * vol_wt * cp_u, dim=-1)

    glw = xd_raw[..., IDX_DYN_GLW]
    r_net = y[..., IDX_OUT_RS_ABS] + glw - y[..., IDX_OUT_RL_UP]
    e_res = r_net - y[..., IDX_OUT_GRDFLX] - (h_can - h_ac) - le_can
    return h_can, le_can, h_ac, e_res


def composite_physics_loss(
    y_pred,
    y_true,
    xs_raw,
    xd_raw,
    y_std_t,
    w_surf=2.0,
    w_col=0.8,
    w_eb=0.20,
    regime_balanced=False,
):
    """
    Rebalanced composite physics-informed loss (Option 3 + v4 regime-balanced option):
      1. Standardized vertical tendency Smooth-L1/Huber loss (b_t, b_q, b_ac)
      2. Rebalanced surface radiation / storage / HVAC / indoor scalar MSE
      3. Column-integrated sensible, latent, and AC flux conservation MSE [W/m^2]
      4. Optional v4 nighttime upweighting (2.5x when sw_tot == 0) + scale-normalized
         relative flux loss on H_can, LE_can, GRDFLX, and LW_net so persistent small
         nocturnal biases cannot hide behind daytime flux magnitudes.
      5. Canopy energy-balance closure consistency penalty
    """
    diff_norm = (y_pred - y_true) / y_std_t
    # Smooth Huber penalty on vertical tendencies (quadratic near 0, robust for spikes > 4 sigma)
    abs_t = torch.abs(diff_norm[..., :3 * NZ_CANOPY])
    loss_tend = torch.mean(torch.where(abs_t < 4.0, 0.5 * abs_t ** 2, 4.0 * (abs_t - 2.0))) * 2.0

    # Per-scalar weights for [rs_abs, rl_up, grdflx, ts_urb, cm_ac, t_in, q_in]
    surf_w = torch.tensor([1.5, 2.0, 2.0, 2.5, 3.5, 2.5, 1.5], dtype=y_pred.dtype, device=y_pred.device)
    surf_sq = diff_norm[..., 3 * NZ_CANOPY:] ** 2

    h_p, le_p, hac_p, eres_p = _energy_balance_terms(y_pred, xs_raw, xd_raw)
    h_t, le_t, hac_t, eres_t = _energy_balance_terms(y_true, xs_raw, xd_raw)

    if regime_balanced:
        sw_tot = xd_raw[..., IDX_DYN_SWDDIR] + xd_raw[..., IDX_DYN_SWDDIF]
        w_time = torch.where(sw_tot <= 1.0e-6, torch.full_like(sw_tot, 2.5), torch.ones_like(sw_tot))
        w_time_norm = w_time / torch.clamp(torch.mean(w_time), min=1.0e-6)

        # Keep rs_abs (channel 0 of surf_sq) unweighted by nighttime boost since rs_abs is strictly daytime-only
        surf_w_v4 = torch.tensor([3.0, 2.0, 2.0, 2.5, 3.5, 2.5, 1.5], dtype=y_pred.dtype, device=y_pred.device)
        w_surf_t = torch.cat([
            torch.ones_like(w_time_norm.unsqueeze(-1)),
            w_time_norm.unsqueeze(-1).expand(*w_time_norm.shape, 6),
        ], dim=-1)
        loss_surf = torch.mean(surf_sq * surf_w_v4 * w_surf_t) / torch.mean(surf_w_v4)
        loss_col = (
            torch.mean(w_time_norm * ((h_p - h_t) / 80.0) ** 2)
            + 0.60 * torch.mean(w_time_norm * ((le_p - le_t) / 60.0) ** 2)
            + 0.90 * torch.mean(w_time_norm * ((hac_p - hac_t) / 35.0) ** 2)
        )
        # Scale-normalized relative flux penalty (especially protective for small nocturnal fluxes)
        g_p, g_t = y_pred[..., IDX_OUT_GRDFLX], y_true[..., IDX_OUT_GRDFLX]
        lwn_p = xd_raw[..., IDX_DYN_GLW] - y_pred[..., IDX_OUT_RL_UP]
        lwn_t = xd_raw[..., IDX_DYN_GLW] - y_true[..., IDX_OUT_RL_UP]
        rel_h = torch.abs(h_p - h_t) / (torch.abs(h_t) + 12.0)
        rel_le = torch.abs(le_p - le_t) / (torch.abs(le_t) + 8.0)
        rel_g = torch.abs(g_p - g_t) / (torch.abs(g_t) + 12.0)
        rel_lw = torch.abs(lwn_p - lwn_t) / (torch.abs(lwn_t) + 15.0)
        loss_rel = (
            0.60 * torch.mean(w_time_norm * rel_h)
            + 0.45 * torch.mean(w_time_norm * rel_le)
            + 0.40 * torch.mean(w_time_norm * rel_g)
            + 0.35 * torch.mean(w_time_norm * rel_lw)
        )
    else:
        loss_surf = torch.mean(surf_sq * surf_w) / torch.mean(surf_w)
        loss_col = (
            torch.mean(((h_p - h_t) / 80.0) ** 2)
            + 0.40 * torch.mean(((le_p - le_t) / 80.0) ** 2)
            + 0.80 * torch.mean(((hac_p - hac_t) / 35.0) ** 2)
        )
        loss_rel = 0.0

    loss_eb = torch.mean(((eres_p - eres_t) / 80.0) ** 2) if w_eb > 0.0 else 0.0

    return loss_tend + w_surf * loss_surf + w_col * loss_col + loss_rel + w_eb * loss_eb


@torch.no_grad()
def evaluate_rollout_val_loss(model, val_t, y_std_t):
    """Evaluates normalized full-episode open-loop rollout RMSE on the validation set."""
    model.eval()
    if isinstance(model, HybridPhysicsGRU):
        y_pred, _ = model.forward_sequence(
            val_t["xs_norm"], val_t["xd_norm"], val_t["xs_raw"], val_t["xd_raw"]
        )
    elif isinstance(model, (ReducedStateMLP, PhysicsHybridModel, ConservingPhysicsHybridModel)):
        # Evaluate cold-start full rollout so selection matches real deployment
        y_pred, _ = model.forward_sequence(
            val_t["xs_norm"], val_t["xd_norm"], val_t["xs_raw"], val_t["xd_raw"],
            s0_phys=None,
        )
    else:
        y_pred = model.forward_sequence(
            val_t["xs_norm"], val_t["xd_norm"], val_t["xs_raw"], val_t["xd_raw"]
        )
    diff_norm = (y_pred - val_t["y_raw"]) / y_std_t
    return float(torch.sqrt(torch.mean(diff_norm ** 2)).item())


def train_instantaneous_mlp(
    train_split,
    val_split,
    scaler,
    hidden_dim=96,
    epochs=40,
    batch_size=512,
    lr=2.0e-3,
    weight_decay=3e-3,
    seed=42,
    verbose=True,
):
    """Trains Baseline 1 (memoryless InstantaneousMLP) on the training split."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tr_t = _prepare_split_tensors(train_split, scaler)
    va_t = _prepare_split_tensors(val_split, scaler)
    y_std_t = torch.as_tensor(scaler.stats["y_std"], dtype=torch.float32)

    model = InstantaneousMLP(scaler.stats["y_mean"], scaler.stats["y_std"], hidden_dim=hidden_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)

    N_ep, T, _ = tr_t["xd_norm"].shape
    xs_n_flat = tr_t["xs_norm"].unsqueeze(1).expand(N_ep, T, -1).reshape(-1, tr_t["xs_norm"].shape[-1])
    xs_r_flat = tr_t["xs_raw"].unsqueeze(1).expand(N_ep, T, -1).reshape(-1, tr_t["xs_raw"].shape[-1])
    xd_n_flat = tr_t["xd_norm"].reshape(-1, tr_t["xd_norm"].shape[-1])
    xd_r_flat = tr_t["xd_raw"].reshape(-1, tr_t["xd_raw"].shape[-1])
    y_flat = tr_t["y_raw"].reshape(-1, tr_t["y_raw"].shape[-1])
    n_samples = len(y_flat)

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history = {"train_loss": [], "val_rmse": []}
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(n_samples))
        ep_loss = 0.0
        n_batches = 0
        # Cap batches per epoch for predictable CPU wall time while covering full data across epochs
        max_batches = min(max(1, n_samples // batch_size), 120)
        for b in range(max_batches):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            opt.zero_grad()
            y_pred = model(xs_n_flat[idx], xd_n_flat[idx], xs_r_flat[idx], xd_r_flat[idx])
            loss = composite_physics_loss(y_pred, y_flat[idx], xs_r_flat[idx], xd_r_flat[idx], y_std_t)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()

        val_rmse = evaluate_rollout_val_loss(model, va_t, y_std_t)
        history["train_loss"].append(ep_loss / max(n_batches, 1))
        history["val_rmse"].append(val_rmse)
        if val_rmse < best_val:
            best_val = val_rmse
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    if verbose:
        print(f"[InstantaneousMLP] Best val norm-RMSE: {best_val:.4f} ({time.perf_counter() - t0:.1f}s)")
    return model, history


def _sample_rollout_batch(tr_t, batch_size, seq_len, rng):
    """Samples random contiguous rollout windows of length `seq_len` across training episodes."""
    N_ep, T, _ = tr_t["xd_norm"].shape
    K = min(seq_len, T)
    ep_idx = rng.integers(0, N_ep, size=batch_size)
    max_start = max(0, T - K)
    starts = rng.integers(0, max_start + 1, size=batch_size) if max_start > 0 else np.zeros(batch_size, dtype=int)

    xs_n = tr_t["xs_norm"][ep_idx]
    xs_r = tr_t["xs_raw"][ep_idx]
    xd_n = torch.stack([tr_t["xd_norm"][e, s:s + K] for e, s in zip(ep_idx, starts)], dim=0)
    xd_r = torch.stack([tr_t["xd_raw"][e, s:s + K] for e, s in zip(ep_idx, starts)], dim=0)
    y_r = torch.stack([tr_t["y_raw"][e, s:s + K] for e, s in zip(ep_idx, starts)], dim=0)
    s_0 = torch.stack([tr_t["s_raw"][e, s] for e, s in zip(ep_idx, starts)], dim=0)
    s_next = torch.stack([tr_t["s_raw"][e, s + 1:s + K + 1] for e, s in zip(ep_idx, starts)], dim=0)
    return xs_n, xs_r, xd_n, xd_r, y_r, s_0, s_next


def train_hybrid_gru(
    train_split,
    val_split,
    scaler,
    static_dim=32,
    hidden_dim=48,
    mlp_dim=64,
    stages=None,
    batch_size=32,
    weight_decay=3e-3,
    seed=42,
    verbose=True,
):
    """
    Trains Candidate A (HybridPhysicsGRU) via multi-stage curriculum autoregressive
    rollout training with state-noise pushforward regularization.

    Default stages:
      Stage 1: seq_len=16,  epochs=20, lr=3e-3, noise=0.0
      Stage 2: seq_len=48,  epochs=20, lr=1.5e-3, noise=0.02
      Stage 3: seq_len=144, epochs=15, lr=6e-4, noise=0.03
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tr_t = _prepare_split_tensors(train_split, scaler)
    va_t = _prepare_split_tensors(val_split, scaler)
    y_std_t = torch.as_tensor(scaler.stats["y_std"], dtype=torch.float32)

    if stages is None:
        stages = [
            {"seq_len": 16, "epochs": 20, "steps_per_epoch": 20, "lr": 3.0e-3, "noise": 0.00},
            {"seq_len": 48, "epochs": 20, "steps_per_epoch": 16, "lr": 1.5e-3, "noise": 0.02},
            {"seq_len": 144, "epochs": 15, "steps_per_epoch": 12, "lr": 6.0e-4, "noise": 0.03},
        ]

    model = HybridPhysicsGRU(
        scaler.stats["y_mean"], scaler.stats["y_std"],
        static_dim=static_dim, hidden_dim=hidden_dim, mlp_dim=mlp_dim,
    )

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history = {"train_loss": [], "val_rmse": [], "stage": []}
    t0 = time.perf_counter()

    for st_idx, st in enumerate(stages):
        opt = torch.optim.AdamW(model.parameters(), lr=st["lr"], weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(st["epochs"], 1), eta_min=st["lr"] * 0.1
        )
        for ep in range(st["epochs"]):
            model.train()
            ep_loss = 0.0
            for _ in range(st["steps_per_epoch"]):
                xs_n, xs_r, xd_n, xd_r, y_r, _, _ = _sample_rollout_batch(
                    tr_t, batch_size, st["seq_len"], rng
                )
                opt.zero_grad()
                y_pred, _ = model.forward_sequence(
                    xs_n, xd_n, xs_r, xd_r, state_noise_std=st["noise"]
                )
                loss = composite_physics_loss(y_pred, y_r, xs_r, xd_r, y_std_t)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
            sched.step()

            # Evaluate full-episode val rollout on epoch 0, every 2 epochs in early stages, and every epoch in final stage
            do_val = (st_idx == len(stages) - 1) or ((ep + 1) % 2 == 0) or (ep + 1 == st["epochs"]) or (not history["val_rmse"])
            if do_val:
                val_rmse = evaluate_rollout_val_loss(model, va_t, y_std_t)
                if val_rmse < best_val:
                    best_val = val_rmse
                    best_state = copy.deepcopy(model.state_dict())
            else:
                val_rmse = history["val_rmse"][-1] if history["val_rmse"] else float("nan")
            history["train_loss"].append(ep_loss / st["steps_per_epoch"])
            history["val_rmse"].append(val_rmse)
            history["stage"].append(st_idx + 1)

    model.load_state_dict(best_state)
    model.eval()
    if verbose:
        print(f"[HybridPhysicsGRU] Best val rollout norm-RMSE: {best_val:.4f} ({time.perf_counter() - t0:.1f}s)")
    return model, history


def train_reduced_state_mlp(
    train_split,
    val_split,
    scaler,
    hidden_dim=96,
    stages=None,
    batch_size=32,
    w_state=0.8,
    weight_decay=3e-3,
    seed=42,
    verbose=True,
):
    """
    Trains Candidate B (ReducedStateMLP) via curriculum multi-step autoregressive
    rollout training supervising both outputs y_t and explicit 11-variable physical
    state trajectory s_{t+1}.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tr_t = _prepare_split_tensors(train_split, scaler)
    va_t = _prepare_split_tensors(val_split, scaler)
    y_std_t = torch.as_tensor(scaler.stats["y_std"], dtype=torch.float32)
    s_std_t = torch.as_tensor(scaler.stats["state_std"], dtype=torch.float32)

    if stages is None:
        stages = [
            {"seq_len": 16, "epochs": 20, "steps_per_epoch": 20, "lr": 3.0e-3, "noise": 0.00},
            {"seq_len": 48, "epochs": 20, "steps_per_epoch": 16, "lr": 1.5e-3, "noise": 0.02},
            {"seq_len": 144, "epochs": 15, "steps_per_epoch": 12, "lr": 6.0e-4, "noise": 0.03},
        ]

    model = ReducedStateMLP(
        scaler.stats["y_mean"], scaler.stats["y_std"],
        scaler.stats["state_mean"], scaler.stats["state_std"],
        hidden_dim=hidden_dim,
    )

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history = {"train_loss": [], "val_rmse": [], "stage": []}
    t0 = time.perf_counter()

    for st_idx, st in enumerate(stages):
        opt = torch.optim.AdamW(model.parameters(), lr=st["lr"], weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(st["epochs"], 1), eta_min=st["lr"] * 0.1
        )
        for ep in range(st["epochs"]):
            model.train()
            ep_loss = 0.0
            for step_i in range(st["steps_per_epoch"]):
                xs_n, xs_r, xd_n, xd_r, y_r, s0_true, s_next_true = _sample_rollout_batch(
                    tr_t, batch_size, st["seq_len"], rng
                )
                opt.zero_grad()

                # Train cold-start state estimator on every batch
                s0_est = model.initial_state(xs_n, xd_n[:, 0])
                loss_init = torch.mean(((s0_est - s0_true) / s_std_t) ** 2)

                # Mix warm-start (true s0) and cold-start (estimated s0) across batches
                use_est = (step_i % 2 == 1)
                s0_in = s0_est if use_est else s0_true

                y_pred, s_pred = model.forward_sequence(
                    xs_n, xd_n, xs_r, xd_r, s0_phys=s0_in, state_noise_std=st["noise"]
                )
                loss_y = composite_physics_loss(y_pred, y_r, xs_r, xd_r, y_std_t)
                loss_s = torch.mean(((s_pred - s_next_true) / s_std_t) ** 2)
                loss = loss_y + w_state * loss_s + 0.25 * loss_init

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
            sched.step()

            # Evaluate full-episode val rollout on epoch 0, every 2 epochs in early stages, and every epoch in final stage
            do_val = (st_idx == len(stages) - 1) or ((ep + 1) % 2 == 0) or (ep + 1 == st["epochs"]) or (not history["val_rmse"])
            if do_val:
                val_rmse = evaluate_rollout_val_loss(model, va_t, y_std_t)
                if val_rmse < best_val:
                    best_val = val_rmse
                    best_state = copy.deepcopy(model.state_dict())
            else:
                val_rmse = history["val_rmse"][-1] if history["val_rmse"] else float("nan")
            history["train_loss"].append(ep_loss / st["steps_per_epoch"])
            history["val_rmse"].append(val_rmse)
            history["stage"].append(st_idx + 1)

    model.load_state_dict(best_state)
    model.eval()
    if verbose:
        print(f"[ReducedStateMLP] Best val rollout norm-RMSE: {best_val:.4f} ({time.perf_counter() - t0:.1f}s)")
    return model, history


def train_physics_hybrid(
    train_split,
    val_split,
    scaler,
    hidden_dim=128,
    stages=None,
    batch_size=32,
    w_state=1.2,
    weight_decay=2e-3,
    seed=42,
    verbose=True,
):
    """
    Trains Candidate C (PhysicsHybridModel: relative physics features + analytical
    Jurges/Louis/ventilation/water-film fluxes + rebalanced composite physics loss)
    via 3-stage curriculum autoregressive rollout training.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tr_t = _prepare_split_tensors(train_split, scaler)
    va_t = _prepare_split_tensors(val_split, scaler)
    y_std_t = torch.as_tensor(scaler.stats["y_std"], dtype=torch.float32)
    s_std_t = torch.as_tensor(scaler.stats["state_std"], dtype=torch.float32)
    dt_val = float(train_split.get("dt", 300.0))

    if stages is None:
        stages = [
            {"seq_len": 16, "epochs": 22, "steps_per_epoch": 22, "lr": 2.5e-3, "noise": 0.00},
            {"seq_len": 48, "epochs": 22, "steps_per_epoch": 18, "lr": 1.2e-3, "noise": 0.015},
            {"seq_len": 144, "epochs": 16, "steps_per_epoch": 14, "lr": 5.0e-4, "noise": 0.025},
        ]

    model = PhysicsHybridModel(
        scaler.stats["y_mean"], scaler.stats["y_std"],
        scaler.stats["state_mean"], scaler.stats["state_std"],
        hidden_dim=hidden_dim, dt=dt_val,
    )

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history = {"train_loss": [], "val_rmse": [], "stage": []}
    t0 = time.perf_counter()

    for st_idx, st in enumerate(stages):
        opt = torch.optim.AdamW(model.parameters(), lr=st["lr"], weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(st["epochs"], 1), eta_min=st["lr"] * 0.1
        )
        for ep in range(st["epochs"]):
            model.train()
            ep_loss = 0.0
            for step_i in range(st["steps_per_epoch"]):
                xs_n, xs_r, xd_n, xd_r, y_r, s0_true, s_next_true = _sample_rollout_batch(
                    tr_t, batch_size, st["seq_len"], rng
                )
                opt.zero_grad()

                s0_est = model.initial_state(xs_n, xd_n[:, 0])
                loss_init = torch.mean(((s0_est - s0_true) / s_std_t) ** 2)

                use_est = (step_i % 2 == 1)
                s0_in = s0_est if use_est else s0_true

                y_pred, s_pred = model.forward_sequence(
                    xs_n, xd_n, xs_r, xd_r, s0_phys=s0_in, state_noise_std=st["noise"]
                )
                loss_y = composite_physics_loss(y_pred, y_r, xs_r, xd_r, y_std_t)
                # Supervise all 9 thermal/humidity states (dg/dgr evolve analytically)
                loss_s = torch.mean(((s_pred[..., :9] - s_next_true[..., :9]) / s_std_t[:9]) ** 2)
                loss = loss_y + w_state * loss_s + 0.30 * loss_init

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
            sched.step()

            # Evaluate full-episode val rollout on epoch 0, every 2 epochs in early stages, and every epoch in final stage
            do_val = (st_idx == len(stages) - 1) or ((ep + 1) % 2 == 0) or (ep + 1 == st["epochs"]) or (not history["val_rmse"])
            if do_val:
                val_rmse = evaluate_rollout_val_loss(model, va_t, y_std_t)
                if val_rmse < best_val:
                    best_val = val_rmse
                    best_state = copy.deepcopy(model.state_dict())
            else:
                val_rmse = history["val_rmse"][-1] if history["val_rmse"] else float("nan")
            history["train_loss"].append(ep_loss / st["steps_per_epoch"])
            history["val_rmse"].append(val_rmse)
            history["stage"].append(st_idx + 1)

    model.load_state_dict(best_state)
    model.eval()
    if verbose:
        print(f"[PhysicsHybridModel] Best val rollout norm-RMSE: {best_val:.4f} ({time.perf_counter() - t0:.1f}s)")
    return model, history


def train_conserving_physics_hybrid(
    train_split,
    val_split,
    scaler,
    hidden_dim=128,
    stages=None,
    batch_size=32,
    w_state=1.2,
    weight_decay=2e-3,
    use_indoor_ode=True,
    use_envelope_rc=True,
    use_analytical_hvac=True,
    rc_v3_bounds=True,
    uncapped_wall_hc=False,
    use_ac_latent_exhaust=False,
    rc_v4_bounds=False,
    use_2d_radiosity=False,
    implicit_wall_corrector=False,
    regime_balanced=False,
    device=None,
    seed=42,
    verbose=True,
):
    """
    Trains ConservingPhysicsHybridModel via 3-stage curriculum autoregressive rollout.
    Supports optional CUDA GPU acceleration (`device`) and v4 regime-balanced
    nighttime/relative flux loss (`regime_balanced=True`).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    dev = torch.device(device) if device is not None else torch.device("cpu")
    tr_t = {k: v.to(dev) for k, v in _prepare_split_tensors(train_split, scaler).items()}
    va_t = {k: v.to(dev) for k, v in _prepare_split_tensors(val_split, scaler).items()}
    y_std_t = torch.as_tensor(scaler.stats["y_std"], dtype=torch.float32, device=dev)
    s_std_t = torch.as_tensor(scaler.stats["state_std"], dtype=torch.float32, device=dev)
    dt_val = float(train_split.get("dt", 300.0))

    if stages is None:
        stages = [
            {"seq_len": 16, "epochs": 22, "steps_per_epoch": 22, "lr": 2.5e-3, "noise": 0.00},
            {"seq_len": 48, "epochs": 22, "steps_per_epoch": 18, "lr": 1.2e-3, "noise": 0.015},
            {"seq_len": 144, "epochs": 16, "steps_per_epoch": 14, "lr": 5.0e-4, "noise": 0.025},
        ]

    model = ConservingPhysicsHybridModel(
        scaler.stats["y_mean"], scaler.stats["y_std"],
        scaler.stats["state_mean"], scaler.stats["state_std"],
        hidden_dim=hidden_dim, dt=dt_val,
        use_indoor_ode=use_indoor_ode, use_envelope_rc=use_envelope_rc,
        use_analytical_hvac=use_analytical_hvac, rc_v3_bounds=rc_v3_bounds,
        uncapped_wall_hc=uncapped_wall_hc,
        use_ac_latent_exhaust=use_ac_latent_exhaust,
        rc_v4_bounds=rc_v4_bounds,
        use_2d_radiosity=use_2d_radiosity,
        implicit_wall_corrector=implicit_wall_corrector,
    ).to(dev)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = {"train_loss": [], "val_rmse": [], "stage": []}
    t0 = time.perf_counter()

    for st_idx, st in enumerate(stages):
        opt = torch.optim.AdamW(model.parameters(), lr=st["lr"], weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(st["epochs"], 1), eta_min=st["lr"] * 0.1
        )
        for ep in range(st["epochs"]):
            model.train()
            ep_loss = 0.0
            for step_i in range(st["steps_per_epoch"]):
                xs_n, xs_r, xd_n, xd_r, y_r, s0_true, s_next_true = _sample_rollout_batch(
                    tr_t, batch_size, st["seq_len"], rng
                )
                opt.zero_grad()

                s0_est = model.initial_state(xs_n, xd_n[:, 0])
                loss_init = torch.mean(((s0_est - s0_true) / s_std_t) ** 2)

                use_est = (step_i % 2 == 1)
                s0_in = s0_est if use_est else s0_true

                y_pred, s_pred = model.forward_sequence(
                    xs_n, xd_n, xs_r, xd_r, s0_phys=s0_in, state_noise_std=st["noise"]
                )
                loss_y = composite_physics_loss(
                    y_pred, y_r, xs_r, xd_r, y_std_t, w_eb=0.0, regime_balanced=regime_balanced
                )
                loss_s = torch.mean(((s_pred[..., :9] - s_next_true[..., :9]) / s_std_t[:9]) ** 2)
                loss = loss_y + w_state * loss_s + 0.30 * loss_init

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
            sched.step()

            # Evaluate full-episode val rollout on epoch 0, every 2 epochs in early stages, and every epoch in final stage
            do_val = (st_idx == len(stages) - 1) or ((ep + 1) % 2 == 0) or (ep + 1 == st["epochs"]) or (not history["val_rmse"])
            if do_val:
                val_rmse = evaluate_rollout_val_loss(model, va_t, y_std_t)
                if val_rmse < best_val:
                    best_val = val_rmse
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                val_rmse = history["val_rmse"][-1] if history["val_rmse"] else float("nan")
            history["train_loss"].append(ep_loss / st["steps_per_epoch"])
            history["val_rmse"].append(val_rmse)
            history["stage"].append(st_idx + 1)
            if verbose and do_val:
                print(
                    f"  [St{st_idx + 1} Ep{ep + 1:02d}/{st['epochs']:02d}] "
                    f"loss={history['train_loss'][-1]:.4f} val_rmse={val_rmse:.4f} (best={best_val:.4f})",
                    flush=True,
                )

    model.cpu()
    model.load_state_dict(best_state)
    model.eval()
    if verbose:
        print(f"[ConservingPhysicsHybridModel] Best val rollout norm-RMSE: {best_val:.4f} ({time.perf_counter() - t0:.1f}s)")
    return model, history
