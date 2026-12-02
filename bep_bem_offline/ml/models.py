"""
Physically constrained neural emulators and drop-in PBL/WRF wrappers for BEP-BEM.

Implements:
  - PhysicsOutputHead: differentiable hard constraints enforcing non-negativity,
    exact AC-off zeroing, exact nighttime zero absorbed shortwave, Stefan-Boltzmann
    ts_urb consistency, and exact active canopy level masking.
  - HybridPhysicsGRU (Candidate A): static encoder + compact 1-layer GRUCell +
    residual MLP readout + PhysicsOutputHead.
  - ReducedStateMLP (Candidate B): residual MLP evolving the explicit 11-variable
    physical summary state s_t with hard physical bounds + PhysicsOutputHead.
  - Analytical momentum drag & static canopy geometry helper matching WRF BEP.
  - HybridBEPBEMEmulator & ReducedStateBEPBEMEmulator: drop-in urban backends for
    PBLColumn1D online closed-loop testing.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..canyon import Canyon
from ..model import flux_flat, compute_cdrag, interp_length
from .schema import (
    NZ_CANOPY,
    DZ_U,
    DT_URB_DEFAULT,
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
    extract_static_features,
    pack_dynamic_features,
    unpack_targets,
)


def smooth_pos(z, beta=4.0):
    """Smooth positive activation softplus(z, beta=4.0) matching Fortran export."""
    return F.softplus(z, beta=beta)


class PhysicsOutputHead(nn.Module):
    """
    Maps unconstrained neural network outputs (in normalized scale) to physical
    BEP-BEM targets (D_OUT = 52) while strictly guaranteeing hard physical invariants:
      1. b_t, b_q strictly zero above active canopy/roof levels (mask_tq)
      2. b_ac >= 0 everywhere, strictly zero above buildings or when AC disabled (mask_ac)
      3. rs_abs in [0, swddir + swddif], strictly zero at night (sw_tot <= 0)
      4. rl_up > 50 W/m^2 strictly positive
      5. ts_urb == (rl_up / (emiss * sigma))^(1/4) exact Stefan-Boltzmann closure
      6. cm_ac_urb >= 0, strictly zero when AC disabled
      7. q_indoor_mean >= 0
    """

    def __init__(self, y_mean, y_std):
        super().__init__()
        self.register_buffer("y_mean", torch.as_tensor(y_mean, dtype=torch.float32))
        self.register_buffer("y_std", torch.as_tensor(y_std, dtype=torch.float32))

    def forward(self, raw_out, x_static_raw, x_dyn_raw):
        """
        Parameters:
            raw_out: Tensor (..., D_OUT) unconstrained network output
            x_static_raw: Tensor (..., D_STATIC) unstandardized static features
            x_dyn_raw: Tensor (..., D_DYN) unstandardized dynamic features
        Returns:
            Tensor (..., D_OUT) in physical units satisfying all hard invariants.
        """
        ss = x_static_raw[..., SLICE_STATIC_SS]
        pb = x_static_raw[..., SLICE_STATIC_PB]

        mask_tq = (pb > 0.0).to(raw_out.dtype)
        # Level 0 always interacts with road
        ones_0 = torch.ones_like(mask_tq[..., :1])
        mask_tq_rest = torch.maximum(mask_tq[..., 1:], (ss[..., :-1] > 0.0).to(raw_out.dtype))
        mask_tq = torch.cat([ones_0, mask_tq_rest], dim=-1)

        ac_enabled = (
            (x_static_raw[..., IDX_STATIC_SW_COND:IDX_STATIC_SW_COND + 1] > 0.5)
            & (x_static_raw[..., IDX_STATIC_AC_FRAC:IDX_STATIC_AC_FRAC + 1] > 1.0e-8)
        ).to(raw_out.dtype)
        mask_ac = (pb > 0.0).to(raw_out.dtype) * ac_enabled

        emiss = (
            x_static_raw[..., IDX_STATIC_EPSR:IDX_STATIC_EPSR + 1]
            + x_static_raw[..., IDX_STATIC_EPSB:IDX_STATIC_EPSB + 1]
            + x_static_raw[..., IDX_STATIC_EPSG:IDX_STATIC_EPSG + 1]
        ) / 3.0
        emiss = torch.clamp(emiss, min=0.5, max=1.0)

        # Unconstrained affine outputs for signed quantities
        b_t = (raw_out[..., SLICE_OUT_BT] * self.y_std[SLICE_OUT_BT] + self.y_mean[SLICE_OUT_BT]) * mask_tq
        b_q = (raw_out[..., SLICE_OUT_BQ] * self.y_std[SLICE_OUT_BQ] + self.y_mean[SLICE_OUT_BQ]) * mask_tq

        # Non-negative AC heat rejection strictly masked by buildings & AC switch
        b_ac = smooth_pos(raw_out[..., SLICE_OUT_BAC]) * self.y_std[SLICE_OUT_BAC] * mask_ac

        # Absorbed shortwave: strictly in [0, sw_tot] and exactly 0 at night
        sw_tot = torch.clamp(
            x_dyn_raw[..., IDX_DYN_SWDDIR:IDX_DYN_SWDDIR + 1]
            + x_dyn_raw[..., IDX_DYN_SWDDIF:IDX_DYN_SWDDIF + 1],
            min=0.0,
        )
        day_mask = (sw_tot > 1.0e-6).to(raw_out.dtype)
        rs_abs = sw_tot * torch.sigmoid(raw_out[..., IDX_OUT_RS_ABS:IDX_OUT_RS_ABS + 1]) * day_mask

        # Positive upward longwave & exact Stefan-Boltzmann radiative skin temperature
        rl_lin = (
            raw_out[..., IDX_OUT_RL_UP:IDX_OUT_RL_UP + 1] * self.y_std[IDX_OUT_RL_UP]
            + self.y_mean[IDX_OUT_RL_UP]
        )
        rl_up = 50.0 + 50.0 * smooth_pos((rl_lin - 50.0) / 50.0)
        ts_urb = torch.pow(rl_up / (emiss * SIGMA_SB), 0.25)

        # Signed urban storage/ground heat flux
        grdflx = (
            raw_out[..., IDX_OUT_GRDFLX:IDX_OUT_GRDFLX + 1] * self.y_std[IDX_OUT_GRDFLX]
            + self.y_mean[IDX_OUT_GRDFLX]
        )

        # Non-negative AC electricity strictly masked by AC switch
        cm_ac = (
            smooth_pos(raw_out[..., IDX_OUT_CM_AC:IDX_OUT_CM_AC + 1])
            * self.y_std[IDX_OUT_CM_AC]
            * ac_enabled
        )

        # Indoor mean temperature and non-negative specific humidity
        t_in = (
            raw_out[..., IDX_OUT_T_IN:IDX_OUT_T_IN + 1] * self.y_std[IDX_OUT_T_IN]
            + self.y_mean[IDX_OUT_T_IN]
        )
        q_in_lin = (
            raw_out[..., IDX_OUT_Q_IN:IDX_OUT_Q_IN + 1] * self.y_std[IDX_OUT_Q_IN]
            + self.y_mean[IDX_OUT_Q_IN]
        )
        q_scale = torch.clamp(self.y_std[IDX_OUT_Q_IN], min=1.0e-4)
        q_in = q_scale * smooth_pos(q_in_lin / q_scale)

        return torch.cat([b_t, b_q, b_ac, rs_abs, rl_up, grdflx, ts_urb, cm_ac, t_in, q_in], dim=-1)


class HybridPhysicsGRU(nn.Module):
    """
    Candidate A: Compact Static-Conditioned Residual GRU + PhysicsOutputHead.

    Designed for low CPU latency and direct pure-Fortran 90 export:
      - Static encoder: Linear(D_STATIC, static_dim) -> Tanh
      - Initial latent state: Linear(D_STATIC + D_DYN, hidden_dim) -> Tanh
      - Recurrent core: 1-layer GRUCell(D_DYN + static_dim, hidden_dim)
      - Readout MLP with residual skip + instantaneous forcing bypass
      - Hard physical constraint layer (PhysicsOutputHead)
    """

    def __init__(self, y_mean, y_std, static_dim=32, hidden_dim=48, mlp_dim=64):
        super().__init__()
        self.arch_name = "hybrid_gru"
        self.static_dim = int(static_dim)
        self.hidden_dim = int(hidden_dim)
        self.mlp_dim = int(mlp_dim)

        self.static_enc = nn.Linear(D_STATIC, self.static_dim)
        self.init_h = nn.Linear(D_STATIC + D_DYN, self.hidden_dim)
        self.gru = nn.GRUCell(D_DYN + self.static_dim, self.hidden_dim)

        readout_in = self.hidden_dim + D_DYN + self.static_dim
        self.read_in = nn.Linear(readout_in, self.mlp_dim)
        self.read_res = nn.Linear(self.mlp_dim, self.mlp_dim)
        self.read_out = nn.Linear(self.mlp_dim, D_OUT)

        self.head = PhysicsOutputHead(y_mean, y_std)

    def encode_static(self, x_static_norm):
        return torch.tanh(self.static_enc(x_static_norm))

    def initial_hidden(self, x_static_norm, x_dyn0_norm):
        inp = torch.cat([x_static_norm, x_dyn0_norm], dim=-1)
        return torch.tanh(self.init_h(inp))

    def step_cell(self, e_s, x_dyn_norm, h_prev, x_static_raw, x_dyn_raw):
        gru_in = torch.cat([x_dyn_norm, e_s], dim=-1)
        h_next = self.gru(gru_in, h_prev)
        r_in = torch.cat([h_next, x_dyn_norm, e_s], dim=-1)
        z1 = F.silu(self.read_in(r_in))
        z2 = z1 + F.silu(self.read_res(z1))
        raw = self.read_out(z2)
        y_phys = self.head(raw, x_static_raw, x_dyn_raw)
        return y_phys, h_next

    def forward_sequence(self, x_static_norm, x_dyn_norm, x_static_raw, x_dyn_raw,
                         h0=None, state_noise_std=0.0):
        """
        Rolls out the GRU over a sequence of length T.

        Shapes:
            x_static_norm, x_static_raw: (B, D_STATIC)
            x_dyn_norm, x_dyn_raw: (B, T, D_DYN)
        Returns:
            y_seq: (B, T, D_OUT) in physical units
            h_last: (B, hidden_dim)
        """
        T = x_dyn_norm.shape[1]
        e_s = self.encode_static(x_static_norm)
        h = self.initial_hidden(x_static_norm, x_dyn_norm[:, 0]) if h0 is None else h0

        outs = []
        for t in range(T):
            if self.training and state_noise_std > 0.0:
                h = h + state_noise_std * torch.randn_like(h)
            y_t, h = self.step_cell(e_s, x_dyn_norm[:, t], h, x_static_raw, x_dyn_raw[:, t])
            outs.append(y_t)
        return torch.stack(outs, dim=1), h


class ReducedStateMLP(nn.Module):
    """
    Candidate B: Explicit 11-Variable Physical Reduced-State Residual MLP.

    Maintains an interpretable 11-float physical summary state vector s_t:
      [T_road_skin, T_road_deep, T_roof_skin, T_roof_inner,
       T_wall_skin, T_wall_inner, T_win_mean, T_in_mean, q_in_mean, dg_mean, dgr_mean]
    Predicts small state increments ds_t with hard physical bounds + targets y_t
    through PhysicsOutputHead.
    """

    def __init__(self, y_mean, y_std, state_mean, state_std, hidden_dim=96, delta_scale=0.15):
        super().__init__()
        self.arch_name = "reduced_state_mlp"
        self.hidden_dim = int(hidden_dim)
        self.delta_scale = float(delta_scale)

        self.register_buffer("state_mean", torch.as_tensor(state_mean, dtype=torch.float32))
        self.register_buffer("state_std", torch.as_tensor(state_std, dtype=torch.float32))

        in_dim = D_STATIC + D_DYN + D_STATE
        self.fc_in = nn.Linear(in_dim, self.hidden_dim)
        self.fc_res1 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc_res2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc_state = nn.Linear(self.hidden_dim, D_STATE)
        self.fc_out = nn.Linear(self.hidden_dim, D_OUT)
        self.init_state_net = nn.Linear(D_STATIC + D_DYN, D_STATE)

        self.head = PhysicsOutputHead(y_mean, y_std)

    @staticmethod
    def clamp_physical_state(s_phys):
        """Enforces physical state bounds: T in [200, 380] K, q_in in [0, 0.06], dg/dgr in [0, 1] mm."""
        temps = torch.clamp(s_phys[..., :8], min=200.0, max=380.0)
        q_in = torch.clamp(s_phys[..., 8:9], min=0.0, max=0.06)
        water = torch.clamp(s_phys[..., 9:11], min=0.0, max=1.0)
        return torch.cat([temps, q_in, water], dim=-1)

    def initial_state(self, x_static_norm, x_dyn0_norm):
        """Estimates initial physical summary state from static features and t=0 air state."""
        s_norm = self.init_state_net(torch.cat([x_static_norm, x_dyn0_norm], dim=-1))
        s_phys = s_norm * self.state_std + self.state_mean
        return self.clamp_physical_state(s_phys)

    def step_cell(self, x_static_norm, x_dyn_norm, s_phys_prev, x_static_raw, x_dyn_raw):
        s_norm = (s_phys_prev - self.state_mean) / self.state_std
        inp = torch.cat([x_static_norm, x_dyn_norm, s_norm], dim=-1)
        z = F.silu(self.fc_in(inp))
        z = z + F.silu(self.fc_res1(z))
        z = z + F.silu(self.fc_res2(z))

        # Bounded residual increment in normalized state space
        ds_norm = self.delta_scale * torch.tanh(self.fc_state(z))
        s_phys_next = self.clamp_physical_state(s_phys_prev + ds_norm * self.state_std)

        raw = self.fc_out(z)
        y_phys = self.head(raw, x_static_raw, x_dyn_raw)
        return y_phys, s_phys_next

    def forward_sequence(self, x_static_norm, x_dyn_norm, x_static_raw, x_dyn_raw,
                         s0_phys=None, state_noise_std=0.0):
        T = x_dyn_norm.shape[1]
        s = self.initial_state(x_static_norm, x_dyn_norm[:, 0]) if s0_phys is None else s0_phys

        y_outs = []
        s_outs = []
        for t in range(T):
            if self.training and state_noise_std > 0.0:
                s = self.clamp_physical_state(s + state_noise_std * self.state_std * torch.randn_like(s))
            y_t, s = self.step_cell(x_static_norm, x_dyn_norm[:, t], s, x_static_raw, x_dyn_raw[:, t])
            y_outs.append(y_t)
            s_outs.append(s)
        return torch.stack(y_outs, dim=1), torch.stack(s_outs, dim=1)


# ---------------------------------------------------------------------------
# Candidate C: PhysicsHybridModel (Options 2 + 3 + 4)
# Analytical Jurges/Louis/Ventilation/Water-Film Physics + Relative Features
# ---------------------------------------------------------------------------

D_PHYS_FEAT = 24  # Number of derived translation-invariant physics features


def _louis_flux_with_hc_torch(dz_u, z0, u, v, pt, pt_surf, q, rho, p):
    """
    Differentiable vectorized Louis (1979) sensible and potential latent heat
    fluxes matching WRF module_sf_bep_bem.F (flux_flat) and model.py:7-64,
    plus raw convective conductance hc_raw [W/(m2.K)] and dq_sat/dT [1/K] for
    Clausius-Clapeyron Robin skin damping. Uses exp(17.2693882*...) so float32
    PyTorch & Fortran/NumPy match to <= 1 ULP.
    Positive flux = air -> surface (so -sf warms the canyon atmosphere).
    """
    vk = 0.40
    g_u = 9.81
    cp_u = 1004.0
    latent = 2.45e+06
    rcp_u = 287.0 / cp_u
    b_l = 9.4
    ch = 5.3
    rr = 0.74
    ln10_75 = 17.2693882  # 7.5 * ln(10)

    zz = 0.5 * dz_u
    utot = torch.clamp(torch.sqrt(u * u + v * v + 1.0e-8), min=0.05)
    ric = 2.0 * g_u * zz * (pt - pt_surf) / (torch.clamp(pt + pt_surf, min=200.0) * (utot * utot))
    ric = torch.clamp(ric, min=-50.0, max=50.0)

    log_term = torch.log(torch.clamp(zz / torch.clamp(z0, min=1.0e-4), min=1.01))
    aa = vk / log_term

    # Surface saturation specific humidity (Magnus-Tetens via exp for float32 ULP parity)
    tmp_c = torch.clamp(pt_surf * torch.pow(torch.clamp(p / 1.0e5, min=0.1), rcp_u) - 273.15, min=-60.0, max=95.0)
    denom_c = 237.7 + tmp_c
    es = 6.11 * torch.exp(ln10_75 * tmp_c / denom_c)
    p_hpa = 0.01 * p
    denom_p = torch.clamp(p_hpa - 0.378 * es, min=1.0)
    qvsg = 0.62197 * es / denom_p
    des_dt = es * (ln10_75 * 237.7) / (denom_c * denom_c)
    dqv_dt = 0.62197 * p_hpa * des_dt / (denom_p * denom_p)

    # Differentiable Louis (1979) heat stability function fh (guarded sqrt for finite gradients)
    fh_stab = 1.0 / torch.pow(1.0 + 0.5 * b_l * torch.clamp(ric, min=0.0), 2)
    c_h = b_l * ch * (aa * aa) * torch.sqrt(torch.clamp(zz / torch.clamp(z0, min=1.0e-4), min=1.0))
    fh_unst = 1.0 - b_l * torch.clamp(ric, max=0.0) / (1.0 + c_h * torch.sqrt(torch.clamp(-ric, min=1.0e-8)))
    fh = torch.where(ric > 0.0, fh_stab, fh_unst)

    cond = (aa * aa) * utot * fh / rr
    hc_raw = rho * cp_u * cond
    sf = hc_raw * (pt - pt_surf)
    lf_pot = rho * latent * cond * (q - qvsg)
    return sf, lf_pot, hc_raw, dqv_dt


def _louis_flux_torch(dz_u, z0, u, v, pt, pt_surf, q, rho, p):
    sf, lf_pot, _, _ = _louis_flux_with_hc_torch(dz_u, z0, u, v, pt, pt_surf, q, rho, p)
    return sf, lf_pot


def compute_physics_features_torch(xs_raw, xd_raw, s_phys):
    """
    Computes 24 translation-invariant relative physics features from raw static
    features, dynamic forcing, and current physical state s_phys (all elementary
    ops mirrored identically in Fortran 90).
    """
    ss = xs_raw[..., SLICE_STATIC_SS]
    pb = xs_raw[..., SLICE_STATIC_PB]
    ws = xs_raw[..., IDX_STATIC_W:IDX_STATIC_W + 1]
    plan_f = xs_raw[..., IDX_STATIC_PLAN_FRAC:IDX_STATIC_PLAN_FRAC + 1]
    street_f = xs_raw[..., IDX_STATIC_STREET_FRAC:IDX_STATIC_STREET_FRAC + 1]
    albr = xs_raw[..., IDX_STATIC_ALBR:IDX_STATIC_ALBR + 1]
    albg = xs_raw[..., IDX_STATIC_ALBG:IDX_STATIC_ALBG + 1]
    emiss = torch.clamp(
        (xs_raw[..., IDX_STATIC_EPSR:IDX_STATIC_EPSR + 1]
         + xs_raw[..., IDX_STATIC_EPSB:IDX_STATIC_EPSB + 1]
         + xs_raw[..., IDX_STATIC_EPSG:IDX_STATIC_EPSG + 1]) / 3.0,
        min=0.5, max=1.0,
    )
    tglend = xs_raw[..., IDX_STATIC_TGLEND:IDX_STATIC_TGLEND + 1]
    cop = torch.clamp(xs_raw[..., IDX_STATIC_COP:IDX_STATIC_COP + 1], min=1.0)
    sw_cond = xs_raw[..., IDX_STATIC_SW_COND:IDX_STATIC_SW_COND + 1]
    ac_frac = xs_raw[..., IDX_STATIC_AC_FRAC:IDX_STATIC_AC_FRAC + 1]
    targ = xs_raw[..., IDX_STATIC_TARGTEMP:IDX_STATIC_TARGTEMP + 1]
    gap = xs_raw[..., IDX_STATIC_GAPTEMP:IDX_STATIC_GAPTEMP + 1]

    u = xd_raw[..., SLICE_DYN_U]
    v = xd_raw[..., SLICE_DYN_V]
    pt = xd_raw[..., SLICE_DYN_PT]
    q = xd_raw[..., SLICE_DYN_Q]
    p_sfc = xd_raw[..., IDX_DYN_P_SFC:IDX_DYN_P_SFC + 1]
    sw_tot = torch.clamp(
        xd_raw[..., IDX_DYN_SWDDIR:IDX_DYN_SWDDIR + 1]
        + xd_raw[..., IDX_DYN_SWDDIF:IDX_DYN_SWDDIF + 1],
        min=0.0,
    )
    glw = xd_raw[..., IDX_DYN_GLW:IDX_DYN_GLW + 1]

    # 1. Morphology summaries
    h_grid = torch.arange(1, NZ_CANOPY + 1, dtype=xs_raw.dtype, device=xs_raw.device) * DZ_U
    h_mean = torch.sum(ss * h_grid, dim=-1, keepdim=True)
    pb_sum = torch.sum(pb, dim=-1, keepdim=True)
    aspect = torch.clamp(h_mean / torch.clamp(ws, min=2.0), max=8.0) / 4.0

    # 2. Meteorological contrasts & wind speeds
    pt0 = pt[..., 0:1]
    pt_grad = (pt[..., -1:] - pt0) / 5.0
    spd0 = torch.sqrt(u[..., 0:1] ** 2 + v[..., 0:1] ** 2 + 1.0e-8) / 10.0
    spd4 = torch.sqrt(u[..., 4:5] ** 2 + v[..., 4:5] ** 2 + 1.0e-8) / 10.0
    spd14 = torch.sqrt(u[..., 14:15] ** 2 + v[..., 14:15] ** 2 + 1.0e-8) / 10.0
    sw_norm = sw_tot / 1000.0
    pt0_m_targ = (pt0 - targ) / 20.0
    pt0_m_tglend = (pt0 - tglend) / 20.0

    # Surface saturation deficit proxy
    t0_c = torch.clamp(pt0 * torch.pow(torch.clamp(p_sfc / 1.0e5, min=0.1), 287.0 / 1004.0) - 273.15, min=-60.0, max=95.0)
    es0 = 6.11 * torch.exp(17.2693882 * t0_c / (237.7 + t0_c))
    qs0 = 0.62197 * es0 / torch.clamp(0.01 * p_sfc - 0.378 * es0, min=1.0)
    q_def = (qs0 - q[..., 0:1]) / 0.02

    # 3. Surface-to-air thermal contrasts from physical state s_phys
    t_road_s = s_phys[..., 0:1]
    t_road_d = s_phys[..., 1:2]
    t_roof_s = s_phys[..., 2:3]
    t_wall_s = s_phys[..., 4:5]
    t_wall_i = s_phys[..., 5:6]
    t_win = s_phys[..., 6:7]
    t_in = s_phys[..., 7:8]
    dg = s_phys[..., 9:10]
    dgr = s_phys[..., 10:11]

    # Effective roof-level and wall-weighted air potential temperatures
    ss_shift = torch.cat([
        torch.zeros_like(ss[..., :1]),
        ss[..., :-2],
        ss[..., -2:-1] + ss[..., -1:],
    ], dim=-1)
    ss_tot = torch.clamp(torch.sum(ss_shift, dim=-1, keepdim=True), min=1.0e-6)
    pt_roof_eff = torch.sum(ss_shift * pt, dim=-1, keepdim=True) / ss_tot
    pb_tot = torch.clamp(pb_sum, min=1.0e-6)
    pt_wall_eff = torch.sum(pb * pt, dim=-1, keepdim=True) / pb_tot

    dt_road = (t_road_s - pt0) / 20.0
    dt_roof = (t_roof_s - pt_roof_eff) / 20.0
    dt_wall = (t_wall_s - pt_wall_eff) / 20.0
    dt_win = (t_win - pt_wall_eff) / 20.0
    dt_road_cond = (t_road_s - t_road_d) / 20.0
    dt_wall_cond = (t_wall_s - t_wall_i) / 20.0

    # 4. Thermostat deadband margins & HVAC capacity scaling
    cool_margin = F.relu(t_in - (targ + gap)) / 5.0
    heat_margin = F.relu((targ - gap) - t_in) / 5.0
    tin_m_targ = (t_in - targ) / 10.0
    ac_cap = (plan_f * pb_sum * ac_frac * sw_cond / cop) / 2.0
    wetness = 0.5 * (dg + dgr)

    # 5. Radiative forcing anchors
    sw_abs_est = sw_tot * (1.0 - (street_f * albg + plan_f * albr)) / 1000.0
    lw_net_est = (glw - emiss * SIGMA_SB * torch.pow(t_road_s, 4)) / 200.0

    feats = torch.cat([
        h_mean / 50.0, pb_sum / 15.0, aspect,
        pt_grad, spd0, spd4, spd14, sw_norm, pt0_m_targ, pt0_m_tglend, q_def,
        dt_road, dt_roof, dt_wall, dt_win, dt_road_cond, dt_wall_cond,
        cool_margin, heat_margin, tin_m_targ, ac_cap, wetness,
        sw_abs_est, lw_net_est,
    ], dim=-1)
    return feats


class PhysicsHybridModel(nn.Module):
    """
    Candidate C (Options 2 + 3 + 4): Physics-Hybrid Reduced-State Emulator.

    Combines:
      - 24 derived translation-invariant physics features (temperature differences,
        thermostat deadband margins, H/W aspect ratio, HVAC capacity scaling)
      - Explicit 11-variable physical state (9 neural thermal/humidity states +
        exact analytical water-film conservation for dg and dgr)
      - Exact analytical WRF convective & evaporative physics (Jurges wall/window,
        Louis 1979 road/roof sensible + latent evaporation, natural ventilation)
      - Small learned sub-grid residual corrections + energy-consistent grdflx_urb
      - Hard physical invariants (nighttime zero rs_abs, exact AC-off & level masks,
        exact Stefan-Boltzmann ts_urb closure)

    100% compatible with the canonical (D_STATIC=61, D_DYN=86, D_OUT=52, D_STATE=11)
    schema and directly exportable to pure Fortran 90 with < 5e-5 parity.
    """

    def __init__(self, y_mean, y_std, state_mean, state_std, hidden_dim=128,
                 delta_scale=0.20, dt=DT_URB_DEFAULT):
        super().__init__()
        self.arch_name = "physics_hybrid"
        self.hidden_dim = int(hidden_dim)
        self.delta_scale = float(delta_scale)
        self.dt = float(dt)

        self.register_buffer("y_mean", torch.as_tensor(y_mean, dtype=torch.float32))
        self.register_buffer("y_std", torch.as_tensor(y_std, dtype=torch.float32))
        self.register_buffer("state_mean", torch.as_tensor(state_mean, dtype=torch.float32))
        self.register_buffer("state_std", torch.as_tensor(state_std, dtype=torch.float32))

        in_dim = D_STATIC + D_DYN + D_STATE + D_PHYS_FEAT
        self.fc_in = nn.Linear(in_dim, self.hidden_dim)
        self.fc_res1 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc_res2 = nn.Linear(self.hidden_dim, self.hidden_dim)

        # Predicts 9 thermal/humidity state increments (dg/dgr evolve analytically!)
        self.fc_state = nn.Linear(self.hidden_dim, 9)
        # Predicts residual tendencies + radiative/AC heads:
        # [db_t(15), db_q(15), raw_bac(15), raw_rs(1), raw_rl_res(1), raw_g_res(1), raw_cm(1)] = 49
        self.fc_out = nn.Linear(self.hidden_dim, 3 * NZ_CANOPY + 4)
        self.init_state_net = nn.Linear(D_STATIC + D_DYN, D_STATE)

        # Initialize residual projections small so epoch 0 starts near exact analytical physics
        nn.init.normal_(self.fc_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc_out.bias)

    @staticmethod
    def clamp_physical_state(s_phys):
        temps = torch.clamp(s_phys[..., :8], min=200.0, max=380.0)
        q_in = torch.clamp(s_phys[..., 8:9], min=0.0, max=0.06)
        water = torch.clamp(s_phys[..., 9:11], min=0.0, max=1.0)
        return torch.cat([temps, q_in, water], dim=-1)

    def initial_state(self, x_static_norm, x_dyn0_norm):
        s_norm = self.init_state_net(torch.cat([x_static_norm, x_dyn0_norm], dim=-1))
        s_phys = s_norm * self.state_std + self.state_mean
        return self.clamp_physical_state(s_phys)

    def step_cell(self, x_static_norm, x_dyn_norm, s_phys_prev, x_static_raw, x_dyn_raw):
        cp_u = 1004.0
        latent = 2.45e+06
        rcp_u = 287.0 / cp_u
        dt = self.dt

        # 1. Neural backbone with 24 translation-invariant physics features
        s_norm = (s_phys_prev - self.state_mean) / self.state_std
        phys_feat = compute_physics_features_torch(x_static_raw, x_dyn_raw, s_phys_prev)
        inp = torch.cat([x_static_norm, x_dyn_norm, s_norm, phys_feat], dim=-1)

        z = F.silu(self.fc_in(inp))
        z = z + F.silu(self.fc_res1(z))
        z = z + F.silu(self.fc_res2(z))

        # 2. Update 9 physical thermal/humidity state variables
        ds9_norm = self.delta_scale * torch.tanh(self.fc_state(z))
        s9_next = s_phys_prev[..., :9] + ds9_norm * self.state_std[:9]
        temps_next = torch.clamp(s9_next[..., :8], min=200.0, max=380.0)
        qin_next = torch.clamp(s9_next[..., 8:9], min=0.0, max=0.06)

        t_road_s = temps_next[..., 0:1]
        t_roof_s = temps_next[..., 2:3]
        t_wall_s = temps_next[..., 4:5]
        t_win = temps_next[..., 6:7]
        t_in = temps_next[..., 7:8]

        # 3. Extract raw physical geometry & meteorology
        bs = x_static_raw[..., IDX_STATIC_B:IDX_STATIC_B + 1]
        ws = x_static_raw[..., IDX_STATIC_W:IDX_STATIC_W + 1]
        plan_f = x_static_raw[..., IDX_STATIC_PLAN_FRAC:IDX_STATIC_PLAN_FRAC + 1]
        street_f = x_static_raw[..., IDX_STATIC_STREET_FRAC:IDX_STATIC_STREET_FRAC + 1]
        z0r = x_static_raw[..., IDX_STATIC_Z0R:IDX_STATIC_Z0R + 1]
        z0g = x_static_raw[..., IDX_STATIC_Z0G:IDX_STATIC_Z0G + 1]
        ss = x_static_raw[..., SLICE_STATIC_SS]
        pb = x_static_raw[..., SLICE_STATIC_PB]
        epsr = torch.clamp(x_static_raw[..., IDX_STATIC_EPSR:IDX_STATIC_EPSR + 1], min=0.5, max=1.0)
        epsb = torch.clamp(x_static_raw[..., IDX_STATIC_EPSB:IDX_STATIC_EPSB + 1], min=0.5, max=1.0)
        epsg = torch.clamp(x_static_raw[..., IDX_STATIC_EPSG:IDX_STATIC_EPSG + 1], min=0.5, max=1.0)
        emiss = (epsr + epsb + epsg) / 3.0
        pwin = x_static_raw[..., IDX_STATIC_PWIN:IDX_STATIC_PWIN + 1]
        beta = x_static_raw[..., IDX_STATIC_BETA:IDX_STATIC_BETA + 1]
        ac_frac = torch.clamp(x_static_raw[..., IDX_STATIC_AC_FRAC:IDX_STATIC_AC_FRAC + 1], min=0.0, max=1.0)
        ac_enabled = (
            (x_static_raw[..., IDX_STATIC_SW_COND:IDX_STATIC_SW_COND + 1] > 0.5)
            & (ac_frac > 1.0e-8)
        ).to(z.dtype)
        ac_gate = ac_enabled * ac_frac

        u = x_dyn_raw[..., SLICE_DYN_U]
        v = x_dyn_raw[..., SLICE_DYN_V]
        pt = x_dyn_raw[..., SLICE_DYN_PT]
        q = x_dyn_raw[..., SLICE_DYN_Q]
        rho = torch.clamp(x_dyn_raw[..., SLICE_DYN_RHO], min=0.5)
        p_sfc = torch.clamp(x_dyn_raw[..., IDX_DYN_P_SFC:IDX_DYN_P_SFC + 1], min=50000.0)
        sw_tot = torch.clamp(
            x_dyn_raw[..., IDX_DYN_SWDDIR:IDX_DYN_SWDDIR + 1]
            + x_dyn_raw[..., IDX_DYN_SWDDIF:IDX_DYN_SWDDIF + 1],
            min=0.0,
        )
        glw = x_dyn_raw[..., IDX_DYN_GLW:IDX_DYN_GLW + 1]
        rainbl = torch.clamp(x_dyn_raw[..., IDX_DYN_RAINBL:IDX_DYN_RAINBL + 1], min=0.0)

        # Canonical vertical hydrostatic pressure & Exner
        z_mid = (torch.arange(NZ_CANOPY, dtype=z.dtype, device=z.device) + 0.5) * DZ_U
        p_lvl = p_sfc * torch.exp(-z_mid / 8400.0)
        exner = torch.pow(p_lvl / 1.0e5, rcp_u)
        vl = torch.clamp(1.0 - pb * plan_f, min=0.05)

        # Exact canopy masks
        ones_0 = torch.ones_like(pb[..., :1])
        ss_shift = torch.cat([
            torch.zeros_like(ss[..., :1]),
            ss[..., :-2],
            ss[..., -2:-1] + ss[..., -1:],
        ], dim=-1)
        mask_tq = torch.cat([
            ones_0,
            torch.maximum((pb[..., 1:] > 0.0).to(z.dtype), (ss[..., :-1] > 0.0).to(z.dtype)),
        ], dim=-1)
        mask_ac = (pb > 0.0).to(z.dtype) * ac_enabled

        # 4. Exact Analytical Jurges Wall + Window Convective Tendency
        vett = torch.sqrt(u * u + v * v + 1.0e-8)
        v_fps = vett / 0.3048
        hc_w_lo = 5.678 * (1.09 + 0.23 * v_fps)
        hc_w_hi = 5.678 * 0.53 * torch.pow(torch.clamp(v_fps, min=0.1), 0.78)
        hc_wall = torch.minimum(torch.where(vett < 4.88, hc_w_lo, hc_w_hi), rho * cp_u / dt)

        hc_g_lo = 5.678 * (0.99 + 0.21 * v_fps)
        hc_g_hi = 5.678 * 0.50 * torch.pow(torch.clamp(v_fps, min=0.1), 0.78)
        hc_win = torch.minimum(torch.where(vett < 4.88, hc_g_lo, hc_g_hi), rho * cp_u / dt)

        wall_geom = 2.0 * pb / (torch.clamp(ws + bs, min=1.0) * vl * rho * cp_u)
        pt_wall = t_wall_s / exner
        pt_win = t_win / exner
        bt_wall = wall_geom * (
            (1.0 - pwin) * hc_wall * (pt_wall - pt)
            + pwin * hc_win * (pt_win - pt)
        )

        # 5. Exact Analytical Louis (1979) Road Flux + Road Water-Film Conservation (iz = 0)
        sf_road, lf_road_pot = _louis_flux_torch(
            DZ_U, z0g, u[..., 0:1], v[..., 0:1], pt[..., 0:1],
            t_road_s / exner[..., 0:1], q[..., 0:1], rho[..., 0:1], p_lvl[..., 0:1],
        )
        dg_avail = torch.clamp(s_phys_prev[..., 9:10] + rainbl, min=0.0, max=1.0)
        lf_road = torch.where(
            (dg_avail > 0.0) & (lf_road_pot < 0.0),
            torch.maximum(dg_avail * lf_road_pot, -dg_avail * latent / dt),
            torch.zeros_like(lf_road_pot),
        )
        dg_next = torch.clamp(dg_avail + (lf_road * dt) / latent, min=0.0, max=1.0)

        fact_road = street_f / (vl[..., 0:1] * DZ_U)
        bt_road_0 = (-sf_road / (rho[..., 0:1] * cp_u)) * fact_road
        bq_road_0 = (-lf_road / (rho[..., 0:1] * latent)) * fact_road
        zeros_rest = torch.zeros_like(pt[..., 1:])
        bt_road = torch.cat([bt_road_0, zeros_rest], dim=-1)
        bq_road = torch.cat([bq_road_0, zeros_rest], dim=-1)

        # 6. Exact Analytical Louis (1979) Roof Flux + Roof Water-Film Conservation (all roof levels)
        sf_roof, lf_roof_pot = _louis_flux_torch(
            DZ_U, z0r, u, v, pt, t_roof_s / exner, q, rho, p_lvl
        )
        dgr_avail = torch.clamp(s_phys_prev[..., 10:11] + rainbl, min=0.0, max=1.0)
        lf_roof = torch.where(
            (dgr_avail > 0.0) & (lf_roof_pot < 0.0),
            torch.maximum(dgr_avail * lf_roof_pot, -dgr_avail * latent / dt),
            torch.zeros_like(lf_roof_pot),
        )
        lfr_mean = torch.sum(ss_shift * lf_roof, dim=-1, keepdim=True)
        dgr_next = torch.clamp(dgr_avail + (lfr_mean * dt) / latent, min=0.0, max=1.0)

        fact_roof = ss_shift * plan_f / (vl * DZ_U)
        bt_roof = (-sf_roof / (rho * cp_u)) * fact_roof
        bq_roof = (-lf_roof / (rho * latent)) * fact_roof

        # 7. Exact Analytical Natural Ventilation Tendencies
        vent_rate = 0.5 * pb * plan_f * (1.0 - beta) / (3600.0 * vl)
        bt_vent = -vent_rate * (pt * exner - t_in)
        bq_vent = -vent_rate * (q - qin_next)

        # 8. Learned Residuals + AC + Radiative Heads
        raw = self.fc_out(z)
        db_t_res = raw[..., 0:NZ_CANOPY] * self.y_std[SLICE_OUT_BT]
        db_q_res = raw[..., NZ_CANOPY:2 * NZ_CANOPY] * self.y_std[SLICE_OUT_BQ]
        b_ac = smooth_pos(raw[..., 2 * NZ_CANOPY:3 * NZ_CANOPY]) * self.y_std[SLICE_OUT_BAC] * mask_ac

        b_t = (bt_wall + bt_roof + bt_road + bt_vent + b_ac + db_t_res) * mask_tq
        b_q = (bq_roof + bq_road + bq_vent + db_q_res) * mask_tq

        # Shortwave absorbed (strictly [0, sw_tot] and 0 at night)
        day_mask = (sw_tot > 1.0e-6).to(z.dtype)
        rs_abs = sw_tot * torch.sigmoid(raw[..., 3 * NZ_CANOPY:3 * NZ_CANOPY + 1]) * day_mask

        # Longwave upward anchored to physical skin temperatures^4 + exact Stefan-Boltzmann ts_urb
        t_eff_rad = street_f * t_road_s + plan_f * (0.5 * t_roof_s + 0.5 * t_wall_s)
        rl_anchor = emiss * SIGMA_SB * torch.pow(t_eff_rad, 4)
        rl_lin = rl_anchor + raw[..., 3 * NZ_CANOPY + 1:3 * NZ_CANOPY + 2] * 50.0
        rl_up = 50.0 + 50.0 * smooth_pos((rl_lin - 50.0) / 50.0)
        ts_urb = torch.pow(rl_up / (emiss * SIGMA_SB), 0.25)

        # Energy-consistent urban storage flux grdflx_urb
        vol_wt = rho * vl * DZ_U
        h_surf_anal = torch.sum((bt_wall + bt_roof + bt_road) * vol_wt * cp_u, dim=-1, keepdim=True)
        le_surf_anal = torch.sum((bq_roof + bq_road) * vol_wt * latent, dim=-1, keepdim=True)
        g_anal = rs_abs + glw - rl_up - h_surf_anal - le_surf_anal
        grdflx = g_anal + raw[..., 3 * NZ_CANOPY + 2:3 * NZ_CANOPY + 3] * 100.0

        # Non-negative HVAC electricity (masked by SW_COND & ac_frac)
        cm_ac = smooth_pos(raw[..., 3 * NZ_CANOPY + 3:3 * NZ_CANOPY + 4]) * self.y_std[IDX_OUT_CM_AC] * ac_enabled

        y_phys = torch.cat([b_t, b_q, b_ac, rs_abs, rl_up, grdflx, ts_urb, cm_ac, t_in, qin_next], dim=-1)
        s_phys_next = torch.cat([temps_next, qin_next, dg_next, dgr_next], dim=-1)
        return y_phys, s_phys_next

    def forward_sequence(self, x_static_norm, x_dyn_norm, x_static_raw, x_dyn_raw,
                         s0_phys=None, state_noise_std=0.0):
        T = x_dyn_norm.shape[1]
        s = self.initial_state(x_static_norm, x_dyn_norm[:, 0]) if s0_phys is None else s0_phys

        y_outs = []
        s_outs = []
        for t in range(T):
            if self.training and state_noise_std > 0.0:
                # Only perturb thermal/humidity states; keep analytical water film exact
                noise = torch.zeros_like(s)
                noise[..., :9] = state_noise_std * self.state_std[:9] * torch.randn_like(s[..., :9])
                s = self.clamp_physical_state(s + noise)
            y_t, s = self.step_cell(x_static_norm, x_dyn_norm[:, t], s, x_static_raw, x_dyn_raw[:, t])
            y_outs.append(y_t)
            s_outs.append(s)
        return torch.stack(y_outs, dim=1), torch.stack(s_outs, dim=1)


def _project_zero_col_integral(r_raw, mask, vol_wt):
    """
    Option B: Projects raw per-level residuals onto the zero column-integral subspace:
      sum_k (r_proj_k * mask_k * vol_wt_k) == 0.0
    so residuals can redistribute fluxes vertically without creating or destroying net energy/moisture.
    """
    w = mask * vol_wt
    w_sum = torch.clamp(torch.sum(w, dim=-1, keepdim=True), min=1.0e-6)
    r_mean = torch.sum(r_raw * w, dim=-1, keepdim=True) / w_sum
    return mask * (r_raw - r_mean)


def _solve_rc_2node_delta_torch(ts_n, td_n, t_ref, q_ext, c_s, c_d, u_sd, u_back, dt, h_ext=0.0):
    """
    Option D2: Unconditionally stable 2-node Backward Euler RC conduction solve
    in incremental delta form (eliminates float32 cancellation on C * dT / dt):
      (c_s/dt + u_sd + h_ext)*dx_s - u_sd*dx_d = q_ext - u_sd*(ts_n - td_n)
      -u_sd*dx_s + (c_d/dt + u_sd + u_back)*dx_d = u_sd*(ts_n - td_n) - u_back*(td_n - t_ref)

    When h_ext > 0 (Robin Predictor), exterior flux linearized damping stabilizes thin skins.
    When h_ext == 0 (Conserving Corrector), exact (c_s*dx_s/dt + c_d*dx_d/dt) == q_ext - q_back holds.
    """
    inv_dt = 1.0 / dt
    a11 = c_s * inv_dt + u_sd + h_ext
    a22 = c_d * inv_dt + u_sd + u_back
    det = torch.clamp(a11 * a22 - u_sd * u_sd, min=1.0e-8)

    r1 = q_ext - u_sd * (ts_n - td_n)
    r2 = u_sd * (ts_n - td_n) - u_back * (td_n - t_ref)

    dx_s0 = (a22 * r1 + u_sd * r2) / det
    dx_d0 = (a11 * r2 + u_sd * r1) / det

    sens_s = (u_sd * u_back) / det
    sens_d = (a11 * u_back) / det
    u_eff = u_back * (1.0 - sens_d)
    return dx_s0, dx_d0, sens_s, sens_d, u_eff


class ConservingPhysicsHybridModel(nn.Module):
    """
    Full First-Law Energy- & Mass-Conserving Physics-Hybrid Emulator.

    Enforces to float32 machine precision at every timestep:
      - Option A: Exact canopy surface energy closure (R_net - G_urb - H_surf - LE_surf == 0)
      - Option B: Exact zero-net-creation vertical redistribution on db_t_res, db_q_res
      - Option C: Exact HVAC First Law / COP conservation (cm_ac = H_ac/(COP+1) + C_heat + C_dehum)
      - Option D1 (use_envelope_rc=True): Softmax conservative SW & LW radiative partitioning
      - Option D2 (use_envelope_rc=True): Unconditionally stable 2-node Backward Euler RC
                  solid-fabric conduction (road, roof, wall) conserving G_urb identically
      - Option D3 (use_indoor_ode=True): Coupled Backward Euler indoor air energy & moisture ODE
                  with exact outdoor<->indoor ventilation reciprocity & internal loads

    100% compatible with (D_STATIC=61, D_DYN=86, D_OUT=52, D_STATE=11), WRF PBLColumn1D,
    and Pure-Fortran 90 export with < 5e-5 binary parity.
    """

    def __init__(
        self,
        y_mean,
        y_std,
        state_mean,
        state_std,
        hidden_dim=128,
        delta_scale=0.20,
        dt=DT_URB_DEFAULT,
        use_indoor_ode=True,
        use_envelope_rc=True,
        use_analytical_hvac=False,
        rc_v3_bounds=False,
        uncapped_wall_hc=False,
        use_ac_latent_exhaust=False,
        rc_v4_bounds=False,
        use_2d_radiosity=False,
        implicit_wall_corrector=False,
    ):
        super().__init__()
        self.arch_name = "conserving_physics_hybrid"
        self.hidden_dim = int(hidden_dim)
        self.delta_scale = float(delta_scale)
        self.dt = float(dt)
        self.use_indoor_ode = bool(use_indoor_ode)
        self.use_envelope_rc = bool(use_envelope_rc)
        self.use_analytical_hvac = bool(use_analytical_hvac)
        self.rc_v3_bounds = bool(rc_v3_bounds)
        self.uncapped_wall_hc = bool(uncapped_wall_hc)
        self.use_ac_latent_exhaust = bool(use_ac_latent_exhaust)
        self.rc_v4_bounds = bool(rc_v4_bounds)
        self.use_2d_radiosity = bool(use_2d_radiosity)
        self.implicit_wall_corrector = bool(implicit_wall_corrector)

        self.register_buffer("y_mean", torch.as_tensor(y_mean, dtype=torch.float32))
        self.register_buffer("y_std", torch.as_tensor(y_std, dtype=torch.float32))
        self.register_buffer("state_mean", torch.as_tensor(state_mean, dtype=torch.float32))
        self.register_buffer("state_std", torch.as_tensor(state_std, dtype=torch.float32))

        in_dim = D_STATIC + D_DYN + D_STATE + D_PHYS_FEAT
        self.fc_in = nn.Linear(in_dim, self.hidden_dim)
        self.fc_res1 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc_res2 = nn.Linear(self.hidden_dim, self.hidden_dim)

        # Neural state updates (used for window T_win, and fallback when D2/D3 flags are False)
        self.fc_state = nn.Linear(self.hidden_dim, 9)
        # Canopy + HVAC outputs: [db_t(15), db_q(15), raw_bac(15), raw_rs(1), raw_rl_res(1),
        #                         raw_cm_heat(1), raw_cm_dehum(1)] = 49
        self.fc_out = nn.Linear(self.hidden_dim, 3 * NZ_CANOPY + 4)
        # Envelope D1(4-way SW + 3-way LW)/D2/D3 effective physical parameters head (22 params):
        #   sw_part(4), lw_part(3), rc_road(4), rc_roof(4), rc_wall(4), u_win(1), int_scale(1), gamma_furn(1)
        self.fc_env = nn.Linear(self.hidden_dim, 22)
        self.init_state_net = nn.Linear(D_STATIC + D_DYN, D_STATE)

        nn.init.normal_(self.fc_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc_out.bias)
        nn.init.normal_(self.fc_env.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc_env.bias)

    @staticmethod
    def clamp_physical_state(s_phys):
        temps = torch.clamp(s_phys[..., :8], min=150.0, max=450.0)
        q_in = torch.clamp(s_phys[..., 8:9], min=1.0e-6, max=0.06)
        water = torch.clamp(s_phys[..., 9:11], min=0.0, max=1.0)
        return torch.cat([temps, q_in, water], dim=-1)

    def initial_state(self, x_static_norm, x_dyn0_norm):
        s_norm = self.init_state_net(torch.cat([x_static_norm, x_dyn0_norm], dim=-1))
        s_phys = s_norm * self.state_std + self.state_mean
        return self.clamp_physical_state(s_phys)

    def step_cell_with_budgets(self, x_static_norm, x_dyn_norm, s_phys_prev, x_static_raw, x_dyn_raw):
        """
        Advances one step and returns (y_phys, s_phys_next, budgets) where `budgets`
        contains exact First-Law decomposition tensors for training diagnostics and tests.
        """
        cp_u = 1004.0
        latent = 2.45e+06
        rcp_u = 287.0 / cp_u
        dt = self.dt

        # 1. Shared MLP trunk with 24 translation-invariant physics features
        s_norm = (s_phys_prev - self.state_mean) / self.state_std
        phys_feat = compute_physics_features_torch(x_static_raw, x_dyn_raw, s_phys_prev)
        inp = torch.cat([x_static_norm, x_dyn_norm, s_norm, phys_feat], dim=-1)

        z = F.silu(self.fc_in(inp))
        z = z + F.silu(self.fc_res1(z))
        z = z + F.silu(self.fc_res2(z))

        raw_s = self.delta_scale * torch.tanh(self.fc_state(z)) * self.state_std[:9]
        raw = self.fc_out(z)
        env_raw = self.fc_env(z)

        # 2. Extract raw urban geometry, thermal material props, and forcing
        bs = x_static_raw[..., IDX_STATIC_B:IDX_STATIC_B + 1]
        ws = x_static_raw[..., IDX_STATIC_W:IDX_STATIC_W + 1]
        plan_f = x_static_raw[..., IDX_STATIC_PLAN_FRAC:IDX_STATIC_PLAN_FRAC + 1]
        street_f = x_static_raw[..., IDX_STATIC_STREET_FRAC:IDX_STATIC_STREET_FRAC + 1]
        z0r = x_static_raw[..., IDX_STATIC_Z0R:IDX_STATIC_Z0R + 1]
        z0g = x_static_raw[..., IDX_STATIC_Z0G:IDX_STATIC_Z0G + 1]
        ss = x_static_raw[..., SLICE_STATIC_SS]
        pb = x_static_raw[..., SLICE_STATIC_PB]
        capr = torch.clamp(x_static_raw[..., IDX_STATIC_CAPR:IDX_STATIC_CAPR + 1], min=1.0e5)
        capb = torch.clamp(x_static_raw[..., IDX_STATIC_CAPB:IDX_STATIC_CAPB + 1], min=1.0e5)
        capg = torch.clamp(x_static_raw[..., IDX_STATIC_CAPG:IDX_STATIC_CAPG + 1], min=1.0e5)
        aksr = torch.clamp(x_static_raw[..., IDX_STATIC_AKSR:IDX_STATIC_AKSR + 1], min=0.05)
        aksb = torch.clamp(x_static_raw[..., IDX_STATIC_AKSB:IDX_STATIC_AKSB + 1], min=0.05)
        aksg = torch.clamp(x_static_raw[..., IDX_STATIC_AKSG:IDX_STATIC_AKSG + 1], min=0.05)
        albr = torch.clamp(x_static_raw[..., IDX_STATIC_ALBR:IDX_STATIC_ALBR + 1], min=0.01, max=0.95)
        albb = torch.clamp(x_static_raw[..., IDX_STATIC_ALBB:IDX_STATIC_ALBB + 1], min=0.01, max=0.95)
        albg = torch.clamp(x_static_raw[..., IDX_STATIC_ALBG:IDX_STATIC_ALBG + 1], min=0.01, max=0.95)
        epsr = torch.clamp(x_static_raw[..., IDX_STATIC_EPSR:IDX_STATIC_EPSR + 1], min=0.5, max=1.0)
        epsb = torch.clamp(x_static_raw[..., IDX_STATIC_EPSB:IDX_STATIC_EPSB + 1], min=0.5, max=1.0)
        epsg = torch.clamp(x_static_raw[..., IDX_STATIC_EPSG:IDX_STATIC_EPSG + 1], min=0.5, max=1.0)
        emiss = (epsr + epsb + epsg) / 3.0
        tglend = x_static_raw[..., IDX_STATIC_TGLEND:IDX_STATIC_TGLEND + 1]
        pwin = x_static_raw[..., IDX_STATIC_PWIN:IDX_STATIC_PWIN + 1]
        beta = x_static_raw[..., IDX_STATIC_BETA:IDX_STATIC_BETA + 1]
        cop = torch.clamp(x_static_raw[..., IDX_STATIC_COP:IDX_STATIC_COP + 1], min=1.0)
        targ = x_static_raw[..., IDX_STATIC_TARGTEMP:IDX_STATIC_TARGTEMP + 1]
        gap = x_static_raw[..., IDX_STATIC_GAPTEMP:IDX_STATIC_GAPTEMP + 1]
        perflo = torch.clamp(x_static_raw[..., IDX_STATIC_PERFLO:IDX_STATIC_PERFLO + 1], min=0.0)
        hsequip_sf = torch.clamp(x_static_raw[..., IDX_STATIC_HSEQUIP_SF:IDX_STATIC_HSEQUIP_SF + 1], min=0.0)
        ac_frac = torch.clamp(x_static_raw[..., IDX_STATIC_AC_FRAC:IDX_STATIC_AC_FRAC + 1], min=0.0, max=1.0)
        ac_enabled = (
            (x_static_raw[..., IDX_STATIC_SW_COND:IDX_STATIC_SW_COND + 1] > 0.5)
            & (ac_frac > 1.0e-8)
        ).to(z.dtype)
        ac_gate = ac_enabled * ac_frac

        u = x_dyn_raw[..., SLICE_DYN_U]
        v = x_dyn_raw[..., SLICE_DYN_V]
        pt = x_dyn_raw[..., SLICE_DYN_PT]
        q = x_dyn_raw[..., SLICE_DYN_Q]
        rho = torch.clamp(x_dyn_raw[..., SLICE_DYN_RHO], min=0.5)
        p_sfc = torch.clamp(x_dyn_raw[..., IDX_DYN_P_SFC:IDX_DYN_P_SFC + 1], min=50000.0)
        swddir = torch.clamp(x_dyn_raw[..., IDX_DYN_SWDDIR:IDX_DYN_SWDDIR + 1], min=0.0)
        swddif = torch.clamp(x_dyn_raw[..., IDX_DYN_SWDDIF:IDX_DYN_SWDDIF + 1], min=0.0)
        sw_tot = torch.clamp(swddir + swddif, min=0.0)
        glw = x_dyn_raw[..., IDX_DYN_GLW:IDX_DYN_GLW + 1]
        cos_z = torch.clamp(x_dyn_raw[..., IDX_DYN_COS_ZEN:IDX_DYN_COS_ZEN + 1], min=0.0, max=1.0)
        hsequip_mult = torch.clamp(x_dyn_raw[..., IDX_DYN_HSEQUIP:IDX_DYN_HSEQUIP + 1], min=0.0)
        rainbl = torch.clamp(x_dyn_raw[..., IDX_DYN_RAINBL:IDX_DYN_RAINBL + 1], min=0.0)

        z_mid = (torch.arange(NZ_CANOPY, dtype=z.dtype, device=z.device) + 0.5) * DZ_U
        p_lvl = p_sfc * torch.exp(-z_mid / 8400.0)
        exner = torch.pow(p_lvl / 1.0e5, rcp_u)
        vl = torch.clamp(1.0 - pb * plan_f, min=0.05)
        vol_wt = rho * vl * DZ_U

        ones_0 = torch.ones_like(pb[..., :1])
        ss_shift = torch.cat([
            torch.zeros_like(ss[..., :1]),
            ss[..., :-2],
            ss[..., -2:-1] + ss[..., -1:],
        ], dim=-1)
        mask_tq = torch.cat([
            ones_0,
            torch.maximum((pb[..., 1:] > 0.0).to(z.dtype), (ss[..., :-1] > 0.0).to(z.dtype)),
        ], dim=-1)
        mask_ac = (pb > 0.0).to(z.dtype) * ac_enabled

        # Previous thermal/humidity states
        t_road_s_n = s_phys_prev[..., 0:1]
        t_road_d_n = s_phys_prev[..., 1:2]
        t_roof_s_n = s_phys_prev[..., 2:3]
        t_roof_d_n = s_phys_prev[..., 3:4]
        t_wall_s_n = s_phys_prev[..., 4:5]
        t_wall_i_n = s_phys_prev[..., 5:6]
        t_win_next = torch.clamp(s_phys_prev[..., 6:7] + raw_s[..., 6:7], min=150.0, max=450.0)
        t_in_n = s_phys_prev[..., 7:8]
        q_in_n = s_phys_prev[..., 8:9]

        # 3. Extract precomputed geometry, Jurges coefs, water films, AC/B residuals, and D1/D2/D3 params
        vett = torch.sqrt(u * u + v * v + 1.0e-8)
        v_fps = vett / 0.3048
        hc_w_lo = 5.678 * (1.09 + 0.23 * v_fps)
        hc_w_hi = 5.678 * 0.53 * torch.pow(torch.clamp(v_fps, min=0.1), 0.78)
        hc_wall = torch.where(vett < 4.88, hc_w_lo, hc_w_hi)
        if not self.uncapped_wall_hc:
            hc_wall = torch.minimum(hc_wall, rho * cp_u / dt)

        hc_g_lo = 5.678 * (0.99 + 0.21 * v_fps)
        hc_g_hi = 5.678 * 0.50 * torch.pow(torch.clamp(v_fps, min=0.1), 0.78)
        hc_win = torch.where(vett < 4.88, hc_g_lo, hc_g_hi)
        if not self.uncapped_wall_hc:
            hc_win = torch.minimum(hc_win, rho * cp_u / dt)

        wall_geom = 2.0 * pb / (torch.clamp(ws + bs, min=1.0) * vl * rho * cp_u)
        fact_road = street_f / (vl[..., 0:1] * DZ_U)
        fact_roof = ss_shift * plan_f / (vl * DZ_U)
        zeros_rest = torch.zeros_like(pt[..., 1:])
        dg_avail = torch.clamp(s_phys_prev[..., 9:10] + rainbl, min=0.0, max=1.0)
        dgr_avail = torch.clamp(s_phys_prev[..., 10:11] + rainbl, min=0.0, max=1.0)

        # Option B: Zero-Column-Integral Vertical Tendency Redistribution
        db_t_res = _project_zero_col_integral(raw[..., 0:NZ_CANOPY] * self.y_std[SLICE_OUT_BT], mask_tq, vol_wt)
        db_q_res = _project_zero_col_integral(raw[..., NZ_CANOPY:2 * NZ_CANOPY] * self.y_std[SLICE_OUT_BQ], mask_tq, vol_wt)

        # Option C: Exact HVAC First Law / COP Conservation (neural in v2; analytical thermostat in v3)
        if not self.use_analytical_hvac:
            b_ac = smooth_pos(raw[..., 2 * NZ_CANOPY:3 * NZ_CANOPY]) * self.y_std[SLICE_OUT_BAC] * mask_ac
            h_ac_out = torch.sum(b_ac * vol_wt * cp_u, dim=-1, keepdim=True)
            c_ac_cool_base = h_ac_out / (cop + 1.0)
            q_cool_room = (cop / (cop + 1.0)) * h_ac_out

            g_heat = torch.sigmoid(((targ - gap + 1.0) - t_in_n) / 1.0)
            g_cool = torch.sigmoid((t_in_n - (targ + gap - 1.0)) / 1.0)
            c_ac_heat = smooth_pos(raw[..., 3 * NZ_CANOPY + 2:3 * NZ_CANOPY + 3]) * self.y_std[IDX_OUT_CM_AC] * ac_enabled * g_heat
            q_heat_room = c_ac_heat
            c_ac_dehum = smooth_pos(raw[..., 3 * NZ_CANOPY + 3:3 * NZ_CANOPY + 4]) * 2.0 * ac_enabled * g_cool
            m_dehum = cop * c_ac_dehum
            cm_ac = c_ac_cool_base + c_ac_dehum + c_ac_heat
        else:
            t_hi = targ + gap
            t_lo = targ - gap
            t_target_cool = torch.maximum(t_hi, t_in_n - 0.001 * dt)
            t_target_heat = torch.minimum(t_lo, t_in_n + 0.001 * dt)
            q_target_dry = torch.maximum(torch.full_like(q_in_n, 0.010), q_in_n - 1.0e-6 * dt)

        pb_sum = torch.clamp(torch.sum(pb, dim=-1, keepdim=True), min=0.2)
        wall_area_f = torch.clamp(2.0 * pb_sum * DZ_U / torch.clamp(ws + bs, min=1.0), min=0.05)

        day_mask = (sw_tot > 1.0e-6).to(z.dtype)
        w_lw = F.softmax(env_raw[..., 4:7], dim=-1)

        if self.use_2d_radiosity:
            # Closed-form 2D Effective Canyon Radiosity (SW + LW, exact multiple reflections)
            albwin = 0.1426
            emwin = 0.9
            albw_eff = (1.0 - pwin) * albb + pwin * albwin
            emw_eff = (1.0 - pwin) * epsb + pwin * emwin
            rhog_lw = 1.0 - epsg
            rhow_lw = 1.0 - emw_eff

            h_can = pb_sum * DZ_U
            ws_cl = torch.clamp(ws, min=1.0)
            r_can = h_can / ws_cl
            diag_c = torch.sqrt(1.0 + r_can * r_can)
            psi_gs = diag_c - r_can
            psi_gw = 0.5 * (1.0 + r_can - diag_c)
            psi_wg = psi_gw / r_can
            psi_ww = torch.clamp(1.0 - 2.0 * psi_wg, min=0.0)

            # WRF icBEP diffuse SW sky view factors (hut_wrf = z_max + 10 m)
            z_max = torch.clamp(torch.sum((pb > 0.0).to(z.dtype), dim=-1, keepdim=True) * DZ_U, min=1.0)
            z_max = torch.maximum(z_max, h_can)
            r_sw = (z_max + 10.0) / ws_cl
            d_sw = torch.sqrt(1.0 + r_sw * r_sw)
            psi_gs_sw = d_sw - r_sw
            dz_r = (z_max + 10.0 - h_can) / ws_cl
            psi_ws_sw = torch.clamp((r_can + torch.sqrt(1.0 + dz_r * dz_r) - d_sw) / (2.0 * r_can), min=0.0)

            det_sw = torch.clamp((1.0 - albw_eff * psi_ww) - 2.0 * albg * albw_eff * psi_gw * psi_wg, min=1.0e-4)
            det_lw = torch.clamp((1.0 - rhow_lw * psi_ww) - 2.0 * rhog_lw * rhow_lw * psi_gw * psi_wg, min=1.0e-4)

            tan_z = torch.sqrt(torch.clamp(1.0 - cos_z * cos_z, min=0.0)) / torch.clamp(cos_z, min=0.05)
            fg_base = torch.clamp(1.0 - 0.63661977 * r_can * tan_z, min=0.0, max=1.0)
            fg_dir = torch.clamp(fg_base + 0.15 * torch.tanh(env_raw[..., 0:1]), min=0.0, max=1.0)
            s_g0 = fg_dir * swddir + psi_gs_sw * swddif
            s_w0 = ((1.0 - fg_dir) / (2.0 * r_can)) * swddir + psi_ws_sw * swddif
            i_g_sw = ((1.0 - albw_eff * psi_ww) * s_g0 + 2.0 * albw_eff * psi_gw * s_w0) / det_sw
            i_w_sw = (albg * psi_wg * s_g0 + s_w0) / det_sw

            m_sw_g = 1.0 + 0.04 * torch.tanh(env_raw[..., 1:2])
            m_sw_w = 1.0 + 0.04 * torch.tanh(env_raw[..., 2:3])
            f_win_in = 0.55 + 0.45 * torch.sigmoid(env_raw[..., 3:4])
            m_sw_can = 1.0 + 0.04 * torch.tanh(raw[..., 3 * NZ_CANOPY:3 * NZ_CANOPY + 1])

            sw_road_u = street_f * (1.0 - albg) * i_g_sw * m_sw_g * m_sw_can * day_mask
            sw_roof_u = plan_f * (1.0 - albr) * sw_tot * day_mask
            sw_win_tot_u = wall_area_f * pwin * (1.0 - albwin) * i_w_sw * m_sw_can * day_mask
            sw_wall_u = (
                wall_area_f * (1.0 - pwin) * (1.0 - albb) * i_w_sw * m_sw_w * m_sw_can * day_mask
                + (1.0 - f_win_in) * sw_win_tot_u
            )
            sw_win_u = f_win_in * sw_win_tot_u
            rs_sum_u = sw_road_u + sw_roof_u + sw_wall_u + sw_win_u
            sw_cap = torch.minimum(torch.ones_like(rs_sum_u), sw_tot / torch.clamp(rs_sum_u, min=1.0e-6))

            sw_road = sw_road_u * sw_cap
            sw_roof = sw_roof_u * sw_cap
            sw_wall = sw_wall_u * sw_cap
            q_sw_in = sw_win_u * sw_cap
            rs_abs = sw_road + sw_roof + sw_wall + q_sw_in

            def _lw_radiosity_2d(tg_in, tr_in, tw_in, twin_in):
                e_g = epsg * SIGMA_SB * torch.pow(tg_in, 4)
                e_r = epsr * SIGMA_SB * torch.pow(tr_in, 4)
                e_w = ((1.0 - pwin) * epsb * torch.pow(tw_in, 4) + pwin * emwin * torch.pow(twin_in, 4)) * SIGMA_SB
                b_g_lw = psi_gs * glw + 2.0 * psi_gw * e_w
                b_w_lw = psi_wg * glw + psi_wg * e_g + psi_ww * e_w
                l_g = ((1.0 - rhow_lw * psi_ww) * b_g_lw + 2.0 * rhow_lw * psi_gw * b_w_lw) / det_lw
                l_w = (rhog_lw * psi_wg * b_g_lw + b_w_lw) / det_lw
                lw_g_b = street_f * (epsg * l_g - e_g)
                lw_r_b = plan_f * (epsr * glw - e_r)
                lw_w_b = wall_area_f * (emw_eff * l_w - e_w)
                lw_b_tot = lw_g_b + lw_r_b + lw_w_b
                rl_b = glw - lw_b_tot
                rl_l = rl_b + 15.0 * torch.tanh(raw[..., 3 * NZ_CANOPY + 1:3 * NZ_CANOPY + 2])
                rl_u = 50.0 + 50.0 * smooth_pos((rl_l - 50.0) / 50.0)
                lw_del = (glw - rl_u) - lw_b_tot
                return rl_u, lw_g_b + w_lw[..., 0:1] * lw_del, lw_r_b + w_lw[..., 1:2] * lw_del, lw_w_b + w_lw[..., 2:3] * lw_del
        else:
            rs_abs = sw_tot * torch.sigmoid(raw[..., 3 * NZ_CANOPY:3 * NZ_CANOPY + 1]) * day_mask

            # D1: 4-way SW partition (road, roof, wall, window->indoor) + 3-way LW partition (road, roof, wall)
            sw_logits = torch.cat([
                env_raw[..., 0:3],
                env_raw[..., 3:4] + torch.log(torch.clamp(pwin, min=1.0e-4)),
            ], dim=-1)
            w_sw = F.softmax(sw_logits, dim=-1)
            sw_road = w_sw[..., 0:1] * rs_abs
            sw_roof = w_sw[..., 1:2] * rs_abs
            sw_wall = w_sw[..., 2:3] * rs_abs
            q_sw_in = w_sw[..., 3:4] * rs_abs

        if self.rc_v3_bounds or self.rc_v4_bounds:
            def _cap_mult(raw_v):
                return torch.exp(torch.clamp(raw_v, min=-1.5, max=1.5))

            def _cond_mult(raw_v):
                return torch.exp(torch.clamp(raw_v, min=-1.0, max=1.0))

            # Option 3 (v3/v4): Recentered wall skin (4.0 cm) & physically centered conductances
            # v4 widens u_deep_road ceiling [-1.5, 2.0] to eliminate 14.2% clamping in open LCZs
            c_s_road = torch.clamp(street_f * capg * (0.015 * _cap_mult(env_raw[..., 7:8])), min=1.5e3)
            c_d_road = torch.clamp(street_f * capg * (0.50 * _cap_mult(env_raw[..., 8:9])), min=1.0e4)
            u_sd_road = street_f * aksg * (8.0 * _cond_mult(env_raw[..., 9:10]))
            if self.rc_v4_bounds:
                u_deep_road = street_f * aksg * (4.0 * torch.exp(torch.clamp(env_raw[..., 10:11], min=-1.5, max=2.0)))
            else:
                u_deep_road = street_f * aksg * (4.0 * _cond_mult(env_raw[..., 10:11]))

            c_s_roof = torch.clamp(plan_f * capr * (0.015 * _cap_mult(env_raw[..., 11:12])), min=1.5e3)
            c_d_roof = torch.clamp(plan_f * capr * (0.25 * _cap_mult(env_raw[..., 12:13])), min=1.0e4)
            u_sd_roof = plan_f * aksr * (8.0 * _cond_mult(env_raw[..., 13:14]))
            u_in_roof = plan_f * (3.0 * _cond_mult(env_raw[..., 14:15]))

            if self.implicit_wall_corrector:
                # v5: Implicit Stage-2 wall corrector unconditionally stabilizes thin 1.5 cm wall skin & 15 cm core
                c_s_wall = torch.clamp(wall_area_f * capb * (0.015 * _cap_mult(env_raw[..., 15:16])), min=1.5e3)
                c_d_wall = torch.clamp(wall_area_f * capb * (0.15 * _cap_mult(env_raw[..., 16:17])), min=1.0e4)
            else:
                c_s_wall = torch.clamp(wall_area_f * capb * (0.040 * _cap_mult(env_raw[..., 15:16])), min=1.5e3)
                c_d_wall = torch.clamp(wall_area_f * capb * (0.22 * _cap_mult(env_raw[..., 16:17])), min=1.0e4)
            u_sd_wall = wall_area_f * aksb * (8.0 * _cond_mult(env_raw[..., 17:18]))
            u_in_wall = wall_area_f * (3.0 * _cond_mult(env_raw[..., 18:19]))

            u_win_in = wall_area_f * torch.clamp(pwin, min=0.01) * (4.0 * _cond_mult(env_raw[..., 19:20]))
        else:
            def _pos_mult(raw_v):
                return torch.exp(torch.clamp(raw_v, min=-2.5, max=2.5))

            def _skin_mult(raw_v):
                return torch.exp(torch.clamp(raw_v, min=-2.0, max=2.0))

            # Thin-skin capable RC params (v2: 2.0 mm - 11 cm skin; stable under Robin Predictor-Corrector)
            c_s_road = torch.clamp(street_f * capg * (0.015 * _skin_mult(env_raw[..., 7:8])), min=1.5e3)
            c_d_road = torch.clamp(street_f * capg * (0.50 * _pos_mult(env_raw[..., 8:9])), min=1.0e4)
            u_sd_road = street_f * aksg * (4.0 * _pos_mult(env_raw[..., 9:10]))
            u_deep_road = street_f * aksg * (2.0 * _pos_mult(env_raw[..., 10:11]))

            c_s_roof = torch.clamp(plan_f * capr * (0.015 * _skin_mult(env_raw[..., 11:12])), min=1.5e3)
            c_d_roof = torch.clamp(plan_f * capr * (0.25 * _pos_mult(env_raw[..., 12:13])), min=1.0e4)
            u_sd_roof = plan_f * aksr * (4.0 * _pos_mult(env_raw[..., 13:14]))
            u_in_roof = plan_f * (3.0 * _pos_mult(env_raw[..., 14:15]))

            c_s_wall = torch.clamp(wall_area_f * capb * (0.015 * _skin_mult(env_raw[..., 15:16])), min=1.5e3)
            c_d_wall = torch.clamp(wall_area_f * capb * (0.22 * _pos_mult(env_raw[..., 16:17])), min=1.0e4)
            u_sd_wall = wall_area_f * aksb * (4.0 * _pos_mult(env_raw[..., 17:18]))
            u_in_wall = wall_area_f * (3.0 * _pos_mult(env_raw[..., 18:19]))

            u_win_in = wall_area_f * torch.clamp(pwin, min=0.01) * (4.0 * _pos_mult(env_raw[..., 19:20]))
        int_scale = 0.5 + 1.0 * torch.sigmoid(env_raw[..., 20:21])
        gamma_furn = 1.0 + 15.0 * torch.sigmoid(env_raw[..., 21:22])

        vol_in_urb = 0.5 * plan_f * pb_sum * DZ_U
        rho_in = p_sfc / (287.0 * torch.clamp(t_in_n, min=200.0))
        c_in_urb = torch.clamp(rho_in * cp_u * vol_in_urb * gamma_furn, min=200.0)
        ql_in_urb = torch.clamp(rho_in * latent * vol_in_urb, min=1.0e5)

        vent_rate = 0.5 * pb * plan_f * (1.0 - beta) / (3600.0 * vl)
        k_vent_t = torch.sum(vent_rate * mask_tq * vol_wt * cp_u, dim=-1, keepdim=True)
        q_vent_t0 = torch.sum(vent_rate * (pt * exner - t_in_n) * mask_tq * vol_wt * cp_u, dim=-1, keepdim=True)
        k_vent_q = torch.sum(vent_rate * mask_tq * vol_wt * latent, dim=-1, keepdim=True)
        m_vent_0 = torch.sum(vent_rate * (q - q_in_n) * mask_tq * vol_wt * latent, dim=-1, keepdim=True)

        q_int_urb = (0.5 * plan_f * pb_sum) * (perflo * 160.0 + hsequip_mult * hsequip_sf) * int_scale
        m_int_urb = (0.5 * plan_f * pb_sum) * (perflo * (1.96e6 / 86400.0))

        # 4. Stage 1: Robin-Damped Predictor for T* (stabilizes 2 mm thin skins & rainy cooling)
        if self.use_envelope_rc:
            bt_wall0 = wall_geom * (
                (1.0 - pwin) * hc_wall * (t_wall_s_n / exner - pt)
                + pwin * hc_win * (t_win_next / exner - pt)
            )
            sf_road0, lf_road_pot0, hc_road0, dqv_road0 = _louis_flux_with_hc_torch(
                DZ_U, z0g, u[..., 0:1], v[..., 0:1], pt[..., 0:1],
                t_road_s_n / exner[..., 0:1], q[..., 0:1], rho[..., 0:1], p_lvl[..., 0:1],
            )
            lf_road0_un = dg_avail * lf_road_pot0
            lf_road0_cap = -dg_avail * latent / dt
            is_g_lim = lf_road0_un <= lf_road0_cap
            lf_road0 = torch.where(
                (dg_avail > 0.0) & (lf_road_pot0 < 0.0),
                torch.maximum(lf_road0_un, lf_road0_cap),
                torch.zeros_like(lf_road_pot0),
            )
            h_lat_road = torch.where(
                (dg_avail > 0.0) & (lf_road_pot0 < 0.0) & (~is_g_lim),
                dg_avail * (hc_road0 / cp_u) * latent * dqv_road0,
                torch.zeros_like(lf_road_pot0),
            )
            h_ext_road = (
                street_f * (hc_road0 / exner[..., 0:1] + h_lat_road)
                + street_f * 4.0 * epsg * SIGMA_SB * torch.pow(t_road_s_n, 3)
            )

            sf_roof0, lf_roof_pot0, hc_roof0, dqv_roof0 = _louis_flux_with_hc_torch(
                DZ_U, z0r, u, v, pt, t_roof_s_n / exner, q, rho, p_lvl
            )
            lf_roof0_un = dgr_avail * lf_roof_pot0
            lf_roof0_cap = -dgr_avail * latent / dt
            is_r_lim = lf_roof0_un <= lf_roof0_cap
            lf_roof0 = torch.where(
                (dgr_avail > 0.0) & (lf_roof_pot0 < 0.0),
                torch.maximum(lf_roof0_un, lf_roof0_cap),
                torch.zeros_like(lf_roof_pot0),
            )
            h_lat_roof = torch.where(
                (dgr_avail > 0.0) & (lf_roof_pot0 < 0.0) & (~is_r_lim),
                dgr_avail * (hc_roof0 / cp_u) * latent * dqv_roof0,
                torch.zeros_like(lf_roof_pot0),
            )
            hc_roof_tot = torch.sum(ss_shift * plan_f * mask_tq * (hc_roof0 / exner + h_lat_roof), dim=-1, keepdim=True)
            h_ext_roof = hc_roof_tot + plan_f * 4.0 * epsr * SIGMA_SB * torch.pow(t_roof_s_n, 3)

            if self.implicit_wall_corrector:
                # Exact d(h_wall_to_air)/d(t_wall_s) including DZ_U inside vol_wt = rho * vl * DZ_U
                hc_wall_tot = torch.sum((1.0 - pwin) * wall_geom * vol_wt * cp_u * mask_tq * hc_wall / exner, dim=-1, keepdim=True)
            else:
                hc_wall_tot = torch.sum((1.0 - pwin) * wall_geom * rho * cp_u * mask_tq * vl * hc_wall / exner, dim=-1, keepdim=True)
            h_ext_wall = hc_wall_tot + wall_area_f * 4.0 * epsb * SIGMA_SB * torch.pow(t_wall_s_n, 3)

            if self.use_2d_radiosity:
                rl_up0, lw0_road, lw0_roof, lw0_wall = _lw_radiosity_2d(
                    t_road_s_n, t_roof_s_n, t_wall_s_n, t_win_next
                )
            else:
                t_eff_rad0 = street_f * t_road_s_n + plan_f * (0.5 * t_roof_s_n + 0.5 * t_wall_s_n)
                rl_lin0 = emiss * SIGMA_SB * torch.pow(t_eff_rad0, 4) + raw[..., 3 * NZ_CANOPY + 1:3 * NZ_CANOPY + 2] * 50.0
                rl_up0 = 50.0 + 50.0 * smooth_pos((rl_lin0 - 50.0) / 50.0)
                lw_net0 = glw - rl_up0
                lw0_road = w_lw[..., 0:1] * lw_net0
                lw0_roof = w_lw[..., 1:2] * lw_net0
                lw0_wall = w_lw[..., 2:3] * lw_net0

            h_road0_air = torch.sum((-sf_road0 / (rho[..., 0:1] * cp_u)) * fact_road * mask_tq[..., 0:1] * vol_wt[..., 0:1] * cp_u, dim=-1, keepdim=True)
            le_road0_air = torch.sum((-lf_road0 / (rho[..., 0:1] * latent)) * fact_road * mask_tq[..., 0:1] * vol_wt[..., 0:1] * latent, dim=-1, keepdim=True)
            h_roof0_air = torch.sum((-sf_roof0 / (rho * cp_u)) * fact_roof * mask_tq * vol_wt * cp_u, dim=-1, keepdim=True)
            le_roof0_air = torch.sum((-lf_roof0 / (rho * latent)) * fact_roof * mask_tq * vol_wt * latent, dim=-1, keepdim=True)
            h_wall0_air = torch.sum(bt_wall0 * mask_tq * vol_wt * cp_u, dim=-1, keepdim=True)

            q0_road = sw_road + lw0_road - h_road0_air - le_road0_air
            q0_roof = sw_roof + lw0_roof - h_roof0_air - le_roof0_air
            q0_wall = sw_wall + lw0_wall - h_wall0_air

            dx_rs_p, _, _, _, _ = _solve_rc_2node_delta_torch(
                t_road_s_n, t_road_d_n, tglend, q0_road, c_s_road, c_d_road, u_sd_road, u_deep_road, dt, h_ext=h_ext_road
            )
            dx_fs0_p, dx_fd0_p, s_fs_p, _, u_eff_rp = _solve_rc_2node_delta_torch(
                t_roof_s_n, t_roof_d_n, t_in_n, q0_roof, c_s_roof, c_d_roof, u_sd_roof, u_in_roof, dt, h_ext=h_ext_roof
            )
            dx_ws0_p, dx_wd0_p, s_ws_p, _, u_eff_wp = _solve_rc_2node_delta_torch(
                t_wall_s_n, t_wall_i_n, t_in_n, q0_wall, c_s_wall, c_d_wall, u_sd_wall, u_in_wall, dt, h_ext=h_ext_wall
            )
            if self.use_indoor_ode:
                q_env0_p = (
                    u_in_roof * ((t_roof_d_n + dx_fd0_p) - t_in_n)
                    + u_in_wall * ((t_wall_i_n + dx_wd0_p) - t_in_n)
                    + u_win_in * (t_win_next - t_in_n)
                )
                c_in_eff_p = c_in_urb + dt * (u_eff_rp + u_eff_wp + u_win_in + k_vent_t)
                if self.use_analytical_hvac:
                    rhs_free_p = q_env0_p + q_vent_t0 + q_sw_in + q_int_urb
                    t_in_free_p = t_in_n + (dt * rhs_free_p) / c_in_eff_p
                    q_cool_p = ac_gate * (c_in_eff_p / dt) * F.relu(t_in_free_p - t_target_cool)
                    q_heat_p = ac_gate * (c_in_eff_p / dt) * F.relu(t_target_heat - t_in_free_p)
                    dx_in_p = (dt * (rhs_free_p - q_cool_p + q_heat_p)) / c_in_eff_p
                else:
                    rhs_in_p = q_env0_p + q_vent_t0 + q_sw_in + q_int_urb - q_cool_room + q_heat_room
                    dx_in_p = (dt * rhs_in_p) / c_in_eff_p
            else:
                dx_in_p = raw_s[..., 7:8]

            t_road_flux = torch.clamp(t_road_s_n + dx_rs_p, min=150.0, max=450.0)
            t_roof_flux = torch.clamp(t_roof_s_n + (dx_fs0_p + s_fs_p * dx_in_p), min=150.0, max=450.0)
            t_wall_flux = torch.clamp(t_wall_s_n + (dx_ws0_p + s_ws_p * dx_in_p), min=150.0, max=450.0)
        else:
            t_road_flux = torch.clamp(t_road_s_n + raw_s[..., 0:1], min=150.0, max=450.0)
            t_roof_flux = torch.clamp(t_roof_s_n + raw_s[..., 2:3], min=150.0, max=450.0)
            t_wall_flux = torch.clamp(t_wall_s_n + raw_s[..., 4:5], min=150.0, max=450.0)

        # 5. Stage 2: Final Post-Step Fluxes at T* + Option A Canopy Energy Balance Closure
        bt_wall = wall_geom * (
            (1.0 - pwin) * hc_wall * (t_wall_flux / exner - pt)
            + pwin * hc_win * (t_win_next / exner - pt)
        )
        sf_road, lf_road_pot = _louis_flux_torch(
            DZ_U, z0g, u[..., 0:1], v[..., 0:1], pt[..., 0:1],
            t_road_flux / exner[..., 0:1], q[..., 0:1], rho[..., 0:1], p_lvl[..., 0:1],
        )
        lf_road = torch.where(
            (dg_avail > 0.0) & (lf_road_pot < 0.0),
            torch.maximum(dg_avail * lf_road_pot, -dg_avail * latent / dt),
            torch.zeros_like(lf_road_pot),
        )
        dg_next = torch.clamp(dg_avail + (lf_road * dt) / latent, min=0.0, max=1.0)
        bt_road = torch.cat([(-sf_road / (rho[..., 0:1] * cp_u)) * fact_road, zeros_rest], dim=-1)
        bq_road = torch.cat([(-lf_road / (rho[..., 0:1] * latent)) * fact_road, zeros_rest], dim=-1)

        sf_roof, lf_roof_pot = _louis_flux_torch(
            DZ_U, z0r, u, v, pt, t_roof_flux / exner, q, rho, p_lvl
        )
        lf_roof = torch.where(
            (dgr_avail > 0.0) & (lf_roof_pot < 0.0),
            torch.maximum(dgr_avail * lf_roof_pot, -dgr_avail * latent / dt),
            torch.zeros_like(lf_roof_pot),
        )
        lfr_mean = torch.sum(ss_shift * lf_roof, dim=-1, keepdim=True)
        dgr_next = torch.clamp(dgr_avail + (lfr_mean * dt) / latent, min=0.0, max=1.0)
        bt_roof = (-sf_roof / (rho * cp_u)) * fact_roof
        bq_roof = (-lf_roof / (rho * latent)) * fact_roof

        h_road_to_air = torch.sum(bt_road * mask_tq * vol_wt * cp_u, dim=-1, keepdim=True)
        h_roof_to_air = torch.sum(bt_roof * mask_tq * vol_wt * cp_u, dim=-1, keepdim=True)
        h_wall_to_air = torch.sum(bt_wall * mask_tq * vol_wt * cp_u, dim=-1, keepdim=True)
        le_road_to_air = torch.sum(bq_road * mask_tq * vol_wt * latent, dim=-1, keepdim=True)
        le_roof_to_air = torch.sum(bq_roof * mask_tq * vol_wt * latent, dim=-1, keepdim=True)

        h_surf_tot = h_road_to_air + h_roof_to_air + h_wall_to_air
        le_surf_tot = le_road_to_air + le_roof_to_air

        if self.use_2d_radiosity:
            rl_up, lw_road, lw_roof, lw_wall = _lw_radiosity_2d(
                t_road_flux, t_roof_flux, t_wall_flux, t_win_next
            )
        else:
            t_eff_rad = street_f * t_road_flux + plan_f * (0.5 * t_roof_flux + 0.5 * t_wall_flux)
            rl_anchor = emiss * SIGMA_SB * torch.pow(t_eff_rad, 4)
            rl_lin = rl_anchor + raw[..., 3 * NZ_CANOPY + 1:3 * NZ_CANOPY + 2] * 50.0
            rl_up = 50.0 + 50.0 * smooth_pos((rl_lin - 50.0) / 50.0)
            lw_net_tot = glw - rl_up
            lw_road = w_lw[..., 0:1] * lw_net_tot
            lw_roof = w_lw[..., 1:2] * lw_net_tot
            lw_wall = w_lw[..., 2:3] * lw_net_tot

        ts_urb = torch.pow(rl_up / (emiss * SIGMA_SB), 0.25)

        r_net_tot = rs_abs + glw - rl_up
        grdflx = r_net_tot - h_surf_tot - le_surf_tot

        # 6. Conserving Corrector Step: Exact D1 + D2 + D3 First-Law Conservation
        q_ext_road = sw_road + lw_road - h_road_to_air - le_road_to_air
        q_ext_roof = sw_roof + lw_roof - h_roof_to_air - le_roof_to_air
        use_imp_wall = self.implicit_wall_corrector and self.use_envelope_rc
        if use_imp_wall:
            q_ext_wall_solve = sw_wall + lw_wall - h_wall0_air
            h_ext_wall_s2 = hc_wall_tot
        else:
            q_ext_wall_solve = sw_wall + lw_wall - h_wall_to_air
            h_ext_wall_s2 = 0.0

        dx_rs, dx_rd, _, _, _ = _solve_rc_2node_delta_torch(
            t_road_s_n, t_road_d_n, tglend, q_ext_road, c_s_road, c_d_road, u_sd_road, u_deep_road, dt
        )
        dx_fs0, dx_fd0, s_fs, s_fd, u_eff_roof = _solve_rc_2node_delta_torch(
            t_roof_s_n, t_roof_d_n, t_in_n, q_ext_roof, c_s_roof, c_d_roof, u_sd_roof, u_in_roof, dt
        )
        dx_ws0, dx_wd0, s_ws, s_wd, u_eff_wall = _solve_rc_2node_delta_torch(
            t_wall_s_n, t_wall_i_n, t_in_n, q_ext_wall_solve, c_s_wall, c_d_wall, u_sd_wall, u_in_wall, dt,
            h_ext=h_ext_wall_s2,
        )

        q_env0 = (
            u_in_roof * ((t_roof_d_n + dx_fd0) - t_in_n)
            + u_in_wall * ((t_wall_i_n + dx_wd0) - t_in_n)
            + u_win_in * (t_win_next - t_in_n)
        )
        if self.use_indoor_ode:
            u_in_tot = u_eff_roof + u_eff_wall + u_win_in + k_vent_t
            c_in_eff = c_in_urb + dt * u_in_tot
            ql_in_eff = ql_in_urb + dt * k_vent_q
            if self.use_analytical_hvac:
                rhs_free = q_env0 + q_vent_t0 + q_sw_in + q_int_urb
                t_in_free = t_in_n + (dt * rhs_free) / c_in_eff
                q_cool_room = ac_gate * (c_in_eff / dt) * F.relu(t_in_free - t_target_cool)
                q_heat_room = ac_gate * (c_in_eff / dt) * F.relu(t_target_heat - t_in_free)
                dx_in = (dt * (rhs_free - q_cool_room + q_heat_room)) / c_in_eff

                q_in_free = q_in_n + (dt * (m_vent_0 + m_int_urb)) / ql_in_eff
                is_cooling = (q_cool_room > 0.0).to(z.dtype)
                m_dehum = is_cooling * ac_gate * (ql_in_eff / dt) * F.relu(q_in_free - q_target_dry)
                dq_in = (dt * (m_vent_0 + m_int_urb - m_dehum)) / ql_in_eff

                c_ac_cool_base = q_cool_room / cop
                c_ac_dehum = m_dehum / cop
                c_ac_heat = q_heat_room / cop
                cm_ac = c_ac_cool_base + c_ac_dehum + c_ac_heat
                h_ac_out = (q_cool_room + c_ac_cool_base + c_ac_dehum) if self.use_ac_latent_exhaust else (q_cool_room + c_ac_cool_base)

                pb_pos = (pb > 0.0).to(z.dtype)
                ac_logits = torch.log(torch.clamp(pb, min=1.0e-8)) + 0.5 * torch.tanh(raw[..., 2 * NZ_CANOPY:3 * NZ_CANOPY])
                w_ac = F.softmax(torch.where(pb > 0.0, ac_logits, torch.full_like(ac_logits, -1.0e9)), dim=-1) * pb_pos
                w_ac = w_ac / torch.clamp(torch.sum(w_ac, dim=-1, keepdim=True), min=1.0e-8)
                b_ac = (w_ac * h_ac_out) / (vol_wt * cp_u) * mask_ac
                if self.use_ac_latent_exhaust:
                    bq_ac = (w_ac * m_dehum) / (vol_wt * latent) * mask_ac
                else:
                    bq_ac = torch.zeros_like(pt)
            else:
                rhs_in = q_env0 + q_vent_t0 + q_sw_in + q_int_urb - q_cool_room + q_heat_room
                dx_in = (dt * rhs_in) / c_in_eff
                dq_in = (dt * (m_vent_0 + m_int_urb - m_dehum)) / ql_in_eff
                bq_ac = torch.zeros_like(pt)
        else:
            dx_in = raw_s[..., 7:8]
            dq_in = raw_s[..., 8:9]
            bq_ac = torch.zeros_like(pt)
            if self.use_analytical_hvac:
                q_cool_room = torch.zeros_like(t_in_n)
                q_heat_room = torch.zeros_like(t_in_n)
                m_dehum = torch.zeros_like(t_in_n)
                c_ac_cool_base = torch.zeros_like(t_in_n)
                c_ac_dehum = torch.zeros_like(t_in_n)
                c_ac_heat = torch.zeros_like(t_in_n)
                cm_ac = torch.zeros_like(t_in_n)
                h_ac_out = torch.zeros_like(t_in_n)
                b_ac = torch.zeros_like(pt)

        t_in_next_lin = t_in_n + dx_in
        q_in_next_lin = q_in_n + dq_in

        if self.use_envelope_rc:
            dx_fs = dx_fs0 + s_fs * dx_in
            dx_fd = dx_fd0 + s_fd * dx_in
            dx_ws = dx_ws0 + s_ws * dx_in
            dx_wd = dx_wd0 + s_wd * dx_in
        else:
            dx_rs = raw_s[..., 0:1]
            dx_rd = raw_s[..., 1:2]
            dx_fs = raw_s[..., 2:3]
            dx_fd = raw_s[..., 3:4]
            dx_ws = raw_s[..., 4:5]
            dx_wd = raw_s[..., 5:6]

        t_road_s_next = torch.clamp(t_road_s_n + dx_rs, min=150.0, max=450.0)
        t_road_d_next = torch.clamp(t_road_d_n + dx_rd, min=150.0, max=450.0)
        t_roof_s_next = torch.clamp(t_roof_s_n + dx_fs, min=150.0, max=450.0)
        t_roof_d_next = torch.clamp(t_roof_d_n + dx_fd, min=150.0, max=450.0)
        t_wall_s_next = torch.clamp(t_wall_s_n + dx_ws, min=150.0, max=450.0)
        t_wall_i_next = torch.clamp(t_wall_i_n + dx_wd, min=150.0, max=450.0)
        t_in_next = torch.clamp(t_in_next_lin, min=150.0, max=450.0)
        q_in_next = torch.clamp(q_in_next_lin, min=1.0e-6, max=0.06)

        if use_imp_wall:
            # Final wall sensible flux evaluated at solved T_wall^{n+1} -> exact A + D2 conservation
            bt_wall = wall_geom * (
                (1.0 - pwin) * hc_wall * (t_wall_s_next / exner - pt)
                + pwin * hc_win * (t_win_next / exner - pt)
            )
            h_wall_to_air = torch.sum(bt_wall * mask_tq * vol_wt * cp_u, dim=-1, keepdim=True)
            h_surf_tot = h_road_to_air + h_roof_to_air + h_wall_to_air
            grdflx = r_net_tot - h_surf_tot - le_surf_tot
            q_ext_wall = sw_wall + lw_wall - h_wall_to_air
        else:
            q_ext_wall = q_ext_wall_solve

        # 7. Reciprocal Natural Ventilation Tendencies at exact output (T_in^{n+1}, q_in^{n+1})
        bt_vent = -vent_rate * (pt * exner - t_in_next)
        bq_vent = -vent_rate * (q - q_in_next)

        b_t = (bt_wall + bt_roof + bt_road + bt_vent + b_ac + db_t_res) * mask_tq
        b_q = (bq_roof + bq_road + bq_vent + bq_ac + db_q_res) * mask_tq

        y_phys = torch.cat([b_t, b_q, b_ac, rs_abs, rl_up, grdflx, ts_urb, cm_ac, t_in_next, q_in_next], dim=-1)
        s_phys_next = torch.cat([
            t_road_s_next, t_road_d_next, t_roof_s_next, t_roof_d_next,
            t_wall_s_next, t_wall_i_next, t_win_next, t_in_next, q_in_next,
            dg_next, dgr_next,
        ], dim=-1)

        edot_road = c_s_road * (dx_rs / dt) + c_d_road * (dx_rd / dt)
        edot_roof = c_s_roof * (dx_fs / dt) + c_d_roof * (dx_fd / dt)
        edot_wall = c_s_wall * (dx_ws / dt) + c_d_wall * (dx_wd / dt)
        q_deep = u_deep_road * ((t_road_d_n + dx_rd) - tglend)
        q_back_roof = u_in_roof * ((t_roof_d_n + dx_fd) - t_in_next_lin)
        q_back_wall = u_in_wall * ((t_wall_i_n + dx_wd) - t_in_next_lin)
        q_win_room = u_win_in * (t_win_next - t_in_next_lin)
        q_vent_exact = torch.sum(vent_rate * (pt * exner - t_in_next_lin) * mask_tq * vol_wt * cp_u, dim=-1, keepdim=True)
        m_vent_exact = torch.sum(vent_rate * (q - q_in_next_lin) * mask_tq * vol_wt * latent, dim=-1, keepdim=True)

        budgets = {
            "r_net": r_net_tot,
            "h_surf_tot": h_surf_tot,
            "le_surf_tot": le_surf_tot,
            "grdflx": grdflx,
            "db_t_res": db_t_res,
            "db_q_res": db_q_res,
            "vol_wt": vol_wt,
            "h_ac_out": h_ac_out,
            "cm_ac": cm_ac,
            "c_ac_cool_base": c_ac_cool_base,
            "c_ac_heat": c_ac_heat,
            "q_ext_sum": q_ext_road + q_ext_roof + q_ext_wall,
            "q_sw_in": q_sw_in,
            "edot_solid": edot_road + edot_roof + edot_wall,
            "q_deep": q_deep,
            "q_env_cond": q_back_roof + q_back_wall,
            "q_win_room": q_win_room,
            "edot_in": c_in_urb * (dx_in / dt),
            "rhs_in": (q_back_roof + q_back_wall + q_win_room + q_vent_exact + q_sw_in + q_int_urb - q_cool_room + q_heat_room),
            "mdot_in": ql_in_urb * (dq_in / dt),
            "rhs_qin": (m_vent_exact + m_int_urb - m_dehum),
        }
        return y_phys, s_phys_next, budgets

    def step_cell(self, x_static_norm, x_dyn_norm, s_phys_prev, x_static_raw, x_dyn_raw):
        y_phys, s_phys_next, _ = self.step_cell_with_budgets(
            x_static_norm, x_dyn_norm, s_phys_prev, x_static_raw, x_dyn_raw
        )
        return y_phys, s_phys_next

    def forward_sequence(self, x_static_norm, x_dyn_norm, x_static_raw, x_dyn_raw,
                         s0_phys=None, state_noise_std=0.0):
        T = x_dyn_norm.shape[1]
        s = self.initial_state(x_static_norm, x_dyn_norm[:, 0]) if s0_phys is None else s0_phys

        y_outs = []
        s_outs = []
        for t in range(T):
            if self.training and state_noise_std > 0.0:
                noise = torch.zeros_like(s)
                noise[..., :9] = state_noise_std * self.state_std[:9] * torch.randn_like(s[..., :9])
                s = self.clamp_physical_state(s + noise)
            y_t, s = self.step_cell(x_static_norm, x_dyn_norm[:, t], s, x_static_raw, x_dyn_raw[:, t])
            y_outs.append(y_t)
            s_outs.append(s)
        return torch.stack(y_outs, dim=1), torch.stack(s_outs, dim=1)


# ---------------------------------------------------------------------------
# Analytical Momentum Drag & Canopy Geometry + PBLColumn1D Drop-In Wrappers
# ---------------------------------------------------------------------------

def compute_analytical_drag_and_geom(
    params, canyon, u_air, v_air, pt_air, q_air, rho_air, p_air,
    t_road_surf, t_roof_surf, n_levels=NZ_CANOPY,
):
    """
    Computes exact analytical WRF BEP momentum drag (a_u, b_u, a_v, b_v, b_e)
    and static urban geometry (vl, sf, dl_u, dlg) for coupling with ML thermal emulators.
    """
    N = int(n_levels)
    N_can = canyon.nz_u
    dz_u = canyon.dz_u
    bs = canyon.building_width
    ws = canyon.ws
    nd = canyon.nd

    def _fit(arr, default_v):
        a = np.asarray(arr, dtype=np.float64)
        if len(a) >= N:
            return a[:N]
        out = np.full(N, a[-1] if len(a) > 0 else default_v, dtype=np.float64)
        out[:len(a)] = a
        return out

    u_arr = _fit(u_air, 0.0)
    v_arr = _fit(v_air, 0.0)
    pt_arr = _fit(pt_air, 293.0)
    q_arr = _fit(q_air, 0.005)
    rho_arr = _fit(rho_air, 1.2)
    p_arr = _fit(p_air, 101300.0)
    exner = (p_arr / 1.0e5) ** (287.0 / 1004.0)

    pb_pad = np.zeros(N + 2, dtype=np.float64)
    pb_pad[:min(len(canyon.pb), N + 2)] = canyon.pb[:min(len(canyon.pb), N + 2)]
    ss_pad = np.zeros(N + 2, dtype=np.float64)
    ss_pad[:min(len(canyon.ss), N + 2)] = canyon.ss[:min(len(canyon.ss), N + 2)]
    z_pad = np.arange(N + 1, dtype=np.float64) * dz_u

    vl = 1.0 - pb_pad[1:N + 1] * bs / (ws + bs)
    sf = np.zeros(N + 1, dtype=np.float64)
    for iz in range(N + 1):
        sr = pb_pad[iz + 1] if iz < N else 0.0
        sf[iz] = (ws + (1.0 - sr) * bs) / (ws + bs)

    cdrag = compute_cdrag(pb_pad, ws, bs, N)
    a_u = np.zeros(N, dtype=np.float64)
    b_u = np.zeros(N, dtype=np.float64)
    a_v = np.zeros(N, dtype=np.float64)
    b_v = np.zeros(N, dtype=np.float64)
    b_e = np.zeros(N, dtype=np.float64)

    # 1. Vertical wall drag (exact analytical BEP)
    for iz in range(min(N, N_can)):
        pb_val = pb_pad[iz + 1]
        if pb_val <= 0.0:
            continue
        # 2 walls per street direction -> factor 2.0 * pb_val / ((W+B)*vl*nd)
        geom_2walls = 2.0 * pb_val / ((ws + bs) * vl[iz] * nd)
        for drst in canyon.street_directions:
            cos_d = float(np.cos(drst))
            sin_d = float(np.sin(drst))
            u_ort = abs(cos_d * u_arr[iz] - sin_d * v_arr[iz])
            a_u[iz] += -0.5 * cdrag[iz] * u_ort * (cos_d ** 2) * geom_2walls
            a_v[iz] += -0.5 * cdrag[iz] * u_ort * (sin_d ** 2) * geom_2walls
            b_u[iz] += 0.5 * cdrag[iz] * u_ort * sin_d * cos_d * v_arr[iz] * geom_2walls
            b_v[iz] += 0.5 * cdrag[iz] * u_ort * sin_d * cos_d * u_arr[iz] * geom_2walls
            b_e[iz] += 0.5 * cdrag[iz] * (u_ort ** 3) * geom_2walls

    # 2. Horizontal roof drag (Louis 1979) across height bins ss
    z0r = float(params["Z0R"])
    for iz_top in range(1, min(N + 1, len(ss_pad))):
        pct = ss_pad[iz_top]
        if pct <= 0.0:
            continue
        iz_r = min(iz_top, N - 1)
        pt_roof = float(t_roof_surf) / exner[iz_r]
        uhb_r, vhb_r, _, _, ehb_r, _ = flux_flat(
            dz_u, z0r, u_arr[iz_r], v_arr[iz_r],
            pt_arr[iz_r], pt_arr[iz_r], pt_roof, q_arr[iz_r], rho_arr[iz_r], p_arr[iz_r],
        )
        fact_roof = pct * (bs / (ws + bs)) / (vl[iz_r] * dz_u)
        b_u[iz_r] += uhb_r * fact_roof
        b_v[iz_r] += vhb_r * fact_roof
        b_e[iz_r] += ehb_r * fact_roof * dz_u

    # 3. Horizontal road drag at iz = 0 (Louis 1979)
    z0g = float(params["Z0G"])
    pt_road = float(t_road_surf) / exner[0]
    uhb_g, vhb_g, _, _, ehb_g, _ = flux_flat(
        dz_u, z0g, u_arr[0], v_arr[0],
        pt_arr[0], pt_arr[0], pt_road, q_arr[0], rho_arr[0], p_arr[0],
    )
    fact_road = (ws / (ws + bs)) / (vl[0] * dz_u)
    b_u[0] += uhb_g * fact_road
    b_v[0] += vhb_g * fact_road
    b_e[0] += ehb_g * fact_road * dz_u

    dl_u, dlg = interp_length(z_pad, ss_pad, ws, bs)
    return {
        "a_u": a_u, "b_u": b_u, "a_v": a_v, "b_v": b_v,
        "a_e": np.zeros(N, dtype=np.float64), "b_e": b_e,
        "vl": vl, "sf": sf, "dl_u": dl_u, "dlg": dlg,
    }


class BaseBEPBEMEmulator:
    """
    Drop-in urban backend wrapping a trained PyTorch ML model + FeatureScaler +
    analytical WRF momentum/geometry for closed-loop coupling inside PBLColumn1D.
    """

    def __init__(self, ml_model, scaler, params, initial_temp=293.0, initial_humidity=0.005):
        self.ml_model = ml_model.eval()
        self.scaler = scaler
        self.params = params
        self.canyon = Canyon(self.params, initial_temp)
        self.initial_temp = float(initial_temp)
        self.initial_humidity = float(initial_humidity)

        self._x_static_raw_np = extract_static_features(self.params, self.canyon).astype(np.float32)
        self._x_static_norm_np = self.scaler.transform_static(self._x_static_raw_np).astype(np.float32)
        self._x_static_raw_t = torch.from_numpy(self._x_static_raw_np).unsqueeze(0)
        self._x_static_norm_t = torch.from_numpy(self._x_static_norm_np).unsqueeze(0)

        self._state = None
        self._last_y = np.zeros(D_OUT, dtype=np.float64)
        self._last_swdown = 0.0
        self._last_u = np.zeros(NZ_CANOPY, dtype=np.float64)
        self._last_v = np.zeros(NZ_CANOPY, dtype=np.float64)
        self._last_pt = np.full(NZ_CANOPY, initial_temp, dtype=np.float64)
        self._last_q = np.full(NZ_CANOPY, initial_humidity, dtype=np.float64)
        self._last_rho = np.full(NZ_CANOPY, 1.2, dtype=np.float64)
        self._last_p = np.full(NZ_CANOPY, 101300.0, dtype=np.float64)

    def reset(self, initial_state=None):
        """Resets internal hidden/physical state."""
        self._state = initial_state

    def _pack_step_inputs(self, hour, u_air, v_air, t_air, q_air, rho_air, p_air,
                          swdown, glw, solar_zenith, solar_azimuth,
                          rainbl=0.0, swddir=None, swddif=None, is_potential_temp=True):
        p_arr = np.asarray(p_air, dtype=np.float64)
        t_arr = np.asarray(t_air, dtype=np.float64)
        exner = (p_arr / 1.0e5) ** (287.0 / 1004.0)
        pt_arr = t_arr if is_potential_temp else (t_arr / exner)

        if swddir is None and swddif is None:
            sw_dif = 0.2 * float(swdown) if swdown > 0.0 else 0.0
            sw_dir = max(0.0, float(swdown) - sw_dif)
        elif swddir is None:
            sw_dif = max(0.0, float(swddif))
            sw_dir = max(0.0, float(swdown) - sw_dif)
        elif swddif is None:
            sw_dir = max(0.0, float(swddir))
            sw_dif = max(0.0, float(swdown) - sw_dir)
        else:
            sw_dir = max(0.0, float(swddir))
            sw_dif = max(0.0, float(swddif))

        hseq_mult = float(self.params["HSEQUIP"][int(hour) % 24])
        x_dyn_raw = pack_dynamic_features(
            u_u=u_air, v_u=v_air, pt_u=pt_arr, q_u=q_air, rho_u=rho_air,
            p_sfc=float(p_arr[0]), swddir=sw_dir, swddif=sw_dif, glw=glw,
            solar_zenith=solar_zenith, solar_azimuth=solar_azimuth,
            hour=hour, hsequip_mult=hseq_mult, rainbl=rainbl,
        ).astype(np.float32)

        self._last_swdown = float(sw_dir + sw_dif)
        self._last_u = np.asarray(u_air, dtype=np.float64)
        self._last_v = np.asarray(v_air, dtype=np.float64)
        self._last_pt = pt_arr
        self._last_q = np.asarray(q_air, dtype=np.float64)
        self._last_rho = np.asarray(rho_air, dtype=np.float64)
        self._last_p = p_arr
        return x_dyn_raw

    def _surface_temps_for_drag(self):
        ts = float(self._last_y[IDX_OUT_TS_URB])
        return ts, ts

    def get_wrf_coefficients(self, t_air, q_air, rho_air, u_air=None, v_air=None,
                             p_air=None, apply_frc_urb=False, n_levels=None):
        N = NZ_CANOPY if n_levels is None else int(n_levels)
        u_a = self._last_u if u_air is None else u_air
        v_a = self._last_v if v_air is None else v_air
        p_a = self._last_p if p_air is None else p_air
        t_road, t_roof = self._surface_temps_for_drag()

        drag = compute_analytical_drag_and_geom(
            self.params, self.canyon, u_a, v_a, t_air, q_air, rho_air, p_a,
            t_road_surf=t_road, t_roof_surf=t_roof, n_levels=N,
        )

        unpacked = unpack_targets(self._last_y)
        b_t = np.zeros(N, dtype=np.float64)
        b_q = np.zeros(N, dtype=np.float64)
        b_ac = np.zeros(N, dtype=np.float64)
        k = min(N, NZ_CANOPY)
        b_t[:k] = unpacked["b_t"][:k]
        b_q[:k] = unpacked["b_q"][:k]
        b_ac[:k] = unpacked["b_ac"][:k]

        coefs = {
            "a_t": np.zeros(N, dtype=np.float64),
            "b_t": b_t,
            "b_ac": b_ac,
            "a_q": np.zeros(N, dtype=np.float64),
            "b_q": b_q,
            **drag,
        }
        if apply_frc_urb:
            frc = float(self.params["FRC_URB"])
            for key in ("a_t", "b_t", "b_ac", "a_q", "b_q", "a_u", "b_u", "a_v", "b_v", "a_e", "b_e"):
                coefs[key] *= frc
        return coefs

    def get_surface_diagnostics(self):
        u = unpack_targets(self._last_y)
        emiss = (self.params["EPSR"] + self.params["EPSB"] + self.params["EPSG"]) / 3.0
        if self._last_swdown > 1.0e-6:
            albedo_urb = float(np.clip(1.0 - u["rs_abs"] / self._last_swdown, 0.0, 1.0))
        else:
            bs = self.canyon.building_width
            ws = self.canyon.ws
            albedo_urb = float((ws * self.params["ALBG"] + bs * self.params["ALBR"]) / (ws + bs))
        # Column-integrated AC heat rejection [W/m^2]
        vl = 1.0 - self._x_static_raw_np[SLICE_STATIC_PB] * (self.canyon.building_width / (self.canyon.ws + self.canyon.building_width))
        rho_pad = np.full(NZ_CANOPY, self._last_rho[-1], dtype=np.float64)
        rho_pad[:min(len(self._last_rho), NZ_CANOPY)] = self._last_rho[:min(len(self._last_rho), NZ_CANOPY)]
        sf_ac_urb = float(np.sum(u["b_ac"] * rho_pad * 1004.0 * vl * DZ_U))
        return {
            "rs_abs": u["rs_abs"],
            "albedo_urb": albedo_urb,
            "rl_up": u["rl_up"],
            "emiss": float(emiss),
            "ts_urb": u["ts_urb"],
            "grdflx_urb": u["grdflx_urb"],
            "sf_ac_urb": sf_ac_urb,
            "lf_ac_urb": 0.0,
            "cm_ac_urb": u["cm_ac_urb"],
            "t_indoor_mean": u["t_indoor_mean"],
            "q_indoor_mean": u["q_indoor_mean"],
        }


class HybridBEPBEMEmulator(BaseBEPBEMEmulator):
    """Drop-in PBLColumn1D backend wrapping HybridPhysicsGRU (Candidate A)."""

    def __init__(self, ml_model, scaler, params, initial_temp=293.0, initial_humidity=0.005):
        super().__init__(ml_model, scaler, params, initial_temp, initial_humidity)
        with torch.no_grad():
            self._e_s = self.ml_model.encode_static(self._x_static_norm_t)

    def step(self, dt, hour, u_air, v_air, t_air, q_air, rho_air, p_air, swdown, glw,
             solar_zenith, solar_azimuth, rainbl=0.0, swddir=None, swddif=None,
             is_potential_temp=True):
        x_dyn_raw_np = self._pack_step_inputs(
            hour, u_air, v_air, t_air, q_air, rho_air, p_air,
            swdown, glw, solar_zenith, solar_azimuth, rainbl, swddir, swddif, is_potential_temp,
        )
        x_dyn_norm_np = self.scaler.transform_dyn(x_dyn_raw_np).astype(np.float32)
        x_dyn_raw_t = torch.from_numpy(x_dyn_raw_np).unsqueeze(0)
        x_dyn_norm_t = torch.from_numpy(x_dyn_norm_np).unsqueeze(0)

        with torch.no_grad():
            if self._state is None:
                self._state = self.ml_model.initial_hidden(self._x_static_norm_t, x_dyn_norm_t)
            y_t, self._state = self.ml_model.step_cell(
                self._e_s, x_dyn_norm_t, self._state, self._x_static_raw_t, x_dyn_raw_t,
            )
            self._last_y = y_t.squeeze(0).cpu().numpy().astype(np.float64)


class ReducedStateBEPBEMEmulator(BaseBEPBEMEmulator):
    """Drop-in PBLColumn1D backend wrapping ReducedStateMLP or PhysicsHybridModel."""

    def __init__(self, ml_model, scaler, params, initial_temp=293.0, initial_humidity=0.005,
                 initial_reduced_state=None):
        super().__init__(ml_model, scaler, params, initial_temp, initial_humidity)
        if initial_reduced_state is not None:
            self._state = torch.as_tensor(initial_reduced_state, dtype=torch.float32).unsqueeze(0)

    def _surface_temps_for_drag(self):
        if self._state is not None:
            s_np = self._state.squeeze(0).cpu().numpy()
            return float(s_np[0]), float(s_np[2])  # T_road_skin, T_roof_skin
        return super()._surface_temps_for_drag()

    def get_reduced_state(self):
        if self._state is None:
            return np.full(D_STATE, self.initial_temp, dtype=np.float64)
        return self._state.squeeze(0).cpu().numpy().astype(np.float64)

    def step(self, dt, hour, u_air, v_air, t_air, q_air, rho_air, p_air, swdown, glw,
             solar_zenith, solar_azimuth, rainbl=0.0, swddir=None, swddif=None,
             is_potential_temp=True):
        x_dyn_raw_np = self._pack_step_inputs(
            hour, u_air, v_air, t_air, q_air, rho_air, p_air,
            swdown, glw, solar_zenith, solar_azimuth, rainbl, swddir, swddif, is_potential_temp,
        )
        x_dyn_norm_np = self.scaler.transform_dyn(x_dyn_raw_np).astype(np.float32)
        x_dyn_raw_t = torch.from_numpy(x_dyn_raw_np).unsqueeze(0)
        x_dyn_norm_t = torch.from_numpy(x_dyn_norm_np).unsqueeze(0)

        with torch.no_grad():
            if self._state is None:
                self._state = self.ml_model.initial_state(self._x_static_norm_t, x_dyn_norm_t)
            y_t, self._state = self.ml_model.step_cell(
                self._x_static_norm_t, x_dyn_norm_t, self._state,
                self._x_static_raw_t, x_dyn_raw_t,
            )
            self._last_y = y_t.squeeze(0).cpu().numpy().astype(np.float64)


class InstantaneousBEPBEMEmulator(BaseBEPBEMEmulator):
    """Drop-in PBLColumn1D backend wrapping InstantaneousMLP (memoryless baseline)."""

    def step(self, dt, hour, u_air, v_air, t_air, q_air, rho_air, p_air, swdown, glw,
             solar_zenith, solar_azimuth, rainbl=0.0, swddir=None, swddif=None,
             is_potential_temp=True):
        x_dyn_raw_np = self._pack_step_inputs(
            hour, u_air, v_air, t_air, q_air, rho_air, p_air,
            swdown, glw, solar_zenith, solar_azimuth, rainbl, swddir, swddif, is_potential_temp,
        )
        x_dyn_norm_np = self.scaler.transform_dyn(x_dyn_raw_np).astype(np.float32)
        x_dyn_raw_t = torch.from_numpy(x_dyn_raw_np).unsqueeze(0)
        x_dyn_norm_t = torch.from_numpy(x_dyn_norm_np).unsqueeze(0)

        with torch.no_grad():
            y_t = self.ml_model(
                self._x_static_norm_t, x_dyn_norm_t, self._x_static_raw_t, x_dyn_raw_t,
            )
            self._last_y = y_t.squeeze(0).cpu().numpy().astype(np.float64)


PhysicsHybridBEPBEMEmulator = ReducedStateBEPBEMEmulator
ConservingPhysicsHybridBEPBEMEmulator = ReducedStateBEPBEMEmulator
