"""
Canonical WRF-compatible tensor schema, feature extractors, physical level masks,
and leak-free standardization utilities for BEP-BEM ML emulation.

All ML models and data pipelines operate on a fixed canonical 15-level urban canopy
grid (0-75 m at 5 m vertical spacing) covering WUDAPT LCZ 1-10 and continuous
urban morphology up to 70 m building height (guaranteeing >= 1 air layer above the
tallest roof). Coupling to arbitrary WRF stretched mesoscale grids is performed
conservatively via interpol_meso_to_urban() and map_urban_tendencies_to_meso().
"""

import json
import numpy as np

# Canonical urban canopy grid constants
NZ_CANOPY = 15          # 0..75 m at 5 m spacing
DZ_U = 5.0
DT_URB_DEFAULT = 300.0  # Fixed urban emulator call interval [s]
SIGMA_SB = 5.67e-08     # Stefan-Boltzmann constant [W/(m^2 K^4)]

# ---------------------------------------------------------------------------
# Feature & target index definitions (exact contract shared with Fortran 90)
# ---------------------------------------------------------------------------

STATIC_FEATURE_NAMES = (
    [
        "B", "W", "plan_frac", "street_frac", "Z0R", "Z0G", "FRC_URB",
        "cos_2dir", "sin_2dir",
    ]
    + [f"ss_{i}" for i in range(1, NZ_CANOPY + 1)]
    + [f"pb_{i}" for i in range(1, NZ_CANOPY + 1)]
    + [
        "CAPR", "CAPB", "CAPG",
        "AKSR", "AKSB", "AKSG",
        "ALBR", "ALBB", "ALBG",
        "EPSR", "EPSB", "EPSG",
        "TGLEND",
        "PWIN", "BETA", "COP", "SW_COND", "ac_frac",
        "TARGTEMP", "GAPTEMP", "PERFLO", "HSEQUIP_SCALE_FACTOR",
    ]
)
D_STATIC = len(STATIC_FEATURE_NAMES)  # 9 + 15 + 15 + 13 + 9 = 61

IDX_STATIC_B = 0
IDX_STATIC_W = 1
IDX_STATIC_PLAN_FRAC = 2
IDX_STATIC_STREET_FRAC = 3
IDX_STATIC_Z0R = 4
IDX_STATIC_Z0G = 5
IDX_STATIC_FRC_URB = 6
IDX_STATIC_COS2DIR = 7
IDX_STATIC_SIN2DIR = 8
SLICE_STATIC_SS = slice(9, 9 + NZ_CANOPY)
SLICE_STATIC_PB = slice(9 + NZ_CANOPY, 9 + 2 * NZ_CANOPY)
_THERM_OFF = 9 + 2 * NZ_CANOPY
IDX_STATIC_CAPR = _THERM_OFF + 0
IDX_STATIC_CAPB = _THERM_OFF + 1
IDX_STATIC_CAPG = _THERM_OFF + 2
IDX_STATIC_AKSR = _THERM_OFF + 3
IDX_STATIC_AKSB = _THERM_OFF + 4
IDX_STATIC_AKSG = _THERM_OFF + 5
IDX_STATIC_ALBR = _THERM_OFF + 6
IDX_STATIC_ALBB = _THERM_OFF + 7
IDX_STATIC_ALBG = _THERM_OFF + 8
IDX_STATIC_EPSR = _THERM_OFF + 9
IDX_STATIC_EPSB = _THERM_OFF + 10
IDX_STATIC_EPSG = _THERM_OFF + 11
IDX_STATIC_TGLEND = _THERM_OFF + 12
IDX_STATIC_PWIN = _THERM_OFF + 13
IDX_STATIC_BETA = _THERM_OFF + 14
IDX_STATIC_COP = _THERM_OFF + 15
IDX_STATIC_SW_COND = _THERM_OFF + 16
IDX_STATIC_AC_FRAC = _THERM_OFF + 17
IDX_STATIC_TARGTEMP = _THERM_OFF + 18
IDX_STATIC_GAPTEMP = _THERM_OFF + 19
IDX_STATIC_PERFLO = _THERM_OFF + 20
IDX_STATIC_HSEQUIP_SF = _THERM_OFF + 21

DYN_FEATURE_NAMES = (
    [f"u_{i}" for i in range(NZ_CANOPY)]
    + [f"v_{i}" for i in range(NZ_CANOPY)]
    + [f"pt_{i}" for i in range(NZ_CANOPY)]
    + [f"q_{i}" for i in range(NZ_CANOPY)]
    + [f"rho_{i}" for i in range(NZ_CANOPY)]
    + [
        "p_sfc", "swddir", "swddif", "glw",
        "cos_zen", "sun_x", "sun_y",
        "sin_hr", "cos_hr", "hsequip_mult", "rainbl",
    ]
)
D_DYN = len(DYN_FEATURE_NAMES)  # 5 * 15 + 11 = 86

SLICE_DYN_U = slice(0, NZ_CANOPY)
SLICE_DYN_V = slice(NZ_CANOPY, 2 * NZ_CANOPY)
SLICE_DYN_PT = slice(2 * NZ_CANOPY, 3 * NZ_CANOPY)
SLICE_DYN_Q = slice(3 * NZ_CANOPY, 4 * NZ_CANOPY)
SLICE_DYN_RHO = slice(4 * NZ_CANOPY, 5 * NZ_CANOPY)
IDX_DYN_P_SFC = 5 * NZ_CANOPY
IDX_DYN_SWDDIR = 5 * NZ_CANOPY + 1
IDX_DYN_SWDDIF = 5 * NZ_CANOPY + 2
IDX_DYN_GLW = 5 * NZ_CANOPY + 3
IDX_DYN_COS_ZEN = 5 * NZ_CANOPY + 4
IDX_DYN_SUN_X = 5 * NZ_CANOPY + 5
IDX_DYN_SUN_Y = 5 * NZ_CANOPY + 6
IDX_DYN_SIN_HR = 5 * NZ_CANOPY + 7
IDX_DYN_COS_HR = 5 * NZ_CANOPY + 8
IDX_DYN_HSEQUIP = 5 * NZ_CANOPY + 9
IDX_DYN_RAINBL = 5 * NZ_CANOPY + 10

TARGET_NAMES = (
    [f"b_t_{i}" for i in range(NZ_CANOPY)]
    + [f"b_q_{i}" for i in range(NZ_CANOPY)]
    + [f"b_ac_{i}" for i in range(NZ_CANOPY)]
    + [
        "rs_abs", "rl_up", "grdflx_urb", "ts_urb",
        "cm_ac_urb", "t_indoor_mean", "q_indoor_mean",
    ]
)
D_OUT = len(TARGET_NAMES)  # 3 * 15 + 7 = 52

SLICE_OUT_BT = slice(0, NZ_CANOPY)
SLICE_OUT_BQ = slice(NZ_CANOPY, 2 * NZ_CANOPY)
SLICE_OUT_BAC = slice(2 * NZ_CANOPY, 3 * NZ_CANOPY)
IDX_OUT_RS_ABS = 3 * NZ_CANOPY
IDX_OUT_RL_UP = 3 * NZ_CANOPY + 1
IDX_OUT_GRDFLX = 3 * NZ_CANOPY + 2
IDX_OUT_TS_URB = 3 * NZ_CANOPY + 3
IDX_OUT_CM_AC = 3 * NZ_CANOPY + 4
IDX_OUT_T_IN = 3 * NZ_CANOPY + 5
IDX_OUT_Q_IN = 3 * NZ_CANOPY + 6

STATE_NAMES = [
    "T_road_skin", "T_road_deep", "T_roof_skin", "T_roof_inner",
    "T_wall_skin", "T_wall_inner", "T_win_mean",
    "T_in_mean", "q_in_mean", "dg_mean", "dgr_mean",
]
D_STATE = len(STATE_NAMES)  # 11


def pad_or_trim(arr, length, mode="edge"):
    """Fits a 1D array to `length` by trimming or padding with edge/zero values."""
    a = np.asarray(arr, dtype=np.float64)
    if len(a) >= length:
        return a[:length].copy()
    if mode == "zero":
        out = np.zeros(length, dtype=np.float64)
    else:
        fill = a[-1] if len(a) > 0 else 0.0
        out = np.full(length, fill, dtype=np.float64)
    out[:len(a)] = a
    return out


def extract_static_features(params, canyon=None):
    """
    Extracts the canonical D_STATIC-element static urban feature vector from
    UrbanParameters (and optionally Canyon for exact ss/pb arrays).
    """
    bs = float(params["building_width"])
    ws = float(params["street_width"])
    plan_frac = bs / (ws + bs)
    street_frac = ws / (ws + bs)

    dirs_rad = np.deg2rad(params["street_directions"])
    cos_2dir = float(np.mean(np.cos(2.0 * dirs_rad)))
    sin_2dir = float(np.mean(np.sin(2.0 * dirs_rad)))

    ss_can = np.zeros(NZ_CANOPY, dtype=np.float64)
    pb_can = np.zeros(NZ_CANOPY, dtype=np.float64)

    if canyon is not None:
        n_ss = min(NZ_CANOPY, len(canyon.ss) - 1)
        n_pb = min(NZ_CANOPY, len(canyon.pb) - 1)
        if n_ss > 0:
            ss_can[:n_ss] = canyon.ss[1:1 + n_ss]
        if n_pb > 0:
            pb_can[:n_pb] = canyon.pb[1:1 + n_pb]
    else:
        heights = params["building_heights"]
        pcts = params["building_percentages"]
        tot = float(sum(pcts)) or 1.0
        for h, p in zip(heights, pcts):
            idx = int(round(h / DZ_U))
            if 1 <= idx <= NZ_CANOPY:
                ss_can[idx - 1] += float(p) / tot
        # pb_can[k] = probability building height >= (k + 1) * DZ_U
        pb_can = np.cumsum(ss_can[::-1])[::-1]

    ac_frac = float(params["BLDAC_FRC"]) * float(params["COOLED_FRC"])

    vec = np.concatenate([
        np.array([
            bs, ws, plan_frac, street_frac,
            float(params["Z0R"]), float(params["Z0G"]), float(params["FRC_URB"]),
            cos_2dir, sin_2dir,
        ], dtype=np.float64),
        ss_can,
        pb_can,
        np.array([
            float(params["CAPR"]), float(params["CAPB"]), float(params["CAPG"]),
            float(params["AKSR"]), float(params["AKSB"]), float(params["AKSG"]),
            float(params["ALBR"]), float(params["ALBB"]), float(params["ALBG"]),
            float(params["EPSR"]), float(params["EPSB"]), float(params["EPSG"]),
            float(params["TGLEND"]),
            float(params["PWIN"]), float(params["BETA"]), float(params["COP"]),
            float(params["SW_COND"]), ac_frac,
            float(params["TARGTEMP"]), float(params["GAPTEMP"]),
            float(params["PERFLO"]), float(params["HSEQUIP_SCALE_FACTOR"]),
        ], dtype=np.float64),
    ])
    assert vec.shape == (D_STATIC,)
    return vec


def pack_dynamic_features(
    u_u, v_u, pt_u, q_u, rho_u, p_sfc,
    swddir, swddif, glw, solar_zenith, solar_azimuth,
    hour, hsequip_mult, rainbl=0.0,
):
    """Packs single-step meteorological forcing into canonical D_DYN vector."""
    zen = float(solar_zenith)
    azi = float(solar_azimuth)
    hr_rad = 2.0 * np.pi * (float(hour) % 24.0) / 24.0

    vec = np.concatenate([
        pad_or_trim(u_u, NZ_CANOPY, mode="edge"),
        pad_or_trim(v_u, NZ_CANOPY, mode="edge"),
        pad_or_trim(pt_u, NZ_CANOPY, mode="edge"),
        pad_or_trim(q_u, NZ_CANOPY, mode="edge"),
        pad_or_trim(rho_u, NZ_CANOPY, mode="edge"),
        np.array([
            float(p_sfc),
            max(0.0, float(swddir)),
            max(0.0, float(swddif)),
            float(glw),
            float(np.cos(zen)),
            float(np.sin(zen) * np.cos(azi)),
            float(np.sin(zen) * np.sin(azi)),
            float(np.sin(hr_rad)),
            float(np.cos(hr_rad)),
            float(hsequip_mult),
            max(0.0, float(rainbl)),
        ], dtype=np.float64),
    ])
    assert vec.shape == (D_DYN,)
    return vec


def pack_targets(coefs, diag):
    """Packs BEP-BEM tendencies and upward_rad diagnostics into canonical D_OUT vector."""
    b_t = pad_or_trim(coefs["b_t"], NZ_CANOPY, mode="zero")
    b_q = pad_or_trim(coefs["b_q"], NZ_CANOPY, mode="zero")
    b_ac = pad_or_trim(coefs["b_ac"], NZ_CANOPY, mode="zero")
    scalars = np.array([
        float(diag["rs_abs"]),
        float(diag["rl_up"]),
        float(diag["grdflx_urb"]),
        float(diag["ts_urb"]),
        float(diag["cm_ac_urb"]),
        float(diag["t_indoor_mean"]),
        float(diag["q_indoor_mean"]),
    ], dtype=np.float64)
    vec = np.concatenate([b_t, b_q, b_ac, scalars])
    assert vec.shape == (D_OUT,)
    return vec


def unpack_targets(y_vec):
    """Unpacks canonical D_OUT vector into structured dict of tendencies & diagnostics."""
    y = np.asarray(y_vec, dtype=np.float64)
    return {
        "b_t": y[SLICE_OUT_BT].copy(),
        "b_q": y[SLICE_OUT_BQ].copy(),
        "b_ac": y[SLICE_OUT_BAC].copy(),
        "rs_abs": float(y[IDX_OUT_RS_ABS]),
        "rl_up": float(y[IDX_OUT_RL_UP]),
        "grdflx_urb": float(y[IDX_OUT_GRDFLX]),
        "ts_urb": float(y[IDX_OUT_TS_URB]),
        "cm_ac_urb": float(y[IDX_OUT_CM_AC]),
        "t_indoor_mean": float(y[IDX_OUT_T_IN]),
        "q_indoor_mean": float(y[IDX_OUT_Q_IN]),
    }


def compute_canopy_masks_np(x_static):
    """
    Computes exact binary canopy masks from raw (unstandardized) x_static (..., D_STATIC):
      - mask_tq (..., NZ_CANOPY): 1 where road (iz=0), walls (pb[iz]>0), or roof directly
        below (iz>0 and ss[iz-1]>0) deposit heat/moisture into air layer iz.
      - mask_ac (..., NZ_CANOPY): 1 where building floors exist (pb[iz]>0) and AC is enabled.
      - ac_enabled (..., 1): 1 where SW_COND > 0.5 and ac_frac > 0.
      - emiss (..., 1): mean urban emissivity (EPSR + EPSB + EPSG) / 3.
    """
    ss = x_static[..., SLICE_STATIC_SS]  # ss[0] = z=5m roof -> deposits into air iz=1
    pb = x_static[..., SLICE_STATIC_PB]  # pb[k] = buildings >= (k+1)*5m -> occupies air iz=k

    mask_tq = (pb > 0.0).astype(np.float64)
    mask_tq[..., 0] = 1.0  # Road always interacts with bottom layer iz=0
    mask_tq[..., 1:] = np.maximum(mask_tq[..., 1:], (ss[..., :-1] > 0.0).astype(np.float64))

    ac_enabled = (
        (x_static[..., IDX_STATIC_SW_COND:IDX_STATIC_SW_COND + 1] > 0.5)
        & (x_static[..., IDX_STATIC_AC_FRAC:IDX_STATIC_AC_FRAC + 1] > 1.0e-8)
    ).astype(np.float64)
    mask_ac = (pb > 0.0).astype(np.float64) * ac_enabled

    emiss = (
        x_static[..., IDX_STATIC_EPSR:IDX_STATIC_EPSR + 1]
        + x_static[..., IDX_STATIC_EPSB:IDX_STATIC_EPSB + 1]
        + x_static[..., IDX_STATIC_EPSG:IDX_STATIC_EPSG + 1]
    ) / 3.0

    return mask_tq, mask_ac, ac_enabled, emiss


class FeatureScaler:
    """
    Leak-free per-feature standardizer for x_static, x_dyn, y, and reduced state s.
    Must be fit EXCLUSIVELY on training-split trajectories and is directly
    serializable to JSON and flat Fortran binary format.
    """

    def __init__(self, eps=1.0e-8):
        self.eps = float(eps)
        self.fitted = False
        self.stats = {}

    @staticmethod
    def _fit_array(arr, min_std=1.0e-6):
        flat = arr.reshape(-1, arr.shape[-1]).astype(np.float64)
        mean = np.mean(flat, axis=0)
        std = np.std(flat, axis=0)
        std = np.where(std < min_std, 1.0, std)
        return mean, std

    def fit(self, x_static, x_dyn, y, state=None):
        """
        Fits standardization statistics strictly on training data.

        Parameters:
            x_static: ndarray of shape (N_ep, D_STATIC)
            x_dyn: ndarray of shape (N_ep, T, D_DYN)
            y: ndarray of shape (N_ep, T, D_OUT)
            state: optional ndarray of shape (N_ep, T, D_STATE)
        """
        s_mean, s_std = self._fit_array(x_static, min_std=1.0e-6)
        d_mean, d_std = self._fit_array(x_dyn, min_std=1.0e-6)

        # Target tendencies span small orders (1e-4 K/s, 1e-7 kg/kg/s) -> lower floor
        y_flat = y.reshape(-1, y.shape[-1]).astype(np.float64)
        y_mean = np.mean(y_flat, axis=0)
        y_std = np.std(y_flat, axis=0)
        # Keep zero-centered scale for strictly sparse high-level tendencies
        # using max of level std and 10% of canopy-level scale so dead levels never explode
        bt_scale = max(float(np.max(y_std[SLICE_OUT_BT])), 1.0e-5)
        bq_scale = max(float(np.max(y_std[SLICE_OUT_BQ])), 1.0e-8)
        bac_scale = max(float(np.max(y_std[SLICE_OUT_BAC])), 1.0e-5)
        y_std[SLICE_OUT_BT] = np.maximum(y_std[SLICE_OUT_BT], 0.1 * bt_scale)
        y_std[SLICE_OUT_BQ] = np.maximum(y_std[SLICE_OUT_BQ], 0.1 * bq_scale)
        y_std[SLICE_OUT_BAC] = np.maximum(y_std[SLICE_OUT_BAC], 0.1 * bac_scale)
        y_std = np.where(y_std < 1.0e-9, 1.0, y_std)

        self.stats = {
            "x_static_mean": s_mean,
            "x_static_std": s_std,
            "x_dyn_mean": d_mean,
            "x_dyn_std": d_std,
            "y_mean": y_mean,
            "y_std": y_std,
        }

        if state is not None:
            st_mean, st_std = self._fit_array(state, min_std=1.0e-6)
            self.stats["state_mean"] = st_mean
            self.stats["state_std"] = st_std
        else:
            self.stats["state_mean"] = np.zeros(D_STATE, dtype=np.float64)
            self.stats["state_std"] = np.ones(D_STATE, dtype=np.float64)

        self.fitted = True
        return self

    def _check(self):
        if not self.fitted:
            raise RuntimeError("FeatureScaler must be fitted on training data before transforming.")

    def transform_static(self, x):
        self._check()
        return (np.asarray(x, dtype=np.float64) - self.stats["x_static_mean"]) / self.stats["x_static_std"]

    def transform_dyn(self, x):
        self._check()
        return (np.asarray(x, dtype=np.float64) - self.stats["x_dyn_mean"]) / self.stats["x_dyn_std"]

    def transform_y(self, y):
        self._check()
        return (np.asarray(y, dtype=np.float64) - self.stats["y_mean"]) / self.stats["y_std"]

    def inverse_transform_y(self, y_norm):
        self._check()
        return np.asarray(y_norm, dtype=np.float64) * self.stats["y_std"] + self.stats["y_mean"]

    def transform_state(self, s):
        self._check()
        return (np.asarray(s, dtype=np.float64) - self.stats["state_mean"]) / self.stats["state_std"]

    def inverse_transform_state(self, s_norm):
        self._check()
        return np.asarray(s_norm, dtype=np.float64) * self.stats["state_std"] + self.stats["state_mean"]

    def to_dict(self):
        self._check()
        return {k: v.tolist() for k, v in self.stats.items()}

    @classmethod
    def from_dict(cls, data):
        sc = cls()
        sc.stats = {k: np.asarray(v, dtype=np.float64) for k, v in data.items()}
        sc.fitted = True
        return sc

    def save_json(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
