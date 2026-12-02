"""
Experiment & Model Catalog for BEP-BEM ML Emulation.

Provides a zero-dependency, reproducible local registry under `experiments/`:
  experiments/
    ├── catalog.csv          # Append-only per-model metrics & provenance ledger
    ├── catalog.json         # Complete machine-readable index (datasets, runs, models)
    ├── LEADERBOARD.md       # Auto-generated directory map, dataset table & ranked leaderboard
    ├── datasets/            # Reusable fingerprinted .npz datasets + lightweight *_meta.json
    └── runs/                # Immutable timestamped per-run folders:
        └── <run_id>/
            ├── run_manifest.json
            ├── benchmark_summary.json
            ├── benchmark_summary.md
            ├── checkpoints/ # Self-describing .pt bundles + scaler.json
            ├── plots/       # Diagnostic PNGs
            └── fortran_export/  # Run-specific .F90, .bin, manifest, parity fixture

Also supports promoting any run's Fortran export to the top-level `fortran/`
directory with an explicit `ACTIVE_EXPORT.json` provenance pointer.
"""

import argparse
import csv
import datetime as dt_mod
import hashlib
import json
import os
import platform
import shutil
import subprocess
import numpy as np
import sklearn
import torch

from .schema import (
    NZ_CANOPY,
    D_STATIC,
    D_DYN,
    D_OUT,
    D_STATE,
    FeatureScaler,
)
from .models import (
    HybridPhysicsGRU,
    ReducedStateMLP,
    PhysicsHybridModel,
    ConservingPhysicsHybridModel,
)
from .baselines import InstantaneousMLP

SCHEMA_VERSION = f"v1_nz{NZ_CANOPY}_s{D_STATIC}_d{D_DYN}_o{D_OUT}_st{D_STATE}"

# Canonical Architecture & Version Lineage Registry
# Every architectural iteration gets an explicit semantic `arch_version` ID so
# runs sharing a Python class name (e.g. cph_v1 vs cph_v2 vs cph_v3) stay distinct.
ARCHITECTURE_REGISTRY = {
    "climatology_v1": {
        "arch_version": "climatology_v1",
        "model_name": "Climatology",
        "arch_type": "tabular_lookup",
        "parent": None,
        "status": "baseline",
        "state_dim": 0,
        "approx_params": 0,
        "fortran_export": False,
        "physics_solver": "None (LCZ x hour-of-day lookup table)",
        "conservation_laws": [],
        "summary": "Zero-skill climatological floor grouped by (LCZ, local hour).",
        "known_gaps": ["No weather sensitivity", "No thermal memory"],
    },
    "instantaneous_mlp_v1": {
        "arch_version": "instantaneous_mlp_v1",
        "model_name": "InstantaneousMLP",
        "arch_type": "instantaneous_mlp",
        "parent": None,
        "status": "baseline",
        "state_dim": 0,
        "approx_params": 37876,
        "fortran_export": False,
        "physics_solver": "PhysicsOutputHead only (masks, SW bounds, SB closure)",
        "conservation_laws": ["canopy_masks", "sw_bounds", "stefan_boltzmann"],
        "summary": "Memoryless 3-layer residual SiLU MLP isolating thermal-inertia penalty.",
        "known_gaps": ["No thermal/water memory", "No surface energy closure"],
    },
    "lagged_hgb_v1": {
        "arch_version": "lagged_hgb_v1",
        "model_name": "LaggedHGB",
        "arch_type": "hist_gradient_boosting",
        "parent": None,
        "status": "baseline",
        "state_dim": 0,
        "approx_params": 0,
        "fortran_export": False,
        "physics_solver": "Causal 1/3/6/12h rolling forcing lags + post-hoc masks/SB",
        "conservation_laws": ["canopy_masks", "stefan_boltzmann"],
        "summary": "Per-target HistGradientBoostingRegressor tabular tree baseline.",
        "known_gaps": ["Not online-PBL stateful", "Not Fortran-exportable"],
    },
    "hybrid_gru_v1": {
        "arch_version": "hybrid_gru_v1",
        "model_name": "HybridPhysicsGRU",
        "arch_type": "hybrid_gru",
        "parent": "instantaneous_mlp_v1",
        "status": "archived",
        "state_dim": 48,
        "approx_params": 51508,
        "fortran_export": True,
        "physics_solver": "Latent 48-dim GRUCell + PhysicsOutputHead + analytical drag",
        "conservation_laws": ["canopy_masks", "sw_bounds", "stefan_boltzmann"],
        "summary": "Compact recurrent latent-memory emulator with instantaneous bypass.",
        "known_gaps": ["Opaque latent state", "No surface energy or HVAC conservation"],
    },
    "reduced_state_mlp_v1": {
        "arch_version": "reduced_state_mlp_v1",
        "model_name": "ReducedStateMLP",
        "arch_type": "reduced_state_mlp",
        "parent": "instantaneous_mlp_v1",
        "status": "archived",
        "state_dim": 11,
        "approx_params": 41627,
        "fortran_export": True,
        "physics_solver": "Explicit 11-dim physical state + PhysicsOutputHead + analytical drag",
        "conservation_laws": ["canopy_masks", "sw_bounds", "stefan_boltzmann"],
        "summary": "Fastest stateful emulator (2.36 us/col) evolving explicit physical temperatures & water.",
        "known_gaps": ["No canopy energy closure", "Unconstrained vertical residuals & HVAC COP"],
    },
    "physics_hybrid_v1": {
        "arch_version": "physics_hybrid_v1",
        "model_name": "PhysicsHybridModel",
        "arch_type": "physics_hybrid",
        "parent": "reduced_state_mlp_v1",
        "status": "archived",
        "state_dim": 11,
        "approx_params": 65558,
        "fortran_export": True,
        "physics_solver": "24 phys feats + analytical Jurges/Louis/vent/water-film + soft EB loss",
        "conservation_laws": ["canopy_masks", "sw_bounds", "stefan_boltzmann", "water_film_mass"],
        "summary": "Prior WRF winner on pre-Phase-0 dataset; analytical convective/evap transfer with free residuals.",
        "known_gaps": ["Free grdflx residual breaks EB", "Free db_t_res creates column heat", "Unconstrained COP"],
    },
    "conserving_physics_hybrid_v1": {
        "arch_version": "conserving_physics_hybrid_v1",
        "model_name": "ConservingPhysicsHybridModel",
        "arch_type": "conserving_physics_hybrid",
        "parent": "physics_hybrid_v1",
        "status": "superseded",
        "state_dim": 11,
        "approx_params": 68138,
        "fortran_export": True,
        "physics_solver": "1-stage D1 (3-way SW/LW) + D2 (Backward Euler RC) + D3 (Indoor ODE) + A/B/C",
        "conservation_laws": [
            "canopy_masks", "sw_bounds", "stefan_boltzmann", "water_film_mass",
            "canopy_eb_closure", "zero_col_integral_res", "hvac_first_law_cop", "indoor_vent_reciprocity",
        ],
        "summary": "First structurally conserving prototype trained on pre-Phase-0 dataset (0.00 W/m2 EB, 0% COP viol).",
        "known_gaps": ["Trained on buggy pre-Phase-0 dataset", "Lacked Robin Predictor-Corrector & window SW transmission"],
    },
    "conserving_physics_hybrid_v2": {
        "arch_version": "conserving_physics_hybrid_v2",
        "model_name": "ConservingPhysicsHybridModel",
        "arch_type": "conserving_physics_hybrid",
        "parent": "conserving_physics_hybrid_v1",
        "status": "superseded",
        "state_dim": 11,
        "approx_params": 68396,
        "fortran_export": True,
        "physics_solver": "2-stage Robin Predictor-Corrector + D1 (4-way SW, 3-way LW) + D2 (thin-skin RC) + D3 (gamma_furn indoor ODE) + A/B/C",
        "conservation_laws": [
            "canopy_masks", "sw_bounds", "stefan_boltzmann", "water_film_mass",
            "canopy_eb_closure", "zero_col_integral_res", "hvac_first_law_cop", "indoor_vent_reciprocity",
        ],
        "summary": "Superseded by v3 (Phase-0 dataset): 32.4 W/m2 H_can, 0.216 K LCZ2 PBL, 1.63e-5 W/m2 EB, 0% COP viol.",
        "known_gaps": [
            "Cool-road multiple canyon reflection missing (wrong AC sign +0.92 vs -1.94 W/m2)",
            "LCZ 1 high-rise AC underprediction (-30.9%) & winter heating (-50.3%)",
            "OOD +5K AC scales sub-linearly (+2.75 vs +4.97 W/m2); c_s_wall clamps 13.5%",
        ],
    },
    "conserving_physics_hybrid_v3": {
        "arch_version": "conserving_physics_hybrid_v3",
        "model_name": "ConservingPhysicsHybridModel",
        "arch_type": "conserving_physics_hybrid",
        "parent": "conserving_physics_hybrid_v2",
        "status": "superseded",
        "state_dim": 11,
        "approx_params": 68396,
        "fortran_export": True,
        "physics_solver": "v2 + Analytical Thermostat/Humidistat BEM HVAC Law (Option 1) + Recentered/Tightened RC Multipliers (Option 3)",
        "conservation_laws": [
            "canopy_masks", "sw_bounds", "stefan_boltzmann", "water_film_mass",
            "canopy_eb_closure", "zero_col_integral_res", "hvac_first_law_cop",
            "indoor_vent_reciprocity", "thermostat_deadband_zero_leakage",
        ],
        "summary": "Superseded by v4: 26.5 W/m2 H_can, 2.77 W/m2 C_AC, 0.170 K LCZ2 PBL, 2.98x nested / 3.56x d03 16-day NYC 3D WRF speedup.",
        "known_gaps": [
            "Cool-road multiple canyon reflection (Option 2) not yet added (AC delta -1.11 vs +0.92 W/m2)",
            "LCZ 6 dry arid AC underprediction (-28.1%, theta0 0.516 K); u_deep_road clamps 14.2%",
            "Trained with dt=300s hc cap & hut=z_max diffuse SW; omitted AC latent exhaust in b_q",
        ],
    },
    "conserving_physics_hybrid_v4": {
        "arch_version": "conserving_physics_hybrid_v4",
        "model_name": "ConservingPhysicsHybridModel",
        "arch_type": "conserving_physics_hybrid",
        "parent": "conserving_physics_hybrid_v3",
        "status": "active_wrf",
        "state_dim": 11,
        "approx_params": 68396,
        "fortran_export": True,
        "physics_solver": (
            "v3 + WRF-Compatible Uncapped Wall/Window Jurges hc + Closed-Form 2D Canyon SW/LW Radiosity "
            "(Option 2, exact roof SW + WRF icBEP z_max+10m) + AC Latent Exhaust bq_ac + Widened u_deep_road + "
            "Nighttime/Relative Flux Regime-Balanced Loss"
        ),
        "conservation_laws": [
            "canopy_masks", "sw_bounds", "stefan_boltzmann", "water_film_mass",
            "canopy_eb_closure", "zero_col_integral_res", "hvac_first_law_cop",
            "indoor_vent_reciprocity", "thermostat_deadband_zero_leakage",
            "ac_latent_moisture_closure", "canyon_2d_radiosity_conservation",
        ],
        "summary": (
            "Active promoted WRF model: 0.2869 Norm RMSE, 0.822 K T_s, 0.059 K LCZ2 PBL, 0.070 K OOD +5K, "
            "0.270 K LCZ6 Dry Arid, Cool-Road sign FIXED (+1.62 vs +0.67 W/m2), 0.22% u_deep_road clamp, "
            "0.00 W/m2 EB, 0.0% COP viol, 9.83 us/col compiled gfortran -O3."
        ),
        "known_gaps": [
            "LCZ 1 extreme heatwave PBL (-0.69 K) & c_s_wall lower-bound clamping (36.7%) under uncapped hc_wall",
            "Rooftop PV panels and vegetated green roofs not yet implemented",
        ],
    },
    "conserving_physics_hybrid_v5": {
        "arch_version": "conserving_physics_hybrid_v5",
        "model_name": "ConservingPhysicsHybridModel",
        "arch_type": "conserving_physics_hybrid",
        "parent": "conserving_physics_hybrid_v4",
        "status": "experimental",
        "state_dim": 11,
        "approx_params": 68396,
        "fortran_export": True,
        "physics_solver": (
            "v4 + Exact Implicit Stage-2 Wall Corrector (h_ext = hc_wall_tot with fixed DZ_U Jacobian, "
            "final bt_wall/grdflx evaluated at solved T_wall^{n+1}) + Thin-Wall RC Centering (1.5 cm skin, 15 cm core)"
        ),
        "conservation_laws": [
            "canopy_masks", "sw_bounds", "stefan_boltzmann", "water_film_mass",
            "canopy_eb_closure", "zero_col_integral_res", "hvac_first_law_cop",
            "indoor_vent_reciprocity", "thermostat_deadband_zero_leakage",
            "ac_latent_moisture_closure", "canyon_2d_radiosity_conservation",
            "implicit_stage2_wall_enthalpy_closure",
        ],
        "summary": (
            "Unconditionally stable implicit Stage-2 wall corrector eliminating the 5x Stage-1 wall damping "
            "underestimate and 36.7% c_s_wall lower-bound clamping in tall LCZ 1 canyons while preserving "
            "exact 0.00 W/m^2 First-Law conservation."
        ),
        "known_gaps": [
            "Rooftop PV panels and vegetated green roofs not yet implemented",
        ],
    },
}


def infer_arch_version(model_name, arch_type="", n_params=0, run_id="", init_kwargs=None):
    """Resolves canonical semantic `arch_version` for new or historical catalog entries."""
    at = str(arch_type or model_name).lower()
    np_i = int(n_params or 0)
    kw = init_kwargs or {}
    if at in ("tabular_lookup", "climatology"):
        return "climatology_v1"
    if at in ("instantaneous_mlp", "instantaneousmlp"):
        return "instantaneous_mlp_v1"
    if at in ("hist_gradient_boosting", "laggedhgb", "laggedtabularbaseline"):
        return "lagged_hgb_v1"
    if at in ("hybrid_gru", "hybridphysicsgru"):
        return "hybrid_gru_v1"
    if at in ("reduced_state_mlp", "reducedstatemlp"):
        return "reduced_state_mlp_v1"
    if at in ("physics_hybrid", "physicshybridmodel"):
        return "physics_hybrid_v1"
    if at in ("conserving_physics_hybrid", "conservingphysicshybridmodel"):
        if kw.get("implicit_wall_corrector") or "_v5" in str(run_id).lower():
            return "conserving_physics_hybrid_v5"
        if (
            kw.get("use_2d_radiosity")
            or kw.get("use_ac_latent_exhaust")
            or kw.get("uncapped_wall_hc")
            or kw.get("rc_v4_bounds")
            or "_v4" in str(run_id).lower()
        ):
            return "conserving_physics_hybrid_v4"
        if kw.get("use_analytical_hvac") or kw.get("rc_v3_bounds") or "_v3" in str(run_id).lower():
            return "conserving_physics_hybrid_v3"
        if np_i == 68138 or "full_first_law" in str(run_id):
            return "conserving_physics_hybrid_v1"
        return "conserving_physics_hybrid_v2"
    return f"{at}_v1"


CATALOG_CSV_COLUMNS = [
    "run_id",
    "timestamp_utc",
    "tag",
    "git_sha",
    "git_dirty",
    "dataset_id",
    "dataset_hash",
    "n_train_eps",
    "n_val_eps",
    "n_test_eps",
    "n_days",
    "model_name",
    "arch_type",
    "arch_version",
    "n_params",
    "is_winner",
    "train_wall_s",
    "val_norm_rmse",
    "best_epoch",
    "test_norm_rmse",
    "test_H_can_rmse",
    "test_night_H_can_rmse",
    "test_ts_urb_rmse",
    "test_night_ts_urb_rmse",
    "test_grdflx_rmse",
    "test_cm_ac_rmse",
    "test_t_in_rmse",
    "test_rs_abs_r2",
    "test_rl_up_r2",
    "test_eb_rmse",
    "test_eb_bias",
    "test_cop_viol_pct",
    "pbl_days",
    "pbl_stable",
    "pbl_theta0_rmse",
    "pbl_theta0_bias",
    "pbl_theta_prof_rmse",
    "pbl_ts_urb_rmse",
    "pbl_cum_ac_bias_pct",
    "us_per_col_10k",
    "speedup_vs_py_10k",
    "fortran_parity_norm_err",
    "fortran_parity_pass",
    "audit_bt_res_pct",
    "audit_cool_roof_dth0_err",
    "audit_cool_road_ac_sign_ok",
    "audit_lcz1_theta0_rmse",
    "audit_winter_theta0_rmse",
    "audit_ood5k_theta0_rmse",
    "run_dir",
    "checkpoint_path",
    "fortran_dir",
    "notes",
]


def count_parameters(model):
    """Returns total trainable parameter count for a PyTorch model (0 for non-PyTorch)."""
    if isinstance(model, torch.nn.Module):
        return int(sum(p.numel() for p in model.parameters()))
    return 0


def compute_file_sha256(path, n_chars=12):
    """Computes truncated SHA-256 hex digest of a file using streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:n_chars]


def get_git_provenance(repo_root=None):
    """Captures current git commit SHA, branch, and dirty flag safely."""
    cwd = repo_root or os.getcwd()
    out = {"git_sha": "unknown", "git_branch": "unknown", "git_dirty": False}
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short=10", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        br = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        st = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        out["git_sha"] = sha
        out["git_branch"] = br
        out["git_dirty"] = bool(st)
    except Exception:
        pass
    return out


def get_environment_provenance():
    """Captures software and hardware environment versions for reproducibility."""
    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
        "platform": platform.platform(),
        "cpu_count": int(os.cpu_count() or 1),
        "schema_version": SCHEMA_VERSION,
    }


def _extract_model_init_kwargs(model):
    """Extracts architecture-specific constructor hyperparameters for self-describing checkpoints."""
    if isinstance(model, HybridPhysicsGRU):
        return {
            "static_dim": int(model.static_dim),
            "hidden_dim": int(model.hidden_dim),
            "mlp_dim": int(model.mlp_dim),
        }
    if isinstance(model, ReducedStateMLP):
        return {
            "hidden_dim": int(model.hidden_dim),
            "delta_scale": float(model.delta_scale),
        }
    if isinstance(model, PhysicsHybridModel):
        return {
            "hidden_dim": int(model.hidden_dim),
            "delta_scale": float(model.delta_scale),
            "dt": float(model.dt),
        }
    if isinstance(model, ConservingPhysicsHybridModel):
        return {
            "hidden_dim": int(model.hidden_dim),
            "delta_scale": float(model.delta_scale),
            "dt": float(model.dt),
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
    if isinstance(model, InstantaneousMLP):
        return {
            "hidden_dim": int(model.hidden_dim),
        }
    raise TypeError(f"Unsupported model class for checkpoint bundling: {type(model).__name__}")


def save_model_checkpoint(path, model, scaler, history=None, metadata=None):
    """
    Saves a self-describing PyTorch checkpoint bundle containing architecture
    type, constructor hyperparameters, schema version, scaler statistics,
    training history, metadata, and model weights.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    bundle = {
        "checkpoint_format": "bep_bem_ml_v1",
        "arch_name": getattr(model, "arch_name", type(model).__name__.lower()),
        "model_class": type(model).__name__,
        "init_kwargs": _extract_model_init_kwargs(model),
        "n_params": count_parameters(model),
        "schema_version": SCHEMA_VERSION,
        "state_dict": model.state_dict(),
        "scaler_dict": scaler.to_dict(),
        "train_history": history or {},
        "metadata": metadata or {},
    }
    torch.save(bundle, path)
    return path


def load_model_checkpoint(path):
    """
    Reconstructs (model, scaler, metadata, history) cleanly from a self-describing
    checkpoint saved by save_model_checkpoint().
    """
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    if "checkpoint_format" not in bundle or "model_class" not in bundle:
        raise ValueError(f"File '{path}' is a raw state_dict, not a self-describing checkpoint bundle.")

    scaler = FeatureScaler.from_dict(bundle["scaler_dict"])
    cls_name = bundle["model_class"]
    kw = bundle["init_kwargs"]

    if cls_name == "HybridPhysicsGRU":
        model = HybridPhysicsGRU(scaler.stats["y_mean"], scaler.stats["y_std"], **kw)
    elif cls_name == "ReducedStateMLP":
        model = ReducedStateMLP(
            scaler.stats["y_mean"], scaler.stats["y_std"],
            scaler.stats["state_mean"], scaler.stats["state_std"],
            **kw,
        )
    elif cls_name == "PhysicsHybridModel":
        model = PhysicsHybridModel(
            scaler.stats["y_mean"], scaler.stats["y_std"],
            scaler.stats["state_mean"], scaler.stats["state_std"],
            **kw,
        )
    elif cls_name == "ConservingPhysicsHybridModel":
        model = ConservingPhysicsHybridModel(
            scaler.stats["y_mean"], scaler.stats["y_std"],
            scaler.stats["state_mean"], scaler.stats["state_std"],
            **kw,
        )
    elif cls_name == "InstantaneousMLP":
        model = InstantaneousMLP(scaler.stats["y_mean"], scaler.stats["y_std"], **kw)
    else:
        raise ValueError(f"Unknown model_class in checkpoint: {cls_name}")

    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return model, scaler, bundle.get("metadata", {}), bundle.get("train_history", {})


class RunContext:
    """Container holding standardized paths and provenance for a single training run."""

    def __init__(self, run_id, run_dir, tag, timestamp_utc, config, dataset_info, provenance, notes=""):
        self.run_id = run_id
        self.run_dir = run_dir
        self.tag = tag
        self.timestamp_utc = timestamp_utc
        self.config = config
        self.dataset_info = dataset_info
        self.provenance = provenance
        self.notes = notes

        self.checkpoints_dir = os.path.join(run_dir, "checkpoints")
        self.plots_dir = os.path.join(run_dir, "plots")
        self.fortran_dir = os.path.join(run_dir, "fortran_export")
        self.manifest_path = os.path.join(run_dir, "run_manifest.json")

        for d in (self.run_dir, self.checkpoints_dir, self.plots_dir, self.fortran_dir):
            os.makedirs(d, exist_ok=True)


class ExperimentCatalog:
    """
    Manages the `experiments/` directory structure, dataset registry, immutable
    per-run folders, append-only `catalog.csv`, machine-readable `catalog.json`,
    auto-generated `LEADERBOARD.md`, and promotion to `fortran/`.
    """

    def __init__(self, experiments_dir, repo_root=None):
        self.experiments_dir = os.path.abspath(experiments_dir)
        self.repo_root = os.path.abspath(repo_root or os.path.dirname(self.experiments_dir))
        self.datasets_dir = os.path.join(self.experiments_dir, "datasets")
        self.runs_dir = os.path.join(self.experiments_dir, "runs")
        self.figures_dir = os.path.join(self.experiments_dir, "figures")
        self.catalog_csv = os.path.join(self.experiments_dir, "catalog.csv")
        self.catalog_json = os.path.join(self.experiments_dir, "catalog.json")
        self.architectures_json = os.path.join(self.experiments_dir, "architectures.json")
        self.architectures_md = os.path.join(self.experiments_dir, "ARCHITECTURES.md")
        self.research_log_md = os.path.join(self.experiments_dir, "RESEARCH_LOG.md")
        self.leaderboard_md = os.path.join(self.experiments_dir, "LEADERBOARD.md")

        for d in (self.experiments_dir, self.datasets_dir, self.runs_dir, self.figures_dir):
            os.makedirs(d, exist_ok=True)

    def _rel(self, path):
        if not path:
            return ""
        try:
            return os.path.relpath(os.path.abspath(path), self.repo_root).replace("\\", "/")
        except ValueError:
            return os.path.abspath(path).replace("\\", "/")

    def _load_catalog_json(self):
        if os.path.exists(self.catalog_json):
            with open(self.catalog_json, "r", encoding="utf-8") as f:
                return json.load(f)
        return {
            "catalog_version": "1.0",
            "schema_version": SCHEMA_VERSION,
            "datasets": {},
            "runs": {},
            "active_fortran_export": None,
        }

    def _save_catalog_json(self, data):
        with open(self.catalog_json, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def register_dataset(self, npz_path, dataset_id=None, notes=""):
        """
        Inspects and fingerprints a .npz dataset, writes a lightweight companion
        `*_meta.json` beside it, and records it in `catalog.json`.
        """
        abs_path = os.path.abspath(npz_path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"Dataset file not found: {abs_path}")

        ds_id = dataset_id or os.path.splitext(os.path.basename(abs_path))[0]
        file_hash = compute_file_sha256(abs_path)
        size_mb = round(os.path.getsize(abs_path) / (1024.0 * 1024.0), 2)

        with np.load(abs_path, allow_pickle=False) as d:
            n_eps, n_steps, d_dyn = d["x_dyn"].shape
            d_static = int(d["x_static"].shape[-1])
            d_out = int(d["y"].shape[-1])
            dt_val = float(d["dt"])
            nz_can = int(d["nz_canopy"])
            splits = d["splits"]
            meta_list = json.loads(str(d["metadata_json"]))

        split_counts = {
            s: int(np.sum(splits == s)) for s in ("train", "val", "test")
        }
        regimes = {}
        lcz_counts = {}
        n_continuous = 0
        for m in meta_list:
            regimes[m["regime"]] = regimes.get(m["regime"], 0) + 1
            lcz_key = f"LCZ_{m['lcz_id']}"
            lcz_counts[lcz_key] = lcz_counts.get(lcz_key, 0) + 1
            if m.get("is_continuous", False):
                n_continuous += 1

        info = {
            "dataset_id": ds_id,
            "sha256_12": file_hash,
            "path": self._rel(abs_path),
            "size_mb": size_mb,
            "n_episodes": int(n_eps),
            "n_steps": int(n_steps),
            "n_days": round(n_steps * dt_val / 86400.0, 2),
            "total_timesteps": int(n_eps * n_steps),
            "dt_s": dt_val,
            "nz_canopy": nz_can,
            "dims": {"d_static": d_static, "d_dyn": d_dyn, "d_out": d_out},
            "splits": split_counts,
            "n_continuous_morph": int(n_continuous),
            "n_pure_lcz": int(n_eps - n_continuous),
            "regime_counts": regimes,
            "lcz_counts": dict(sorted(lcz_counts.items())),
            "registered_utc": dt_mod.datetime.now(dt_mod.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "notes": notes,
        }

        meta_path = os.path.splitext(abs_path)[0] + "_meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)

        cat = self._load_catalog_json()
        cat["datasets"][ds_id] = info
        self._save_catalog_json(cat)
        return info

    def create_run(self, tag, config, dataset_info, notes="", run_id=None, timestamp_utc=None):
        """Creates an immutable per-run directory and provenance RunContext."""
        now_utc = timestamp_utc or dt_mod.datetime.now(dt_mod.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        safe_tag = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(tag)).strip("_") or "run"
        if run_id is None:
            ts_slug = now_utc.replace("-", "").replace(":", "").replace("T", "_").rstrip("Z")
            run_id = f"{ts_slug}_{safe_tag}"

        run_dir = os.path.join(self.runs_dir, run_id)
        prov = {
            **get_git_provenance(self.repo_root),
            **get_environment_provenance(),
        }
        return RunContext(
            run_id=run_id,
            run_dir=run_dir,
            tag=safe_tag,
            timestamp_utc=now_utc,
            config=config,
            dataset_info=dataset_info,
            provenance=prov,
            notes=notes,
        )

    def _upsert_csv_rows(self, new_rows):
        existing = []
        if os.path.exists(self.catalog_csv):
            with open(self.catalog_csv, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                existing = list(reader)

        new_keys = {(r["run_id"], r["model_name"]) for r in new_rows}
        kept = [r for r in existing if (r.get("run_id"), r.get("model_name")) not in new_keys]
        all_rows = kept + new_rows

        with open(self.catalog_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CATALOG_CSV_COLUMNS)
            writer.writeheader()
            for row in all_rows:
                writer.writerow({col: row.get(col, "") for col in CATALOG_CSV_COLUMNS})

    def record_run(
        self,
        run_ctx,
        summary_payload,
        model_meta=None,
        train_times=None,
        histories=None,
        checkpoint_paths=None,
    ):
        """
        Records a completed run into:
          1. `<run_dir>/run_manifest.json`
          2. `experiments/catalog.json`
          3. `experiments/catalog.csv` (1 structured row per model)
          4. `experiments/LEADERBOARD.md`
        """
        model_meta = model_meta or {}
        train_times = train_times or {}
        histories = histories or {}
        checkpoint_paths = checkpoint_paths or {}

        offline = summary_payload.get("offline_metrics", {})
        online = summary_payload.get("online_pbl_metrics", {})
        latency = summary_payload.get("latency", {}).get("models", {})
        f_exp = summary_payload.get("fortran_export", {})
        winner = summary_payload.get("winner", "")
        cfg = summary_payload.get("config", run_ctx.config)
        ds = run_ctx.dataset_info or {}
        prov = run_ctx.provenance

        # Build run manifest with full directory & artifact index
        manifest = {
            "run_id": run_ctx.run_id,
            "tag": run_ctx.tag,
            "timestamp_utc": run_ctx.timestamp_utc,
            "notes": run_ctx.notes,
            "winner": winner,
            "total_wall_seconds": summary_payload.get("total_wall_seconds"),
            "provenance": prov,
            "dataset": {
                "dataset_id": ds.get("dataset_id", ""),
                "sha256_12": ds.get("sha256_12", ""),
                "path": ds.get("path", ""),
                "splits": ds.get("splits", {}),
                "n_days": ds.get("n_days", cfg.get("n_days")),
            },
            "config": cfg,
            "models": {},
            "artifacts": {
                "run_dir": self._rel(run_ctx.run_dir),
                "benchmark_summary_json": self._rel(os.path.join(run_ctx.run_dir, "benchmark_summary.json")),
                "benchmark_summary_md": self._rel(os.path.join(run_ctx.run_dir, "benchmark_summary.md")),
                "checkpoints_dir": self._rel(run_ctx.checkpoints_dir),
                "plots_dir": self._rel(run_ctx.plots_dir),
                "fortran_dir": self._rel(run_ctx.fortran_dir),
                "plots": [self._rel(p) for p in summary_payload.get("plots", [])],
            },
            "fortran_export": {
                "exported_model": winner,
                "parity": f_exp.get("parity", {}),
                "module_path": self._rel(f_exp.get("module_path", "")),
                "bin_path": self._rel(f_exp.get("bin_path", "")),
            },
        }

        csv_rows = []
        for m_name, om in offline.items():
            mm = model_meta.get(m_name, {})
            hist = histories.get(m_name, {})
            val_curve = hist.get("val_rmse", []) if isinstance(hist, dict) else []
            finite_pairs = [(i, float(v)) for i, v in enumerate(val_curve) if np.isfinite(v)]
            if finite_pairs:
                best_i, val_best = min(finite_pairs, key=lambda kv: kv[1])
                best_ep = best_i + 1
            else:
                val_best = mm.get("val_norm_rmse", "")
                best_ep = mm.get("best_epoch", "")

            pbl = online.get(m_name, {})
            lat_10k = latency.get(m_name, {}).get("10000", {})
            is_win = (m_name == winner)
            parity = f_exp.get("parity", {}) if is_win else {}
            ckpt_rel = self._rel(checkpoint_paths.get(m_name, ""))

            arch_type_val = mm.get("arch_type", m_name)
            n_params_val = mm.get("n_params", 0)
            arch_ver_val = mm.get("arch_version") or infer_arch_version(
                m_name, arch_type_val, n_params_val, run_ctx.run_id, init_kwargs=mm.get("init_kwargs")
            )

            manifest["models"][m_name] = {
                "arch_type": arch_type_val,
                "arch_version": arch_ver_val,
                "n_params": n_params_val,
                "init_kwargs": mm.get("init_kwargs", {}),
                "is_winner": is_win,
                "train_wall_s": train_times.get(m_name),
                "val_norm_rmse": val_best if val_best != "" else None,
                "best_epoch": best_ep if best_ep != "" else None,
                "checkpoint_path": ckpt_rel,
            }

            def _fmt(v, nd=4):
                if v is None or v == "":
                    return ""
                if isinstance(v, (bool, np.bool_)):
                    return "TRUE" if v else "FALSE"
                if isinstance(v, (int, np.integer)):
                    return str(int(v))
                if isinstance(v, (float, np.floating)):
                    return f"{float(v):.{nd}f}"
                return str(v)

            csv_rows.append({
                "run_id": run_ctx.run_id,
                "timestamp_utc": run_ctx.timestamp_utc,
                "tag": run_ctx.tag,
                "git_sha": prov.get("git_sha", ""),
                "git_dirty": "TRUE" if prov.get("git_dirty") else "FALSE",
                "dataset_id": ds.get("dataset_id", ""),
                "dataset_hash": ds.get("sha256_12", ""),
                "n_train_eps": ds.get("splits", {}).get("train", ""),
                "n_val_eps": ds.get("splits", {}).get("val", ""),
                "n_test_eps": ds.get("splits", {}).get("test", ""),
                "n_days": ds.get("n_days", cfg.get("n_days", "")),
                "model_name": m_name,
                "arch_type": arch_type_val,
                "arch_version": arch_ver_val,
                "n_params": n_params_val,
                "is_winner": "TRUE" if is_win else "FALSE",
                "train_wall_s": _fmt(train_times.get(m_name), 1),
                "val_norm_rmse": _fmt(val_best, 4),
                "best_epoch": _fmt(best_ep, 0),
                "test_norm_rmse": _fmt(om.get("norm_rmse"), 4),
                "test_H_can_rmse": _fmt(om.get("H_can_Wm2", {}).get("rmse"), 2),
                "test_night_H_can_rmse": _fmt(om.get("night_H_can_rmse"), 2),
                "test_ts_urb_rmse": _fmt(om.get("ts_urb_K", {}).get("rmse"), 3),
                "test_night_ts_urb_rmse": _fmt(om.get("night_ts_urb_rmse"), 3),
                "test_grdflx_rmse": _fmt(om.get("grdflx_Wm2", {}).get("rmse"), 2),
                "test_cm_ac_rmse": _fmt(om.get("cm_ac_Wm2", {}).get("rmse"), 2),
                "test_t_in_rmse": _fmt(om.get("t_indoor_K", {}).get("rmse"), 3),
                "test_rs_abs_r2": _fmt(om.get("rs_abs_Wm2", {}).get("r2"), 4),
                "test_rl_up_r2": _fmt(om.get("rl_up_Wm2", {}).get("r2"), 4),
                "test_eb_rmse": _fmt(om.get("conservation", {}).get("eb_rmse_Wm2"), 2),
                "test_eb_bias": _fmt(om.get("conservation", {}).get("eb_bias_Wm2"), 2),
                "test_cop_viol_pct": _fmt(om.get("conservation", {}).get("cop_viol_pct"), 2),
                "pbl_days": cfg.get("pbl_days", "") if pbl else "",
                "pbl_stable": _fmt(pbl.get("stable")) if pbl else "",
                "pbl_theta0_rmse": _fmt(pbl.get("theta_bot_rmse_K"), 3),
                "pbl_theta0_bias": _fmt(pbl.get("theta_bot_bias_K"), 3),
                "pbl_theta_prof_rmse": _fmt(pbl.get("pbl_theta_rmse_K"), 3),
                "pbl_ts_urb_rmse": _fmt(pbl.get("ts_urb_rmse_K"), 3),
                "pbl_cum_ac_bias_pct": _fmt(pbl.get("cum_ac_bias_pct"), 2),
                "us_per_col_10k": _fmt(lat_10k.get("us_per_col"), 2),
                "speedup_vs_py_10k": _fmt(lat_10k.get("speedup_vs_python_bep_bem"), 0),
                "fortran_parity_norm_err": f"{parity['max_norm_err']:.3e}" if "max_norm_err" in parity else "",
                "fortran_parity_pass": _fmt(parity.get("passed")) if "passed" in parity else "",
                "run_dir": self._rel(run_ctx.run_dir),
                "checkpoint_path": ckpt_rel,
                "fortran_dir": self._rel(run_ctx.fortran_dir) if is_win else "",
                "notes": run_ctx.notes,
            })

        with open(run_ctx.manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        cat = self._load_catalog_json()
        cat["runs"][run_ctx.run_id] = manifest
        self._save_catalog_json(cat)

        self._upsert_csv_rows(csv_rows)
        self.sync_architecture_registry()
        self.rebuild_leaderboard()
        return manifest

    def promote_to_fortran(self, run_id, target_fortran_dir):
        """
        Copies a run's `fortran_export/` files to the top-level `fortran/`
        directory and records `ACTIVE_EXPORT.json` so the active WRF module's
        exact origin is always traceable.
        """
        cat = self._load_catalog_json()
        if run_id not in cat["runs"]:
            raise KeyError(f"Run '{run_id}' not found in catalog.")
        run_info = cat["runs"][run_id]
        src_dir = os.path.join(self.repo_root, run_info["artifacts"]["fortran_dir"])
        dst_dir = os.path.abspath(target_fortran_dir)
        os.makedirs(dst_dir, exist_ok=True)

        copied = []
        for fname in os.listdir(src_dir):
            src_f = os.path.join(src_dir, fname)
            if os.path.isfile(src_f):
                shutil.copy2(src_f, os.path.join(dst_dir, fname))
                copied.append(fname)

        active_info = {
            "promoted_utc": dt_mod.datetime.now(dt_mod.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "run_id": run_id,
            "tag": run_info.get("tag", ""),
            "model_name": run_info.get("winner", ""),
            "git_sha": run_info.get("provenance", {}).get("git_sha", ""),
            "dataset_id": run_info.get("dataset", {}).get("dataset_id", ""),
            "parity": run_info.get("fortran_export", {}).get("parity", {}),
            "source_dir": run_info["artifacts"]["fortran_dir"],
            "files": sorted(copied),
        }
        with open(os.path.join(dst_dir, "ACTIVE_EXPORT.json"), "w", encoding="utf-8") as f:
            json.dump(active_info, f, indent=2)

        cat["active_fortran_export"] = active_info
        self._save_catalog_json(cat)
        self.rebuild_leaderboard()
        return active_info

    def sync_architecture_registry(self):
        """
        Writes `experiments/architectures.json` and regenerates
        `experiments/ARCHITECTURES.md` combining canonical specs with best
        observed benchmark runs from `catalog.csv`.
        """
        rows = []
        if os.path.exists(self.catalog_csv):
            with open(self.catalog_csv, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))

        # Backfill arch_version in memory for older rows
        by_arch = {}
        for r in rows:
            av = r.get("arch_version") or infer_arch_version(
                r.get("model_name", ""), r.get("arch_type", ""), r.get("n_params", 0), r.get("run_id", "")
            )
            by_arch.setdefault(av, []).append(r)

        registry_out = {}
        for av, spec in ARCHITECTURE_REGISTRY.items():
            entry = dict(spec)
            arch_rows = by_arch.get(av, [])
            entry["n_logged_runs"] = len(arch_rows)
            if arch_rows:
                def _rk(r):
                    pbl_v = float(r["pbl_theta0_rmse"]) if r.get("pbl_theta0_rmse") else 999.0
                    tst_v = float(r["test_H_can_rmse"]) if r.get("test_H_can_rmse") else 9999.0
                    return (pbl_v, tst_v)
                best = min(arch_rows, key=_rk)
                entry["best_run"] = {
                    "run_id": best.get("run_id", ""),
                    "dataset_id": best.get("dataset_id", ""),
                    "test_H_can_rmse": best.get("test_H_can_rmse", ""),
                    "test_ts_urb_rmse": best.get("test_ts_urb_rmse", ""),
                    "test_eb_rmse": best.get("test_eb_rmse", ""),
                    "test_cop_viol_pct": best.get("test_cop_viol_pct", ""),
                    "pbl_theta0_rmse": best.get("pbl_theta0_rmse", ""),
                    "us_per_col_10k": best.get("us_per_col_10k", ""),
                }
            else:
                entry["best_run"] = None
            registry_out[av] = entry

        with open(self.architectures_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "schema_version": SCHEMA_VERSION,
                    "updated_utc": dt_mod.datetime.now(dt_mod.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "architectures": registry_out,
                },
                f,
                indent=2,
            )
        return self.rebuild_architecture_registry(registry_out)

    def rebuild_architecture_registry(self, registry_out=None):
        """Renders `experiments/ARCHITECTURES.md` from `experiments/architectures.json`."""
        if registry_out is None:
            if os.path.exists(self.architectures_json):
                with open(self.architectures_json, "r", encoding="utf-8") as f:
                    registry_out = json.load(f).get("architectures", ARCHITECTURE_REGISTRY)
            else:
                registry_out = ARCHITECTURE_REGISTRY

        lines = [
            "# BEP-BEM ML Architecture & Lineage Registry",
            "",
            f"*Auto-generated by `bep_bem_offline.ml.catalog` · Schema: `{SCHEMA_VERSION}`*",
            "",
            "---",
            "",
            "## 1. Architecture Lineage Tree",
            "",
            "```text",
            "climatology_v1          (lookup baseline)",
            "lagged_hgb_v1           (causal lagged tree baseline)",
            "instantaneous_mlp_v1    (memoryless residual MLP)",
            " ├── hybrid_gru_v1                (48-dim latent GRU)",
            " └── reduced_state_mlp_v1         (11-dim explicit physical state)",
            "      └── physics_hybrid_v1       (+24 phys feats, analytical Jurges/Louis/vent/water)",
            "           └── conserving_physics_hybrid_v1     (1-stage D1/D2/D3 + A/B/C exact conservation)",
            "                └── conserving_physics_hybrid_v2  (2-stage Robin PC, 4-way SW, gamma_furn)",
            "                     └── conserving_physics_hybrid_v3  [ACTIVE WRF] (+Analytical HVAC, Recentered/Tight RC)",
            "```",
            "",
            "## 2. Registered Model Architectures",
            "",
            "| Arch Version | Status | Parent | Params | State | Fortran | Conservation Laws | Best Run (`H_can` / PBL $\\theta_0$ / EB) |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |",
        ]

        for av, spec in registry_out.items():
            p_str = f"{int(spec['approx_params']):,}" if spec.get("approx_params") else "—"
            f_str = "Yes" if spec.get("fortran_export") else "No"
            laws = ", ".join(spec.get("conservation_laws", [])) or "none"
            br = spec.get("best_run")
            if br:
                br_s = (
                    f"`{br['run_id']}` "
                    f"({br.get('test_H_can_rmse') or '—'} W/m² / "
                    f"{br.get('pbl_theta0_rmse') or '—'} K / "
                    f"{br.get('test_eb_rmse') or '—'} W/m²)"
                )
            else:
                br_s = "—"
            lines.append(
                f"| `{av}` | **{spec.get('status', '')}** | `{spec.get('parent') or '—'}` | "
                f"{p_str} | {spec.get('state_dim', 0)} | {f_str} | {laws} | {br_s} |"
            )

        lines.extend([
            "",
            "## 3. Per-Architecture Design Notes & Audited Gaps",
            "",
        ])
        for av, spec in registry_out.items():
            lines.append(f"### `{av}` (`{spec.get('model_name', '')}` · `{spec.get('status', '')}`)")
            lines.append(f"- **Solver / Structure:** {spec.get('physics_solver', '')}")
            lines.append(f"- **Summary:** {spec.get('summary', '')}")
            gaps = spec.get("known_gaps", [])
            if gaps:
                lines.append(f"- **Known Gaps / Audit Findings:** {'; '.join(gaps)}")
            lines.append("")

        with open(self.architectures_md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return self.architectures_md

    @staticmethod
    def _extract_audit_csv_fields(audit_report):
        """Extracts flat summary fields from a 4-part faithfulness audit report for catalog.csv."""
        d1 = audit_report.get("diag1_params_residuals", {})
        d2 = audit_report.get("diag2_interventions", {})
        d3 = audit_report.get("diag3_multi_pbl", {})
        d4 = audit_report.get("diag4_ood_warming", {})

        cr = d2.get("Cool Roof (ALBR +0.40)", {})
        cr_err = ""
        if "d_theta0_emu_K" in cr and "d_theta0_truth_K" in cr:
            cr_err = f"{abs(float(cr['d_theta0_emu_K']) - float(cr['d_theta0_truth_K'])):.3f}"

        crd = d2.get("Cool Road (ALBG +0.30)", {})
        crd_ok = ""
        if "d_cmac_emu_Wm2" in crd and "d_cmac_truth_Wm2" in crd:
            same_sign = (float(crd["d_cmac_emu_Wm2"]) * float(crd["d_cmac_truth_Wm2"])) > 0.0
            crd_ok = "TRUE" if same_sign else "FALSE"

        lcz1 = d3.get("LCZ1_heatwave", {})
        wint = d3.get("LCZ2_cold_snap", {})

        return {
            "audit_bt_res_pct": f"{float(d1['bt_res_rms_ratio_pct']):.2f}" if "bt_res_rms_ratio_pct" in d1 else "",
            "audit_cool_roof_dth0_err": cr_err,
            "audit_cool_road_ac_sign_ok": crd_ok,
            "audit_lcz1_theta0_rmse": f"{float(lcz1['theta0_rmse_K']):.3f}" if "theta0_rmse_K" in lcz1 else "",
            "audit_winter_theta0_rmse": f"{float(wint['theta0_rmse_K']):.3f}" if "theta0_rmse_K" in wint else "",
            "audit_ood5k_theta0_rmse": f"{float(d4['hot_theta0_rmse_K']):.3f}" if "hot_theta0_rmse_K" in d4 else "",
        }

    def record_faithfulness_audit(self, run_id, audit_report, model_name=None):
        """
        Persists a 4-part faithfulness audit report to `<run_dir>/faithfulness_audit.json`,
        attaches it to `run_manifest.json` & `catalog.json`, updates `catalog.csv`,
        and rebuilds `LEADERBOARD.md` and `ARCHITECTURES.md`.
        """
        cat = self._load_catalog_json()
        if run_id not in cat["runs"]:
            raise KeyError(f"Run '{run_id}' not found in catalog.")
        run_info = cat["runs"][run_id]
        target_model = model_name or run_info.get("winner", "")
        run_dir = os.path.join(self.repo_root, run_info["artifacts"]["run_dir"])
        audit_path = os.path.join(run_dir, "faithfulness_audit.json")

        payload = dict(audit_report)
        payload["run_id"] = run_id
        payload["model_name"] = target_model
        if "audited_utc" not in payload:
            payload["audited_utc"] = dt_mod.datetime.now(dt_mod.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        with open(audit_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        flat_fields = self._extract_audit_csv_fields(payload)
        audit_summary = {
            "model_name": target_model,
            "audited_utc": payload["audited_utc"],
            "path": self._rel(audit_path),
            **flat_fields,
        }

        # Update run_manifest.json
        man_path = os.path.join(run_dir, "run_manifest.json")
        if os.path.exists(man_path):
            with open(man_path, "r", encoding="utf-8") as f:
                man = json.load(f)
            man["faithfulness_audit"] = audit_summary
            man.setdefault("artifacts", {})["faithfulness_audit_json"] = self._rel(audit_path)
            with open(man_path, "w", encoding="utf-8") as f:
                json.dump(man, f, indent=2)

        # Update catalog.json
        run_info["faithfulness_audit"] = audit_summary
        run_info.setdefault("artifacts", {})["faithfulness_audit_json"] = self._rel(audit_path)
        cat["runs"][run_id] = run_info
        self._save_catalog_json(cat)

        # Update matching row in catalog.csv
        if os.path.exists(self.catalog_csv):
            with open(self.catalog_csv, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                if not r.get("arch_version"):
                    r["arch_version"] = infer_arch_version(
                        r.get("model_name", ""), r.get("arch_type", ""), r.get("n_params", 0), r.get("run_id", "")
                    )
                if r.get("run_id") == run_id and r.get("model_name") == target_model:
                    r.update(flat_fields)
            with open(self.catalog_csv, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CATALOG_CSV_COLUMNS)
                writer.writeheader()
                for row in rows:
                    writer.writerow({col: row.get(col, "") for col in CATALOG_CSV_COLUMNS})

        self.sync_architecture_registry()
        self.rebuild_leaderboard()
        return audit_path

    def compare_runs(self, run_a, run_b, model_a=None, model_b=None):
        """Returns a formatted markdown side-by-side comparison of two cataloged runs."""
        if not os.path.exists(self.catalog_csv):
            raise FileNotFoundError(f"Catalog CSV not found: {self.catalog_csv}")
        with open(self.catalog_csv, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        def _pick(rid, mname):
            cand = [r for r in rows if r.get("run_id") == rid]
            if not cand:
                raise KeyError(f"Run '{rid}' not found in catalog.csv")
            if mname:
                m_cand = [r for r in cand if r.get("model_name") == mname]
                if not m_cand:
                    raise KeyError(f"Model '{mname}' not found in run '{rid}'")
                return m_cand[0]
            winners = [r for r in cand if r.get("is_winner") == "TRUE"]
            return winners[0] if winners else cand[0]

        ra = _pick(run_a, model_a)
        rb = _pick(run_b, model_b)

        fields = [
            ("Model", "model_name"),
            ("Arch Version", "arch_version"),
            ("Dataset", "dataset_id"),
            ("Params", "n_params"),
            ("Val Norm RMSE", "val_norm_rmse"),
            ("Test H_can RMSE [W/m2]", "test_H_can_rmse"),
            ("Test Night H_can [W/m2]", "test_night_H_can_rmse"),
            ("Test T_s,urb RMSE [K]", "test_ts_urb_rmse"),
            ("Test G_urb RMSE [W/m2]", "test_grdflx_rmse"),
            ("Test C_AC RMSE [W/m2]", "test_cm_ac_rmse"),
            ("Test EB RMSE [W/m2]", "test_eb_rmse"),
            ("Test COP Viol [%]", "test_cop_viol_pct"),
            ("PBL theta0 RMSE [K]", "pbl_theta0_rmse"),
            ("PBL theta0 Bias [K]", "pbl_theta0_bias"),
            ("PBL T_s,urb RMSE [K]", "pbl_ts_urb_rmse"),
            ("PBL Cum AC Bias [%]", "pbl_cum_ac_bias_pct"),
            ("10k Latency [us/col]", "us_per_col_10k"),
            ("Fortran Parity Norm Err", "fortran_parity_norm_err"),
            ("Audit db_t_res [%]", "audit_bt_res_pct"),
            ("Audit Cool Roof |dth0 err| [K]", "audit_cool_roof_dth0_err"),
            ("Audit Cool Road AC Sign OK", "audit_cool_road_ac_sign_ok"),
            ("Audit LCZ1 Heatwave th0 [K]", "audit_lcz1_theta0_rmse"),
            ("Audit Winter Cold Snap th0 [K]", "audit_winter_theta0_rmse"),
            ("Audit OOD +5K th0 [K]", "audit_ood5k_theta0_rmse"),
        ]
        lines = [
            f"| Metric | `{run_a}` | `{run_b}` |",
            "| :--- | :---: | :---: |",
        ]
        for label, col in fields:
            va = ra.get(col) or "—"
            vb = rb.get(col) or "—"
            lines.append(f"| {label} | {va} | {vb} |")
        return "\n".join(lines)

    def rebuild_leaderboard(self):
        """Regenerates `experiments/LEADERBOARD.md` from catalog.json & catalog.csv."""
        cat = self._load_catalog_json()
        rows = []
        if os.path.exists(self.catalog_csv):
            with open(self.catalog_csv, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))

        lines = [
            "# BEP-BEM ML Emulation Experiment Catalog & Leaderboard",
            "",
            f"*Auto-generated by `bep_bem_offline.ml.catalog` · Schema: `{SCHEMA_VERSION}`*",
            "",
            "---",
            "",
            "## 1. Directory & Artifact Structure",
            "",
            "```text",
            "experiments/",
            "├── ARCHITECTURES.md     # Auto-generated architecture lineage, constraints & known gaps",
            "├── architectures.json   # Machine-readable architecture version registry",
            "├── RESEARCH_LOG.md      # Chronological R&D hypotheses, milestones & decisions",
            "├── catalog.csv          # Append-only structured metrics, conservation & audit ledger",
            "├── catalog.json         # Machine-readable catalog index (datasets, runs, audits, active export)",
            "├── LEADERBOARD.md       # This auto-generated overview & ranked comparison",
            "├── datasets/            # Reusable fingerprinted .npz datasets + lightweight *_meta.json",
            "├── figures/             # Cross-run presentation comparison figures",
            "└── runs/                # Immutable per-run snapshots (never overwritten)",
            "    └── <YYYYMMDD_HHMMSS>_<tag>/",
            "        ├── run_manifest.json       # Full provenance (git SHA, env, dataset hash, hyperparams)",
            "        ├── benchmark_summary.json  # Complete offline, slice, PBL & latency metrics",
            "        ├── benchmark_summary.md    # Human-readable per-run report",
            "        ├── faithfulness_audit.json # Optional 4-part parameter, sensitivity, multi-LCZ & OOD audit",
            "        ├── checkpoints/            # Self-describing .pt bundles + scaler.json",
            "        ├── plots/                  # Diagnostic PNGs",
            "        └── fortran_export/         # Run-specific module_sf_bep_bem_ml.F90 & .bin weights",
            "fortran/                 # Active/promoted WRF Fortran 90 drop-in export + ACTIVE_EXPORT.json",
            "```",
            "",
        ]

        # Active Fortran export callout
        active = cat.get("active_fortran_export")
        lines.append("## 2. Active Promoted WRF Fortran 90 Export (`fortran/`)")
        lines.append("")
        if active:
            par = active.get("parity", {})
            perr = f"`{par['max_norm_err']:.3e}`" if "max_norm_err" in par else "n/a"
            p0 = f" (step-0 `{par['step0_max_norm_err']:.3e}`)" if "step0_max_norm_err" in par else ""
            lines.extend([
                f"- **Source Run:** `{active['run_id']}` (tag: `{active.get('tag', '')}`)",
                f"- **Exported Model:** `{active['model_name']}` | **Dataset:** `{active.get('dataset_id', '')}` | **Git SHA:** `{active.get('git_sha', '')}`",
                f"- **Binary Parity Max Norm Err:** {perr}{p0} | **Promoted UTC:** `{active.get('promoted_utc', '')}`",
                f"- **Provenance Pointer:** `fortran/ACTIVE_EXPORT.json`",
            ])
        else:
            lines.append("- *No run promoted to `fortran/` yet.*")
        lines.append("")

        # Dataset registry
        lines.extend([
            "## 3. Registered Datasets (`experiments/datasets/`)",
            "",
            "| Dataset ID | SHA-256 | Episodes (Tr/Va/Te) | Days | Steps | Pure LCZ / Cont. | Size [MB] | Path |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for ds_id, ds in sorted(cat.get("datasets", {}).items()):
            sp = ds.get("splits", {})
            sp_str = f"{ds.get('n_episodes', '')} ({sp.get('train', 0)}/{sp.get('val', 0)}/{sp.get('test', 0)})"
            lc_str = f"{ds.get('n_pure_lcz', 0)} / {ds.get('n_continuous_morph', 0)}"
            lines.append(
                f"| `{ds_id}` | `{ds.get('sha256_12', '')}` | {sp_str} | {ds.get('n_days', '')} | "
                f"{ds.get('n_steps', '')} | {lc_str} | {ds.get('size_mb', '')} | `{ds.get('path', '')}` |"
            )
        lines.append("")

        # Ranked Model Leaderboard
        lines.extend([
            "## 4. Model Architecture Leaderboard (All Logged Runs)",
            "",
            "> **WRF Production Drop-In Targets:** Online PBL $\\theta_0$ RMSE `< 0.50 K` (`|Bias| < 0.20 K`), "
            "$H_{\\text{can}}$ RMSE `< 35 W/m²`, $T_{s,\\text{urb}}$ RMSE `< 1.0 K`, Cum. AC Bias `< 10%`, EB RMSE `< 1e-2 W/m²`.",
            "",
            "| Run ID | Arch Version | Params | Dataset | Val Norm | Test $H_{\\text{can}}$ [W/m²] | Test $T_s$ [K] | Test $C_{\\text{AC}}$ [W/m²] | EB RMSE [W/m²] | COP Viol [%] | PBL $\\theta_0$ RMSE [K] | PBL $\\theta_0$ Bias [K] | PBL AC Bias [%] | 10k Speed [μs/col] | Winner |",
            "| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])

        def _sort_key(r):
            pbl_v = float(r["pbl_theta0_rmse"]) if r.get("pbl_theta0_rmse") else 999.0
            tst_v = float(r["test_norm_rmse"]) if r.get("test_norm_rmse") else 999.0
            return (pbl_v, tst_v)

        for r in sorted(rows, key=_sort_key):
            win = "**YES**" if r.get("is_winner") == "TRUE" else ""
            params_s = f"{int(r['n_params']):,}" if r.get("n_params") and int(r["n_params"]) > 0 else "—"
            eb_s = r.get("test_eb_rmse") or "—"
            cop_s = r.get("test_cop_viol_pct") or "—"
            av = r.get("arch_version") or infer_arch_version(
                r.get("model_name", ""), r.get("arch_type", ""), r.get("n_params", 0), r.get("run_id", "")
            )
            lines.append(
                f"| `{r['run_id']}` | `{av}` | {params_s} | `{r['dataset_id']}` | "
                f"{r['val_norm_rmse'] or '—'} | {r['test_H_can_rmse'] or '—'} | {r['test_ts_urb_rmse'] or '—'} | "
                f"{r['test_cm_ac_rmse'] or '—'} | {eb_s} | {cop_s} | {r['pbl_theta0_rmse'] or '—'} | {r['pbl_theta0_bias'] or '—'} | "
                f"{r['pbl_cum_ac_bias_pct'] or '—'} | {r['us_per_col_10k'] or '—'} | {win} |"
            )
        lines.append("")

        # Faithfulness Audits
        audited_rows = [
            r for r in rows
            if any(r.get(k) for k in ("audit_bt_res_pct", "audit_lcz1_theta0_rmse", "audit_ood5k_theta0_rmse"))
        ]
        lines.extend([
            "## 5. Physical Faithfulness & OOD Audits",
            "",
        ])
        if audited_rows:
            lines.extend([
                "| Run ID | Arch Version | `db_t_res` Share [%] | Cool Roof $|\\Delta\\theta_0|$ Err [K] | Cool Road AC Sign OK | LCZ 1 Heatwave $\\theta_0$ [K] | Winter Cold Snap $\\theta_0$ [K] | OOD `+5 K` $\\theta_0$ [K] |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in audited_rows:
                av = r.get("arch_version") or infer_arch_version(
                    r.get("model_name", ""), r.get("arch_type", ""), r.get("n_params", 0), r.get("run_id", "")
                )
                lines.append(
                    f"| `{r['run_id']}` | `{av}` | {r.get('audit_bt_res_pct') or '—'} | "
                    f"{r.get('audit_cool_roof_dth0_err') or '—'} | {r.get('audit_cool_road_ac_sign_ok') or '—'} | "
                    f"{r.get('audit_lcz1_theta0_rmse') or '—'} | {r.get('audit_winter_theta0_rmse') or '—'} | "
                    f"{r.get('audit_ood5k_theta0_rmse') or '—'} |"
                )
        else:
            lines.append("*No faithfulness audits recorded yet. Run `python -m bep_bem_offline.ml.catalog audit --run <run_id>`.*")
        lines.append("")

        # Run History
        lines.extend([
            "## 6. Run History & Provenance (`experiments/runs/`)",
            "",
            "| Run ID | Timestamp (UTC) | Git SHA | Dataset | Winner | Wall Time [s] | Parity | Notes |",
            "| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :--- |",
        ])
        for rid, rm in sorted(cat.get("runs", {}).items(), reverse=True):
            par = rm.get("fortran_export", {}).get("parity", {})
            p_str = f"`{par['max_norm_err']:.2e}`" if "max_norm_err" in par else "—"
            git_s = rm.get("provenance", {}).get("git_sha", "")
            if rm.get("provenance", {}).get("git_dirty"):
                git_s += "*"
            lines.append(
                f"| `{rid}` | {rm.get('timestamp_utc', '')} | `{git_s}` | `{rm.get('dataset', {}).get('dataset_id', '')}` | "
                f"**{rm.get('winner', '')}** | {rm.get('total_wall_seconds', '—')} | {p_str} | {rm.get('notes', '')} |"
            )
        lines.append("")

        with open(self.leaderboard_md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return self.leaderboard_md


def _cli_main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m bep_bem_offline.ml.catalog",
        description="BEP-BEM ML Experiment & Architecture Catalog CLI",
    )
    parser.add_argument("--experiments-dir", default="experiments", help="Path to experiments directory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show active WRF export, registered architectures, datasets, and runs")
    sub.add_parser("rebuild", help="Sync architectures.json, ARCHITECTURES.md, and LEADERBOARD.md")

    p_cmp = sub.add_parser("compare", help="Compare two cataloged runs side by side")
    p_cmp.add_argument("run_a")
    p_cmp.add_argument("run_b")
    p_cmp.add_argument("--model-a", default=None)
    p_cmp.add_argument("--model-b", default=None)

    p_aud = sub.add_parser("audit", help="Run 4-part faithfulness audit on an archived run and record results")
    p_aud.add_argument("--run", required=True, help="Run ID under experiments/runs/")
    p_aud.add_argument("--model", default=None, help="Model name (defaults to run winner)")
    p_aud.add_argument("--dataset", default=None, help="Override dataset .npz path")

    args = parser.parse_args(argv)
    cat = ExperimentCatalog(args.experiments_dir)

    if args.cmd == "rebuild":
        a_md = cat.sync_architecture_registry()
        l_md = cat.rebuild_leaderboard()
        print(f"Rebuilt:\n  - {a_md}\n  - {l_md}")
    elif args.cmd == "status":
        data = cat._load_catalog_json()
        active = data.get("active_fortran_export") or {}
        print("=== BEP-BEM Experiment Catalog Status ===")
        print(f"Active WRF Export : {active.get('run_id', 'none')} ({active.get('model_name', 'none')})")
        print(f"Registered Archs  : {len(ARCHITECTURE_REGISTRY)} (see {cat.architectures_md})")
        print(f"Registered Data   : {len(data.get('datasets', {}))}")
        print(f"Logged Runs       : {len(data.get('runs', {}))}")
        for rid, rm in sorted(data.get("runs", {}).items(), reverse=True):
            aud = "audited" if rm.get("faithfulness_audit") else "no-audit"
            print(f"  - {rid} | winner={rm.get('winner')} | ds={rm.get('dataset', {}).get('dataset_id')} | {aud}")
    elif args.cmd == "compare":
        print(cat.compare_runs(args.run_a, args.run_b, model_a=args.model_a, model_b=args.model_b))
    elif args.cmd == "audit":
        from .faithfulness import run_faithfulness_audit
        data = cat._load_catalog_json()
        if args.run not in data["runs"]:
            raise KeyError(f"Run '{args.run}' not found in catalog.")
        rm = data["runs"][args.run]
        m_name = args.model or rm["winner"]
        ckpt_rel = rm["models"][m_name]["checkpoint_path"]
        ckpt_abs = os.path.join(cat.repo_root, ckpt_rel)
        ds_path = args.dataset or os.path.join(cat.repo_root, rm["dataset"]["path"])
        model, scaler, _, _ = load_model_checkpoint(ckpt_abs)
        report = run_faithfulness_audit(model, scaler, ds_path)
        out_p = cat.record_faithfulness_audit(args.run, report, model_name=m_name)
        print(f"Faithfulness audit recorded -> {out_p}")


if __name__ == "__main__":
    _cli_main()
