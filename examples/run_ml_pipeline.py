"""
End-to-end BEP-BEM ML Emulation, Experiment Cataloging & Pure-Fortran 90 Export Driver.

Executes all 6 pipeline stages inside an immutable, fully cataloged run folder
under `experiments/runs/<YYYYMMDD_HHMMSS>_<tag>/`:
  1. Multi-regime WUDAPT LCZ 1-10 + continuous morphology synthetic dataset generation
     (stored and fingerprinted in `experiments/datasets/`, reusable via `--dataset`).
  2. Train-only FeatureScaler fitting (zero data leakage).
  3. Baseline training: Climatology, InstantaneousMLP, Lagged HistGradientBoosting.
  4. Curriculum multi-step autoregressive rollout training:
     - Candidate A: HybridPhysicsGRU
     - Candidate B: ReducedStateMLP
  5. Held-out open-loop + slice-based + bootstrap CI evaluation, 1D coupled PBL
     online closed-loop stability benchmark, and CPU tile-batched latency benchmark.
  6. Self-describing checkpoint bundling, Pure-Fortran 90 export with parity check,
     automatic catalog/leaderboard logging (`experiments/catalog.csv`, `LEADERBOARD.md`),
     and optional promotion to top-level `fortran/` (`--promote` / `--no-promote`).

Usage:
    mamba run -p ./env python examples/run_ml_pipeline.py --quick --tag quick_smoke
    mamba run -p ./env python examples/run_ml_pipeline.py --full --dataset experiments/datasets/dataset_full.npz --tag exp01
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from bep_bem_offline.ml import (
    FeatureScaler,
    generate_dataset,
    load_dataset,
    split_dataset,
    ClimatologyBaseline,
    LaggedTabularBaseline,
    train_instantaneous_mlp,
    train_hybrid_gru,
    train_reduced_state_mlp,
    train_physics_hybrid,
    train_conserving_physics_hybrid,
    predict_neural_split,
    evaluate_open_loop_metrics,
    evaluate_slices,
    run_coupled_pbl_benchmark,
    benchmark_cpu_latency,
    generate_evaluation_plots,
    export_to_fortran_binary,
    generate_fortran_module,
    verify_binary_export_parity,
    write_parity_fixture,
    try_compile_and_run_fortran_parity,
    ExperimentCatalog,
    count_parameters,
    save_model_checkpoint,
)


def parse_args():
    p = argparse.ArgumentParser(description="BEP-BEM ML Emulator & WRF Fortran Export Pipeline")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Fast end-to-end verification run (~10-15 min)")
    mode.add_argument("--full", action="store_true", help="Full 80-episode multi-LCZ benchmark (~30-40 min)")
    mode.add_argument("--large", action="store_true", help="200-episode stratified + coupled PBL benchmark (~45-60 min)")
    p.add_argument("--dataset", type=str, default=None, help="Existing .npz dataset path to reuse (skips data generation)")
    p.add_argument("--coupled-fraction", type=float, default=None, help="Fraction of coupled PBLColumn1D episodes when generating")
    p.add_argument("--experiments-dir", type=str, default=os.path.join(REPO_ROOT, "experiments"))
    p.add_argument("--fortran-dir", type=str, default=os.path.join(REPO_ROOT, "fortran"))
    p.add_argument("--tag", type=str, default=None, help="Short run label for experiments/runs/<timestamp>_<tag>/")
    p.add_argument("--notes", type=str, default="", help="Free-text experiment notes logged in catalog")
    p.add_argument("--no-promote", action="store_true", help="Do not overwrite top-level fortran/ with this run's winner")
    p.add_argument(
        "--models",
        type=str,
        choices=["all", "conserving", "legacy"],
        default="all",
        help="Model set to train/evaluate: all (default), conserving (only ConservingPhysicsHybridModel), or legacy",
    )
    p.add_argument(
        "--conserving-version",
        type=str,
        choices=["v2", "v3", "v4", "v5"],
        default="v5",
        help="ConservingPhysicsHybridModel variant: v5 (v4 + implicit Stage-2 wall corrector, default), v4, v3, or v2",
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _format_summary_md(offline_metrics, online_metrics, latency_res, parity_res, winner_name, cfg_desc, run_id):
    lines = [
        f"# BEP-BEM ML Emulator Benchmark Summary (`{run_id}`)",
        "",
        f"**Run Configuration:** {cfg_desc}",
        f"**Winning Stateful Architecture (selected by Val Rollout + Online PBL):** `{winner_name}`",
        "",
        "## 1. Held-Out Test Open-Loop Rollout Comparison",
        "",
        "| Model | Norm RMSE (95% CI) | H_can RMSE [W/m²] | Night H_can RMSE [W/m²] | T_s,urb RMSE [K] | Night T_s RMSE [K] | G_urb RMSE [W/m²] | C_AC RMSE [W/m²] | T_in RMSE [K] | EB RMSE [W/m²] | COP Viol [%] |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in offline_metrics.items():
        ci = m["norm_rmse_ci95"]
        cons = m.get("conservation", {})
        eb_s = f"{cons['eb_rmse_Wm2']:.2f}" if "eb_rmse_Wm2" in cons else "—"
        cop_s = f"{cons['cop_viol_pct']:.1f}%" if "cop_viol_pct" in cons else "—"
        lines.append(
            f"| **{name}** | {m['norm_rmse']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] | "
            f"{m['H_can_Wm2']['rmse']:.2f} | {m['night_H_can_rmse']:.2f} | "
            f"{m['ts_urb_K']['rmse']:.3f} | {m['night_ts_urb_rmse']:.3f} | "
            f"{m['grdflx_Wm2']['rmse']:.2f} | {m['cm_ac_Wm2']['rmse']:.2f} | "
            f"{m['t_indoor_K']['rmse']:.3f} | {eb_s} | {cop_s} |"
        )

    lines.extend([
        "",
        "## 2. Online Closed-Loop 1D Coupled PBL Column Benchmark (Summer Heatwave, LCZ 2)",
        "",
        "| Model | Stable? | θ₀ RMSE [K] | θ₀ Bias [K] | Diurnal Amp Err [K] | PBL θ(z) RMSE [K] | T_s,urb RMSE [K] | Night T_s RMSE [K] | Cum. AC Bias [%] |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for name, om in online_metrics.items():
        lines.append(
            f"| **{name}** | {'YES' if om['stable'] else 'NO'} | "
            f"{om['theta_bot_rmse_K']:.3f} | {om['theta_bot_bias_K']:+.3f} | "
            f"{om['diurnal_amp_err_K']:+.3f} | {om['pbl_theta_rmse_K']:.3f} | "
            f"{om['ts_urb_rmse_K']:.3f} | {om['night_ts_urb_rmse_K']:.3f} | "
            f"{om['cum_ac_bias_pct']:+.2f}% |"
        )

    lines.extend([
        "",
        "## 3. CPU Tile-Batched Inference Latency (vs Python BEPBEM1D)",
        f"- Python `BepBem1DModel` single-column step time: **{latency_res['bep_bem_python_ms_per_col']:.3f} ms/col**",
        "",
        "| Model | N_urb=1 [μs/col] | N_urb=100 [μs/col] | N_urb=1000 [μs/col] | N_urb=10000 [μs/col] | Speedup @ N_urb=10000 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for name, lmap in latency_res["models"].items():
        lines.append(
            f"| **{name}** | {lmap['1']['us_per_col']:.1f} | {lmap['100']['us_per_col']:.2f} | "
            f"{lmap['1000']['us_per_col']:.2f} | {lmap['10000']['us_per_col']:.2f} | "
            f"**{lmap['10000']['speedup_vs_python_bep_bem']:.0f}x** |"
        )

    lines.extend([
        "",
        "## 4. Pure-Fortran 90 Binary Export & Parity Check",
        f"- Exported architecture: `{winner_name}`",
        f"- Binary vs PyTorch max normalized error: `{parity_res['max_norm_err']:.3e}` (step-0: `{parity_res.get('step0_max_norm_err', parity_res['max_norm_err']):.3e}`, max abs: `{parity_res['max_abs_err']:.3e}`, state max abs: `{parity_res['max_state_err']:.3e}`)",
        f"- Parity passed: **{'PASS' if parity_res['passed'] else 'FAIL'}**",
        "",
    ])
    return "\n".join(lines)


def main():
    args = parse_args()
    t_all = time.perf_counter()

    catalog = ExperimentCatalog(args.experiments_dir, repo_root=REPO_ROOT)

    if args.large:
        cfg = {
            "mode": "large_coupled",
            "n_episodes": 200,
            "n_days": 5,
            "spinup_days": 1.5,
            "coupled_fraction": 0.35 if args.coupled_fraction is None else float(args.coupled_fraction),
            "mlp_epochs": 45,
            "gru_stages": [
                {"seq_len": 16, "epochs": 24, "steps_per_epoch": 24, "lr": 2.5e-3, "noise": 0.00},
                {"seq_len": 48, "epochs": 24, "steps_per_epoch": 20, "lr": 1.2e-3, "noise": 0.015},
                {"seq_len": 144, "epochs": 18, "steps_per_epoch": 16, "lr": 5.0e-4, "noise": 0.025},
            ],
            "hgb_iter": 70,
            "hgb_samples": 50000,
            "pbl_days": 7,
            "seed": args.seed,
        }
    elif args.full:
        cfg = {
            "mode": "full",
            "n_episodes": 80,
            "n_days": 7,
            "spinup_days": 2,
            "coupled_fraction": 0.0 if args.coupled_fraction is None else float(args.coupled_fraction),
            "mlp_epochs": 45,
            "gru_stages": [
                {"seq_len": 16, "epochs": 22, "steps_per_epoch": 22, "lr": 3.0e-3, "noise": 0.00},
                {"seq_len": 48, "epochs": 22, "steps_per_epoch": 18, "lr": 1.5e-3, "noise": 0.02},
                {"seq_len": 144, "epochs": 16, "steps_per_epoch": 14, "lr": 6.0e-4, "noise": 0.03},
            ],
            "hgb_iter": 70,
            "hgb_samples": 40000,
            "pbl_days": 7,
            "seed": args.seed,
        }
    else:
        cfg = {
            "mode": "quick",
            "n_episodes": 42,
            "n_days": 3,
            "spinup_days": 1,
            "coupled_fraction": 0.0 if args.coupled_fraction is None else float(args.coupled_fraction),
            "mlp_epochs": 30,
            "gru_stages": [
                {"seq_len": 16, "epochs": 16, "steps_per_epoch": 16, "lr": 3.0e-3, "noise": 0.00},
                {"seq_len": 48, "epochs": 16, "steps_per_epoch": 14, "lr": 1.2e-3, "noise": 0.02},
                {"seq_len": 120, "epochs": 12, "steps_per_epoch": 12, "lr": 5.0e-4, "noise": 0.03},
            ],
            "hgb_iter": 50,
            "hgb_samples": 25000,
            "pbl_days": 5,
            "seed": args.seed,
        }

    tag = args.tag or f"{cfg['mode']}_physics_hybrid"
    cfg_desc = (
        f"{cfg['mode']} ({cfg['n_episodes']} episodes x {cfg['n_days']}d, "
        f"{cfg['spinup_days']}d spin-up, coupled={cfg['coupled_fraction']:.0%}, dt=300s)"
    )
    print(f"=== BEP-BEM ML Emulation Pipeline [{cfg_desc}] ===")

    # Stage 1: Generate or load dataset in experiments/datasets/
    ds_path = args.dataset or os.path.join(catalog.datasets_dir, f"dataset_{cfg['mode']}.npz")
    if args.dataset and os.path.exists(args.dataset):
        print(f"[1/6] Loading dataset from {args.dataset}...")
        dataset = load_dataset(args.dataset)
    else:
        print(f"[1/6] Generating multi-regime LCZ 1-10 + LHS morphology dataset -> {ds_path}...")
        t0 = time.perf_counter()
        dataset = generate_dataset(
            n_episodes=cfg["n_episodes"],
            n_days=cfg["n_days"],
            spinup_days=cfg["spinup_days"],
            seed=args.seed,
            save_path=ds_path,
            coupled_fraction=cfg["coupled_fraction"],
            stratify_extremes=True,
        )
        print(f"      Generated {dataset['x_dyn'].shape[0]} episodes x {dataset['x_dyn'].shape[1]} steps in {time.perf_counter() - t0:.1f}s")

    ds_info = catalog.register_dataset(ds_path)
    run_ctx = catalog.create_run(tag=tag, config=cfg, dataset_info=ds_info, notes=args.notes)
    print(f"      Run ID: {run_ctx.run_id} -> {run_ctx.run_dir}")

    splits = split_dataset(dataset)
    print(
        f"      Splits -> train: {len(splits['train']['metadata'])}, "
        f"val: {len(splits['val']['metadata'])}, test: {len(splits['test']['metadata'])}"
    )

    # Stage 2: Fit scaler STRICTLY on train split
    print("[2/6] Fitting FeatureScaler strictly on training split...")
    scaler = FeatureScaler().fit(
        splits["train"]["x_static"],
        splits["train"]["x_dyn"],
        splits["train"]["y"],
        state=splits["train"]["states"],
    )
    scaler.save_json(os.path.join(run_ctx.checkpoints_dir, "scaler.json"))

    meta_common = {
        "run_id": run_ctx.run_id,
        "dataset_id": ds_info["dataset_id"],
        "git_sha": run_ctx.provenance["git_sha"],
    }
    train_times = {}
    ckpt_paths = {}
    test_preds = {}
    neural_models = {}
    histories = {}
    stateful_candidates = []
    model_meta = {}

    if args.models in ("all", "legacy"):
        # Stage 3: Train Baselines
        print("[3/6] Training Baselines (Climatology, InstantaneousMLP, LaggedTabular HGB)...")
        t_c = time.perf_counter()
        clim = ClimatologyBaseline().fit(splits["train"])
        train_times["Climatology"] = round(time.perf_counter() - t_c, 2)

        t_m = time.perf_counter()
        inst_mlp, hist_inst = train_instantaneous_mlp(
            splits["train"], splits["val"], scaler,
            epochs=cfg["mlp_epochs"], seed=args.seed,
        )
        train_times["InstantaneousMLP"] = round(time.perf_counter() - t_m, 2)

        t_hgb = time.perf_counter()
        hgb = LaggedTabularBaseline(
            dt=dataset["dt"], max_iter=cfg["hgb_iter"],
            max_train_samples=cfg["hgb_samples"], random_state=args.seed,
        ).fit(splits["train"])
        train_times["LaggedHGB"] = round(time.perf_counter() - t_hgb, 2)
        print(f"[LaggedTabular HGB] Fitted in {train_times['LaggedHGB']:.1f}s")

        # Stage 4: Train Legacy Stateful Production Candidates
        print("[4/6] Training Stateful Candidates (HybridPhysicsGRU, ReducedStateMLP, PhysicsHybridModel)...")
        t_g = time.perf_counter()
        gru_model, hist_gru = train_hybrid_gru(
            splits["train"], splits["val"], scaler,
            stages=cfg["gru_stages"], seed=args.seed,
        )
        train_times["HybridPhysicsGRU"] = round(time.perf_counter() - t_g, 2)

        t_r = time.perf_counter()
        rs_model, hist_rs = train_reduced_state_mlp(
            splits["train"], splits["val"], scaler,
            stages=cfg["gru_stages"], seed=args.seed + 1,
        )
        train_times["ReducedStateMLP"] = round(time.perf_counter() - t_r, 2)

        t_p = time.perf_counter()
        ph_model, hist_ph = train_physics_hybrid(
            splits["train"], splits["val"], scaler,
            hidden_dim=128, stages=cfg["gru_stages"], seed=args.seed + 2,
        )
        train_times["PhysicsHybridModel"] = round(time.perf_counter() - t_p, 2)

        ckpt_paths["InstantaneousMLP"] = save_model_checkpoint(
            os.path.join(run_ctx.checkpoints_dir, "instantaneous_mlp.pt"),
            inst_mlp, scaler, history=hist_inst, metadata=meta_common,
        )
        ckpt_paths["HybridPhysicsGRU"] = save_model_checkpoint(
            os.path.join(run_ctx.checkpoints_dir, "hybrid_gru.pt"),
            gru_model, scaler, history=hist_gru, metadata=meta_common,
        )
        ckpt_paths["ReducedStateMLP"] = save_model_checkpoint(
            os.path.join(run_ctx.checkpoints_dir, "reduced_state_mlp.pt"),
            rs_model, scaler, history=hist_rs, metadata=meta_common,
        )
        ckpt_paths["PhysicsHybridModel"] = save_model_checkpoint(
            os.path.join(run_ctx.checkpoints_dir, "physics_hybrid.pt"),
            ph_model, scaler, history=hist_ph, metadata=meta_common,
        )

        test_preds.update({
            "Climatology": clim.predict(splits["test"]),
            "InstantaneousMLP": predict_neural_split(inst_mlp, splits["test"], scaler),
            "LaggedHGB": hgb.predict(splits["test"]),
            "HybridPhysicsGRU": predict_neural_split(gru_model, splits["test"], scaler),
            "ReducedStateMLP": predict_neural_split(rs_model, splits["test"], scaler),
            "PhysicsHybridModel": predict_neural_split(ph_model, splits["test"], scaler),
        })
        neural_models.update({
            "InstantaneousMLP": inst_mlp,
            "HybridPhysicsGRU": gru_model,
            "ReducedStateMLP": rs_model,
            "PhysicsHybridModel": ph_model,
        })
        histories.update({
            "InstantaneousMLP": hist_inst,
            "HybridPhysicsGRU": hist_gru,
            "ReducedStateMLP": hist_rs,
            "PhysicsHybridModel": hist_ph,
        })
        stateful_candidates.extend([
            ("HybridPhysicsGRU", gru_model, hist_gru),
            ("ReducedStateMLP", rs_model, hist_rs),
            ("PhysicsHybridModel", ph_model, hist_ph),
        ])
        model_meta.update({
            "Climatology": {"arch_type": "tabular_lookup", "n_params": 0},
            "LaggedHGB": {"arch_type": "hist_gradient_boosting", "n_params": 0, "init_kwargs": {"max_iter": cfg["hgb_iter"]}},
            "InstantaneousMLP": {
                "arch_type": "instantaneous_mlp",
                "n_params": count_parameters(inst_mlp),
                "init_kwargs": {"hidden_dim": inst_mlp.hidden_dim},
            },
            "HybridPhysicsGRU": {
                "arch_type": "hybrid_gru",
                "n_params": count_parameters(gru_model),
                "init_kwargs": {"static_dim": gru_model.static_dim, "hidden_dim": gru_model.hidden_dim, "mlp_dim": gru_model.mlp_dim},
            },
            "ReducedStateMLP": {
                "arch_type": "reduced_state_mlp",
                "n_params": count_parameters(rs_model),
                "init_kwargs": {"hidden_dim": rs_model.hidden_dim, "delta_scale": rs_model.delta_scale},
            },
            "PhysicsHybridModel": {
                "arch_type": "physics_hybrid",
                "n_params": count_parameters(ph_model),
                "init_kwargs": {"hidden_dim": ph_model.hidden_dim, "delta_scale": ph_model.delta_scale, "dt": ph_model.dt},
            },
        })
    else:
        print("[3-4/6] Skipping legacy models (--models conserving); training Full First-Law ConservingPhysicsHybridModel...")

    if args.models in ("all", "conserving"):
        use_v3 = args.conserving_version in ("v3", "v4", "v5")
        use_v4 = args.conserving_version in ("v4", "v5")
        use_v5 = (args.conserving_version == "v5")
        t_cph = time.perf_counter()
        cph_model, hist_cph = train_conserving_physics_hybrid(
            splits["train"], splits["val"], scaler,
            hidden_dim=128, stages=cfg["gru_stages"],
            use_analytical_hvac=use_v3, rc_v3_bounds=use_v3,
            uncapped_wall_hc=use_v4, use_ac_latent_exhaust=use_v4,
            rc_v4_bounds=use_v4, use_2d_radiosity=use_v4,
            implicit_wall_corrector=use_v5,
            regime_balanced=use_v4,
            seed=args.seed + 3,
        )
        train_times["ConservingPhysicsHybridModel"] = round(time.perf_counter() - t_cph, 2)
        ckpt_paths["ConservingPhysicsHybridModel"] = save_model_checkpoint(
            os.path.join(run_ctx.checkpoints_dir, "conserving_physics_hybrid.pt"),
            cph_model, scaler, history=hist_cph, metadata=meta_common,
        )
        test_preds["ConservingPhysicsHybridModel"] = predict_neural_split(cph_model, splits["test"], scaler)
        neural_models["ConservingPhysicsHybridModel"] = cph_model
        histories["ConservingPhysicsHybridModel"] = hist_cph
        stateful_candidates.append(("ConservingPhysicsHybridModel", cph_model, hist_cph))
        arch_ver = (
            "conserving_physics_hybrid_v5" if use_v5
            else ("conserving_physics_hybrid_v4" if use_v4 else ("conserving_physics_hybrid_v3" if use_v3 else "conserving_physics_hybrid_v2"))
        )
        model_meta["ConservingPhysicsHybridModel"] = {
            "arch_type": "conserving_physics_hybrid",
            "arch_version": arch_ver,
            "n_params": count_parameters(cph_model),
            "init_kwargs": {
                "hidden_dim": cph_model.hidden_dim,
                "delta_scale": cph_model.delta_scale,
                "dt": cph_model.dt,
                "use_indoor_ode": cph_model.use_indoor_ode,
                "use_envelope_rc": cph_model.use_envelope_rc,
                "use_analytical_hvac": cph_model.use_analytical_hvac,
                "rc_v3_bounds": cph_model.rc_v3_bounds,
                "uncapped_wall_hc": cph_model.uncapped_wall_hc,
                "use_ac_latent_exhaust": cph_model.use_ac_latent_exhaust,
                "rc_v4_bounds": cph_model.rc_v4_bounds,
                "use_2d_radiosity": cph_model.use_2d_radiosity,
                "implicit_wall_corrector": cph_model.implicit_wall_corrector,
            },
        }

    # Stage 5: Comprehensive Offline, Slice, Closed-Loop 1D PBL, and Latency Evaluation
    print("[5/6] Evaluating held-out test rollouts, slices, 1D coupled PBL, and CPU latency...")
    offline_metrics = {}
    slice_results = {}
    for name, y_p in test_preds.items():
        inc_ac_lat = bool(getattr(neural_models.get(name), "use_ac_latent_exhaust", False))
        offline_metrics[name] = evaluate_open_loop_metrics(
            y_p, splits["test"], scaler, include_ac_latent=inc_ac_lat
        )
        slice_results[name] = evaluate_slices(y_p, splits["test"])

    online_metrics, online_trajs = run_coupled_pbl_benchmark(
        neural_models, scaler, lcz_category=2, regime="summer_heatwave",
        n_days=cfg["pbl_days"], spinup_days=1, seed=2026,
    )
    latency_res = benchmark_cpu_latency(neural_models, scaler)
    plot_paths = generate_evaluation_plots(
        offline_metrics, slice_results, online_trajs, histories, latency_res, run_ctx.plots_dir
    )

    # Select winning stateful candidate strictly using validation rollout + online PBL stability/accuracy
    def _cand_rank(item):
        cname, _, chist = item
        stable = online_metrics[cname]["stable"]
        finite_vals = [float(v) for v in chist["val_rmse"] if np.isfinite(v)]
        val_best = min(finite_vals) if finite_vals else float("inf")
        score = val_best + 0.1 * online_metrics[cname]["theta_bot_rmse_K"]
        return (0 if stable else 1, score)

    winner_name, winner_model, _ = min(stateful_candidates, key=_cand_rank)

    # Stage 6: Pure-Fortran 90 Export inside run_dir/fortran_export/ & Catalog Logging
    print(f"[6/6] Exporting winning model ({winner_name}) to Pure-Fortran 90 & updating catalog...")
    bin_path, man_path, manifest = export_to_fortran_binary(winner_model, scaler, run_ctx.fortran_dir)
    mod_path, test_path = generate_fortran_module(manifest, run_ctx.fortran_dir)

    xs_test_sub = splits["test"]["x_static"]
    xd_test_sub = splits["test"]["x_dyn"][:, :min(32, splits["test"]["x_dyn"].shape[1])]
    parity_res = verify_binary_export_parity(winner_model, scaler, bin_path, man_path, xs_test_sub, xd_test_sub)
    fix_path = write_parity_fixture(
        winner_model, scaler, xs_test_sub, xd_test_sub,
        os.path.join(run_ctx.fortran_dir, "parity_fixture.bin"),
    )
    gfortran_res = try_compile_and_run_fortran_parity(run_ctx.fortran_dir, bin_path, fix_path)

    summary_payload = {
        "run_id": run_ctx.run_id,
        "config": {**cfg, "models_mode": args.models},
        "winner": winner_name,
        "offline_metrics": offline_metrics,
        "slice_results": slice_results,
        "online_pbl_metrics": online_metrics,
        "latency": latency_res,
        "fortran_export": {
            "bin_path": bin_path,
            "manifest_path": man_path,
            "module_path": mod_path,
            "test_path": test_path,
            "parity": parity_res,
            "gfortran": gfortran_res,
        },
        "plots": plot_paths,
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
    }
    with open(os.path.join(run_ctx.run_dir, "benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    md_text = _format_summary_md(
        offline_metrics, online_metrics, latency_res, parity_res, winner_name, cfg_desc, run_ctx.run_id
    )
    with open(os.path.join(run_ctx.run_dir, "benchmark_summary.md"), "w", encoding="utf-8") as f:
        f.write(md_text)

    catalog.record_run(
        run_ctx, summary_payload,
        model_meta=model_meta,
        train_times=train_times,
        histories=histories,
        checkpoint_paths=ckpt_paths,
    )

    if not args.no_promote:
        catalog.promote_to_fortran(run_ctx.run_id, args.fortran_dir)

    print("\n" + md_text)
    print(f"Completed full pipeline in {summary_payload['total_wall_seconds']:.1f}s.")
    print(f"Run snapshot saved to: {run_ctx.run_dir}")
    print(f"Catalog updated: {catalog.catalog_csv} & {catalog.leaderboard_md}")
    if not args.no_promote:
        print(f"Promoted active WRF export -> {args.fortran_dir}")


if __name__ == "__main__":
    main()
