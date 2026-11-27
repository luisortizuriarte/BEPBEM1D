import csv
import json
import os
import numpy as np
import torch

from bep_bem_offline.ml import (
    FeatureScaler,
    generate_dataset,
    split_dataset,
    HybridPhysicsGRU,
    ReducedStateMLP,
    PhysicsHybridModel,
    ConservingPhysicsHybridModel,
    InstantaneousMLP,
    ExperimentCatalog,
    count_parameters,
    save_model_checkpoint,
    load_model_checkpoint,
    export_to_fortran_binary,
    generate_fortran_module,
)


def test_self_describing_checkpoint_roundtrip(tmp_path):
    """save_model_checkpoint / load_model_checkpoint restores exact weights & scaler for all 3 architectures."""
    rng = np.random.default_rng(0)
    xs = rng.normal(size=(4, 61)).astype(np.float32)
    xd = rng.normal(size=(4, 5, 86)).astype(np.float32)
    y = rng.normal(size=(4, 5, 52)).astype(np.float32)
    st = rng.normal(size=(4, 6, 11)).astype(np.float32)

    sc = FeatureScaler().fit(xs, xd, y, st)
    models = [
        InstantaneousMLP(sc.stats["y_mean"], sc.stats["y_std"], hidden_dim=32),
        HybridPhysicsGRU(sc.stats["y_mean"], sc.stats["y_std"], static_dim=16, hidden_dim=20, mlp_dim=24),
        ReducedStateMLP(sc.stats["y_mean"], sc.stats["y_std"], sc.stats["state_mean"], sc.stats["state_std"], hidden_dim=32),
        PhysicsHybridModel(sc.stats["y_mean"], sc.stats["y_std"], sc.stats["state_mean"], sc.stats["state_std"], hidden_dim=32),
        ConservingPhysicsHybridModel(sc.stats["y_mean"], sc.stats["y_std"], sc.stats["state_mean"], sc.stats["state_std"], hidden_dim=32),
    ]

    xs_t = torch.from_numpy(xs)
    xd_t = torch.from_numpy(xd)
    xs_n = torch.from_numpy(sc.transform_static(xs).astype(np.float32))
    xd_n = torch.from_numpy(sc.transform_dyn(xd).astype(np.float32))

    for mod in models:
        mod.eval()
        ckpt = os.path.join(str(tmp_path), f"{mod.arch_name}.pt")
        save_model_checkpoint(ckpt, mod, sc, history={"val_rmse": [0.9, 0.7]}, metadata={"run_id": "test_run"})
        loaded, sc_loaded, meta, hist = load_model_checkpoint(ckpt)

        assert type(loaded) is type(mod)
        assert count_parameters(loaded) == count_parameters(mod) > 0
        assert meta["run_id"] == "test_run"
        assert hist["val_rmse"] == [0.9, 0.7]
        assert np.allclose(sc_loaded.stats["y_std"], sc.stats["y_std"])

        with torch.no_grad():
            if isinstance(mod, InstantaneousMLP):
                out1 = mod.forward_sequence(xs_n, xd_n, xs_t, xd_t)
                out2 = loaded.forward_sequence(xs_n, xd_n, xs_t, xd_t)
            elif isinstance(mod, HybridPhysicsGRU):
                out1, _ = mod.forward_sequence(xs_n, xd_n, xs_t, xd_t)
                out2, _ = loaded.forward_sequence(xs_n, xd_n, xs_t, xd_t)
            else:
                out1, _ = mod.forward_sequence(xs_n, xd_n, xs_t, xd_t)
                out2, _ = loaded.forward_sequence(xs_n, xd_n, xs_t, xd_t)
        assert torch.allclose(out1, out2, atol=1e-7)


def test_experiment_catalog_register_record_idempotency_and_promote(tmp_path):
    """ExperimentCatalog registers datasets, logs idempotent CSV/JSON/MD entries, and promotes Fortran export."""
    exp_dir = os.path.join(str(tmp_path), "experiments")
    f_dir = os.path.join(str(tmp_path), "fortran")
    cat = ExperimentCatalog(exp_dir, repo_root=str(tmp_path))

    # 1. Generate & register tiny dataset
    ds_path = os.path.join(cat.datasets_dir, "dataset_unit.npz")
    ds = generate_dataset(n_episodes=6, n_days=0.25, spinup_days=0.1, dt=300.0, seed=11, n_workers=1, save_path=ds_path)
    ds_info = cat.register_dataset(ds_path, notes="unit test dataset")
    assert ds_info["dataset_id"] == "dataset_unit"
    assert len(ds_info["sha256_12"]) == 12
    assert os.path.exists(os.path.join(cat.datasets_dir, "dataset_unit_meta.json"))

    # 2. Create run, export Fortran inside run, and record run twice (testing CSV upsert idempotency)
    splits = split_dataset(ds)
    sc = FeatureScaler().fit(splits["train"]["x_static"], splits["train"]["x_dyn"], splits["train"]["y"], splits["train"]["states"])
    mod = ReducedStateMLP(sc.stats["y_mean"], sc.stats["y_std"], sc.stats["state_mean"], sc.stats["state_std"], hidden_dim=24)

    ctx = cat.create_run(tag="unit_test", config={"mode": "unit", "n_days": 0.25, "pbl_days": 1}, dataset_info=ds_info, notes="smoke")
    bin_p, man_p, man = export_to_fortran_binary(mod, sc, ctx.fortran_dir)
    mod_p, _ = generate_fortran_module(man, ctx.fortran_dir)
    ckpt_p = save_model_checkpoint(os.path.join(ctx.checkpoints_dir, "rs.pt"), mod, sc)

    summary = {
        "config": ctx.config,
        "winner": "ReducedStateMLP",
        "offline_metrics": {
            "ReducedStateMLP": {
                "norm_rmse": 0.55,
                "H_can_Wm2": {"rmse": 90.0},
                "night_H_can_rmse": 45.0,
                "ts_urb_K": {"rmse": 1.8},
                "night_ts_urb_rmse": 1.4,
                "grdflx_Wm2": {"rmse": 80.0},
                "cm_ac_Wm2": {"rmse": 4.2},
                "t_indoor_K": {"rmse": 1.2},
                "rs_abs_Wm2": {"r2": 0.99},
                "rl_up_Wm2": {"r2": 0.98},
            }
        },
        "online_pbl_metrics": {
            "ReducedStateMLP": {
                "stable": True,
                "theta_bot_rmse_K": 0.45,
                "theta_bot_bias_K": -0.10,
                "pbl_theta_rmse_K": 0.30,
                "ts_urb_rmse_K": 1.10,
                "cum_ac_bias_pct": 4.5,
            }
        },
        "latency": {"models": {"ReducedStateMLP": {"10000": {"us_per_col": 1.5, "speedup_vs_python_bep_bem": 2500.0}}}},
        "fortran_export": {"bin_path": bin_p, "module_path": mod_p, "parity": {"max_norm_err": 3.0e-6, "passed": True}},
        "plots": [],
        "total_wall_seconds": 12.3,
    }
    meta = {"ReducedStateMLP": {"arch_type": "reduced_state_mlp", "n_params": count_parameters(mod)}}

    cat.record_run(ctx, summary, model_meta=meta, train_times={"ReducedStateMLP": 5.0}, checkpoint_paths={"ReducedStateMLP": ckpt_p})
    cat.record_run(ctx, summary, model_meta=meta, train_times={"ReducedStateMLP": 5.0}, checkpoint_paths={"ReducedStateMLP": ckpt_p})

    # Verify idempotent single row in catalog.csv & valid manifest/leaderboard
    with open(cat.catalog_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["model_name"] == "ReducedStateMLP"
    assert rows[0]["is_winner"] == "TRUE"
    assert os.path.exists(ctx.manifest_path)
    assert os.path.exists(cat.leaderboard_md)

    # 3. Promote to top-level fortran/ and verify ACTIVE_EXPORT.json
    active = cat.promote_to_fortran(ctx.run_id, f_dir)
    assert active["run_id"] == ctx.run_id
    assert os.path.exists(os.path.join(f_dir, "module_sf_bep_bem_ml.F90"))
    assert os.path.exists(os.path.join(f_dir, "ACTIVE_EXPORT.json"))
    with open(os.path.join(f_dir, "ACTIVE_EXPORT.json"), "r", encoding="utf-8") as f:
        act_json = json.load(f)
    assert act_json["model_name"] == "ReducedStateMLP"

    # 4. Verify architecture registry, faithfulness audit recording, and run comparison
    assert os.path.exists(cat.architectures_json)
    assert os.path.exists(cat.architectures_md)
    assert rows[0]["arch_version"] == "reduced_state_mlp_v1"

    mock_audit = {
        "diag1_params_residuals": {"bt_res_rms_ratio_pct": 10.5},
        "diag2_interventions": {
            "Cool Roof (ALBR +0.40)": {"d_theta0_truth_K": -0.70, "d_theta0_emu_K": -0.80},
            "Cool Road (ALBG +0.30)": {"d_cmac_truth_Wm2": 0.90, "d_cmac_emu_Wm2": 0.65},
        },
        "diag3_multi_pbl": {
            "LCZ1_heatwave": {"theta0_rmse_K": 0.35},
            "LCZ2_cold_snap": {"theta0_rmse_K": 0.42},
        },
        "diag4_ood_warming": {"hot_theta0_rmse_K": 0.31},
    }
    audit_p = cat.record_faithfulness_audit(ctx.run_id, mock_audit)
    assert os.path.exists(audit_p)
    with open(cat.catalog_csv, "r", encoding="utf-8") as f:
        rows_after = list(csv.DictReader(f))
    assert rows_after[0]["audit_bt_res_pct"] == "10.50"
    assert rows_after[0]["audit_cool_roof_dth0_err"] == "0.100"
    assert rows_after[0]["audit_cool_road_ac_sign_ok"] == "TRUE"
    assert rows_after[0]["audit_lcz1_theta0_rmse"] == "0.350"
    assert rows_after[0]["audit_winter_theta0_rmse"] == "0.420"
    assert rows_after[0]["audit_ood5k_theta0_rmse"] == "0.310"

    cmp_md = cat.compare_runs(ctx.run_id, ctx.run_id)
    assert "reduced_state_mlp_v1" in cmp_md
    assert "Audit Cool Road AC Sign OK" in cmp_md
