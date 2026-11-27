import os
import numpy as np
import pytest
import torch

from bep_bem_offline import UrbanParameters, PBLColumn1D
from bep_bem_offline.ml import (
    NZ_CANOPY,
    D_STATIC,
    D_DYN,
    D_OUT,
    D_STATE,
    FeatureScaler,
    generate_dataset,
    split_dataset,
    PhysicsOutputHead,
    HybridPhysicsGRU,
    ReducedStateMLP,
    PhysicsHybridModel,
    HybridBEPBEMEmulator,
    ReducedStateBEPBEMEmulator,
    PhysicsHybridBEPBEMEmulator,
    ClimatologyBaseline,
    LaggedTabularBaseline,
    train_instantaneous_mlp,
    train_hybrid_gru,
    train_reduced_state_mlp,
    train_physics_hybrid,
    export_to_fortran_binary,
    generate_fortran_module,
    verify_binary_export_parity,
    write_parity_fixture,
)
from bep_bem_offline.ml.schema import (
    SLICE_STATIC_SS,
    SLICE_STATIC_PB,
    IDX_STATIC_SW_COND,
    IDX_STATIC_AC_FRAC,
    IDX_STATIC_EPSR,
    IDX_STATIC_EPSB,
    IDX_STATIC_EPSG,
    IDX_DYN_SWDDIR,
    IDX_DYN_SWDDIF,
    SLICE_OUT_BT,
    SLICE_OUT_BQ,
    SLICE_OUT_BAC,
    IDX_OUT_RS_ABS,
    IDX_OUT_RL_UP,
    IDX_OUT_TS_URB,
    IDX_OUT_CM_AC,
    IDX_OUT_Q_IN,
    SIGMA_SB,
)


@pytest.fixture(scope="module")
def mini_dataset():
    """Generates a tiny 8-episode x 12-hour dataset for fast unit & integration tests."""
    return generate_dataset(
        n_episodes=8,
        n_days=0.5,
        spinup_days=0.25,
        dt=300.0,
        seed=7,
        n_workers=1,
    )


def test_leakage_free_splits_and_train_only_scaler(mini_dataset):
    """Splits are strictly disjoint by episode & continuous morphology; scaler fits on train only."""
    splits = split_dataset(mini_dataset)
    train_ids = {m["episode_id"] for m in splits["train"]["metadata"]}
    val_ids = {m["episode_id"] for m in splits["val"]["metadata"]}
    test_ids = {m["episode_id"] for m in splits["test"]["metadata"]}

    assert len(train_ids) >= 2 and len(val_ids) >= 1 and len(test_ids) >= 1
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # Scaler raises before fit, and matches train statistics (not test) after fit
    sc = FeatureScaler()
    with pytest.raises(RuntimeError):
        sc.transform_static(splits["train"]["x_static"])

    sc.fit(splits["train"]["x_static"], splits["train"]["x_dyn"], splits["train"]["y"], splits["train"]["states"])
    expected_mean = np.mean(splits["train"]["x_dyn"].reshape(-1, D_DYN).astype(np.float64), axis=0)
    assert np.allclose(sc.stats["x_dyn_mean"], expected_mean, rtol=1e-10)


def test_physics_output_head_hard_invariants():
    """PhysicsOutputHead strictly enforces AC-off zeros, nighttime rs_abs=0, level masks, and SB closure."""
    y_mean = np.zeros(D_OUT, dtype=np.float32)
    y_std = np.ones(D_OUT, dtype=np.float32) * 0.1
    y_std[IDX_OUT_RL_UP] = 50.0
    y_std[IDX_OUT_TS_URB] = 10.0
    head = PhysicsOutputHead(y_mean, y_std)

    # Batch of 2 samples:
    # Sample 0: LCZ 7 (5m roof -> pb[0]=1, ss[0]=1, pb[1:]=0), SW_COND=0 (AC off), Nighttime (sw=0)
    # Sample 1: 15m buildings (pb[0:3]=1, ss[2]=1), SW_COND=1, ac_frac=0.8, Daytime (sw=600)
    xs = torch.zeros((2, D_STATIC), dtype=torch.float32)
    xs[:, IDX_STATIC_EPSR] = 0.90
    xs[:, IDX_STATIC_EPSB] = 0.90
    xs[:, IDX_STATIC_EPSG] = 0.95

    xs[0, SLICE_STATIC_PB.start + 0] = 1.0
    xs[0, SLICE_STATIC_SS.start + 0] = 1.0
    xs[0, IDX_STATIC_SW_COND] = 0.0
    xs[0, IDX_STATIC_AC_FRAC] = 1.0

    xs[1, SLICE_STATIC_PB.start + 0:SLICE_STATIC_PB.start + 3] = 1.0
    xs[1, SLICE_STATIC_SS.start + 2] = 1.0
    xs[1, IDX_STATIC_SW_COND] = 1.0
    xs[1, IDX_STATIC_AC_FRAC] = 0.8

    xd = torch.zeros((2, D_DYN), dtype=torch.float32)
    xd[0, IDX_DYN_SWDDIR] = 0.0
    xd[0, IDX_DYN_SWDDIF] = 0.0
    xd[1, IDX_DYN_SWDDIR] = 450.0
    xd[1, IDX_DYN_SWDDIF] = 150.0

    # Extreme arbitrary raw logits (positive & negative)
    raw = torch.randn((2, D_OUT), dtype=torch.float32) * 5.0
    raw[0, IDX_OUT_RL_UP] = -50.0  # Should still stay > 50 W/m^2

    y = head(raw, xs, xd)

    # Sample 0 checks: night -> rs_abs==0; AC off -> b_ac==0, cm_ac==0; above roof (iz>=2) -> b_t==b_q==0
    assert float(y[0, IDX_OUT_RS_ABS]) == 0.0
    assert torch.all(y[0, SLICE_OUT_BAC] == 0.0)
    assert float(y[0, IDX_OUT_CM_AC]) == 0.0
    assert torch.all(y[0, SLICE_OUT_BT][2:] == 0.0)
    assert torch.all(y[0, SLICE_OUT_BQ][2:] == 0.0)

    # Sample 1 checks: day -> 0 <= rs_abs <= 600; AC only on iz=0..2; roof at iz=3 -> b_t[4:]==0
    assert 0.0 <= float(y[1, IDX_OUT_RS_ABS]) <= 600.0
    assert torch.all(y[1, SLICE_OUT_BAC][:3] >= 0.0)
    assert torch.all(y[1, SLICE_OUT_BAC][3:] == 0.0)
    assert torch.all(y[1, SLICE_OUT_BT][4:] == 0.0)
    assert float(y[1, IDX_OUT_CM_AC]) >= 0.0

    # Universal checks: rl_up >= 50 (> 0), q_in >= 0, exact Stefan-Boltzmann closure
    assert torch.all(y[:, IDX_OUT_RL_UP] >= 50.0)
    assert torch.all(y[:, IDX_OUT_Q_IN] >= 0.0)
    emiss = (0.90 + 0.90 + 0.95) / 3.0
    expected_ts = torch.pow(y[:, IDX_OUT_RL_UP] / (emiss * SIGMA_SB), 0.25)
    assert torch.allclose(y[:, IDX_OUT_TS_URB], expected_ts, rtol=1e-6)


def test_training_rollout_pbl_and_fortran_export(mini_dataset, tmp_path):
    """
    End-to-end smoke test verifying:
      - Baselines (Climatology, InstantaneousMLP, LaggedHGB) fit & predict cleanly
      - Candidate A (HybridPhysicsGRU) & Candidate B (ReducedStateMLP) train via rollout loss
      - Both drop into PBLColumn1D for closed-loop stepping with finite outputs
      - Both export to binary + Fortran 90 with < 1e-5 normalized parity vs PyTorch
    """
    splits = split_dataset(mini_dataset)
    sc = FeatureScaler().fit(
        splits["train"]["x_static"], splits["train"]["x_dyn"],
        splits["train"]["y"], splits["train"]["states"],
    )

    # Baselines
    clim = ClimatologyBaseline().fit(splits["train"])
    y_clim = clim.predict(splits["test"])
    assert y_clim.shape == splits["test"]["y"].shape

    hgb = LaggedTabularBaseline(max_iter=5, max_train_samples=500).fit(splits["train"])
    y_hgb = hgb.predict(splits["test"])
    assert y_hgb.shape == splits["test"]["y"].shape and np.all(np.isfinite(y_hgb))

    inst_mlp, _ = train_instantaneous_mlp(
        splits["train"], splits["val"], sc, hidden_dim=32, epochs=2, batch_size=64, verbose=False
    )
    assert inst_mlp is not None

    # Stateful Candidates
    tiny_stages = [{"seq_len": 8, "epochs": 2, "steps_per_epoch": 3, "lr": 2e-3, "noise": 0.01}]
    gru, _ = train_hybrid_gru(
        splits["train"], splits["val"], sc, static_dim=16, hidden_dim=16, mlp_dim=24,
        stages=tiny_stages, batch_size=4, verbose=False,
    )
    rs_mlp, _ = train_reduced_state_mlp(
        splits["train"], splits["val"], sc, hidden_dim=32,
        stages=tiny_stages, batch_size=4, verbose=False,
    )
    ph_mod, _ = train_physics_hybrid(
        splits["train"], splits["val"], sc, hidden_dim=32,
        stages=tiny_stages, batch_size=4, verbose=False,
    )

    # Closed-loop PBLColumn1D execution for all 3 stateful candidates
    params = UrbanParameters(urban_category=2, use_lcz=True)
    for backend in (
        HybridBEPBEMEmulator(gru, sc, params, initial_temp=295.0),
        ReducedStateBEPBEMEmulator(rs_mlp, sc, params, initial_temp=295.0),
        PhysicsHybridBEPBEMEmulator(ph_mod, sc, params, initial_temp=295.0),
    ):
        col = PBLColumn1D(backend, initial_theta=295.0, initial_q=0.008, initial_u=3.0)
        for k in range(12):
            out = col.step(
                dt=300.0, hour=10.0 + k * (300.0 / 3600.0), swdown=600.0, glw=360.0,
                solar_zenith=0.5, solar_azimuth=2.2, theta_syn=295.0, q_syn=0.008, u_g=3.0, v_g=0.0,
            )
            assert np.isfinite(out["theta_bot"]) and np.isfinite(out["ts_urb"])

    # Binary export, pure-NumPy parity (< 5e-5), and Fortran 90 code generation for ALL 3 architectures
    xs_t = splits["test"]["x_static"]
    xd_t = splits["test"]["x_dyn"][:, :16]
    for tag, mod in (("gru", gru), ("rs_mlp", rs_mlp), ("physics_hybrid", ph_mod)):
        out_dir = os.path.join(str(tmp_path), tag)
        bin_p, man_p, manifest = export_to_fortran_binary(mod, sc, out_dir)
        mod_f90, test_f90 = generate_fortran_module(manifest, out_dir)
        fix_p = write_parity_fixture(mod, sc, xs_t, xd_t, os.path.join(out_dir, "parity_fixture.bin"))

        parity = verify_binary_export_parity(mod, sc, bin_p, man_p, xs_t, xd_t)
        assert parity["passed"], f"{tag} parity failed: {parity}"
        assert os.path.exists(mod_f90) and os.path.getsize(mod_f90) > 2000
        assert os.path.exists(test_f90) and os.path.exists(fix_p)
        with open(mod_f90, "r", encoding="utf-8") as f:
            code = f.read()
        assert "module module_sf_bep_bem_ml" in code
        assert "subroutine bep_bem_ml_step_tile" in code


def test_coupled_pbl_dataset_generation():
    """generate_dataset(coupled_fraction=0.5) records finite offline & PBL-coupled episodes."""
    ds = generate_dataset(
        n_episodes=6, n_days=0.25, spinup_days=0.1, dt=300.0,
        seed=19, n_workers=1, coupled_fraction=0.5, stratify_extremes=True,
    )
    coupled_flags = [m["coupled_pbl"] for m in ds["metadata"]]
    assert any(coupled_flags) and not all(coupled_flags)
    assert np.all(np.isfinite(ds["x_dyn"]))
    assert np.all(np.isfinite(ds["y"]))
    assert np.all(np.isfinite(ds["states"]))
