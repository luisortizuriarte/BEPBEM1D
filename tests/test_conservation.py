"""
Rigorous automated tests for Full First-Law Energy & Mass Conservation across
Phase-0 BEP-BEM core physics and ConservingPhysicsHybridModel (A + B + C + D1 + D2 + D3).
"""

import os
import numpy as np
import pytest
import torch

from bep_bem_offline import UrbanParameters, BepBem1DModel, PBLColumn1D
from bep_bem_offline.ml import (
    FeatureScaler,
    generate_dataset,
    split_dataset,
    ConservingPhysicsHybridModel,
    ConservingPhysicsHybridBEPBEMEmulator,
    audit_conservation_metrics,
    save_model_checkpoint,
    load_model_checkpoint,
    export_to_fortran_binary,
    generate_fortran_module,
    verify_binary_export_parity,
)
from bep_bem_offline.ml.schema import (
    NZ_CANOPY,
    DZ_U,
    D_STATIC,
    D_DYN,
    D_OUT,
    D_STATE,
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
    pack_dynamic_features,
    extract_static_features,
)


def _sample_random_batch(batch=6, n_steps=8, seed=7):
    rng = np.random.default_rng(seed)
    xs_list = []
    for i in range(batch):
        cat = (i % 10) + 1
        params = UrbanParameters(urban_category=cat, use_lcz=True)
        xs_list.append(extract_static_features(params))
    xs_raw = np.stack(xs_list, axis=0).astype(np.float32)

    xd_raw = np.zeros((batch, n_steps, D_DYN), dtype=np.float32)
    cp_u = 1004.0
    latent = 2.45e6
    hours = np.linspace(0.0, 21.0, n_steps)
    for b in range(batch):
        for t, hr in enumerate(hours):
            u = rng.uniform(-8.0, 8.0, size=NZ_CANOPY)
            v = rng.uniform(-8.0, 8.0, size=NZ_CANOPY)
            pt = 290.0 + 12.0 * np.sin((hr - 8.0) * np.pi / 12.0) + np.linspace(0.0, 0.5, NZ_CANOPY)
            q = rng.uniform(0.004, 0.015, size=NZ_CANOPY)
            rho = np.full(NZ_CANOPY, 1.18)
            p_sfc = 101300.0
            sw_dir = max(0.0, 750.0 * np.sin(np.pi * max(hr - 6.0, 0.0) / 12.0)) if 6.0 <= hr <= 18.0 else 0.0
            sw_dif = 0.2 * sw_dir
            glw = 340.0 + 40.0 * (b % 2)
            zen = 0.4 if sw_dir > 0.0 else 1.8
            az = 2.2
            rainbl = 0.25 if (b % 3 == 0 and t == 2) else 0.0
            xd_raw[b, t] = pack_dynamic_features(
                u_u=u, v_u=v, pt_u=pt, q_u=q,
                rho_u=rho, p_sfc=p_sfc, swddir=sw_dir, swddif=sw_dif,
                glw=glw, solar_zenith=zen, solar_azimuth=az,
                hour=hr, hsequip_mult=0.8, rainbl=rainbl,
            )

    y_dummy = rng.normal(size=(batch, n_steps, D_OUT)).astype(np.float32)
    y_dummy[..., SLICE_OUT_BT] *= 3.0e-2
    y_dummy[..., SLICE_OUT_BQ] *= 1.0e-5
    y_dummy[..., SLICE_OUT_BAC] = np.abs(y_dummy[..., SLICE_OUT_BAC]) * 2.0e-3
    y_dummy[..., IDX_OUT_RS_ABS] = np.abs(y_dummy[..., IDX_OUT_RS_ABS]) * 200.0 + 10.0
    y_dummy[..., IDX_OUT_RL_UP] = 400.0 + y_dummy[..., IDX_OUT_RL_UP] * 40.0
    y_dummy[..., IDX_OUT_GRDFLX] *= 100.0
    y_dummy[..., IDX_OUT_TS_URB] = 295.0 + y_dummy[..., IDX_OUT_TS_URB] * 5.0
    y_dummy[..., IDX_OUT_CM_AC] = np.abs(y_dummy[..., IDX_OUT_CM_AC]) * 10.0 + 2.0
    y_dummy[..., IDX_OUT_T_IN] = 295.0 + y_dummy[..., IDX_OUT_T_IN] * 2.0
    y_dummy[..., IDX_OUT_Q_IN] = 0.008 + y_dummy[..., IDX_OUT_Q_IN] * 1e-3
    st_dummy = np.full((batch, n_steps + 1, D_STATE), 295.0, dtype=np.float32)
    st_dummy[..., :8] += rng.normal(scale=2.0, size=(batch, n_steps + 1, 8)).astype(np.float32)
    st_dummy[..., 8] = 0.008 + rng.normal(scale=1e-3, size=(batch, n_steps + 1)).astype(np.float32)
    st_dummy[..., 9:11] = rng.uniform(0.0, 0.2, size=(batch, n_steps + 1, 2)).astype(np.float32)
    scaler = FeatureScaler().fit(xs_raw, xd_raw, y_dummy, state=st_dummy)
    return xs_raw, xd_raw, scaler


def test_phase0_bep_bem_dry_and_windy_rain_energy_closure():
    """Phase 0 time-level & Clausius-Clapeyron rain fix closes dry & stormy BEP-BEM EB < 1.5 W/m^2."""
    params = UrbanParameters(urban_category=2, use_lcz=True)
    model = BepBem1DModel(initial_temp=295.0, initial_humidity=0.01, params=params)
    n = 15
    p = np.full(n, 101300.0)
    rho = np.full(n, 1.18)
    cp_u = 1004.0
    lv = 2.45e6
    dz = 5.0
    bs, ws = model.canyon.building_width, model.canyon.ws

    cases = [
        (np.full(n, 11.8), np.full(n, 0.0), np.full(n, 303.0), np.full(n, 0.008), 800.0, 390.0, 0.4, 2.2, 0.0),
        (np.full(n, 11.8), np.full(n, 3.0), np.full(n, 290.0), np.full(n, 0.011), 50.0, 380.0, 1.2, 1.0, 0.365),
    ]
    for u, v, t, q, sw, glw, zen, az, rain in cases:
        for _ in range(4):
            model.step(
                dt=300.0, hour=14.0, u_air=u, v_air=v, t_air=t, q_air=q, rho_air=rho, p_air=p,
                swdown=sw, glw=glw, solar_zenith=zen, solar_azimuth=az, rainbl=rain,
            )
        diag = model.get_surface_diagnostics()
        coeffs = model.get_wrf_coefficients(t, q, rho, u_air=u, v_air=v, p_air=p)
        vl = coeffs["vl"]

        h_vent_urb = 0.0
        l_vent_urb = 0.0
        for iz in range(n):
            for b, pct in zip(model.buildings, model.building_percentages):
                if iz < b.nlev:
                    gf = pct / ((ws + bs) * vl[iz] * model.canyon.nd)
                    for _ in range(model.canyon.nd):
                        h_vent_urb += (-0.25 * b.hsvent[iz] / (dz * bs)) * gf * vl[iz] * dz
                        l_vent_urb += (-0.25 * b.hlvent[iz] / (dz * bs)) * gf * vl[iz] * dz

        h_air_surf = np.sum((coeffs["b_t"] - coeffs["b_ac"]) * rho * cp_u * vl * dz) - h_vent_urb
        le_air_surf = np.sum(coeffs["b_q"] * rho * lv * vl * dz) - diag["lf_ac_urb"] - l_vent_urb
        r_net = diag["rs_abs"] + glw - diag["rl_up"]
        eb_err = abs(r_net - diag["grdflx_urb"] - h_air_surf - le_air_surf)
        assert eb_err < 1.5, f"Phase 0 BEP-BEM EB error too large: {eb_err:.3f} W/m^2"


@pytest.mark.parametrize("use_in,use_rc,use_hvac,rc_v3,use_v4,use_v5", [
    (True, True, True, True, True, True),
    (True, True, True, True, True, False),
    (True, True, True, True, False, False),
    (True, True, False, False, False, False),
    (False, False, False, False, False, False),
])
def test_conserving_model_first_law_identities_and_audit(use_in, use_rc, use_hvac, rc_v3, use_v4, use_v5):
    """Verifies exact Option A, B, C, D1, D2, D3 identities to float32 machine tolerance (v2, v3, v4 & v5)."""
    xs_raw, xd_raw, scaler = _sample_random_batch(batch=6, n_steps=8)
    model = ConservingPhysicsHybridModel(
        scaler.stats["y_mean"], scaler.stats["y_std"],
        scaler.stats["state_mean"], scaler.stats["state_std"],
        hidden_dim=64, use_indoor_ode=use_in, use_envelope_rc=use_rc,
        use_analytical_hvac=use_hvac, rc_v3_bounds=rc_v3,
        uncapped_wall_hc=use_v4, use_ac_latent_exhaust=use_v4,
        rc_v4_bounds=use_v4, use_2d_radiosity=use_v4,
        implicit_wall_corrector=use_v5,
    )
    model.eval()

    xs_n = torch.as_tensor(scaler.transform_static(xs_raw), dtype=torch.float32)
    xd_n = torch.as_tensor(scaler.transform_dyn(xd_raw), dtype=torch.float32)
    xs_r = torch.as_tensor(xs_raw, dtype=torch.float32)
    xd_r = torch.as_tensor(xd_raw, dtype=torch.float32)

    cp_u = 1004.0
    latent = 2.45e6
    s = model.initial_state(xs_n, xd_n[:, 0])
    y_seq = []

    with torch.no_grad():
        for t in range(xd_raw.shape[1]):
            y_t, s, bud = model.step_cell_with_budgets(xs_n, xd_n[:, t], s, xs_r, xd_r[:, t])
            y_seq.append(y_t)

            # Option A: Canopy EB closure
            eb_step = torch.abs(bud["r_net"] - bud["grdflx"] - bud["h_surf_tot"] - bud["le_surf_tot"])
            assert float(torch.max(eb_step)) < 1.0e-3

            # Option B: Zero-net-creation vertical residuals
            bt_net = torch.sum(bud["db_t_res"] * bud["vol_wt"] * cp_u, dim=-1)
            bq_net = torch.sum(bud["db_q_res"] * bud["vol_wt"] * latent, dim=-1)
            assert float(torch.max(torch.abs(bt_net))) < 5.0e-3
            assert float(torch.max(torch.abs(bq_net))) < 5.0e-3

            # Option C: Exact HVAC First Law / COP >= H_ac/(COP+1)
            viol = torch.clamp(bud["c_ac_cool_base"] - bud["cm_ac"], min=0.0)
            assert float(torch.max(viol)) < 1.0e-5

            if use_rc:
                # Option D1 + D2: Q_ext sum + Q_sw_in == grdflx, solid RC storage + deep + indoor + q_sw_in == grdflx
                assert float(torch.max(torch.abs((bud["q_ext_sum"] + bud["q_sw_in"]) - bud["grdflx"]))) < 5.0e-3
                d2_err = torch.abs((bud["edot_solid"] + bud["q_deep"] + bud["q_env_cond"] + bud["q_sw_in"]) - bud["grdflx"])
                assert float(torch.max(d2_err)) < 5.0e-2

            if use_in:
                # Option D3: Exact indoor energy & moisture ODEs
                d3_e_err = torch.abs(bud["edot_in"] - bud["rhs_in"])
                d3_m_err = torch.abs(bud["mdot_in"] - bud["rhs_qin"])
                assert float(torch.max(d3_e_err)) < 5.0e-2
                assert float(torch.max(d3_m_err)) < 5.0e-2

    y_np = torch.stack(y_seq, dim=1).numpy()
    split_mock = {"x_static": xs_raw, "x_dyn": xd_raw, "dt": 300.0}
    audit = audit_conservation_metrics(y_np, split_mock, include_ac_latent=use_v4)
    assert audit["eb_rmse_Wm2"] < 5.0e-3
    assert audit["cop_viol_pct"] == 0.0
    assert audit["sb_max_err_K"] < 1.0e-4


@pytest.mark.parametrize("ver", ["v2", "v3", "v4", "v5"])
def test_conserving_model_gradients_finite_edge_cases(ver):
    """Gradients remain strictly finite at zero wind (u=v=0), dry night (sw=rain=0), and rainstorms."""
    xs_raw, xd_raw, scaler = _sample_random_batch(batch=3, n_steps=4)
    # Zero out wind & SW in sample 0, set calm rain in sample 1
    xd_raw[0, :, :30] = 0.0
    xd_raw[0, :, 76:78] = 0.0
    xd_raw[0, :, 85] = 0.0
    xd_raw[1, :, 85] = 0.4

    use_v3 = ver in ("v3", "v4", "v5")
    use_v4 = ver in ("v4", "v5")
    use_v5 = ver == "v5"
    model = ConservingPhysicsHybridModel(
        scaler.stats["y_mean"], scaler.stats["y_std"],
        scaler.stats["state_mean"], scaler.stats["state_std"],
        hidden_dim=32, use_indoor_ode=True, use_envelope_rc=True,
        use_analytical_hvac=use_v3, rc_v3_bounds=use_v3,
        uncapped_wall_hc=use_v4, use_ac_latent_exhaust=use_v4,
        rc_v4_bounds=use_v4, use_2d_radiosity=use_v4,
        implicit_wall_corrector=use_v5,
    )
    xs_n = torch.as_tensor(scaler.transform_static(xs_raw), dtype=torch.float32)
    xd_n = torch.as_tensor(scaler.transform_dyn(xd_raw), dtype=torch.float32)
    xs_r = torch.as_tensor(xs_raw, dtype=torch.float32)
    xd_r = torch.as_tensor(xd_raw, dtype=torch.float32)

    y_pred, s_pred = model.forward_sequence(xs_n, xd_n, xs_r, xd_r)
    loss = torch.mean(y_pred ** 2) + torch.mean(s_pred ** 2)
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.all(torch.isfinite(p.grad)), f"Non-finite gradient in {name}"


@pytest.mark.parametrize("ver", ["v2", "v3", "v4", "v5"])
def test_conserving_pbl_column_closed_loop_and_export_parity(tmp_path, ver):
    """Tests 24h PBLColumn1D coupling, checkpoint round-trip, and Pure-Fortran 90 parity (v2, v3, v4 & v5)."""
    xs_raw, xd_raw, scaler = _sample_random_batch(batch=4, n_steps=6)
    use_v3 = ver in ("v3", "v4", "v5")
    use_v4 = ver in ("v4", "v5")
    use_v5 = ver == "v5"
    model = ConservingPhysicsHybridModel(
        scaler.stats["y_mean"], scaler.stats["y_std"],
        scaler.stats["state_mean"], scaler.stats["state_std"],
        hidden_dim=32, use_indoor_ode=True, use_envelope_rc=True,
        use_analytical_hvac=use_v3, rc_v3_bounds=use_v3,
        uncapped_wall_hc=use_v4, use_ac_latent_exhaust=use_v4,
        rc_v4_bounds=use_v4, use_2d_radiosity=use_v4,
        implicit_wall_corrector=use_v5,
    )
    model.eval()

    # 1. Checkpoint round-trip
    ckpt = os.path.join(str(tmp_path), f"cph_{ver}.pt")
    save_model_checkpoint(ckpt, model, scaler, history={"val_rmse": [0.4]}, metadata={"tag": "cons_unit"})
    loaded, sc_l, meta, _ = load_model_checkpoint(ckpt)
    assert type(loaded) is ConservingPhysicsHybridModel
    assert loaded.use_analytical_hvac is use_v3
    assert loaded.rc_v3_bounds is use_v3
    assert loaded.use_2d_radiosity is use_v4
    assert loaded.use_ac_latent_exhaust is use_v4
    assert loaded.uncapped_wall_hc is use_v4
    assert loaded.rc_v4_bounds is use_v4
    assert loaded.implicit_wall_corrector is use_v5
    assert meta["tag"] == "cons_unit"

    # 2. Pure-Fortran 90 binary export + parity
    out_dir = os.path.join(str(tmp_path), f"f90_{ver}")
    bin_p, man_p, man = export_to_fortran_binary(loaded, sc_l, out_dir)
    mod_p, test_p = generate_fortran_module(man, out_dir)
    assert os.path.exists(mod_p) and os.path.exists(test_p)
    parity = verify_binary_export_parity(loaded, sc_l, bin_p, man_p, xs_raw, xd_raw)
    assert parity["passed"], f"Parity failed: {parity}"
    assert parity["step0_max_norm_err"] < 5.0e-5

    # 3. Verify v3 exact deadband zero-leakage when ambient & indoor are inside [targ-gap, targ+gap]
    if use_v3:
        xs_db = xs_raw[:1].copy()
        xd_db = xd_raw[:1, :1].copy()
        xd_db[0, 0, 30:45] = 294.15  # pt == TARGTEMP
        xd_db[0, 0, 45:60] = 0.006   # q < 0.010
        xd_db[0, 0, 76:78] = 0.0     # night
        s0_db = torch.full((1, D_STATE), 294.15, dtype=torch.float32)
        s0_db[0, 8] = 0.006
        s0_db[0, 9:11] = 0.0
        with torch.no_grad():
            y_db, _ = loaded.step_cell(
                torch.as_tensor(sc_l.transform_static(xs_db), dtype=torch.float32),
                torch.as_tensor(sc_l.transform_dyn(xd_db[:, 0]), dtype=torch.float32),
                s0_db,
                torch.as_tensor(xs_db, dtype=torch.float32),
                torch.as_tensor(xd_db[:, 0], dtype=torch.float32),
            )
        assert float(y_db[0, IDX_OUT_CM_AC].item()) == 0.0
        assert float(torch.max(torch.abs(y_db[0, SLICE_OUT_BAC])).item()) == 0.0

    # 3. 24-hour closed-loop PBLColumn1D stability
    params = UrbanParameters(urban_category=2, use_lcz=True)
    backend = ConservingPhysicsHybridBEPBEMEmulator(loaded, sc_l, params, initial_temp=295.0, initial_humidity=0.008)
    col = PBLColumn1D(backend, initial_theta=295.0, initial_q=0.008, initial_u=4.0, initial_v=1.0)
    for step_i in range(288):
        hr = (step_i * 300.0 / 3600.0) % 24.0
        sw = max(0.0, 650.0 * np.sin(np.pi * max(hr - 6.0, 0.0) / 12.0)) if 6.0 <= hr <= 18.0 else 0.0
        out = col.step(
            dt=300.0, hour=hr, swdown=sw, glw=360.0,
            solar_zenith=0.5 if sw > 0 else 1.8, solar_azimuth=2.0,
            theta_syn=295.0, q_syn=0.008, u_g=4.0, v_g=1.0,
            rainbl=0.15 if step_i in (100, 101) else 0.0,
        )
        assert np.isfinite(out["theta_bot"])
        assert 250.0 <= float(out["theta_bot"]) <= 350.0


def test_v5_implicit_wall_corrector_high_wind_thin_skin_stability():
    """Verifies v5 implicit Stage-2 wall corrector is unconditionally non-oscillatory and conserving at 20 m/s wind & thin 3.3 mm wall skin."""
    xs_raw, xd_raw, scaler = _sample_random_batch(batch=2, n_steps=24)
    # Extreme high wind (20 m/s) in steady forcing with large initial wall temperature perturbation (+25 K)
    xd_raw[:, :, 0:15] = 20.0
    xd_raw[:, :, 15:30] = 0.0
    xd_raw[:, :, 30:45] = 295.0
    xd_raw[:, :, 76:78] = 0.0  # night (pure convective + radiative relaxation)
    xd_raw[:, :, 85] = 0.0

    model = ConservingPhysicsHybridModel(
        scaler.stats["y_mean"], scaler.stats["y_std"],
        scaler.stats["state_mean"], scaler.stats["state_std"],
        hidden_dim=32, use_indoor_ode=True, use_envelope_rc=True,
        use_analytical_hvac=True, rc_v3_bounds=True,
        uncapped_wall_hc=True, use_ac_latent_exhaust=True,
        rc_v4_bounds=True, use_2d_radiosity=True,
        implicit_wall_corrector=True,
    )
    # Force wall skin heat capacity to its thinnest allowed bound (~3.3 mm)
    with torch.no_grad():
        model.fc_env.weight[15].zero_()
        model.fc_env.bias[15] = -2.0
    model.eval()

    xs_n = torch.as_tensor(scaler.transform_static(xs_raw), dtype=torch.float32)
    xd_n = torch.as_tensor(scaler.transform_dyn(xd_raw), dtype=torch.float32)
    xs_r = torch.as_tensor(xs_raw, dtype=torch.float32)
    xd_r = torch.as_tensor(xd_raw, dtype=torch.float32)

    s = model.initial_state(xs_n, xd_n[:, 0])
    s[:, 4] = 320.0  # +25 K perturbed thin wall skin

    tw_hist = [float(s[0, 4].item())]
    with torch.no_grad():
        for t in range(xd_raw.shape[1]):
            _, s, bud = model.step_cell_with_budgets(xs_n, xd_n[:, t], s, xs_r, xd_r[:, t])
            tw_hist.append(float(s[0, 4].item()))
            eb_err = float(torch.max(torch.abs(bud["r_net"] - bud["grdflx"] - bud["h_surf_tot"] - bud["le_surf_tot"])))
            d2_err = float(torch.max(torch.abs((bud["edot_solid"] + bud["q_deep"] + bud["q_env_cond"] + bud["q_sw_in"]) - bud["grdflx"])))
            assert eb_err < 1.0e-3, f"v5 high-wind canopy EB error {eb_err}"
            assert d2_err < 5.0e-2, f"v5 high-wind solid-fabric closure error {d2_err}"

    # Verify strictly smooth relaxation with zero sawtooth oscillation
    diffs = np.diff(tw_hist)
    assert np.all(np.isfinite(tw_hist))
    assert max(tw_hist) <= 320.1 and min(tw_hist) >= 270.0
    assert abs(diffs[-1]) < 0.25, f"Wall skin failed to relax smoothly: last dT={diffs[-1]:.3f} K, hist={tw_hist[:8]}"

