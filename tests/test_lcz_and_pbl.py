import numpy as np
import pytest

from bep_bem_offline import (
    UrbanParameters,
    BepBem1DModel,
    PBLColumn1D,
    default_mesoscale_grid,
    interpol_meso_to_urban,
    compute_meso_geometry,
    map_urban_tendencies_to_meso,
)


@pytest.mark.parametrize("lcz_id", list(range(1, 12)))
def test_all_wudapt_lcz_classes_load_and_step(lcz_id):
    """All 11 WRF v4.8.0 URBPARM_LCZ.TBL classes initialize and step stably."""
    params = UrbanParameters(urban_category=lcz_id, use_lcz=True)
    model = BepBem1DModel(initial_temp=295.0, initial_humidity=0.008, params=params)

    n_lvl = 15
    u = np.full(n_lvl, 3.0)
    v = np.full(n_lvl, 1.0)
    pt = np.full(n_lvl, 297.0)
    q = np.full(n_lvl, 0.008)
    rho = np.full(n_lvl, 1.18)
    p = np.full(n_lvl, 101300.0)

    model.step(
        dt=300.0, hour=13.0, u_air=u, v_air=v, t_air=pt, q_air=q, rho_air=rho, p_air=p,
        swdown=800.0, glw=380.0, solar_zenith=0.35, solar_azimuth=2.6, is_potential_temp=True,
    )
    coefs = model.get_wrf_coefficients(pt, q, rho, u_air=u, v_air=v, p_air=p, n_levels=n_lvl)
    diag = model.get_surface_diagnostics()
    state = model.get_reduced_state()

    assert coefs["b_t"].shape == (n_lvl,)
    assert np.all(np.isfinite(coefs["b_t"]))
    assert diag["rs_abs"] >= 0.0 and diag["rs_abs"] <= 800.0
    assert diag["rl_up"] > 100.0
    assert 250.0 < diag["ts_urb"] < 360.0
    assert state.shape == (11,)
    assert np.all(np.isfinite(state))

    # LCZ 11 (Asphalt) has SW_COND=0 -> zero AC
    if lcz_id == 11:
        assert np.allclose(coefs["b_ac"], 0.0)
        assert diag["cm_ac_urb"] == 0.0


def test_continuous_morphology_wrf_param_mapping():
    """UrbanParameters.from_continuous_morphology satisfies WRF param() formulas for B and W."""
    h_mean = 20.0
    lp = 0.35
    lb = 1.15
    frc = 0.85
    params = UrbanParameters.from_continuous_morphology(
        base_lcz=2, h_mean=h_mean, h_std=4.0, lp=lp, lb=lb, frc_urb=frc,
    )

    eff_h = sum(h * p for h, p in zip(params["building_heights"], params["building_percentages"]))
    expected_b = 2.0 * eff_h * lp / (lb - lp)
    expected_w = 2.0 * eff_h * lp * ((frc / lp) - 1.0) / (lb - lp)

    assert np.isclose(params["building_width"], expected_b, rtol=1e-6)
    assert np.isclose(params["street_width"], expected_w, rtol=1e-6)
    assert np.isclose(sum(params["building_percentages"]), 1.0, atol=1e-6)
    assert max(params["building_heights"]) <= 70.0


def test_upward_rad_diagnostics_physical_closure():
    """get_surface_diagnostics() obeys Stefan-Boltzmann closure and albedo bounds."""
    model = BepBem1DModel(urban_category=1, initial_temp=296.0, use_lcz=True)
    n_lvl = 15
    u, v = np.full(n_lvl, 2.5), np.full(n_lvl, 0.5)
    pt, q = np.full(n_lvl, 302.0), np.full(n_lvl, 0.010)
    rho, p = np.full(n_lvl, 1.17), np.full(n_lvl, 101000.0)

    # Daytime
    model.step(300.0, 13.0, u, v, pt, q, rho, p, 850.0, 390.0, 0.3, 2.8, is_potential_temp=True)
    d_day = model.get_surface_diagnostics()
    sigma = 5.67e-08
    assert np.isclose(d_day["rl_up"], d_day["emiss"] * sigma * (d_day["ts_urb"] ** 4), rtol=1e-6)
    assert 0.0 < d_day["albedo_urb"] < 1.0
    assert np.isclose(d_day["albedo_urb"], 1.0 - d_day["rs_abs"] / 850.0, rtol=1e-6)
    assert d_day["grdflx_urb"] > 0.0  # Daytime net heat storage into fabric

    # Nighttime
    model.step(300.0, 2.0, u, v, pt - 6.0, q, rho, p, 0.0, 320.0, 2.2, 0.5, is_potential_temp=True)
    d_night = model.get_surface_diagnostics()
    assert d_night["rs_abs"] == 0.0
    assert d_night["rl_up"] > 200.0


def test_conservative_meso_urban_grid_mapping():
    """interpol_meso_to_urban and map_urban_tendencies_to_meso preserve exact column integrals."""
    params = UrbanParameters(urban_category=1, use_lcz=True)  # 40-60 m tall LCZ 1
    model = BepBem1DModel(initial_temp=295.0, params=params)
    c = model.canyon

    # Stretched non-coincident mesoscale grid (0, 8, 18, 32, 50, 75, 110 m)
    z_meso = np.array([0.0, 8.0, 18.0, 32.0, 50.0, 75.0, 110.0])
    z_urb = np.arange(16, dtype=float) * 5.0  # 0..75 m

    # Constant field interpolation must be exact
    const_m = np.full(len(z_meso) - 1, 298.5)
    interp_u = interpol_meso_to_urban(z_meso, const_m, z_urb)
    assert np.allclose(interp_u, 298.5, atol=1e-12)

    # Column integral conservation of volumetric tendency mapping
    vl_m, sf_m, dl_u_m, dlg_m = compute_meso_geometry(z_meso, c.z, c.pb, c.ss, c.ws, c.building_width)
    pb_pad = np.zeros(17)
    pb_pad[:len(c.pb)] = c.pb
    vl_u = 1.0 - pb_pad[1:16] * c.building_width / (c.ws + c.building_width)

    rng = np.random.default_rng(7)
    prof_u = rng.uniform(-0.002, 0.005, size=15)
    prof_m = map_urban_tendencies_to_meso(z_meso, z_urb, vl_u, vl_m, prof_u)

    int_u = np.sum(prof_u * vl_u * np.diff(z_urb))
    int_m = np.sum(prof_m * vl_m * np.diff(z_meso))
    assert np.isclose(int_u, int_m, rtol=1e-10)
    assert np.all(vl_m > 0.0) and np.all(vl_m <= 1.0)
    assert np.all(sf_m > 0.0) and np.all(sf_m <= 1.0)
    assert np.all(dlg_m > 0.0)


def test_pbl_column_48h_coupled_stability():
    """PBLColumn1D coupled with LCZ 2 BepBem1DModel remains physically bounded over 48 hours."""
    params = UrbanParameters(urban_category=2, use_lcz=True)
    urban = BepBem1DModel(initial_temp=297.0, initial_humidity=0.009, params=params)
    col = PBLColumn1D(urban, z_meso=default_mesoscale_grid(), initial_theta=297.0, initial_q=0.009, initial_u=3.5)

    dt = 300.0
    n_steps = int(48 * 3600 / dt)
    th_bot = []
    for k in range(n_steps):
        hr = (k * dt / 3600.0) % 24.0
        sun = max(0.0, np.sin(np.pi * (hr - 6.0) / 12.0))
        sw = 820.0 * (sun ** 1.3) if 6.0 <= hr <= 18.0 else 0.0
        zen = np.arccos(max(0.05, sun)) if sw > 0.0 else 2.2
        out = col.step(
            dt=dt, hour=hr, swdown=sw, glw=360.0, solar_zenith=zen, solar_azimuth=2.5,
            theta_syn=298.0, q_syn=0.009, u_g=4.0, v_g=1.0,
        )
        th_bot.append(out["theta_bot"])

    th_arr = np.array(th_bot)
    assert np.all(np.isfinite(th_arr))
    assert np.all((th_arr > 280.0) & (th_arr < 330.0))
    # Clear diurnal cycle develops (daytime warmer than nighttime)
    assert (np.max(th_arr[-288:]) - np.min(th_arr[-288:])) > 1.5
    assert np.all(np.isfinite(col.u)) and np.all(col.tke >= 0.02)
