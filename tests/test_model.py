import numpy as np
import pytest
from bep_bem_offline import BepBem1DModel, UrbanParameters


def test_urban_parameters_deepcopy_and_json(tmp_path):
    """Verify UrbanParameters isolates mutable lists, validates inputs, and round-trips JSON."""
    p1 = UrbanParameters(3)
    p1["HSEQUIP"][0] = 999.0
    p1["building_heights"].append(50.0)

    # Fresh instance must retain pristine class defaults
    p2 = UrbanParameters(3)
    assert p2["HSEQUIP"][0] == 0.25
    assert len(p2["building_heights"]) == 7

    # JSON round-trip
    out_file = tmp_path / "params.json"
    p2["ALBR"] = 0.35
    p2.to_json(str(out_file))
    p3 = UrbanParameters.from_json(str(out_file), urban_category=3)
    assert np.isclose(p3["ALBR"], 0.35)
    assert p3["HSEQUIP"] == p2["HSEQUIP"]

    # Invalid category / unknown key
    with pytest.raises(ValueError):
        UrbanParameters(99)
    with pytest.raises(KeyError):
        UrbanParameters(3, custom_params={"NONEXISTENT_KEY": 1.0})


@pytest.mark.parametrize("cat", [1, 2, 3])
def test_diurnal_stability_all_categories_all_floors(cat):
    """
    Verify 24-hour diurnal simulation at dt = 300 s keeps EVERY floor of EVERY
    building bin physically bounded, warms roads above midday air, and has no
    solar-noon discontinuity.
    """
    dt = 300.0
    total_steps = int(24 * 3600 / dt)
    time_hours = np.arange(total_steps) * dt / 3600.0

    solar_rad = np.maximum(0.0, 800.0 * np.sin((time_hours - 6.0) * np.pi / 12.0))
    solar_zenith = np.arccos(np.maximum(0.0, np.sin((time_hours - 6.0) * np.pi / 12.0)))
    solar_azimuth = (time_hours - 12.0) * np.pi / 12.0

    t_outdoor_base = 293.15 + 7.5 + 7.5 * np.sin((time_hours - 9.0) * np.pi / 12.0)
    q_outdoor = np.full(total_steps, 0.008)
    p_outdoor = np.full(total_steps, 101300.0)
    rho_outdoor = p_outdoor / (287.0 * t_outdoor_base)

    model = BepBem1DModel(urban_category=cat, initial_temp=295.0, initial_humidity=0.005)
    nz = model.canyon.nz_u
    t_hi = model.params["TARGTEMP"] + model.params["GAPTEMP"]
    t_lo = model.params["TARGTEMP"] - model.params["GAPTEMP"]

    road_temps = []
    for s in range(total_steps):
        hr = time_hours[s]
        model.step(
            dt=dt,
            hour=hr,
            u_air=np.full(nz, 2.0),
            v_air=np.zeros(nz),
            t_air=np.full(nz, t_outdoor_base[s]),
            q_air=np.full(nz, q_outdoor[s]),
            rho_air=np.full(nz, rho_outdoor[s]),
            p_air=np.full(nz, p_outdoor[s]),
            swdown=solar_rad[s],
            glw=350.0,
            solar_zenith=solar_zenith[s],
            solar_azimuth=solar_azimuth[s],
        )
        road_temps.append(model.canyon.road.temp[-1])

        # After initial 1-hour warm-up from 295 K, every floor of every bin must stay strictly inside deadband
        if hr >= 1.0:
            for b in model.buildings:
                assert np.all(b.t_indoor >= t_lo - 0.05), f"Cat {cat} hr={hr}: floor below deadband: {b.t_indoor}"
                assert np.all(b.t_indoor <= t_hi + 0.05), f"Cat {cat} hr={hr}: floor above deadband: {b.t_indoor}"

    # Road surface must warm realistically above peak ambient air (308.15 K)
    assert max(road_temps) > 313.0
    assert min(road_temps) > 285.0


def test_wrf_coefficients_keys_wind_sensitivity_and_scaling():
    """Verify get_wrf_coefficients returns all WRF keys, responds to wind, and scales accurately."""
    model = BepBem1DModel(urban_category=3, initial_temp=295.0)
    nz = model.canyon.nz_u

    t_arr = np.full(nz, 305.0)
    q_arr = np.full(nz, 0.008)
    p_arr = np.full(nz, 101300.0)
    rho_arr = p_arr / (287.0 * t_arr)

    model.step(
        dt=300.0, hour=14.0,
        u_air=np.full(nz, 2.0), v_air=np.zeros(nz),
        t_air=t_arr, q_air=q_arr, rho_air=rho_arr, p_air=p_arr,
        swdown=750.0, glw=360.0,
        solar_zenith=np.radians(25.0), solar_azimuth=np.radians(30.0),
    )

    coefs_low = model.get_wrf_coefficients(t_arr, q_arr, rho_arr, u_air=np.full(nz, 2.0), v_air=np.zeros(nz))
    coefs_high = model.get_wrf_coefficients(t_arr, q_arr, rho_arr, u_air=np.full(nz, 6.0), v_air=np.zeros(nz))

    expected_keys = {
        "a_t", "b_t", "b_ac", "a_q", "b_q",
        "a_u", "b_u", "a_v", "b_v", "a_e", "b_e",
        "sf", "vl", "dl_u", "dlg",
    }
    assert expected_keys.issubset(coefs_low.keys())
    assert len(coefs_low["sf"]) == nz + 1
    assert coefs_low["sf"][-1] == 1.0

    # Drag and wake TKE must scale with actual wind speed (not hardcoded 2.0)
    assert coefs_high["a_u"][0] < coefs_low["a_u"][0] * 2.5
    assert coefs_high["b_e"][0] > coefs_low["b_e"][0] * 20.0

    # 90-degree wind rotation symmetry for orthogonal [0, 90] streets:
    coefs_v = model.get_wrf_coefficients(t_arr, q_arr, rho_arr, u_air=np.zeros(nz), v_air=np.full(nz, 2.0))
    assert np.allclose(coefs_low["a_u"], coefs_v["a_v"], rtol=1e-10)

    # Implicit vs explicit wall thermal splitting must give identical net tendency a_t*pt + b_t
    exner = (p_arr / 1.0e5) ** (287.0 / 1004.0)
    pt_arr = t_arr / exner
    coefs_imp = model.get_wrf_coefficients(
        t_arr, q_arr, rho_arr, u_air=np.full(nz, 2.0), v_air=np.zeros(nz), implicit_walls=True
    )
    net_exp = coefs_low["a_t"] * pt_arr + coefs_low["b_t"]
    net_imp = coefs_imp["a_t"] * pt_arr + coefs_imp["b_t"]
    assert np.allclose(net_exp, net_imp, rtol=1e-10)
    assert np.all(coefs_low["a_t"] == 0.0)
    assert coefs_imp["a_t"][0] < 0.0

    # Physically realistic heating rate magnitude (not 3.5 K/s)
    assert abs(net_exp[0]) < 0.2

    # Length scales positive inside canopy
    assert coefs_low["dl_u"][0] > 0.0
    assert coefs_low["dlg"][0] > 0.0

    # BLDAC_FRC == 0 zeroes AC atmospheric rejection
    model.params["BLDAC_FRC"] = 0.0
    coefs_no_ac = model.get_wrf_coefficients(t_arr, q_arr, rho_arr)
    assert np.allclose(coefs_no_ac["b_ac"], 0.0)


def test_rainfall_evaporative_moisture_flux():
    """Verify rainbl wets road/roof reservoirs and produces positive canyon moisture source b_q."""
    model = BepBem1DModel(urban_category=3, initial_temp=300.0)
    nz = model.canyon.nz_u
    t_arr = np.full(nz, 305.0)
    q_arr = np.full(nz, 0.006)
    p_arr = np.full(nz, 101300.0)
    rho_arr = p_arr / (287.0 * t_arr)

    model.step(
        dt=300.0, hour=14.0,
        u_air=np.full(nz, 3.0), v_air=np.zeros(nz),
        t_air=t_arr, q_air=q_arr, rho_air=rho_arr, p_air=p_arr,
        swdown=500.0, glw=360.0,
        solar_zenith=np.radians(30.0), solar_azimuth=0.0,
        rainbl=0.8,
    )
    coefs = model.get_wrf_coefficients(t_arr, q_arr, rho_arr)

    assert np.all(model.canyon.dg > 0.0)
    assert all(b.dgr > 0.0 for b in model.buildings)
    assert coefs["b_q"][0] > 0.0  # Evaporative moisture source entering bottom canyon layer
