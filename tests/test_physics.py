import numpy as np
import pytest
from bep_bem_offline.thermal_layer import ThermalLayer
from bep_bem_offline.building import Building
from bep_bem_offline.parameters import UrbanParameters


def test_conduction_conservation():
    """Verify that heat conduction conserves energy inside ThermalLayer under zero fluxes."""
    N = 10
    dz = np.full(N, 0.03)
    cs = np.full(N, 1.0e6)
    k = np.full(N + 1, 0.67)

    initial_temp = np.linspace(290.0, 310.0, N)
    layer = ThermalLayer(dz, cs, k, initial_temp)
    initial_energy = float(np.sum(layer.temp * dz * cs))

    dt = 1000.0
    for _ in range(500):
        layer.solve_conduction_conductivity(dt, flux_inner=0.0, flux_outer=0.0)

    final_energy = float(np.sum(layer.temp * dz * cs))
    assert np.allclose(initial_energy, final_energy, rtol=1e-10)
    assert abs(layer.temp[0] - layer.temp[-1]) < 0.1


def test_conduction_conservation_heterogeneous_layers():
    """Verify discrete energy conservation holds even when dz, cs, and k vary across layers."""
    dz = np.array([0.02, 0.04, 0.01, 0.05, 0.005, 0.0025])
    cs = np.array([1.0e6, 2.2e6, 0.5e6, 1.8e6, 0.9e6, 1.4e6])
    k = np.array([0.67, 0.67, 0.15, 0.80, 1.20, 0.50, 0.50])
    initial_temp = np.array([290.0, 305.0, 285.0, 315.0, 295.0, 320.0])

    layer = ThermalLayer(dz, cs, k, initial_temp)
    e0 = float(np.sum(layer.temp * dz * cs))

    for _ in range(200):
        layer.solve_conduction_conductivity(120.0, flux_inner=0.0, flux_outer=0.0)

    e1 = float(np.sum(layer.temp * dz * cs))
    assert np.isclose(e1, e0, rtol=1e-10)


def test_diffusivity_solver_steady_state_and_dirichlet():
    """Verify ground diffusivity solver fixes deep temperature and warms surface under solar load."""
    dz = np.array([0.20, 0.12, 0.08, 0.05, 0.03, 0.02, 0.02, 0.01, 0.005, 0.0025])
    cs = np.full(10, 1.4e6)
    k = np.full(11, 0.4004)
    layer = ThermalLayer(dz, cs, k, initial_temp=293.0, boundary_type=2, boundary_temp=293.0)

    for _ in range(20):
        temp, gf = layer.solve_conduction_diffusivity(
            dt=300.0, flux_surface=-50.0, alb=0.2, rs=700.0, em=0.95, rl=350.0
        )

    assert np.isclose(temp[0], 293.0, atol=1e-12)
    assert temp[-1] > 305.0  # Thin 2.5 mm skin warms rapidly under 700 W/m2 sun
    assert temp[-1] > temp[-2] > temp[0]  # Monotonic temperature gradient from hot surface to deep soil
    assert gf > 0.0


def test_hvac_thermostat_limits():
    """Verify that the HVAC thermostat in Building caps active cooling rate to temp_rat."""
    params = UrbanParameters(urban_category=3)
    params["SW_COND"] = 1
    params["TARGTEMP"] = 297.0
    params["GAPTEMP"] = 0.5

    b = Building(nlev=3, params=params, initial_temp=305.0)
    dt = 10.0

    b.step(
        dt=dt,
        hour=12.0,
        t_outdoor=np.full(3, 305.0),
        q_outdoor=np.full(3, 0.005),
        rho_outdoor=np.full(3, 1.2),
        p_outdoor=np.full(3, 101300.0),
        rswal_ext=np.zeros((4, 3)),
        rlwal_ext=np.zeros((4, 3)),
        rsrof_ext=0.0,
        rlrof_ext=0.0,
        hc_wall_out=np.zeros((4, 3)),
        hc_win_out=np.zeros((4, 3)),
        hc_roof_out=0.0,
    )

    expected_temp = 305.0 - 0.001 * dt
    assert np.allclose(b.t_indoor[0], expected_temp, atol=1e-5)


def test_thermostat_no_overshoot_at_large_dt():
    """
    Regression test for signed rate-capping bug: starting at the bottom of the
    deadband (296.5 K) with dt = 300 s and strong warming loads must land cleanly
    at the upper deadband limit (297.5 K) rather than cooling downward.
    """
    params = UrbanParameters(urban_category=3)
    params["TARGTEMP"] = 297.0
    params["GAPTEMP"] = 0.5

    b = Building(nlev=3, params=params, initial_temp=296.5)
    # Warm walls so hslev pushes t_hyp well above 297.5 K
    for ilev in range(3):
        for iori in range(4):
            b.walls[ilev][iori].temp[:] = 305.0

    b.step(
        dt=300.0,
        hour=12.0,
        t_outdoor=np.full(3, 308.0),
        q_outdoor=np.full(3, 0.008),
        rho_outdoor=np.full(3, 1.15),
        p_outdoor=np.full(3, 101300.0),
        rswal_ext=np.full((4, 3), 250.0),
        rlwal_ext=np.full((4, 3), 400.0),
        rsrof_ext=700.0,
        rlrof_ext=400.0,
        hc_wall_out=np.full((4, 3), 15.0),
        hc_win_out=np.full((4, 3), 15.0),
        hc_roof_out=15.0,
    )

    assert np.allclose(b.t_indoor, 297.5, atol=1e-6)
    assert np.all(b.sensible_ac > 0.0)


def test_hvac_latent_conservation_when_not_cooling():
    """Verify no phantom dehumidification occurs when indoor temperature is inside deadband."""
    params = UrbanParameters(urban_category=3)
    params["TARGTEMP"] = 297.0
    params["GAPTEMP"] = 0.5
    params["TARGHUM"] = 0.005
    params["GAPHUM"] = 0.002

    # Start well inside temperature deadband with high indoor humidity (0.015 > 0.007)
    b = Building(nlev=2, params=params, initial_temp=296.6, initial_humidity=0.015)
    q_before = b.q_indoor.copy()

    b.step(
        dt=10.0,
        hour=12.0,
        t_outdoor=np.full(2, 296.6),
        q_outdoor=np.full(2, 0.015),
        rho_outdoor=np.full(2, 1.2),
        p_outdoor=np.full(2, 101300.0),
        rswal_ext=np.zeros((4, 2)),
        rlwal_ext=np.full((4, 2), 400.0),
        rsrof_ext=0.0,
        rlrof_ext=400.0,
        hc_wall_out=np.full((4, 2), 10.0),
        hc_win_out=np.full((4, 2), 10.0),
        hc_roof_out=10.0,
    )

    # Temperature remained inside deadband -> AC off, zero electricity, and q_indoor only rises slightly from occupants
    assert np.all(b.sensible_ac == 0.0)
    assert np.all(b.latent_ac == 0.0)
    assert np.all(b.electricity_ac == 0.0)
    assert np.all(b.q_indoor >= q_before)


def test_hvac_overnight_schedule():
    """Verify wrap-around overnight HVAC schedule (TIME_ON > TIME_OFF) activates properly."""
    params = UrbanParameters(urban_category=1)
    params["TIME_ON"] = 18.0
    params["TIME_OFF"] = 6.0
    b = Building(nlev=2, params=params, initial_temp=305.0)

    assert b._is_hvac_active(22.0) is True
    assert b._is_hvac_active(2.5) is True
    assert b._is_hvac_active(12.0) is False


def test_window_stability_high_wind_large_dt():
    """Verify semi-implicit 6 mm window solver stays stable under extreme wind and large dt."""
    params = UrbanParameters(urban_category=3)
    b = Building(nlev=2, params=params, initial_temp=295.0)

    for _ in range(20):
        b.step(
            dt=600.0,
            hour=14.0,
            t_outdoor=np.full(2, 315.0),
            q_outdoor=np.full(2, 0.010),
            rho_outdoor=np.full(2, 1.15),
            p_outdoor=np.full(2, 101300.0),
            rswal_ext=np.full((4, 2), 300.0),
            rlwal_ext=np.full((4, 2), 450.0),
            rsrof_ext=800.0,
            rlrof_ext=400.0,
            hc_wall_out=np.full((4, 2), 75.0),  # ~25 m/s gale
            hc_win_out=np.full((4, 2), 70.0),
            hc_roof_out=75.0,
        )

    assert np.all(np.isfinite(b.windows_temp))
    assert np.all((b.windows_temp > 280.0) & (b.windows_temp < 340.0))
