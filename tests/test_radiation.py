import numpy as np
import pytest
from bep_bem_offline.canyon import Canyon
from bep_bem_offline.parameters import UrbanParameters
from bep_bem_offline.radiation_helper import (
    compute_window_albedo,
    solve_interior_shortwave,
    solve_interior_longwave,
)


def test_canyon_view_factor_reciprocity_and_closure():
    """Verify 2D canyon view factors satisfy exact reciprocity and unit sum closure."""
    for cat in (1, 2, 3):
        canyon = Canyon(UrbanParameters(cat))

        # Ground closure: sky + 2 walls == 1
        ground_sum = canyon.fsg + 2.0 * np.sum(canyon.fwg)
        assert np.isclose(ground_sum, 1.0, atol=1e-3), f"Cat {cat} ground VF sum = {ground_sum}"

        for iz in range(canyon.nz_u):
            # Reciprocity: A_wall * fgw == A_ground * fwg (same for sky-to-wall / wall-to-sky)
            assert np.isclose(canyon.fgw[iz] * canyon.dz_u, canyon.fwg[iz] * canyon.ws, rtol=1e-6)
            assert np.isclose(canyon.fsw[iz] * canyon.dz_u, canyon.fws[iz] * canyon.ws, rtol=1e-6)

            # Wall closure: ground + sky + opposite wall == 1
            wall_sum = canyon.fgw[iz] + canyon.fsw[iz] + np.sum(canyon.fww[:, iz])
            assert np.isclose(wall_sum, 1.0, atol=1e-3), f"Cat {cat} wall {iz} VF sum = {wall_sum}"


def test_canyon_shadowing_energy_conservation_and_noon():
    """Verify direct shortwave conservation across zenith angles, noon continuity, and horizon cutoff."""
    canyon = Canyon(UrbanParameters(3))
    sw_dir = 800.0
    canyon_dir = 0.0

    # Test oblique angles: total energy hitting road + both walls (weighted by pb) == W * sw_dir
    for zen_deg, azi_deg in [(15.0, -30.0), (30.0, -45.0), (45.0, -45.0), (60.0, 60.0), (75.0, 20.0)]:
        rw, re, rg = canyon.calculate_shadowing(
            np.radians(zen_deg), np.radians(azi_deg), canyon_dir, sw_dir
        )
        e_in = canyon.ws * sw_dir
        e_recv = rg * canyon.ws + np.sum((rw + re) * canyon.pb[1:canyon.nz_u + 1] * canyon.dz_u)
        assert np.isclose(e_recv, e_in, rtol=1e-6), f"zen={zen_deg}: {e_recv} != {e_in}"

    # Overhead sun (solar noon, zenith == 0): full beam on road, zero on vertical walls
    rw_noon, re_noon, rg_noon = canyon.calculate_shadowing(0.0, 0.0, canyon_dir, sw_dir)
    assert np.isclose(rg_noon, sw_dir, rtol=1e-10)
    assert np.allclose(rw_noon, 0.0)
    assert np.allclose(re_noon, 0.0)

    # Horizon (zenith == pi/2): zero direct shortwave
    rw_hor, re_hor, rg_hor = canyon.calculate_shadowing(0.5 * np.pi, 0.5 * np.pi, canyon_dir, sw_dir)
    assert rg_hor == 0.0
    assert np.allclose(rw_hor, 0.0)
    assert np.allclose(re_hor, 0.0)


def test_canyon_diffuse_shortwave_and_window_longwave():
    """Verify diffuse shortwave illuminates shaded facets and canyon LW accounts for windows."""
    canyon = Canyon(UrbanParameters(3))
    N = canyon.nz_u
    t_road = 300.0
    tw_w = np.full(N, 300.0)
    tw_e = np.full(N, 300.0)

    # With zero direct beam and 100 W/m2 diffuse, both walls and road receive positive SW
    rsw_w, rsw_e, rsg, rlw_w_nowin, _, rlg_nowin = canyon.solve_radiation_reflections(
        swdown=100.0, glw=350.0,
        rsw_west_init=np.zeros(N), rsw_east_init=np.zeros(N), rs_road_init=0.0,
        t_road_surf=t_road, twall_west_surf=tw_w, twall_east_surf=tw_e,
        swddif=100.0,
    )
    assert np.all(rsw_w > 0.0)
    assert np.all(rsw_e > 0.0)
    assert rsg > 0.0

    # Hotter windows (320 K) increase incident LW on opposite walls and road when pwin > 0
    twin_hot = np.full(N, 320.0)
    _, _, _, rlw_w_win, _, rlg_win = canyon.solve_radiation_reflections(
        swdown=100.0, glw=350.0,
        rsw_west_init=np.zeros(N), rsw_east_init=np.zeros(N), rs_road_init=0.0,
        t_road_surf=t_road, twall_west_surf=tw_w, twall_east_surf=tw_e,
        swddif=100.0, twin_west_surf=twin_hot, twin_east_surf=twin_hot,
        pwin=0.2, emwin=0.9, albwin=0.1426,
    )
    assert np.all(rlw_w_win > rlw_w_nowin)
    assert rlg_win > rlg_nowin


@pytest.mark.parametrize("bw,bl,zw", [(20.0, 20.0, 5.0), (13.0, 25.0, 5.0), (17.0, 17.0, 3.5)])
def test_interior_shortwave_energy_conservation(bw, bl, zw):
    """Verify interior shortwave reflections conserve total window-transmitted solar power."""
    surwal6 = np.array([bw * zw, bw * zw, bl * zw, bl * zw, bw * bl, bw * bl])
    rswal_ext = np.array([180.0, 40.0, 120.0, 10.0])
    albwin = compute_window_albedo()
    albins = 0.3
    pwin = 0.2

    rsint = solve_interior_shortwave(albwin, albins, pwin, rswal_ext, surwal6, bw, bl, zw)

    e_in = sum(surwal6[i] * pwin * (1.0 - albwin) * rswal_ext[i] for i in range(4))
    albm = pwin * albwin + (1.0 - pwin) * albins
    e_abs = (
        sum(surwal6[i] * (1.0 - albm) * rsint[i] for i in range(4))
        + sum(surwal6[i] * (1.0 - albins) * rsint[i] for i in range(4, 6))
    )
    assert np.isclose(e_abs, e_in, rtol=1e-10), f"E_abs={e_abs} != E_in={e_in}"

    # Also verify backward compatibility when caller passes 4-element surwal
    rsint_from4 = solve_interior_shortwave(albwin, albins, pwin, rswal_ext, surwal6[:4], bw, bl, zw)
    assert np.allclose(rsint_from4, rsint, rtol=1e-12)


def test_interior_longwave_isothermal_consistency():
    """Verify isothermal room enclosure produces incident LW equal to sigma * T^4 on all 6 faces."""
    sigma = 5.67e-08
    T0 = 298.5
    rlint = solve_interior_longwave(
        emwal=0.9, emwin=0.9, sigma=sigma,
        twal_int=np.full(6, T0), twin=np.full(4, T0),
        pwin=0.25, bw=15.0, bl=22.0, zw=5.0,
    )
    assert np.allclose(rlint, sigma * (T0 ** 4), rtol=1e-10)


def test_window_albedo_karlsson_roos():
    """Verify Karlsson-Roos window albedo matches WRF albwindow() (~0.1426)."""
    albwin = compute_window_albedo(p_num=2, q_num=4)
    assert np.isclose(albwin, 0.1425958, atol=1e-4)
