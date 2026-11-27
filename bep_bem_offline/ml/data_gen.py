"""
Multi-regime synthetic trajectory generator and external forcing adapters for
BEP-BEM ML emulation.

Generates physically consistent multi-day episodes spanning:
  - All 10 WUDAPT Local Climate Zones (LCZ 1-10)
  - Latin Hypercube continuous morphology (h_mean, h_std, lp, lb, frc_urb)
    and thermal / radiative / HVAC perturbations
  - Diverse synoptic weather regimes (temperate, summer heatwave, winter cold snap,
    humid monsoon, dry arid, windy frontal, rainy storm)
  - Multi-day spin-up discarded before recording to eliminate initial transients
  - Strict episode- and morphology-grouped train / val / test splits (zero leakage)
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import qmc

from ..parameters import UrbanParameters
from ..model import BepBem1DModel, interpol_meso_to_urban
from ..pbl_column import PBLColumn1D, default_mesoscale_grid
from .schema import (
    NZ_CANOPY,
    DZ_U,
    DT_URB_DEFAULT,
    D_STATIC,
    D_DYN,
    D_OUT,
    D_STATE,
    extract_static_features,
    pack_dynamic_features,
    pack_targets,
)

REGIME_SPECS = {
    "temperate": {
        "lat_range": (32.0, 50.0),
        "doy_range": (90, 280),
        "t_mean_range": (286.0, 297.0),
        "t_amp_range": (4.0, 8.0),
        "rh_range": (0.35, 0.75),
        "wind_range": (1.5, 7.5),
        "cloud_mean_range": (0.15, 0.65),
        "rain_prob": 0.03,
        "rain_rate_mm_hr": (1.0, 6.0),
    },
    "summer_heatwave": {
        "lat_range": (20.0, 44.0),
        "doy_range": (150, 235),
        "t_mean_range": (303.0, 312.0),
        "t_amp_range": (5.5, 10.0),
        "rh_range": (0.20, 0.65),
        "wind_range": (0.8, 5.0),
        "cloud_mean_range": (0.02, 0.25),
        "rain_prob": 0.005,
        "rain_rate_mm_hr": (0.5, 3.0),
    },
    "winter_cold_snap": {
        "lat_range": (38.0, 56.0),
        "doy_range": (1, 60),
        "t_mean_range": (268.0, 279.0),
        "t_amp_range": (2.5, 6.5),
        "rh_range": (0.40, 0.85),
        "wind_range": (2.0, 11.0),
        "cloud_mean_range": (0.25, 0.85),
        "rain_prob": 0.03,
        "rain_rate_mm_hr": (0.5, 4.0),
    },
    "humid_monsoon": {
        "lat_range": (14.0, 32.0),
        "doy_range": (160, 260),
        "t_mean_range": (298.0, 304.0),
        "t_amp_range": (2.5, 5.5),
        "rh_range": (0.70, 0.94),
        "wind_range": (1.5, 9.0),
        "cloud_mean_range": (0.45, 0.90),
        "rain_prob": 0.14,
        "rain_rate_mm_hr": (2.0, 18.0),
    },
    "dry_arid": {
        "lat_range": (18.0, 36.0),
        "doy_range": (100, 270),
        "t_mean_range": (296.0, 309.0),
        "t_amp_range": (7.5, 13.0),
        "rh_range": (0.10, 0.30),
        "wind_range": (1.5, 8.5),
        "cloud_mean_range": (0.0, 0.15),
        "rain_prob": 0.0,
        "rain_rate_mm_hr": (0.0, 0.0),
    },
    "windy_frontal": {
        "lat_range": (35.0, 54.0),
        "doy_range": (60, 320),
        "t_mean_range": (278.0, 294.0),
        "t_amp_range": (3.0, 7.0),
        "rh_range": (0.45, 0.85),
        "wind_range": (5.0, 14.5),
        "cloud_mean_range": (0.35, 0.85),
        "rain_prob": 0.08,
        "rain_rate_mm_hr": (1.5, 10.0),
    },
    "rainy_storm": {
        "lat_range": (22.0, 48.0),
        "doy_range": (100, 290),
        "t_mean_range": (285.0, 301.0),
        "t_amp_range": (2.0, 5.0),
        "rh_range": (0.75, 0.95),
        "wind_range": (3.0, 12.0),
        "cloud_mean_range": (0.60, 0.95),
        "rain_prob": 0.22,
        "rain_rate_mm_hr": (3.0, 22.0),
    },
}


def compute_solar_geometry(lat_deg, day_of_year, hour_local):
    """
    Computes solar zenith [rad], solar azimuth [rad], and clear-sky horizontal
    irradiance [W/m^2] for a given latitude, day of year, and local solar hour.
    """
    lat = np.deg2rad(lat_deg)
    decl = np.deg2rad(23.44 * np.sin(2.0 * np.pi * (284.0 + day_of_year) / 365.0))
    ha = np.deg2rad(15.0 * (hour_local - 12.0))

    cos_z = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    cos_z = float(np.clip(cos_z, -1.0, 1.0))
    zenith = float(np.arccos(cos_z))

    # Solar azimuth (clockwise from North, 0..2pi)
    sin_z = max(float(np.sin(zenith)), 1.0e-6)
    cos_az = (np.sin(decl) - np.sin(lat) * cos_z) / (np.cos(lat) * sin_z + 1.0e-9)
    cos_az = float(np.clip(cos_az, -1.0, 1.0))
    az = float(np.arccos(cos_az))
    if ha > 0.0:
        az = 2.0 * np.pi - az

    if cos_z > 0.02:
        i0 = 1361.0 * (1.0 + 0.033 * np.cos(2.0 * np.pi * day_of_year / 365.0))
        air_mass = 1.0 / (cos_z + 0.15 * ((93.885 - np.rad2deg(zenith)) ** -1.253))
        sw_clear = float(max(0.0, i0 * cos_z * (0.74 ** (air_mass ** 0.678))))
    else:
        sw_clear = 0.0

    return zenith, az, sw_clear


def saturation_specific_humidity(temp_k, p_pa):
    """Magnus-Tetens saturation specific humidity [kg/kg]."""
    tc = temp_k - 273.15
    es_hpa = 6.112 * np.exp(17.67 * tc / (tc + 243.5))
    p_hpa = 0.01 * p_pa
    return float(0.62197 * es_hpa / max(p_hpa - 0.378 * es_hpa, 1.0))


def generate_synoptic_forcing(n_steps, dt=DT_URB_DEFAULT, regime="temperate", rng=None):
    """
    Generates a physically self-consistent multi-day meteorological forcing series
    on the canonical 15-level 5 m urban canopy grid (0-75 m).

    Returns a dictionary of time-series arrays (leading axis = n_steps) suitable for
    driving either offline BepBem1DModel or coupled PBLColumn1D simulations.
    """
    if rng is None:
        rng = np.random.default_rng()
    spec = REGIME_SPECS[regime]

    lat_deg = float(rng.uniform(*spec["lat_range"]))
    if rng.random() < 0.25:
        lat_deg = -lat_deg  # Include Southern Hemisphere solar geometry
    doy_start = int(rng.integers(spec["doy_range"][0], spec["doy_range"][1] + 1))

    t_mean = float(rng.uniform(*spec["t_mean_range"]))
    t_amp = float(rng.uniform(*spec["t_amp_range"]))
    rh_base = float(rng.uniform(*spec["rh_range"]))
    wind_base = float(rng.uniform(*spec["wind_range"]))
    wind_dir_0 = float(rng.uniform(0.0, 2.0 * np.pi))
    cloud_mean = float(rng.uniform(*spec["cloud_mean_range"]))
    p_sfc_base = float(rng.uniform(98500.0, 102800.0))

    # Multi-day synoptic drift (slow planetary wave / frontal passage)
    t_hr = np.arange(n_steps, dtype=np.float64) * (dt / 3600.0)
    syn_period = float(rng.uniform(60.0, 168.0))
    syn_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    syn_t_amp = float(rng.uniform(1.0, 4.5))
    syn_t_drift = syn_t_amp * np.sin(2.0 * np.pi * t_hr / syn_period + syn_phase)

    # AR(1) cloudiness & wind fluctuations
    tau_cloud = 4.0 * 3600.0
    phi_c = np.exp(-dt / tau_cloud)
    cloud = np.zeros(n_steps, dtype=np.float64)
    c_val = cloud_mean
    for i in range(n_steps):
        c_val = cloud_mean + phi_c * (c_val - cloud_mean) + np.sqrt(1.0 - phi_c ** 2) * 0.25 * rng.normal()
        cloud[i] = float(np.clip(c_val, 0.0, 1.0))

    # Synoptic wind speed and rotating direction
    wind_speed_ref = np.zeros(n_steps, dtype=np.float64)
    wind_dir = np.zeros(n_steps, dtype=np.float64)
    w_val = wind_base
    dir_val = wind_dir_0
    phi_w = np.exp(-dt / (6.0 * 3600.0))
    for i in range(n_steps):
        diurnal_w = 1.0 + 0.25 * np.sin(2.0 * np.pi * ((t_hr[i] % 24.0) - 9.0) / 24.0)
        w_target = max(0.4, wind_base * diurnal_w)
        w_val = w_target + phi_w * (w_val - w_target) + np.sqrt(1.0 - phi_w ** 2) * 0.8 * rng.normal()
        wind_speed_ref[i] = float(np.clip(w_val, 0.4, 16.0))
        dir_val += float(rng.normal(0.0, 0.06))
        wind_dir[i] = dir_val

    # Intermittent rain events (Markov wet/dry spell when cloud is elevated)
    rainbl = np.zeros(n_steps, dtype=np.float64)
    raining = False
    rain_p = spec["rain_prob"]
    if rain_p > 0.0:
        for i in range(n_steps):
            if raining:
                if rng.random() < (dt / (2.5 * 3600.0)):
                    raining = False
            else:
                if cloud[i] > 0.55 and rng.random() < (rain_p * dt / 3600.0):
                    raining = True
            if raining:
                rate_mm_hr = float(rng.uniform(*spec["rain_rate_mm_hr"]))
                rainbl[i] = rate_mm_hr * (dt / 3600.0)

    z_mid = (np.arange(NZ_CANOPY, dtype=np.float64) + 0.5) * DZ_U
    # Power-law wind shear profile relative to 10 m reference
    wind_shear = np.clip((z_mid / 10.0) ** 0.22, 0.65, 1.75)

    u_arr = np.zeros((n_steps, NZ_CANOPY), dtype=np.float64)
    v_arr = np.zeros((n_steps, NZ_CANOPY), dtype=np.float64)
    pt_arr = np.zeros((n_steps, NZ_CANOPY), dtype=np.float64)
    t_arr = np.zeros((n_steps, NZ_CANOPY), dtype=np.float64)
    q_arr = np.zeros((n_steps, NZ_CANOPY), dtype=np.float64)
    rho_arr = np.zeros((n_steps, NZ_CANOPY), dtype=np.float64)
    p_arr = np.zeros((n_steps, NZ_CANOPY), dtype=np.float64)

    swdown = np.zeros(n_steps, dtype=np.float64)
    swddir = np.zeros(n_steps, dtype=np.float64)
    swddif = np.zeros(n_steps, dtype=np.float64)
    glw = np.zeros(n_steps, dtype=np.float64)
    zenith = np.zeros(n_steps, dtype=np.float64)
    azimuth = np.zeros(n_steps, dtype=np.float64)
    hour_arr = np.zeros(n_steps, dtype=np.float64)

    sigma = 5.67e-08
    rcp_u = 287.0 / 1004.0

    for i in range(n_steps):
        hr = float(t_hr[i] % 24.0)
        doy = doy_start + int(t_hr[i] // 24.0)
        hour_arr[i] = hr

        zen, azi, sw_clr = compute_solar_geometry(lat_deg, doy, hr)
        zenith[i] = zen
        azimuth[i] = azi

        c = cloud[i]
        # Cloud attenuation & direct/diffuse split
        sw_tot = sw_clr * (1.0 - 0.72 * (c ** 2.2))
        frac_dif = float(np.clip(0.16 + 0.84 * (c ** 1.4), 0.14, 1.0))
        swdown[i] = sw_tot
        swddif[i] = sw_tot * frac_dif
        swddir[i] = sw_tot * (1.0 - frac_dif)

        # Surface air temperature (cloud damps diurnal amplitude)
        diurnal_t = -np.cos(2.0 * np.pi * (hr - 2.5) / 24.0)
        t_sfc = t_mean + syn_t_drift[i] + t_amp * (1.0 - 0.45 * c) * diurnal_t

        # Realistic diurnal near-surface stability profile (unstable afternoon, inversion at night)
        # d(theta)/dz in [-0.015, +0.025] K/m
        dth_dz = 0.008 - 0.018 * max(0.0, np.cos(zen)) + 0.012 * (1.0 - c) * max(0.0, -np.cos(zen))
        p_sfc_i = p_sfc_base + 300.0 * np.sin(2.0 * np.pi * t_hr[i] / (syn_period + 12.0))
        p_prof = p_sfc_i * np.exp(-z_mid / 8400.0)
        exner = (p_prof / 1.0e5) ** rcp_u

        pt_sfc = t_sfc / exner[0]
        pt_prof = pt_sfc + dth_dz * (z_mid - z_mid[0])
        t_prof = pt_prof * exner

        # Specific humidity from RH (slight decrease with height)
        rh_i = float(np.clip(rh_base + 0.15 * c + (0.12 if rainbl[i] > 0.0 else 0.0) - 0.10 * diurnal_t, 0.08, 0.98))
        q_sat_0 = saturation_specific_humidity(t_prof[0], p_prof[0])
        q_0 = rh_i * q_sat_0
        q_prof = np.maximum(5.0e-4, q_0 * np.exp(-z_mid / 2500.0))

        # Brutsaert clear-sky emissivity + cloud enhancement for GLW
        e_hpa = (q_0 * (0.01 * p_prof[0])) / (0.62197 + 0.378 * q_0)
        eps_clr = float(np.clip(1.24 * ((max(e_hpa, 0.5) / t_prof[0]) ** (1.0 / 7.0)), 0.62, 0.92))
        eps_sky = min(0.99, eps_clr * (1.0 + 0.22 * (c ** 2)))
        glw[i] = eps_sky * sigma * (t_prof[0] ** 4)

        rho_prof = p_prof / (287.0 * (1.0 + 0.61 * q_prof) * t_prof)

        # Wind vector with slight directional veering with height
        veer = np.deg2rad(0.15 * z_mid)
        spd_prof = wind_speed_ref[i] * wind_shear
        u_arr[i] = spd_prof * np.cos(wind_dir[i] + veer)
        v_arr[i] = spd_prof * np.sin(wind_dir[i] + veer)
        pt_arr[i] = pt_prof
        t_arr[i] = t_prof
        q_arr[i] = q_prof
        rho_arr[i] = rho_prof
        p_arr[i] = p_prof

    return {
        "u": u_arr,
        "v": v_arr,
        "pt": pt_arr,
        "t": t_arr,
        "q": q_arr,
        "rho": rho_arr,
        "p": p_arr,
        "swdown": swdown,
        "swddir": swddir,
        "swddif": swddif,
        "glw": glw,
        "zenith": zenith,
        "azimuth": azimuth,
        "hour": hour_arr,
        "rainbl": rainbl,
        "theta_syn": pt_arr[:, -1],
        "q_syn": q_arr[:, -1],
        "u_g": u_arr[:, -1],
        "v_g": v_arr[:, -1],
        "regime": regime,
        "lat_deg": lat_deg,
        "doy_start": doy_start,
    }


def sample_urban_configs(n_episodes, seed=42):
    """
    Constructs a diverse list of (config_dict, meta_dict) covering:
      1. Pure official WUDAPT LCZ 1-10 configurations
      2. Latin Hypercube continuous morphology + thermal + HVAC perturbations
         via UrbanParameters.from_continuous_morphology().

    Returns list of dicts containing serializable kwargs to construct UrbanParameters
    inside worker processes.
    """
    rng = np.random.default_rng(seed)
    configs = []

    # First guarantee every WUDAPT LCZ 1..10 appears cleanly at least once
    n_pure = min(n_episodes, 10)
    for lcz_id in range(1, n_pure + 1):
        configs.append({
            "mode": "lcz",
            "lcz_id": lcz_id,
            "is_continuous": False,
            "morph_group": f"lcz_{lcz_id}",
        })

    n_lhs = n_episodes - n_pure
    if n_lhs > 0:
        # 14-dimensional Latin Hypercube for continuous morphology & thermal/HVAC space
        sampler = qmc.LatinHypercube(d=14, seed=int(rng.integers(1, 10**7)))
        u_lhs = sampler.random(n=n_lhs)

        for idx in range(n_lhs):
            row = u_lhs[idx]
            base_lcz = int((idx % 10) + 1)

            # Morphology parameters
            h_mean = float(5.0 + row[0] * 50.0)         # [5, 55] m
            h_std = float(1.0 + row[1] * min(12.0, 0.35 * h_mean))
            lp = float(0.08 + row[2] * 0.50)            # [0.08, 0.58]
            frc_urb = float(np.clip(lp + 0.08 + row[3] * (0.98 - lp - 0.08), lp + 0.06, 0.98))
            lb = float(lp + 0.15 + row[4] * 1.45)       # lb > lp

            # Radiative & thermal properties
            albr = float(0.10 + row[5] * 0.55)          # standard to cool roof [0.10, 0.65]
            albb = float(0.12 + row[6] * 0.38)          # [0.12, 0.50]
            albg = float(0.05 + row[7] * 0.25)          # [0.05, 0.30]
            therm_scale = float(0.65 + row[8] * 0.85)   # conductivity/heat-capacity perturbation

            # BEM / HVAC properties
            pwin = float(0.08 + row[9] * 0.37)          # [0.08, 0.45]
            cop = float(2.5 + row[10] * 3.0)            # [2.5, 5.5]
            targtemp = float(292.0 + row[11] * 7.0)     # [292, 299] K
            sw_cond = 0 if row[12] < 0.15 else 1        # 15% no-AC scenarios
            bldac_frc = float(0.25 + row[13] * 0.75) if sw_cond == 1 else 0.0
            hsequip_sf = float(rng.uniform(10.0, 42.0))
            tglend = float(rng.uniform(285.0, 299.0))

            overrides = {
                "ALBR": albr,
                "ALBB": albb,
                "ALBG": albg,
                "AKSR": 1.54 * therm_scale,
                "AKSB": 1.51 * therm_scale,
                "AKSG": 0.82 * therm_scale,
                "CAPR": 1.32e6 * (0.8 + 0.4 * row[8]),
                "CAPB": 1.54e6 * (0.8 + 0.4 * row[8]),
                "CAPG": 1.74e6 * (0.8 + 0.4 * row[8]),
                "PWIN": pwin,
                "COP": cop,
                "TARGTEMP": targtemp,
                "SW_COND": sw_cond,
                "BLDAC_FRC": bldac_frc,
                "HSEQUIP_SCALE_FACTOR": hsequip_sf,
                "TGLEND": tglend,
            }

            configs.append({
                "mode": "continuous",
                "lcz_id": base_lcz,
                "is_continuous": True,
                "h_mean": h_mean,
                "h_std": h_std,
                "lp": lp,
                "lb": lb,
                "frc_urb": frc_urb,
                "overrides": overrides,
                "morph_group": f"cont_{idx}",
            })

    return configs


def build_params_from_config(cfg):
    """Instantiates UrbanParameters from a serializable episode config dict."""
    if cfg["mode"] == "lcz":
        return UrbanParameters(urban_category=cfg["lcz_id"], use_lcz=True)
    return UrbanParameters.from_continuous_morphology(
        base_lcz=cfg["lcz_id"],
        h_mean=cfg["h_mean"],
        h_std=cfg["h_std"],
        lp=cfg["lp"],
        lb=cfg["lb"],
        frc_urb=cfg["frc_urb"],
        max_height=70.0,
        dz_u=DZ_U,
        overrides=cfg["overrides"],
    )


def _simulate_single_episode(task):
    """Worker function for parallel offline or 1D-PBL-coupled episode simulation."""
    ep_idx, cfg, regime, split, n_steps, spinup_steps, dt, seed, coupled = task
    rng = np.random.default_rng(seed)

    params = build_params_from_config(cfg)
    total_steps = spinup_steps + n_steps
    forcing = generate_synoptic_forcing(total_steps, dt=dt, regime=regime, rng=rng)

    # Initialize solid/indoor temp close to starting air temp so spin-up converges quickly
    t_init = float(np.clip(forcing["t"][0, 0], 270.0, 312.0))
    q_init = float(np.clip(forcing["q"][0, 0], 0.001, 0.020))
    model = BepBem1DModel(initial_temp=t_init, initial_humidity=q_init, params=params)

    col = None
    if coupled:
        col = PBLColumn1D(
            model,
            z_meso=default_mesoscale_grid(),
            initial_theta=float(forcing["pt"][0, 0]),
            initial_q=q_init,
            initial_u=float(forcing["u"][0, -1]),
            initial_v=float(forcing["v"][0, -1]),
            p_sfc=float(forcing["p"][0, 0]),
        )

    x_static = extract_static_features(model.params, model.canyon)
    x_dyn = np.zeros((n_steps, D_DYN), dtype=np.float32)
    y_out = np.zeros((n_steps, D_OUT), dtype=np.float32)
    states = np.zeros((n_steps + 1, D_STATE), dtype=np.float32)

    hsequip_prof = params["HSEQUIP"]

    for t in range(total_steps):
        hr = float(forcing["hour"][t])
        if t == spinup_steps:
            states[0] = model.get_reduced_state().astype(np.float32)

        if coupled:
            # Extract coupled atmospheric profiles entering BEP-BEM BEFORE col.step() updates PBL
            rho_col = col.rho
            u_u = interpol_meso_to_urban(col.z_meso, col.u, col.z_urb)
            v_u = interpol_meso_to_urban(col.z_meso, col.v, col.z_urb)
            pt_u = interpol_meso_to_urban(col.z_meso, col.theta, col.z_urb)
            q_u = interpol_meso_to_urban(col.z_meso, col.q, col.z_urb)
            rho_u = interpol_meso_to_urban(col.z_meso, rho_col, col.z_urb)
            p_u = interpol_meso_to_urban(col.z_meso, col.p, col.z_urb)

            col.step(
                dt=dt,
                hour=hr,
                swdown=float(forcing["swdown"][t]),
                glw=float(forcing["glw"][t]),
                solar_zenith=float(forcing["zenith"][t]),
                solar_azimuth=float(forcing["azimuth"][t]),
                theta_syn=float(forcing["theta_syn"][t]),
                q_syn=float(forcing["q_syn"][t]),
                u_g=float(forcing["u_g"][t]),
                v_g=float(forcing["v_g"][t]),
                rainbl=float(forcing["rainbl"][t]),
                swddir=float(forcing["swddir"][t]),
                swddif=float(forcing["swddif"][t]),
            )
        else:
            u_u = forcing["u"][t]
            v_u = forcing["v"][t]
            pt_u = forcing["pt"][t]
            q_u = forcing["q"][t]
            rho_u = forcing["rho"][t]
            p_u = forcing["p"][t]

            model.step(
                dt=dt,
                hour=hr,
                u_air=u_u,
                v_air=v_u,
                t_air=pt_u,
                q_air=q_u,
                rho_air=rho_u,
                p_air=p_u,
                swdown=float(forcing["swdown"][t]),
                glw=float(forcing["glw"][t]),
                solar_zenith=float(forcing["zenith"][t]),
                solar_azimuth=float(forcing["azimuth"][t]),
                rainbl=float(forcing["rainbl"][t]),
                swddir=float(forcing["swddir"][t]),
                swddif=float(forcing["swddif"][t]),
                is_potential_temp=True,
            )

        if t >= spinup_steps:
            k = t - spinup_steps
            coefs = model.get_wrf_coefficients(
                pt_u, q_u, rho_u,
                u_air=u_u, v_air=v_u, p_air=p_u,
                apply_frc_urb=False, n_levels=NZ_CANOPY,
            )
            diag = model.get_surface_diagnostics()

            hseq_mult = float(hsequip_prof[int(hr) % 24])
            x_dyn[k] = pack_dynamic_features(
                u_u=u_u,
                v_u=v_u,
                pt_u=pt_u,
                q_u=q_u,
                rho_u=rho_u,
                p_sfc=float(p_u[0]),
                swddir=float(forcing["swddir"][t]),
                swddif=float(forcing["swddif"][t]),
                glw=float(forcing["glw"][t]),
                solar_zenith=float(forcing["zenith"][t]),
                solar_azimuth=float(forcing["azimuth"][t]),
                hour=hr,
                hsequip_mult=hseq_mult,
                rainbl=float(forcing["rainbl"][t]),
            ).astype(np.float32)
            y_out[k] = pack_targets(coefs, diag).astype(np.float32)
            states[k + 1] = model.get_reduced_state().astype(np.float32)

    meta = {
        "episode_id": ep_idx,
        "split": split,
        "regime": regime,
        "coupled_pbl": bool(coupled),
        "lcz_id": int(cfg["lcz_id"]),
        "is_continuous": bool(cfg["is_continuous"]),
        "morph_group": cfg["morph_group"],
        "lat_deg": float(forcing["lat_deg"]),
        "doy_start": int(forcing["doy_start"]),
    }
    return ep_idx, x_static.astype(np.float32), x_dyn, y_out, states, meta


def generate_dataset(
    n_episodes=60,
    n_days=7,
    spinup_days=2,
    dt=DT_URB_DEFAULT,
    seed=42,
    n_workers=None,
    save_path=None,
    coupled_fraction=0.0,
    stratify_extremes=True,
):
    """
    Generates a complete multi-regime, multi-LCZ + continuous-morphology dataset
    with strict episode- and morphology-grouped train / val / test splits.

    Parameters:
        coupled_fraction (float): Fraction of episodes (in [0, 1]) driven inside
            closed-loop PBLColumn1D simulations to capture real urban-PBL feedback
            (eliminating offline-to-online distribution shift).
        stratify_extremes (bool): If True, oversamples high-stress regimes
            (summer_heatwave, winter_cold_snap, windy_frontal, rainy_storm) cleanly
            across train, val, and test while keeping pure LCZ 1-10 anchors in train.
    """
    rng = np.random.default_rng(seed)
    n_steps = int(round(n_days * 86400.0 / dt))
    spinup_steps = int(round(spinup_days * 86400.0 / dt))

    configs = sample_urban_configs(n_episodes, seed=seed)

    # Assign strict splits (70% train, 15% val, 15% test; minimum 2 val & 2 test)
    n_test = max(2, int(round(0.15 * n_episodes)))
    n_val = max(2, int(round(0.15 * n_episodes)))
    n_train = max(1, n_episodes - n_val - n_test)
    while n_train + n_val + n_test > n_episodes:
        n_test = max(1, n_test - 1)

    # Keep pure LCZ 1-10 anchor episodes distributed cleanly (majority in train when n_episodes >= 30)
    if n_episodes >= 30:
        n_pure = min(n_episodes, 10)
        cont_perm = rng.permutation(np.arange(n_pure, n_episodes))
        split_labels = ["train"] * n_episodes
        # Put all 10 pure LCZ anchors in train so every WUDAPT class is seen during training
        n_val_cont = min(n_val, len(cont_perm))
        n_test_cont = min(n_test, len(cont_perm) - n_val_cont)
        for idx in cont_perm[:n_val_cont]:
            split_labels[int(idx)] = "val"
        for idx in cont_perm[n_val_cont:n_val_cont + n_test_cont]:
            split_labels[int(idx)] = "test"
    else:
        perm = rng.permutation(n_episodes)
        split_labels = ["train"] * n_episodes
        for idx in perm[n_train:n_train + n_val]:
            split_labels[int(idx)] = "val"
        for idx in perm[n_train + n_val:]:
            split_labels[int(idx)] = "test"

    # Stratified regime schedules (oversampling extreme heatwave, cold, windy, and rain regimes)
    if stratify_extremes:
        train_regimes = [
            "temperate", "summer_heatwave", "winter_cold_snap", "windy_frontal",
            "rainy_storm", "dry_arid", "humid_monsoon",
            "summer_heatwave", "winter_cold_snap", "windy_frontal", "rainy_storm",
        ]
    else:
        train_regimes = list(REGIME_SPECS.keys())
    extreme_regimes = [
        "summer_heatwave", "winter_cold_snap", "windy_frontal",
        "rainy_storm", "dry_arid", "humid_monsoon",
    ]

    # Assign coupled PBL flags proportionally within each split
    coupled_frac = float(np.clip(coupled_fraction, 0.0, 1.0))
    coupled_flags = [False] * n_episodes
    if coupled_frac > 0.0:
        for sp_name in ("train", "val", "test"):
            sp_indices = [i for i, s in enumerate(split_labels) if s == sp_name]
            n_coup = int(round(coupled_frac * len(sp_indices)))
            if n_coup > 0:
                chosen = rng.choice(sp_indices, size=min(n_coup, len(sp_indices)), replace=False)
                for c_idx in chosen:
                    coupled_flags[int(c_idx)] = True

    tasks = []
    split_counters = {"train": 0, "val": 0, "test": 0}
    for ep_idx in range(n_episodes):
        sp = split_labels[ep_idx]
        c_i = split_counters[sp]
        split_counters[sp] += 1
        if sp == "test":
            regime = extreme_regimes[c_i % len(extreme_regimes)]
        else:
            regime = train_regimes[c_i % len(train_regimes)]
        ep_seed = int(rng.integers(1, 10**9))
        tasks.append((
            ep_idx, configs[ep_idx], regime, sp, n_steps, spinup_steps,
            float(dt), ep_seed, coupled_flags[ep_idx],
        ))

    if n_workers is None:
        n_workers = min(max(1, (os.cpu_count() or 2) - 1), len(tasks))

    if n_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_simulate_single_episode, tasks))
    else:
        results = [_simulate_single_episode(t) for t in tasks]

    results.sort(key=lambda r: r[0])

    x_static = np.stack([r[1] for r in results], axis=0)
    x_dyn = np.stack([r[2] for r in results], axis=0)
    y_out = np.stack([r[3] for r in results], axis=0)
    states = np.stack([r[4] for r in results], axis=0)
    metadata = [r[5] for r in results]
    splits = np.array([m["split"] for m in metadata])

    dataset = {
        "x_static": x_static,
        "x_dyn": x_dyn,
        "y": y_out,
        "states": states,
        "splits": splits,
        "metadata": metadata,
        "dt": float(dt),
        "nz_canopy": NZ_CANOPY,
    }

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        np.savez_compressed(
            save_path,
            x_static=x_static,
            x_dyn=x_dyn,
            y=y_out,
            states=states,
            splits=splits,
            metadata_json=json.dumps(metadata),
            dt=np.array(dt, dtype=np.float64),
            nz_canopy=np.array(NZ_CANOPY, dtype=np.int32),
        )

    return dataset


def load_dataset(path):
    """Loads a dataset saved by generate_dataset()."""
    data = np.load(path, allow_pickle=False)
    return {
        "x_static": data["x_static"],
        "x_dyn": data["x_dyn"],
        "y": data["y"],
        "states": data["states"],
        "splits": data["splits"],
        "metadata": json.loads(str(data["metadata_json"])),
        "dt": float(data["dt"]),
        "nz_canopy": int(data["nz_canopy"]),
    }


def split_dataset(dataset):
    """Returns {'train': ..., 'val': ..., 'test': ...} slices of a loaded dataset."""
    out = {}
    splits = dataset["splits"]
    for name in ("train", "val", "test"):
        idx = np.where(splits == name)[0]
        out[name] = {
            "x_static": dataset["x_static"][idx],
            "x_dyn": dataset["x_dyn"][idx],
            "y": dataset["y"][idx],
            "states": dataset["states"][idx],
            "metadata": [dataset["metadata"][int(i)] for i in idx],
            "dt": dataset["dt"],
        }
    return out


def load_forcing_from_dataframe(df, dt=DT_URB_DEFAULT):
    """
    Adapter converting an external meteorological forcing DataFrame (e.g., ERA5
    reanalysis or logged 3D WRF column output) into the forcing dictionary accepted
    by BEPBEM1D and generate_dataset().

    Required columns:
        hour, u10 (or u_0..u_14), v10 (or v_0..v_14), t2m (or pt_0..pt_14),
        q2m (or q_0..q_14), psfc, swdown, glw, zenith, azimuth.
    Optional columns:
        swddir, swddif, rainbl.
    """
    n_steps = len(df)
    z_mid = (np.arange(NZ_CANOPY, dtype=np.float64) + 0.5) * DZ_U
    shear = np.clip((z_mid / 10.0) ** 0.20, 0.7, 1.6)

    def _get_profile(prefix, scalar_col, scale=None):
        cols = [f"{prefix}_{k}" for k in range(NZ_CANOPY)]
        if all(c in df.columns for c in cols):
            return df[cols].to_numpy(dtype=np.float64)
        base = df[scalar_col].to_numpy(dtype=np.float64)[:, None]
        if scale is None:
            return np.repeat(base, NZ_CANOPY, axis=1)
        return base * scale[None, :]

    u = _get_profile("u", "u10", scale=shear)
    v = _get_profile("v", "v10", scale=shear)
    p_sfc = df["psfc"].to_numpy(dtype=np.float64)
    p = p_sfc[:, None] * np.exp(-z_mid[None, :] / 8400.0)
    exner = (p / 1.0e5) ** (287.0 / 1004.0)

    if all(f"pt_{k}" in df.columns for k in range(NZ_CANOPY)):
        pt = df[[f"pt_{k}" for k in range(NZ_CANOPY)]].to_numpy(dtype=np.float64)
        t = pt * exner
    else:
        t = _get_profile("t", "t2m")
        pt = t / exner

    q = _get_profile("q", "q2m")
    rho = p / (287.0 * (1.0 + 0.61 * q) * t)
    swdown = df["swdown"].to_numpy(dtype=np.float64)
    swddif = df["swddif"].to_numpy(dtype=np.float64) if "swddif" in df.columns else 0.2 * swdown
    swddir = df["swddir"].to_numpy(dtype=np.float64) if "swddir" in df.columns else np.maximum(0.0, swdown - swddif)
    rainbl = df["rainbl"].to_numpy(dtype=np.float64) if "rainbl" in df.columns else np.zeros(n_steps)

    return {
        "u": u, "v": v, "pt": pt, "t": t, "q": q, "rho": rho, "p": p,
        "swdown": swdown, "swddir": swddir, "swddif": swddif,
        "glw": df["glw"].to_numpy(dtype=np.float64),
        "zenith": df["zenith"].to_numpy(dtype=np.float64),
        "azimuth": df["azimuth"].to_numpy(dtype=np.float64),
        "hour": df["hour"].to_numpy(dtype=np.float64),
        "rainbl": rainbl,
        "theta_syn": pt[:, -1], "q_syn": q[:, -1],
        "u_g": u[:, -1], "v_g": v[:, -1],
        "dt": float(dt),
    }
