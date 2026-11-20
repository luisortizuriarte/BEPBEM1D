import numpy as np
from .parameters import UrbanParameters
from .canyon import Canyon
from .building import Building


def flux_flat(dz, z0, ua, va, pt, pt0, ptg, qv, rho, pr):
    """
    Computes momentum, sensible heat, latent heat, and buoyancy TKE fluxes
    over horizontal urban surfaces (roads and roofs) using the Louis (1979)
    stability formulation.

    Matches subroutine 'flux_flat' in WRF module_sf_bep_bem.F:4596-4716.

    Parameters:
        dz (float): Urban layer thickness [m].
        z0 (float): Surface roughness length [m].
        ua (float): Zonal wind speed [m/s].
        va (float): Meridional wind speed [m/s].
        pt (float): Air potential temperature [K].
        pt0 (float): Reference potential temperature [K].
        ptg (float): Surface potential temperature [K].
        qv (float): Air specific humidity [kg/kg].
        rho (float): Air density [kg/m3].
        pr (float): Air pressure [Pa].

    Returns:
        uhb (float): Explicit horizontal momentum flux (u) [m2/s2].
        vhb (float): Explicit horizontal momentum flux (v) [m2/s2].
        sf (float): Sensible heat flux into surface [W/m2] (negative = warming air).
        lf (float): Potential latent heat flux into surface [W/m2] (negative = evaporation).
        ehb (float): Buoyancy TKE production [m2/s3].
        hc_eff (float): Effective convective heat transfer coefficient [W/(m2.K)].
    """
    vk = 0.40
    g_u = 9.81
    cp_u = 1004.0
    latent = 2.45e+06
    rcp_u = 287.0 / cp_u
    b_l = 9.4
    cm = 7.4
    ch = 5.3
    rr = 0.74

    zz = 0.5 * dz
    utot = max(float(np.sqrt(ua * ua + va * va)), 0.01)

    # Bulk Richardson number
    ric = 2.0 * g_u * zz * (pt - ptg) / ((pt + ptg) * (utot ** 2))
    aa = vk / np.log(max(zz / z0, 1.01))

    # Surface saturation specific humidity (Magnus-Tetens formula matching WRF)
    tmp_c = ptg * ((pr / 1.0e5) ** rcp_u) - 273.15
    es = 6.11 * (10.0 ** (tmp_c * 7.5 / (237.7 + tmp_c)))
    qvsg = 0.62197 * es / max(0.01 * pr - 0.378 * es, 1.0e-3)

    # Louis (1979) stability functions
    if ric > 0.0:
        fm = 1.0 / ((1.0 + 0.5 * b_l * ric) ** 2)
        fh = fm
    else:
        c_m = b_l * cm * aa * aa * np.sqrt(zz / z0)
        fm = 1.0 - b_l * ric / (1.0 + c_m * np.sqrt(-ric))
        c_h = c_m * (ch / cm)
        fh = 1.0 - b_l * ric / (1.0 + c_h * np.sqrt(-ric))

    resg = rr / (aa * aa * utot * fh)
    fbuw = -aa * aa * utot * utot * fm
    fbpt = -aa * aa * utot * (pt - ptg) * fh / rr
    fbqq = -(qv - qvsg) / resg

    ustar = float(np.sqrt(max(-fbuw, 1.0e-12)))
    tstar = -fbpt / ustar
    qstar = -fbqq / ustar

    buu = -g_u / pt0 * ustar * tstar
    uhb = -ustar * ustar * ua / utot
    vhb = -ustar * ustar * va / utot
    sf = ustar * tstar * rho * cp_u
    lf = ustar * qstar * rho * latent
    ehb = buu
    hc_eff = rho * cp_u * (aa * aa * utot * fh / rr)

    return uhb, vhb, sf, lf, ehb, hc_eff


def compute_cdrag(pb, ws, bs, n_levels):
    """
    Computes vertical profile of building aerodynamic drag coefficient cdrag(iz)
    as a function of plan area density alp = (B / (W + B)) * pb.

    Matches WRF module_sf_bep_bem.F:1825-1836.
    """
    cdrag = np.zeros(n_levels, dtype=float)
    plan_frac = bs / (ws + bs)
    for iz in range(n_levels):
        alp = plan_frac * pb[iz + 1]
        if alp <= 0.0:
            cdrag[iz] = 0.0
        elif alp < 0.29:
            cdrag[iz] = 3.32 * (alp ** 0.47)
        else:
            cdrag[iz] = 1.85
    return cdrag


def interp_length(z_u, ss, ws, bs):
    """
    Computes urban-modified turbulent mixing length scales dl_u (building length
    scale L_b, Martilli et al. 2002 Eq. 22) and dlg (ground/roof distance scale
    L_ground, Eq. 24) on the urban vertical grid.

    Matches WRF subroutine 'interp_length' in module_sf_bep_bem.F:3120-3200.
    """
    N = len(z_u) - 1
    dl_u = np.zeros(N, dtype=float)
    dlg = np.zeros(N, dtype=float)

    for iz in range(N):
        # Building length scale L_b
        ulu = 0.0
        ssl = 0.0
        for iz_u in range(1, N + 1):
            if z_u[iz_u] > z_u[iz] and ss[iz_u] > 0.0:
                ulu += ss[iz_u] / z_u[iz_u]
                ssl += ss[iz_u]
        dl_u[iz] = (ssl / ulu) if ulu > 0.0 else 0.0

        # Distance-to-horizontal-surfaces length scale L_ground
        z_mid = 0.5 * (z_u[iz] + z_u[iz + 1])
        sftot = ws
        dlgtmp = ws / z_mid
        for iz_u in range(1, N + 1):
            if z_mid > z_u[iz_u] and ss[iz_u] > 0.0:
                dlgtmp += ss[iz_u] * bs / (z_mid - z_u[iz_u])
                sftot += ss[iz_u] * bs
        dlg[iz] = sftot / dlgtmp

    return dl_u, dlg


class BepBem1DModel:
    """
    Main orchestrator for the 1D offline BEP/BEM urban canopy scheme.
    Coordinates multi-direction street canyons and statistical building height
    bins, steps them forward in time, and computes vertical coupling coefficients
    for atmospheric Planetary Boundary Layer (PBL) schemes.
    """

    def __init__(self, urban_category=3, initial_temp=293.0, initial_humidity=0.005, custom_params=None):
        """
        Parameters:
            urban_category (int): 1 (Low-Density Res.), 2 (High-Density Res.), or 3 (Commercial).
            initial_temp (float): Initial temperature [K].
            initial_humidity (float): Initial specific humidity [kg/kg].
            custom_params (dict): Optional custom parameters overriding defaults.
        """
        self.params = UrbanParameters(urban_category, custom_params)
        self.canyon = Canyon(self.params, initial_temp)

        # Instantiate building objects for each active statistical height bin
        self.buildings = []
        self.building_percentages = []

        heights = self.params["building_heights"]
        pcts = self.params["building_percentages"]

        for h, pct in zip(heights, pcts):
            if pct > 0.0:
                n_floors = int(round(h / self.canyon.dz_u))
                b = Building(
                    nlev=n_floors,
                    params=self.params,
                    dzlev=self.canyon.dz_u,
                    initial_temp=initial_temp,
                    initial_humidity=initial_humidity,
                )
                self.buildings.append(b)
                self.building_percentages.append(float(pct))

        total_pct = sum(self.building_percentages)
        if total_pct > 0.0:
            self.building_percentages = [p / total_pct for p in self.building_percentages]

        # Cached forcing and surface moisture fluxes from last step() for get_wrf_coefficients()
        N = self.canyon.nz_u
        self._last_dt = 300.0
        self._last_u_air = np.zeros(N, dtype=float)
        self._last_v_air = np.zeros(N, dtype=float)
        self._last_p_air = np.full(N, 101300.0, dtype=float)
        self._last_is_potential_temp = False
        self._last_lfg = np.zeros(self.canyon.nd, dtype=float)
        self._last_lfr = np.zeros(len(self.buildings), dtype=float)

    @staticmethod
    def _jurges_wall_hc(vett, rho_air, cp_u, dt):
        """Computes Jurges convective heat transfer coefficients for outer walls and windows."""
        N = len(vett)
        hc_wall = np.zeros((4, N), dtype=float)
        hc_win = np.zeros((4, N), dtype=float)

        for iz in range(N):
            v_lvl = float(vett[iz])
            if v_lvl < 4.88:
                hc = 5.678 * (1.09 + 0.23 * (v_lvl / 0.3048))
                hc_w = 5.678 * (0.99 + 0.21 * (v_lvl / 0.3048))
            else:
                hc = 5.678 * 0.53 * ((v_lvl / 0.3048) ** 0.78)
                hc_w = 5.678 * 0.50 * ((v_lvl / 0.3048) ** 0.78)

            cap = rho_air[iz] * cp_u / dt
            hc_wall[:, iz] = min(hc, cap)
            hc_win[:, iz] = min(hc_w, cap)

        return hc_wall, hc_win

    def _wall_indices_for_direction(self, dir_idx):
        """Maps street direction index to the pair of building wall indices (0..3)."""
        if self.canyon.nd == 1:
            return 0, 1
        return (2 * dir_idx) % 4, (2 * dir_idx + 1) % 4

    def step(self, dt, hour, u_air, v_air, t_air, q_air, rho_air, p_air, swdown, glw,
             solar_zenith, solar_azimuth, rainbl=0.0, swddir=None, swddif=None,
             is_potential_temp=False):
        """
        Steps the 1D offline urban column forward by dt.

        Parameters:
            dt (float): Time step [s].
            hour (float): Local hour of the day [0-24].
            u_air (ndarray): Zonal wind speed (U) at urban grid levels [m/s], shape (nz_u,).
            v_air (ndarray): Meridional wind speed (V) at urban grid levels [m/s], shape (nz_u,).
            t_air (ndarray): Air temperature [K] (or potential temperature if is_potential_temp=True), shape (nz_u,).
            q_air (ndarray): Air specific humidity [kg/kg], shape (nz_u,).
            rho_air (ndarray): Air density [kg/m3], shape (nz_u,).
            p_air (ndarray): Air pressure [Pa], shape (nz_u,).
            swdown (float): Total downward shortwave radiation [W/m2].
            glw (float): Downward atmospheric longwave radiation [W/m2].
            solar_zenith (float): Solar zenith angle [rad].
            solar_azimuth (float): Solar azimuth angle [rad].
            rainbl (float): Grid-scale rainfall accumulation during dt [mm].
            swddir (float, optional): Direct downward shortwave [W/m2] (defaults to 80% of swdown).
            swddif (float, optional): Diffuse downward shortwave [W/m2] (defaults to 20% of swdown).
            is_potential_temp (bool): If True, converts t_air from potential temperature via Exner function.
        """
        N = self.canyon.nz_u
        cp_u = 1004.0
        latent = 2.45e+06
        p0 = 1.0e5
        rcp_u = 287.0 / cp_u

        u_arr = np.asarray(u_air, dtype=float)
        v_arr = np.asarray(v_air, dtype=float)
        t_arr = np.asarray(t_air, dtype=float)
        q_arr = np.asarray(q_air, dtype=float)
        rho_arr = np.asarray(rho_air, dtype=float)
        p_arr = np.asarray(p_air, dtype=float)

        exner = (p_arr / p0) ** rcp_u
        if is_potential_temp:
            pt_air = t_arr
            tmp_air = pt_air * exner
        else:
            tmp_air = t_arr
            pt_air = tmp_air / exner

        # Direct / diffuse shortwave partitioning
        if swddir is None and swddif is None:
            if swdown <= 0.0:
                sw_dir = 0.0
                sw_dif = 0.0
            else:
                sw_dif = 0.2 * float(swdown)
                sw_dir = 0.8 * float(swdown)
        elif swddir is None:
            sw_dif = max(0.0, float(swddif))
            sw_dir = max(0.0, float(swdown) - sw_dif)
        elif swddif is None:
            sw_dir = max(0.0, float(swddir))
            sw_dif = max(0.0, float(swdown) - sw_dir)
        else:
            sw_dir = max(0.0, float(swddir))
            sw_dif = max(0.0, float(swddif))

        # 1. Dynamic convective heat coefficients for walls and windows (Jurges)
        vett = np.sqrt(u_arr ** 2 + v_arr ** 2)
        hc_wall_out, hc_win_out = self._jurges_wall_hc(vett, rho_arr, cp_u, dt)

        # 2. Multi-direction canyon shadowing & multi-reflection radiation budgets
        pwin = self.params["PWIN"]
        albwin = self.buildings[0].albwin if self.buildings else 0.1426
        emwin = self.buildings[0].emwin if self.buildings else 0.9

        rsw_dir = []
        rlw_dir = []
        rsg_dir = np.zeros(self.canyon.nd, dtype=float)
        rlg_dir = np.zeros(self.canyon.nd, dtype=float)

        for id_dir, canyon_dir in enumerate(self.canyon.street_directions):
            rsw_w_init, rsw_e_init, rs_road_init = self.canyon.calculate_shadowing(
                solar_zenith, solar_azimuth, canyon_dir, sw_dir
            )

            t_road_surf = self.canyon.roads[id_dir].temp[-1]
            iori_w, iori_e = self._wall_indices_for_direction(id_dir)

            # Average outer wall and window temperatures across building bins
            twall_w_surf = np.zeros(N, dtype=float)
            twall_e_surf = np.zeros(N, dtype=float)
            twin_w_surf = np.zeros(N, dtype=float)
            twin_e_surf = np.zeros(N, dtype=float)

            for iz in range(N):
                tw_w_sum = 0.0
                tw_e_sum = 0.0
                twin_w_sum = 0.0
                twin_e_sum = 0.0
                p_sum = 0.0
                for b, pct in zip(self.buildings, self.building_percentages):
                    if iz < b.nlev:
                        tw_w_sum += b.walls[iz][iori_w].temp[-1] * pct
                        tw_e_sum += b.walls[iz][iori_e].temp[-1] * pct
                        twin_w_sum += b.windows_temp[iori_w, iz] * pct
                        twin_e_sum += b.windows_temp[iori_e, iz] * pct
                        p_sum += pct
                if p_sum > 0.0:
                    twall_w_surf[iz] = tw_w_sum / p_sum
                    twall_e_surf[iz] = tw_e_sum / p_sum
                    twin_w_surf[iz] = twin_w_sum / p_sum
                    twin_e_surf[iz] = twin_e_sum / p_sum
                else:
                    twall_w_surf[iz] = tmp_air[iz]
                    twall_e_surf[iz] = tmp_air[iz]
                    twin_w_surf[iz] = tmp_air[iz]
                    twin_e_surf[iz] = tmp_air[iz]

            rsw_w, rsw_e, rsg, rlw_w, rlw_e, rlg = self.canyon.solve_radiation_reflections(
                swdown=swdown,
                glw=glw,
                rsw_west_init=rsw_w_init,
                rsw_east_init=rsw_e_init,
                rs_road_init=rs_road_init,
                t_road_surf=t_road_surf,
                twall_west_surf=twall_w_surf,
                twall_east_surf=twall_e_surf,
                swddif=sw_dif,
                twin_west_surf=twin_w_surf,
                twin_east_surf=twin_e_surf,
                pwin=pwin,
                emwin=emwin,
                albwin=albwin,
            )

            rsw_dir.append((rsw_w, rsw_e))
            rlw_dir.append((rlw_w, rlw_e))
            rsg_dir[id_dir] = rsg
            rlg_dir[id_dir] = rlg

        # 3. Step Buildings (BEM) with per-height Louis roof fluxes & roof moisture
        z0r = self.params["Z0R"]
        lfr_bldg = np.zeros(len(self.buildings), dtype=float)

        for b_idx, b in enumerate(self.buildings):
            rswal_ext = np.zeros((4, b.nlev), dtype=float)
            rlwal_ext = np.zeros((4, b.nlev), dtype=float)

            if self.canyon.nd == 1:
                rsw_w, rsw_e = rsw_dir[0]
                rlw_w, rlw_e = rlw_dir[0]
                rswal_ext[0, :] = rsw_w[0:b.nlev]
                rswal_ext[1, :] = rsw_e[0:b.nlev]
                rswal_ext[2, :] = rsw_w[0:b.nlev]
                rswal_ext[3, :] = rsw_e[0:b.nlev]
                rlwal_ext[0, :] = rlw_w[0:b.nlev]
                rlwal_ext[1, :] = rlw_e[0:b.nlev]
                rlwal_ext[2, :] = rlw_w[0:b.nlev]
                rlwal_ext[3, :] = rlw_e[0:b.nlev]
            else:
                # Direction 0 maps to walls 0, 1; Direction 1 maps to walls 2, 3 (matching WRF BEM)
                rswal_ext[0, :] = rsw_dir[0][0][0:b.nlev]
                rswal_ext[1, :] = rsw_dir[0][1][0:b.nlev]
                rswal_ext[2, :] = rsw_dir[1][0][0:b.nlev]
                rswal_ext[3, :] = rsw_dir[1][1][0:b.nlev]
                rlwal_ext[0, :] = rlw_dir[0][0][0:b.nlev]
                rlwal_ext[1, :] = rlw_dir[0][1][0:b.nlev]
                rlwal_ext[2, :] = rlw_dir[1][0][0:b.nlev]
                rlwal_ext[3, :] = rlw_dir[1][1][0:b.nlev]

            # Roof air level: immediately above the roof (WRF buildings line 2784), clamped to grid
            iz_r = min(b.nlev, N - 1)
            pt_roof = b.roof.temp[-1] / exner[iz_r]
            _, _, _, lfr_pot, _, hc_roof = flux_flat(
                self.canyon.dz_u, z0r, u_arr[iz_r], v_arr[iz_r],
                pt_air[iz_r], pt_air[iz_r], pt_roof, q_arr[iz_r],
                rho_arr[iz_r], p_arr[iz_r],
            )
            hc_roof = min(hc_roof, rho_arr[iz_r] * cp_u / dt)

            # Roof water film balance (WRF dgr / rainbl)
            if rainbl > 0.0:
                b.dgr = min(b.drmax, b.dgr + float(rainbl))
            if b.dgr > 0.0 and lfr_pot < 0.0:
                wfr = b.dgr / b.drmax
                lfr = max(wfr * lfr_pot, -b.dgr * latent / dt)
                b.dgr = max(0.0, min(b.drmax, b.dgr + (lfr * dt) / latent))
            else:
                lfr = 0.0
            lfr_bldg[b_idx] = lfr

            b.step(
                dt=dt,
                hour=hour,
                t_outdoor=tmp_air[0:b.nlev],
                q_outdoor=q_arr[0:b.nlev],
                rho_outdoor=rho_arr[0:b.nlev],
                p_outdoor=p_arr[0:b.nlev],
                rswal_ext=rswal_ext,
                rlwal_ext=rlwal_ext,
                rsrof_ext=swdown,
                rlrof_ext=glw,
                hc_wall_out=hc_wall_out[:, 0:b.nlev],
                hc_win_out=hc_win_out[:, 0:b.nlev],
                hc_roof_out=hc_roof,
                t_roof_outdoor=tmp_air[iz_r],
                latent_roof_flux=lfr,
            )

        # 4. Step Roads (one per street direction) with Louis (1979) surface fluxes & rainbl
        z0g = self.params["Z0G"]
        lfg_dir = np.zeros(self.canyon.nd, dtype=float)

        for id_dir in range(self.canyon.nd):
            t_road_surf = self.canyon.roads[id_dir].temp[-1]
            pt_road = t_road_surf / exner[0]
            _, _, sfg, lfg_pot, _, hc_road = flux_flat(
                self.canyon.dz_u, z0g, u_arr[0], v_arr[0],
                pt_air[0], pt_air[0], pt_road, q_arr[0],
                rho_arr[0], p_arr[0],
            )
            hc_road = min(hc_road, rho_arr[0] * cp_u / dt)

            if rainbl > 0.0:
                self.canyon.dg[id_dir] = min(self.canyon.dgmax, self.canyon.dg[id_dir] + float(rainbl))
            if self.canyon.dg[id_dir] > 0.0 and lfg_pot < 0.0:
                wfg = self.canyon.dg[id_dir] / self.canyon.dgmax
                lfg = max(wfg * lfg_pot, -self.canyon.dg[id_dir] * latent / dt)
                self.canyon.dg[id_dir] = max(
                    0.0, min(self.canyon.dgmax, self.canyon.dg[id_dir] + (lfg * dt) / latent)
                )
            else:
                lfg = 0.0
            lfg_dir[id_dir] = lfg

            self.canyon.step_road(
                dt=dt,
                flux_surface=sfg,
                swdown=rsg_dir[id_dir],
                glw=rlg_dir[id_dir],
                dir_idx=id_dir,
                latent_flux=lfg,
                h_surface=hc_road,
            )

        # Cache meteorological state and latent fluxes for get_wrf_coefficients()
        self._last_dt = float(dt)
        self._last_u_air = u_arr.copy()
        self._last_v_air = v_arr.copy()
        self._last_p_air = p_arr.copy()
        self._last_is_potential_temp = bool(is_potential_temp)
        self._last_lfg = lfg_dir
        self._last_lfr = lfr_bldg

    def get_wrf_coefficients(self, t_air, q_air, rho_air, u_air=None, v_air=None,
                             p_air=None, apply_frc_urb=False, implicit_walls=False):
        """
        Computes vertical profiles of implicit and explicit coupling coefficients
        for potential temperature (a_t, b_t, b_ac), specific humidity (a_q, b_q),
        horizontal momentum drag (a_u, b_u, a_v, b_v), TKE (a_e, b_e),
        cell-interface open face fraction (sf), cell air volume fraction (vl),
        and urban turbulent length scales (dl_u, dlg).

        Matches 'buildings', 'urban_meso', and 'interp_length' in WRF
        module_sf_bep_bem.F:2597-3200.

        Parameters:
            t_air (ndarray): Air temperature [K] (or potential temperature if last step used it), shape (nz_u,).
            q_air (ndarray): Air specific humidity [kg/kg], shape (nz_u,).
            rho_air (ndarray): Air density [kg/m3], shape (nz_u,).
            u_air (ndarray, optional): Zonal wind [m/s] (defaults to cached wind from step()).
            v_air (ndarray, optional): Meridional wind [m/s] (defaults to cached wind from step()).
            p_air (ndarray, optional): Pressure [Pa] (defaults to cached pressure from step()).
            apply_frc_urb (bool): If True, scales source/sink tendencies by FRC_URB.
            implicit_walls (bool): If False (default, WRF BEP-BEM parity), all wall thermal
                fluxes go into explicit b_t (a_t = 0). If True, wall fluxes are linearized into
                implicit a_t and explicit b_t such that a_t * pt_air + b_t equals the net rate.

        Returns:
            coefficients (dict): Vertical profiles keyed by a_t, b_t, b_ac, a_q, b_q,
                a_u, b_u, a_v, b_v, a_e, b_e, sf, vl, dl_u, dlg.
        """
        N = self.canyon.nz_u
        dz_u = self.canyon.dz_u
        cp_u = 1004.0
        latent = 2.45e+06
        p0 = 1.0e5
        rcp_u = 287.0 / cp_u

        t_arr = np.asarray(t_air, dtype=float)
        q_arr = np.asarray(q_air, dtype=float)
        rho_arr = np.asarray(rho_air, dtype=float)
        u_arr = self._last_u_air if u_air is None else np.asarray(u_air, dtype=float)
        v_arr = self._last_v_air if v_air is None else np.asarray(v_air, dtype=float)
        p_arr = self._last_p_air if p_air is None else np.asarray(p_air, dtype=float)

        exner = (p_arr / p0) ** rcp_u
        if self._last_is_potential_temp:
            pt_air = t_arr
        else:
            pt_air = t_arr / exner

        # Initialize tendency arrays
        a_t = np.zeros(N, dtype=float)
        b_t = np.zeros(N, dtype=float)
        b_ac = np.zeros(N, dtype=float)
        a_q = np.zeros(N, dtype=float)
        b_q = np.zeros(N, dtype=float)
        a_u = np.zeros(N, dtype=float)
        b_u = np.zeros(N, dtype=float)
        a_v = np.zeros(N, dtype=float)
        b_v = np.zeros(N, dtype=float)
        a_e = np.zeros(N, dtype=float)
        b_e = np.zeros(N, dtype=float)

        bs = self.canyon.building_width
        ws = self.canyon.ws
        nd = self.canyon.nd
        pwin = self.params["PWIN"]
        ac_frac = self.params["BLDAC_FRC"] * self.params["COOLED_FRC"]

        # Cell air volume fraction vl (length N) and vertical cell-interface open area sf (length N+1)
        vl = 1.0 - self.canyon.pb[1:N + 1] * bs / (ws + bs)
        sf = np.zeros(N + 1, dtype=float)
        for iz in range(N + 1):
            sr = self.canyon.pb[iz + 1] if iz < N else 0.0
            sf[iz] = (ws + (1.0 - sr) * bs) / (ws + bs)

        # Actual wind-dependent Jurges wall/window transfer coefficients and height-dependent cdrag
        vett = np.sqrt(u_arr ** 2 + v_arr ** 2)
        hc_wall_out, hc_win_out = self._jurges_wall_hc(vett, rho_arr, cp_u, self._last_dt)
        cdrag = compute_cdrag(self.canyon.pb, ws, bs, N)

        # --- 1. Vertical Surface Impacts (Walls, Windows, HVAC Rejection, Ventilation, Drag, Wake TKE) ---
        # Matches WRF buildings (module_sf_bep_bem.F:2832-2888) + urban_meso (3062-3110)
        for iz in range(N):
            if self.canyon.pb[iz + 1] <= 0.0:
                continue

            hc_w = hc_wall_out[0, iz]
            hc_win = hc_win_out[0, iz]
            hc_eff_wall = (1.0 - pwin) * hc_w
            hc_eff_win = pwin * hc_win

            for id_dir, drst in enumerate(self.canyon.street_directions):
                cos_d = float(np.cos(drst))
                sin_d = float(np.sin(drst))
                u_ort = abs(cos_d * u_arr[iz] - sin_d * v_arr[iz])

                iori_pair = self._wall_indices_for_direction(id_dir)

                # Factor from urban_meso: pb[iz+1] * (dz_u/(ws+bs)) / (vl[iz]*dz_u*nd) = pb[iz+1] / ((ws+bs)*vl[iz]*nd)
                # Combined with buildings weight (pct / pb[iz+1]), pb[iz+1] cancels cleanly to pct / ((ws+bs)*vl[iz]*nd)
                for b, pct in zip(self.buildings, self.building_percentages):
                    if iz >= b.nlev:
                        continue

                    geom_factor = pct / ((ws + bs) * vl[iz] * nd)
                    wall_t_factor = geom_factor / (rho_arr[iz] * cp_u)
                    ac_vent_t_factor = 0.25 * geom_factor / (dz_u * bs * rho_arr[iz] * cp_u)
                    ac_vent_q_factor = 0.25 * geom_factor / (dz_u * bs * rho_arr[iz] * latent)

                    for iori in iori_pair:
                        pt_w = b.walls[iz][iori].temp[-1] / exner[iz]
                        pt_win = b.windows_temp[iori, iz] / exner[iz]

                        # Sensible heat exchange with wall and window
                        if implicit_walls:
                            a_t[iz] += -(hc_eff_wall + hc_eff_win) * wall_t_factor
                            b_t[iz] += (hc_eff_wall * pt_w + hc_eff_win * pt_win) * wall_t_factor
                        else:
                            b_t[iz] += (
                                hc_eff_wall * (pt_w - pt_air[iz])
                                + hc_eff_win * (pt_win - pt_air[iz])
                            ) * wall_t_factor

                        # HVAC rejection & natural ventilation exchange (1/4 of floor per wall face)
                        ac_sens = ac_frac * b.sensible_ac[iz]
                        ac_lat = ac_frac * b.latent_ac[iz]
                        b_t[iz] += (ac_sens - b.hsvent[iz]) * ac_vent_t_factor
                        b_ac[iz] += ac_sens * ac_vent_t_factor
                        b_q[iz] += (ac_lat - b.hlvent[iz]) * ac_vent_q_factor

                        # Aerodynamic building drag & wake TKE generation (WRF flux_wall)
                        a_u[iz] += -0.5 * cdrag[iz] * u_ort * (cos_d ** 2) * geom_factor
                        a_v[iz] += -0.5 * cdrag[iz] * u_ort * (sin_d ** 2) * geom_factor
                        b_u[iz] += 0.5 * cdrag[iz] * u_ort * sin_d * cos_d * v_arr[iz] * geom_factor
                        b_v[iz] += 0.5 * cdrag[iz] * u_ort * sin_d * cos_d * u_arr[iz] * geom_factor
                        b_e[iz] += 0.5 * cdrag[iz] * (u_ort ** 3) * geom_factor

        # --- 2. Horizontal Roof Fluxes (Louis 1979) ---
        z0r = self.params["Z0R"]
        for b_idx, (b, pct) in enumerate(zip(self.buildings, self.building_percentages)):
            iz_r = min(b.nlev, N - 1)
            pt_roof = b.roof.temp[-1] / exner[iz_r]
            uhb_r, vhb_r, sfr, _, ehb_r, _ = flux_flat(
                dz_u, z0r, u_arr[iz_r], v_arr[iz_r],
                pt_air[iz_r], pt_air[iz_r], pt_roof, q_arr[iz_r],
                rho_arr[iz_r], p_arr[iz_r],
            )
            lfr = self._last_lfr[b_idx]

            fact_roof = pct * (bs / (ws + bs)) / (vl[iz_r] * dz_u)
            b_t[iz_r] += (-sfr / (rho_arr[iz_r] * cp_u)) * fact_roof
            b_q[iz_r] += (-lfr / (rho_arr[iz_r] * latent)) * fact_roof
            b_u[iz_r] += uhb_r * fact_roof
            b_v[iz_r] += vhb_r * fact_roof
            b_e[iz_r] += ehb_r * fact_roof * dz_u

        # --- 3. Horizontal Road Fluxes at Bottom Layer iz = 0 (Louis 1979) ---
        z0g = self.params["Z0G"]
        fact_road = (ws / (ws + bs)) / (vl[0] * dz_u * nd)
        for id_dir in range(nd):
            pt_road = self.canyon.roads[id_dir].temp[-1] / exner[0]
            uhb_g, vhb_g, sfg, _, ehb_g, _ = flux_flat(
                dz_u, z0g, u_arr[0], v_arr[0],
                pt_air[0], pt_air[0], pt_road, q_arr[0],
                rho_arr[0], p_arr[0],
            )
            lfg = self._last_lfg[id_dir]

            b_t[0] += (-sfg / (rho_arr[0] * cp_u)) * fact_road
            b_q[0] += (-lfg / (rho_arr[0] * latent)) * fact_road
            b_u[0] += uhb_g * fact_road
            b_v[0] += vhb_g * fact_road
            b_e[0] += ehb_g * fact_road * dz_u

        # Optional urban-fraction scaling (applied in WRF's module_sf_noahdrv.F)
        if apply_frc_urb:
            frc = self.params["FRC_URB"]
            for arr in (a_t, b_t, b_ac, a_q, b_q, a_u, b_u, a_v, b_v, a_e, b_e):
                arr *= frc

        # --- 4. Urban Turbulent Mixing Length Scales ---
        dl_u, dlg = interp_length(self.canyon.z, self.canyon.ss, ws, bs)

        return {
            "a_t": a_t,
            "b_t": b_t,
            "b_ac": b_ac,
            "a_q": a_q,
            "b_q": b_q,
            "a_u": a_u,
            "b_u": b_u,
            "a_v": a_v,
            "b_v": b_v,
            "a_e": a_e,
            "b_e": b_e,
            "sf": sf,
            "vl": vl,
            "dl_u": dl_u,
            "dlg": dlg,
        }
