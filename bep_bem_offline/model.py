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
        pb_val = pb[iz + 1] if (iz + 1) < len(pb) else 0.0
        alp = plan_frac * pb_val
        if alp <= 0.0:
            cdrag[iz] = 0.0
        elif alp < 0.29:
            cdrag[iz] = 3.32 * (alp ** 0.47)
        else:
            cdrag[iz] = 1.85
    return cdrag


def interp_length(z_u, ss, ws, bs, z_meso=None):
    """
    Computes urban-modified turbulent mixing length scales dl_u (building length
    scale L_b, Martilli et al. 2002 Eq. 22) and dlg (ground/roof distance scale
    L_ground, Eq. 24) on either the urban grid (z_meso=None) or an arbitrary
    mesoscale grid z_meso.

    Matches WRF subroutine 'interp_length' in module_sf_bep_bem.F:3120-3200.
    """
    z_target = z_u if z_meso is None else np.asarray(z_meso, dtype=float)
    nz_t = len(z_target) - 1
    nz_u = len(z_u) - 1

    dl_u = np.zeros(nz_t, dtype=float)
    dlg = np.zeros(nz_t, dtype=float)

    for iz in range(nz_t):
        ulu = 0.0
        ssl = 0.0
        for iz_u in range(1, nz_u + 1):
            if z_u[iz_u] > z_target[iz] and ss[iz_u] > 0.0:
                ulu += ss[iz_u] / z_u[iz_u]
                ssl += ss[iz_u]
        dl_u[iz] = (ssl / ulu) if ulu > 0.0 else 0.0

        z_mid = 0.5 * (z_target[iz] + z_target[iz + 1])
        sftot = ws
        dlgtmp = ws / z_mid
        for iz_u in range(1, nz_u + 1):
            if z_mid > z_u[iz_u] and ss[iz_u] > 0.0:
                dlgtmp += ss[iz_u] * bs / (z_mid - z_u[iz_u])
                sftot += ss[iz_u] * bs
        dlg[iz] = sftot / dlgtmp

    return dl_u, dlg


def interpol_meso_to_urban(z_meso, c_meso, z_u):
    """
    Conservatively interpolates a vertical profile c_meso defined on arbitrary
    mesoscale cell interfaces z_meso onto the urban grid interfaces z_u.

    Matches WRF subroutine 'interpol' (module_sf_bep_bem.F:2100-2148).
    """
    z_m = np.asarray(z_meso, dtype=float)
    c_m = np.asarray(c_meso, dtype=float)
    z_urb = np.asarray(z_u, dtype=float)
    nz_m = len(c_m)
    nz_u = len(z_urb) - 1

    c_u = np.zeros(nz_u, dtype=float)
    for iz_u in range(nz_u):
        ctot = 0.0
        dztot = 0.0
        for iz in range(nz_m):
            dz_ov = max(min(z_m[iz + 1], z_urb[iz_u + 1]) - max(z_m[iz], z_urb[iz_u]), 0.0)
            if dz_ov > 0.0:
                ctot += c_m[iz] * dz_ov
                dztot += dz_ov
        if dztot > 0.0:
            c_u[iz_u] = ctot / dztot
        else:
            c_u[iz_u] = c_m[-1]
    return c_u


def compute_meso_geometry(z_meso, z_u, pb, ss, ws, bs):
    """
    Computes mesoscale grid air volume fraction vl_m (len nz_m), open cell-interface
    area fraction sf_m (len nz_m + 1), and turbulent mixing scales dl_u_m, dlg_m
    on arbitrary stretched mesoscale interfaces z_meso.

    Matches WRF 'urban_meso' (lines 2999-3022) and 'interp_length'.
    """
    z_m = np.asarray(z_meso, dtype=float)
    z_urb = np.asarray(z_u, dtype=float)
    nz_m = len(z_m) - 1
    nz_u = len(z_urb) - 1

    vl_m = np.zeros(nz_m, dtype=float)
    for iz in range(nz_m):
        vtot = 0.0
        for iz_u in range(nz_u):
            dz_ov = max(min(z_urb[iz_u + 1], z_m[iz + 1]) - max(z_urb[iz_u], z_m[iz]), 0.0)
            if dz_ov > 0.0:
                pb_val = pb[iz_u + 1] if (iz_u + 1) < len(pb) else 0.0
                vtot += pb_val * dz_ov
        vtot /= (z_m[iz + 1] - z_m[iz])
        vl_m[iz] = 1.0 - vtot * bs / (ws + bs)

    sf_m = np.zeros(nz_m + 1, dtype=float)
    for iz in range(nz_m + 1):
        sr = 0.0
        for iz_u in range(nz_u):
            if z_urb[iz_u] <= z_m[iz] < z_urb[iz_u + 1]:
                sr = pb[iz_u + 1] if (iz_u + 1) < len(pb) else 0.0
                break
        sf_m[iz] = (ws + (1.0 - sr) * bs) / (ws + bs)

    dl_u_m, dlg_m = interp_length(z_urb, ss, ws, bs, z_meso=z_m)
    return vl_m, sf_m, dl_u_m, dlg_m


def map_urban_tendencies_to_meso(z_meso, z_u, vl_u, vl_m, prof_u):
    """
    Conservatively maps a volumetric urban-grid tendency profile prof_u (length nz_u_eff)
    onto mesoscale layers z_meso, preserving exact column integral:
        sum_k (prof_m[k] * vl_m[k] * dz_m[k]) == sum_j (prof_u[j] * vl_u[j] * dz_u[j]).
    """
    z_m = np.asarray(z_meso, dtype=float)
    z_urb = np.asarray(z_u, dtype=float)
    nz_m = len(z_m) - 1
    nz_u_eff = len(prof_u)

    prof_m = np.zeros(nz_m, dtype=float)
    for iz in range(nz_m):
        acc = 0.0
        for iz_u in range(nz_u_eff):
            dz_ov = max(min(z_urb[iz_u + 1], z_m[iz + 1]) - max(z_urb[iz_u], z_m[iz]), 0.0)
            if dz_ov > 0.0:
                acc += prof_u[iz_u] * vl_u[iz_u] * dz_ov
        prof_m[iz] = acc / (vl_m[iz] * (z_m[iz + 1] - z_m[iz]))
    return prof_m


class BepBem1DModel:
    """
    Main orchestrator for the 1D offline BEP/BEM urban canopy scheme.
    Coordinates multi-direction street canyons and statistical building height
    bins, steps them forward in time, computes vertical PBL coupling coefficients,
    and provides WRF upward_rad surface diagnostics and reduced physical state vectors.
    """

    def __init__(self, urban_category=3, initial_temp=293.0, initial_humidity=0.005,
                 custom_params=None, use_lcz=False, params=None, wrf_sw_compat=True):
        """
        Parameters:
            urban_category (int): 1-3 (USGS) or 1-11 (WUDAPT LCZ when use_lcz=True).
            initial_temp (float): Initial temperature [K].
            initial_humidity (float): Initial specific humidity [kg/kg].
            custom_params (dict, optional): Custom parameters overriding defaults.
            use_lcz (bool): If True, initialize from WRF URBPARM_LCZ.TBL defaults.
            params (UrbanParameters, optional): Pre-constructed UrbanParameters instance.
            wrf_sw_compat (bool): Match WRF icBEP diffuse SW sky view factors (hut = z_max + 10 m).
        """
        if params is not None:
            self.params = params
        else:
            self.params = UrbanParameters(urban_category, custom_params, use_lcz=use_lcz)

        self.canyon = Canyon(self.params, initial_temp, wrf_sw_compat=wrf_sw_compat)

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

        # Cached state from last step() for get_wrf_coefficients() and get_surface_diagnostics()
        N = self.canyon.nz_u
        self._last_dt = 300.0
        self._last_u_air = np.zeros(N, dtype=float)
        self._last_v_air = np.zeros(N, dtype=float)
        self._last_t_air = np.full(N, initial_temp, dtype=float)
        self._last_q_air = np.full(N, initial_humidity, dtype=float)
        self._last_rho_air = np.full(N, 1.2, dtype=float)
        self._last_p_air = np.full(N, 101300.0, dtype=float)
        self._last_is_potential_temp = False
        self._last_swdown = 0.0
        self._last_glw = 350.0
        self._last_lfg = np.zeros(self.canyon.nd, dtype=float)
        self._last_sfg = np.zeros(self.canyon.nd, dtype=float)
        self._last_lfr = np.zeros(len(self.buildings), dtype=float)
        self._last_sfr = np.zeros(len(self.buildings), dtype=float)
        self._last_rsw_dir = [(np.zeros(N), np.zeros(N)) for _ in range(self.canyon.nd)]
        self._last_rlw_dir = [(np.full(N, 350.0), np.full(N, 350.0)) for _ in range(self.canyon.nd)]
        self._last_rsg_dir = np.zeros(self.canyon.nd, dtype=float)
        self._last_rlg_dir = np.full(self.canyon.nd, 350.0, dtype=float)

    @staticmethod
    def _jurges_wall_hc(vett, rho_air, cp_u, dt):
        """
        Computes Jurges convective heat transfer coefficients for outer walls and windows.

        Note: We intentionally do NOT apply WRF's explicit CFL clamp `hc <= rho * cp / dt`
        here. At 3D WRF's fine timestep (dt = 1.6 s), that cap is ~753 W/(m2*K) and never
        activates; applying it at offline dt = 300 s (~4.0 W/(m2*K)) artificially strangles
        outer wall/window cooling by 3x-5x. The implicit tridiagonal solver in ThermalLayer
        is unconditionally stable with the true physical Jurges coefficient.
        """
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

            hc_wall[:, iz] = hc
            hc_win[:, iz] = hc_w

        return hc_wall, hc_win

    @staticmethod
    def _latent_evap_robin(t_surf, p_surf, hc_raw, pot_lf, wf, latent, cp_u, is_bucket_limited):
        """Returns linearized Clausius-Clapeyron latent conductance d(-w_f*LE_pot)/dT_s [W/(m2.K)]."""
        if is_bucket_limited or wf <= 0.0 or pot_lf >= 0.0:
            return 0.0
        tmp_c = float(t_surf) - 273.15
        denom_c = max(237.7 + tmp_c, 1.0)
        es = 6.11 * (10.0 ** (tmp_c * 7.5 / denom_c))
        des_dt = es * (7.5 * 237.7 * np.log(10.0)) / (denom_c ** 2)
        p_hpa = 0.01 * float(p_surf)
        denom_p = max(p_hpa - 0.378 * es, 1.0e-3)
        dqv_dt = 0.62197 * p_hpa * des_dt / (denom_p ** 2)
        return max(0.0, float(wf) * (float(hc_raw) / cp_u) * latent * dqv_dt)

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

        Accepts atmospheric profiles of length >= canyon.nz_u (extra levels above
        canyon.nz_u are used as the air layer directly above the tallest building roof).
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
        n_in = len(t_arr)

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
        hc_wall_out, hc_win_out = self._jurges_wall_hc(vett[:N], rho_arr[:N], cp_u, dt)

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
        sfr_bldg = np.zeros(len(self.buildings), dtype=float)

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
                rswal_ext[0, :] = rsw_dir[0][0][0:b.nlev]
                rswal_ext[1, :] = rsw_dir[0][1][0:b.nlev]
                rswal_ext[2, :] = rsw_dir[1][0][0:b.nlev]
                rswal_ext[3, :] = rsw_dir[1][1][0:b.nlev]
                rlwal_ext[0, :] = rlw_dir[0][0][0:b.nlev]
                rlwal_ext[1, :] = rlw_dir[0][1][0:b.nlev]
                rlwal_ext[2, :] = rlw_dir[1][0][0:b.nlev]
                rlwal_ext[3, :] = rlw_dir[1][1][0:b.nlev]

            iz_r = min(b.nlev, n_in - 1)
            t_roof_old = b.roof.temp[-1]
            pt_roof = t_roof_old / exner[iz_r]
            _, _, sfr_pre, lfr_pot, _, hc_roof_raw = flux_flat(
                self.canyon.dz_u, z0r, u_arr[iz_r], v_arr[iz_r],
                pt_air[iz_r], pt_air[iz_r], pt_roof, q_arr[iz_r],
                rho_arr[iz_r], p_arr[iz_r],
            )

            if rainbl > 0.0:
                b.dgr = min(b.drmax, b.dgr + float(rainbl))
            dgr_before = b.dgr
            if dgr_before > 0.0 and lfr_pot < 0.0:
                wfr = dgr_before / b.drmax
                lfr_unclamped = wfr * lfr_pot
                lfr_cap = -dgr_before * latent / dt
                is_roof_limited = lfr_unclamped <= lfr_cap
                lfr = max(lfr_unclamped, lfr_cap)
                h_lat_roof = self._latent_evap_robin(
                    t_roof_old, p_arr[iz_r], hc_roof_raw, lfr_pot, wfr, latent, cp_u, is_roof_limited
                )
            else:
                lfr = 0.0
                h_lat_roof = 0.0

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
                hc_roof_out=hc_roof_raw + h_lat_roof,
                t_roof_outdoor=tmp_air[iz_r],
                latent_roof_flux=lfr,
            )

            # Consistent post-step roof fluxes & rain-bucket drawdown at T^{n+1}
            t_roof_new = b.roof.temp[-1]
            if dgr_before > 0.0 and lfr < 0.0:
                lfr_eff = min(0.0, max(-dgr_before * latent / dt, lfr - h_lat_roof * (t_roof_new - t_roof_old)))
                b.dgr = max(0.0, min(b.drmax, dgr_before + (lfr_eff * dt) / latent))
            else:
                lfr_eff = 0.0
            _, _, sfr_post, _, _, _ = flux_flat(
                self.canyon.dz_u, z0r, u_arr[iz_r], v_arr[iz_r],
                pt_air[iz_r], pt_air[iz_r], t_roof_new / exner[iz_r], q_arr[iz_r],
                rho_arr[iz_r], p_arr[iz_r],
            )
            lfr_bldg[b_idx] = lfr_eff
            sfr_bldg[b_idx] = sfr_post

        # 4. Step Roads (one per street direction) with Louis (1979) surface fluxes & rainbl
        z0g = self.params["Z0G"]
        lfg_dir = np.zeros(self.canyon.nd, dtype=float)
        sfg_dir = np.zeros(self.canyon.nd, dtype=float)

        for id_dir in range(self.canyon.nd):
            t_road_old = self.canyon.roads[id_dir].temp[-1]
            pt_road = t_road_old / exner[0]
            _, _, sfg_pre, lfg_pot, _, hc_road_raw = flux_flat(
                self.canyon.dz_u, z0g, u_arr[0], v_arr[0],
                pt_air[0], pt_air[0], pt_road, q_arr[0],
                rho_arr[0], p_arr[0],
            )

            if rainbl > 0.0:
                self.canyon.dg[id_dir] = min(self.canyon.dgmax, self.canyon.dg[id_dir] + float(rainbl))
            dg_before = self.canyon.dg[id_dir]
            if dg_before > 0.0 and lfg_pot < 0.0:
                wfg = dg_before / self.canyon.dgmax
                lfg_unclamped = wfg * lfg_pot
                lfg_cap = -dg_before * latent / dt
                is_road_limited = lfg_unclamped <= lfg_cap
                lfg = max(lfg_unclamped, lfg_cap)
                h_lat_road = self._latent_evap_robin(
                    t_road_old, p_arr[0], hc_road_raw, lfg_pot, wfg, latent, cp_u, is_road_limited
                )
            else:
                lfg = 0.0
                h_lat_road = 0.0

            self.canyon.step_road(
                dt=dt,
                flux_surface=sfg_pre,
                swdown=rsg_dir[id_dir],
                glw=rlg_dir[id_dir],
                dir_idx=id_dir,
                latent_flux=lfg,
                h_surface=hc_road_raw + h_lat_road,
            )

            # Consistent post-step road fluxes & rain-bucket drawdown at T^{n+1}
            t_road_new = self.canyon.roads[id_dir].temp[-1]
            if dg_before > 0.0 and lfg < 0.0:
                lfg_eff = min(0.0, max(-dg_before * latent / dt, lfg - h_lat_road * (t_road_new - t_road_old)))
                self.canyon.dg[id_dir] = max(0.0, min(self.canyon.dgmax, dg_before + (lfg_eff * dt) / latent))
            else:
                lfg_eff = 0.0
            _, _, sfg_post, _, _, _ = flux_flat(
                self.canyon.dz_u, z0g, u_arr[0], v_arr[0],
                pt_air[0], pt_air[0], t_road_new / exner[0], q_arr[0],
                rho_arr[0], p_arr[0],
            )
            lfg_dir[id_dir] = lfg_eff
            sfg_dir[id_dir] = sfg_post

        # Cache state for get_wrf_coefficients() and get_surface_diagnostics()
        self._last_dt = float(dt)
        self._last_u_air = u_arr.copy()
        self._last_v_air = v_arr.copy()
        self._last_t_air = t_arr.copy()
        self._last_q_air = q_arr.copy()
        self._last_rho_air = rho_arr.copy()
        self._last_p_air = p_arr.copy()
        self._last_is_potential_temp = bool(is_potential_temp)
        self._last_swdown = float(swdown)
        self._last_glw = float(glw)
        self._last_lfg = lfg_dir
        self._last_sfg = sfg_dir
        self._last_lfr = lfr_bldg
        self._last_sfr = sfr_bldg
        self._last_rsw_dir = rsw_dir
        self._last_rlw_dir = rlw_dir
        self._last_rsg_dir = rsg_dir
        self._last_rlg_dir = rlg_dir

    def get_wrf_coefficients(self, t_air, q_air, rho_air, u_air=None, v_air=None,
                             p_air=None, apply_frc_urb=False, implicit_walls=False,
                             n_levels=None):
        """
        Computes vertical profiles of implicit and explicit coupling coefficients
        matching WRF 'buildings', 'urban_meso', and 'interp_length'
        (module_sf_bep_bem.F:2597-3200).

        Parameters:
            n_levels (int, optional): Output vertical level count on the 5 m urban grid
                (defaults to len(t_air), which must be >= canyon.nz_u). When > canyon.nz_u,
                roof fluxes for buildings terminating at canyon.z_max enter level canyon.nz_u.
        """
        N_can = self.canyon.nz_u
        dz_u = self.canyon.dz_u
        cp_u = 1004.0
        latent = 2.45e+06
        p0 = 1.0e5
        rcp_u = 287.0 / cp_u

        t_arr = np.asarray(t_air, dtype=float)
        q_arr = np.asarray(q_air, dtype=float)
        rho_arr = np.asarray(rho_air, dtype=float)
        N = len(t_arr) if n_levels is None else int(n_levels)

        def _fit_len(arr, default_val):
            a = np.asarray(arr, dtype=float)
            if len(a) >= N:
                return a[:N]
            out = np.full(N, a[-1] if len(a) > 0 else default_val, dtype=float)
            out[:len(a)] = a
            return out

        t_arr = _fit_len(t_arr, 293.0)
        q_arr = _fit_len(q_arr, 0.005)
        rho_arr = _fit_len(rho_arr, 1.2)
        u_arr = _fit_len(self._last_u_air if u_air is None else u_air, 0.0)
        v_arr = _fit_len(self._last_v_air if v_air is None else v_air, 0.0)
        p_arr = _fit_len(self._last_p_air if p_air is None else p_air, 101300.0)

        exner = (p_arr / p0) ** rcp_u
        pt_air = t_arr if self._last_is_potential_temp else (t_arr / exner)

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

        # Padded pb/ss/z arrays for N >= N_can
        pb_pad = np.zeros(N + 2, dtype=float)
        n_copy_pb = min(len(self.canyon.pb), N + 2)
        pb_pad[:n_copy_pb] = self.canyon.pb[:n_copy_pb]
        ss_pad = np.zeros(N + 2, dtype=float)
        n_copy_ss = min(len(self.canyon.ss), N + 2)
        ss_pad[:n_copy_ss] = self.canyon.ss[:n_copy_ss]
        z_pad = np.arange(N + 1, dtype=float) * dz_u

        vl = 1.0 - pb_pad[1:N + 1] * bs / (ws + bs)
        sf = np.zeros(N + 1, dtype=float)
        for iz in range(N + 1):
            sr = pb_pad[iz + 1] if iz < N else 0.0
            sf[iz] = (ws + (1.0 - sr) * bs) / (ws + bs)

        vett = np.sqrt(u_arr ** 2 + v_arr ** 2)
        hc_wall_out, hc_win_out = self._jurges_wall_hc(vett, rho_arr, cp_u, self._last_dt)
        cdrag = compute_cdrag(pb_pad, ws, bs, N)

        # --- 1. Vertical Surface Impacts ---
        for iz in range(min(N, N_can)):
            if pb_pad[iz + 1] <= 0.0:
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

                        if implicit_walls:
                            a_t[iz] += -(hc_eff_wall + hc_eff_win) * wall_t_factor
                            b_t[iz] += (hc_eff_wall * pt_w + hc_eff_win * pt_win) * wall_t_factor
                        else:
                            b_t[iz] += (
                                hc_eff_wall * (pt_w - pt_air[iz])
                                + hc_eff_win * (pt_win - pt_air[iz])
                            ) * wall_t_factor

                        ac_sens = ac_frac * b.sensible_ac[iz]
                        ac_lat = ac_frac * b.latent_ac[iz]
                        b_t[iz] += (ac_sens - b.hsvent[iz]) * ac_vent_t_factor
                        b_ac[iz] += ac_sens * ac_vent_t_factor
                        b_q[iz] += (ac_lat - b.hlvent[iz]) * ac_vent_q_factor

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

        if apply_frc_urb:
            frc = self.params["FRC_URB"]
            for arr in (a_t, b_t, b_ac, a_q, b_q, a_u, b_u, a_v, b_v, a_e, b_e):
                arr *= frc

        dl_u, dlg = interp_length(z_pad, ss_pad, ws, bs)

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

    def get_surface_diagnostics(self):
        """
        Computes Noah-LSM surface radiative and building energy diagnostics
        matching WRF's 'upward_rad' (module_sf_bep_bem.F:5218-5354) and
        building-aggregate AC metrics (lines 1061-1086).

        Sign conventions:
            - rs_abs >= 0: solar radiation absorbed by the urban canopy [W/m2]
            - rl_up > 0: upward longwave radiation leaving the urban canopy [W/m2]
            - grdflx_urb: net heat flux entering urban solid storage [W/m2] (+ = storage)
            - sf_ac_urb, lf_ac_urb, cm_ac_urb: urban plan-area AC rejection & electricity [W/m2]
        """
        sigma = 5.67e-08
        cp_u = 1004.0
        N = self.canyon.nz_u
        dz_u = self.canyon.dz_u
        ws = self.canyon.ws
        bs = self.canyon.building_width
        nd = self.canyon.nd

        albg = self.params["ALBG"]
        albw = self.params["ALBB"]
        albr = self.params["ALBR"]
        emg = self.params["EPSG"]
        emw = self.params["EPSB"]
        emr = self.params["EPSR"]
        pwin = self.params["PWIN"]
        albwin = self.buildings[0].albwin if self.buildings else 0.1426
        emwin = self.buildings[0].emwin if self.buildings else 0.9

        rs = self._last_swdown
        rld = self._last_glw
        vett = np.sqrt(self._last_u_air[:N] ** 2 + self._last_v_air[:N] ** 2)
        hc_wall_out, hc_win_out = self._jurges_wall_hc(vett, self._last_rho_air[:N], cp_u, self._last_dt)
        p0 = 1.0e5
        rcp_u = 287.0 / cp_u
        exner = (self._last_p_air[:N] / p0) ** rcp_u
        pt_air_diag = self._last_t_air[:N] if self._last_is_potential_temp else (self._last_t_air[:N] / exner)

        rs_abs = 0.0
        rl_net_down = 0.0  # rl_inc + rl_emit in WRF upward_rad
        grdflx_urb = 0.0   # positive = heat stored into solid urban fabric

        road_w = ws / (ws + bs)
        roof_w = bs / (ws + bs)

        for id_dir in range(nd):
            # 1. Road contribution
            tg = self.canyon.roads[id_dir].temp[-1]
            rsg = self._last_rsg_dir[id_dir]
            rlg = self._last_rlg_dir[id_dir]
            sfg = self._last_sfg[id_dir]
            lfg = self._last_lfg[id_dir]

            rs_abs += (1.0 - albg) * rsg * road_w / nd
            rl_net_down += (emg * rlg - emg * sigma * (tg ** 4)) * road_w / nd
            gfl_road = (1.0 - albg) * rsg + emg * rlg - emg * sigma * (tg ** 4) + sfg + lfg
            grdflx_urb += gfl_road * road_w / nd

            # 2. Roof contribution (across building height bins)
            for b_idx, (b, pct) in enumerate(zip(self.buildings, self.building_percentages)):
                tr = b.roof.temp[-1]
                sfr = self._last_sfr[b_idx]
                lfr = self._last_lfr[b_idx]
                w_r = pct * roof_w / nd
                rs_abs += (1.0 - albr) * rs * w_r
                rl_net_down += (emr * rld - emr * sigma * (tr ** 4)) * w_r
                gfl_roof = (1.0 - albr) * rs + emr * rld - emr * sigma * (tr ** 4) + sfr + lfr
                grdflx_urb += gfl_roof * w_r

            # 3. Wall & window contribution
            rsw_w, rsw_e = self._last_rsw_dir[id_dir]
            rlw_w, rlw_e = self._last_rlw_dir[id_dir]
            iori_w, iori_e = self._wall_indices_for_direction(id_dir)

            for iz in range(N):
                pb_val = self.canyon.pb[iz + 1]
                if pb_val <= 0.0:
                    continue
                # Building-weighted mean wall and window surface temps at level iz
                tw_w_sum = tw_e_sum = twin_w_sum = twin_e_sum = p_sum = 0.0
                for b, pct in zip(self.buildings, self.building_percentages):
                    if iz < b.nlev:
                        tw_w_sum += b.walls[iz][iori_w].temp[-1] * pct
                        tw_e_sum += b.walls[iz][iori_e].temp[-1] * pct
                        twin_w_sum += b.windows_temp[iori_w, iz] * pct
                        twin_e_sum += b.windows_temp[iori_e, iz] * pct
                        p_sum += pct
                if p_sum <= 0.0:
                    continue
                tw_w = tw_w_sum / p_sum
                tw_e = tw_e_sum / p_sum
                twin_w = twin_w_sum / p_sum
                twin_e = twin_e_sum / p_sum

                w_wall = dz_u * pb_val / ((ws + bs) * nd)
                rs_pair = rsw_w[iz] + rsw_e[iz]
                rl_pair = rlw_w[iz] + rlw_e[iz]

                rs_abs += ((1.0 - albw) * (1.0 - pwin) + (1.0 - albwin) * pwin) * rs_pair * w_wall

                lw_abs_wall = emw * (1.0 - pwin) * (rl_pair - sigma * (tw_w ** 4 + tw_e ** 4))
                lw_abs_win = emwin * pwin * (rl_pair - sigma * (twin_w ** 4 + twin_e ** 4))
                rl_net_down += (lw_abs_wall + lw_abs_win) * w_wall

                sfw_pair = hc_wall_out[0, iz] * ((pt_air_diag[iz] - tw_w / exner[iz]) + (pt_air_diag[iz] - tw_e / exner[iz]))
                sfwin_pair = hc_win_out[0, iz] * ((pt_air_diag[iz] - twin_w / exner[iz]) + (pt_air_diag[iz] - twin_e / exner[iz]))

                gfl_w = (1.0 - albw) * rs_pair + emw * rl_pair - emw * sigma * (tw_w ** 4 + tw_e ** 4) + sfw_pair
                gfl_win = (1.0 - albwin) * rs_pair + emwin * rl_pair - emwin * sigma * (twin_w ** 4 + twin_e ** 4) + sfwin_pair
                grdflx_urb += (gfl_w * (1.0 - pwin) + gfl_win * pwin) * w_wall

        emiss = (emg + emw + emr) / 3.0
        rl_up = max(rld - rl_net_down, 1.0)
        ts_urb = (rl_up / (emiss * sigma)) ** 0.25
        if rs > 1.0e-6:
            albedo_urb = float(np.clip(1.0 - rs_abs / rs, 0.0, 1.0))
        else:
            albedo_urb = float(road_w * albg + roof_w * albr)

        # Building-aggregate AC & indoor diagnostics (scaled per urban plan area matching b_ac)
        ac_frac = self.params["BLDAC_FRC"] * self.params["COOLED_FRC"]
        meso_urb_ac = 0.5 * ac_frac / ((ws + bs) * bs)
        sf_ac_urb = 0.0
        lf_ac_urb = 0.0
        cm_ac_urb = 0.0
        t_in_num = 0.0
        q_in_num = 0.0
        fl_wt_sum = 0.0

        for b, pct in zip(self.buildings, self.building_percentages):
            sf_ac_urb += meso_urb_ac * pct * float(np.sum(b.sensible_ac))
            lf_ac_urb += meso_urb_ac * pct * float(np.sum(b.latent_ac))
            cm_ac_urb += meso_urb_ac * pct * float(np.sum(b.electricity_ac))
            t_in_num += pct * float(np.mean(b.t_indoor))
            q_in_num += pct * float(np.mean(b.q_indoor))
            fl_wt_sum += pct

        t_indoor_mean = t_in_num / fl_wt_sum if fl_wt_sum > 0.0 else 293.0
        q_indoor_mean = q_in_num / fl_wt_sum if fl_wt_sum > 0.0 else 0.005

        return {
            "rs_abs": float(rs_abs),
            "albedo_urb": float(albedo_urb),
            "rl_up": float(rl_up),
            "emiss": float(emiss),
            "ts_urb": float(ts_urb),
            "grdflx_urb": float(grdflx_urb),
            "sf_ac_urb": float(sf_ac_urb),
            "lf_ac_urb": float(lf_ac_urb),
            "cm_ac_urb": float(cm_ac_urb),
            "t_indoor_mean": float(t_indoor_mean),
            "q_indoor_mean": float(q_indoor_mean),
        }

    def get_reduced_state(self):
        """
        Returns a compact 11-element physical summary state vector for reduced-state
        ML emulation and diagnostics:
            [T_road_skin, T_road_deep, T_roof_skin, T_roof_inner,
             T_wall_skin, T_wall_inner, T_win_mean,
             T_in_mean, q_in_mean, dg_mean, dgr_mean]
        """
        t_road_skin = float(np.mean([r.temp[-1] for r in self.canyon.roads]))
        t_road_deep = float(np.mean([r.temp[2] for r in self.canyon.roads]))
        dg_mean = float(np.mean(self.canyon.dg))

        t_roof_skin = t_roof_in = t_wall_skin = t_wall_in = t_win = 0.0
        t_in = q_in = dgr = 0.0
        p_sum = 0.0

        for b, pct in zip(self.buildings, self.building_percentages):
            t_roof_skin += pct * b.roof.temp[-1]
            t_roof_in += pct * b.roof.temp[0]
            w_out = np.mean([[w.temp[-1] for w in lvl] for lvl in b.walls])
            w_in = np.mean([[w.temp[0] for w in lvl] for lvl in b.walls])
            t_wall_skin += pct * float(w_out)
            t_wall_in += pct * float(w_in)
            t_win += pct * float(np.mean(b.windows_temp))
            t_in += pct * float(np.mean(b.t_indoor))
            q_in += pct * float(np.mean(b.q_indoor))
            dgr += pct * float(b.dgr)
            p_sum += pct

        if p_sum > 0.0:
            inv = 1.0 / p_sum
            t_roof_skin *= inv
            t_roof_in *= inv
            t_wall_skin *= inv
            t_wall_in *= inv
            t_win *= inv
            t_in *= inv
            q_in *= inv
            dgr *= inv

        return np.array([
            t_road_skin, t_road_deep, t_roof_skin, t_roof_in,
            t_wall_skin, t_wall_in, t_win, t_in, q_in, dg_mean, dgr,
        ], dtype=float)
