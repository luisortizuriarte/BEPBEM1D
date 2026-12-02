import numpy as np
from .thermal_layer import ThermalLayer


class Canyon:
    """
    Represents the street canyon (BEP). Manages street geometry, multi-direction
    orientations, sky/wall/ground view factors, shading projection, shortwave and
    longwave multi-reflection radiation budgets, and multi-layer road conduction.
    """

    def __init__(self, params, initial_temp=293.0, wrf_sw_compat=True):
        """
        Parameters:
            params (UrbanParameters): Geometry, thermal, and radiative parameters.
            initial_temp (float): Initial temperature of road layers [K].
            wrf_sw_compat (bool): If True (default), compute diffuse shortwave sky view
                factors at WRF icBEP's effective canyon top height (z_max + 2*dz_u = z_max + 10 m)
                so short_rad_dd matches WRF v4.7/v4.8 module_sf_bep_bem.F exactly.
        """
        self.params = params
        self.wrf_sw_compat = bool(wrf_sw_compat)
        self.ws = float(params["street_width"])
        self.building_width = float(params["building_width"])

        # Street canyon orientations [radians from North]
        self.street_directions = np.radians(np.array(params["street_directions"], dtype=float))
        self.nd = len(self.street_directions)

        # Statistical building height distribution (histogram)
        self.heights = np.array(params["building_heights"], dtype=float)
        pcts = np.array(params["building_percentages"], dtype=float)
        pct_sum = float(np.sum(pcts))
        self.percentages = pcts / pct_sum if pct_sum > 0.0 else pcts

        # Max building height and vertical urban grid (5.0 m resolution matching WRF BEP)
        self.z_max = float(np.max(self.heights))
        self.dz_u = 5.0
        self.nz_u = int(round(self.z_max / self.dz_u))
        self.z = np.arange(self.nz_u + 1, dtype=float) * self.dz_u

        # Statistical building height probabilities:
        # ss[jz]: probability that a building has height z[jz]
        # pb[jz]: probability that a building has height >= z[jz]
        self.ss = np.zeros(self.nz_u + 2, dtype=float)
        self.pb = np.zeros(self.nz_u + 2, dtype=float)

        for h, pct in zip(self.heights, self.percentages):
            lev_idx = int(round(h / self.dz_u))
            if 0 <= lev_idx <= self.nz_u:
                self.ss[lev_idx] += pct

        self.pb[0] = 1.0
        for i in range(1, self.nz_u + 2):
            self.pb[i] = max(0.0, self.pb[i - 1] - self.ss[i - 1])

        # Initialize Road Thermal Layers (one per street direction)
        # Index 0 is deep soil boundary (0.20 m, fixed TGLEND); index N-1 is exposed road surface (0.0025 m),
        # matching WRF dzg_u in module_sf_bep_bem.F:2382.
        dzgrd = np.array([0.20, 0.12, 0.08, 0.05, 0.03, 0.02, 0.02, 0.01, 0.005, 0.0025], dtype=float)
        csgrd = np.full(10, params["CAPG"], dtype=float)
        kgrd = np.full(11, params["AKSG"], dtype=float)
        self.roads = [
            ThermalLayer(dzgrd, csgrd, kgrd, initial_temp, boundary_type=2, boundary_temp=params["TGLEND"])
            for _ in range(self.nd)
        ]

        # Road surface water film depth [mm] per street direction (WRF dgmax = 1.0 mm)
        self.dgmax = 1.0
        self.dg = np.zeros(self.nd, dtype=float)

        # Precompute 2D canyon view factors (dxy = 100 km infinite street matching WRF strd_u)
        self.fww = None
        self.fwg = None
        self.fgw = None
        self.fsw = None
        self.fws = None
        self.fsg = None
        self.precompute_view_factors(dxy=100000.0)

    @property
    def road(self):
        """Primary road ThermalLayer (street direction index 0) for backward compatibility."""
        return self.roads[0]

    @road.setter
    def road(self, value):
        self.roads[0] = value

    def precompute_view_factors(self, dxy=100000.0):
        """
        Precomputes the 2D view factors between walls, ground, and sky in the canyon.
        Matches 'view_factors', 'fprls', and 'fnrms' in module_sf_bep_bem.F:4826-5049.
        """
        from .radiation_helper import fprls, fnrms

        N = self.nz_u
        self.fww = np.zeros((N, N), dtype=float)
        self.fwg = np.zeros(N, dtype=float)
        self.fgw = np.zeros(N, dtype=float)
        self.fsw = np.zeros(N, dtype=float)
        self.fws = np.zeros(N, dtype=float)

        hut = self.z[N]
        ws = self.ws

        # 1. Wall to Wall (fww[iz, jz]: flux from wall iz to wall jz per unit area of wall jz)
        for jz in range(N):
            for iz in range(N):
                f123 = fprls(dxy, abs(self.z[jz + 1] - self.z[iz]), ws)
                f23 = fprls(dxy, abs(self.z[jz + 1] - self.z[iz + 1]), ws)
                f12 = fprls(dxy, abs(self.z[jz] - self.z[iz]), ws)
                f2 = fprls(dxy, abs(self.z[jz] - self.z[iz + 1]), ws)

                a1 = dxy * abs(self.z[iz + 1] - self.z[iz])
                a2 = dxy * abs(self.z[jz] - self.z[iz + 1])
                a3 = dxy * abs(self.z[jz + 1] - self.z[jz])
                a123 = dxy * abs(self.z[jz + 1] - self.z[iz])
                a12 = dxy * abs(self.z[jz] - self.z[iz])
                a23 = dxy * abs(self.z[jz + 1] - self.z[iz + 1])

                ftot = 0.5 * (a123 * f123 - a23 * f23 - a12 * f12 + a2 * f2) / a1
                self.fww[iz, jz] = ftot * a1 / a3

        # 2. Ground to Wall (fgw) and Sky to Wall (fsw)
        a_ground = ws * dxy
        for jz in range(N):
            a_wall = (self.z[jz + 1] - self.z[jz]) * dxy

            # Ground to wall (WRF line 4907-4920; exact reciprocity: fgw * dz == fwg * ws)
            f12 = fnrms(self.z[jz + 1], dxy, ws)
            f1 = fnrms(self.z[jz], dxy, ws)
            self.fgw[jz] = (f12 - f1) * a_ground / a_wall

            # Sky to wall (WRF line 4924-4937)
            f12_sky = fnrms(hut - self.z[jz], dxy, ws)
            f1_sky = fnrms(hut - self.z[jz + 1], dxy, ws)
            self.fsw[jz] = (f12_sky - f1_sky) * a_ground / a_wall

        # 3. Wall to Sky (fws) and Wall to Ground (fwg)
        for iz in range(N):
            # Wall to sky (WRF line 4943-4952)
            f12 = fnrms(ws, dxy, hut - self.z[iz])
            f1 = fnrms(ws, dxy, hut - self.z[iz + 1])
            a2 = (hut - self.z[iz + 1]) * dxy
            a12 = (hut - self.z[iz]) * dxy
            self.fws[iz] = (a12 * f12 - a2 * f1) / a_ground

            # Wall to ground (WRF line 4962-4975)
            f12_g = fnrms(ws, dxy, self.z[iz + 1])
            f1_g = fnrms(ws, dxy, self.z[iz])
            a2_g = self.z[iz] * dxy
            a12_g = self.z[iz + 1] * dxy
            self.fwg[iz] = (a12_g * f12_g - a2_g * f1_g) / a_ground

        # 4. Sky to Ground (fsg)
        self.fsg = fprls(dxy, ws, hut)

        # 5. WRF icBEP-compatible diffuse SW sky view factors at hut_wrf = z_max + 2*dz_u.
        # In WRF module_sf_bep_bem.F, icBEP sets nz_u = int(hbmax/5) + 2 so hut = z_max + 10 m,
        # and short_rad_dd omits (1 - pb)*swddif for the empty air layers above roofs (whereas
        # long_rad includes (1 - pb)*glw, making long_rad invariant to those empty layers).
        hut_wrf = hut + 2.0 * self.dz_u
        self.fsw_wrf = np.zeros(N, dtype=float)
        for jz in range(N):
            a_wall = (self.z[jz + 1] - self.z[jz]) * dxy
            f12_sky_w = fnrms(hut_wrf - self.z[jz], dxy, ws)
            f1_sky_w = fnrms(hut_wrf - self.z[jz + 1], dxy, ws)
            self.fsw_wrf[jz] = (f12_sky_w - f1_sky_w) * a_ground / a_wall
        self.fsg_wrf = fprls(dxy, ws, hut_wrf)

    def calculate_shadowing(self, solar_zenith, solar_azimuth, canyon_direction, r_short):
        """
        Computes direct shortwave solar radiation reaching canyon road and walls.
        Matches 'shadow_mas' and 'shade_wall' in module_sf_bep_bem.F:3205-3389.

        Parameters:
            solar_zenith (float): Solar zenith angle [radians] (0 = overhead, pi/2 = horizon).
            solar_azimuth (float): Solar azimuth angle [radians].
            canyon_direction (float): Canyon street orientation [radians].
            r_short (float): Downward direct shortwave radiation on horizontal surface [W/m2].

        Returns:
            rsw_west (ndarray): Direct shortwave reaching side-1 (West) wall [W/m2], shape (nz_u,).
            rsw_east (ndarray): Direct shortwave reaching side-2 (East) wall [W/m2], shape (nz_u,).
            rs_road (float): Direct shortwave reaching street road [W/m2].
        """
        N = self.nz_u
        rsw_west = np.zeros(N, dtype=float)
        rsw_east = np.zeros(N, dtype=float)
        rs_road = 0.0

        # Nighttime or sun at/below horizon (matching WRF: swddir == 0 or sin(zr) == 1)
        if r_short <= 0.0 or solar_zenith >= 0.5 * np.pi - 1.0e-10 or np.cos(solar_zenith) <= 1.0e-10:
            return rsw_west, rsw_east, rs_road

        # Overhead sun (solar_zenith == 0): full unshaded direct beam hits road, zero on vertical walls
        if abs(np.sin(solar_zenith)) < 1.0e-10:
            return rsw_west, rsw_east, float(r_short)

        bbb = solar_azimuth
        aae = bbb - canyon_direction
        aaw = bbb - canyon_direction + np.pi
        tan_z = np.tan(solar_zenith)

        # Shade on walls
        for iz in range(N):
            if self.pb[iz + 1] > 0.0:
                for jz in range(N):
                    if self.ss[jz + 1] <= 0.0:
                        continue
                    hu = self.z[jz + 1]

                    # Side-1 (West) wall shadow projection
                    if abs(np.sin(aae)) > 1.0e-10:
                        x1 = min((hu - self.z[iz]) * tan_z, max(0.0, self.ws / np.sin(aae)))
                        x2 = max((hu - self.z[iz + 1]) * tan_z, 0.0)
                        rd = max(0.0, np.sin(aae) * max(0.0, x1 - x2) / self.dz_u)
                        rsw_west[iz] += r_short * rd * self.ss[jz + 1] / self.pb[iz + 1]

                    # Side-2 (East) wall shadow projection
                    if abs(np.sin(aaw)) > 1.0e-10:
                        x1 = min((hu - self.z[iz]) * tan_z, max(0.0, self.ws / np.sin(aaw)))
                        x2 = max((hu - self.z[iz + 1]) * tan_z, 0.0)
                        rd = max(0.0, np.sin(aaw) * max(0.0, x1 - x2) / self.dz_u)
                        rsw_east[iz] += r_short * rd * self.ss[jz + 1] / self.pb[iz + 1]

        # Shade on road ground
        if abs(np.sin(aae)) > 1.0e-10:
            wsd = abs(self.ws / np.sin(aae))
            for jz in range(N):
                if self.ss[jz + 1] <= 0.0:
                    continue
                hu = self.z[jz + 1]
                rd = max(0.0, wsd - hu * tan_z)
                rs_road += r_short * rd * self.ss[jz + 1] / wsd
        else:
            # Sun aligned along canyon axis: entire road illuminated
            rs_road = float(r_short)

        return rsw_west, rsw_east, rs_road

    def solve_radiation_reflections(self, swdown, glw, rsw_west_init, rsw_east_init,
                                    rs_road_init, t_road_surf, twall_west_surf,
                                    twall_east_surf, swddif=0.0, twin_west_surf=None,
                                    twin_east_surf=None, pwin=None, emwin=None, albwin=None):
        """
        Solves for final (multi-reflection) shortwave and longwave radiation inside the canyon.
        Matches 'short_rad_dd' and 'long_rad' in module_sf_bep_bem.F:3394-3663.

        Parameters:
            swdown (float): Total downward shortwave radiation [W/m2] (retained for API compatibility).
            glw (float): Downward atmospheric longwave radiation [W/m2].
            rsw_west_init (ndarray): Direct solar on side-1 (West) wall [W/m2], shape (nz_u,).
            rsw_east_init (ndarray): Direct solar on side-2 (East) wall [W/m2], shape (nz_u,).
            rs_road_init (float): Direct solar on road [W/m2].
            t_road_surf (float): Road surface temperature [K].
            twall_west_surf (ndarray): Side-1 (West) wall outer temperatures [K], shape (nz_u,).
            twall_east_surf (ndarray): Side-2 (East) wall outer temperatures [K], shape (nz_u,).
            swddif (float): Downward diffuse shortwave radiation [W/m2].
            twin_west_surf (ndarray, optional): Side-1 window temperatures [K], shape (nz_u,).
            twin_east_surf (ndarray, optional): Side-2 window temperatures [K], shape (nz_u,).
            pwin (float, optional): Window-to-wall area fraction.
            emwin (float, optional): Window emissivity (default 0.9).
            albwin (float, optional): Window shortwave albedo.

        Returns:
            rsw_west, rsw_east, rsg, rlw_west, rlw_east, rlg
        """
        N = self.nz_u
        M = 2 * N + 1
        sigma = 5.67e-08

        albw = self.params["ALBB"]
        albg = self.params["ALBG"]
        emw = self.params["EPSB"]
        emg = self.params["EPSG"]

        # Effective wall+window albedo for shortwave reflections (WRF modif_rad line 2313)
        if pwin is not None and albwin is not None:
            albw_eff = (1.0 - pwin) * albw + pwin * albwin
        else:
            albw_eff = albw

        # --- 1. Shortwave Reflections (WRF short_rad_dd) ---
        fsw_sw = self.fsw_wrf if self.wrf_sw_compat else self.fsw
        fsg_sw = self.fsg_wrf if self.wrf_sw_compat else self.fsg

        A_sw = np.zeros((M, M), dtype=float)
        B_sw = np.zeros(M, dtype=float)

        # Side-1 (West) wall rows (0 .. N-1)
        for i in range(N):
            A_sw[i, i] = 1.0
            for j in range(N):
                A_sw[i, N + j] = -albw_eff * self.fww[j, i] * self.pb[j + 1]
            A_sw[i, 2 * N] = -albg * self.fgw[i]
            B_sw[i] = rsw_west_init[i] + fsw_sw[i] * swddif

        # Side-2 (East) wall rows (N .. 2N-1)
        for i in range(N, 2 * N):
            idx = i - N
            A_sw[i, i] = 1.0
            for j in range(N):
                A_sw[i, j] = -albw_eff * self.fww[j, idx] * self.pb[j + 1]
            A_sw[i, 2 * N] = -albg * self.fgw[idx]
            B_sw[i] = rsw_east_init[idx] + fsw_sw[idx] * swddif

        # Ground row (2N)
        for j in range(N):
            A_sw[2 * N, j] = -albw_eff * self.fwg[j] * self.pb[j + 1]
            A_sw[2 * N, N + j] = -albw_eff * self.fwg[j] * self.pb[j + 1]
        A_sw[2 * N, 2 * N] = 1.0
        B_sw[2 * N] = rs_road_init + fsg_sw * swddif

        final_sw = np.linalg.solve(A_sw, B_sw)
        rsw_west = final_sw[0:N]
        rsw_east = final_sw[N:2 * N]
        rsg = float(final_sw[2 * N])

        # --- 2. Longwave Reflections (WRF long_rad with windows) ---
        if twin_west_surf is not None and twin_east_surf is not None:
            pwin_lw = self.params["PWIN"] if pwin is None else pwin
            emwin_lw = 0.9 if emwin is None else emwin
            tw_w_win = twin_west_surf
            tw_e_win = twin_east_surf
        else:
            pwin_lw = 0.0
            emwin_lw = emw
            tw_w_win = twall_west_surf
            tw_e_win = twall_east_surf

        em_wall_eff = emw * (1.0 - pwin_lw) + emwin_lw * pwin_lw

        A_lw = np.zeros((M, M), dtype=float)
        B_lw = np.zeros(M, dtype=float)

        # Side-1 (West) wall rows
        for i in range(N):
            A_lw[i, i] = 1.0
            for j in range(N):
                A_lw[i, N + j] = -(1.0 - em_wall_eff) * self.fww[j, i] * self.pb[j + 1]
            A_lw[i, 2 * N] = -(1.0 - emg) * self.fgw[i]

            B_lw[i] = self.fsw[i] * glw + emg * self.fgw[i] * sigma * (t_road_surf ** 4)
            for j in range(N):
                emit_e = emw * (1.0 - pwin_lw) * (twall_east_surf[j] ** 4) + \
                         emwin_lw * pwin_lw * (tw_e_win[j] ** 4)
                B_lw[i] += self.pb[j + 1] * sigma * self.fww[j, i] * emit_e + \
                           self.fww[j, i] * glw * (1.0 - self.pb[j + 1])

        # Side-2 (East) wall rows
        for i in range(N, 2 * N):
            idx = i - N
            A_lw[i, i] = 1.0
            for j in range(N):
                A_lw[i, j] = -(1.0 - em_wall_eff) * self.fww[j, idx] * self.pb[j + 1]
            A_lw[i, 2 * N] = -(1.0 - emg) * self.fgw[idx]

            B_lw[i] = self.fsw[idx] * glw + emg * self.fgw[idx] * sigma * (t_road_surf ** 4)
            for j in range(N):
                emit_w = emw * (1.0 - pwin_lw) * (twall_west_surf[j] ** 4) + \
                         emwin_lw * pwin_lw * (tw_w_win[j] ** 4)
                B_lw[i] += self.pb[j + 1] * sigma * self.fww[j, idx] * emit_w + \
                           self.fww[j, idx] * glw * (1.0 - self.pb[j + 1])

        # Ground row
        for j in range(N):
            A_lw[2 * N, j] = -(1.0 - em_wall_eff) * self.fwg[j] * self.pb[j + 1]
            A_lw[2 * N, N + j] = -(1.0 - em_wall_eff) * self.fwg[j] * self.pb[j + 1]
        A_lw[2 * N, 2 * N] = 1.0

        B_lw[2 * N] = self.fsg * glw
        for j in range(N):
            emit_both = (
                emw * (1.0 - pwin_lw) * (twall_west_surf[j] ** 4 + twall_east_surf[j] ** 4)
                + emwin_lw * pwin_lw * (tw_w_win[j] ** 4 + tw_e_win[j] ** 4)
            )
            B_lw[2 * N] += sigma * self.fwg[j] * self.pb[j + 1] * emit_both + \
                           2.0 * self.fwg[j] * (1.0 - self.pb[j + 1]) * glw

        final_lw = np.linalg.solve(A_lw, B_lw)
        rlw_west = final_lw[0:N]
        rlw_east = final_lw[N:2 * N]
        rlg = float(final_lw[2 * N])

        return rsw_west, rsw_east, rsg, rlw_west, rlw_east, rlg

    def step_road(self, dt, flux_surface, swdown, glw, dir_idx=0, latent_flux=0.0, h_surface=0.0):
        """
        Steps the road ground surface conduction for street direction `dir_idx`.
        """
        albg = self.params["ALBG"]
        epsg = self.params["EPSG"]

        self.roads[dir_idx].solve_conduction_diffusivity(
            dt=dt,
            flux_surface=flux_surface,
            alb=albg,
            rs=swdown,
            em=epsg,
            rl=glw,
            latent_flux=latent_flux,
            h_surface=h_surface,
        )
        return self.roads[dir_idx].temp
