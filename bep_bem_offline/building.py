import numpy as np
from .thermal_layer import ThermalLayer
from .radiation_helper import (
    compute_window_albedo,
    solve_interior_shortwave,
    solve_interior_longwave,
)


class Building:
    """
    Represents a multi-story building model (BEM) to compute the indoor energy budget,
    envelope thermal conduction, ventilation fluxes, and HVAC loads.
    """

    def __init__(self, nlev, params, dzlev=5.0, initial_temp=293.0, initial_humidity=0.005):
        """
        Parameters:
            nlev (int): Number of levels (floors).
            params (UrbanParameters): Building geometry, thermal, and HVAC settings.
            dzlev (float): Height of each floor [m] (default matches dz_u in WRF BEP: 5.0 m).
            initial_temp (float): Initial temperature of all material layers and indoor air [K].
            initial_humidity (float): Initial specific humidity of indoor air [kg/kg].
        """
        self.nlev = nlev
        self.params = params

        # Dimensions (square footprint B x B matching WRF BEM)
        self.bw = float(params["building_width"])
        self.bl = float(params["building_width"])
        self.dzlev = float(dzlev)
        self.floor_area = self.bw * self.bl

        # 1. Thermal Materials (graded layer grids matching WRF module_sf_bep_bem.F:1987-1990)
        # Walls: index 0 = indoor face (2 cm), index 9 = exterior surface skin (2.5 mm)
        dzwal = np.array([0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.01, 0.005, 0.0025], dtype=float)
        cswal = np.full(10, params["CAPB"], dtype=float)
        kwal = np.full(11, params["AKSB"], dtype=float)

        self.walls = []
        for _ in range(nlev):
            level_walls = [ThermalLayer(dzwal, cswal, kwal, initial_temp) for _ in range(4)]
            self.walls.append(level_walls)

        # Windows: single 6 mm glass node per orientation and floor (Karlsson-Roos albedo ~0.1426)
        self.thickwin = 0.006
        self.cswin = 2.268e06
        self.albwin = compute_window_albedo()
        self.emwin = 0.9
        self.windows_temp = np.full((4, nlev), initial_temp, dtype=float)

        # Roof: index 0 = top-floor ceiling (2 cm), index 9 = exterior roof surface (2.5 mm)
        dzrof = np.array([0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.01, 0.005, 0.0025], dtype=float)
        csrof = np.full(10, params["CAPR"], dtype=float)
        krof = np.full(11, params["AKSR"], dtype=float)
        self.roof = ThermalLayer(dzrof, csrof, krof, initial_temp)

        # Roof surface water film depth [mm] (WRF drmax = 1.0 mm)
        self.drmax = 1.0
        self.dgr = 0.0

        # Ground below building: index 0 = deep soil boundary (0.20 m, fixed TGLEND),
        # index 9 = floor-0 ground surface (2.5 mm), matching WRF dzgb.
        dzgrd = np.array([0.20, 0.12, 0.08, 0.05, 0.03, 0.02, 0.02, 0.01, 0.005, 0.0025], dtype=float)
        csgrd = np.full(10, params["CAPG"], dtype=float)
        kgrd = np.full(11, params["AKSG"], dtype=float)
        self.ground = ThermalLayer(
            dzgrd, csgrd, kgrd, initial_temp,
            boundary_type=2, boundary_temp=params["TGLEND"],
        )

        # Intermediate Floors (between stories): nlev - 1 concrete slabs (20 cm, 10 x 2 cm)
        dzflo = np.full(10, 0.02, dtype=float)
        csflo = np.full(10, params["CAPB"], dtype=float)
        kflo = np.full(11, params["AKSB"], dtype=float)
        self.floors = [ThermalLayer(dzflo, csflo, kflo, initial_temp) for _ in range(nlev - 1)]

        # 2. Indoor Air States
        self.t_indoor = np.full(nlev, initial_temp, dtype=float)
        self.q_indoor = np.full(nlev, initial_humidity, dtype=float)

        # Indoor convective heat transfer coefficients (J.A. Clarke / WRF hsinsflux)
        self.hc_wall_in = 5.678 * 1.09  # indoor rough wall/floor/ceiling
        self.hc_win_in = 5.678 * 0.99   # indoor smooth window

        # 3. HVAC & Ventilation Output States [W per floor]
        self.sensible_ac = np.zeros(nlev, dtype=float)
        self.latent_ac = np.zeros(nlev, dtype=float)
        self.electricity_ac = np.zeros(nlev, dtype=float)
        self.hsvent = np.zeros(nlev, dtype=float)
        self.hlvent = np.zeros(nlev, dtype=float)

        # 4. Enclosure Surface Areas [m2] matching WRF surwal(6): 4 vertical walls + floor + ceiling
        self.surwal = np.array([
            self.bw * self.dzlev,
            self.bw * self.dzlev,
            self.bl * self.dzlev,
            self.bl * self.dzlev,
            self.bw * self.bl,
            self.bw * self.bl,
        ], dtype=float)
        self.surfloor = self.bw * self.bl
        self.surroof = self.bw * self.bl

    def _is_hvac_active(self, hour):
        """
        Checks whether HVAC is active at `hour`, supporting both daytime
        (TIME_ON <= TIME_OFF) and overnight wrap-around (TIME_ON > TIME_OFF) schedules.
        """
        if self.params["SW_COND"] != 1:
            return False
        t_on = float(self.params["TIME_ON"])
        t_off = float(self.params["TIME_OFF"])
        hr = float(hour) % 24.0
        if t_on <= t_off:
            return (t_on <= hr <= t_off) or (t_off >= 24.0 and hr >= t_on)
        return (hr >= t_on) or (hr <= t_off)

    def calculate_internal_loads(self, hour):
        """
        Computes internal occupant and equipment sensible/latent heat gains [W].
        Matches 'fluxeqocc', 'phirat', and 'phiequ' in module_sf_bem.F.
        """
        perflo = self.params["PERFLO"]
        hsesf = self.params["HSEQUIP_SCALE_FACTOR"]
        hsequip = self.params["HSEQUIP"]

        hr_idx = int(hour) % 24

        hsocc = 160.0              # sensible occupant heat output [W/person]
        hlocc = 1.96e6 / 86400.0   # latent occupant heat output [W/person]
        rocc = 1.0                 # constant occupancy ratio matching WRF phirat

        hsequ = hsequip[hr_idx] * hsesf

        hs_eqocc = self.floor_area * rocc * perflo * hsocc + self.floor_area * hsequ
        hl_eqocc = self.floor_area * rocc * perflo * hlocc

        return hs_eqocc, hl_eqocc

    def step(self, dt, hour, t_outdoor, q_outdoor, rho_outdoor, p_outdoor,
             rswal_ext, rlwal_ext, rsrof_ext, rlrof_ext, hc_wall_out, hc_win_out,
             hc_roof_out, t_roof_outdoor=None, latent_roof_flux=0.0):
        """
        Steps the BEM building indoor temperature, humidity, and envelope
        temperatures forward by dt.

        Parameters:
            dt (float): Time step [s].
            hour (float): Local hour of the day [0-24].
            t_outdoor (ndarray): Canyon air temperature at each floor level [K], shape (nlev,).
            q_outdoor (ndarray): Canyon air specific humidity [kg/kg], shape (nlev,).
            rho_outdoor (ndarray): Canyon air density [kg/m3], shape (nlev,).
            p_outdoor (ndarray): Air pressure at each floor level [Pa], shape (nlev,).
            rswal_ext (ndarray): Incident solar radiation on outer walls [W/m2], shape (4, nlev).
            rlwal_ext (ndarray): Incident longwave radiation on outer walls [W/m2], shape (4, nlev).
            rsrof_ext (float): Incident solar radiation on roof [W/m2].
            rlrof_ext (float): Incident longwave radiation on roof [W/m2].
            hc_wall_out (ndarray): Outer wall convective coeff [W/(m2.K)], shape (4, nlev).
            hc_win_out (ndarray): Outer window convective coeff [W/(m2.K)], shape (4, nlev).
            hc_roof_out (float): Outer roof convective coeff [W/(m2.K)].
            t_roof_outdoor (float, optional): Air temperature above roof [K] (defaults to t_outdoor[-1]).
            latent_roof_flux (float, optional): Evaporative latent heat flux entering roof [W/m2].
        """
        sigma = 5.67e-08
        latent = 2.45e+06
        cp_u = 1004.0

        pwin = self.params["PWIN"]
        albwin = self.albwin
        albwal = self.params["ALBB"]
        emwin = self.emwin
        emwal = self.params["EPSB"]
        albins = 0.3
        emins = 0.9

        nhourday = hour
        hvac_on = self._is_hvac_active(nhourday)
        t_roof_air = t_outdoor[-1] if t_roof_outdoor is None else t_roof_outdoor

        # 2D arrays to hold per-level internal radiative and convective fluxes (6 surfaces x nlev)
        hrwalins = np.zeros((6, self.nlev), dtype=float)
        hrwinins = np.zeros((4, self.nlev), dtype=float)
        hswalins = np.zeros((6, self.nlev), dtype=float)
        hswinins = np.zeros((4, self.nlev), dtype=float)

        # Snapshot initial roof/ground/floor interior temperatures for consistent boundary solving
        twal_int_all = np.zeros((6, self.nlev), dtype=float)

        for ilev in range(self.nlev):
            # --- 1. Interior Radiative Fields ---
            twal_int = np.zeros(6, dtype=float)
            for iori in range(4):
                twal_int[iori] = self.walls[ilev][iori].temp[0]

            if self.nlev == 1:
                twal_int[4] = self.ground.temp[-1]
                twal_int[5] = self.roof.temp[0]
            else:
                if ilev == 0:
                    twal_int[4] = self.ground.temp[-1]
                    twal_int[5] = self.floors[ilev].temp[0]
                elif ilev == self.nlev - 1:
                    twal_int[4] = self.floors[ilev - 1].temp[-1]
                    twal_int[5] = self.roof.temp[0]
                else:
                    twal_int[4] = self.floors[ilev - 1].temp[-1]
                    twal_int[5] = self.floors[ilev].temp[0]

            twal_int_all[:, ilev] = twal_int
            twin_lev = self.windows_temp[:, ilev].copy()

            rsint = solve_interior_shortwave(
                albwin, albins, pwin, rswal_ext[:, ilev], self.surwal, self.bw, self.bl, self.dzlev
            )
            rlint = solve_interior_longwave(
                emins, emwin, sigma, twal_int, twin_lev, pwin, self.bw, self.bl, self.dzlev
            )

            for i in range(6):
                hrwalins[i, ilev] = (1.0 - albins) * rsint[i] + emins * rlint[i] - emins * sigma * (twal_int[i] ** 4)

            hrwinins[:, ilev] = emwin * rlint[0:4] - emwin * sigma * (twin_lev ** 4)

            # --- 2. Indoor Convective Heat Fluxes (positive = room air -> surface) ---
            hswalins[:, ilev] = self.hc_wall_in * (self.t_indoor[ilev] - twal_int)
            hswinins[:, ilev] = self.hc_win_in * (self.t_indoor[ilev] - twin_lev)

            # --- 3. Net Envelope Heat Gain to Indoor Air (WRF fluxcond) ---
            hscond = 0.0
            for iori in range(4):
                hscond += (
                    self.surwal[iori] * (1.0 - pwin) * hswalins[iori, ilev]
                    + self.surwal[iori] * pwin * hswinins[iori, ilev]
                )
            hscond += self.surwal[4] * hswalins[4, ilev] + self.surwal[5] * hswalins[5, ilev]
            hscond *= -1.0

            # --- 4. Natural Ventilation (WRF fluxvent with moist air properties) ---
            vol_room = self.floor_area * self.dzlev
            humdry = self.q_indoor[ilev] / max(1.0 - self.q_indoor[ilev], 1.0e-6)
            rho_indoor = p_outdoor[ilev] / (287.0 * (1.0 + 0.61 * humdry) * self.t_indoor[ilev])
            cp_indoor = cp_u * (1.0 + 0.84 * humdry)

            self.hsvent[ilev] = (
                (1.0 - self.params["BETA"]) * cp_indoor * rho_indoor * (vol_room / 3600.0)
                * (t_outdoor[ilev] - self.t_indoor[ilev])
            )
            self.hlvent[ilev] = (
                (1.0 - self.params["BETA"]) * latent * rho_indoor * (vol_room / 3600.0)
                * (q_outdoor[ilev] - self.q_indoor[ilev])
            )

            # --- 5. Internal Loads (Occupants & Equipment) ---
            hseqocc, hleqocc = self.calculate_internal_loads(nhourday)

            # --- 6. Total Unconditioned Room Loads ---
            hslev = hseqocc + self.hsvent[ilev] + hscond
            hllev = hleqocc + self.hlvent[ilev]

            # --- 7. HVAC Regulation (Semi-Implicit Linearized Backward Euler + Rate-Capped Thermostat) ---
            # Linearizing indoor convective + ventilation damping (Qb_eff = Qb + dt * k_in) guarantees
            # unconditional stability at dt = 300 s even for narrow buildings (bw ~ 2-5 m) without
            # altering steady-state or fine-dt (1.6 s WRF) indoor thermodynamics.
            Qb = cp_indoor * rho_indoor * vol_room
            Ql = latent * rho_indoor * vol_room
            k_cond_in = (
                float(np.sum(self.surwal[0:4])) * ((1.0 - pwin) * self.hc_wall_in + pwin * self.hc_win_in)
                + (self.surwal[4] + self.surwal[5]) * self.hc_wall_in
            )
            k_vent_t = (1.0 - self.params["BETA"]) * cp_indoor * rho_indoor * (vol_room / 3600.0)
            k_vent_q = (1.0 - self.params["BETA"]) * latent * rho_indoor * (vol_room / 3600.0)
            Qb_eff = Qb + dt * (k_cond_in + k_vent_t)
            Ql_eff = Ql + dt * k_vent_q
            temp_rat = 0.001   # max active heating/cooling ramp rate [K/s]
            hum_rat = 1.0e-06  # max active drying/moistening ramp rate [kg/(kg.s)]

            hsneed = 0.0
            hlneed = 0.0

            if hvac_on:
                # Thermostat regulation
                t_hyp = self.t_indoor[ilev] + (dt / Qb_eff) * hslev
                t_hi = self.params["TARGTEMP"] + self.params["GAPTEMP"]
                t_lo = self.params["TARGTEMP"] - self.params["GAPTEMP"]

                if t_hyp > t_hi:
                    # Cooling needed to keep temperature <= t_hi
                    hsneed = hslev - (Qb_eff / dt) * (t_hi - self.t_indoor[ilev])
                    # Only cap downward ramp rate when actively cooling from above t_hi
                    if self.t_indoor[ilev] > t_hi and (self.t_indoor[ilev] - t_hi) / dt > temp_rat:
                        hsneed = hslev + temp_rat * Qb_eff
                elif t_hyp < t_lo:
                    # Heating needed to keep temperature >= t_lo
                    hsneed = hslev - (Qb_eff / dt) * (t_lo - self.t_indoor[ilev])
                    # Only cap upward ramp rate when actively heating from below t_lo
                    if self.t_indoor[ilev] < t_lo and (t_lo - self.t_indoor[ilev]) / dt > temp_rat:
                        hsneed = hslev - temp_rat * Qb_eff

                # Humidistat regulation
                q_hyp = self.q_indoor[ilev] + (dt / Ql_eff) * hllev
                q_hi = self.params["TARGHUM"] + self.params["GAPHUM"]
                q_lo = self.params["TARGHUM"] - self.params["GAPHUM"]

                if q_hyp > q_hi:
                    hlneed = hllev - (Ql_eff / dt) * (q_hi - self.q_indoor[ilev])
                    if self.q_indoor[ilev] > q_hi and (self.q_indoor[ilev] - q_hi) / dt > hum_rat:
                        hlneed = hllev + hum_rat * Ql_eff
                elif q_hyp < q_lo:
                    hlneed = hllev - (Ql_eff / dt) * (q_lo - self.q_indoor[ilev])
                    if self.q_indoor[ilev] < q_lo and (q_lo - self.q_indoor[ilev]) / dt > hum_rat:
                        hlneed = hllev - hum_rat * Ql_eff

            # --- 8. HVAC Performance & Atmospheric Rejection (WRF air_cond BEFORE state update) ---
            # Matching WRF module_sf_bem.F:806-812 & 2286-2309: dehumidification occurs only
            # during active cooling (hsneed > 0); otherwise hlneed is zeroed before updating q_indoor.
            hsout = 0.0
            hlout = 0.0
            consump = 0.0
            cop = self.params["COP"]

            if hsneed > 0.0:  # Cooling
                consump = (1.0 / cop) * (abs(hsneed) + abs(hlneed))
                hsout = consump + hsneed
                hlout = hlneed
            elif hsneed < 0.0:  # Heating
                hlneed = 0.0
                hlout = 0.0
                consump = (1.0 / cop) * abs(hsneed)
                hsout = 0.0
            else:  # Deadband / OFF
                hlneed = 0.0
                hsout = 0.0
                hlout = 0.0
                consump = 0.0

            self.sensible_ac[ilev] = hsout
            self.latent_ac[ilev] = hlout
            self.electricity_ac[ilev] = consump

            # Update indoor air state variables
            self.t_indoor[ilev] += (dt / Qb_eff) * (hslev - hsneed)
            self.q_indoor[ilev] = max(0.0, self.q_indoor[ilev] + (dt / Ql_eff) * (hllev - hlneed))

            # --- 9. Solve Vertical Envelope Conduction (Walls & Windows) ---
            # A. Walls (with linearized implicit surface damping for stability on 2.5 mm exterior skin)
            for iori in range(4):
                t_w_in = twal_int[iori]
                t_w_out = self.walls[ilev][iori].temp[-1]

                flux_outer = (
                    hc_wall_out[iori, ilev] * (t_outdoor[ilev] - t_w_out)
                    + (1.0 - albwal) * rswal_ext[iori, ilev]
                    + emwal * rlwal_ext[iori, ilev]
                    - emwal * sigma * (t_w_out ** 4)
                )
                flux_inner = hswalins[iori, ilev] + hrwalins[iori, ilev]

                h_outer = hc_wall_out[iori, ilev] + 4.0 * emwal * sigma * (t_w_out ** 3)
                h_inner = self.hc_wall_in + 4.0 * emins * sigma * (t_w_in ** 3)

                self.walls[ilev][iori].solve_conduction_conductivity(
                    dt, flux_inner, flux_outer, h_inner=h_inner, h_outer=h_outer
                )

            # B. Windows (semi-implicit linearized Backward Euler for unconditional stability)
            cap_win = self.cswin * self.thickwin
            for iori in range(4):
                t_old = twin_lev[iori]
                flux_outer = (
                    hc_win_out[iori, ilev] * (t_outdoor[ilev] - t_old)
                    + emwin * rlwal_ext[iori, ilev]
                    - emwin * sigma * (t_old ** 4)
                )
                flux_inner = hswinins[iori, ilev] + hrwinins[iori, ilev]

                h_tot = (
                    hc_win_out[iori, ilev]
                    + self.hc_win_in
                    + 4.0 * emwin * sigma * (t_old ** 3)
                    + 4.0 * emwin * sigma * (t_old ** 3)
                )
                self.windows_temp[iori, ilev] = t_old + (dt * (flux_inner + flux_outer)) / (cap_win + dt * h_tot)

        # --- 10. Solve Horizontal Building Enclosure (Roof, Ground, Intermediate Floors) ---
        # A. Roof (top story)
        t_r_in = self.roof.temp[0]
        t_r_out = self.roof.temp[-1]
        flux_inner_roof = hswalins[5, -1] + hrwalins[5, -1]
        flux_outer_roof = (
            hc_roof_out * (t_roof_air - t_r_out)
            + latent_roof_flux
            + (1.0 - self.params["ALBR"]) * rsrof_ext
            + self.params["EPSR"] * rlrof_ext
            - self.params["EPSR"] * sigma * (t_r_out ** 4)
        )
        h_inner_roof = self.hc_wall_in + 4.0 * emins * sigma * (t_r_in ** 3)
        h_outer_roof = hc_roof_out + 4.0 * self.params["EPSR"] * sigma * (t_r_out ** 3)
        self.roof.solve_conduction_conductivity(
            dt, flux_inner_roof, flux_outer_roof, h_inner=h_inner_roof, h_outer=h_outer_roof
        )

        # B. Ground (under bottom story; index 0 fixed TGLEND, index N-1 touches floor 0)
        t_g_surf = self.ground.temp[-1]
        flux_surface_ground = hswalins[4, 0] + hrwalins[4, 0]
        h_outer_ground = self.hc_wall_in + 4.0 * emins * sigma * (t_g_surf ** 3)
        self.ground.solve_conduction_conductivity(
            dt, 0.0, flux_surface_ground, h_inner=0.0, h_outer=h_outer_ground
        )

        # C. Intermediate Floors
        for i in range(self.nlev - 1):
            t_fl_bot = self.floors[i].temp[0]
            t_fl_top = self.floors[i].temp[-1]
            flux_inner_floor = hswalins[5, i] + hrwalins[5, i]
            flux_outer_floor = hswalins[4, i + 1] + hrwalins[4, i + 1]
            h_in_fl = self.hc_wall_in + 4.0 * emins * sigma * (t_fl_bot ** 3)
            h_out_fl = self.hc_wall_in + 4.0 * emins * sigma * (t_fl_top ** 3)
            self.floors[i].solve_conduction_conductivity(
                dt, flux_inner_floor, flux_outer_floor, h_inner=h_in_fl, h_outer=h_out_fl
            )
