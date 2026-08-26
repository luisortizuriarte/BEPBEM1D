import numpy as np
from .parameters import UrbanParameters
from .canyon import Canyon
from .building import Building

class BepBem1DModel:
    """
    Main model class (orchestrator) for the 1D offline BEP/BEM urban canopy scheme.
    Coordinates the street canyon and building bins, steps them in time, and 
    computes the vertical coupling coefficients for the boundary layer.
    """
    
    def __init__(self, urban_category=3, initial_temp=293.0, initial_humidity=0.005, custom_params=None):
        """
        Parameters:
            urban_category (int): 1, 2, or 3.
            initial_temp (float): Initial temperature [K].
            initial_humidity (float): Initial specific humidity [kg/kg].
            custom_params (dict): Optional custom parameters overriding defaults.
        """
        self.params = UrbanParameters(urban_category, custom_params)
        self.canyon = Canyon(self.params, initial_temp)
        
        # Instantiate building objects for each statistical height bin
        self.buildings = []
        self.building_percentages = []
        
        # Statistical building height distribution (histogram)
        heights = self.params["building_heights"]
        pcts = self.params["building_percentages"]
        
        for h, pct in zip(heights, pcts):
            if pct > 0.0:
                # Number of floors = building height / floor spacing (dz_u = 5.0m)
                n_floors = int(h / self.canyon.dz_u)
                b = Building(
                    nlev=n_floors, 
                    params=self.params, 
                    dzlev=self.canyon.dz_u,
                    initial_temp=initial_temp, 
                    initial_humidity=initial_humidity
                )
                self.buildings.append(b)
                self.building_percentages.append(pct)
                
        # Normalization check
        total_pct = sum(self.building_percentages)
        if total_pct > 0.0:
            self.building_percentages = [p / total_pct for p in self.building_percentages]

    def step(self, dt, hour, u_air, v_air, t_air, q_air, rho_air, p_air, swdown, glw, 
             solar_zenith, solar_azimuth, rainbl=0.0):
        """
        Steps the 1D offline urban columns forward by dt.
        
        Parameters:
            dt (float): Time step [s].
            hour (float): Local hour of the day [0-24].
            u_air (ndarray): Canyon air wind speed (U) at grid levels, shape (nz_u,).
            v_air (ndarray): Canyon air wind speed (V) at grid levels, shape (nz_u,).
            t_air (ndarray): Canyon air potential temperature [K], shape (nz_u,).
            q_air (ndarray): Canyon air specific humidity [kg/kg], shape (nz_u,).
            rho_air (ndarray): Canyon air density [kg/m3], shape (nz_u,).
            p_air (ndarray): Air pressure [Pa], shape (nz_u,).
            swdown (float): Incoming solar shortwave radiation [W/m2].
            glw (float): Incoming longwave radiation [W/m2].
            solar_zenith (float): Solar zenith angle [rad].
            solar_azimuth (float): Solar azimuth angle [rad].
            rainbl (float): Rainfall [mm].
        """
        N = self.canyon.nz_u
        sigma = 5.67e-08
        cp_u = 1004.0
        
        # 1. Compute dynamic convective heat coefficients for walls, windows, and roof
        # based on canyon wind speed at each grid level
        # Matches 'flux_wall' Jurges formulas
        vett = np.sqrt(u_air**2 + v_air**2)
        
        hc_wall_out = np.zeros((4, N))
        hc_win_out = np.zeros((4, N))
        
        for iz in range(N):
            v_lvl = vett[iz]
            
            # Wall convective coefficient
            if v_lvl < 4.88:
                hc = 5.678 * (1.09 + 0.23 * (v_lvl / 0.3048))
                hc_win = 5.678 * (0.99 + 0.21 * (v_lvl / 0.3048))
            else:
                hc = 5.678 * 0.53 * ((v_lvl / 0.3048)**0.78)
                hc_win = 5.678 * 0.50 * ((v_lvl / 0.3048)**0.78)
                
            # Cap for stability
            hc = min(hc, rho_air[iz] * cp_u / dt)
            hc_win = min(hc_win, rho_air[iz] * cp_u / dt)
            
            hc_wall_out[:, iz] = hc
            hc_win_out[:, iz] = hc_win
            
        # Convective coefficient for roof (uses uppermost air speed)
        v_roof = vett[-1]
        if v_roof < 4.88:
            hc_roof = 5.678 * (1.09 + 0.23 * (v_roof / 0.3048))
        else:
            hc_roof = 5.678 * 0.53 * ((v_roof / 0.3048)**0.78)
        hc_roof_out = min(hc_roof, rho_air[-1] * cp_u / dt)
        
        # 2. Shading & Incident Shortwave Radiation inside Canyon (for each street direction id)
        # We simplify to 1 street direction of 0.0 radians for the 1D offline model column
        canyon_dir = 0.0
        rsw_west_init, rsw_east_init, rs_road_init = self.canyon.calculate_shadowing(
            solar_zenith, solar_azimuth, canyon_dir, swdown
        )
        
        # Get surface temperatures of buildings and road
        t_road_surf = self.canyon.road.temp[-1]
        
        # We average wall temperatures across all building bins
        twall_west_surf = np.zeros(N)
        twall_east_surf = np.zeros(N)
        for iz in range(N):
            t_w_sum = 0.0
            t_e_sum = 0.0
            p_sum = 0.0
            for b, pct in zip(self.buildings, self.building_percentages):
                if iz < b.nlev:
                    t_w_sum += b.walls[iz][0].temp[-1] * pct  # North wall -> West canyon side?
                    t_e_sum += b.walls[iz][1].temp[-1] * pct  # South wall -> East canyon side
                    p_sum += pct
            if p_sum > 0.0:
                twall_west_surf[iz] = t_w_sum / p_sum
                twall_east_surf[iz] = t_e_sum / p_sum
            else:
                twall_west_surf[iz] = t_air[iz]
                twall_east_surf[iz] = t_air[iz]
                
        # 3. Multiple Reflections Budget
        rsw_west, rsw_east, rsg, rlw_west, rlw_east, rlg = self.canyon.solve_radiation_reflections(
            swdown, glw, rsw_west_init, rsw_east_init, rs_road_init, 
            t_road_surf, twall_west_surf, twall_east_surf
        )
        
        # 4. Step Buildings (BEM)
        for b, pct in zip(self.buildings, self.building_percentages):
            # Outer wall incident solar
            rswal_ext = np.zeros((4, b.nlev))
            rlwal_ext = np.zeros((4, b.nlev))
            
            # West side of canyon (iori = 0, 2) gets rsw_west / rlw_west
            rswal_ext[0, :] = rsw_west[0:b.nlev]
            rswal_ext[2, :] = rsw_west[0:b.nlev]
            rlwal_ext[0, :] = rlw_west[0:b.nlev]
            rlwal_ext[2, :] = rlw_west[0:b.nlev]
            
            # East side (iori = 1, 3) gets rsw_east / rlw_east
            rswal_ext[1, :] = rsw_east[0:b.nlev]
            rswal_ext[3, :] = rsw_east[0:b.nlev]
            rlwal_ext[1, :] = rlw_east[0:b.nlev]
            rlwal_ext[3, :] = rlw_east[0:b.nlev]
            
            # Step the building state forward
            # We assume roof boundary conditions receive direct swdown and glw
            b.step(
                dt=dt, 
                hour=hour,
                t_outdoor=t_air[0:b.nlev], 
                q_outdoor=q_air[0:b.nlev], 
                rho_outdoor=rho_air[0:b.nlev], 
                p_outdoor=p_air[0:b.nlev], 
                rswal_ext=rswal_ext, 
                rlwal_ext=rlwal_ext, 
                rsrof_ext=swdown, 
                rlrof_ext=glw, 
                hc_wall_out=hc_wall_out[:, 0:b.nlev], 
                hc_win_out=hc_win_out[:, 0:b.nlev], 
                hc_roof_out=hc_roof_out
            )
            
        # 5. Step Road (Canyon Ground)
        # Compute ground sensible flux = convective heat flux
        # hc_road using bottom level wind speed
        v_road = vett[0]
        if v_road < 4.88:
            hc_road = 5.678 * (1.09 + 0.23 * (v_road / 0.3048))
        else:
            hc_road = 5.678 * 0.53 * ((v_road / 0.3048)**0.78)
        hc_road = min(hc_road, rho_air[0] * cp_u / dt)
        
        flux_road = hc_road * (t_air[0] - t_road_surf)
        self.canyon.step_road(dt, flux_road, rsg, rlg)

    def get_wrf_coefficients(self, t_air, q_air, rho_air):
        """
        Computes vertical profiles of the implicit and explicit coupling coefficients 
        for temperature and moisture (a_t, b_t, a_q, b_q), momentum drag (a_u, b_u), 
        TKE generation/dissipation (a_e, b_e), open face area (sf), and air volume (vl).
        Matches 'urban_meso' in module_sf_bep.F.
        
        Returns:
            coefficients (dict): Vertical profiles of the coefficients.
        """
        N = self.canyon.nz_u
        cp_u = 1004.0
        latent = 2.45e+06
        
        # Initialize arrays
        a_t = np.zeros(N)
        b_t = np.zeros(N)
        a_q = np.zeros(N)
        b_q = np.zeros(N)
        a_u = np.zeros(N)
        b_u = np.zeros(N)
        a_v = np.zeros(N)
        b_v = np.zeros(N)
        a_e = np.zeros(N)
        b_e = np.zeros(N)
        
        # Pre-calculated volume and face area factors
        bs = self.params["building_width"]
        ws = self.params["street_width"]
        
        vl = 1.0 - self.canyon.pb[1:N+1] * bs / (ws + bs)
        sf = (ws + (1.0 - self.canyon.pb[1:N+1]) * bs) / (ws + bs)
        
        # 1. Accumulate Wall and Window Fluxes (Vertical impact)
        # Wall/window convective coefficient
        # (calculated from the current state variables)
        for iz in range(N):
            # We integrate building fluxes weighted by statistical building percentages
            sensible_explicit = 0.0
            sensible_implicit = 0.0
            latent_explicit = 0.0
            latent_implicit = 0.0
            
            p_sum = 0.0
            for b, pct in zip(self.buildings, self.building_percentages):
                if iz < b.nlev:
                    # sens explicit = sum_iori (1-pwin)*hc*T_wall_surf + pwin*hc*T_win_surf
                    # sens implicit = sum_iori (1-pwin)*(-hc) + pwin*(-hc)
                    pwin = self.params["PWIN"]
                    
                    # Convective coefficients inside floor
                    v_lvl = 2.0  # reference wind speed
                    hc = 5.678 * (1.09 + 0.23 * (v_lvl / 0.3048))
                    hc_win = 5.678 * (0.99 + 0.21 * (v_lvl / 0.3048))
                    
                    for iori in range(4):
                        # Sensible Wall
                        tw_surf = b.walls[iz][iori].temp[-1]
                        sensible_explicit += (1.0 - pwin) * hc * tw_surf * pct
                        sensible_implicit += (1.0 - pwin) * (-hc) * pct
                        
                        # Sensible Window
                        twin_surf = b.windows_temp[iori, iz]
                        sensible_explicit += pwin * hc_win * twin_surf * pct
                        sensible_implicit += pwin * (-hc_win) * pct
                        
                    # HVAC Sensible heat rejection to canyon at floor level
                    sensible_explicit += b.sensible_ac[iz] / (b.floor_area) * pct
                    # HVAC Latent heat rejection
                    latent_explicit += b.latent_ac[iz] / (b.floor_area) * pct
                    
                    # Natural ventilation moisture/heat source terms
                    # Vent sensible = (1-beta)*cp*rho*(Vol/3600)*(Tout-Tin)
                    # => implicit = (1-beta)*cp*rho*(Vol/3600)*(-1)
                    # => explicit = (1-beta)*cp*rho*(Vol/3600)*Tin
                    beta = self.params["BETA"]
                    vent_rate = (b.floor_area * b.dzlev) / 3600.0
                    sensible_implicit += (1.0 - beta) * cp_u * rho_air[iz] * vent_rate * (-1.0) / b.floor_area * pct
                    sensible_explicit += (1.0 - beta) * cp_u * rho_air[iz] * vent_rate * b.t_indoor[iz] / b.floor_area * pct
                    
                    latent_implicit += (1.0 - beta) * latent * rho_air[iz] * vent_rate * (-1.0) / b.floor_area * pct
                    latent_explicit += (1.0 - beta) * latent * rho_air[iz] * vent_rate * b.q_indoor[iz] / b.floor_area * pct
                    
                    p_sum += pct
                    
            if p_sum > 0.0:
                # Divide by air volume = vl(iz) * dz_u
                # Scale by building footprint density
                building_factor = bs / (ws + bs)
                fact = building_factor / (vl[iz] * self.canyon.dz_u * rho_air[iz] * cp_u)
                
                b_t[iz] += sensible_explicit * fact
                a_t[iz] += sensible_implicit * fact
                
                # Moisture coefficients
                fact_q = building_factor / (vl[iz] * self.canyon.dz_u * rho_air[iz] * latent)
                b_q[iz] += latent_explicit * fact_q
                a_q[iz] += latent_implicit * fact_q
                
        # 2. Accumulate Roof Fluxes (Horizontal impact)
        for iz in range(N):
            # Roof sensible flux only enters at levels where a building roof is located
            for b, pct in zip(self.buildings, self.building_percentages):
                # top level of building is b.nlev
                if iz == b.nlev - 1:
                    # Sensible roof flux = hc_roof * (T_roof_surf - T_air)
                    hc_roof = 15.0  # reference roof convective coeff
                    troof_surf = b.roof.temp[-1]
                    
                    roof_sens_explicit = hc_roof * troof_surf
                    roof_sens_implicit = -hc_roof
                    
                    building_factor = bs / (ws + bs)
                    fact = building_factor / (vl[iz] * self.canyon.dz_u * rho_air[iz] * cp_u)
                    
                    b_t[iz] += roof_sens_explicit * fact * pct
                    a_t[iz] += roof_sens_implicit * fact * pct
                    
        # 3. Ground Road Sensible Flux (Horizontal impact at bottom layer iz = 0)
        # Convective heat flux from road = hc_road * (T_road_surf - T_air)
        hc_road = 10.0  # reference road convective coeff
        troad_surf = self.canyon.road.temp[-1]
        
        road_sens_explicit = hc_road * troad_surf
        road_sens_implicit = -hc_road
        
        street_factor = ws / (ws + bs)
        fact_road = street_factor / (vl[0] * self.canyon.dz_u * rho_air[0] * cp_u)
        
        b_t[0] += road_sens_explicit * fact_road
        a_t[0] += road_sens_implicit * fact_road
        
        # 4. Drag coefficients (Aerodynamic Building drag on U and V)
        # Drag force = - C_d * A_proj * U * |U|
        cdrag = 0.4
        for iz in range(N):
            # A_proj = self.canyon.pb(iz+1) / (ws + bs)
            # Drag implicit coefficient a_u = - C_d * (self.canyon.pb(iz+1) / (ws+bs)) * |Wind| / vl(iz)
            wind_speed = 2.0  # reference wind speed
            drag_factor = self.canyon.pb[iz+1] / (ws + bs)
            a_u[iz] = -cdrag * drag_factor * wind_speed / vl[iz]
            a_v[iz] = -cdrag * drag_factor * wind_speed / vl[iz]
            
            # Wake TKE source: b_e = C_d * (self.canyon.pb(iz+1) / (ws+bs)) * |Wind|^3 / vl(iz)
            b_e[iz] = cdrag * drag_factor * (wind_speed**3) / vl[iz]
            
        return {
            "a_t": a_t,
            "b_t": b_t,
            "a_q": a_q,
            "b_q": b_q,
            "a_u": a_u,
            "b_u": b_u,
            "a_e": a_e,
            "b_e": b_e,
            "sf": sf,
            "vl": vl
        }