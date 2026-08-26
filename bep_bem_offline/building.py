import numpy as np
from .thermal_layer import ThermalLayer
from .radiation_helper import solve_interior_shortwave, solve_interior_longwave

class Building:
    """
    Represents a multi-story building model (BEM) to compute the indoor energy budget, 
    material temperatures, ventilation fluxes, and HVAC loads.
    """
    
    def __init__(self, nlev, params, dzlev=5.0, initial_temp=293.0, initial_humidity=0.005):
        """
        Parameters:
            nlev (int): Number of levels (floors).
            params (UrbanParameters): Building geometry, thermal, and HVAC settings.
            dzlev (float): Height of each floor [m] (default matches dz_u in WRF BEP: 5.0m).
            initial_temp (float): Initial temperature of all material layers and indoor air [K].
            initial_humidity (float): Initial specific humidity of indoor air [kg/kg].
        """
        self.nlev = nlev
        self.params = params
        
        # Dimensions
        self.bw = params["building_width"]
        self.bl = params["building_width"]  # Assume square footprint for simplicity, matches WRF B
        self.dzlev = dzlev  # height of each floor [m]
        self.floor_area = self.bw * self.bl
        
        # 1. Thermal Materials
        # Walls for each of the 4 orientations (N, S, E, W) and each floor level
        # Wall properties: thick=dzwal, spec heat=CAPB, conductivity=AKSB
        dzwal = np.full(10, 0.03)  # default 30cm walls (10 layers of 3cm)
        cswal = np.full(10, params["CAPB"])
        kwal = np.full(11, params["AKSB"])
        
        self.walls = []
        for ilev in range(nlev):
            level_walls = []
            for iori in range(4):
                level_walls.append(
                    ThermalLayer(dzwal, cswal, kwal, initial_temp)
                )
            self.walls.append(level_walls)
            
        # Windows: modeled as thin nodes (1 layer) on each of the 4 walls
        self.thickwin = 0.006
        self.cswin = 2.268e06
        self.windows_temp = np.full((4, nlev), initial_temp, dtype=float)
        
        # Roof: single ThermalLayer at the top of the building
        dzrof = np.full(10, 0.03)  # 30cm roof
        csrof = np.full(10, params["CAPR"])
        krof = np.full(11, params["AKSR"])
        self.roof = ThermalLayer(dzrof, csrof, krof, initial_temp)
        
        # Ground: single ThermalLayer under the bottom story floor
        dzgrd = np.array([0.02, 0.02, 0.04, 0.04, 0.08, 0.08, 0.10, 0.20, 0.40, 0.80])
        csgrd = np.full(10, params["CAPG"])
        kgrd = np.full(11, params["AKSG"])
        # Deep boundary constant temperature matches TGLEND
        self.ground = ThermalLayer(dzgrd, csgrd, kgrd, initial_temp, boundary_type=2, boundary_temp=params["TGLEND"])
        
        # Intermediate Floors (between stories): N_lev - 1 floors
        self.floors = []
        dzflo = np.full(10, 0.02)  # 20cm intermediate concrete floor slab
        csflo = np.full(10, params["CAPB"])  # Floor capacity matches wall
        kflo = np.full(11, params["AKSB"])
        for i in range(nlev - 1):
            self.floors.append(
                ThermalLayer(dzflo, csflo, kflo, initial_temp)
            )
            
        # 2. Indoor Air States
        self.t_indoor = np.full(nlev, initial_temp, dtype=float)
        self.q_indoor = np.full(nlev, initial_humidity, dtype=float)
        
        # Convective heat coefficients
        self.hc_wall_in = 5.678 * 1.09  # indoor rough wall
        self.hc_win_in = 5.678 * 0.99   # indoor smooth window
        
        # 3. HVAC Output States
        self.sensible_ac = np.zeros(nlev)
        self.latent_ac = np.zeros(nlev)
        self.electricity_ac = np.zeros(nlev)
        self.hsvent = np.zeros(nlev)
        self.hlvent = np.zeros(nlev)
        
        # 4. Enclosure Surface Areas (m2)
        # Vertical wall areas per orientation
        self.surwal = np.full(4, self.bw * self.dzlev)
        # Horizontal floor/ceiling areas
        self.surfloor = self.bw * self.bl
        self.surroof = self.bw * self.bl

    def calculate_internal_loads(self, hour):
        """
        Computes internal occupant and equipment sensible/latent heat gains [W].
        Matches 'fluxeqocc', 'phirat', and 'phiequ' in module_sf_bem.F.
        """
        # Peak occupants per unit floor area
        perflo = self.params["PERFLO"]
        hsesf = self.params["HSEQUIP_SCALE_FACTOR"]
        hsequip = self.params["HSEQUIP"]
        
        # Hour is float, convert to index for equipment profile
        hr_idx = int(hour) % 24
        
        hsocc = 160.0  # sensible occupant heat output [W]
        hlocc = 1.96e6 / 86400.0  # latent occupant heat output [W/person]
        
        rocc = 1.0  # constant occupant occupancy factor
        
        # Equipment load per unit floor area
        hsequ = hsequip[hr_idx] * hsesf
        
        # Total room sensible & latent heat from equipment and occupants
        hs_eqocc = self.floor_area * rocc * perflo * hsocc + self.floor_area * hsequ
        hl_eqocc = self.floor_area * rocc * perflo * hlocc
        
        return hs_eqocc, hl_eqocc

    def step(self, dt, hour, t_outdoor, q_outdoor, rho_outdoor, p_outdoor, 
             rswal_ext, rlwal_ext, rsrof_ext, rlrof_ext, hc_wall_out, hc_win_out, 
             hc_roof_out):
        """
        Steps the BEM building indoor temperature, humidity, and building facet 
        temperatures forward by dt.
        
        Parameters:
            dt (float): Time step [s].
            hour (float): Hour of the day (local time, for load profiles).
            t_outdoor (ndarray): Canyon air temperature at level of each floor [K], shape (nlev,).
            q_outdoor (ndarray): Canyon air specific humidity [kg/kg], shape (nlev,).
            rho_outdoor (ndarray): Canyon air density [kg/m3], shape (nlev,).
            p_outdoor (ndarray): Air pressure at level of each floor [Pa], shape (nlev,).
            rswal_ext (ndarray): Solar radiation incident on outer walls [W/m2], shape (4, nlev).
            rlwal_ext (ndarray): Longwave radiation incident on outer walls [W/m2], shape (4, nlev).
            rsrof_ext (float): Solar radiation on roof [W/m2].
            rlrof_ext (float): Longwave radiation on roof [W/m2].
            hc_wall_out (ndarray): Convective coeff on outer walls [W/(m2.K)], shape (4, nlev).
            hc_win_out (ndarray): Convective coeff on outer windows [W/(m2.K)], shape (4, nlev).
            hc_roof_out (float): Convective coeff on outer roof [W/(m2.K)].
        """
        sigma = 5.67e-08
        latent = 2.45e+06
        cp_u = 1004.0
        
        # Retrieve configuration settings
        pwin = self.params["PWIN"]
        albwin = self.params["ALBR"]  # Window albedo matches roof albedo in BEM table
        albwal = self.params["ALBB"]
        emwin = self.params["EPSR"]   # Window emissivity matches roof
        emwal = self.params["EPSB"]
        albins = 0.3
        emins = 0.9
        
        # Build 24-hour hour float parameter
        nhourday = hour
        
        # 2D arrays to hold per-level internal radiative and convective fluxes matching WRF BEM
        hrwalins = np.zeros((6, self.nlev))
        hrwinins = np.zeros((4, self.nlev))
        hswalins = np.zeros((6, self.nlev))
        hswinins = np.zeros((4, self.nlev))
        
        # Update each level (room)
        for ilev in range(self.nlev):
            
            # --- 1. Interior Radiative Fields ---
            # Set up temperatures of the 6 inside surfaces: 4 walls + floor + ceiling
            twal_int = np.zeros(6)
            for iori in range(4):
                twal_int[iori] = self.walls[ilev][iori].temp[0]
                
            # Floor (5) and Ceiling (6)
            if self.nlev == 1:
                twal_int[4] = self.ground.temp[-1]  # ground surface is the floor of single floor building
                twal_int[5] = self.roof.temp[0]     # roof inside face is ceiling
            else:
                if ilev == 0:
                    twal_int[4] = self.ground.temp[-1]
                    twal_int[5] = self.floors[ilev].temp[0]  # floor of floor 1 is ceiling of floor 0
                elif ilev == self.nlev - 1:
                    twal_int[4] = self.floors[ilev-1].temp[-1]  # ceiling of floor below
                    twal_int[5] = self.roof.temp[0]
                else:
                    twal_int[4] = self.floors[ilev-1].temp[-1]
                    twal_int[5] = self.floors[ilev].temp[0]
                    
            # Windows temperatures for the 4 orientations
            twin_lev = self.windows_temp[:, ilev]
            
            # Calculate view factor reflections
            rsint = solve_interior_shortwave(albwin, albins, pwin, rswal_ext[:, ilev], self.surwal, self.bw, self.bl, self.dzlev)
            rlint = solve_interior_longwave(emins, emins, sigma, twal_int, twin_lev, pwin, self.bw, self.bl, self.dzlev)
            
            # Calculate interior radiation fluxes (net absorbed)
            for i in range(4):
                # Vertical Walls (1..4)
                hrwalins[i, ilev] = (1.0 - albins) * rsint[i] + emins * rlint[i] - emins * sigma * (twal_int[i]**4)
            # Horizontal (floor/ceiling)
            hrwalins[4, ilev] = (1.0 - albins) * rsint[4] + emins * rlint[4] - emins * sigma * (twal_int[4]**4)
            hrwalins[5, ilev] = (1.0 - albins) * rsint[5] + emins * rlint[5] - emins * sigma * (twal_int[5]**4)
            
            # Inside window net radiation
            hrwinins[:, ilev] = emins * rlint[0:4] - emins * sigma * (twin_lev**4)
            
            # --- 2. Convective Heat Fluxes ---
            # Sensible fluxes (tin - twall)
            hswalins[:, ilev] = self.hc_wall_in * (self.t_indoor[ilev] - twal_int)
            hswinins[:, ilev] = self.hc_win_in * (self.t_indoor[ilev] - twin_lev)
            
            # --- 3. Conduction flux inside the room ---
            # Calculates net conduction heat lost/gained by indoor air
            hscond = 0.0
            for iori in range(4):
                hscond += self.surwal[iori] * (1.0 - pwin) * hswalins[iori, ilev] + self.surwal[iori] * pwin * hswinins[iori, ilev]
            # Floor/ceiling
            hscond += self.surfloor * hswalins[4, ilev] + self.surfloor * hswalins[5, ilev]
            hscond *= -1.0  # Heat gained is opposite of heat lost by room to walls
            
            # --- 4. Natural Ventilation ---
            # Ventilation sensible & latent heat exchange with street canyon
            rho_indoor = p_outdoor[ilev] / (287.0 * self.t_indoor[ilev])
            self.hsvent[ilev] = (1.0 - self.params["BETA"]) * cp_u * rho_indoor * (self.floor_area * self.dzlev / 3600.0) * (t_outdoor[ilev] - self.t_indoor[ilev])
            self.hlvent[ilev] = (1.0 - self.params["BETA"]) * latent * rho_indoor * (self.floor_area * self.dzlev / 3600.0) * (q_outdoor[ilev] - self.q_indoor[ilev])
            
            # --- 5. Internal Loads ---
            hseqocc, hleqocc = self.calculate_internal_loads(nhourday)
            
            # --- 6. Total Indoor Loads ---
            hslev = hseqocc + self.hsvent[ilev] + hscond
            hllev = hleqocc + self.hlvent[ilev]
            
            # --- 7. HVAC Regulation (Thermostat & Humidistat) ---
            # Room air heat capacity Qb = cp * rho * Vol
            Qb = cp_u * rho_indoor * (self.floor_area * self.dzlev)
            
            # Run regulation solvers (thermostat & humidistat)
            # Capped at rate capacity: temp_rat = 0.001 K/s, hum_rat = 1.0e-06 kg/kg/s
            temp_rat = 0.001
            hum_rat = 1.0e-06
            
            hsneed = 0.0
            hlneed = 0.0
            
            # Thermostat regulation
            if self.params["SW_COND"] == 1:
                # Operational hours check
                if (nhourday >= self.params["TIME_ON"]) and (nhourday <= self.params["TIME_OFF"]):
                    t_hyp = self.t_indoor[ilev] + (dt / Qb) * hslev
                    t_target = self.params["TARGTEMP"]
                    t_gap = self.params["GAPTEMP"]
                    
                    if abs(t_hyp - t_target) > t_gap:
                        if t_hyp > (t_target + t_gap):
                            # Cooling needed
                            hsneed = hslev - (Qb / dt) * (t_target + t_gap - self.t_indoor[ilev])
                            alpha = abs(hsneed - hslev) / Qb
                            if alpha > temp_rat:
                                hsneed = hslev + temp_rat * Qb
                        else:
                            # Heating needed
                            hsneed = hslev - (Qb / dt) * (t_target - t_gap - self.t_indoor[ilev])
                            alpha = abs(hsneed - hslev) / Qb
                            if alpha > temp_rat:
                                hsneed = hslev - temp_rat * Qb
                                
            # Humidistat regulation
            if self.params["SW_COND"] == 1:
                if (nhourday >= self.params["TIME_ON"]) and (nhourday <= self.params["TIME_OFF"]):
                    q_hyp = self.q_indoor[ilev] + (dt / (latent * rho_indoor * (self.floor_area * self.dzlev))) * hllev
                    q_target = self.params["TARGHUM"]
                    q_gap = self.params["GAPHUM"]
                    
                    if abs(q_hyp - q_target) > q_gap:
                        if q_hyp > (q_target + q_gap):
                            # Dehumidification needed
                            hlneed = hllev - ((latent * rho_indoor * (self.floor_area * self.dzlev)) / dt) * (q_target + q_gap - self.q_indoor[ilev])
                            betha = abs(hlneed - hllev) / (latent * rho_indoor * (self.floor_area * self.dzlev))
                            if betha > hum_rat:
                                hlneed = hllev + hum_rat * (latent * rho_indoor * (self.floor_area * self.dzlev))
                        else:
                            # Humidification (not usually active or modeled as adding moisture)
                            hlneed = hllev - ((latent * rho_indoor * (self.floor_area * self.dzlev)) / dt) * (q_target - q_gap - self.q_indoor[ilev])
                            betha = abs(hlneed - hllev) / (latent * rho_indoor * (self.floor_area * self.dzlev))
                            if betha > hum_rat:
                                hlneed = hllev - hum_rat * (latent * rho_indoor * (self.floor_area * self.dzlev))
                                
            # Update indoor air state variables
            self.t_indoor[ilev] += (dt / Qb) * (hslev - hsneed)
            self.q_indoor[ilev] += (dt / (self.floor_area * self.dzlev * rho_indoor * latent)) * (hllev - hlneed)
            
            # --- 8. HVAC Atmospheric Rejection ---
            # Calculates heat pumped into the canyon or consumed electrically
            hsout = 0.0
            hlout = 0.0
            consump = 0.0
            cop = self.params["COP"]
            
            if hsneed > 0.0:  # cooling
                hsout = (1.0 / cop) * (abs(hsneed) + abs(hlneed)) + hsneed
                hlout = hlneed
                consump = (1.0 / cop) * (abs(hsneed) + abs(hlneed))
            elif hsneed < 0.0:  # heating
                consump = (1.0 / cop) * (abs(hsneed) + 0.0)
                hsout = 0.0  # no output to atmosphere when heating
            
            self.sensible_ac[ilev] = hsout
            self.latent_ac[ilev] = hlout
            self.electricity_ac[ilev] = consump
            
            # --- 9. Solve Thermal Layers Conduction ---
            # A. Walls
            for iori in range(4):
                # Outer face boundary flux (convective + radiative)
                # Outer wall albedo = albwal, emissivity = emwal
                flux_outer = hc_wall_out[iori, ilev] * (t_outdoor[ilev] - self.walls[ilev][iori].temp[-1]) + \
                             (1.0 - albwal) * rswal_ext[iori, ilev] + emwal * rlwal_ext[iori, ilev] - \
                             emwal * sigma * (self.walls[ilev][iori].temp[-1]**4)
                             
                # Inner face boundary flux (convective + radiative)
                flux_inner = hswalins[iori, ilev] + hrwalins[iori, ilev]
                
                # Update temperatures in wall layers
                self.walls[ilev][iori].solve_conduction_conductivity(dt, flux_inner, flux_outer)
                
            # B. Windows
            for iori in range(4):
                flux_outer = hc_win_out[iori, ilev] * (t_outdoor[ilev] - twin_lev[iori]) + \
                             emwin * rlwal_ext[iori, ilev] - emwin * sigma * (twin_lev[iori]**4)
                             
                flux_inner = hswinins[iori, ilev] + hrwinins[iori, ilev]
                
                # Update window temperature directly
                self.windows_temp[iori, ilev] += (dt / (self.cswin * self.thickwin)) * (flux_inner + flux_outer)
                
        # --- 10. Solve Building Enclosure (Roof, Ground, Floors) ---
        # A. Roof (at the very top story)
        # Inner face is the ceiling of top floor (index 5)
        flux_inner_roof = hswalins[5, -1] + hrwalins[5, -1]
        # Outer face is exposed to roof weather
        flux_outer_roof = hc_roof_out * (t_outdoor[-1] - self.roof.temp[-1]) + \
                          (1.0 - self.params["ALBR"]) * rsrof_ext + self.params["EPSR"] * rlrof_ext - \
                          self.params["EPSR"] * sigma * (self.roof.temp[-1]**4)
                          
        self.roof.solve_conduction_conductivity(dt, flux_inner_roof, flux_outer_roof)
        
        # B. Ground (under the bottom story)
        # Inner boundary (layer 0) is Dirichlet fixed deep temperature TGLEND (handled inside solver).
        # Outer boundary (layer N-1) is the surface touching bottom floor room (index 4).
        flux_surface_ground = hswalins[4, 0] + hrwalins[4, 0]
        self.ground.solve_conduction_conductivity(dt, 0.0, flux_surface_ground)
        
        # C. Intermediate Floors
        for i in range(self.nlev - 1):
            # Ceiling of floor below (T_indoor[i], surface index 5) touches bottom face of slab (inner)
            flux_inner_floor = hswalins[5, i] + hrwalins[5, i]
            # Floor of floor above (T_indoor[i+1], surface index 4) touches top face of slab (outer)
            flux_outer_floor = hswalins[4, i+1] + hrwalins[4, i+1]
            
            self.floors[i].solve_conduction_conductivity(dt, flux_inner_floor, flux_outer_floor)