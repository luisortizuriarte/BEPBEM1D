import numpy as np
from .thermal_layer import ThermalLayer
from .solvers import thomas_solver

class Canyon:
    """
    Represents the street canyon (BEP). Manages the street geometry, sky view factors, 
    shading projection, and shortwave/longwave radiation budgets inside the canyon, 
    as well as the road ground temperature.
    """
    
    def __init__(self, params, initial_temp=293.0):
        """
        Parameters:
            params (UrbanParameters): Geometry, thermal, and radiative parameters.
            initial_temp (float): Initial temperature of ground layers [K].
        """
        self.params = params
        self.ws = params["street_width"]
        self.building_width = params["building_width"]
        
        # Build statistical height properties of buildings (histograms)
        self.heights = np.array(params["building_heights"], dtype=float)
        self.percentages = np.array(params["building_percentages"], dtype=float)
        
        # Max building height
        self.z_max = max(self.heights)
        
        # Define the vertical urban grid resolution and levels
        self.dz_u = 5.0  # matches dz_u in WRF BEP (5.0m resolution)
        self.nz_u = int(self.z_max / self.dz_u)  # number of urban grid levels
        self.z = np.arange(self.nz_u + 1) * self.dz_u
        
        # Compute statistical building height probabilities
        # ss(jz): probability that a building is exactly at level jz
        # pb(jz): probability that a building height is >= level jz
        self.ss = np.zeros(self.nz_u + 2)
        self.pb = np.zeros(self.nz_u + 2)
        
        # Populate histograms into levels
        for h, pct in zip(self.heights, self.percentages):
            lev_idx = int(h / self.dz_u)
            if lev_idx <= self.nz_u:
                self.ss[lev_idx] = pct
                
        # Cumulative probability
        self.pb[0] = 1.0
        for i in range(1, self.nz_u + 2):
            self.pb[i] = max(0.0, self.pb[i-1] - self.ss[i-1])
            
        # Initialize Road Thermal Layer
        dzgrd = np.array([0.02, 0.02, 0.04, 0.04, 0.08, 0.08, 0.10, 0.20, 0.40, 0.80])
        csgrd = np.full(10, params["CAPG"])
        kgrd = np.full(11, params["AKSG"])
        self.road = ThermalLayer(dzgrd, csgrd, kgrd, initial_temp, boundary_type=2, boundary_temp=params["TGLEND"])
        
        # Precompute view factors inside the canyon
        self.fww = None
        self.fwg = None
        self.fgw = None
        self.fsw = None
        self.fws = None
        self.fsg = None
        self.precompute_view_factors(dxy=1000.0)

    def precompute_view_factors(self, dxy=1000.0):
        """
        Precomputes the 2D view factors between walls, ground, and sky in the canyon.
        Matches 'view_factors', 'fprls', and 'fnrms' in module_sf_bep.F.
        """
        from .radiation_helper import fprls, fnrms
        
        N = self.nz_u
        self.fww = np.zeros((N, N))
        self.fwg = np.zeros(N)
        self.fgw = np.zeros(N)
        self.fsw = np.zeros(N)
        self.fws = np.zeros(N)
        
        hut = self.z[N]
        ws = self.ws
        
        # 1. Wall to Wall (fww)
        for jz in range(N):
            for iz in range(N):
                f123 = fprls(dxy, abs(self.z[jz+1] - self.z[iz]), ws)
                f23 = fprls(dxy, abs(self.z[jz+1] - self.z[iz+1]), ws)
                f12 = fprls(dxy, abs(self.z[jz] - self.z[iz]), ws)
                f2 = fprls(dxy, abs(self.z[jz] - self.z[iz+1]), ws)
                
                a1 = dxy * abs(self.z[iz+1] - self.z[iz])
                a2 = dxy * abs(self.z[jz] - self.z[iz+1])
                a3 = dxy * abs(self.z[jz+1] - self.z[jz])
                a123 = dxy * abs(self.z[jz+1] - self.z[iz])
                a12 = dxy * abs(self.z[jz] - self.z[iz])
                a23 = dxy * abs(self.z[jz+1] - self.z[iz+1])
                
                ftot = 0.5 * (a123 * f123 - a23 * f23 - a12 * f12 + a2 * f2) / a1
                self.fww[iz, jz] = ftot * a1 / a3
                
        # 2. Ground to Wall (fgw) and Sky to Wall (fsw)
        for jz in range(N):
            # Ground to wall
            f12 = fnrms(self.z[jz+1], dxy, ws)
            f1 = fnrms(self.z[jz], dxy, ws)
            a1 = ws * dxy
            a4 = (self.z[jz+1] - self.z[jz]) * dxy
            self.fgw[jz] = 0.5 * (f12 - f1) * a1 / a4  # Simplified direct formula matching Fortran code logic
            
            # Sky to wall
            f12_sky = fnrms(hut - self.z[jz], dxy, ws)
            f1_sky = fnrms(hut - self.z[jz+1], dxy, ws)
            self.fsw[jz] = (f12_sky - f1_sky) * a1 / a4
            
        # 3. Wall to Sky (fws) and Wall to Ground (fwg)
        for iz in range(N):
            # Wall to sky
            f12 = fnrms(ws, dxy, hut - self.z[iz])
            f1 = fnrms(ws, dxy, hut - self.z[iz+1])
            a1 = (self.z[iz+1] - self.z[iz]) * dxy
            a2 = (hut - self.z[iz+1]) * dxy
            a12 = (hut - self.z[iz]) * dxy
            a4 = ws * dxy
            self.fws[iz] = (a12 * f12 - a2 * f1) / a4
            
            # Wall to ground
            f12_g = fnrms(ws, dxy, self.z[iz+1])
            f1_g = fnrms(ws, dxy, self.z[iz])
            a2_g = self.z[iz] * dxy
            a12_g = self.z[iz+1] * dxy
            self.fwg[iz] = (a12_g * f12_g - a2_g * f1_g) / a4
            
        # 4. Sky to Ground (fsg)
        self.fsg = fprls(dxy, ws, hut)

    def calculate_shadowing(self, solar_zenith, solar_azimuth, canyon_direction, r_short):
        """
        Computes direct shortwave solar radiation reaching canyon road and walls.
        Matches 'shadow_mas' and 'shade_wall' in module_sf_bep.F.
        
        Parameters:
            solar_zenith (float): Solar zenith angle [radians].
            solar_azimuth (float): Solar hour angle or azimuth [radians].
            canyon_direction (float): Canyon street orientation direction [radians].
            r_short (float): Downward global solar radiation [W/m2].
            
        Returns:
            rsw_west (ndarray): Shortwave radiation hitting West wall, shape (nz_u,).
            rsw_east (ndarray): Shortwave radiation hitting East wall, shape (nz_u,).
            rs_road (float): Shortwave radiation hitting street ground road.
        """
        # West and East are relative to canyon orientation
        N = self.nz_u
        rsw_west = np.zeros(N)
        rsw_east = np.zeros(N)
        rs_road = 0.0
        
        if r_short <= 0.0 or abs(np.sin(solar_zenith)) < 1.0e-10:
            return rsw_west, rsw_east, rs_road
            
        # Compute project sun-canyon angles (bbb matching Fortran)
        # Note bbb is solar azimuth angle in horizontal projection
        bbb = solar_azimuth
        aae = bbb - canyon_direction
        aaw = bbb - canyon_direction + np.pi
        
        # Shade on walls
        for iz in range(N):
            if self.pb[iz+1] > 0.0:
                for jz in range(N):
                    # Height of shading buildings is z[jz+1] (weighted by ss[jz+1])
                    hu = self.z[jz+1]
                    
                    # West wall shadow projection
                    if abs(np.sin(aae)) > 1.0e-10:
                        x1 = min((hu - self.z[iz]) * np.tan(solar_zenith), max(0.0, self.ws / np.sin(aae)))
                        x2 = max((hu - self.z[iz+1]) * np.tan(solar_zenith), 0.0)
                        rd = max(0.0, np.sin(aae) * max(0.0, x1 - x2) / self.dz_u)
                        rsw_west[iz] += r_short * rd * self.ss[jz+1] / self.pb[iz+1]
                        
                    # East wall shadow projection
                    if abs(np.sin(aaw)) > 1.0e-10:
                        x1 = min((hu - self.z[iz]) * np.tan(solar_zenith), max(0.0, self.ws / np.sin(aaw)))
                        x2 = max((hu - self.z[iz+1]) * np.tan(solar_zenith), 0.0)
                        rd = max(0.0, np.sin(aaw) * max(0.0, x1 - x2) / self.dz_u)
                        rsw_east[iz] += r_short * rd * self.ss[jz+1] / self.pb[iz+1]
                        
        # Shade on ground road
        if abs(np.sin(aae)) > 1.0e-10:
            wsd = abs(self.ws / np.sin(aae))
            for jz in range(N):
                hu = self.z[jz+1]
                rd = max(0.0, wsd - hu * np.tan(solar_zenith))
                rs_road += r_short * rd * self.ss[jz+1] / wsd
        else:
            rs_road = r_short
            
        return rsw_west, rsw_east, rs_road

    def solve_radiation_reflections(self, swdown, glw, rsw_west_init, rsw_east_init, 
                                     rs_road_init, t_road_surf, twall_west_surf, 
                                     twall_east_surf):
        """
        Solves for final (reflected) shortwave and longwave radiation inside the canyon.
        Matches 'short_rad' and 'long_rad' in module_sf_bep.F.
        
        Parameters:
            swdown (float): Incoming solar shortwave [W/m2].
            glw (float): Incoming atmospheric longwave [W/m2].
            rsw_west_init (ndarray): Shadowed solar on West wall, shape (nz_u,).
            rsw_east_init (ndarray): Shadowed solar on East wall, shape (nz_u,).
            rs_road_init (float): Shadowed solar on road.
            t_road_surf (float): Surface temp of road.
            twall_west_surf (ndarray): Surface temp of West walls, shape (nz_u,).
            twall_east_surf (ndarray): Surface temp of East walls, shape (nz_u,).
            
        Returns:
            rsw_west (ndarray): Final solar reaching West walls.
            rsw_east (ndarray): Final solar reaching East walls.
            rsg (float): Final solar reaching road.
            rlw_west (ndarray): Final longwave reaching West walls.
            rlw_east (ndarray): Final longwave reaching East walls.
            rlg (float): Final longwave reaching road.
        """
        N = self.nz_u
        M = 2 * N + 1
        sigma = 5.67e-08
        
        albw = self.params["ALBB"]
        albg = self.params["ALBG"]
        emw = self.params["EPSB"]
        emg = self.params["EPSG"]
        
        # --- 1. Shortwave Reflections ---
        A_sw = np.zeros((M, M))
        B_sw = np.zeros(M)
        
        # West walls rows (0 to N-1)
        for i in range(N):
            A_sw[i, i] = 1.0
            for j in range(N):
                A_sw[i, N + j] = -albw * self.fww[j, i] * self.pb[j + 1]
            A_sw[i, 2 * N] = -albg * self.fgw[i]
            B_sw[i] = rsw_west_init[i]
            
        # East walls rows (N to 2N-1)
        for i in range(N, 2 * N):
            A_sw[i, i] = 1.0
            for j in range(N):
                A_sw[i, j] = -albw * self.fww[j, i - N] * self.pb[j + 1]
            A_sw[i, 2 * N] = -albg * self.fgw[i - N]
            B_sw[i] = rsw_east_init[i - N]
            
        # Ground row (2N)
        for j in range(N):
            A_sw[2 * N, j] = -albw * self.fwg[j] * self.pb[j + 1]
            A_sw[2 * N, N + j] = -albw * self.fwg[j] * self.pb[j + 1]
        A_sw[2 * N, 2 * N] = 1.0
        B_sw[2 * N] = rs_road_init
        
        # Solve system
        final_sw = np.linalg.solve(A_sw, B_sw)
        
        rsw_west = final_sw[0:N]
        rsw_east = final_sw[N:2*N]
        rsg = final_sw[2*N]
        
        # --- 2. Longwave Reflections ---
        A_lw = np.zeros((M, M))
        B_lw = np.zeros(M)
        
        # West walls rows
        for i in range(N):
            A_lw[i, i] = 1.0
            for j in range(N):
                A_lw[i, N + j] = -(1.0 - emw) * self.fww[j, i] * self.pb[j + 1]
            A_lw[i, 2 * N] = -(1.0 - emg) * self.fgw[i]
            
            B_lw[i] = self.fsw[i] * glw + emg * self.fgw[i] * sigma * (t_road_surf**4)
            for j in range(N):
                B_lw[i] += self.pb[j + 1] * emw * sigma * self.fww[j, i] * (twall_east_surf[j]**4) + \
                           self.fww[j, i] * glw * (1.0 - self.pb[j + 1])
                           
        # East walls rows
        for i in range(N, 2 * N):
            A_lw[i, i] = 1.0
            for j in range(N):
                A_lw[i, j] = -(1.0 - emw) * self.fww[j, i - N] * self.pb[j + 1]
            A_lw[i, 2 * N] = -(1.0 - emg) * self.fgw[i - N]
            
            B_lw[i] = self.fsw[i - N] * glw + emg * self.fgw[i - N] * sigma * (t_road_surf**4)
            for j in range(N):
                B_lw[i] += self.pb[j + 1] * emw * sigma * self.fww[j, i - N] * (twall_west_surf[j]**4) + \
                           self.fww[j, i - N] * glw * (1.0 - self.pb[j + 1])
                           
        # Ground row
        for j in range(N):
            A_lw[2 * N, j] = -(1.0 - emw) * self.fwg[j] * self.pb[j + 1]
            A_lw[2 * N, N + j] = -(1.0 - emw) * self.fwg[j] * self.pb[j + 1]
        A_lw[2 * N, 2 * N] = 1.0
        
        B_lw[2 * N] = self.fsg * glw
        for j in range(N):
            B_lw[2 * N] += emw * sigma * self.fwg[j] * self.pb[j + 1] * (twall_west_surf[j]**4 + twall_east_surf[j]**4) + \
                           2.0 * self.fwg[j] * (1.0 - self.pb[j + 1]) * glw
                           
        # Solve system
        final_lw = np.linalg.solve(A_lw, B_lw)
        
        rlw_west = final_lw[0:N]
        rlw_east = final_lw[N:2*N]
        rlg = final_lw[2*N]
        
        return rsw_west, rsw_east, rsg, rlw_west, rlw_east, rlg
        
    def step_road(self, dt, flux_surface, swdown, glw):
        """
        Steps the road ground surface conduction.
        """
        albg = self.params["ALBG"]
        epsg = self.params["EPSG"]
        
        # Conduction solver for diffusivity model
        self.road.solve_conduction_diffusivity(
            dt=dt, 
            flux_surface=flux_surface, 
            alb=albg, 
            rs=swdown, 
            em=epsg, 
            rl=glw
        )
        return self.road.temp