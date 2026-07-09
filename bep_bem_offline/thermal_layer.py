import numpy as np
from .solvers import thomas_solver

class ThermalLayer:
    """
    Represents a multi-layered material (e.g. wall, roof, ground, floor) and solves 
    the 1D heat conduction equation implicitly.
    
    Discretization and coefficients match the numerical formulation in WRF's
    'wall' (module_sf_bem.F) and 'soil_temp' (module_sf_bep.F) subroutines.
    """
    
    def __init__(self, thicknesses, specific_heats, conductivities, initial_temp, boundary_type=1, boundary_temp=293.0):
        """
        Parameters:
            thicknesses (list or ndarray): Layer thicknesses [m], shape (N,).
            specific_heats (list or ndarray): Specific heat capacities [J/(m3.K)], shape (N,).
            conductivities (list or ndarray): Thermal conductivities at layer faces [W/(m.K)], shape (N+1,).
            initial_temp (float or ndarray): Initial temperature of layers [K].
            boundary_type (int): 1 = Zero-flux (adiabatic) at deep boundary, 2 = Fixed temperature.
            boundary_temp (float): Constant temperature at deep boundary if boundary_type == 2.
        """
        self.dz = np.array(thicknesses, dtype=float)
        self.cs = np.array(specific_heats, dtype=float)
        self.k = np.array(conductivities, dtype=float)
        self.N = len(self.dz)
        
        if np.isscalar(initial_temp):
            self.temp = np.full(self.N, initial_temp, dtype=float)
        else:
            self.temp = np.array(initial_temp, dtype=float)
            
        self.boundary_type = boundary_type
        self.boundary_temp = boundary_temp

    def solve_conduction_conductivity(self, dt, flux_inner, flux_outer):
        """
        Solves the 1D heat equation using conductivity and heat capacity.
        Matches BEM's 'wall' and 'wall_coeff' subroutines in module_sf_bem.F.
        
        Parameters:
            dt (float): Time step [s].
            flux_inner (float): Flux entering the innermost layer (i=0) [W/m2].
            flux_outer (float): Flux entering the outermost layer (i=N-1) [W/m2].
        """
        # Calculate exchange coefficients (equivalent to BEM's wall_coeff)
        kc = dt / (self.dz * self.cs)
        
        kf = np.zeros(self.N)
        kf[0] = 2.0 * self.k[0] / self.dz[0]
        for i in range(1, self.N):
            kf[i] = 2.0 * self.k[i] / (self.dz[i] + self.dz[i-1])
            
        k1 = kc * kf
        
        k2 = np.zeros(self.N)
        for i in range(self.N - 1):
            k2[i] = kc[i] * kf[i+1] * self.cs[i] / self.cs[i+1]
            
        # Build tridiagonal matrix coefficients
        a_lower = np.zeros(self.N)
        a_main = np.zeros(self.N)
        a_upper = np.zeros(self.N)
        b_vec = np.zeros(self.N)
        
        # Inner boundary (iz=0, nearest to indoor)
        a_lower[0] = 0.0
        a_main[0] = 1.0 + k2[0]
        a_upper[0] = -k2[0]
        b_vec[0] = self.temp[0] + flux_inner * kc[0]
        
        # Intermediate layers
        for i in range(1, self.N - 1):
            a_lower[i] = -k1[i]
            a_main[i] = 1.0 + k1[i] + k2[i]
            a_upper[i] = -k2[i]
            b_vec[i] = self.temp[i]
            
        # Outer boundary (iz=N-1, nearest to outdoor)
        a_lower[self.N - 1] = -k1[self.N - 1]
        a_main[self.N - 1] = 1.0 + k1[self.N - 1]
        a_upper[self.N - 1] = 0.0
        b_vec[self.N - 1] = self.temp[self.N - 1] + flux_outer * kc[self.N - 1]
        
        # Apply deep boundary condition if boundary_type == 2 on the inner layer (floor/ground model)
        if self.boundary_type == 2:
            # Fixed temperature at bottom boundary (i=0)
            a_lower[0] = 0.0
            a_main[0] = 1.0
            a_upper[0] = 0.0
            b_vec[0] = self.boundary_temp
            
        # Solve tridiagonal system
        self.temp = thomas_solver(a_lower, a_main, a_upper, b_vec)
        return self.temp

    def solve_conduction_diffusivity(self, dt, flux_surface, alb, rs, em, rl, sigma=5.67e-08):
        """
        Solves the 1D heat equation using thermal diffusivity.
        Matches BEP's 'soil_temp' subroutine in module_sf_bep.F.
        
        This formulation assumes the innermost boundary (index 0) has a fixed temperature 
        (Dirichlet condition) equal to self.boundary_temp, and the outermost boundary (index N-1) 
        is the surface coupled with the atmospheric energy budget.
        
        Parameters:
            dt (float): Time step [s].
            flux_surface (float): Sensible heat flux at the surface [W/m2].
            alb (float): Albedo of the surface.
            rs (float): Incident shortwave radiation [W/m2].
            em (float): Emissivity of the surface.
            rl (float): Incident longwave radiation [W/m2].
            sigma (float): Stefan-Boltzmann constant.
            
        Returns:
            temp (ndarray): Updated temperature profiles.
            ground_flux (float): Heat flux transferred from the surface to the interior [W/m2].
        """
        # Thermal diffusivity (ala) = conductivity (k) / heat capacity (cs)
        # Note: k is shape (N+1,), cs is shape (N,)
        # diffusivity inside layers:
        ala = np.zeros(self.N)
        for i in range(self.N):
            # diffusivity is defined at the center of the layer
            ala[i] = 0.5 * (self.k[i] + self.k[i+1]) / self.cs[i]
            
        cddz = np.zeros(self.N + 1)
        cddz[0] = ala[0] / self.dz[0]
        for i in range(1, self.N):
            cddz[i] = 2.0 * ala[i] / (self.dz[i] + self.dz[i-1])
            
        # Compute surface net radiation budget
        ts_old = self.temp[self.N - 1]
        rad_net = (1.0 - alb) * rs + em * rl - em * sigma * (ts_old**4)
        
        # Explicit/Implicit matrices
        a_lower = np.zeros(self.N)
        a_main = np.zeros(self.N)
        a_upper = np.zeros(self.N)
        b_vec = np.zeros(self.N)
        
        # Deep boundary condition (index 0): Dirichlet (constant temperature)
        a_lower[0] = 0.0
        a_main[0] = 1.0
        a_upper[0] = 0.0
        b_vec[0] = self.boundary_temp
        
        # Intermediate layers (1 to N-2)
        for i in range(1, self.N - 1):
            a_lower[i] = -cddz[i] * dt / self.dz[i]
            a_main[i] = 1.0 + dt * (cddz[i] + cddz[i+1]) / self.dz[i]
            a_upper[i] = -cddz[i+1] * dt / self.dz[i]
            b_vec[i] = self.temp[i]
            
        # Surface boundary (index N-1): Energy balance
        # Discretization incorporates fluxes directly
        # Surface flux = flux_surface + rad_net
        # Discretization coefficient for surface energy budget:
        # T[N-1] is coupled with T[N-2] via conduction.
        k_surface = cddz[self.N - 1]
        
        # Linearized surface radiation term to keep equations implicit
        # 4*em*sigma*T^3 linearization
        linearized_radiation = 4.0 * em * sigma * (ts_old**3)
        rad_explicit = rad_net + linearized_radiation * ts_old
        
        a_lower[self.N - 1] = -k_surface * dt / self.dz[self.N - 1]
        a_main[self.N - 1] = 1.0 + (k_surface * dt / self.dz[self.N - 1]) + (linearized_radiation * dt / (self.dz[self.N - 1] * self.cs[self.N - 1]))
        a_upper[self.N - 1] = 0.0
        
        b_vec[self.N - 1] = self.temp[self.N - 1] + (flux_surface + rad_explicit) * dt / (self.dz[self.N - 1] * self.cs[self.N - 1])
        
        # Solve tridiagonal system
        self.temp = thomas_solver(a_lower, a_main, a_upper, b_vec)
        
        # Compute ground heat flux transferred to interior (W/m2)
        ground_flux = flux_surface + (1.0 - alb) * rs + em * rl - em * sigma * (self.temp[self.N - 1]**4)
        
        return self.temp, ground_flux