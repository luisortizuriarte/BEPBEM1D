import numpy as np
from .solvers import thomas_solver


class ThermalLayer:
    """
    Represents a multi-layered material (e.g., wall, roof, ground, floor) and solves
    the 1D heat conduction equation using a fully implicit Backward Euler scheme.

    Discretization and coefficients match the finite-volume formulation in WRF's
    'wall' (module_sf_bem.F) and 'soil_temp' (module_sf_bep.F / module_sf_bep_bem.F),
    with exact discrete energy conservation across heterogeneous material layers.

    Layer indexing convention:
        - Index 0 (inner): interior room face (walls/roof), floor-below ceiling (slabs),
          or deep fixed-temperature soil boundary (ground/road when boundary_type == 2).
        - Index N-1 (outer): exterior ambient face (walls/roof), floor-above surface (slabs),
          or exposed surface touching road canyon / floor-0 room air (road/ground).
    """

    def __init__(self, thicknesses, specific_heats, conductivities, initial_temp,
                 boundary_type=1, boundary_temp=293.0):
        """
        Parameters:
            thicknesses (list or ndarray): Layer thicknesses [m], shape (N,).
            specific_heats (list or ndarray): Volumetric heat capacities [J/(m3.K)], shape (N,).
            conductivities (list or ndarray): Thermal conductivities at layer faces [W/(m.K)], shape (N+1,).
            initial_temp (float or ndarray): Initial temperature of layers [K].
            boundary_type (int): 1 = Neumann flux at index 0, 2 = Dirichlet fixed temperature at index 0.
            boundary_temp (float): Constant temperature at index 0 if boundary_type == 2 [K].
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

    def solve_conduction_conductivity(self, dt, flux_inner, flux_outer,
                                      h_inner=0.0, h_outer=0.0):
        """
        Solves the 1D heat conduction equation implicitly (Backward Euler) using
        thermal conductivity and volumetric heat capacity.

        Matches WRF BEM's 'wall' and 'wall_coeff' subroutines in module_sf_bem.F,
        with exact finite-volume flux conservation across heterogeneous cs layers
        and optional linearized Robin surface conductances (h_inner, h_outer) for
        unconditional stability on thin surface skin layers at large dt.

        Parameters:
            dt (float): Time step [s].
            flux_inner (float): Net heat flux entering layer 0 evaluated at T^n [W/m2].
            flux_outer (float): Net heat flux entering layer N-1 evaluated at T^n [W/m2].
            h_inner (float): Optional linearized d(-flux_inner)/dT_0 >= 0 [W/(m2.K)].
            h_outer (float): Optional linearized d(-flux_outer)/dT_{N-1} >= 0 [W/(m2.K)].

        Returns:
            temp (ndarray): Updated layer temperatures [K], shape (N,).
        """
        kc = dt / (self.dz * self.cs)

        if self.N == 1:
            if self.boundary_type == 2:
                self.temp[0] = self.boundary_temp
            else:
                denom = 1.0 + (h_inner + h_outer) * kc[0]
                self.temp[0] = self.temp[0] + (flux_inner + flux_outer) * kc[0] / denom
            return self.temp

        # Face thermal conductances kf[i] between cell i-1 and cell i [W/(m2.K)]
        kf = np.zeros(self.N)
        kf[0] = 2.0 * self.k[0] / self.dz[0]
        for i in range(1, self.N):
            kf[i] = 2.0 * self.k[i] / (self.dz[i] + self.dz[i - 1])

        k1 = kc * kf

        k2 = np.zeros(self.N)
        for i in range(self.N - 1):
            # Exact finite-volume conservation: interface flux k_f[i+1]*(T[i+1]-T[i])
            # divided by (dz[i]*cs[i]/dt) = kc[i]*kf[i+1]
            k2[i] = kc[i] * kf[i + 1]

        # Build tridiagonal matrix coefficients A * T^{n+1} = b
        a_lower = np.zeros(self.N)
        a_main = np.zeros(self.N)
        a_upper = np.zeros(self.N)
        b_vec = np.zeros(self.N)

        # Inner boundary (i = 0)
        a_lower[0] = 0.0
        a_main[0] = 1.0 + k2[0] + h_inner * kc[0]
        a_upper[0] = -k2[0]
        b_vec[0] = (1.0 + h_inner * kc[0]) * self.temp[0] + flux_inner * kc[0]

        # Intermediate layers (1 .. N-2)
        for i in range(1, self.N - 1):
            a_lower[i] = -k1[i]
            a_main[i] = 1.0 + k1[i] + k2[i]
            a_upper[i] = -k2[i]
            b_vec[i] = self.temp[i]

        # Outer boundary (i = N-1)
        a_lower[self.N - 1] = -k1[self.N - 1]
        a_main[self.N - 1] = 1.0 + k1[self.N - 1] + h_outer * kc[self.N - 1]
        a_upper[self.N - 1] = 0.0
        b_vec[self.N - 1] = (
            (1.0 + h_outer * kc[self.N - 1]) * self.temp[self.N - 1]
            + flux_outer * kc[self.N - 1]
        )

        # Apply Dirichlet deep boundary condition if boundary_type == 2
        if self.boundary_type == 2:
            a_lower[0] = 0.0
            a_main[0] = 1.0
            a_upper[0] = 0.0
            b_vec[0] = self.boundary_temp

        self.temp = thomas_solver(a_lower, a_main, a_upper, b_vec)
        return self.temp

    def solve_conduction_diffusivity(self, dt, flux_surface, alb, rs, em, rl,
                                     sigma=5.67e-08, latent_flux=0.0, h_surface=0.0):
        """
        Solves the 1D heat conduction equation implicitly (Backward Euler) for a
        surface-coupled ground/road column with Dirichlet deep boundary at index 0
        and linearized radiative/convective energy balance at surface index N-1.

        Matches WRF BEP's 'soil_temp' subroutine (module_sf_bep.F / module_sf_bep_bem.F),
        enhanced with implicit Stefan-Boltzmann linearization (4*em*sigma*T^3) and
        exact discrete flux conservation across layer interfaces.

        Parameters:
            dt (float): Time step [s].
            flux_surface (float): Sensible heat flux entering the surface at T^n [W/m2].
            alb (float): Surface shortwave albedo.
            rs (float): Incident shortwave radiation [W/m2].
            em (float): Surface longwave emissivity.
            rl (float): Incident longwave radiation [W/m2].
            sigma (float): Stefan-Boltzmann constant [W/(m2.K4)].
            latent_flux (float): Latent heat flux entering the surface [W/m2] (negative for evaporation).
            h_surface (float): Optional linearized convective conductance d(-flux_surface)/dT >= 0 [W/(m2.K)].

        Returns:
            temp (ndarray): Updated layer temperatures [K], shape (N,).
            ground_flux (float): Heat flux entering the ground column during the step [W/m2].
        """
        kc = dt / (self.dz * self.cs)

        # Face thermal conductances kf[i] = 2 * k[i] / (dz[i] + dz[i-1])
        # For uniform k and cs, kc[i] * kf[i] == (dt / dz[i]) * (2 * ala / (dz[i] + dz[i-1]))
        kf = np.zeros(self.N)
        kf[0] = 2.0 * self.k[0] / self.dz[0]
        for i in range(1, self.N):
            kf[i] = 2.0 * self.k[i] / (self.dz[i] + self.dz[i - 1])

        k1 = kc * kf
        k2 = np.zeros(self.N)
        for i in range(self.N - 1):
            k2[i] = kc[i] * kf[i + 1]

        # Surface net radiation budget evaluated at T^n
        ts_old = self.temp[self.N - 1]
        rad_net = (1.0 - alb) * rs + em * rl - em * sigma * (ts_old ** 4)

        # Linearized surface radiation + optional convective damping
        h_rad = 4.0 * em * sigma * (ts_old ** 3)
        h_tot = h_rad + h_surface

        a_lower = np.zeros(self.N)
        a_main = np.zeros(self.N)
        a_upper = np.zeros(self.N)
        b_vec = np.zeros(self.N)

        # Deep boundary condition (index 0): Dirichlet constant temperature
        a_lower[0] = 0.0
        a_main[0] = 1.0
        a_upper[0] = 0.0
        b_vec[0] = self.boundary_temp

        # Intermediate layers (1 .. N-2)
        for i in range(1, self.N - 1):
            a_lower[i] = -k1[i]
            a_main[i] = 1.0 + k1[i] + k2[i]
            a_upper[i] = -k2[i]
            b_vec[i] = self.temp[i]

        # Surface boundary (index N-1): Implicit linearized energy balance
        a_lower[self.N - 1] = -k1[self.N - 1]
        a_main[self.N - 1] = 1.0 + k1[self.N - 1] + h_tot * kc[self.N - 1]
        a_upper[self.N - 1] = 0.0
        b_vec[self.N - 1] = (
            (1.0 + h_tot * kc[self.N - 1]) * ts_old
            + (flux_surface + latent_flux + rad_net) * kc[self.N - 1]
        )

        self.temp = thomas_solver(a_lower, a_main, a_upper, b_vec)

        # Consistent ground heat flux absorbed by the ground column during the step [W/m2]
        ts_new = self.temp[self.N - 1]
        ground_flux = flux_surface + latent_flux + rad_net - h_tot * (ts_new - ts_old)

        return self.temp, ground_flux
