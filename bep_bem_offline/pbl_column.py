"""
1D Coupled Planetary Boundary Layer (PBL) Vertical Diffusion Column Testbed.

Implements the WRF BEP/BEM modified vertical diffusion equation:
    rho * vl * dz * d(psi)/dt = d/dz (sf * rho * K_psi * d(psi)/dz)
                                + (a_psi * psi + b_psi) * rho * vl * dz
                                + F_synoptic

Provides a fast, closed-loop online stability testbed to benchmark either the
exact physics BepBem1DModel or any drop-in ML emulator over multi-day runs.
"""

import numpy as np
from .solvers import thomas_solver
from .model import (
    interpol_meso_to_urban,
    compute_meso_geometry,
    map_urban_tendencies_to_meso,
)


def default_mesoscale_grid():
    """
    Constructs a 28-level stretched mesoscale interface grid z_meso [m] (length 29):
    5 m resolution from 0 to 75 m (15 levels covering all WUDAPT LCZ heights up to
    60 m + overhead roofs), then smoothly stretched up to 2000 m.
    """
    z_low = np.arange(0.0, 75.0 + 0.1, 5.0)  # 0, 5, ..., 75 (15 layers)
    # 13 stretched layers from 75 m to 2000 m
    dz_upper = np.array([15.0, 25.0, 35.0, 50.0, 75.0, 100.0, 125.0, 150.0, 200.0, 250.0, 275.0, 300.0, 325.0])
    z_upper = 75.0 + np.cumsum(dz_upper)
    return np.concatenate([z_low, z_upper])


class PBLColumn1D:
    """
    Lightweight 1D BouLac-inspired K-diffusion PBL column coupled to any
    urban surface scheme exposing:
      - .params, .canyon (ws, building_width, z, pb, ss)
      - .step(dt, hour, u_air, v_air, t_air, q_air, rho_air, p_air, swdown, glw,
              solar_zenith, solar_azimuth, rainbl=..., swddir=..., swddif=..., is_potential_temp=True)
      - .get_wrf_coefficients(t_air, q_air, rho_air, u_air=..., v_air=..., p_air=..., n_levels=...)
      - .get_surface_diagnostics()
    """

    def __init__(self, urban_model, z_meso=None, initial_theta=296.0, initial_q=0.008,
                 initial_u=3.0, initial_v=0.0, p_sfc=101300.0, synoptic_tau=3600.0 * 3.0):
        """
        Parameters:
            urban_model: BepBem1DModel or compatible ML emulator wrapper.
            z_meso (ndarray, optional): Mesoscale interface heights [m], shape (nz_m + 1,).
            initial_theta (float or ndarray): Initial potential temperature [K].
            initial_q (float or ndarray): Initial specific humidity [kg/kg].
            initial_u (float or ndarray): Initial U wind [m/s].
            initial_v (float or ndarray): Initial V wind [m/s].
            p_sfc (float): Surface pressure [Pa].
            synoptic_tau (float): Upper-PBL synoptic relaxation timescale [s].
        """
        self.urban = urban_model
        self.z_meso = default_mesoscale_grid() if z_meso is None else np.asarray(z_meso, dtype=float)
        self.nz = len(self.z_meso) - 1
        self.dz = np.diff(self.z_meso)
        self.z_mid = 0.5 * (self.z_meso[:-1] + self.z_meso[1:])

        # Hydrostatic base pressure and density profile
        self.p = p_sfc * np.exp(-self.z_mid / 8400.0)
        self.exner = (self.p / 1.0e5) ** (287.0 / 1004.0)

        def _init_prof(val, lapse=0.0):
            if np.isscalar(val):
                return float(val) + lapse * self.z_mid
            arr = np.asarray(val, dtype=float)
            assert len(arr) == self.nz
            return arr.copy()

        # Mildly stable free troposphere above 500 m (0.003 K/m)
        self.theta = _init_prof(initial_theta) + 0.003 * np.maximum(self.z_mid - 500.0, 0.0)
        self.q = np.maximum(1.0e-4, _init_prof(initial_q))
        self.u = _init_prof(initial_u)
        self.v = _init_prof(initial_v)
        self.tke = np.full(self.nz, 0.25, dtype=float)

        self.synoptic_tau = float(synoptic_tau)
        # Nudging profile: zero near surface (z < 150 m), smoothly ramping to 1 above 500 m
        self.nudge_weight = np.clip((self.z_mid - 150.0) / 350.0, 0.0, 1.0)

        # Static mesoscale canopy geometry (vl_m, sf_m, dl_u_m, dlg_m)
        c = self.urban.canyon
        self.vl, self.sf, self.dl_u, self.dlg = compute_meso_geometry(
            self.z_meso, c.z, c.pb, c.ss, c.ws, c.building_width
        )
        # Urban canopy vertical interface grid (at least nz_u + 1 levels so roofs enter cleanly)
        self.n_urb_levels = min(self.nz, max(c.nz_u + 1, 15))
        self.z_urb = np.arange(self.n_urb_levels + 1, dtype=float) * c.dz_u
        pb_pad = np.zeros(self.n_urb_levels + 2, dtype=float)
        n_cp = min(len(c.pb), len(pb_pad))
        pb_pad[:n_cp] = c.pb[:n_cp]
        self.vl_urb = 1.0 - pb_pad[1:self.n_urb_levels + 1] * c.building_width / (c.ws + c.building_width)

    @property
    def rho(self):
        t_abs = self.theta * self.exner
        return self.p / (287.0 * np.maximum(t_abs, 180.0))

    def _compute_eddy_diffusivity(self):
        """
        Computes BouLac-inspired interface eddy viscosity K_m and heat/moisture
        diffusivity K_h on cell interfaces (length nz + 1) using urban length scales.
        """
        g_u = 9.81
        c_k = 0.4
        n_if = self.nz + 1
        k_m = np.zeros(n_if, dtype=float)
        k_h = np.zeros(n_if, dtype=float)

        # Estimate convective boundary layer depth z_i for BouLac upward mixing length l_up
        th_sfc = self.theta[0]
        zi = 150.0
        for k in range(1, self.nz):
            if self.theta[k] > th_sfc + 0.5:
                zi = max(float(self.z_mid[k]), 150.0)
                break
        else:
            zi = float(self.z_mid[-1])

        for k in range(1, self.nz):
            dz_k = 0.5 * (self.dz[k - 1] + self.dz[k])
            dtheta_dz = (self.theta[k] - self.theta[k - 1]) / dz_k
            n2 = g_u / max(0.5 * (self.theta[k] + self.theta[k - 1]), 200.0) * dtheta_dz

            # BouLac-inspired geometric mixing length:
            # Stable/neutral: local distance to horizontal surfaces (dlg) & canopy (dl_u)
            # Unstable CBL (dtheta/dz < 0): geometric mean sqrt(l_down * l_up) capturing
            # convective thermals venting heat out of the urban canopy into the mixed layer.
            l_down = max(float(self.dlg[k - 1]), 2.0)
            if self.dl_u[k - 1] > 0.0:
                l_down = min(l_down, max(0.6 * float(self.dl_u[k - 1]), 3.0))

            tke_if = max(0.5 * (self.tke[k - 1] + self.tke[k]), 0.05)
            if n2 > 1.0e-5:
                l_stab = np.sqrt(2.0 * tke_if / n2)
                l_mix = min(0.4 * l_down, max(l_stab, 1.5))
                km_min = 0.25
            else:
                l_up = max(zi - float(self.z_meso[k]), l_down)
                l_conv = min(np.sqrt(l_down * l_up), 200.0)
                # Blend smoothly from neutral (0.4*l_down) to convective plume length
                unstab = float(np.clip(-dtheta_dz / 0.005, 0.0, 1.0))
                l_mix = (1.0 - unstab) * min(0.4 * l_down, 120.0) + unstab * l_conv
                km_min = 0.5 + 3.5 * unstab

            km_val = float(np.clip(c_k * l_mix * np.sqrt(tke_if), km_min, 150.0))
            pr_t = 0.70 if dtheta_dz <= 0.0 else 1.0
            k_m[k] = km_val
            k_h[k] = float(np.clip(km_val / pr_t, km_min / pr_t, 200.0))

        return k_m, k_h

    def _solve_vertical_diffusion(self, psi, k_diff, a_src, b_src, rho, dt, nudge_target=None):
        """
        Implicit Backward Euler solver for WRF's modified 1D vertical diffusion equation:
            rho*vl*dz * (psi^{n+1} - psi^n)/dt = d/dz(sf*rho*K*dpsi^{n+1}/dz)
                                                 + (a_src*psi^{n+1} + b_src)*rho*vl*dz
                                                 - (nudge_w / tau)*(psi^{n+1} - target)*rho*vl*dz
        """
        N = self.nz
        a_lower = np.zeros(N, dtype=float)
        a_main = np.zeros(N, dtype=float)
        a_upper = np.zeros(N, dtype=float)
        rhs = np.zeros(N, dtype=float)

        for k in range(N):
            vol_mass = rho[k] * self.vl[k] * self.dz[k]
            c_low = 0.0
            c_up = 0.0
            if k > 0:
                rho_if = 0.5 * (rho[k - 1] + rho[k])
                dz_if = 0.5 * (self.dz[k - 1] + self.dz[k])
                c_low = (dt / vol_mass) * (self.sf[k] * rho_if * k_diff[k] / dz_if)
            if k < N - 1:
                rho_if = 0.5 * (rho[k] + rho[k + 1])
                dz_if = 0.5 * (self.dz[k] + self.dz[k + 1])
                c_up = (dt / vol_mass) * (self.sf[k + 1] * rho_if * k_diff[k + 1] / dz_if)

            # Treat negative a_src implicitly for guaranteed stability
            a_imp = min(a_src[k], 0.0)
            a_exp = max(a_src[k], 0.0)
            nudge_rate = (self.nudge_weight[k] / self.synoptic_tau) if nudge_target is not None else 0.0

            a_lower[k] = -c_low
            a_upper[k] = -c_up
            a_main[k] = 1.0 + c_low + c_up - dt * a_imp + dt * nudge_rate
            rhs[k] = psi[k] + dt * (a_exp * psi[k] + b_src[k])
            if nudge_target is not None:
                rhs[k] += dt * nudge_rate * nudge_target[k]

        return thomas_solver(a_lower, a_main, a_upper, rhs)

    def step(self, dt, hour, swdown, glw, solar_zenith, solar_azimuth,
             theta_syn, q_syn, u_g, v_g, rainbl=0.0, swddir=None, swddif=None):
        """
        Advances the coupled urban + 1D PBL column by dt [s].

        Parameters:
            theta_syn (float or ndarray): Synoptic free-troposphere potential temp target [K].
            q_syn (float or ndarray): Synoptic specific humidity target [kg/kg].
            u_g, v_g (float): Geostrophic wind components aloft [m/s].
        """
        rho = self.rho
        frc = self.urban.params["FRC_URB"]

        # 1. Interpolate mesoscale atmospheric state onto the 5 m urban grid
        u_u = interpol_meso_to_urban(self.z_meso, self.u, self.z_urb)
        v_u = interpol_meso_to_urban(self.z_meso, self.v, self.z_urb)
        th_u = interpol_meso_to_urban(self.z_meso, self.theta, self.z_urb)
        q_u = interpol_meso_to_urban(self.z_meso, self.q, self.z_urb)
        rho_u = interpol_meso_to_urban(self.z_meso, rho, self.z_urb)
        p_u = interpol_meso_to_urban(self.z_meso, self.p, self.z_urb)

        # 2. Step urban surface model (BEP-BEM or ML emulator)
        self.urban.step(
            dt=dt,
            hour=hour,
            u_air=u_u,
            v_air=v_u,
            t_air=th_u,
            q_air=q_u,
            rho_air=rho_u,
            p_air=p_u,
            swdown=swdown,
            glw=glw,
            solar_zenith=solar_zenith,
            solar_azimuth=solar_azimuth,
            rainbl=rainbl,
            swddir=swddir,
            swddif=swddif,
            is_potential_temp=True,
        )

        # 3. Retrieve urban tendencies & map conservatively onto mesoscale grid
        coefs = self.urban.get_wrf_coefficients(
            th_u, q_u, rho_u, u_air=u_u, v_air=v_u, p_air=p_u,
            apply_frc_urb=False, n_levels=self.n_urb_levels,
        )
        diag = self.urban.get_surface_diagnostics()

        def _to_meso(key):
            return frc * map_urban_tendencies_to_meso(
                self.z_meso, self.z_urb, self.vl_urb, self.vl, coefs[key]
            )

        a_t_m, b_t_m = _to_meso("a_t"), _to_meso("b_t")
        a_q_m, b_q_m = _to_meso("a_q"), _to_meso("b_q")
        a_u_m, b_u_m = _to_meso("a_u"), _to_meso("b_u")
        a_v_m, b_v_m = _to_meso("a_v"), _to_meso("b_v")
        b_e_m = _to_meso("b_e")

        # 4. Update eddy diffusivity and prognostic PBL profiles
        k_m, k_h = self._compute_eddy_diffusivity()

        # Synoptic target profiles
        if np.isscalar(theta_syn):
            th_target = float(theta_syn) + 0.003 * np.maximum(self.z_mid - 500.0, 0.0)
        else:
            th_target = np.asarray(theta_syn, dtype=float)
        q_target = np.full(self.nz, float(q_syn)) if np.isscalar(q_syn) else np.asarray(q_syn, dtype=float)
        u_target = np.full(self.nz, float(u_g))
        v_target = np.full(self.nz, float(v_g))

        # Shear + buoyancy TKE production and dissipation (BouLac-style)
        du_dz = np.gradient(self.u, self.z_mid)
        dv_dz = np.gradient(self.v, self.z_mid)
        dth_dz = np.gradient(self.theta, self.z_mid)
        km_mid = 0.5 * (k_m[:-1] + k_m[1:])
        kh_mid = 0.5 * (k_h[:-1] + k_h[1:])
        shear_prod = km_mid * (du_dz ** 2 + dv_dz ** 2)
        buoy_prod = -(9.81 / np.maximum(self.theta, 200.0)) * kh_mid * dth_dz
        l_eps = np.maximum(np.minimum(0.4 * self.dlg, 150.0), 2.0)
        # Implicit dissipation -c_eps * sqrt(E) / l_eps * E
        a_e_m = -0.71 * np.sqrt(np.maximum(self.tke, 0.01)) / l_eps
        b_e_tot = b_e_m + np.maximum(shear_prod + buoy_prod, -0.5 * self.tke / max(dt, 1.0))

        self.theta = self._solve_vertical_diffusion(self.theta, k_h, a_t_m, b_t_m, rho, dt, th_target)
        self.q = np.maximum(1.0e-5, self._solve_vertical_diffusion(self.q, k_h, a_q_m, b_q_m, rho, dt, q_target))
        self.u = self._solve_vertical_diffusion(self.u, k_m, a_u_m, b_u_m, rho, dt, u_target)
        self.v = self._solve_vertical_diffusion(self.v, k_m, a_v_m, b_v_m, rho, dt, v_target)
        self.tke = np.clip(
            self._solve_vertical_diffusion(self.tke, k_m, a_e_m, b_e_tot, rho, dt, None),
            0.02, 20.0,
        )

        return {
            "theta_bot": float(self.theta[0]),
            "t2m_proxy": float(self.theta[0] * self.exner[0]),
            "q_bot": float(self.q[0]),
            "wind_bot": float(np.sqrt(self.u[0] ** 2 + self.v[0] ** 2)),
            "b_t_0": float(b_t_m[0]),
            "b_ac_0": float(frc * map_urban_tendencies_to_meso(self.z_meso, self.z_urb, self.vl_urb, self.vl, coefs["b_ac"])[0]),
            **diag,
        }
