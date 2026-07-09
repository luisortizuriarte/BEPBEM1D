import numpy as np
import pytest
from bep_bem_offline.thermal_layer import ThermalLayer
from bep_bem_offline.building import Building
from bep_bem_offline.parameters import UrbanParameters

def test_conduction_conservation():
    """Verify that heat conduction conserves energy inside ThermalLayer under zero fluxes."""
    N = 10
    dz = np.full(N, 0.03)
    cs = np.full(N, 1.0e6)
    k = np.full(N+1, 0.67)
    
    # Initialize with non-uniform temperature profile
    initial_temp = np.linspace(290.0, 310.0, N)
    
    layer = ThermalLayer(dz, cs, k, initial_temp)
    
    # Total initial energy: sum(temp * dz * cs)
    initial_energy = sum(layer.temp * dz * cs)
    
    dt = 1000.0
    for _ in range(500):
        layer.solve_conduction_conductivity(dt, flux_inner=0.0, flux_outer=0.0)
        
    # Total final energy
    final_energy = sum(layer.temp * dz * cs)
    
    # parities
    assert np.allclose(initial_energy, final_energy)
    
    # Profile should tend to uniformity
    assert abs(layer.temp[0] - layer.temp[-1]) < 0.1

def test_hvac_thermostat_limits():
    """Verify that the HVAC thermostat in Building caps temperature change to temp_rat."""
    params = UrbanParameters(urban_category=3)
    # Turn on air conditioning
    params["SW_COND"] = 1
    params["TARGTEMP"] = 297.0
    params["GAPTEMP"] = 0.5
    
    # Instantiate building
    b = Building(nlev=3, params=params, initial_temp=305.0)  # very hot initial indoor temp
    
    # Run a single step with a small dt to verify A/C power capping
    dt = 10.0
    hour = 12.0
    
    # Mock forcing values (no outdoor convective transfer, zero solar/radiative fluxes)
    t_outdoor = np.full(3, 305.0)
    q_outdoor = np.full(3, 0.005)
    rho_outdoor = np.full(3, 1.2)
    p_outdoor = np.full(3, 101300.0)
    
    rswal_ext = np.zeros((4, 3))
    rlwal_ext = np.zeros((4, 3))
    
    # Convective coefficients are zero so indoor air temperature is only driven by HVAC capping
    hc_wall_out = np.zeros((4, 3))
    hc_win_out = np.zeros((4, 3))
    
    # Run single step
    b.step(
        dt=dt, 
        hour=hour, 
        t_outdoor=t_outdoor, 
        q_outdoor=q_outdoor, 
        rho_outdoor=rho_outdoor, 
        p_outdoor=p_outdoor,
        rswal_ext=rswal_ext, 
        rlwal_ext=rlwal_ext, 
        rsrof_ext=0.0, 
        rlrof_ext=0.0,
        hc_wall_out=hc_wall_out, 
        hc_win_out=hc_win_out, 
        hc_roof_out=0.0
    )
    
    # Capping rate is temp_rat = 0.001 K/s.
    # For dt = 10s, temperature should drop by exactly temp_rat * dt = 0.01 K.
    # (Since initial temp 305.0 is much hotter than target 297.0, cooling is capped)
    expected_temp = 305.0 - 0.001 * dt
    assert np.allclose(b.t_indoor[0], expected_temp, atol=1e-5)
