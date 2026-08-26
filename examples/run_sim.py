import numpy as np
import os
import sys

# Ensure package can be loaded when executing script directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

def run_simulation():
    from bep_bem_offline.model import BepBem1DModel
    import matplotlib.pyplot as plt

    print("Setting up 1D Offline BEP/BEM Simulation...")
    
    # 1. Forcing Data Setup (24 hours, dt = 300s, total 288 steps)
    dt = 300.0  # seconds
    total_steps = int(24 * 3600 / dt)
    time_hours = np.arange(total_steps) * dt / 3600.0
    
    # Synthetic diurnal cycle forcing
    # Peak solar radiation at 12:00
    solar_rad = np.maximum(0.0, 800.0 * np.sin((time_hours - 6.0) * np.pi / 12.0))
    # Zenith angle in radians
    solar_zenith = np.arccos(np.maximum(0.0, np.sin((time_hours - 6.0) * np.pi / 12.0)))
    solar_azimuth = (time_hours - 12.0) * np.pi / 12.0  # hour angle as azimuth proxy
    
    # Atmospheric potential temperature: peak at 15:00
    t_outdoor_base = 293.15 + 7.5 + 7.5 * np.sin((time_hours - 9.0) * np.pi / 12.0)
    q_outdoor = np.full(total_steps, 0.008)  # 8 g/kg humidity
    p_outdoor = np.full(total_steps, 101300.0)  # sea level pressure
    rho_outdoor = p_outdoor / (287.0 * t_outdoor_base)
    
    # Wind speed
    u_wind = np.full(total_steps, 2.0)
    v_wind = np.zeros(total_steps)
    
    glw = np.full(total_steps, 350.0)  # constant downwelling longwave
    
    # Initialize the BEP/BEM model (Category 3: Commercial/Industrial, 3 floors default)
    # The default commercial category has heights up to 35m, let's use 3 floors (15m building) for clean visualization.
    model = BepBem1DModel(urban_category=3, initial_temp=295.0, initial_humidity=0.005)
    
    # Let's inspect our statistical buildings
    print(f"Initialized Category {model.params.category_id}: {model.params['name']}")
    for idx, (b, pct) in enumerate(zip(model.buildings, model.building_percentages)):
        print(f"  Building Bin {idx+1}: Height = {b.nlev * model.canyon.dz_u}m, Floors = {b.nlev}, Weight = {pct:.2%}")
        
    # Variables to track
    t_indoor_track = [[] for _ in range(3)]  # track up to 3 floors
    t_road_track = []
    t_roof_track = []
    t_wall_west_track = []
    t_wall_east_track = []
    hvac_sens_track = []
    electricity_track = []
    coupling_at_track = []
    coupling_bt_track = []
    
    # 2. Simulation Loop
    print("Running simulation loop...")
    for step_idx in range(total_steps):
        hr = time_hours[step_idx]
        
        # Prepare vertical profiles for atmospheric inputs
        # (Since it's offline 1D, we assume uniform air state across all grid levels)
        nz = model.canyon.nz_u
        u_arr = np.full(nz, u_wind[step_idx])
        v_arr = np.full(nz, v_wind[step_idx])
        t_arr = np.full(nz, t_outdoor_base[step_idx])
        q_arr = np.full(nz, q_outdoor[step_idx])
        rho_arr = np.full(nz, rho_outdoor[step_idx])
        p_arr = np.full(nz, p_outdoor[step_idx])
        
        # Step the model
        model.step(
            dt=dt,
            hour=hr,
            u_air=u_arr,
            v_air=v_arr,
            t_air=t_arr,
            q_air=q_arr,
            rho_air=rho_arr,
            p_air=p_arr,
            swdown=solar_rad[step_idx],
            glw=glw[step_idx],
            solar_zenith=solar_zenith[step_idx],
            solar_azimuth=solar_azimuth[step_idx]
        )
        
        # Retrieve outputs and coupling coefficients
        coefs = model.get_wrf_coefficients(t_arr, q_arr, rho_arr)
        
        # Track values (from the tallest building, which has 3 floors)
        tallest_building = model.buildings[-1]
        for f in range(min(3, tallest_building.nlev)):
            t_indoor_track[f].append(tallest_building.t_indoor[f] - 273.15)
            
        t_road_track.append(model.canyon.road.temp[-1] - 273.15)
        t_roof_track.append(tallest_building.roof.temp[-1] - 273.15)
        t_wall_west_track.append(tallest_building.walls[0][0].temp[-1] - 273.15)  # West wall surface
        t_wall_east_track.append(tallest_building.walls[0][1].temp[-1] - 273.15)  # East wall surface
        
        hvac_sens_track.append(sum(tallest_building.sensible_ac) / tallest_building.floor_area) # W/m2 floor area
        electricity_track.append(sum(tallest_building.electricity_ac) / tallest_building.floor_area)
        
        coupling_at_track.append(coefs["a_t"][0])  # bottom level potential temperature implicit exchange
        coupling_bt_track.append(coefs["b_t"][0])  # bottom level explicit source
        
    print("Simulation complete! Generating plots...")
    
    # 3. Visualization
    fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    
    # Panel 1: Temperatures
    axs[0].plot(time_hours, t_outdoor_base - 273.15, 'k--', label="Outdoor Air Temp", alpha=0.7)
    axs[0].plot(time_hours, t_road_track, 'brown', label="Road Surface Temp")
    axs[0].plot(time_hours, t_roof_track, 'red', label="Roof Surface Temp")
    axs[0].plot(time_hours, t_indoor_track[0], 'blue', label="Indoor Air (Floor 1)")
    axs[0].plot(time_hours, t_indoor_track[2], 'cyan', label="Indoor Air (Floor 3)")
    axs[0].set_ylabel("Temperature (°C)")
    axs[0].set_title("1D Offline BEP/BEM Simulation Results (Category 3)")
    axs[0].grid(True, linestyle=":")
    axs[0].legend(loc="upper right")
    
    # Panel 2: HVAC Power Demands
    axs[1].plot(time_hours, hvac_sens_track, 'crimson', label="AC Sensible Rejection (W/m² floor)")
    axs[1].plot(time_hours, electricity_track, 'orange', label="AC Electricity Consumption (W/m² floor)")
    axs[1].set_ylabel("Power Density (W/m²)")
    axs[1].grid(True, linestyle=":")
    axs[1].legend(loc="upper right")
    
    # Panel 3: Coupling Source Terms to PBL
    axs[2].plot(time_hours, coupling_bt_track, 'purple', label="Explicit Sensible Source b_t [K/s]")
    axs[2].set_ylabel("Source rate (K/s)")
    axs[2].set_xlabel("Time (Hours)")
    axs[2].grid(True, linestyle=":")
    axs[2].legend(loc="upper right")
    
    plt.tight_layout()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_filename = os.path.join(script_dir, "simulation_results.png")
    plt.savefig(plot_filename, dpi=150)
    print(f"Results successfully plotted and saved to: {os.path.abspath(plot_filename)}")
    plt.close()

if __name__ == "__main__":
    run_simulation()
