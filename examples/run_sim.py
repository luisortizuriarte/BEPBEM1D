import numpy as np
import os
import sys

# Ensure package can be loaded when executing script directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def run_simulation():
    from bep_bem_offline import BepBem1DModel
    import matplotlib.pyplot as plt

    print("Setting up 1D Offline BEP/BEM Simulation...")

    # 1. Forcing Data Setup (24 hours, dt = 300 s, total 288 steps)
    dt = 300.0  # seconds
    total_steps = int(24 * 3600 / dt)
    time_hours = np.arange(total_steps) * dt / 3600.0

    # Synthetic diurnal cycle forcing (peak solar radiation 800 W/m2 at 12:00)
    solar_rad = np.maximum(0.0, 800.0 * np.sin((time_hours - 6.0) * np.pi / 12.0))
    solar_zenith = np.arccos(np.maximum(0.0, np.sin((time_hours - 6.0) * np.pi / 12.0)))
    solar_azimuth = (time_hours - 12.0) * np.pi / 12.0  # hour angle as azimuth proxy

    # Atmospheric air temperature: 20 C min at 03:00, 35 C peak at 15:00
    t_outdoor_base = 293.15 + 7.5 + 7.5 * np.sin((time_hours - 9.0) * np.pi / 12.0)
    q_outdoor = np.full(total_steps, 0.008)  # 8 g/kg specific humidity
    p_outdoor = np.full(total_steps, 101300.0)  # sea-level pressure [Pa]
    rho_outdoor = p_outdoor / (287.0 * t_outdoor_base)

    # Constant horizontal wind and downwelling longwave radiation
    u_wind = np.full(total_steps, 2.0)
    v_wind = np.zeros(total_steps)
    glw = np.full(total_steps, 350.0)

    # Initialize BEP/BEM model (Category 3: Commercial / Industrial, bins from 15 m to 30 m)
    model = BepBem1DModel(urban_category=3, initial_temp=295.0, initial_humidity=0.005)

    print(f"Initialized Category {model.params.category_id}: {model.params['name']}")
    for idx, (b, pct) in enumerate(zip(model.buildings, model.building_percentages)):
        print(f"  Building Bin {idx + 1}: Height = {b.nlev * model.canyon.dz_u:.1f}m, Floors = {b.nlev}, Weight = {pct:.2%}")

    tallest_building = model.buildings[-1]
    n_floors_tallest = tallest_building.nlev
    mid_floor_idx = n_floors_tallest // 2 - 1  # Floor 3 (0-indexed: 2) for 6-floor building
    top_floor_idx = n_floors_tallest - 1       # Floor 6 (0-indexed: 5) under the roof

    # Variables to track
    t_indoor_floor1 = []
    t_indoor_mid = []
    t_indoor_top = []
    t_road_track = []
    t_roof_track = []
    hvac_sens_track = []
    electricity_track = []
    coupling_bt_track = []
    coupling_bac_track = []

    all_floor_min = np.inf
    all_floor_max = -np.inf

    # 2. Simulation Loop
    print("Running simulation loop...")
    for step_idx in range(total_steps):
        hr = time_hours[step_idx]

        nz = model.canyon.nz_u
        u_arr = np.full(nz, u_wind[step_idx])
        v_arr = np.full(nz, v_wind[step_idx])
        t_arr = np.full(nz, t_outdoor_base[step_idx])
        q_arr = np.full(nz, q_outdoor[step_idx])
        rho_arr = np.full(nz, rho_outdoor[step_idx])
        p_arr = np.full(nz, p_outdoor[step_idx])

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
            solar_azimuth=solar_azimuth[step_idx],
        )

        coefs = model.get_wrf_coefficients(t_arr, q_arr, rho_arr)

        # Track bottom, mid, and top floors of the tallest building (6 floors, 30 m)
        t_indoor_floor1.append(tallest_building.t_indoor[0] - 273.15)
        t_indoor_mid.append(tallest_building.t_indoor[mid_floor_idx] - 273.15)
        t_indoor_top.append(tallest_building.t_indoor[top_floor_idx] - 273.15)

        for b in model.buildings:
            all_floor_min = min(all_floor_min, float(np.min(b.t_indoor - 273.15)))
            all_floor_max = max(all_floor_max, float(np.max(b.t_indoor - 273.15)))

        t_road_track.append(model.canyon.road.temp[-1] - 273.15)
        t_roof_track.append(tallest_building.roof.temp[-1] - 273.15)

        total_floor_area = tallest_building.nlev * tallest_building.floor_area
        hvac_sens_track.append(float(np.sum(tallest_building.sensible_ac)) / total_floor_area)
        electricity_track.append(float(np.sum(tallest_building.electricity_ac)) / total_floor_area)

        # Bottom-level net explicit thermal tendency b_t [K/s] and AC contribution b_ac [K/s]
        net_tendency_0 = coefs["a_t"][0] * t_arr[0] + coefs["b_t"][0]
        coupling_bt_track.append(net_tendency_0)
        coupling_bac_track.append(coefs["b_ac"][0])

    print(f"Summary across all building bins/floors: Indoor Temp range = [{all_floor_min:.2f}, {all_floor_max:.2f}] °C")
    print(f"Road Surface Temp range = [{min(t_road_track):.2f}, {max(t_road_track):.2f}] °C")
    print(f"Roof Surface Temp range = [{min(t_roof_track):.2f}, {max(t_roof_track):.2f}] °C")
    print("Simulation complete! Generating plots...")

    # 3. Visualization
    fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    # Panel 1: Temperatures
    axs[0].plot(time_hours, t_outdoor_base - 273.15, "k--", label="Outdoor Air Temp", alpha=0.7)
    axs[0].plot(time_hours, t_road_track, "brown", label="Road Surface Temp")
    axs[0].plot(time_hours, t_roof_track, "red", label=f"Roof Surface Temp ({n_floors_tallest * 5}m Bldg)")
    axs[0].plot(time_hours, t_indoor_floor1, "blue", label="Indoor Air (Floor 1)")
    axs[0].plot(time_hours, t_indoor_mid, "cyan", linestyle="-.", label=f"Indoor Air (Floor {mid_floor_idx + 1})")
    axs[0].plot(time_hours, t_indoor_top, "navy", linestyle=":", label=f"Indoor Air (Floor {top_floor_idx + 1}, Top)")
    axs[0].set_ylabel("Temperature (°C)")
    axs[0].set_title(f"1D Offline BEP/BEM Simulation Results (Category 3, {n_floors_tallest}-Floor Tallest Bin)")
    axs[0].grid(True, linestyle=":")
    axs[0].legend(loc="upper right")

    # Panel 2: HVAC Power Demands (normalized by total conditioned floor area)
    axs[1].plot(time_hours, hvac_sens_track, "crimson", label="AC Sensible Rejection (W/m² total floor area)")
    axs[1].plot(time_hours, electricity_track, "orange", label="HVAC Electricity Consumption (W/m² total floor area)")
    axs[1].set_ylabel("Power Density (W/m²)")
    axs[1].grid(True, linestyle=":")
    axs[1].legend(loc="upper right")

    # Panel 3: Bottom-Level PBL Thermal Coupling Tendencies
    axs[2].plot(time_hours, coupling_bt_track, "purple", label="Net Sensible Heating Tendency b_t [K/s]")
    axs[2].plot(time_hours, coupling_bac_track, "magenta", linestyle="--", label="AC Waste Heat Contribution b_ac [K/s]")
    axs[2].axhline(0.0, color="gray", linewidth=0.8, alpha=0.6)
    axs[2].set_ylabel("Heating Tendency (K/s)")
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
