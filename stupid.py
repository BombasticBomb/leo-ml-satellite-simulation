
import torch
import math
import numpy as np
import satkit as sk

from datetime import datetime, timezone, timedelta
from cuda_integrator import SatellitePropagator, AtmosphereModel
from vis import OrbitVisualizer  # Change to your visualizer module

# ============================================================
# 1. CONFIGURATION
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

dtype = torch.float64

epoch = datetime(
    2025, 12, 31, 16, 35, 0,
    tzinfo=timezone.utc
)

dt = 15.0
steps = 240 * 24 * 3  # One hour

radius_earth_equatorial = 6378.137

# ============================================================
# 2. SYSTEM INFORMATION
# ============================================================

print("=" * 60)
print("LEO SATELLITE SIMULATION")
print("=" * 60)

print("PyTorch:", torch.__version__)
print("Device:", device)
print("CUDA available:", torch.cuda.is_available())
print("Precision:", dtype)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("=" * 60)

# ============================================================
# 3. ATMOSPHERE MODEL
# ============================================================

atmosphere = AtmosphereModel(
    atmosphere_file="lookup_24h_2000km.npz",
    device=device,
    dtype=dtype,
    t_start=epoch.isoformat()
)

# ============================================================
# 4. KEPLERIAN ORBITAL ELEMENTS
# ============================================================

kep = sk.kepler(
    a=15000000.0,             # 15,000 km (meters)
    eccen=0.5,
    incl=math.radians(90.6),
    raan=math.radians(45.0),
    argp=math.radians(180.0),
    nu=math.radians(0.0)
)

# ============================================================
# 5. KEPLERIAN TO CARTESIAN
# ============================================================

r_vec, v_vec = kep.to_pv()

position = np.asarray(
    r_vec, dtype=np.float64
).reshape(1, 3) / 1000.0

velocity = np.asarray(
    v_vec, dtype=np.float64
).reshape(1, 3) / 1000.0

# ============================================================
# 6. INITIALIZE SATELLITE PROPAGATOR
# ============================================================

satellite = SatellitePropagator(
    positions=position,
    velocities=velocity,
    epoch=epoch,
    atmosphere=atmosphere,
    device=device,
    dtype=dtype
)

# ============================================================
# 7. INITIAL SATELLITE STATE
# ============================================================

r_sat = np.asarray(
    satellite.get_positions()
).reshape(3)

v_sat = np.asarray(
    satellite.get_velocities()
).reshape(3)

print("\nINITIAL STATE")
print("-" * 60)

print("Position (km):", r_sat)
print("Velocity (km/s):", v_sat)

# ============================================================
# 8. INITIALIZE ORBIT VISUALIZER
# ============================================================

visualizer = OrbitVisualizer(
    states=[
        np.concatenate((r_sat, v_sat))
    ],
    earth_texture_path="earth_texture.jpeg",
    spin_duration=86164.0905,
    satellite_spin=True,
    earth_spin=True,
)

print("\nOpening orbit visualization...")

visualizer.plotter.show(
    interactive=True,
    auto_close=False,
    interactive_update=True,
)

# ============================================================
# 9. ORBIT PROPAGATION WITH LIVE VISUALIZATION
# ============================================================

date = epoch

print("\nSTARTING PROPAGATION")
print("-" * 60)

for step in range(steps):

    # Advance the existing satellite state
    satellite.propagate(
        steps=1,
        dt=dt,
        print_every=1000
    )

    date += timedelta(seconds=dt)

    # Retrieve updated position and velocity
    r_sat = np.asarray(
        satellite.get_positions()
    ).reshape(3)

    v_sat = np.asarray(
        satellite.get_velocities()
    ).reshape(3)

    # Update visualization 
    if step % 4 == 0 or step == steps - 1:

        visualizer.update(
            states=[
                np.concatenate((r_sat, v_sat))
            ],
            elapsed_time=(step + 1) * dt,
            render=False,
            freeze=False,
        )

        visualizer.process_events()

        altitude = (
            np.linalg.norm(r_sat)
            - radius_earth_equatorial
        )

        print(
            f"Step {step + 1}/{steps} | "
            f"Position: {r_sat} km | "
            f"Altitude: {altitude:.2f} km"
        )

# ============================================================
# 10. FINAL STATE
# ============================================================

print("\nFINAL SATELLITE STATE")
print("-" * 60)

print("Final position (km):", r_sat)
print("Final velocity (km/s):", v_sat)

print("\nSIMULATION COMPLETE")
print("=" * 60)

# ============================================================
# 11. KEEP VISUALIZATION OPEN
# ============================================================

visualizer.plotter.show(
    interactive=True,
    auto_close=False,
)
