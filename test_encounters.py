import torch
import pandas as pd
import numpy as np

from datetime import datetime, timezone
from cuda_integrator_updated import SatellitePropagator, AtmosphereModel


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64

# Common Cartesian reference epoch: January 1, 2026, 00:00 UTC
EPOCH = datetime(
    2026, 1, 1, 0, 0, 0,
    tzinfo=timezone.utc
)

SIMULATION_SECONDS = 3600.0
DT = 15.0
STEPS = int(SIMULATION_SECONDS / DT)

DEBRIS_ID = 66625

# Host physical properties
HOST_MASS = 11.0
HOST_AREA = 0.055
HOST_CD = 2.2

HOST_BALL_COEFF = HOST_CD * HOST_AREA / HOST_MASS

print("==============================================")
print("TWO-SATELLITE PROPAGATION")
print("==============================================")
print("Device:", DEVICE)
print("Debris NORAD ID:", DEBRIS_ID)
print("Epoch:", EPOCH)
print("Timestep:", DT)
print("Duration:", SIMULATION_SECONDS)


# ============================================================
# LOAD THE SELECTED DEBRIS CARTESIAN STATE
# ============================================================

debris_data = pd.read_csv("debris.csv")

debris_row = debris_data.loc[
    pd.to_numeric(debris_data["norad_id"], errors="coerce") == DEBRIS_ID
]

if len(debris_row) != 1:
    raise ValueError(
        f"Expected one Cartesian state for NORAD {DEBRIS_ID}, "
        f"found {len(debris_row)}."
    )

debris_row = debris_row.iloc[0]

# Cartesian position: km
debris_position = torch.tensor(
    [[
        float(debris_row["x"]),
        float(debris_row["y"]),
        float(debris_row["z"])
    ]],
    dtype=DTYPE,
    device=DEVICE
)

# Cartesian velocity: km/s
debris_velocity = torch.tensor(
    [[
        float(debris_row["vx"]),
        float(debris_row["vy"]),
        float(debris_row["vz"])
    ]],
    dtype=DTYPE,
    device=DEVICE
)

# Ballistic coefficient: Cd*A/m, m^2/kg
debris_ball_coeff = torch.tensor(
    [[float(debris_row["ball_coeff"])]],
    dtype=DTYPE,
    device=DEVICE
)


# ============================================================
# EXTRACT ASSOCIATED HOST CONFIGURATION
# ============================================================

training_data = pd.read_csv("training.csv")

host_row = training_data.loc[
    pd.to_numeric(training_data["id"], errors="coerce") == DEBRIS_ID
]

if host_row.empty:
    raise ValueError(
        f"No training configuration found for NORAD {DEBRIS_ID}."
    )

host_row = host_row.iloc[0]

sat_config = {
    "a": float(host_row["a"]) * 1000.0,
    "eccentricity": float(host_row["eccen"]),
    "inclination": float(host_row["incln"]),
    "raan": float(host_row["raan"]),
    "argp": float(host_row["aper"]),
    "true_anomaly": float(host_row["true_an"])
}

print("\nHost configuration:")
for key, value in sat_config.items():
    print(f"{key}: {value}")


# ============================================================
# ATMOSPHERE MODEL
# ============================================================

atmosphere = AtmosphereModel(
    atmosphere_file="lookup_24h_simulation.npz",
    device=DEVICE,
    dtype=DTYPE,
    t_start=EPOCH.isoformat()
)


# ============================================================
# INITIALIZE DEBRIS PROPAGATOR DIRECTLY FROM CARTESIAN STATE
# ============================================================

debris_propagator = SatellitePropagator(
    positions=debris_position,
    velocities=debris_velocity,
    epoch=EPOCH,
    atmosphere=atmosphere,
    device=DEVICE,
    dtype=DTYPE,
    ball_coeff=debris_ball_coeff
)


# ============================================================
# INITIALIZE HOST PROPAGATOR
# ============================================================

host_ball_coeff = torch.tensor(
    [[HOST_BALL_COEFF]],
    dtype=DTYPE,
    device=DEVICE
)

host_propagator = SatellitePropagator.from_elements(
    elements=[sat_config],
    epoch=EPOCH,
    atmosphere=atmosphere,
    initialization="keplerian",
    device=DEVICE,
    dtype=DTYPE,
    ball_coeff=host_ball_coeff
)


# ============================================================
# SAVE INITIAL STATES
# ============================================================

debris_initial_state = {
    "time": EPOCH,
    "position": debris_propagator.get_positions().clone(),
    "velocity": debris_propagator.get_velocities().clone()
}

host_initial_state = {
    "time": EPOCH,
    "position": host_propagator.get_positions().clone(),
    "velocity": host_propagator.get_velocities().clone()
}


# ============================================================
# PROPAGATE DEBRIS
# ============================================================

print("\nPropagating debris", DEBRIS_ID, "...")

debris_history = debris_propagator.propagate(
    steps=STEPS,
    dt=DT,
    save_every=1,
    print_every=60
)

debris_history.insert(0, debris_initial_state)


# ============================================================
# PROPAGATE HOST SATELLITE
# ============================================================

print("\nPropagating host satellite...")

host_history = host_propagator.propagate(
    steps=STEPS,
    dt=DT,
    save_every=1,
    print_every=60
)

host_history.insert(0, host_initial_state)


# ============================================================
# EXTRACT TRAJECTORIES
# ============================================================

debris_positions = torch.stack([
    state["position"] for state in debris_history
])

debris_velocities = torch.stack([
    state["velocity"] for state in debris_history
])

host_positions = torch.stack([
    state["position"] for state in host_history
])

host_velocities = torch.stack([
    state["velocity"] for state in host_history
])


# ============================================================
# COMPARE THE TWO INDEPENDENT TRAJECTORIES
# ============================================================

relative_positions = debris_positions - host_positions
relative_velocities = debris_velocities - host_velocities

relative_distances = torch.linalg.vector_norm(
    relative_positions,
    dim=2
)

relative_speeds = torch.linalg.vector_norm(
    relative_velocities,
    dim=2
)

minimum_index = torch.argmin(relative_distances[:, 0])

minimum_distance = relative_distances[minimum_index, 0]
minimum_speed = relative_speeds[minimum_index, 0]

minimum_time = minimum_index.item() * DT


# ============================================================
# RESULTS
# ============================================================

print("\n==============================================")
print("PROPAGATION RESULTS")
print("==============================================")

print("\nDEBRIS", DEBRIS_ID)
print("Initial position:", debris_positions[0])
print("Final position:", debris_positions[-1])
print("Initial velocity:", debris_velocities[0])
print("Final velocity:", debris_velocities[-1])

print("\nHOST SATELLITE")
print("Initial position:", host_positions[0])
print("Final position:", host_positions[-1])
print("Initial velocity:", host_velocities[0])
print("Final velocity:", host_velocities[-1])

print("\n==============================================")
print("CLOSEST SAMPLED APPROACH")
print("==============================================")

print(f"Minimum distance: {(minimum_distance.item()*1000):.6f} m")
print(f"Time: {minimum_time:.1f} seconds")
print(f"Relative speed: {(minimum_speed.item()*1000):.6f} m/s")

print("\nDEVICE CHECK")
print("Debris:", debris_positions.device)
print("Host:", host_positions.device)
print("Relative distance:", relative_distances.device)

print("\nSimulation complete.")