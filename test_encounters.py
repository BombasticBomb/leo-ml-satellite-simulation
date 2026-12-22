import torch
import pandas as pd
import numpy as np

from datetime import datetime, timezone
from cuda_integrator import SatellitePropagator, AtmosphereModel


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64

EPOCH = datetime(
    2025, 12, 31, 16, 35, 0,
    tzinfo=timezone.utc
)

SIMULATION_SECONDS = 3600.0
DT = 15.0
STEPS = int(SIMULATION_SECONDS / DT)

DEBRIS_ID = 13589

P_0 = 0.15696615

# Host physical properties
HOST_MASS = 12.0
HOST_AREA = 0.055
HOST_CD = 2.2

HOST_BALL_COEFF = HOST_CD * HOST_AREA / HOST_MASS

print("==============================================")
print("TWO-SATELLITE PROPAGATION")
print("==============================================")
print("Device:", DEVICE)
print("Debris NORAD ID:", DEBRIS_ID)
print("Timestep:", DT)
print("Duration:", SIMULATION_SECONDS)


# ============================================================
# LOAD THE SELECTED DEBRIS
# ============================================================

dataset = pd.read_csv("dataset.csv")

debris_row = dataset.loc[
    pd.to_numeric(dataset["norad_id"], errors="coerce") == DEBRIS_ID
]

if len(debris_row) != 1:
    raise ValueError(
        f"Expected one entry for NORAD {DEBRIS_ID}, "
        f"found {len(debris_row)}."
    )

debris_row = debris_row.iloc[0]

bstar = float(debris_row["bstar"])

if not np.isfinite(bstar) or bstar <= 0:
    raise ValueError("Invalid debris B*.")

debris_ball_coeff = torch.tensor(
    [[2.0 * bstar / P_0]],
    dtype=DTYPE,
    device=DEVICE
)

debris_elements = [{
    "mean_motion": float(debris_row["mean_motion"]),
    "eccentricity": float(debris_row["eccentricity"]),
    "inclination": float(debris_row["inclination"]),
    "raan": float(debris_row["raan"]),
    "argp": float(debris_row["arg_perigee"]),
    "mean_anomaly": float(debris_row["mean_anomaly"]),
    "bstar": bstar
}]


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
    atmosphere_file="lookup_24h_2000km.npz",
    device=DEVICE,
    dtype=DTYPE,
    t_start=EPOCH.isoformat()
)


# ============================================================
# INITIALIZE DEBRIS PROPAGATOR
# ============================================================

debris_propagator = SatellitePropagator.from_elements(
    elements=debris_elements,
    epoch=EPOCH,
    atmosphere=atmosphere,
    initialization="sgp4",
    device=DEVICE,
    dtype=DTYPE,
    ball_coeff=debris_ball_coeff
)


# ============================================================
# INITIALIZE HOST PROPAGATOR
# ============================================================

host_propagator = SatellitePropagator.from_elements(
    elements=[sat_config],
    epoch=EPOCH,
    atmosphere=atmosphere,
    initialization="keplerian",
    device=DEVICE,
    dtype=DTYPE,
    ball_coeff=HOST_BALL_COEFF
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
# PROPAGATE DEBRIS 13589
# ============================================================

print("\nPropagating debris 13589...")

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

print("\nDEBRIS 13589")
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

print(f"Minimum distance: {minimum_distance.item():.6f} km")
print(f"Time: {minimum_time:.1f} seconds")
print(f"Relative speed: {minimum_speed.item():.6f} km/s")

print("\nDEVICE CHECK")
print("Debris:", debris_positions.device)
print("Host:", host_positions.device)
print("Relative distance:", relative_distances.device)

print("\nSimulation complete.")