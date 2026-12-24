
import torch
import numpy as np
import pandas as pd

from cuda_integrator_updated import SatellitePropagator, AtmosphereModel
from datetime import datetime, timezone


# ============================================================
# CONFIGURATION
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

dtype = torch.float64

# Common Cartesian reference epoch
epoch = datetime(
    2026, 1, 1, 0, 0, 0,
    tzinfo=timezone.utc
)

SIMULATION_SECONDS = 3600.0 * 2 #Hours
DT = 15.0
STEPS = int(SIMULATION_SECONDS / DT)

radius_earth_equatorial = 6378.137

TOP_K = 15

# Host physical properties
HOST_MASS = 11.0
HOST_AREA = 0.055
HOST_CD = 2.2
index = 100

HOST_BALL_COEFF = (
    HOST_CD * HOST_AREA / HOST_MASS
)

print("==============================================")
print("CONJUNCTION SCREENING SIMULATION")
print("==============================================")
print("Device:", device)
print("Data type:", dtype)
print("Epoch:", epoch)
print("Timestep:", DT, "seconds")
print("Simulation duration:", SIMULATION_SECONDS, "seconds")
print("Number of steps:", STEPS)
print("Host Cd*A/m:", HOST_BALL_COEFF)


# ============================================================
# LOAD SYNCHRONIZED CARTESIAN DEBRIS DATA
# ============================================================

debris_data = pd.read_csv("debris.csv")

required_columns = [
    "norad_id",
    "x",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
    "ball_coeff"
]

missing_columns = [
    col for col in required_columns
    if col not in debris_data.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in debris.csv: {missing_columns}"
    )

# Convert required columns to numeric.
for col in required_columns:
    debris_data[col] = pd.to_numeric(
        debris_data[col],
        errors="coerce"
    )

# Remove rows with missing or non-finite Cartesian data.
finite_mask = np.isfinite(
    debris_data[required_columns].to_numpy(
        dtype=np.float64
    )
).all(axis=1)

debris_data = debris_data.loc[
    finite_mask
].copy()

# Require valid NORAD IDs and positive ballistic coefficients.
valid_mask = (
    (debris_data["norad_id"] > 0)
    & (debris_data["ball_coeff"] > 0.0)
)

debris_data = debris_data.loc[
    valid_mask
].copy()

debris_data = debris_data.reset_index(drop=True)

if debris_data.empty:
    raise ValueError("No valid Cartesian debris states found.")

if debris_data["norad_id"].duplicated().any():
    raise ValueError(
        "Duplicate NORAD IDs found in debris.csv."
    )

print("\n========== CARTESIAN DEBRIS DATA ==========")
print("Remaining debris objects:", len(debris_data))
print("Minimum ballistic coefficient:", debris_data["ball_coeff"].min())
print("Maximum ballistic coefficient:", debris_data["ball_coeff"].max())


# ============================================================
# CONVERT CARTESIAN DEBRIS DATA TO TENSORS
# ============================================================

norad_id = torch.as_tensor(
    debris_data["norad_id"].to_numpy(),
    dtype=torch.int64,
    device=device
)

debris_positions_initial = torch.as_tensor(
    debris_data[["x", "y", "z"]].to_numpy(
        dtype=np.float64
    ),
    dtype=dtype,
    device=device
)

debris_velocities_initial = torch.as_tensor(
    debris_data[["vx", "vy", "vz"]].to_numpy(
        dtype=np.float64
    ),
    dtype=dtype,
    device=device
)

ballistic_debris = torch.as_tensor(
    debris_data["ball_coeff"].to_numpy(
        dtype=np.float64
    ),
    dtype=dtype,
    device=device
).reshape(-1, 1)

if not torch.all(torch.isfinite(debris_positions_initial)):
    raise ValueError("Non-finite debris positions found.")

if not torch.all(torch.isfinite(debris_velocities_initial)):
    raise ValueError("Non-finite debris velocities found.")

if not torch.all(torch.isfinite(ballistic_debris)):
    raise ValueError("Non-finite debris ballistic coefficients.")

if torch.any(ballistic_debris <= 0):
    raise ValueError("Non-positive debris ballistic coefficient found.")

NUM_DEBRIS = norad_id.numel()

print("\nNumber of debris objects:", NUM_DEBRIS)
print("Initial position tensor:", debris_positions_initial.shape)
print("Initial velocity tensor:", debris_velocities_initial.shape)
print("Ballistic coefficient tensor:", ballistic_debris.shape)


# ============================================================
# HOST SATELLITE CONFIGURATIONS
# ============================================================

training_data = pd.read_csv("training.csv")

required_training_columns = [
    "id",
    "encounter_hour",
    "a",
    "eccen",
    "incln",
    "raan",
    "aper",
    "true_an"
]

missing_training_columns = [
    col for col in required_training_columns
    if col not in training_data.columns
]

if missing_training_columns:
    raise ValueError(
        f"Missing columns in training.csv: {missing_training_columns}"
    )

# Select host configuration.
index = index - 2 #Just scaler to show the vscode csv row number for my own convenience

if index < 0 or index >= len(training_data):
    raise IndexError(
        f"Host configuration index {index} is outside "
        f"the training dataset of {len(training_data)} rows."
    )

host_row = training_data.iloc[index]

selected_debris_id = int(host_row["id"])

encounter_hour = int(host_row["encounter_hour"])

sat_config = {
    "a": float(host_row["a"]) * 1000.0,  # km -> meters
    "eccentricity": float(host_row["eccen"]),
    "inclination": float(host_row["incln"]),
    "raan": float(host_row["raan"]),
    "argp": float(host_row["aper"]),
    "true_anomaly": float(host_row["true_an"])
}

print("\n========== SELECTED HOST CONFIGURATION ==========")
print("Training row:", index)
print("Associated debris NORAD ID:", selected_debris_id)
print("Encounter hour:", encounter_hour)

for key, value in sat_config.items():
    print(f"{key}: {value}")


# ============================================================
# ATMOSPHERE MODEL
# ============================================================

atmosphere = AtmosphereModel(
    atmosphere_file="lookup_24h_simulation.npz",
    device=device,
    dtype=dtype,
    t_start=epoch.isoformat()
)


# ============================================================
# INITIALIZE DEBRIS DIRECTLY FROM CARTESIAN STATES
# ============================================================

debris_propagator = SatellitePropagator(
    positions=debris_positions_initial,
    velocities=debris_velocities_initial,
    epoch=epoch,
    atmosphere=atmosphere,
    device=device,
    dtype=dtype,
    ball_coeff=ballistic_debris
)


# ============================================================
# INITIAL DEBRIS STATE (t = 0)
# ============================================================

debris_initial_state = {
    "time": epoch,
    "position": debris_propagator.get_positions().clone(),
    "velocity": debris_propagator.get_velocities().clone()
}


# ============================================================
# PROPAGATE DEBRIS
# ============================================================

print("\nPropagating debris catalog...")

debris_history = debris_propagator.propagate(
    steps=STEPS,
    dt=DT,
    save_every=1,
    print_every=60
)

# Include the initial state.
debris_history.insert(0, debris_initial_state)


# ============================================================
# INITIALIZE HOST
# ============================================================

host_ball_coeff = torch.tensor(
    [[HOST_BALL_COEFF]],
    dtype=dtype,
    device=device
)

host_propagator = SatellitePropagator.from_elements(
    elements=[sat_config],
    epoch=epoch,
    atmosphere=atmosphere,
    initialization="keplerian",
    device=device,
    dtype=dtype,
    ball_coeff=host_ball_coeff
)


# ============================================================
# INITIAL HOST STATE (t = 0)
# ============================================================

host_initial_state = {
    "time": epoch,
    "position": host_propagator.get_positions().clone(),
    "velocity": host_propagator.get_velocities().clone()
}


# ============================================================
# PROPAGATE HOST
# ============================================================

print("\nPropagating host satellite...")

host_history = host_propagator.propagate(
    steps=STEPS,
    dt=DT,
    save_every=1,
    print_every=60
)

# Include the initial state.
host_history.insert(0, host_initial_state)


# ============================================================
# STACK TRAJECTORIES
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
# VALIDATE TENSOR DIMENSIONS
# ============================================================

assert debris_positions.shape == (
    STEPS + 1, NUM_DEBRIS, 3
)

assert debris_velocities.shape == (
    STEPS + 1, NUM_DEBRIS, 3
)

assert host_positions.shape == (
    STEPS + 1, 1, 3
)

assert host_velocities.shape == (
    STEPS + 1, 1, 3
)


# ============================================================
# DEVICE DIAGNOSTICS
# ============================================================

print("\n========== DEVICE DIAGNOSTICS ==========")

print("Requested device:", device)

print("Debris initial position:", debris_initial_state["position"].device)
print("Debris history position:", debris_history[0]["position"].device)
print("Debris final position:", debris_history[-1]["position"].device)

print("Host initial position:", host_initial_state["position"].device)
print("Host history position:", host_history[0]["position"].device)
print("Host final position:", host_history[-1]["position"].device)

print("Stacked debris positions:", debris_positions.device)
print("Stacked debris velocities:", debris_velocities.device)
print("Stacked host positions:", host_positions.device)
print("Stacked host velocities:", host_velocities.device)


# ============================================================
# RELATIVE POSITION AND VELOCITY
# ============================================================

relative_positions = (
    debris_positions - host_positions
)

relative_velocities = (
    debris_velocities - host_velocities
)


# ============================================================
# RELATIVE DISTANCE AND SPEED
# ============================================================

relative_distances = torch.linalg.vector_norm(
    relative_positions,
    dim=2
)

relative_speeds = torch.linalg.vector_norm(
    relative_velocities,
    dim=2
)


# ============================================================
# PRINT COMPLETE TRAJECTORIES
# ============================================================

print("\nDEBRIS POSITIONS:")
print(debris_positions)

print("\nDEBRIS VELOCITIES:")
print(debris_velocities)

print("\nHOST POSITIONS:")
print(host_positions)

print("\nHOST VELOCITIES:")
print(host_velocities)

print("\nRELATIVE POSITIONS:")
print(relative_positions)

print("\nRELATIVE VELOCITIES:")
print(relative_velocities)

print("\nRELATIVE DISTANCES:")
print(relative_distances)

print("\nRELATIVE SPEEDS:")
print(relative_speeds)


# ============================================================
# FIND TOP K CLOSEST SAMPLED APPROACHES
# ============================================================

minimum_distances, closest_indices = torch.min(
    relative_distances,
    dim=0
)

k = min(TOP_K, NUM_DEBRIS)

top_distances, top_debris_indices = torch.topk(
    minimum_distances,
    k=k,
    largest=False
)

top_tca_indices = closest_indices[top_debris_indices]

top_tca_speeds = relative_speeds[
    top_tca_indices,
    top_debris_indices
]

top_tca_times = top_tca_indices.to(dtype) * DT


# ============================================================
# PRINT TOP K DEBRIS OBJECTS
# ============================================================

print("\n==============================================")
print(f"TOP {k} CLOSEST SAMPLED DEBRIS APPROACHES")
print("==============================================")

for i in range(k):

    debris_idx = top_debris_indices[i]

    print(
        f"Rank: {i + 1:2d} | "
        f"NORAD ID: {norad_id[debris_idx].item():.0f} | "
        f"Minimum Sampled Distance: "
        f"{(top_distances[i].item()*1000):.6f} m | "
        f"Time: {top_tca_times[i].item():.1f} s | "
        f"Relative Speed: {(top_tca_speeds[i].item()*1000):.6f} m/s"
    )


# ============================================================
# FINAL DEVICE CHECK
# ============================================================

print("\n==============================================")
print("FINAL DEVICE CHECK")
print("==============================================")

print("Debris positions:", debris_positions.device)
print("Debris velocities:", debris_velocities.device)
print("Host positions:", host_positions.device)
print("Host velocities:", host_velocities.device)
print("Relative positions:", relative_positions.device)
print("Relative velocities:", relative_velocities.device)
print("Relative distances:", relative_distances.device)
print("Relative speeds:", relative_speeds.device)

print("\nSimulation complete.")
