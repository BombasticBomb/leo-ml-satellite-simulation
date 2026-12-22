
import torch
import numpy as np
import pandas as pd

from cuda_integrator import SatellitePropagator, AtmosphereModel
from datetime import datetime, timezone


# ============================================================
# CONFIGURATION
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

dtype = torch.float64

epoch = datetime(
    2025, 12, 31, 16, 35, 0,
    tzinfo=timezone.utc
)

SIMULATION_SECONDS = 3600.0
DT = 15.0
STEPS = int(SIMULATION_SECONDS / DT)

radius_earth_equatorial = 6378.137
p_0 = 0.15696615

TOP_K = 15

# Host physical properties
HOST_MASS = 12.0
HOST_AREA = 0.055
HOST_CD = 2.2

HOST_BALL_COEFF = (
    HOST_CD * HOST_AREA / HOST_MASS
)

print("==============================================")
print("CONJUNCTION SCREENING SIMULATION")
print("==============================================")
print("Device:", device)
print("Data type:", dtype)
print("Timestep:", DT, "seconds")
print("Simulation duration:", SIMULATION_SECONDS, "seconds")
print("Number of steps:", STEPS)
print("Host Cd*A/m:", HOST_BALL_COEFF)


# ============================================================
# DEBRIS DATA
# ============================================================

debris_data = pd.read_csv("dataset.csv")


# ============================================================
# FILTER DEBRIS CATALOG
# ============================================================

filter_columns = [
    "norad_id",
    "eccentricity",
    "bstar"
]

for col in filter_columns:
    debris_data[col] = pd.to_numeric(
        debris_data[col],
        errors="coerce"
    )

# Remove missing values.
debris_data = debris_data.dropna(
    subset=filter_columns
).copy()

# Remove non-finite values.
finite_mask = np.isfinite(
    debris_data[filter_columns].to_numpy(
        dtype=np.float64
    )
).all(axis=1)

debris_data = debris_data.loc[
    finite_mask
].copy()

# Require:
# NORAD ID > 0
# B* > 0
# 0 <= eccentricity < 1

valid_mask = (
    (debris_data["norad_id"] > 0)
    & (debris_data["bstar"] > 0.0)
    & (debris_data["eccentricity"] >= 0.0)
    & (debris_data["eccentricity"] < 1.0)
)

debris_data = debris_data.loc[
    valid_mask
].copy()

debris_data = debris_data.reset_index(
    drop=True
)

print("\n========== DEBRIS FILTERING ==========")
print("Remaining debris objects:", len(debris_data))
print("Minimum B*:", debris_data["bstar"].min())
print("Minimum eccentricity:", debris_data["eccentricity"].min())
print("Maximum eccentricity:", debris_data["eccentricity"].max())

print(
    "Negative or zero B* objects remaining:",
    (debris_data["bstar"] <= 0).sum()
)

print(
    "Invalid eccentricity objects remaining:",
    (
        (debris_data["eccentricity"] < 0)
        | (debris_data["eccentricity"] >= 1)
    ).sum()
)


# ============================================================
# CONVERT DEBRIS DATA TO GPU TENSORS
# ============================================================

norad_id = torch.as_tensor(
    debris_data["norad_id"].to_numpy(),
    dtype=torch.int64,
    device=device
)

eccen_debris = torch.as_tensor(
    debris_data["eccentricity"].to_numpy(),
    dtype=dtype,
    device=device
)

incln_debris = torch.as_tensor(
    debris_data["inclination"].to_numpy(),
    dtype=dtype,
    device=device
)

raan_debris = torch.as_tensor(
    debris_data["raan"].to_numpy(),
    dtype=dtype,
    device=device
)

aper_debris = torch.as_tensor(
    debris_data["arg_perigee"].to_numpy(),
    dtype=dtype,
    device=device
)

mean_an_debris = torch.as_tensor(
    debris_data["mean_anomaly"].to_numpy(),
    dtype=dtype,
    device=device
)

mean_motion_debris = torch.as_tensor(
    debris_data["mean_motion"].to_numpy(),
    dtype=dtype,
    device=device
)

bstar_debris = torch.as_tensor(
    debris_data["bstar"].to_numpy(),
    dtype=dtype,
    device=device
)

# Convert B* to Cd*A/m using your existing convention.
ballistic_debris = (2.0 * bstar_debris) / p_0

if not torch.all(torch.isfinite(ballistic_debris)):
    raise ValueError("Non-finite debris ballistic coefficients.")

if torch.any(ballistic_debris <= 0):
    raise ValueError(
        "Non-positive ballistic coefficient found. "
        "Check the debris catalog filtering."
    )

NUM_DEBRIS = norad_id.numel()

print("\nNumber of debris objects:", NUM_DEBRIS)


# ============================================================
# HOST SATELLITE CONFIGURATIONS
# ============================================================

training_data = pd.read_csv("training.csv")

encounter_id = torch.as_tensor(
    training_data["id"].to_numpy(),
    dtype=torch.int64,
    device=device
)

encounter_hour = torch.as_tensor(
    training_data["encounter_hour"].to_numpy(),
    dtype=torch.int64,
    device=device
)

sem_maj_ax_sat = torch.as_tensor(
    training_data["a"].to_numpy(),
    dtype=dtype,
    device=device
)

eccen_sat = torch.as_tensor(
    training_data["eccen"].to_numpy(),
    dtype=dtype,
    device=device
)

incln_sat = torch.as_tensor(
    training_data["incln"].to_numpy(),
    dtype=dtype,
    device=device
)

raan_sat = torch.as_tensor(
    training_data["raan"].to_numpy(),
    dtype=dtype,
    device=device
)

aper_sat = torch.as_tensor(
    training_data["aper"].to_numpy(),
    dtype=dtype,
    device=device
)

true_an_sat = torch.as_tensor(
    training_data["true_an"].to_numpy(),
    dtype=dtype,
    device=device
)


# ============================================================
# ATMOSPHERE MODEL
# ============================================================

atmosphere = AtmosphereModel(
    atmosphere_file="lookup_24h_2000km.npz",
    device=device,
    dtype=dtype,
    t_start=epoch.isoformat()
)


# ============================================================
# INITIALIZE DEBRIS
# ============================================================

debris_elements = []

for i in range(NUM_DEBRIS):

    debris_elements.append({
        "mean_motion": mean_motion_debris[i].item(),
        "eccentricity": eccen_debris[i].item(),
        "inclination": incln_debris[i].item(),
        "raan": raan_debris[i].item(),
        "argp": aper_debris[i].item(),
        "mean_anomaly": mean_an_debris[i].item(),
        "bstar": bstar_debris[i].item()
    })


# ============================================================
# DEBRIS PROPAGATOR
# ============================================================

debris_propagator = SatellitePropagator.from_elements(
    elements=debris_elements,
    epoch=epoch,
    atmosphere=atmosphere,
    initialization="sgp4",
    device=device,
    dtype=dtype,
    ball_coeff=ballistic_debris
)


# ============================================================
# INITIAL DEBRIS STATE (t = 0)
# ============================================================

debris_initial_state = {
    "time": epoch,
    "position": debris_propagator.get_positions(),
    "velocity": debris_propagator.get_velocities()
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
# HOST SATELLITE CONFIGURATION
# ============================================================

sat_config = {
    "a": 7450.278618185968 * 1000.0,  # km -> meters
    "eccentricity": 0.11556679303700958,
    "inclination": 1.4213684059989178,
    "raan": 3.6860463605612837,
    "argp": 2.184778566103486,
    "true_anomaly": 4.517871545837451
}


# ============================================================
# INITIALIZE HOST
# ============================================================

host_propagator = SatellitePropagator.from_elements(
    elements=[sat_config],
    epoch=epoch,
    atmosphere=atmosphere,
    initialization="keplerian",
    device=device,
    dtype=dtype,
    ball_coeff=HOST_BALL_COEFF
)


# ============================================================
# INITIAL HOST STATE (t = 0)
# ============================================================

host_initial_state = {
    "time": epoch,
    "position": host_propagator.get_positions(),
    "velocity": host_propagator.get_velocities()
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

assert debris_positions.device == device
assert debris_velocities.device == device
assert host_positions.device == device
assert host_velocities.device == device

print("\nTrajectory tensor dimensions:")
print("Debris positions:", debris_positions.shape)
print("Debris velocities:", debris_velocities.shape)
print("Host positions:", host_positions.shape)
print("Host velocities:", host_velocities.shape)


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

# For every debris object, find its minimum sampled
# separation over the entire simulation.

minimum_distances, closest_indices = torch.min(
    relative_distances,
    dim=0
)

# Select the K debris objects with the smallest
# minimum sampled separation.

k = min(TOP_K, NUM_DEBRIS)

top_distances, top_debris_indices = torch.topk(
    minimum_distances,
    k=k,
    largest=False
)

# Corresponding time indices.

top_tca_indices = closest_indices[top_debris_indices]

# Relative speed at each object's minimum sampled separation.

top_tca_speeds = relative_speeds[
    top_tca_indices,
    top_debris_indices
]

# Initial state is index 0, so no +1 is necessary.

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
        f"{top_distances[i].item():.6f} km | "
        f"Time: {top_tca_times[i].item():.1f} s | "
        f"Relative Speed: {top_tca_speeds[i].item():.6f} km/s"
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
