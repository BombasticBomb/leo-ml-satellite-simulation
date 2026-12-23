import gc
import numpy as np
import pandas as pd
import torch

from cuda_integrator_updated import (
    AtmosphereModel,
    SatellitePropagator,
)


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_FILE = "dataset.csv"
CARTESIAN_DATASET_FILE = "debris_cartesian_jan1_2026.csv"
ATMOSPHERE_FILE = "lookup_48h_preparation.npz"

EPOCH_DATE = "2025-12-31"
ATMOSPHERE_START = "2025-12-31T00:00:00"
TARGET_EPOCH = pd.Timestamp("2026-01-01T00:00:00Z")

DT = 15.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float64

MU = 398600.4418
EARTH_RADIUS = 6378.1366

p_0 = 0.15696615

MAX_TABLE_ENTRIES = 1_000_000

# Catalog filters
MAX_ECCENTRICITY = 1.0
MIN_PERIGEE_ALTITUDE = 400.0
MAX_APOGEE_ALTITUDE = 50000.0

# Diagnostic interval
DIAGNOSTIC_INTERVAL = 240


# ============================================================
# LOAD AND CLEAN DEBRIS CATALOG
# ============================================================

print("\n========== LOADING DEBRIS CATALOG ==========")

debris_data = pd.read_csv(DATASET_FILE)

original_count = len(debris_data)

required_columns = [
    "norad_id",
    "epoch",
    "eccentricity",
    "inclination",
    "raan",
    "arg_perigee",
    "mean_anomaly",
    "mean_motion",
    "bstar",
]

missing = [
    column for column in required_columns
    if column not in debris_data.columns
]

if missing:
    raise ValueError(f"Missing dataset columns: {missing}")

numeric_columns = [
    "norad_id",
    "eccentricity",
    "inclination",
    "raan",
    "arg_perigee",
    "mean_anomaly",
    "mean_motion",
    "bstar",
]

for column in numeric_columns:
    debris_data[column] = pd.to_numeric(
        debris_data[column],
        errors="coerce"
    )

debris_data["epoch"] = pd.to_datetime(
    debris_data["epoch"],
    utc=True,
    errors="coerce"
)


# ------------------------------------------------------------
# INDIVIDUAL CATALOG FILTERS
# ------------------------------------------------------------

valid_epoch = (
    debris_data["epoch"].notna()
    & (
        debris_data["epoch"].dt.strftime("%Y-%m-%d")
        == EPOCH_DATE
    )
)

finite_elements = np.isfinite(
    debris_data[numeric_columns].to_numpy(dtype=np.float64)
).all(axis=1)

valid_norad = debris_data["norad_id"] > 0

valid_eccentricity = (
    (debris_data["eccentricity"] >= 0.0)
    & (debris_data["eccentricity"] < MAX_ECCENTRICITY)
)

valid_mean_motion = debris_data["mean_motion"] > 0.0

valid_bstar = debris_data["bstar"] > 0.0

mask = (
    valid_epoch
    & finite_elements
    & valid_norad
    & valid_eccentricity
    & valid_mean_motion
    & valid_bstar
)

print("Original catalog:", original_count)
print("Passed basic catalog filters:", int(mask.sum()))
print("Excluded by basic filters:", int((~mask).sum()))

debris_data = debris_data.loc[mask].copy()

if debris_data.empty:
    raise ValueError("No debris objects passed the catalog filters.")


# ------------------------------------------------------------
# ROUND EPOCHS TO NEAREST MINUTE
# ------------------------------------------------------------

debris_data["epoch"] = debris_data["epoch"].dt.round("min")

norad_ids = debris_data["norad_id"].to_numpy(dtype=np.int64)

individual_epochs = [
    timestamp.to_pydatetime()
    for timestamp in debris_data["epoch"]
]

print(
    "Rounded epoch range:",
    min(individual_epochs),
    "to",
    max(individual_epochs)
)


# ============================================================
# LOAD ATMOSPHERE MODEL
# ============================================================

print("\n========== LOADING ATMOSPHERE ==========")

atmosphere = AtmosphereModel(
    atmosphere_file=ATMOSPHERE_FILE,
    device=DEVICE,
    dtype=DTYPE,
    t_start=ATMOSPHERE_START,
)


# ============================================================
# CONVERT B* TO CdA/m
# ============================================================

print("\n========== CALCULATING BALLISTIC COEFFICIENTS ==========")

bstar_debris = torch.as_tensor(
    debris_data["bstar"].to_numpy(dtype=np.float64),
    dtype=DTYPE,
    device=DEVICE,
)

ballistic_debris = (2.0 * bstar_debris) / p_0

if not torch.all(torch.isfinite(ballistic_debris)):
    raise ValueError("Non-finite ballistic coefficients.")

if torch.any(ballistic_debris <= 0):
    raise ValueError("Non-positive ballistic coefficient found.")

print(
    "Ballistic coefficient range:",
    ballistic_debris.min().item(),
    "to",
    ballistic_debris.max().item()
)


# ============================================================
# BUILD SGP4 INITIALIZATION ELEMENTS
# ============================================================

elements = []

for row in debris_data.itertuples(index=False):

    elements.append({
        "mean_motion": float(row.mean_motion),
        "eccentricity": float(row.eccentricity),
        "inclination": float(row.inclination),
        "raan": float(row.raan),
        "argp": float(row.arg_perigee),
        "mean_anomaly": float(row.mean_anomaly),
        "bstar": float(row.bstar),
    })


# ============================================================
# INITIALIZE ALL CANDIDATES THROUGH SGP4
# ============================================================

print("\n========== INITIALIZING SGP4 CANDIDATES ==========")

candidate_propagator = SatellitePropagator.from_elements(
    elements=elements,
    epoch=individual_epochs,
    atmosphere=atmosphere,
    initialization="sgp4",
    device=DEVICE,
    dtype=DTYPE,
    ball_coeff=ballistic_debris,
)

print("SGP4 initialization complete.")

initial_positions = candidate_propagator.r_sat.detach().clone()
initial_velocities = candidate_propagator.v_sat.detach().clone()

if not torch.isfinite(initial_positions).all():
    raise RuntimeError("SGP4 produced non-finite initial positions.")

if not torch.isfinite(initial_velocities).all():
    raise RuntimeError("SGP4 produced non-finite initial velocities.")


# ============================================================
# CALCULATE OSCULATING ORBITAL ELEMENTS
# ============================================================

print("\n========== CALCULATING OSCULATING ORBITS ==========")

r = initial_positions
v = initial_velocities

r_norm = torch.linalg.norm(r, dim=1)
v_norm = torch.linalg.norm(v, dim=1)

if torch.any(r_norm <= 0):
    raise RuntimeError("Invalid initial position magnitude.")

# Specific orbital energy, km^2/s^2.
specific_energy = (
    0.5 * v_norm**2
    - MU / r_norm
)

# Specific angular momentum, km^2/s.
angular_momentum = torch.linalg.cross(r, v, dim=1)

# Eccentricity vector.
eccentricity_vector = (
    torch.linalg.cross(v, angular_momentum, dim=1) / MU
    - r / r_norm.unsqueeze(1)
)

osculating_eccentricity = torch.linalg.norm(
    eccentricity_vector,
    dim=1
)

# Semimajor axis, km.
bound_orbit = specific_energy < 0.0

semimajor_axis = torch.full_like(
    specific_energy,
    float("nan")
)

semimajor_axis[bound_orbit] = (
    -MU / (2.0 * specific_energy[bound_orbit])
)

# Osculating perigee and apogee.
perigee_radius = semimajor_axis * (
    1.0 - osculating_eccentricity
)

apogee_radius = semimajor_axis * (
    1.0 + osculating_eccentricity
)

perigee_altitude = perigee_radius - EARTH_RADIUS
apogee_altitude = apogee_radius - EARTH_RADIUS


# ------------------------------------------------------------
# APPLY PHYSICAL ORBIT FILTERS
# ------------------------------------------------------------

valid_orbit = (
    bound_orbit
    & torch.isfinite(semimajor_axis)
    & torch.isfinite(osculating_eccentricity)
    & torch.isfinite(perigee_altitude)
    & torch.isfinite(apogee_altitude)
    & (osculating_eccentricity < 1.0)
    & (perigee_altitude >= MIN_PERIGEE_ALTITUDE)
    & (apogee_altitude <= MAX_APOGEE_ALTITUDE)
)

valid_orbit_np = valid_orbit.cpu().numpy()

print("Candidates before osculating screening:", len(debris_data))
print("Passed osculating orbit filters:", int(valid_orbit.sum().item()))
print("Excluded by osculating orbit filters:", int((~valid_orbit).sum().item()))

if not valid_orbit.any():
    raise ValueError("No debris objects passed osculating orbit filters.")

print("\nInitial osculating altitude statistics (km):")

print(
    "Perigee minimum:",
    perigee_altitude[valid_orbit].min().item()
)

print(
    "Perigee median:",
    perigee_altitude[valid_orbit].median().item()
)

print(
    "Apogee maximum:",
    apogee_altitude[valid_orbit].max().item()
)


# ============================================================
# APPLY OSCULATING FILTER TO ORIGINAL DATA
# ============================================================

debris_data = debris_data.loc[valid_orbit_np].copy()

if debris_data.empty:
    raise ValueError("No debris objects passed osculating orbit filters.")


# ============================================================
# RELEASE CANDIDATE INITIALIZATION
# ============================================================

del candidate_propagator
del initial_positions
del initial_velocities
del r
del v
del r_norm
del v_norm
del specific_energy
del angular_momentum
del eccentricity_vector
del osculating_eccentricity
del semimajor_axis
del perigee_radius
del apogee_radius
del perigee_altitude
del apogee_altitude
del valid_orbit
del valid_orbit_np

gc.collect()

if DEVICE == "cuda":
    torch.cuda.empty_cache()


# ============================================================
# PREPARE RETAINED CATALOG
# ============================================================

norad_ids = debris_data["norad_id"].to_numpy(dtype=np.int64)

individual_epochs = [
    timestamp.to_pydatetime()
    for timestamp in debris_data["epoch"]
]

print("\nFinal retained debris:", len(debris_data))


# ============================================================
# CALCULATE INDIVIDUAL CAPTURE TIMERS
# ============================================================

print("\n========== CALCULATING INDIVIDUAL CAPTURE TIMERS ==========")

epoch_timestamps = pd.DatetimeIndex(debris_data["epoch"])

target_deltas = (
    TARGET_EPOCH - epoch_timestamps
).total_seconds().to_numpy(dtype=np.float64)

if np.any(target_deltas < 0):
    raise ValueError(
        "At least one debris epoch is later than the target epoch."
    )

target_steps_float = target_deltas / DT

target_steps = np.rint(
    target_steps_float
).astype(np.int64)

reconstructed_deltas = target_steps * DT

if not np.allclose(
    reconstructed_deltas,
    target_deltas,
    rtol=0.0,
    atol=1e-7
):
    raise ValueError(
        "Some debris target epochs do not align with DT."
    )

unique_target_steps = np.unique(target_steps)

print("Target epoch:", TARGET_EPOCH)
print("Minimum capture step:", target_steps.min())
print("Maximum capture step:", target_steps.max())
print("Unique capture checkpoints:", len(unique_target_steps))


# ============================================================
# CONVERT FINAL CATALOG TO GPU TENSORS
# ============================================================

print("\n========== CONVERTING FINAL CATALOG TO GPU TENSORS ==========")

def gpu_tensor(column, tensor_dtype=DTYPE):
    return torch.as_tensor(
        debris_data[column].to_numpy(),
        dtype=tensor_dtype,
        device=DEVICE
    )


norad_id = gpu_tensor("norad_id", torch.int64)

bstar_debris = gpu_tensor("bstar")

ballistic_debris = (2.0 * bstar_debris) / p_0

NUM_DEBRIS = norad_id.numel()

print("Number of debris objects:", NUM_DEBRIS)

print(
    "Ballistic coefficient range:",
    ballistic_debris.min().item(),
    "to",
    ballistic_debris.max().item()
)


# ============================================================
# REBUILD SGP4 ELEMENTS FOR RETAINED CATALOG
# ============================================================

elements = []

for row in debris_data.itertuples(index=False):

    elements.append({
        "mean_motion": float(row.mean_motion),
        "eccentricity": float(row.eccentricity),
        "inclination": float(row.inclination),
        "raan": float(row.raan),
        "argp": float(row.arg_perigee),
        "mean_anomaly": float(row.mean_anomaly),
        "bstar": float(row.bstar),
    })


# ============================================================
# INITIALIZE FINAL PROPAGATOR
# ============================================================

print("\n========== INITIALIZING FINAL PROPAGATOR ==========")

propagator = SatellitePropagator.from_elements(
    elements=elements,
    epoch=individual_epochs,
    atmosphere=atmosphere,
    initialization="sgp4",
    device=DEVICE,
    dtype=DTYPE,
    ball_coeff=ballistic_debris,
)

print("Final debris objects initialized.")


# ============================================================
# INITIAL STATE DIAGNOSTICS
# ============================================================

print("\n========== INITIAL STATE DIAGNOSTICS ==========")

initial_r = torch.linalg.norm(
    propagator.r_sat,
    dim=1
)

initial_altitudes = initial_r - EARTH_RADIUS

print("Initial altitude statistics (km):")
print("Minimum:", initial_altitudes.min().item())
print("Median:", initial_altitudes.median().item())
print("Maximum:", initial_altitudes.max().item())

print(
    "Initial position finite:",
    torch.isfinite(propagator.r_sat).all().item()
)

print(
    "Initial velocity finite:",
    torch.isfinite(propagator.v_sat).all().item()
)


# ============================================================
# PREPARE JANUARY 1 RESULT ARRAYS
# ============================================================

print("\n========== PREPARING CAPTURE ARRAYS ==========")

captured_positions = torch.empty(
    (NUM_DEBRIS, 3),
    dtype=DTYPE,
    device=DEVICE,
)

captured_velocities = torch.empty(
    (NUM_DEBRIS, 3),
    dtype=DTYPE,
    device=DEVICE,
)

captured_mask = np.zeros(NUM_DEBRIS, dtype=bool)


# ============================================================
# CREATE INDEPENDENT CAPTURE TIMERS
# ============================================================

capture_order = np.argsort(
    target_steps,
    kind="stable"
)

sorted_timers = target_steps[capture_order]

captured_count = 0
current_step = 0

MAX_STEPS = int(target_steps.max())

if not hasattr(propagator, "num_epochs"):
    raise AttributeError(
        "SatellitePropagator does not expose num_epochs."
    )

TABLE_BLOCK_STEPS = max(
    1,
    (MAX_TABLE_ENTRIES // propagator.num_epochs - 1) // 2
)

print("\n========== PROPAGATING AND CAPTURING ==========")

print("Total debris:", NUM_DEBRIS)
print("Total integration steps:", MAX_STEPS)
print("RK4 timestep:", DT, "seconds")
print("Table block size:", TABLE_BLOCK_STEPS)


# ============================================================
# CAPTURE STEP ZERO IF REQUIRED
# ============================================================

while (
    captured_count < NUM_DEBRIS
    and sorted_timers[captured_count] == 0
):

    captured_count += 1

if captured_count > 0:

    indices_np = capture_order[:captured_count]

    indices = torch.as_tensor(
        indices_np,
        dtype=torch.long,
        device=DEVICE
    )

    captured_positions.index_copy_(
        0,
        indices,
        propagator.r_sat.index_select(0, indices)
    )

    captured_velocities.index_copy_(
        0,
        indices,
        propagator.v_sat.index_select(0, indices)
    )

    captured_mask[indices_np] = True


# ============================================================
# CONTINUOUS PROPAGATION WITH INDIVIDUAL STATE CAPTURES
# ============================================================

while current_step < MAX_STEPS:

    block_steps = min(
        TABLE_BLOCK_STEPS,
        MAX_STEPS - current_step
    )

    propagator.build_tables(
        block_steps,
        DT
    )

    try:

        for table_step in range(block_steps):

            propagator.rk4(
                DT,
                table_step
            )

            current_step += 1

            # ------------------------------------------------
            # CAPTURE OBJECTS WHOSE INDIVIDUAL TIMERS EXPIRED
            # ------------------------------------------------

            batch_start = captured_count

            while (
                captured_count < NUM_DEBRIS
                and sorted_timers[captured_count] == current_step
            ):
                captured_count += 1

            if captured_count > batch_start:

                indices_np = capture_order[
                    batch_start:captured_count
                ]

                indices = torch.as_tensor(
                    indices_np,
                    dtype=torch.long,
                    device=DEVICE
                )

                captured_positions.index_copy_(
                    0,
                    indices,
                    propagator.r_sat.index_select(0, indices)
                )

                captured_velocities.index_copy_(
                    0,
                    indices,
                    propagator.v_sat.index_select(0, indices)
                )

                captured_mask[indices_np] = True

            # ------------------------------------------------
            # PERIODIC NUMERICAL DIAGNOSTICS
            # ------------------------------------------------

            if current_step % DIAGNOSTIC_INTERVAL == 0:

                current_r_norm = torch.linalg.norm(
                    propagator.r_sat,
                    dim=1
                )

                current_altitudes = current_r_norm - EARTH_RADIUS

                finite_positions = torch.isfinite(
                    propagator.r_sat
                ).all(dim=1)

                finite_velocities = torch.isfinite(
                    propagator.v_sat
                ).all(dim=1)

                valid_states = finite_positions & finite_velocities

                if not valid_states.all():

                    bad_indices = torch.where(~valid_states)[0]

                    bad_norad = norad_id[bad_indices].cpu().tolist()

                    raise RuntimeError(
                        f"Non-finite state detected at step {current_step}. "
                        f"NORAD IDs: {bad_norad[:20]}"
                    )

                max_altitude = current_altitudes.max().item()
                min_altitude = current_altitudes.min().item()

                if (
                    not np.isfinite(max_altitude)
                    or max_altitude > 100_000.0
                ):

                    worst_index = torch.argmax(
                        current_altitudes
                    )

                    worst_norad = norad_id[worst_index].item()

                    raise RuntimeError(
                        f"Abnormal altitude detected at step {current_step}. "
                        f"NORAD ID: {worst_norad}, "
                        f"altitude: {max_altitude:.3f} km"
                    )

                print(
                    f"Step: {current_step}/{MAX_STEPS} | "
                    f"Captured: {captured_count}/{NUM_DEBRIS} | "
                    f"Min altitude: {min_altitude:.3f} km | "
                    f"Max altitude: {max_altitude:.3f} km"
                )

    finally:

        propagator.free_tables()


# ============================================================
# VERIFY CAPTURE COMPLETION
# ============================================================

print("\n========== PROPAGATION COMPLETE ==========")

if not captured_mask.all():

    missing_indices = np.flatnonzero(~captured_mask)

    raise RuntimeError(
        f"Missing {len(missing_indices)} satellite captures."
    )

print("Total satellites:", NUM_DEBRIS)
print("Captured satellites:", captured_mask.sum())
print("Timestep:", DT, "seconds")
print("Maximum propagation step:", current_step)

print(
    "Maximum propagation duration:",
    current_step * DT,
    "seconds"
)


# ============================================================
# FINAL JANUARY 1 CARTESIAN RESULTS
# ============================================================

final_positions = captured_positions
final_velocities = captured_velocities

final_altitudes = (
    torch.linalg.norm(final_positions, dim=1)
    - EARTH_RADIUS
)

print("\n========== JANUARY 1 RESULTS ==========")

print("Position tensor shape:", final_positions.shape)
print("Velocity tensor shape:", final_velocities.shape)

print("\nJanuary 1 altitude statistics (km):")

print("Minimum:", final_altitudes.min().item())
print("Median:", final_altitudes.median().item())
print("Maximum:", final_altitudes.max().item())

print(
    "All final positions finite:",
    torch.isfinite(final_positions).all().item()
)

print(
    "All final velocities finite:",
    torch.isfinite(final_velocities).all().item()
)


# ============================================================
# STORE RESULTS IN MEMORY
# ============================================================

debris_result = {
    "norad_id": norad_id,
    "position": final_positions,
    "velocity": final_velocities,
    "ball_coeff": ballistic_debris,
}

print("\nDebris results are available in memory as debris_result.")


# ============================================================
# SAVE JANUARY 1 CARTESIAN CATALOG
# ============================================================

print("\n========== SAVING JANUARY 1 CARTESIAN CATALOG ==========")

if not torch.isfinite(final_positions).all():
    raise RuntimeError("Cannot save: non-finite final positions.")

if not torch.isfinite(final_velocities).all():
    raise RuntimeError("Cannot save: non-finite final velocities.")

if not torch.isfinite(ballistic_debris).all():
    raise RuntimeError("Cannot save: non-finite ballistic coefficients.")

cartesian_catalog = pd.DataFrame({
    "norad_id": norad_id.detach().cpu().numpy(),
    "x": final_positions[:, 0].detach().cpu().numpy(),
    "y": final_positions[:, 1].detach().cpu().numpy(),
    "z": final_positions[:, 2].detach().cpu().numpy(),
    "vx": final_velocities[:, 0].detach().cpu().numpy(),
    "vy": final_velocities[:, 1].detach().cpu().numpy(),
    "vz": final_velocities[:, 2].detach().cpu().numpy(),
    "ball_coeff": ballistic_debris.detach().cpu().numpy(),
})

cartesian_catalog.to_csv(
    CARTESIAN_DATASET_FILE,
    index=False
)

print("Cartesian catalog saved:", CARTESIAN_DATASET_FILE)
print("Rows:", len(cartesian_catalog))
print("Columns:", cartesian_catalog.columns.tolist())

gc.collect()