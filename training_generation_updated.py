#***************************************Training Dataset*********************************
#========================Uniform 1-24 Over 8106 Debris==================

import numpy as np
import pandas as pd
import torch
import time

from datetime import datetime, timedelta, timezone
from cuda_integrator_updated import AtmosphereModel, SatellitePropagator


# ============================================================
# 1. CONFIGURATION
# ============================================================

pipeline_start = time.perf_counter()

SEED = 35
rng = np.random.default_rng(SEED)

EPOCH = datetime(
    2026, 1, 1, 0, 0, 0,
    tzinfo=timezone.utc
)

N_HOURS = 24
ENCOUNTERS_PER_HOUR = 334 
N_SAMPLES = N_HOURS * ENCOUNTERS_PER_HOUR

CONJUNCTION_DISTANCE_MIN_M = 0.0
CONJUNCTION_DISTANCE_MAX_M = 1000.0

DT = 15.0
STEPS_PER_HOUR = int(3600 / DT)

if not np.isclose(STEPS_PER_HOUR * DT, 3600.0):
    raise ValueError("DT must divide evenly into one hour.")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float64

DATASET_FILE = "debris.csv"
ATMOSPHERE_FILE = "lookup_24h_simulation.npz"
OUTPUT_FILE = "training.csv"

MIN_RELATIVE_SPEED_MPS = 100.0
MAX_RELATIVE_SPEED_MPS = 16000.0

# Debris selection
DEBRIS_MIN_PERIGEE_ALT_KM = 400.0
DEBRIS_MAX_APOGEE_ALT_KM = 50000.0
DEBRIS_MAX_ECCENTRICITY = 1.0

# Host orbit constraints
MIN_PERIGEE_ALTITUDE_KM = 400.0
MAX_APOGEE_ALTITUDE_KM = 50000.0
HOST_MAX_ECCENTRICITY = 1.0

# Host physical properties
HOST_MASS_KG = 11.0
HOST_AREA_M2 = 0.055
HOST_CD = 2.2

HOST_BALL_COEFF = (
    HOST_CD * HOST_AREA_M2 / HOST_MASS_KG
)

BSTAR_RHO0 = 0.15696615

MAX_VERIFICATION_DISTANCE_ERROR_M = 1000.0

MAX_CANDIDATE_ATTEMPTS_PER_ENCOUNTER = 10000
MAX_DEBRIS_SELECTIONS_PER_ENCOUNTER = 10
MAX_TOTAL_CANDIDATES = 1000000
CANDIDATE_BATCH_SIZE = 10000

ENCOUNTER_HOURS = np.repeat(
    np.arange(1, N_HOURS + 1, dtype=np.int64),
    ENCOUNTERS_PER_HOUR
)

assert len(ENCOUNTER_HOURS) == N_SAMPLES


# ============================================================
# 2. TENSOR HELPERS
# ============================================================

def to_tensor(array):
    """Convert an array or value into a tensor on the selected device."""
    return torch.as_tensor(
        array,
        dtype=DTYPE,
        device=DEVICE
    )


def make_ball_coeff_tensor(value, count):
    """Create a per-satellite (N, 1) ballistic-coefficient tensor."""
    if np.isscalar(value):
        return torch.full(
            (count, 1),
            float(value),
            dtype=DTYPE,
            device=DEVICE
        )

    return to_tensor(value).reshape(-1, 1)


# ============================================================
# 3. TIMED PROPAGATION
# ============================================================

def timed_propagate(propagator, steps, dt, label):

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    propagator.propagate(
        steps=steps,
        dt=dt,
        print_every=1000
    )

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    print(f"\n{label} runtime: {elapsed:.3f} seconds")

    return elapsed


# ============================================================
# 4. ATMOSPHERE MODEL AND ORBITAL CONSTANTS
# ============================================================

atmosphere = AtmosphereModel(
    atmosphere_file=ATMOSPHERE_FILE,
    device=DEVICE,
    dtype=DTYPE,
    t_start=EPOCH.isoformat()
)

MU = SatellitePropagator.MU
RE = SatellitePropagator.R_EARTH


# ============================================================
# 5. TENSOR / NUMPY CONVERSION
# ============================================================

def to_numpy(x):

    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()

    return np.asarray(x)


def get_batch_states(propagator):

    positions = to_numpy(
        propagator.get_positions()
    )

    velocities = to_numpy(
        propagator.get_velocities()
    )

    return np.concatenate(
        [positions, velocities],
        axis=1
    )


# ============================================================
# 6. RANDOM POINT AT EXACT DISTANCE
# ============================================================

def random_point_at_distance(origin, distance_m):

    while True:

        direction = rng.normal(
            loc=0.0,
            scale=1.0,
            size=3
        )

        magnitude = np.linalg.norm(direction)

        if magnitude > 0.0:
            break

    direction /= magnitude

    distance_km = distance_m / 1000.0

    return origin + direction * distance_km


# ============================================================
# 7. ORBITAL PARAMETERS FROM CARTESIAN STATE
# ============================================================

def get_orbital_parameters(state):

    if not np.all(np.isfinite(state)):
        return None

    r = state[:3]
    v = state[3:]

    r_mag = np.linalg.norm(r)

    if not np.isfinite(r_mag) or r_mag <= 0.0:
        return None

    h = np.cross(r, v)
    h_mag = np.linalg.norm(h)

    if not np.isfinite(h_mag) or h_mag <= 0.0:
        return None

    energy = (
        0.5 * np.dot(v, v)
        - MU / r_mag
    )

    if not np.isfinite(energy) or energy >= 0.0:
        return None

    a = -MU / (2.0 * energy)

    e_vec = (
        np.cross(v, h) / MU
        - r / r_mag
    )

    e = np.linalg.norm(e_vec)

    if not np.isfinite(e) or e >= 1.0:
        return None

    perigee = a * (1.0 - e)
    apogee = a * (1.0 + e)

    return {
        "a_km": a,
        "eccentricity": e,
        "perigee_altitude_km": perigee - RE,
        "apogee_altitude_km": apogee - RE
    }


# ============================================================
# 8. CARTESIAN TO OSCULATING KEPLERIAN ELEMENTS
# ============================================================

def state_to_elements(state):

    r = state[:3]
    v = state[3:]

    r_mag = np.linalg.norm(r)

    h = np.cross(r, v)
    h_mag = np.linalg.norm(h)

    energy = (
        0.5 * np.dot(v, v)
        - MU / r_mag
    )

    if energy >= 0.0:
        raise ValueError("Unbound orbit.")

    a = -MU / (2.0 * energy)

    e_vec = (
        np.cross(v, h) / MU
        - r / r_mag
    )

    e = np.linalg.norm(e_vec)

    n = np.cross(
        np.array([0.0, 0.0, 1.0]),
        h
    )

    n_mag = np.linalg.norm(n)

    inclination = np.arccos(
        np.clip(h[2] / h_mag, -1.0, 1.0)
    )

    if n_mag < 1e-12:
        raise ValueError(
            "Equatorial orbit: RAAN is undefined."
        )

    raan = np.arctan2(
        n[1],
        n[0]
    ) % (2.0 * np.pi)

    if e < 1e-12:
        raise ValueError(
            "Circular orbit: argument of perigee is undefined."
        )

    argp = np.arctan2(
        np.dot(np.cross(n, e_vec), h)
        / (n_mag * h_mag),

        np.dot(n, e_vec) / n_mag
    ) % (2.0 * np.pi)

    true_anomaly = np.arctan2(
        np.dot(np.cross(e_vec, r), h)
        / (e * h_mag),

        np.dot(e_vec, r) / e
    ) % (2.0 * np.pi)

    return {
        "a": a * 1000.0,
        "eccentricity": e,
        "inclination": inclination,
        "raan": raan,
        "argp": argp,
        "true_anomaly": true_anomaly
    }


# ============================================================
# 9. LOAD JANUARY 1 CARTESIAN DEBRIS CATALOG
# ============================================================

print("\n========== LOADING JANUARY 1 CARTESIAN CATALOG ==========")

df = pd.read_csv(DATASET_FILE)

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
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required catalog columns: {missing_columns}"
    )

for col in required_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.dropna(
    subset=required_columns
).copy()

finite_mask = np.isfinite(
    df[required_columns].to_numpy(dtype=np.float64)
).all(axis=1)

df = df.loc[finite_mask].copy()

# Calculate osculating eccentricity from each January 1 Cartesian state.
debris_states_for_filter = df[
    ["x", "y", "z", "vx", "vy", "vz"]
].to_numpy(dtype=np.float64)

debris_eccentricities = np.empty(
    len(debris_states_for_filter),
    dtype=np.float64
)

for i, state in enumerate(debris_states_for_filter):

    parameters = get_orbital_parameters(state)

    debris_eccentricities[i] = (
        parameters["eccentricity"]
        if parameters is not None
        else np.nan
    )

debris_eccentricity_mask = (
    np.isfinite(debris_eccentricities)
    & (debris_eccentricities <= DEBRIS_MAX_ECCENTRICITY)
)

print(
    "Debris excluded by eccentricity filter:",
    np.count_nonzero(~debris_eccentricity_mask)
)

df = df.loc[debris_eccentricity_mask].copy()

print(
    "Debris retained after eccentricity filter:",
    len(df)
)

if (
    (df["norad_id"] <= 0).any()
    or (df["ball_coeff"] <= 0.0).any()
):
    raise ValueError(
        "Catalog contains invalid NORAD IDs or ballistic coefficients."
    )

if df["norad_id"].duplicated().any():
    raise ValueError(
        "Duplicate NORAD IDs found in the Cartesian catalog."
    )

df = df.reset_index(drop=True)

if len(df) == 0:
    raise RuntimeError(
        "No valid Cartesian debris states found."
    )

print("Cartesian debris objects:", len(df))
print("Catalog epoch:", EPOCH)
print("Requested encounter count:", N_SAMPLES)
print("Encounter groups:", N_HOURS)
print("Encounters per group:", ENCOUNTERS_PER_HOUR)


# ============================================================
# 10. EXTRACT CARTESIAN INITIAL CONDITIONS
# ============================================================

print("\n========== EXTRACTING CARTESIAN INITIAL CONDITIONS ==========")

catalog_norad_ids = df["norad_id"].to_numpy(
    dtype=np.int64
)

catalog_epoch_positions = df[
    ["x", "y", "z"]
].to_numpy(dtype=np.float64)

catalog_epoch_velocities = df[
    ["vx", "vy", "vz"]
].to_numpy(dtype=np.float64)

catalog_ball_coeff = df[
    "ball_coeff"
].to_numpy(dtype=np.float64)

N_CATALOG = len(catalog_norad_ids)

print("Catalog objects loaded:", N_CATALOG)
print("Position array shape:", catalog_epoch_positions.shape)
print("Velocity array shape:", catalog_epoch_velocities.shape)
print("Ballistic coefficient array shape:", catalog_ball_coeff.shape)


# ============================================================
# 11. INITIALIZE ALL DEBRIS FROM CARTESIAN STATES
# ============================================================

print(
    f"\n========== INITIALIZING ALL {N_CATALOG} CARTESIAN DEBRIS OBJECTS =========="
)

# All integrator state inputs are PyTorch tensors.
catalog_positions_tensor = to_tensor(
    catalog_epoch_positions
)

catalog_velocities_tensor = to_tensor(
    catalog_epoch_velocities
)

catalog_ball_tensor = make_ball_coeff_tensor(
    catalog_ball_coeff,
    N_CATALOG
)

print("Position tensor:", catalog_positions_tensor.shape, catalog_positions_tensor.device)
print("Velocity tensor:", catalog_velocities_tensor.shape, catalog_velocities_tensor.device)
print("Ballistic coefficient tensor:", catalog_ball_tensor.shape, catalog_ball_tensor.device)

debris_catalog = SatellitePropagator(
    positions=catalog_positions_tensor,
    velocities=catalog_velocities_tensor,
    epoch=EPOCH,
    atmosphere=atmosphere,
    device=DEVICE,
    dtype=DTYPE,
    ball_coeff=catalog_ball_tensor
)

print(
    "Full debris batch shape:",
    debris_catalog.get_positions().shape
)

print("Cartesian debris initialization complete.")


# ============================================================
# 12. PROPAGATE FULL DEBRIS CATALOG THROUGH N_HOURS
# ============================================================

print(
    f"\n========== PROPAGATING FULL DEBRIS CATALOG THROUGH {N_HOURS} HOURS =========="
)

catalog_states_by_hour = {}

debris_runtime = 0.0

for hour in range(1, N_HOURS + 1):

    print(
        f"\n========== DEBRIS CATALOG: HOUR {hour} / {N_HOURS} =========="
    )

    elapsed = timed_propagate(
        debris_catalog,
        steps=STEPS_PER_HOUR,
        dt=DT,
        label=f"Full debris catalog propagation to hour {hour}"
    )

    debris_runtime += elapsed

    catalog_states_by_hour[hour] = get_batch_states(
        debris_catalog
    ).copy()

    print(
        f"Cached hour {hour}:",
        len(catalog_states_by_hour[hour]),
        "debris objects"
    )

print(f"\nCatalog propagation through {N_HOURS} hours complete.")


# ============================================================
# 13. GENERATE ONE VALID HOST ENCOUNTER CANDIDATE
# ============================================================

def generate_host_candidate(debris_state, target_distance_m):

    debris_position = debris_state[:3]
    debris_velocity = debris_state[3:]

    for attempt in range(MAX_CANDIDATE_ATTEMPTS_PER_ENCOUNTER):

        host_position = random_point_at_distance(
            debris_position,
            target_distance_m
        )

        velocity_direction = rng.normal(
            loc=0.0,
            scale=1.0,
            size=3
        )

        velocity_magnitude = np.linalg.norm(
            velocity_direction
        )

        if velocity_magnitude <= 0.0:
            continue

        velocity_direction /= velocity_magnitude

        relative_speed_mps = rng.uniform(
            MIN_RELATIVE_SPEED_MPS,
            MAX_RELATIVE_SPEED_MPS
        )

        relative_velocity = (
            velocity_direction
            * relative_speed_mps
            / 1000.0
        )

        host_velocity = (
            debris_velocity + relative_velocity
        )

        candidate_state = np.concatenate([
            host_position,
            host_velocity
        ])

        parameters = get_orbital_parameters(
            candidate_state
        )

        if parameters is None:
            continue

        if (
            parameters["perigee_altitude_km"]
            < MIN_PERIGEE_ALTITUDE_KM
        ):
            continue

        if (
            parameters["apogee_altitude_km"]
            > MAX_APOGEE_ALTITUDE_KM
        ):
            continue

        if (
            parameters["eccentricity"]
            > HOST_MAX_ECCENTRICITY
        ):
            continue

        return (
            candidate_state,
            attempt + 1,
            relative_speed_mps
        )

    raise RuntimeError(
        "Could not generate an encounter-epoch-valid host "
        f"after {MAX_CANDIDATE_ATTEMPTS_PER_ENCOUNTER} attempts."
    )


def generate_host_candidate_with_debris_resampling(
    catalog_states,
    target_distance_m
):

    n_selections = min(
        MAX_DEBRIS_SELECTIONS_PER_ENCOUNTER,
        N_CATALOG
    )

    candidate_debris_indices = rng.choice(
        N_CATALOG,
        size=n_selections,
        replace=False
    )

    total_attempts = 0

    for debris_index in candidate_debris_indices:

        debris_state = catalog_states[debris_index]

        try:

            host_state, attempts, relative_speed = generate_host_candidate(
                debris_state,
                target_distance_m
            )

            total_attempts += attempts

            return (
                host_state,
                int(debris_index),
                total_attempts,
                relative_speed
            )

        except RuntimeError:

            total_attempts += MAX_CANDIDATE_ATTEMPTS_PER_ENCOUNTER
            continue

    raise RuntimeError(
        "Could not generate a valid host after trying "
        f"{n_selections} different debris objects "
        f"and {total_attempts} total attempts."
    )


# ============================================================
# 14. GROUPED ACCEPTANCE-BASED ENCOUNTER GENERATION
# ============================================================

print("\n========== GROUPED ENCOUNTER GENERATION ==========")

print("Target accepted encounters:", N_SAMPLES)
print("Encounter groups:", N_HOURS)
print("Encounters per hour:", ENCOUNTERS_PER_HOUR)

print(
    "Random target separation range (m):",
    CONJUNCTION_DISTANCE_MIN_M,
    "to",
    CONJUNCTION_DISTANCE_MAX_M
)

accepted_host_states_conjunction = []
accepted_host_states_0 = []
accepted_host_elements = []

accepted_debris_indices = []
accepted_generation_attempts = []
accepted_relative_speeds = []
accepted_initial_parameters = []

accepted_encounter_hours = []
accepted_target_distances_m = []

total_candidates_generated = 0
total_candidates_rejected = 0
total_backward_runtime = 0.0

round_number = 0

for encounter_hour in range(1, N_HOURS + 1):

    print("\n")
    print("=" * 60)
    print(
        f"========== ENCOUNTER GROUP: HOUR "
        f"{encounter_hour} / {N_HOURS} =========="
    )
    print("=" * 60)

    group_accepted = 0

    encounter_epoch = EPOCH + timedelta(
        hours=encounter_hour
    )

    QUERY_STEPS = encounter_hour * STEPS_PER_HOUR

    catalog_states_conjunction = catalog_states_by_hour[
        encounter_hour
    ]

    while group_accepted < ENCOUNTERS_PER_HOUR:

        round_number += 1

        n_remaining = (
            ENCOUNTERS_PER_HOUR - group_accepted
        )

        batch_size = min(
            n_remaining,
            CANDIDATE_BATCH_SIZE
        )

        if (
            total_candidates_generated + batch_size
            > MAX_TOTAL_CANDIDATES
        ):

            raise RuntimeError(
                "Candidate attempt limit reached before collecting "
                f"{N_SAMPLES} valid encounters. "
                f"Accepted: {len(accepted_host_states_0)}. "
                f"Candidates generated: {total_candidates_generated}."
            )

        print("\n----------------------------------------")
        print(f"Encounter hour: {encounter_hour}")
        print(f"Generation round: {round_number}")
        print("Accepted in this group:", group_accepted)
        print("Still needed in this group:", n_remaining)
        print("Candidates in this batch:", batch_size)
        print("----------------------------------------")

        # ----------------------------------------------------
        # 14A. DEBRIS IS SELECTED WITH NESTED RESAMPLING
        # ----------------------------------------------------

        # ----------------------------------------------------
        # 14B. SAMPLE AN INDEPENDENT TARGET DISTANCE
        # ----------------------------------------------------

        batch_target_distances_m = rng.uniform(
            low=CONJUNCTION_DISTANCE_MIN_M,
            high=CONJUNCTION_DISTANCE_MAX_M,
            size=batch_size
        )

        # ----------------------------------------------------
        # 14C. GENERATE HOST ENCOUNTER CANDIDATES
        # ----------------------------------------------------

        batch_host_states = np.empty(
            (batch_size, 6),
            dtype=np.float64
        )

        batch_debris_indices = np.empty(
            batch_size,
            dtype=np.int64
        )

        batch_generation_attempts = np.zeros(
            batch_size,
            dtype=np.int64
        )

        batch_relative_speeds = np.zeros(
            batch_size,
            dtype=np.float64
        )

        for j in range(batch_size):

            (
                host_state,
                debris_index,
                attempts,
                relative_speed
            ) = generate_host_candidate_with_debris_resampling(
                catalog_states_conjunction,
                batch_target_distances_m[j]
            )

            batch_host_states[j] = host_state
            batch_debris_indices[j] = debris_index
            batch_generation_attempts[j] = attempts
            batch_relative_speeds[j] = relative_speed

        total_candidates_generated += batch_size

        # ----------------------------------------------------
        # 14D. BACKPROPAGATE THE ENTIRE CANDIDATE BATCH
        # ----------------------------------------------------

        # Convert both state arrays and ballistic coefficients
        # to tensors before calling the integrator.
        host_batch_positions = to_tensor(
            batch_host_states[:, :3]
        )

        host_batch_velocities = to_tensor(
            batch_host_states[:, 3:]
        )

        host_batch_ball_coeff = make_ball_coeff_tensor(
            HOST_BALL_COEFF,
            batch_size
        )

        host_batch = SatellitePropagator(
            positions=host_batch_positions,
            velocities=host_batch_velocities,
            epoch=encounter_epoch,
            atmosphere=atmosphere,
            device=DEVICE,
            dtype=DTYPE,
            ball_coeff=host_batch_ball_coeff
        )

        backward_runtime = timed_propagate(
            host_batch,
            steps=QUERY_STEPS,
            dt=-DT,
            label=(
                f"Host backward propagation "
                f"hour {encounter_hour}, round {round_number}"
            )
        )

        total_backward_runtime += backward_runtime

        recovered_states = get_batch_states(
            host_batch
        )

        # ----------------------------------------------------
        # 14E. VALIDATE INITIAL ORBITS
        # ----------------------------------------------------

        accepted_this_round = 0
        rejected_this_round = 0

        for j in range(batch_size):

            recovered_state = recovered_states[j]

            parameters = get_orbital_parameters(
                recovered_state
            )

            if parameters is None:
                rejected_this_round += 1
                continue

            if (
                parameters["perigee_altitude_km"]
                < MIN_PERIGEE_ALTITUDE_KM
            ):
                rejected_this_round += 1
                continue

            if (
                parameters["apogee_altitude_km"]
                > MAX_APOGEE_ALTITUDE_KM
            ):
                rejected_this_round += 1
                continue

            if not (
                0.0 <= parameters["eccentricity"]
                <= HOST_MAX_ECCENTRICITY
            ):
                rejected_this_round += 1
                continue

            try:

                elements = state_to_elements(
                    recovered_state
                )

            except ValueError:

                rejected_this_round += 1
                continue

            accepted_host_states_conjunction.append(
                batch_host_states[j].copy()
            )

            accepted_host_states_0.append(
                recovered_state.copy()
            )

            accepted_host_elements.append(
                elements
            )

            accepted_initial_parameters.append(
                parameters
            )

            accepted_debris_indices.append(
                batch_debris_indices[j]
            )

            accepted_generation_attempts.append(
                batch_generation_attempts[j]
            )

            accepted_relative_speeds.append(
                batch_relative_speeds[j]
            )

            accepted_encounter_hours.append(
                encounter_hour
            )

            accepted_target_distances_m.append(
                batch_target_distances_m[j]
            )

            accepted_this_round += 1
            group_accepted += 1

            if group_accepted >= ENCOUNTERS_PER_HOUR:
                break

        total_candidates_rejected += rejected_this_round

        print("\nRound results:")
        print("Accepted:", accepted_this_round)
        print("Rejected:", rejected_this_round)

        print(
            "Accepted in current hour:",
            group_accepted,
            "/",
            ENCOUNTERS_PER_HOUR
        )

        print(
            "Total accepted:",
            len(accepted_host_states_0),
            "/",
            N_SAMPLES
        )

        print(
            "Total candidates generated:",
            total_candidates_generated
        )

        print(
            "Total candidates rejected:",
            total_candidates_rejected
        )

    print(
        f"\nHour {encounter_hour} complete: "
        f"{group_accepted}/{ENCOUNTERS_PER_HOUR} accepted."
    )


# ============================================================
# 15. CONVERT ACCEPTED ENCOUNTERS TO ARRAYS
# ============================================================

print("\n========== ENCOUNTER GENERATION COMPLETE ==========")

host_states_conjunction = np.asarray(
    accepted_host_states_conjunction,
    dtype=np.float64
)

host_states_0 = np.asarray(
    accepted_host_states_0,
    dtype=np.float64
)

host_initial_elements = accepted_host_elements
host_initial_parameters = accepted_initial_parameters

selected_catalog_indices = np.asarray(
    accepted_debris_indices,
    dtype=np.int64
)

generation_attempts = np.asarray(
    accepted_generation_attempts,
    dtype=np.int64
)

generated_relative_speeds = np.asarray(
    accepted_relative_speeds,
    dtype=np.float64
)

accepted_encounter_hours = np.asarray(
    accepted_encounter_hours,
    dtype=np.int64
)

target_distances_m = np.asarray(
    accepted_target_distances_m,
    dtype=np.float64
)

selected_norad_ids = catalog_norad_ids[
    selected_catalog_indices
]

selected_debris_ball_coeff = catalog_ball_coeff[
    selected_catalog_indices
]

selected_debris_epoch_positions = catalog_epoch_positions[
    selected_catalog_indices
]

selected_debris_epoch_velocities = catalog_epoch_velocities[
    selected_catalog_indices
]

selected_debris_states_conjunction = np.stack([
    catalog_states_by_hour[int(hour)][int(index)]
    for hour, index in zip(
        accepted_encounter_hours,
        selected_catalog_indices
    )
])

debris_positions_conjunction = (
    selected_debris_states_conjunction[:, :3]
)

debris_velocities_conjunction = (
    selected_debris_states_conjunction[:, 3:]
)

host_positions_conjunction = (
    host_states_conjunction[:, :3]
)

host_velocities_conjunction = (
    host_states_conjunction[:, 3:]
)

host_positions_0 = host_states_0[:, :3]
host_velocities_0 = host_states_0[:, 3:]


# ============================================================
# 16. CHECK GENERATED ENCOUNTER CONDITIONS
# ============================================================

generated_separations_m = (
    np.linalg.norm(
        host_positions_conjunction
        - debris_positions_conjunction,
        axis=1
    ) * 1000.0
)

generated_relative_speeds_check = (
    np.linalg.norm(
        host_velocities_conjunction
        - debris_velocities_conjunction,
        axis=1
    ) * 1000.0
)

print("\nGenerated separation statistics (m):")

print("Minimum:", np.min(generated_separations_m))
print("Maximum:", np.max(generated_separations_m))
print("Mean:", np.mean(generated_separations_m))
print("Median:", np.median(generated_separations_m))

print("\nRequested target separation statistics (m):")

print("Minimum:", np.min(target_distances_m))
print("Maximum:", np.max(target_distances_m))
print("Mean:", np.mean(target_distances_m))
print("Median:", np.median(target_distances_m))

print("\nGenerated relative speed statistics (m/s):")

print("Minimum:", np.min(generated_relative_speeds_check))
print("Maximum:", np.max(generated_relative_speeds_check))
print("Mean:", np.mean(generated_relative_speeds_check))

if not np.allclose(
    generated_separations_m,
    target_distances_m,
    rtol=0.0,
    atol=1e-7
):
    raise RuntimeError(
        "Generated encounter positions do not satisfy "
        "their individual requested separations."
    )

if np.any(
    generated_relative_speeds_check < MIN_RELATIVE_SPEED_MPS
) or np.any(
    generated_relative_speeds_check > MAX_RELATIVE_SPEED_MPS
):
    raise RuntimeError(
        "Generated relative speeds are outside the requested range."
    )

hour_counts = np.bincount(
    accepted_encounter_hours,
    minlength=N_HOURS + 1
)[1:]

if not np.all(hour_counts == ENCOUNTERS_PER_HOUR):
    raise RuntimeError(
        "Encounter-hour group counts are incorrect."
    )

print("\nEncounter-hour group counts verified:")

for hour, count in enumerate(hour_counts, start=1):
    print(f"Hour {hour:2d}: {count} encounters")


# ============================================================
# 17. GROUPED FORWARD VERIFICATION
# ============================================================

print("\n========== GROUPED FORWARD VERIFICATION ==========")

host_states_verified = np.empty(
    (N_SAMPLES, 6),
    dtype=np.float64
)

debris_states_verified = np.empty(
    (N_SAMPLES, 6),
    dtype=np.float64
)

host_verify_runtime = 0.0
debris_verify_runtime = 0.0

for encounter_hour in range(1, N_HOURS + 1):

    print("\n----------------------------------------")
    print(f"FORWARD VERIFICATION: HOUR {encounter_hour}")
    print("----------------------------------------")

    group_indices = np.where(
        accepted_encounter_hours == encounter_hour
    )[0]

    group_host_positions_0 = host_positions_0[
        group_indices
    ]

    group_host_velocities_0 = host_velocities_0[
        group_indices
    ]

    group_debris_positions_0 = selected_debris_epoch_positions[
        group_indices
    ]

    group_debris_velocities_0 = selected_debris_epoch_velocities[
        group_indices
    ]

    group_debris_ball_coeff = selected_debris_ball_coeff[
        group_indices
    ]

    steps_to_encounter = (
        encounter_hour * STEPS_PER_HOUR
    )

    # --------------------------------------------------------
    # 17A. HOST FORWARD PROPAGATION
    # --------------------------------------------------------

    # Convert host initial conditions and coefficients to tensors.
    host_verify_positions_tensor = to_tensor(
        group_host_positions_0
    )

    host_verify_velocities_tensor = to_tensor(
        group_host_velocities_0
    )

    host_verify_ball_tensor = make_ball_coeff_tensor(
        HOST_BALL_COEFF,
        len(group_indices)
    )

    host_verify_group = SatellitePropagator(
        positions=host_verify_positions_tensor,
        velocities=host_verify_velocities_tensor,
        epoch=EPOCH,
        atmosphere=atmosphere,
        device=DEVICE,
        dtype=DTYPE,
        ball_coeff=host_verify_ball_tensor
    )

    elapsed = timed_propagate(
        host_verify_group,
        steps=steps_to_encounter,
        dt=DT,
        label=f"Host forward verification hour {encounter_hour}"
    )

    host_verify_runtime += elapsed

    host_states_verified[group_indices] = get_batch_states(
        host_verify_group
    )

    # --------------------------------------------------------
    # 17B. SELECTED DEBRIS FORWARD PROPAGATION
    # --------------------------------------------------------

    # Convert selected debris initial conditions and coefficients.
    debris_verify_positions_tensor = to_tensor(
        group_debris_positions_0
    )

    debris_verify_velocities_tensor = to_tensor(
        group_debris_velocities_0
    )

    debris_verify_ball_tensor = make_ball_coeff_tensor(
        group_debris_ball_coeff,
        len(group_indices)
    )

    debris_verify_group = SatellitePropagator(
        positions=debris_verify_positions_tensor,
        velocities=debris_verify_velocities_tensor,
        epoch=EPOCH,
        atmosphere=atmosphere,
        device=DEVICE,
        dtype=DTYPE,
        ball_coeff=debris_verify_ball_tensor
    )

    elapsed = timed_propagate(
        debris_verify_group,
        steps=steps_to_encounter,
        dt=DT,
        label=f"Debris forward verification hour {encounter_hour}"
    )

    debris_verify_runtime += elapsed

    debris_states_verified[group_indices] = get_batch_states(
        debris_verify_group
    )


# ------------------------------------------------------------
# 17C. CALCULATE VERIFIED SEPARATIONS AND VELOCITIES
# ------------------------------------------------------------

relative_positions = (
    host_states_verified[:, :3]
    - debris_states_verified[:, :3]
)

relative_velocities = (
    host_states_verified[:, 3:]
    - debris_states_verified[:, 3:]
)

separations_m = (
    np.linalg.norm(relative_positions, axis=1) * 1000.0
)

relative_speeds_mps = (
    np.linalg.norm(relative_velocities, axis=1) * 1000.0
)

separation_errors_m = np.abs(
    separations_m - target_distances_m
)

print("\nRequested separation statistics (m):")

print("Minimum:", np.min(target_distances_m))
print("Maximum:", np.max(target_distances_m))
print("Mean:", np.mean(target_distances_m))
print("Median:", np.median(target_distances_m))

print("\nVerified separation statistics (m):")

print("Minimum:", np.min(separations_m))
print("Maximum:", np.max(separations_m))
print("Mean:", np.mean(separations_m))
print("Median:", np.median(separations_m))

print("\nInstantaneous separation residual statistics (m):")

print("Minimum:", np.min(separation_errors_m))
print("Maximum:", np.max(separation_errors_m))
print("Mean:", np.mean(separation_errors_m))
print("Median:", np.median(separation_errors_m))

print("\nVerified relative speed statistics (m/s):")

print("Minimum:", np.min(relative_speeds_mps))
print("Maximum:", np.max(relative_speeds_mps))
print("Mean:", np.mean(relative_speeds_mps))
print("Median:", np.median(relative_speeds_mps))

failed_verification = np.where(
    separation_errors_m > MAX_VERIFICATION_DISTANCE_ERROR_M
)[0]

if len(failed_verification) > 0:

    raise RuntimeError(
        f"{len(failed_verification)} encounters failed forward "
        f"verification. First failed indices: "
        f"{failed_verification[:20]}"
    )


# ============================================================
# 18. FINAL OUTPUT
# ============================================================

print("\n========== FINAL INITIAL CONDITIONS ==========")

results = []

for i in range(N_SAMPLES):

    elements = host_initial_elements[i]

    result = {
        "norad_id": int(selected_norad_ids[i]),
        "encounter_hour": int(accepted_encounter_hours[i]),
        "encounter_separation": float(target_distances_m[i]),
        "a_m": elements["a"],
        "eccentricity": elements["eccentricity"],
        "inclination_rad": elements["inclination"],
        "raan_rad": elements["raan"],
        "argp_rad": elements["argp"],
        "true_anomaly_rad": elements["true_anomaly"]
    }

    results.append(result)

    print(f"\n--- Sample {i + 1} / {N_SAMPLES} ---")

    print("Encounter hour:", result["encounter_hour"])
    print("Debris NORAD ID:", result["norad_id"])
    print("Semimajor axis (m):", result["a_m"])
    print("Eccentricity:", result["eccentricity"])

    print(
        "Inclination (deg):",
        np.degrees(result["inclination_rad"])
    )

    print(
        "RAAN (deg):",
        np.degrees(result["raan_rad"])
    )

    print(
        "Argument of perigee (deg):",
        np.degrees(result["argp_rad"])
    )

    print(
        "True anomaly (deg):",
        np.degrees(result["true_anomaly_rad"])
    )

    print(
        "Debris CdA/m (m^2/kg):",
        selected_debris_ball_coeff[i]
    )

    print(
        "Host CdA/m (m^2/kg):",
        HOST_BALL_COEFF
    )

    print(
        "Encounter separation (m):",
        result["encounter_separation"]
    )

    print(
        "Generated separation (m):",
        generated_separations_m[i]
    )

    print(
        "Verified separation (m):",
        separations_m[i]
    )

    print(
        "Separation residual (m):",
        separation_errors_m[i]
    )

    print(
        "Generated relative speed (m/s):",
        generated_relative_speeds[i]
    )

    print(
        "Verified relative speed (m/s):",
        relative_speeds_mps[i]
    )

    print(
        "Host generation attempts:",
        generation_attempts[i]
    )


# Nine-field output:
# [norad_id, encounter_hour, encounter_separation,
#  a_km, eccentricity, inclination_rad, raan_rad,
#  argp_rad, true_an_rad]

output_rows = []

for result in results:

    output_rows.append([
        result["norad_id"],
        result["encounter_hour"],
        result["encounter_separation"],
        result["a_m"] / 1000.0,
        result["eccentricity"],
        result["inclination_rad"],
        result["raan_rad"],
        result["argp_rad"],
        result["true_anomaly_rad"]
    ])

print("\n========== NINE-FIELD OUTPUT ==========")

for row in output_rows:
    print(row)


# ============================================================
# 18A. SAVE TRAINING DATASET
# ============================================================

output_columns = [
    "id",
    "encounter_hour",
    "encounter_separation",
    "a",
    "eccen",
    "incln",
    "raan",
    "aper",
    "true_an"
]

training_df = pd.DataFrame(
    output_rows,
    columns=output_columns
)

training_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nTraining dataset saved:", OUTPUT_FILE)
print("Training dataset shape:", training_df.shape)


# ============================================================
# 19. PERFORMANCE SUMMARY
# ============================================================

if DEVICE == "cuda":
    torch.cuda.synchronize()

pipeline_elapsed = time.perf_counter() - pipeline_start

total_propagation_runtime = (
    debris_runtime
    + total_backward_runtime
    + host_verify_runtime
    + debris_verify_runtime
)

print("\n========== PERFORMANCE SUMMARY ==========")

print("Valid catalog objects:", N_CATALOG)
print("Accepted encounters:", len(results))
print("Candidates generated:", total_candidates_generated)
print("Candidates rejected:", total_candidates_rejected)

print(
    "Unique NORAD IDs in accepted encounters:",
    len(np.unique(selected_norad_ids))
)

print("\nIndividual propagation runtimes:")

print(
    "Full debris catalog propagation:",
    f"{debris_runtime:.3f} seconds"
)

print(
    "Total host backward propagation:",
    f"{total_backward_runtime:.3f} seconds"
)

print(
    "Grouped host forward verification:",
    f"{host_verify_runtime:.3f} seconds"
)

print(
    "Grouped selected debris forward verification:",
    f"{debris_verify_runtime:.3f} seconds"
)

print(
    "\nTotal propagation runtime:",
    f"{total_propagation_runtime:.3f} seconds"
)

print(
    "Total pipeline runtime:",
    f"{pipeline_elapsed:.3f} seconds"
)


# ============================================================
# 20. COMPLETE
# ============================================================

print("\n========== COMPLETE ==========")

print("Random seed:", SEED)
print("Accepted encounters:", len(results))
print("Common initial epoch:", EPOCH)

print(
    "Encounter hours:",
    f"1 through {N_HOURS}"
)

print("Encounters per hour:", ENCOUNTERS_PER_HOUR)
print("Total encounter groups:", N_HOURS)

print(
    "Random target separation range (m):",
    CONJUNCTION_DISTANCE_MIN_M,
    "to",
    CONJUNCTION_DISTANCE_MAX_M
)

print("Timestep:", DT, "seconds")
print("Device:", DEVICE)

print("\n========== INSTANTANEOUS SEPARATION RESIDUAL STATISTICS ==========")

print("Maximum (m):", np.max(separation_errors_m))
print("Minimum (m):", np.min(separation_errors_m))
print("Mean (m):", np.mean(separation_errors_m))
print("Median (m):", np.median(separation_errors_m))

print("Integrator: Original custom RK4")
print("Force model: Original 2-body + J2 + atmospheric drag")

print(f"File saved: {OUTPUT_FILE}")
