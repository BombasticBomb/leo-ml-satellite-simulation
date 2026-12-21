#======================Checking with DT 15 & DT 1===============================

#========================Uniform 1-24 Over 8016 Debris==================

import numpy as np
import pandas as pd
import torch
import time

from datetime import datetime, timedelta, timezone


# ============================================================
# 1. CONFIGURATION
# ============================================================

pipeline_start = time.perf_counter()

SEED = 35
rng = np.random.default_rng(SEED)

EPOCH = datetime(
    2025, 12, 31, 16, 35, 0,
    tzinfo=timezone.utc
)

N_HOURS = 1
ENCOUNTERS_PER_HOUR = 334
N_SAMPLES = N_HOURS * ENCOUNTERS_PER_HOUR

CONJUNCTION_DISTANCE_MIN_M = 0.0
CONJUNCTION_DISTANCE_MAX_M = 500.0

DT = 15.0
STEPS_PER_HOUR = int(3600 / DT)

if not np.isclose(STEPS_PER_HOUR * DT, 3600.0):
    raise ValueError("DT must divide evenly into one hour.")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float64

DATASET_FILE = "dataset.csv"
ATMOSPHERE_FILE = "lookup_72h.npz"

MIN_RELATIVE_SPEED_MPS = 50.0
MAX_RELATIVE_SPEED_MPS = 200.0

DEBRIS_MIN_PERIGEE_ALT_KM = 400.0
DEBRIS_MAX_APOGEE_ALT_KM = 2000.0
DEBRIS_MAX_ECCENTRICITY = 0.15

MIN_PERIGEE_ALTITUDE_KM = 200.0
MAX_APOGEE_ALTITUDE_KM = 2000.0

HOST_MASS_KG = 12.0
HOST_AREA_M2 = 0.055
HOST_CD = 2.2

HOST_BALL_COEFF = (
    HOST_CD * HOST_AREA_M2 / HOST_MASS_KG
)

BSTAR_RHO0 = 0.15696615

MAX_VERIFICATION_DISTANCE_ERROR_M = 1000.0

MAX_CANDIDATE_ATTEMPTS_PER_ENCOUNTER = 10000
MAX_TOTAL_CANDIDATES = 1000000

CANDIDATE_BATCH_SIZE = 1000

ENCOUNTER_HOURS = np.repeat(
    np.arange(1, N_HOURS + 1, dtype=np.int64),
    ENCOUNTERS_PER_HOUR
)

assert len(ENCOUNTER_HOURS) == N_SAMPLES


# ============================================================
# 2. TIMED PROPAGATION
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
# 3. ATMOSPHERE MODEL
# ============================================================

atmosphere = AtmosphereModel(
    atmosphere_file=ATMOSPHERE_FILE,
    device=DEVICE,
    dtype=DTYPE,
    t_start=EPOCH.isoformat()
)


# ============================================================
# 4. ORBITAL CONSTANTS
# ============================================================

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
# 9. KEPLERIAN TO CARTESIAN
# ============================================================

def elements_to_state(elements):

    a = elements["a"] / 1000.0
    e = elements["eccentricity"]
    inc = elements["inclination"]
    raan = elements["raan"]
    argp = elements["argp"]
    nu = elements["true_anomaly"]

    p = a * (1.0 - e**2)

    r_pf = np.array([
        p * np.cos(nu) / (1.0 + e * np.cos(nu)),
        p * np.sin(nu) / (1.0 + e * np.cos(nu)),
        0.0
    ])

    v_pf = np.array([
        -np.sqrt(MU / p) * np.sin(nu),
        np.sqrt(MU / p) * (e + np.cos(nu)),
        0.0
    ])

    cos_O = np.cos(raan)
    sin_O = np.sin(raan)
    cos_i = np.cos(inc)
    sin_i = np.sin(inc)
    cos_w = np.cos(argp)
    sin_w = np.sin(argp)

    rotation = np.array([
        [
            cos_O * cos_w - sin_O * sin_w * cos_i,
            -cos_O * sin_w - sin_O * cos_w * cos_i,
            sin_O * sin_i
        ],
        [
            sin_O * cos_w + cos_O * sin_w * cos_i,
            -sin_O * sin_w + cos_O * cos_w * cos_i,
            -cos_O * sin_i
        ],
        [
            sin_w * sin_i,
            cos_w * sin_i,
            cos_i
        ]
    ])

    position = rotation @ r_pf
    velocity = rotation @ v_pf

    return np.concatenate([
        position,
        velocity
    ])


# ============================================================
# 10. LOAD THE ENTIRE VALID DEBRIS CATALOG
# ============================================================

print("\n========== LOADING DEBRIS CATALOG ==========")

df = pd.read_csv(DATASET_FILE)

required_columns = [
    "norad_id",
    "eccentricity",
    "inclination",
    "raan",
    "arg_perigee",
    "mean_anomaly",
    "mean_motion",
    "bstar"
]

df = df.dropna(
    subset=required_columns
).copy()

for col in required_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.dropna(
    subset=required_columns
)

finite_mask = np.isfinite(
    df[required_columns].to_numpy(dtype=np.float64)
).all(axis=1)

df = df.loc[finite_mask].copy()

df = df.drop_duplicates(
    subset="norad_id"
)

valid_mask = (
    (df["norad_id"] > 0)
    & (df["bstar"] > 0.0)
    & (df["eccentricity"] >= 0.0)
    & (df["eccentricity"] < DEBRIS_MAX_ECCENTRICITY)
    & (df["mean_motion"] > 0.0)
)

df = df.loc[valid_mask].copy()

mean_motion_rad_s = (
    df["mean_motion"].to_numpy(dtype=np.float64)
    * 2.0 * np.pi / 86400.0
)

a_est = (
    MU / mean_motion_rad_s**2
)**(1.0 / 3.0)

ecc = df["eccentricity"].to_numpy(dtype=np.float64)

perigee_alt = a_est * (1.0 - ecc) - RE
apogee_alt = a_est * (1.0 + ecc) - RE

df = df[
    (perigee_alt >= DEBRIS_MIN_PERIGEE_ALT_KM)
    & (apogee_alt <= DEBRIS_MAX_APOGEE_ALT_KM)
].copy()

df = df.reset_index(drop=True)

if len(df) == 0:
    raise RuntimeError(
        "No valid debris objects remain after filtering."
    )

print("Valid real debris objects:", len(df))
print("Requested encounter count:", N_SAMPLES)
print("Encounter groups:", N_HOURS)
print("Encounters per group:", ENCOUNTERS_PER_HOUR)
print("Debris sampling: WITH replacement")


# ============================================================
# 11. BUILD THE FULL DEBRIS INITIALIZATION CATALOG
# ============================================================

print("\n========== BUILDING FULL DEBRIS INITIALIZATION BATCH ==========")

catalog_norad_ids = df["norad_id"].to_numpy(
    dtype=np.int64
)

catalog_bstar = df["bstar"].to_numpy(
    dtype=np.float64
)

catalog_ball_coeff = (
    2.0 * catalog_bstar / BSTAR_RHO0
)

catalog_elements = []

for _, row in df.iterrows():

    catalog_elements.append({

        "mean_motion": float(row["mean_motion"]),
        "eccentricity": float(row["eccentricity"]),
        "inclination": float(row["inclination"]),
        "raan": float(row["raan"]),
        "argp": float(row["arg_perigee"]),
        "mean_anomaly": float(row["mean_anomaly"]),
        "bstar": float(row["bstar"])
    })

N_CATALOG = len(catalog_elements)

catalog_ball_tensor = torch.as_tensor(
    catalog_ball_coeff,
    dtype=DTYPE,
    device=DEVICE
).reshape(-1, 1)

print("Catalog objects initialized:", N_CATALOG)


# ============================================================
# 12. INITIALIZE ALL DEBRIS OBJECTS TOGETHER
# ============================================================

print(
    f"\n========== INITIALIZING ALL {N_CATALOG} DEBRIS OBJECTS =========="
)

debris_catalog = SatellitePropagator.from_elements(
    elements=catalog_elements,
    epoch=EPOCH,
    atmosphere=atmosphere,
    initialization="sgp4",
    device=DEVICE,
    dtype=DTYPE,
    ball_coeff=catalog_ball_tensor
)

print(
    "Full debris batch shape:",
    debris_catalog.get_positions().shape
)

catalog_epoch_positions = to_numpy(
    debris_catalog.get_positions()
).copy()

catalog_epoch_velocities = to_numpy(
    debris_catalog.get_velocities()
).copy()


# ============================================================
# 13. PROPAGATE FULL DEBRIS CATALOG THROUGH 24 HOURS
# ============================================================

print(
    "\n========== PROPAGATING FULL DEBRIS CATALOG "
    "THROUGH 24 HOURS =========="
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

print("\nCatalog propagation through 24 hours complete.")


# ============================================================
# 14. GENERATE ONE VALID HOST ENCOUNTER CANDIDATE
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

        return (
            candidate_state,
            attempt + 1,
            relative_speed_mps
        )

    raise RuntimeError(
        "Could not generate an encounter-epoch-valid host "
        f"after {MAX_CANDIDATE_ATTEMPTS_PER_ENCOUNTER} attempts."
    )


# ============================================================
# 15. GROUPED ACCEPTANCE-BASED ENCOUNTER GENERATION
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
accepted_host_states_0_roundtrip = []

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

roundtrip_conversion_runtime = 0.0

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
        # 15A. RANDOMLY SELECT REAL DEBRIS WITH REPLACEMENT
        # ----------------------------------------------------

        sampled_catalog_indices = rng.integers(
            low=0,
            high=N_CATALOG,
            size=batch_size
        )

        sampled_debris_states = catalog_states_conjunction[
            sampled_catalog_indices
        ]

        # ----------------------------------------------------
        # 15B. SAMPLE INDEPENDENT TARGET DISTANCES
        # ----------------------------------------------------

        batch_target_distances_m = rng.uniform(
            low=CONJUNCTION_DISTANCE_MIN_M,
            high=CONJUNCTION_DISTANCE_MAX_M,
            size=batch_size
        )

        # ----------------------------------------------------
        # 15C. GENERATE HOST ENCOUNTER CANDIDATES
        # ----------------------------------------------------

        batch_host_states = np.empty(
            (batch_size, 6),
            dtype=np.float64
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
                attempts,
                relative_speed
            ) = generate_host_candidate(
                sampled_debris_states[j],
                batch_target_distances_m[j]
            )

            batch_host_states[j] = host_state
            batch_generation_attempts[j] = attempts
            batch_relative_speeds[j] = relative_speed

        total_candidates_generated += batch_size

        # ----------------------------------------------------
        # 15D. BACKPROPAGATE ENTIRE CANDIDATE BATCH
        # ----------------------------------------------------

        host_batch = SatellitePropagator(
            positions=batch_host_states[:, :3],
            velocities=batch_host_states[:, 3:],
            epoch=encounter_epoch,
            atmosphere=atmosphere,
            device=DEVICE,
            dtype=DTYPE,
            ball_coeff=HOST_BALL_COEFF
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
        # 15E. VALIDATE INITIAL ORBITS AND ROUND-TRIP
        # ----------------------------------------------------

        accepted_this_round = 0
        rejected_this_round = 0

        conversion_start = time.perf_counter()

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
                0.0 <= parameters["eccentricity"] < 1.0
            ):
                rejected_this_round += 1
                continue

            try:

                elements = state_to_elements(
                    recovered_state
                )

                reconstructed_state = elements_to_state(
                    elements
                )

            except ValueError:

                rejected_this_round += 1
                continue

            # ------------------------------------------------
            # ACCEPT THIS ENCOUNTER
            # ------------------------------------------------

            accepted_host_states_conjunction.append(
                batch_host_states[j].copy()
            )

            accepted_host_states_0.append(
                recovered_state.copy()
            )

            accepted_host_states_0_roundtrip.append(
                reconstructed_state.copy()
            )

            accepted_host_elements.append(
                elements
            )

            accepted_initial_parameters.append(
                parameters
            )

            accepted_debris_indices.append(
                sampled_catalog_indices[j]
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

        roundtrip_conversion_runtime += (
            time.perf_counter() - conversion_start
        )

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
# 16. CONVERT ACCEPTED ENCOUNTERS TO ARRAYS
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

host_states_0_roundtrip = np.asarray(
    accepted_host_states_0_roundtrip,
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

host_positions_0_roundtrip = (
    host_states_0_roundtrip[:, :3]
)

host_velocities_0_roundtrip = (
    host_states_0_roundtrip[:, 3:]
)


# ============================================================
# 17. CHECK GENERATED ENCOUNTER CONDITIONS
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
# 18. ROUND-TRIP CONVERSION ACCURACY
# ============================================================

roundtrip_position_errors_m = (
    np.linalg.norm(
        host_positions_0_roundtrip - host_positions_0,
        axis=1
    ) * 1000.0
)

roundtrip_velocity_errors_mps = (
    np.linalg.norm(
        host_velocities_0_roundtrip - host_velocities_0,
        axis=1
    ) * 1000.0
)

print("\n========== CARTESIAN-KEPLERIAN-CARTESIAN ERRORS ==========")

print("\nPosition round-trip error (m):")
print("Maximum:", np.max(roundtrip_position_errors_m))
print("Minimum:", np.min(roundtrip_position_errors_m))
print("Mean:", np.mean(roundtrip_position_errors_m))
print("Median:", np.median(roundtrip_position_errors_m))

print("\nVelocity round-trip error (m/s):")
print("Maximum:", np.max(roundtrip_velocity_errors_mps))
print("Minimum:", np.min(roundtrip_velocity_errors_mps))
print("Mean:", np.mean(roundtrip_velocity_errors_mps))
print("Median:", np.median(roundtrip_velocity_errors_mps))


# ============================================================
# 19. GROUPED FORWARD VERIFICATION
# ============================================================

print("\n========== GROUPED FORWARD VERIFICATION ==========")

host_states_verified = np.empty(
    (N_SAMPLES, 6),
    dtype=np.float64
)

host_states_verified_roundtrip = np.empty(
    (N_SAMPLES, 6),
    dtype=np.float64
)

debris_states_verified = np.empty(
    (N_SAMPLES, 6),
    dtype=np.float64
)

host_verify_runtime = 0.0
host_roundtrip_verify_runtime = 0.0
debris_verify_runtime = 0.0

for encounter_hour in range(1, N_HOURS + 1):

    print("\n----------------------------------------")
    print(f"FORWARD VERIFICATION: HOUR {encounter_hour}")
    print("----------------------------------------")

    group_indices = np.where(
        accepted_encounter_hours == encounter_hour
    )[0]

    steps_to_encounter = (
        encounter_hour * STEPS_PER_HOUR
    )

    group_host_positions_0 = host_positions_0[
        group_indices
    ]

    group_host_velocities_0 = host_velocities_0[
        group_indices
    ]

    group_host_positions_0_roundtrip = (
        host_positions_0_roundtrip[group_indices]
    )

    group_host_velocities_0_roundtrip = (
        host_velocities_0_roundtrip[group_indices]
    )

    group_debris_positions_0 = selected_debris_epoch_positions[
        group_indices
    ]

    group_debris_velocities_0 = selected_debris_epoch_velocities[
        group_indices
    ]

    group_debris_ball_coeff = selected_debris_ball_coeff[
        group_indices
    ]

    group_debris_ball_tensor = torch.as_tensor(
        group_debris_ball_coeff,
        dtype=DTYPE,
        device=DEVICE
    ).reshape(-1, 1)

    # --------------------------------------------------------
    # 19A. DIRECT CARTESIAN HOST FORWARD PROPAGATION
    # --------------------------------------------------------

    host_verify_group = SatellitePropagator(
        positions=group_host_positions_0,
        velocities=group_host_velocities_0,
        epoch=EPOCH,
        atmosphere=atmosphere,
        device=DEVICE,
        dtype=DTYPE,
        ball_coeff=HOST_BALL_COEFF
    )

    elapsed = timed_propagate(
        host_verify_group,
        steps=steps_to_encounter,
        dt=DT,
        label=f"Direct host forward verification hour {encounter_hour}"
    )

    host_verify_runtime += elapsed

    host_states_verified[group_indices] = get_batch_states(
        host_verify_group
    )

    # --------------------------------------------------------
    # 19B. ROUND-TRIP CARTESIAN HOST FORWARD PROPAGATION
    # --------------------------------------------------------

    host_verify_group_roundtrip = SatellitePropagator(
        positions=group_host_positions_0_roundtrip,
        velocities=group_host_velocities_0_roundtrip,
        epoch=EPOCH,
        atmosphere=atmosphere,
        device=DEVICE,
        dtype=DTYPE,
        ball_coeff=HOST_BALL_COEFF
    )

    elapsed = timed_propagate(
        host_verify_group_roundtrip,
        steps=steps_to_encounter,
        dt=DT,
        label=f"Round-trip host forward verification hour {encounter_hour}"
    )

    host_roundtrip_verify_runtime += elapsed

    host_states_verified_roundtrip[group_indices] = (
        get_batch_states(host_verify_group_roundtrip)
    )

    # --------------------------------------------------------
    # 19C. SELECTED DEBRIS FORWARD PROPAGATION
    # --------------------------------------------------------

    debris_verify_group = SatellitePropagator(
        positions=group_debris_positions_0,
        velocities=group_debris_velocities_0,
        epoch=EPOCH,
        atmosphere=atmosphere,
        device=DEVICE,
        dtype=DTYPE,
        ball_coeff=group_debris_ball_tensor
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


# ============================================================
# 20. DIRECT AND ROUND-TRIP SEPARATION COMPARISON
# ============================================================

relative_positions_direct = (
    host_states_verified[:, :3]
    - debris_states_verified[:, :3]
)

relative_positions_roundtrip = (
    host_states_verified_roundtrip[:, :3]
    - debris_states_verified[:, :3]
)

relative_velocities_direct = (
    host_states_verified[:, 3:]
    - debris_states_verified[:, 3:]
)

relative_velocities_roundtrip = (
    host_states_verified_roundtrip[:, 3:]
    - debris_states_verified[:, 3:]
)

separations_direct_m = (
    np.linalg.norm(relative_positions_direct, axis=1) * 1000.0
)

separations_roundtrip_m = (
    np.linalg.norm(relative_positions_roundtrip, axis=1) * 1000.0
)

relative_speeds_direct_mps = (
    np.linalg.norm(relative_velocities_direct, axis=1) * 1000.0
)

relative_speeds_roundtrip_mps = (
    np.linalg.norm(relative_velocities_roundtrip, axis=1) * 1000.0
)

separation_errors_direct_m = np.abs(
    separations_direct_m - target_distances_m
)

separation_errors_roundtrip_m = np.abs(
    separations_roundtrip_m - target_distances_m
)

# Difference between the final Cartesian states.
final_position_difference_m = (
    np.linalg.norm(
        host_states_verified_roundtrip[:, :3]
        - host_states_verified[:, :3],
        axis=1
    ) * 1000.0
)

final_velocity_difference_mps = (
    np.linalg.norm(
        host_states_verified_roundtrip[:, 3:]
        - host_states_verified[:, 3:],
        axis=1
    ) * 1000.0
)

print("\n========== DIRECT CARTESIAN VERIFICATION ==========")

print("\nVerified separation (m):")
print("Minimum:", np.min(separations_direct_m))
print("Maximum:", np.max(separations_direct_m))
print("Mean:", np.mean(separations_direct_m))
print("Median:", np.median(separations_direct_m))

print("\nInstantaneous separation residual (m):")
print("Maximum:", np.max(separation_errors_direct_m))
print("Minimum:", np.min(separation_errors_direct_m))
print("Mean:", np.mean(separation_errors_direct_m))
print("Median:", np.median(separation_errors_direct_m))

print("\nVerified relative speed (m/s):")
print("Minimum:", np.min(relative_speeds_direct_mps))
print("Maximum:", np.max(relative_speeds_direct_mps))
print("Mean:", np.mean(relative_speeds_direct_mps))
print("Median:", np.median(relative_speeds_direct_mps))


print("\n========== KEPLERIAN ROUND-TRIP VERIFICATION ==========")

print("\nVerified separation (m):")
print("Minimum:", np.min(separations_roundtrip_m))
print("Maximum:", np.max(separations_roundtrip_m))
print("Mean:", np.mean(separations_roundtrip_m))
print("Median:", np.median(separations_roundtrip_m))

print("\nInstantaneous separation residual (m):")
print("Maximum:", np.max(separation_errors_roundtrip_m))
print("Minimum:", np.min(separation_errors_roundtrip_m))
print("Mean:", np.mean(separation_errors_roundtrip_m))
print("Median:", np.median(separation_errors_roundtrip_m))

print("\nVerified relative speed (m/s):")
print("Minimum:", np.min(relative_speeds_roundtrip_mps))
print("Maximum:", np.max(relative_speeds_roundtrip_mps))
print("Mean:", np.mean(relative_speeds_roundtrip_mps))
print("Median:", np.median(relative_speeds_roundtrip_mps))


print("\n========== DIFFERENCE BETWEEN APPROACHES ==========")

print("\nFinal host position difference (m):")
print("Maximum:", np.max(final_position_difference_m))
print("Minimum:", np.min(final_position_difference_m))
print("Mean:", np.mean(final_position_difference_m))
print("Median:", np.median(final_position_difference_m))

print("\nFinal host velocity difference (m/s):")
print("Maximum:", np.max(final_velocity_difference_mps))
print("Minimum:", np.min(final_velocity_difference_mps))
print("Mean:", np.mean(final_velocity_difference_mps))
print("Median:", np.median(final_velocity_difference_mps))

print("\nAbsolute difference in separation residuals (m):")

residual_difference_m = np.abs(
    separation_errors_roundtrip_m
    - separation_errors_direct_m
)

print("Maximum:", np.max(residual_difference_m))
print("Minimum:", np.min(residual_difference_m))
print("Mean:", np.mean(residual_difference_m))
print("Median:", np.median(residual_difference_m))


# ============================================================
# 21. VERIFICATION CHECKS
# ============================================================

failed_verification_direct = np.where(
    separation_errors_direct_m
    > MAX_VERIFICATION_DISTANCE_ERROR_M
)[0]

failed_verification_roundtrip = np.where(
    separation_errors_roundtrip_m
    > MAX_VERIFICATION_DISTANCE_ERROR_M
)[0]

if len(failed_verification_direct) > 0:

    raise RuntimeError(
        f"{len(failed_verification_direct)} direct Cartesian "
        "encounters failed forward verification. "
        f"First indices: {failed_verification_direct[:20]}"
    )

if len(failed_verification_roundtrip) > 0:

    raise RuntimeError(
        f"{len(failed_verification_roundtrip)} round-trip "
        "encounters failed forward verification. "
        f"First indices: {failed_verification_roundtrip[:20]}"
    )


# ============================================================
# 22. FINAL INITIAL CONDITIONS
# ============================================================

print("\n========== FINAL INITIAL CONDITIONS ==========")

results = []

for i in range(N_SAMPLES):

    elements = host_initial_elements[i]

    result = {
        "norad_id": int(selected_norad_ids[i]),
        "encounter_hour": int(accepted_encounter_hours[i]),
        "target_separation_m": float(target_distances_m[i]),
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
        "Requested instantaneous separation (m):",
        target_distances_m[i]
    )

    print(
        "Direct verified separation (m):",
        separations_direct_m[i]
    )

    print(
        "Round-trip verified separation (m):",
        separations_roundtrip_m[i]
    )

    print(
        "Direct separation residual (m):",
        separation_errors_direct_m[i]
    )

    print(
        "Round-trip separation residual (m):",
        separation_errors_roundtrip_m[i]
    )

    print(
        "Round-trip position error at epoch (m):",
        roundtrip_position_errors_m[i]
    )

    print(
        "Round-trip velocity error at epoch (m/s):",
        roundtrip_velocity_errors_mps[i]
    )

    print(
        "Generated relative speed (m/s):",
        generated_relative_speeds[i]
    )

    print(
        "Host generation attempts:",
        generation_attempts[i]
    )


# Seven-field output:
# [norad_id, a_km, eccentricity, inclination_rad,
#  raan_rad, argp_rad, true_anomaly_rad]

output_rows = []

for result in results:

    output_rows.append([
        result["norad_id"],
        result["a_m"] / 1000.0,
        result["eccentricity"],
        result["inclination_rad"],
        result["raan_rad"],
        result["argp_rad"],
        result["true_anomaly_rad"]
    ])

print("\n========== SEVEN-FIELD OUTPUT ==========")

for row in output_rows:
    print(row)


# ============================================================
# 23. PERFORMANCE SUMMARY
# ============================================================

if DEVICE == "cuda":
    torch.cuda.synchronize()

pipeline_elapsed = time.perf_counter() - pipeline_start

total_propagation_runtime = (
    debris_runtime
    + total_backward_runtime
    + host_verify_runtime
    + host_roundtrip_verify_runtime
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

print("\nIndividual runtimes:")

print(
    "Full 24-hour debris catalog propagation:",
    f"{debris_runtime:.3f} seconds"
)

print(
    "Total host backward propagation:",
    f"{total_backward_runtime:.3f} seconds"
)

print(
    "Cartesian-Keplerian-Cartesian conversion:",
    f"{roundtrip_conversion_runtime:.3f} seconds"
)

print(
    "Direct host forward verification:",
    f"{host_verify_runtime:.3f} seconds"
)

print(
    "Round-trip host forward verification:",
    f"{host_roundtrip_verify_runtime:.3f} seconds"
)

print(
    "Selected debris forward verification:",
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
# 24. COMPLETE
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

print("Backward duration range: 1 to 24 hours")
print("Forward verification duration range: 1 to 24 hours")

print("Timestep:", DT, "seconds")
print("Device:", DEVICE)

print("\n========== DIRECT SEPARATION RESIDUAL STATISTICS ==========")

print("Maximum (m):", np.max(separation_errors_direct_m))
print("Minimum (m):", np.min(separation_errors_direct_m))
print("Mean (m):", np.mean(separation_errors_direct_m))
print("Median (m):", np.median(separation_errors_direct_m))

print("\n========== ROUND-TRIP SEPARATION RESIDUAL STATISTICS ==========")

print("Maximum (m):", np.max(separation_errors_roundtrip_m))
print("Minimum (m):", np.min(separation_errors_roundtrip_m))
print("Mean (m):", np.mean(separation_errors_roundtrip_m))
print("Median (m):", np.median(separation_errors_roundtrip_m))

print("\n========== ROUND-TRIP STATE DIFFERENCE STATISTICS ==========")

print("Position maximum (m):", np.max(final_position_difference_m))
print("Position minimum (m):", np.min(final_position_difference_m))
print("Position mean (m):", np.mean(final_position_difference_m))
print("Position median (m):", np.median(final_position_difference_m))

print("Velocity maximum (m/s):", np.max(final_velocity_difference_mps))
print("Velocity minimum (m/s):", np.min(final_velocity_difference_mps))
print("Velocity mean (m/s):", np.mean(final_velocity_difference_mps))
print("Velocity median (m/s):", np.median(final_velocity_difference_mps))

print("\nIntegrator: Original custom RK4")
print("Force model: Original 2-body + J2 + atmospheric drag")
print("Files saved: None")
