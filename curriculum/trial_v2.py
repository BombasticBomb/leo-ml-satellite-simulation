
import numpy as np
import satkit as sk
from datetime import datetime, timezone
import pandas as pd

# ============================================================
# 1. CONSTANTS AND SIMULATION SETTINGS
# ============================================================

rng = np.random.default_rng(35)

sats = 300000

# Coarse output sampling interval.
# This is NOT a fixed integration timestep for SatKit's adaptive integrator.
dt = 30.0

# Local refinement interval around detected CPA minima.
refinement_dt = 5.0

duration_hours = 36
duration_seconds = duration_hours * 3600

# Generate coarse output times, including the final simulation time.
sample_times_sec = np.arange(
    0.0,
    duration_seconds + 1e-9,
    dt
)

if sample_times_sec[-1] < duration_seconds:
    sample_times_sec = np.append(
        sample_times_sec,
        float(duration_seconds)
    )

num_steps = len(sample_times_sec) - 1

screening_radius = 150_000.0  # meters
cpa_threshold = 5_000.0       # meters (5 km)

sgp4_mu = 398600.8
sgp4_radius = 6378.135

date = datetime(
    2026, 8, 29, 8, 5, 41, 296128,
    tzinfo=timezone.utc
)

epoch = date.isoformat()
t0 = sk.time(epoch)
t_end = t0 + sk.duration(seconds=float(duration_seconds))

# Coarse interpolation times.
timesteps = [
    t0 + sk.duration(seconds=float(seconds))
    for seconds in sample_times_sec
]


# ============================================================
# 2. GENERATE SYNTHETIC ORBITAL POPULATION
# ============================================================

altitude = rng.uniform(500.0, 800.0, size=sats)
eccen = rng.uniform(0.001, 0.007, size=sats)
mean_an = rng.uniform(0.0, 360.0, size=sats)
aper = rng.uniform(0.0, 360.0, size=sats)
incln = rng.uniform(0, 180, size=sats)
raan = rng.uniform(0, 180, size=sats)
bstar = rng.normal(0.0, 1e-5, size=sats)



semi_major_axis = sgp4_radius + altitude

mean_motion = (
    np.sqrt(sgp4_mu / semi_major_axis**3)
    * (86400.0 / (2.0 * np.pi))
)


# ============================================================
# 3. DEFINE HOST SATELLITE
# ============================================================

host_altitude = 550.0
host_eccen = 0.005
host_incln = 53.0
host_raan = 35.0
host_argp = 0.0
host_mean_an = 0.0
host_bstar = 0.0

host_sma = sgp4_radius + host_altitude

host_mm = (
    np.sqrt(sgp4_mu / host_sma**3)
    * (86400.0 / (2.0 * np.pi))
)

host_omm = {
    "EPOCH": epoch,
    "MEAN_MOTION": float(host_mm),
    "ECCENTRICITY": host_eccen,
    "INCLINATION": host_incln,
    "RA_OF_ASC_NODE": host_raan,
    "ARG_OF_PERICENTER": host_argp,
    "MEAN_ANOMALY": host_mean_an,
    "BSTAR": host_bstar,
}


# ============================================================
# 4. BUILD DEBRIS OMM DICTIONARIES
# ============================================================

omms = []

for i in range(sats):
    omms.append({
        "EPOCH": epoch,
        "MEAN_MOTION": float(mean_motion[i]),
        "ECCENTRICITY": float(eccen[i]),
        "INCLINATION": float(incln[i]),
        "RA_OF_ASC_NODE": float(raan[i]),
        "ARG_OF_PERICENTER": float(aper[i]),
        "MEAN_ANOMALY": float(mean_an[i]),
        "BSTAR": float(bstar[i]),
    })


# ============================================================
# 5. INITIALIZE ALL OBJECTS WITH SGP4 AT t0 ONLY
# ============================================================

print("Initializing debris with SGP4...")

debris_pos_teme, debris_vel_teme, debris_errors = sk.sgp4(
    omms,
    [t0],
    errflag=True
)

host_pos_teme, host_vel_teme, host_errors = sk.sgp4(
    host_omm,
    [t0],
    errflag=True
)

debris_valid = (
    (debris_errors[:, 0] == sk.sgp4_error.success)
    & np.all(np.isfinite(debris_pos_teme[:, 0, :]), axis=1)
    & np.all(np.isfinite(debris_vel_teme[:, 0, :]), axis=1)
)

if host_errors[0] != sk.sgp4_error.success:
    raise RuntimeError("Host SGP4 initialization failed.")

print("Valid debris initial states:", np.count_nonzero(debris_valid))
print("Invalid debris initial states:", np.count_nonzero(~debris_valid))


# ============================================================
# 6. TRANSFORM INITIAL STATES: TEME -> GCRF
# ============================================================

print("Transforming initial states into GCRF...")

debris_pos_gcrf = np.full((sats, 3), np.nan, dtype=np.float64)
debris_vel_gcrf = np.full((sats, 3), np.nan, dtype=np.float64)

valid_indices = np.flatnonzero(debris_valid)

for count, i in enumerate(valid_indices, start=1):

    p, v = sk.frametransform.transform_state(
        sk.frame.TEME,
        sk.frame.GCRF,
        t0,
        debris_pos_teme[i, 0, :],
        debris_vel_teme[i, 0, :]
    )

    debris_pos_gcrf[i] = np.asarray(p).reshape(3)
    debris_vel_gcrf[i] = np.asarray(v).reshape(3)

    if count % 10000 == 0 or count == len(valid_indices):
        print(
            f"Transformed {count}/{len(valid_indices)} states"
        )

# Transform host initial state.

host_pos_gcrf, host_vel_gcrf = sk.frametransform.transform_state(
    sk.frame.TEME,
    sk.frame.GCRF,
    t0,
    host_pos_teme[0],
    host_vel_teme[0]
)

host_pos_gcrf = np.asarray(host_pos_gcrf).reshape(3)
host_vel_gcrf = np.asarray(host_vel_gcrf).reshape(3)


# ============================================================
# 7. CONFIGURE SATKIT NUMERICAL PROPAGATOR
# ============================================================

# SatKit default force model.
# Integrator: Verner 9(8).
# Adaptive numerical integration with dense output enabled.
#
# dt above controls requested output times, not the integrator's
# internal adaptive step size.

settings = sk.propsettings(
    integrator=sk.integrator.rkv98,
    enable_interp=True
)

settings.precompute_terms(
    t0,
    t_end,
    step=60.0
)


# ============================================================
# 8. NUMERICALLY PROPAGATE THE HOST
# ============================================================

print("\nNumerically propagating host...")

host_initial_state = np.concatenate((
    host_pos_gcrf,
    host_vel_gcrf
))

host_result = sk.propagate(
    host_initial_state,
    t0,
    duration_secs=float(duration_seconds),
    propsettings=settings
)

if not host_result.can_interp:
    raise RuntimeError("Host dense-output interpolation unavailable.")

host_states = host_result.interp(timesteps)
host_positions = host_states[:, :3]


# ============================================================
# 9. NUMERICALLY PROPAGATE ALL DEBRIS AND CALCULATE CPA
# ============================================================

# Counts objects inside the observation radius at each COARSE
# output time. These counts are sampled every dt seconds.

counts = np.zeros(len(sample_times_sec), dtype=np.int32)

# Minimum separation and its time for every debris object.

minimum_distance = np.full(sats, np.inf, dtype=np.float64)
minimum_distance_time = np.full(sats, np.nan, dtype=np.float64)

successful = 0
failed = 0

print("\nStarting numerical debris propagation...")
print("Coarse output interval:", dt, "seconds")
print("Local CPA refinement interval:", refinement_dt, "seconds")
print("Calculating CPA for every successfully propagated object...")

for count, i in enumerate(valid_indices, start=1):

    initial_state = np.concatenate((
        debris_pos_gcrf[i],
        debris_vel_gcrf[i]
    ))

    try:
        result = sk.propagate(
            initial_state,
            t0,
            duration_secs=float(duration_seconds),
            propsettings=settings
        )

        if not result.can_interp:
            raise RuntimeError(
                "Dense-output interpolation unavailable."
            )

        # ----------------------------------------------------
        # 9A. COARSE INTERPOLATION
        # ----------------------------------------------------

        states = result.interp(timesteps)
        debris_positions = states[:, :3]

        distances = np.linalg.norm(
            debris_positions - host_positions,
            axis=1
        )

        if not np.all(np.isfinite(distances)):
            failed += 1
            continue

        # Count objects inside the observation radius at
        # the requested coarse output times.

        counts += (
            distances <= screening_radius
        ).astype(np.int32)

        # ----------------------------------------------------
        # 9B. IDENTIFY LOCAL MINIMA
        # ----------------------------------------------------

        # A sampled point is a local minimum when it is no
        # farther than either neighboring sampled point.

        local_minima = np.flatnonzero(
            (distances[1:-1] <= distances[:-2])
            & (distances[1:-1] <= distances[2:])
        ) + 1

        # Also refine the global coarse minimum and both
        # endpoints to cover boundary cases.

        coarse_global_min = int(np.argmin(distances))

        candidate_centers = np.unique(
            np.concatenate((
                local_minima,
                np.array([
                    0,
                    len(sample_times_sec) - 1,
                    coarse_global_min
                ])
            ))
        )

        # ----------------------------------------------------
        # 9C. BUILD LOCAL REFINEMENT TIMES
        # ----------------------------------------------------

        refinement_time_arrays = []

        for center_idx in candidate_centers:

            center_time = sample_times_sec[center_idx]

            start_time = max(
                0.0,
                center_time - dt
            )

            end_time = min(
                float(duration_seconds),
                center_time + dt
            )

            local_times = np.arange(
                start_time,
                end_time + refinement_dt * 0.5,
                refinement_dt
            )

            # Ensure the exact interval endpoint is included.
            if local_times[-1] < end_time:
                local_times = np.append(
                    local_times,
                    end_time
                )

            refinement_time_arrays.append(local_times)

        # Combine and remove duplicate times.
        fine_times_sec = np.unique(
            np.concatenate(refinement_time_arrays)
        )

        fine_timesteps = [
            t0 + sk.duration(seconds=float(seconds))
            for seconds in fine_times_sec
        ]

        # ----------------------------------------------------
        # 9D. REFINE CPA USING DENSE OUTPUT
        # ----------------------------------------------------

        fine_states = result.interp(fine_timesteps)
        fine_positions = fine_states[:, :3]

        # Interpolate host positions at exactly the same
        # refinement times.

        fine_host_timesteps = fine_timesteps
        fine_host_states = host_result.interp(fine_host_timesteps)
        fine_host_positions = fine_host_states[:, :3]

        fine_distances = np.linalg.norm(
            fine_positions - fine_host_positions,
            axis=1
        )

        if not np.all(np.isfinite(fine_distances)):
            failed += 1
            continue

        # Find the refined minimum.
        fine_min_idx = int(np.argmin(fine_distances))

        minimum_distance[i] = fine_distances[fine_min_idx]
        minimum_distance_time[i] = fine_times_sec[fine_min_idx]

        successful += 1

    except Exception as exc:
        failed += 1

        if failed <= 5:
            print(f"Propagation failed for debris {i}: {exc}")

    if count % 100 == 0 or count == len(valid_indices):
        print(
            f"Processed {count}/{len(valid_indices)} | "
            f"Successful: {successful} | "
            f"Failed: {failed}"
        )


# ============================================================
# 10. STATISTICAL SUMMARY
# ============================================================

print("\n========== STATISTICAL SUMMARY ==========")

print("Generated satellites:", sats)
print("Valid initial states:", len(valid_indices))
print("Successful numerical propagations:", successful)
print("Failed numerical propagations:", failed)

print("Simulation duration:", duration_hours, "hours")
print("Coarse output interval:", dt, "seconds")
print("Local CPA refinement interval:", refinement_dt, "seconds")
print("Observation radius:", screening_radius / 1000, "km")

print("\nNearby-object count at coarse output times:")
print("Minimum:", np.min(counts))
print("Maximum:", np.max(counts))
print("Median:", np.median(counts))
print("Average:", np.mean(counts))

print("Zero-count samples:", np.count_nonzero(counts == 0))
print("Nonzero-count samples:", np.count_nonzero(counts > 0))


# ============================================================
# 11. FILTER ALL DEBRIS BY CLOSEST APPROACH
# ============================================================

valid_minimums = (
    np.isfinite(minimum_distance)
    & np.isfinite(minimum_distance_time)
)

qualifying_indices = np.flatnonzero(
    valid_minimums
    & (minimum_distance <= cpa_threshold)
)

# Sort by increasing CPA distance.

qualifying_indices = qualifying_indices[
    np.argsort(minimum_distance[qualifying_indices])
]


# ============================================================
# 12. PRINT OBJECTS WITH CPA <= 5 KM
# ============================================================

print(
    f"\n========== DEBRIS WITH CPA <= "
    f"{cpa_threshold / 1000:.2f} KM =========="
)

print("CPA threshold:", cpa_threshold / 1000, "km")
print("Objects meeting threshold:", len(qualifying_indices))

if len(qualifying_indices) > 0:

    print("\nObjects sorted by closest approach:\n")

    for i in qualifying_indices:

        print(
            f"Debris {i:6d} | "
            f"CPA: {minimum_distance[i] / 1000:.6f} km | "
            f"Time of CPA: {minimum_distance_time[i]:.1f} s | "
            f"Time of CPA: {minimum_distance_time[i] / 3600:.4f} hours"
        )

else:
    print(
        f"No objects had a closest approach within "
        f"{cpa_threshold / 1000:.2f} km."
    )


# ============================================================
# 13. OVERALL CLOSEST APPROACH
# ============================================================

if np.any(valid_minimums):

    global_min_idx = np.nanargmin(minimum_distance)

    print("\n========== OVERALL CLOSEST APPROACH ==========")

    print("Debris index:", global_min_idx)

    print(
        "Minimum separation:",
        f"{minimum_distance[global_min_idx] / 1000:.6f} km"
    )

    print(
        "Time of closest approach:",
        f"{minimum_distance_time[global_min_idx]:.1f} seconds"
    )

    print(
        "Objects with CPA within 150 km:",
        np.count_nonzero(
            valid_minimums
            & (minimum_distance <= screening_radius)
        )
    )

    print(
        "Objects with CPA within 5 km:",
        np.count_nonzero(
            valid_minimums
            & (minimum_distance <= 5000.0)
        )
    )

    print(
        "Objects with CPA within 1 km:",
        np.count_nonzero(
            valid_minimums
            & (minimum_distance <= 1000.0)
        )
    )
