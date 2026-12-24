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

EPOCH = datetime(
    2026, 1, 1, 0, 0, 0,
    tzinfo=timezone.utc
)

SIMULATION_SECONDS = 3600.0
DT = 1.0
STEPS = int(SIMULATION_SECONDS / DT)

DEBRIS_ID = 66625

# Desired encounter distance
ENCOUNTER_DISTANCE_M = 1000.0

HOST_MASS = 11.0
HOST_AREA = 0.055
HOST_CD = 2.2

HOST_BALL_COEFF = HOST_CD * HOST_AREA / HOST_MASS


# ============================================================
# LOAD DEBRIS CARTESIAN STATE
# ============================================================

debris_data = pd.read_csv("debris.csv")

debris_row = debris_data.loc[
    pd.to_numeric(debris_data["norad_id"], errors="coerce") == DEBRIS_ID
]

if len(debris_row) != 1:
    raise ValueError(
        f"Expected one state for NORAD {DEBRIS_ID}, "
        f"found {len(debris_row)}."
    )

debris_row = debris_row.iloc[0]

debris_position = torch.tensor(
    [[
        float(debris_row["x"]),
        float(debris_row["y"]),
        float(debris_row["z"])
    ]],
    dtype=DTYPE,
    device=DEVICE
)

debris_velocity = torch.tensor(
    [[
        float(debris_row["vx"]),
        float(debris_row["vy"]),
        float(debris_row["vz"])
    ]],
    dtype=DTYPE,
    device=DEVICE
)

debris_ball_coeff = torch.tensor(
    [[float(debris_row["ball_coeff"])]],
    dtype=DTYPE,
    device=DEVICE
)


# ============================================================
# LOAD HOST KEPLERIAN CONFIGURATION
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
# INITIALIZE DEBRIS PROPAGATOR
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
# INITIAL RELATIVE STATE
# ============================================================

with torch.no_grad():

    relative_position = (
        debris_propagator.r_sat - host_propagator.r_sat
    )

    relative_velocity = (
        debris_propagator.v_sat - host_propagator.v_sat
    )

    initial_distance = torch.linalg.vector_norm(
        relative_position,
        dim=1
    )

    initial_speed = torch.linalg.vector_norm(
        relative_velocity,
        dim=1
    )


# Persistent encounter state
encounter_reached = False
encounter_time = None

print(
    f"\nSecond | Separation (m) | Relative speed (m/s) "
    f"| Time to {ENCOUNTER_DISTANCE_M:.1f}m (s)"
)
print("-" * 80)


# ============================================================
# BUILD PROPAGATION TABLES
# ============================================================

debris_propagator.build_tables(STEPS, DT)
host_propagator.build_tables(STEPS, DT)


# ============================================================
# LIVE PROPAGATION AND ENCOUNTER MONITORING
# ============================================================

try:

    with torch.no_grad():

        # Display initial state at t = 0
        for step in range(STEPS + 1):

            if step > 0:

                debris_propagator.rk4(DT, step - 1)
                host_propagator.rk4(DT, step - 1)

            # Current relative Cartesian state
            relative_position = (
                debris_propagator.r_sat - host_propagator.r_sat
            )

            relative_velocity = (
                debris_propagator.v_sat - host_propagator.v_sat
            )

            # Separation magnitude (km)
            distance = torch.linalg.vector_norm(
                relative_position,
                dim=1
            )

            # Relative speed magnitude (km/s)
            relative_speed = torch.linalg.vector_norm(
                relative_velocity,
                dim=1
            )

            # ====================================================
            # TIME TO REACH ENCOUNTER DISTANCE
            # ====================================================

            encounter_distance_km = ENCOUNTER_DISTANCE_M / 1000.0

            radial_dot_velocity = torch.sum(
                relative_position * relative_velocity,
                dim=1
            )

            speed_squared = torch.sum(
                relative_velocity ** 2,
                dim=1
            )

            distance_squared = torch.sum(
                relative_position ** 2,
                dim=1
            )

            discriminant = (
                radial_dot_velocity ** 2
                - speed_squared * (
                    distance_squared - encounter_distance_km ** 2
                )
            )

            valid = (
                (speed_squared > 1e-20)
                & (discriminant >= 0)
                & (distance > encounter_distance_km)
            )

            time_to_encounter = torch.where(
                valid,
                (
                    -radial_dot_velocity
                    - torch.sqrt(torch.clamp(discriminant, min=0.0))
                ) / speed_squared,
                torch.full_like(speed_squared, float("nan"))
            )

            # ====================================================
            # CONVERT UNITS FOR DISPLAY
            # ====================================================

            distance_m = distance[0].item() * 1000.0

            relative_speed_ms = (
                relative_speed[0].item() * 1000.0
            )

            time_to_encounter_seconds = (
                time_to_encounter[0].item()
            )

            # ====================================================
            # PERSISTENT ENCOUNTER DETECTION
            # ====================================================

            if (
                not encounter_reached
                and distance_m <= ENCOUNTER_DISTANCE_M
            ):
                encounter_reached = True
                encounter_time = step * DT

                print(
                    f"\n*** ENCOUNTER DISTANCE REACHED ***\n"
                    f"Time: {encounter_time:.1f} seconds\n"
                    f"Separation: {distance_m:.3f} m\n"
                    f"Relative speed: {relative_speed_ms:.6f} m/s\n"
                )

            # Display REACHED once threshold has been crossed
            if encounter_reached:
                time_display = "REACHED"
            elif np.isfinite(time_to_encounter_seconds):
                time_display = f"{time_to_encounter_seconds:.3f}"
            else:
                time_display = "N/A"

            print(
                f"{step * DT:6.0f} | "
                f"{distance_m:15.3f} | "
                f"{relative_speed_ms:20.6f} | "
                f"{time_display:>15}"
            )

finally:

    debris_propagator.free_tables()
    host_propagator.free_tables()


# ============================================================
# FINAL RESULTS
# ============================================================

print("\nSimulation complete.")

if encounter_reached:
    print(
        f"Encounter threshold reached at "
        f"{encounter_time:.1f} seconds."
    )
else:
    print(
        f"Encounter threshold of {ENCOUNTER_DISTANCE_M:.1f} m "
        f"was not reached."
    )