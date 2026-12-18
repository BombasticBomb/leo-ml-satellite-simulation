
import satkit as sk
import numpy as np

# ============================================================
# 1. CONFIGURATION
# ============================================================

rng = np.random.default_rng(42)

MU = float(sk.consts.mu_earth)
RE = float(sk.consts.earth_radius)

EPOCH = sk.time(2025, 12, 31, 16, 35, 0)

SIMULATION_HOURS = 72.0
QUERY_HOUR = 9.0

# Desired separation at encounter (meters)
REFERENCE_DISTANCE_M = 0.0

# Random relative velocity at encounter (m/s)
MIN_RELATIVE_SPEED_MPS = 50.0
MAX_RELATIVE_SPEED_MPS = 200.0

# Host orbit validity constraints
MIN_PERIGEE_ALTITUDE_KM = 200.0
MAX_APOGEE_ALTITUDE_KM = 2000.0

# 6U CubeSat physical properties
HOST_MASS_KG = 12.0
HOST_AREA_M2 = 0.055
HOST_CD = 2.2

HOST_CDA_OVER_M = (
    HOST_CD * HOST_AREA_M2 / HOST_MASS_KG
)

# Propagation durations
QUERY_SECONDS = QUERY_HOUR * 3600.0
SIMULATION_SECONDS = SIMULATION_HOURS * 3600.0

encounter_epoch = (
    EPOCH + sk.duration.from_hours(QUERY_HOUR)
)


# ============================================================
# 2. GENERATE DIRECT KEPLERIAN ELEMENTS
# ============================================================

def generate_random_keplerian(altitude_range_km):

    altitude_km = rng.uniform(*altitude_range_km)

    a = RE + altitude_km * 1000.0

    eccentricity = rng.uniform(0.0001, 0.005)
    inclination = np.radians(rng.uniform(45.0, 60.0))

    raan = np.radians(rng.uniform(0.0, 360.0))
    argp = np.radians(rng.uniform(0.0, 360.0))
    true_anomaly = np.radians(rng.uniform(0.0, 360.0))

    return {
        "a": a,
        "eccentricity": eccentricity,
        "inclination": inclination,
        "raan": raan,
        "argp": argp,
        "true_anomaly": true_anomaly
    }


def keplerian_to_state(elements):

    kep = sk.kepler(
        elements["a"],
        elements["eccentricity"],
        elements["inclination"],
        elements["raan"],
        elements["argp"],
        elements["true_anomaly"]
    )

    position, velocity = kep.to_pv()

    return np.concatenate([
        np.asarray(position, dtype=np.float64),
        np.asarray(velocity, dtype=np.float64)
    ])


# ============================================================
# 3. GENERATE DEBRIS
# ============================================================

debris_elements = generate_random_keplerian(
    altitude_range_km=(450.0, 650.0)
)

debris_initial_state = keplerian_to_state(
    debris_elements
)

print("\n========== DEBRIS INITIAL CONDITIONS ==========")

print("Semimajor axis (km):",
      debris_elements["a"] / 1000.0)

print("Eccentricity:",
      debris_elements["eccentricity"])

print("Inclination (deg):",
      np.degrees(debris_elements["inclination"]))

print("RAAN (deg):",
      np.degrees(debris_elements["raan"]))

print("Argument of perigee (deg):",
      np.degrees(debris_elements["argp"]))

print("True anomaly (deg):",
      np.degrees(debris_elements["true_anomaly"]))

print("\nInitial position (km):")
print(debris_initial_state[:3] / 1000.0)

print("Initial velocity (km/s):")
print(debris_initial_state[3:] / 1000.0)


# ============================================================
# 4. PROPAGATION SETTINGS
# ============================================================

settings = sk.propsettings(
    gravity_model=sk.gravmodel.egm2008,
    gravity_degree=8,
    integrator=sk.integrator.rkv98,
    abs_error=1e-8,
    rel_error=1e-9,
    enable_interp=True,
    use_sun_gravity=True,
    use_moon_gravity=True
)


# ============================================================
# 5. HOST PHYSICAL PROPERTIES
# ============================================================

host_properties = sk.satproperties(
    cdaoverm=HOST_CDA_OVER_M,
    craoverm=0.0
)


# ============================================================
# 6. PROPAGATE DEBRIS FOR 72 HOURS
# ============================================================

print("\n========== PROPAGATING DEBRIS ==========")

debris_result = sk.propagate(
    debris_initial_state,
    EPOCH,
    duration_secs=SIMULATION_SECONDS,
    propsettings=settings
)

print(debris_result.stats)


# ============================================================
# 7. EXTRACT DEBRIS STATE AT HOUR 9
# ============================================================

debris_state_9 = np.asarray(
    debris_result.interp(encounter_epoch),
    dtype=np.float64
)

debris_position_9 = debris_state_9[:3]
debris_velocity_9 = debris_state_9[3:]

print("\n========== DEBRIS AT ENCOUNTER ==========")

print("Position (km):")
print(debris_position_9 / 1000.0)

print("Velocity (km/s):")
print(debris_velocity_9 / 1000.0)

print("Speed (km/s):",
      np.linalg.norm(debris_velocity_9) / 1000.0)


# ============================================================
# 8. ORBIT VALIDATION
# ============================================================

def get_orbital_parameters(position, velocity):

    r = np.asarray(position, dtype=np.float64)
    v = np.asarray(velocity, dtype=np.float64)

    r_mag = np.linalg.norm(r)
    v_mag = np.linalg.norm(v)

    h = np.cross(r, v)

    specific_energy = (
        0.5 * v_mag**2 - MU / r_mag
    )

    # Reject unbound or parabolic trajectories
    if specific_energy >= 0.0:
        return None

    semi_major_axis = (
        -MU / (2.0 * specific_energy)
    )

    eccentricity_vector = (
        np.cross(v, h) / MU - r / r_mag
    )

    eccentricity = np.linalg.norm(
        eccentricity_vector
    )

    if eccentricity >= 1.0:
        return None

    perigee = (
        semi_major_axis * (1.0 - eccentricity)
    )

    apogee = (
        semi_major_axis * (1.0 + eccentricity)
    )

    return {
        "a_km": semi_major_axis / 1000.0,
        "eccentricity": eccentricity,
        "perigee_altitude_km": (perigee - RE) / 1000.0,
        "apogee_altitude_km": (apogee - RE) / 1000.0
    }


# ============================================================
# 9. CONSTRUCT CONTROLLED HOST ENCOUNTER
# ============================================================

host_position_9_target = None
host_velocity_9_target = None
relative_velocity_vector = None
relative_position_vector = None
host_orbit_parameters = None

for attempt in range(10000):

    # Random relative velocity direction
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)

    relative_speed = rng.uniform(
        MIN_RELATIVE_SPEED_MPS,
        MAX_RELATIVE_SPEED_MPS
    )

    candidate_relative_velocity = (
        direction * relative_speed
    )

    candidate_host_velocity = (
        debris_velocity_9 + candidate_relative_velocity
    )

    # Generate a random separation direction perpendicular
    # to the relative velocity. This makes the encounter
    # occur at the intended instant of closest approach.

    offset_direction = rng.normal(size=3)

    offset_direction -= (
        np.dot(offset_direction, direction) * direction
    )

    offset_norm = np.linalg.norm(offset_direction)

    if offset_norm < 1e-10:
        continue

    offset_direction /= offset_norm

    candidate_offset = (
        offset_direction * REFERENCE_DISTANCE_M
    )

    candidate_host_position = (
        debris_position_9 + candidate_offset
    )

    # Check whether the resulting host orbit is valid
    parameters = get_orbital_parameters(
        candidate_host_position,
        candidate_host_velocity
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

    host_position_9_target = candidate_host_position
    host_velocity_9_target = candidate_host_velocity

    relative_velocity_vector = candidate_relative_velocity
    relative_position_vector = candidate_offset

    host_orbit_parameters = parameters

    break


if host_position_9_target is None:
    raise RuntimeError(
        "Could not generate a valid host orbit after 10000 attempts."
    )


host_state_9_target = np.concatenate([
    host_position_9_target,
    host_velocity_9_target
])


print("\n========== CONSTRUCTED HOST ENCOUNTER ==========")

print("Target position (km):")
print(host_position_9_target / 1000.0)

print("Target velocity (km/s):")
print(host_velocity_9_target / 1000.0)

print("\nRelative position (m):")
print(relative_position_vector)

print("Relative velocity (m/s):")
print(relative_velocity_vector)

print("Target separation (m):",
      np.linalg.norm(relative_position_vector))

print("Relative speed (m/s):",
      np.linalg.norm(relative_velocity_vector))

print("\nHost osculating orbit:")
print(host_orbit_parameters)

print("Generation attempts:", attempt + 1)


# ============================================================
# 10. BACKWARD PROPAGATE HOST TO INITIAL EPOCH
# ============================================================

print("\n========== BACKWARD PROPAGATING HOST ==========")

backward_result = sk.propagate(
    host_state_9_target,
    encounter_epoch,
    duration_secs=-QUERY_SECONDS,
    propsettings=settings,
    satproperties=host_properties
)

host_initial_state = np.asarray(
    backward_result.state,
    dtype=np.float64
)

print(backward_result.stats)

print("\nRecovered host initial Cartesian state:")

print("Position (km):")
print(host_initial_state[:3] / 1000.0)

print("Velocity (km/s):")
print(host_initial_state[3:] / 1000.0)


# ============================================================
# 11. CONVERT HOST INITIAL STATE TO KEPLERIAN ELEMENTS
# ============================================================

# This produces the host's osculating Keplerian elements
# at the common initial epoch.

host_initial_kepler = sk.kepler.from_pv(
    host_initial_state[:3],
    host_initial_state[3:]
)

# Reconstruct the initial Cartesian state directly
# from those Keplerian elements.

host_initial_position, host_initial_velocity = (
    host_initial_kepler.to_pv()
)

host_initial_state_from_kepler = np.concatenate([
    np.asarray(host_initial_position, dtype=np.float64),
    np.asarray(host_initial_velocity, dtype=np.float64)
])

print("\n========== HOST INITIAL KEPLERIAN ELEMENTS ==========")

print("Semimajor axis (km):",
      host_initial_kepler.a / 1000.0)

print("Eccentricity:",
      host_initial_kepler.eccen)

print("Inclination (deg):",
      np.degrees(host_initial_kepler.inclination))

print("RAAN (deg):",
      np.degrees(host_initial_kepler.raan))

print("Argument of perigee (deg):",
      np.degrees(host_initial_kepler.w))

print("True anomaly (deg):",
      np.degrees(host_initial_kepler.true_anomaly))

print("\nCartesian reconstruction error (m):",
      np.linalg.norm(
          host_initial_state_from_kepler[:3]
          - host_initial_state[:3]
      ))


# ============================================================
# 12. FORWARD PROPAGATE HOST FROM KEPLERIAN INITIALIZATION
# ============================================================

print("\n========== FORWARD PROPAGATING HOST ==========")

host_result = sk.propagate(
    host_initial_state_from_kepler,
    EPOCH,
    duration_secs=SIMULATION_SECONDS,
    propsettings=settings,
    satproperties=host_properties
)

print(host_result.stats)


# ============================================================
# 13. EXTRACT HOST STATE AT HOUR 9
# ============================================================

host_state_9 = np.asarray(
    host_result.interp(encounter_epoch),
    dtype=np.float64
)

host_position_9 = host_state_9[:3]
host_velocity_9 = host_state_9[3:]

print("\n========== HOST AT ENCOUNTER ==========")

print("Position (km):")
print(host_position_9 / 1000.0)

print("Velocity (km/s):")
print(host_velocity_9 / 1000.0)


# ============================================================
# 14. VERIFY CONJUNCTION
# ============================================================

relative_position = (
    host_position_9 - debris_position_9
)

relative_velocity = (
    host_velocity_9 - debris_velocity_9
)

actual_separation = np.linalg.norm(
    relative_position
)

actual_relative_speed = np.linalg.norm(
    relative_velocity
)

print("\n========== CONJUNCTION VERIFICATION ==========")

print("Target separation (m):",
      REFERENCE_DISTANCE_M)

print("Actual separation (m):",
      actual_separation)

print("Relative position (m):")
print(relative_position)

print("Relative velocity (m/s):")
print(relative_velocity)

print("Relative speed (m/s):",
      actual_relative_speed)

print("r_rel dot v_rel (m^2/s):",
      np.dot(relative_position, relative_velocity))

print("Separation error (m):",
      abs(actual_separation - REFERENCE_DISTANCE_M))


# ============================================================
# 15. BACKWARD/FORWARD REVERSIBILITY TEST
# ============================================================

print("\n========== REVERSIBILITY VERIFICATION ==========")

verification_backward = sk.propagate(
    host_state_9,
    encounter_epoch,
    duration_secs=-QUERY_SECONDS,
    propsettings=settings,
    satproperties=host_properties
)

verification_initial_state = np.asarray(
    verification_backward.state,
    dtype=np.float64
)

verification_forward = sk.propagate(
    verification_initial_state,
    EPOCH,
    duration_secs=QUERY_SECONDS,
    propsettings=settings,
    satproperties=host_properties
)

host_recovered_9 = np.asarray(
    verification_forward.state,
    dtype=np.float64
)

position_error = np.linalg.norm(
    host_recovered_9[:3] - host_state_9[:3]
)

velocity_error = np.linalg.norm(
    host_recovered_9[3:] - host_state_9[3:]
)

print("Position round-trip error (m):",
      position_error)

print("Velocity round-trip error (m/s):",
      velocity_error)


# ============================================================
# 16. FINAL INITIAL CONDITIONS
# ============================================================

print("\n========== FINAL INITIAL CONDITIONS ==========")

print("\nDEBRIS")

print("Keplerian elements:")
print(debris_elements)

print("Cartesian state:")
print(debris_initial_state)

print("\nHOST")

print("Initial osculating Keplerian elements:")
print({
    "a_m": host_initial_kepler.a,
    "eccentricity": host_initial_kepler.eccen,
    "inclination_rad": host_initial_kepler.inclination,
    "raan_rad": host_initial_kepler.raan,
    "argp_rad": host_initial_kepler.w,
    "true_anomaly_rad": host_initial_kepler.true_anomaly
})

print("Cartesian state:")
print(host_initial_state_from_kepler)

print("\nHOST PHYSICAL PROPERTIES")

print({
    "form_factor": "6U",
    "mass_kg": HOST_MASS_KG,
    "area_m2": HOST_AREA_M2,
    "cd": HOST_CD,
    "cda_over_m": HOST_CDA_OVER_M
})

print("\n========== COMPLETE ==========")
print("No files saved.")
