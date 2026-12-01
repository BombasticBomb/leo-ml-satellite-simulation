import pandas as pd
import numpy as np
import satkit as sk
from datetime import datetime, timezone


# ============================================================
# 1. CONSTANTS AND SIMULATION SETTINGS
# ============================================================

rng = np.random.default_rng(35)

sats = 20000

dt = 1.0
duration_hours = 2
num_steps = int(duration_hours * 3600 / dt)

screening_radius = 15_000.0  # meters
batch_size = 20

# WGS-72 constants used for SGP4 initialization
sgp4_mu = 398600.8
sgp4_radius = 6378.135

# Common epoch
date = datetime(
    2025, 12, 31, 8, 5, 41, 296128,
    tzinfo=timezone.utc
)

epoch = date.isoformat()
t0 = sk.time(epoch)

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
# Calculate mean motion (revolutions/day)
semi_major_axis = sgp4_radius + altitude

mean_motion = (
    np.sqrt(sgp4_mu / semi_major_axis**3)
    * (86400.0 / (2.0 * np.pi))
)


df = pd.read_csv("dataset.csv")
#Debris Id
id = df["norad_id"].to_numpy()
sats = len(id)
eccen = df["eccentricity"].to_numpy()
incln = df["inclination"].to_numpy()
raan = df["raan"].to_numpy()
aper = df["arg_perigee"].to_numpy()
mean_an = df["mean_anomaly"].to_numpy()
mean_motion = df["mean_motion"].to_numpy()
#bstar = df["bstar"].to_numpy()
print(eccen[0])



# ============================================================
# 3. DEFINE HOST SATELLITE
# ============================================================

host_altitude = 550.0
host_eccen = 0.005
host_incln = 53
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
# 4. BUILD OMM DICTIONARIES
# ============================================================

omms = []

for i in range(sats):

    omm = {
        "EPOCH": epoch,
        "MEAN_MOTION": float(mean_motion[i]),
        "ECCENTRICITY": round(float(eccen[i]), 15),
        "INCLINATION": float(incln[i]),
        "RA_OF_ASC_NODE": float(raan[i]),
        "ARG_OF_PERICENTER": float(aper[i]),
        "MEAN_ANOMALY": float(mean_an[i]),
        "BSTAR": float(bstar[i]),
    }

    omms.append(omm)


# ============================================================
# 5. GENERATE TIMESTAMPS
# ============================================================

timesteps = [
    t0 + sk.duration(seconds=float(i * dt))
    for i in range(num_steps + 1)
]

counts = np.zeros(len(timesteps), dtype=np.int32)


# ============================================================
# 6. PROPAGATE AND CALCULATE DISTANCES
# ============================================================

for start in range(0, len(timesteps), batch_size):

    end = min(start + batch_size, len(timesteps))

    batch_times = timesteps[start:end]

    # Propagate all generated satellites
    debris_pos, debris_vel, debris_errors = sk.sgp4(
        omms,
        batch_times,
        errflag=True
    )

    # Propagate host satellite at the same timestamps
    host_pos, host_vel, host_errors = sk.sgp4(
        host_omm,
        batch_times,
        errflag=True
    )

    # Compare positions at each timestamp
    for j in range(len(batch_times)):

        if host_errors[j] != sk.sgp4_error.success:
            continue

        # Both positions are in TEME, in meters
        distances = np.linalg.norm(
            debris_pos[:, j, :] - host_pos[j, :],
            axis=1
        )

        valid = (
            (debris_errors[:, j] == sk.sgp4_error.success)
            & np.isfinite(distances)
        )

        counts[start + j] = np.count_nonzero(
            valid & (distances <= screening_radius)
        )

    print(f"Processed {end}/{len(timesteps)} timestamps")


# ============================================================
# 7. PRINT RESULTS AT EVERY TIMESTEP
# ============================================================

hours = np.arange(len(counts)) * dt / 3600.0

print("\n========== 72-HOUR SCREENING RESULTS ==========")

for i in range(len(counts)):
    print(
        f"Step {i:5d} | "
        f"Time: {hours[i]:8.4f} hours | "
        f"Nearby satellites: {counts[i]}"
    )


# ============================================================
# 8. STATISTICAL SUMMARY
# ============================================================

print("\n========== STATISTICAL SUMMARY ==========")

print("Generated satellites:", sats)
print("Simulation duration:", duration_hours, "hours")
print("Time interval:", dt, "seconds")
print("Screening radius:", screening_radius / 1000, "km")

print("Minimum:", np.min(counts))
print("Maximum:", np.max(counts))
print("Median:", np.median(counts))
print("Average:", np.mean(counts))

print(
    "Zero-count timesteps:",
    np.count_nonzero(counts == 0)
)

print(
    "Nonzero-count timesteps:",
    np.count_nonzero(counts > 0)
)
