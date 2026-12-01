import numpy as np
from sklearn.cluster import KMeans
from itertools import combinations
import pandas as pd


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
# USER SETTINGS
# ============================================================

N_CLUSTERS = 4       # Change this to 2, 3, 4, 5, etc.
MIN_ALTITUDE = 500   # km
MAX_ALTITUDE = 600   # km
RANDOM_STATE = 35

# ============================================================
# 1. CALCULATE APPROXIMATE ORBITAL ALTITUDES
# ============================================================

MU = 398600.8
R_EARTH = 6378.135

n = mean_motion * (2 * np.pi / 86400.0)

semi_major = (MU / n**2)**(1/3)
altitude = semi_major - R_EARTH

# ============================================================
# 2. FILTER DATA
# ============================================================

valid = (
    np.isfinite(eccen) &
    np.isfinite(incln) &
    np.isfinite(raan) &
    np.isfinite(mean_motion) &
    np.isfinite(altitude) &
    np.isfinite(id) &
    (mean_motion > 0) &
    (eccen >= 0) &
    (incln >= 0) &
    (incln <= 180) &
    (altitude >= MIN_ALTITUDE) &
    (altitude <= MAX_ALTITUDE)
)

filtered_ids = id[valid]
inc = incln[valid]
raan_filtered = np.mod(raan[valid], 360)
alt = altitude[valid]

if N_CLUSTERS < 2 or N_CLUSTERS > len(inc):
    raise ValueError("Invalid number of clusters.")

print("Objects retained:", len(inc))

# ============================================================
# 3. CONVERT TO ORBITAL PLANE NORMAL VECTORS
# ============================================================

i_rad = np.radians(inc)
raan_rad = np.radians(raan_filtered)

normals = np.column_stack((
    np.sin(i_rad) * np.sin(raan_rad),
    -np.sin(i_rad) * np.cos(raan_rad),
    np.cos(i_rad)
))

# ============================================================
# 4. K-MEANS CLUSTERING
# ============================================================

model = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=RANDOM_STATE,
    n_init=30
)

labels = model.fit_predict(normals)

# ============================================================
# 5. FIND REPRESENTATIVE CONFIGURATIONS
# ============================================================

representatives = []
cluster_centers = []

print("\n========== HOST CONFIGURATIONS ==========")

for cluster in range(N_CLUSTERS):

    indices = np.where(labels == cluster)[0]
    vectors = normals[indices]

    center = model.cluster_centers_[cluster]
    center = center / np.linalg.norm(center)

    # Angular distance to cluster center
    dots = np.clip(vectors @ center, -1, 1)
    angles = np.arccos(dots)

    # Actual catalog object nearest to cluster center
    representative_idx = indices[np.argmin(angles)]

    representatives.append(representative_idx)
    cluster_centers.append(center)

    rms_dispersion = np.degrees(
        np.sqrt(np.mean(angles**2))
    )

    print(f"\nHOST CONFIGURATION {cluster + 1}")
    print("-----------------------------------")
    print("Population:", len(indices))
    print("Population percentage:",
          100 * len(indices) / len(inc), "%")
    print("Representative NORAD ID:",
          filtered_ids[representative_idx])
    print("Inclination:",
          inc[representative_idx], "degrees")
    print("RAAN:",
          raan_filtered[representative_idx], "degrees")
    print("Altitude:",
          alt[representative_idx], "km")
    print("RMS angular dispersion:",
          rms_dispersion, "degrees")

# ============================================================
# 6. PAIRWISE ANGULAR SEPARATIONS
# ============================================================

print("\n========== PAIRWISE PLANE SEPARATIONS ==========")

for a, b in combinations(range(N_CLUSTERS), 2):

    dot = np.clip(
        np.dot(cluster_centers[a], cluster_centers[b]),
        -1.0,
        1.0
    )

    separation = np.degrees(np.arccos(dot))

    print(
        f"Host {a + 1} vs Host {b + 1}: "
        f"{separation:.4f} degrees"
    )

# ============================================================
# 7. FINAL CONFIGURATION SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

for j, idx in enumerate(representatives):

    print(
        f"Host {j + 1}: "
        f"Inclination = {inc[idx]:.6f}°, "
        f"RAAN = {raan_filtered[idx]:.6f}°, "
        f"Altitude = {alt[idx]:.3f} km"
    )