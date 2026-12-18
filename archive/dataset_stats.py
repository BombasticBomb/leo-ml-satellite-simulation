import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("dataset.csv")

# Your existing variables
id = df["norad_id"].to_numpy()
sats = len(id)
eccen = df["eccentricity"].to_numpy()
incln = df["inclination"].to_numpy()
raan = df["raan"].to_numpy()
aper = df["arg_perigee"].to_numpy()
mean_an = df["mean_anomaly"].to_numpy()
mean_motion = df["mean_motion"].to_numpy()
print(eccen[0])

# 1. Compute Mean Altitude (km) from Mean Motion (rev/day)
MU = 398600.4418  # km^3/s^2
R_EARTH = 6378.137  # km

n_rad_s = mean_motion * (2 * np.pi / 86400.0)
semi_major_axis = (MU / (n_rad_s**2)) ** (1.0 / 3.0)
altitude = semi_major_axis - R_EARTH

# 2. Count satellites in each Altitude range
alt_labels = ["0–800 km", "800–1200 km", "1200+ km"]
alt_counts = [
    np.sum((altitude >= 0) & (altitude < 800)),
    np.sum((altitude >= 800) & (altitude < 1200)),
    np.sum(altitude >= 1200),
]

# 3. Count satellites in each Eccentricity range
ecc_labels = [
    "Low (0–0.15)",
    "Moderate (0.15–0.5)",
    "High (0.5+)",
]
ecc_counts = [
    np.sum((eccen >= 0) & (eccen < 0.15)),
    np.sum((eccen >= 0.15) & (eccen < 0.5)),
    np.sum(eccen >= 0.5),
]

# 4. Dark Theme Styling & Plot
BG_COLOR = "#121212"
TEXT_COLOR = "#f0f0f0"

plt.style.use("dark_background")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6), facecolor=BG_COLOR)

# Main heading at the top with total count
fig.suptitle(
    f"Orbital Debris Distribution (Total Objects: {sats:,})",
    fontsize=14,
    fontweight="bold",
    color=TEXT_COLOR,
)

# Left Pie Chart: Altitude (percentages only)
wedges1, texts1, autotexts1 = ax1.pie(
    alt_counts,
    labels=alt_labels,
    autopct="%1.1f%%",
    startangle=140,
    colors=["#3b82f6", "#38bdf8", "#f59e0b"],
    wedgeprops={"edgecolor": BG_COLOR, "linewidth": 2},
    textprops={"fontsize": 10, "color": TEXT_COLOR},
)
for autotext in autotexts1:
  autotext.set_color("#121212")
  autotext.set_fontweight("bold")
ax1.set_title("Altitude Range", fontsize=12, pad=10, color=TEXT_COLOR)

# Right Pie Chart: Eccentricity (percentages only)
wedges2, texts2, autotexts2 = ax2.pie(
    ecc_counts,
    labels=ecc_labels,
    autopct="%1.1f%%",
    startangle=140,
    colors=["#10b981", "#f97316", "#ef4444"],
    wedgeprops={"edgecolor": BG_COLOR, "linewidth": 2},
    textprops={"fontsize": 10, "color": TEXT_COLOR},
)
for autotext in autotexts2:
  autotext.set_color("#121212")
  autotext.set_fontweight("bold")
ax2.set_title("Eccentricity Range", fontsize=12, pad=10, color=TEXT_COLOR)

plt.tight_layout(rect=[0, 0, 1, 0.94])
# Note: When saving, pass facecolor=fig.get_facecolor() so the dark background isn't cropped to white
# plt.savefig("orbital_debris_dark.png", dpi=300, facecolor=fig.get_facecolor())
plt.show()
