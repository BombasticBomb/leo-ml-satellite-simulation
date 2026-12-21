import numpy as np
import pandas as pd

df = pd.read_csv("dataset.csv")

# Earth's gravitational parameter (km^3/s^2)
mu = 398600.4418

# Earth mean radius (km)
R_earth = 6378.137

# Extract orbital parameters
eccen = df["eccentricity"].to_numpy()
mean_motion = df["mean_motion"].to_numpy()  # revolutions per day

# Convert mean motion from rev/day to rad/s
n = mean_motion * 2 * np.pi / 86400

# Calculate semi-major axis (km)
a = (mu / n**2)**(1/3)

# Calculate perigee altitude (km)
perigee = a * (1 - eccen) - R_earth

# Calculate apogee altitude (km), furthest point from Earth
apogee = a * (1 + eccen) - R_earth

# Count objects with perigee > 2000 km
count = np.sum(perigee > 2000)

print("Number of objects with perigee > 2000 km:", count)
print("Total number of objects:", len(perigee))

# Optional: percentage
percentage = (count / len(perigee)) * 100
print(f"Percentage: {percentage:.2f}%")