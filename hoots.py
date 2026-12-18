import math
import pandas as pd

earth_grav_param = 398600.435507
altitude_band = 10  # km

def hoots_part_1(meanMotion_A, eccentricity_A,
                 meanMotion_B, eccentricity_B):

    # Convert rev/day to rad/s
    n_A = meanMotion_A * 2 * math.pi / 86400
    n_B = meanMotion_B * 2 * math.pi / 86400

    # Calculate semi-major axis
    sma_A = (earth_grav_param / n_A**2)**(1/3)
    sma_B = (earth_grav_param / n_B**2)**(1/3)

    # Calculate perigee and apogee
    perigee_A = sma_A * (1 - eccentricity_A)
    perigee_B = sma_B * (1 - eccentricity_B)

    apogee_A = sma_A * (1 + eccentricity_A)
    apogee_B = sma_B * (1 + eccentricity_B)

    # Check radial orbital separation
    if ((perigee_A - apogee_B) > altitude_band or
        (perigee_B - apogee_A) > altitude_band):
        return True

    return False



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
