import numpy as np

#Constants
radius_earth_equatorial = 6378.1366
j2_constant = 1.08262668 * pow(10, -3)
earth_grav_param = 398600.435507
omega_earth = np.array(
    [0.0, 0.0, 7.2921159e-5] 
)  # Earth angular velocity (rad/s)

#Initialize random number generator
rng = np.random.default_rng(35) #:)
sats = 15000

#Part 1
altitude = rng.uniform(500.0, 600.0, size=sats)
eccen = rng.uniform(0.001, 0.007, size=sats)
mean_an = rng.uniform(0.0, 360.0, size=sats)
aper = rng.uniform(0.0, 360.0, size=sats)
incln = rng.uniform(43.0, 63.0, size=sats)
raan = rng.uniform(20.0, 50.0, size=sats)
bstar = rng.normal(0.0, 1e-5, size=sats)
mean_motion = np.sqrt(earth_grav_param / (6371.1 + altitude)**3) * (86400.0 / (2.0 * np.pi))


#Part 2
altitude = rng.uniform(500.0, 600.0, size=sats)
eccen = rng.uniform(0.001, 0.007, size=sats)
mean_an = rng.uniform(0.0, 360.0, size=sats)
aper = rng.uniform(0.0, 360.0, size=sats)
incln = rng.uniform(87.5, 107.5, size=sats)
raan = rng.uniform(60.0, 90.0, size=sats)
bstar = rng.normal(0.0, 1e-5, size=sats)
mean_motion = np.sqrt(earth_grav_param / (6371.1 + altitude)**3) * (86400.0 / (2.0 * np.pi))

