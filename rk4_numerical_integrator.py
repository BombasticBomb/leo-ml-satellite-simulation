from datetime import datetime, timedelta, timezone
import logging
import math
import numpy as np
import pymap3d as pm
import pymsis
import satkit as sk

# Silence pymap3d and root logging warnings
logging.getLogger("pymap3d").setLevel(logging.ERROR)
logging.basicConfig(level=logging.ERROR)

# Constants
radius_earth_equatorial = 6378.1366
j2_constant = 1.08262668 * pow(10, -3)
earth_grav_param = 398600.435507
omega_earth = np.array(
    [0.0, 0.0, 7.2921159e-5]
)  # Earth angular velocity (rad/s)
secs_sidereal_day = 86164.0905


def catalog_row_to_eci(
    eccentricity,
    inclination,
    raan,
    mean_anomaly,
    mean_motion,
    bstar,
    epoch,
    argp=0.0,
):
  omm = {
      "EPOCH": epoch,
      "MEAN_MOTION": float(mean_motion),
      "ECCENTRICITY": float(eccentricity),
      "INCLINATION": float(inclination),
      "RA_OF_ASC_NODE": float(raan),
      "ARG_OF_PERICENTER": float(argp),
      "MEAN_ANOMALY": float(mean_anomaly),
      "BSTAR": float(bstar),
  }

  t_epoch = sk.time(epoch)

  # Get state in TEME frame at epoch, then rotate to inertial GCRF (ECI)
  pos_teme, vel_teme = sk.sgp4(omm, t_epoch)
  q_teme2gcrf = sk.frametransform.rotation(sk.frame.TEME, sk.frame.GCRF, t_epoch)

  return (q_teme2gcrf * pos_teme) / 1000.0, (q_teme2gcrf * vel_teme) / 1000.0 #Return in km


# Testing SGP4
date = datetime(2026, 8, 29, 8, 5, 41, 296128)
r_sat, v_sat = catalog_row_to_eci(
    eccentricity=0.2,
    inclination=53,
    raan=296.44,
    mean_anomaly=272.12,
    mean_motion=10,
    bstar=0.000112,
    epoch=date.isoformat(),
    argp=88.03,
)


def twoBody(position):
  accel = (-earth_grav_param / math.pow((np.linalg.norm(position)), 3)) * position
  return accel


def j2(position, date):
  t = date.replace(tzinfo=timezone.utc).timestamp()
  position_itrf = j2000_to_itrf_pos(position, t)  # Convert to ITRF
  x = position_itrf[0]
  y = position_itrf[1]
  z = position_itrf[2]
  r = np.linalg.norm(position_itrf)
  constant = (
      -3 * j2_constant * earth_grav_param * pow(radius_earth_equatorial, 2)
  ) / (pow(r, 5) * 2)
  j2x = constant * x * (1 - 5 * (pow(z, 2) / pow(r, 2)))
  j2y = constant * y * (1 - 5 * (pow(z, 2) / pow(r, 2)))
  j2z = constant * z * (3 - 5 * (pow(z, 2) / pow(r, 2)))
  accel = np.array([j2x, j2y, j2z])
  return itrf_to_j2000_pos(accel, t)


def _gcrf_to_itrf_mat(t):
    jd = t / 86400.0 + 2440587.5
    T = (jd - 2451545.0) / 36525.0
    arcsec2rad = np.pi / (180.0 * 3600.0)

    # 1. IAU-76 Precession (J2000/GCRF -> Mean-of-Date)
    zeta = (2306.2181 * T + 0.30188 * T**2 + 0.017998 * T**3) * arcsec2rad
    z    = (2306.2181 * T + 1.09468 * T**2 + 0.018203 * T**3) * arcsec2rad
    th_p = (2004.3109 * T - 0.42665 * T**2 - 0.041833 * T**3) * arcsec2rad

    cz, sz = np.cos(-zeta), np.sin(-zeta)
    ct, st = np.cos(th_p),  np.sin(th_p)
    cZ, sZ = np.cos(-z),    np.sin(-z)

    P = np.array([
        [cZ * ct * cz - sZ * sz, -cZ * ct * sz - sZ * cz, -cZ * st],
        [sZ * ct * cz + cZ * sz, -sZ * ct * sz + cZ * cz, -sZ * st],
        [st * cz,                -st * sz,                 ct     ],
    ])

    # 2. Analytical Nutation (Mean-of-Date -> True-of-Date)
    # Fundamental arguments (degrees -> radians)
    omega = np.deg2rad((125.04452 - 1934.136261 * T) % 360.0)  # Moon ascending node
    L_sun = np.deg2rad((280.4665 + 36000.7698 * T) % 360.0)    # Mean longitude of Sun
    L_mon = np.deg2rad((218.3165 + 481267.8813 * T) % 360.0)   # Mean longitude of Moon

    # Nutation in longitude (dpsi) and obliquity (deps) in radians (~0.5 arcsec accuracy)
    dpsi = (
        -17.20 * np.sin(omega)
        - 1.32 * np.sin(2.0 * L_sun)
        - 0.23 * np.sin(2.0 * L_mon)
        + 0.21 * np.sin(2.0 * omega)
    ) * arcsec2rad

    deps = (
        9.20 * np.cos(omega)
        + 0.57 * np.cos(2.0 * L_sun)
        + 0.10 * np.cos(2.0 * L_mon)
        - 0.09 * np.cos(2.0 * omega)
    ) * arcsec2rad

    # Mean and true obliquity of the ecliptic
    eps0 = (84381.448 - 46.8150 * T - 0.00059 * T**2 + 0.001813 * T**3) * arcsec2rad
    eps = eps0 + deps

    # Nutation matrix N = Rx(-eps) @ Rz(-dpsi) @ Rx(eps0)
    ce0, se0 = np.cos(eps0), np.sin(eps0)
    ce,  se  = np.cos(-eps), np.sin(-eps)
    cp,  sp  = np.cos(-dpsi), np.sin(-dpsi)

    Rx_e0 = np.array([[1.0, 0.0, 0.0], [0.0, ce0, se0], [0.0, -se0, ce0]])
    Rz_dp = np.array([[cp, sp, 0.0], [-sp, cp, 0.0], [0.0, 0.0, 1.0]])
    Rx_e  = np.array([[1.0, 0.0, 0.0], [0.0, ce, se], [0.0, -se, ce]])
    N = Rx_e @ Rz_dp @ Rx_e0

    # 3. Greenwich Apparent Sidereal Time (GAST = GMST + Equation of Equinoxes)
    d = jd - 2451545.0
    gmst = np.deg2rad((280.46061837 + 360.98564736629 * d + 0.000387933 * T**2) % 360.0)
    gast = gmst + dpsi * np.cos(eps)
    cg, sg = np.cos(gast), np.sin(gast)

    Rz_gast = np.array([
        [ cg, sg, 0.0],
        [-sg, cg, 0.0],
        [0.0, 0.0, 1.0],
    ])

    return Rz_gast @ N @ P


def j2000_to_itrf_pos(r_sat_j2000, t):
    R = _gcrf_to_itrf_mat(t)
    return r_sat_j2000 @ R.T


def itrf_to_j2000_pos(r_sat_itrf, t):
    R = _gcrf_to_itrf_mat(t)
    return r_sat_itrf @ R


# This one is for efficiency
saved_density = 0


def atmospheric_drag(r_sat, v_sat, dragCoeff, A, m, calculate):
  global saved_density

  # Calculate atmospheric density
  if calculate == True:
    alt_km = np.linalg.norm(r_sat) - radius_earth_equatorial

    match alt_km:
      case h if h > 1000.0:
        density = 0.0
      case h if h <= 0.0:
        density = 1.225
      case h if h < 100.0:
        density = 1.225 * math.exp(-(h - 0.0) / 7.249)
      case h if h < 150.0:
        density = 5.297e-7 * math.exp(-(h - 100.0) / 5.877)
      case h if h < 200.0:
        density = 2.070e-9 * math.exp(-(h - 150.0) / 22.523)
      case h if h < 300.0:
        density = 2.789e-10 * math.exp(-(h - 200.0) / 37.105)
      case h if h < 400.0:
        density = 2.418e-11 * math.exp(-(h - 300.0) / 53.628)
      case h if h < 500.0:
        density = 3.725e-12 * math.exp(-(h - 400.0) / 58.515)
      case h if h < 600.0:
        density = 6.967e-13 * math.exp(-(h - 500.0) / 63.822)
      case h if h < 700.0:
        density = 1.454e-13 * math.exp(-(h - 600.0) / 71.835)
      case h if h < 800.0:
        density = 3.614e-14 * math.exp(-(h - 700.0) / 88.667)
      case h if h < 900.0:
        density = 1.170e-14 * math.exp(-(h - 800.0) / 124.640)
      case _:
        density = 5.245e-15 * math.exp(-(alt_km - 900.0) / 181.050)

    saved_density = density
  else:
    density = saved_density

  # Calculate relative velocity for drag equation
  v_rel_atm = v_sat - np.cross(omega_earth, r_sat)
  drag = (
      -0.5
      * density
      * dragCoeff
      * (A / m)
      * (np.linalg.norm(v_rel_atm) * 1000)
      * (v_rel_atm * 1000)
  )
  return drag / 1000.0



# Add SRP after done
def compute_total_acceleration(r_sat, v_sat, date, calculate):
  a_2b = twoBody(r_sat)
  a_j2 = j2(r_sat, date)
  a_drag = atmospheric_drag(
      r_sat, v_sat, 2.2, 0.055, 12, calculate
  )  # Tune later
  return a_2b + a_j2 + a_drag


def rk4(r_sat, v_sat, date, dt):
  # The k is the 4 slope is estimates (ex slope of position is velocity)

  # K1
  k1_r = v_sat
  k1_v = compute_total_acceleration(r_sat, v_sat, date, True)

  # K2
  r2_sat = r_sat + (0.5 * dt * k1_r)
  v2_sat = v_sat + (0.5 * dt * k1_v)
  k2_r = v2_sat
  k2_v = compute_total_acceleration(
      r2_sat, v2_sat, date + timedelta(seconds=0.5 * dt), False
  )

  # K3
  r3_sat = r_sat + (0.5 * dt * k2_r)
  v3_sat = v_sat + (0.5 * dt * k2_v)
  k3_r = v3_sat
  k3_v = compute_total_acceleration(
      r3_sat, v3_sat, date + timedelta(seconds=0.5 * dt), False
  )

  # K4
  r4_sat = r_sat + (dt * k3_r)
  v4_sat = v_sat + (dt * k3_v)
  k4_r = v4_sat
  k4_v = compute_total_acceleration(
      r4_sat, v4_sat, date + timedelta(seconds=dt), False
  )

  # Combine and output
  output_r = r_sat + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
  output_v = v_sat + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

  return output_r, output_v


dt = 1.0
steps = 10000
print(f"Starting Position (km): {r_sat}")
for step in range(steps):
  r_sat, v_sat = rk4(r_sat, v_sat, date, dt)
  date += timedelta(seconds=dt)
  if step % 10 == 0:
    print(
        f"Step {step}: Pos = {r_sat} km | Alt ="
        f" {np.linalg.norm(r_sat) - radius_earth_equatorial:.2f} km"
    )
