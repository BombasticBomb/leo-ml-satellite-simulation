
from datetime import datetime, timedelta, timezone
import logging
import math
import numpy as np
import pymap3d as pm
import satkit as sk
from vis import OrbitVisualizer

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
date = datetime(2025, 12, 31, 16, 35, 0, 0)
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


# Atmosphere model lookup table
def lerp(a, b, t):
    return a + (b - a) * t


t_start = np.datetime64("2025-12-31T16:35:00")

with np.load("lookup_72h.npz") as archive:
    ln_rho_grid = archive["ln_rho_grid"]
    time_secs = archive["time_secs"]
    lons = archive["lons"]
    lats = archive["lats"]
    alts = archive["alts"]


def interpolate_density(t_query, lon, lat, alt):
    if isinstance(t_query, np.datetime64):
        t_sec = float((t_query - t_start) / np.timedelta64(1, "s"))
    else:
        t_sec = float(t_query)

    lon = ((lon + 180.0) % 360.0) - 180.0

    # Lower (0) and upper (1) grid indices
    it0 = int(np.clip(np.searchsorted(time_secs, t_sec, side="right") - 1, 0, len(time_secs) - 2))
    ilon0 = int(np.clip(np.searchsorted(lons, lon, side="right") - 1, 0, len(lons) - 2))
    ilat0 = int(np.clip(np.searchsorted(lats, lat, side="right") - 1, 0, len(lats) - 2))
    ialt0 = int(np.clip(np.searchsorted(alts, alt, side="right") - 1, 0, len(alts) - 2))

    it1, ilon1, ilat1, ialt1 = it0 + 1, ilon0 + 1, ilat0 + 1, ialt0 + 1

    # Normalized weights [0, 1]
    wt = np.clip((t_sec - time_secs[it0]) / (time_secs[it1] - time_secs[it0]), 0.0, 1.0)
    wlon = np.clip((lon - lons[ilon0]) / (lons[ilon1] - lons[ilon0]), 0.0, 1.0)
    wlat = np.clip((lat - lats[ilat0]) / (lats[ilat1] - lats[ilat0]), 0.0, 1.0)
    walt = np.clip((alt - alts[ialt0]) / (alts[ialt1] - alts[ialt0]), 0.0, 1.0)

    # Round 1: Collapse Altitude
    c000 = lerp(ln_rho_grid[it0, ilon0, ilat0, ialt0], ln_rho_grid[it0, ilon0, ilat0, ialt1], walt)
    c001 = lerp(ln_rho_grid[it0, ilon0, ilat1, ialt0], ln_rho_grid[it0, ilon0, ilat1, ialt1], walt)
    c010 = lerp(ln_rho_grid[it0, ilon1, ilat0, ialt0], ln_rho_grid[it0, ilon1, ilat0, ialt1], walt)
    c011 = lerp(ln_rho_grid[it0, ilon1, ilat1, ialt0], ln_rho_grid[it0, ilon1, ilat1, ialt1], walt)
    c100 = lerp(ln_rho_grid[it1, ilon0, ilat0, ialt0], ln_rho_grid[it1, ilon0, ilat0, ialt1], walt)
    c101 = lerp(ln_rho_grid[it1, ilon0, ilat1, ialt0], ln_rho_grid[it1, ilon0, ilat1, ialt1], walt)
    c110 = lerp(ln_rho_grid[it1, ilon1, ilat0, ialt0], ln_rho_grid[it1, ilon1, ilat0, ialt1], walt)
    c111 = lerp(ln_rho_grid[it1, ilon1, ilat1, ialt0], ln_rho_grid[it1, ilon1, ilat1, ialt1], walt)

    # Round 2: Collapse Latitude
    d00 = lerp(c000, c001, wlat)
    d01 = lerp(c010, c011, wlat)
    d10 = lerp(c100, c101, wlat)
    d11 = lerp(c110, c111, wlat)

    # Round 3: Collapse Longitude
    e0 = lerp(d00, d01, wlon)
    e1 = lerp(d10, d11, wlon)

    # Round 4: Collapse Time
    return float(np.exp(lerp(e0, e1, wt)))


# This one is for efficiency
saved_density = 0.0


def atmospheric_drag(r_sat, v_sat, dragCoeff, A, m, date, calculate):
    global saved_density

    # Calculate atmospheric density only once per RK4 step
    if calculate:
        t = date.replace(tzinfo=timezone.utc).timestamp()

        # Convert satellite position from GCRF/J2000 to ITRF
        position_itrf = j2000_to_itrf_pos(r_sat, t)

        # Convert ITRF position to geodetic coordinates
        lat, lon, alt_m = pm.ecef2geodetic(
            position_itrf[0] * 1000.0,
            position_itrf[1] * 1000.0,
            position_itrf[2] * 1000.0,
        )

        alt_km = alt_m / 1000.0

        # Convert date to seconds relative to atmosphere lookup start
        t_query = np.datetime64(date.replace(tzinfo=None), "ns")

        # Interpolate atmospheric density (kg/m^3)
        density = interpolate_density(t_query, lon, lat, alt_km)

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
      r_sat, v_sat, 2.2, 0.055, 12, date, calculate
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


from datetime import datetime, timedelta, timezone
import logging
import math
import numpy as np
import pymap3d as pm
import satkit as sk
from vis import OrbitVisualizer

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
date = datetime(2025, 12, 31, 16, 35, 0, 0)
r_sat, v_sat = catalog_row_to_eci(
    eccentricity=0.4,
    inclination=53,
    raan=296.44,
    mean_anomaly=272.12,
    mean_motion=2,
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


# Atmosphere model lookup table
def lerp(a, b, t):
    return a + (b - a) * t


t_start = np.datetime64("2025-12-31T16:35:00")

with np.load("lookup_72h.npz") as archive:
    ln_rho_grid = archive["ln_rho_grid"]
    time_secs = archive["time_secs"]
    lons = archive["lons"]
    lats = archive["lats"]
    alts = archive["alts"]


def interpolate_density(t_query, lon, lat, alt):
    if isinstance(t_query, np.datetime64):
        t_sec = float((t_query - t_start) / np.timedelta64(1, "s"))
    else:
        t_sec = float(t_query)

    lon = ((lon + 180.0) % 360.0) - 180.0

    # Lower (0) and upper (1) grid indices
    it0 = int(np.clip(np.searchsorted(time_secs, t_sec, side="right") - 1, 0, len(time_secs) - 2))
    ilon0 = int(np.clip(np.searchsorted(lons, lon, side="right") - 1, 0, len(lons) - 2))
    ilat0 = int(np.clip(np.searchsorted(lats, lat, side="right") - 1, 0, len(lats) - 2))
    ialt0 = int(np.clip(np.searchsorted(alts, alt, side="right") - 1, 0, len(alts) - 2))

    it1, ilon1, ilat1, ialt1 = it0 + 1, ilon0 + 1, ilat0 + 1, ialt0 + 1

    # Normalized weights [0, 1]
    wt = np.clip((t_sec - time_secs[it0]) / (time_secs[it1] - time_secs[it0]), 0.0, 1.0)
    wlon = np.clip((lon - lons[ilon0]) / (lons[ilon1] - lons[ilon0]), 0.0, 1.0)
    wlat = np.clip((lat - lats[ilat0]) / (lats[ilat1] - lats[ilat0]), 0.0, 1.0)
    walt = np.clip((alt - alts[ialt0]) / (alts[ialt1] - alts[ialt0]), 0.0, 1.0)

    # Round 1: Collapse Altitude
    c000 = lerp(ln_rho_grid[it0, ilon0, ilat0, ialt0], ln_rho_grid[it0, ilon0, ilat0, ialt1], walt)
    c001 = lerp(ln_rho_grid[it0, ilon0, ilat1, ialt0], ln_rho_grid[it0, ilon0, ilat1, ialt1], walt)
    c010 = lerp(ln_rho_grid[it0, ilon1, ilat0, ialt0], ln_rho_grid[it0, ilon1, ilat0, ialt1], walt)
    c011 = lerp(ln_rho_grid[it0, ilon1, ilat1, ialt0], ln_rho_grid[it0, ilon1, ilat1, ialt1], walt)
    c100 = lerp(ln_rho_grid[it1, ilon0, ilat0, ialt0], ln_rho_grid[it1, ilon0, ilat0, ialt1], walt)
    c101 = lerp(ln_rho_grid[it1, ilon0, ilat1, ialt0], ln_rho_grid[it1, ilon0, ilat1, ialt1], walt)
    c110 = lerp(ln_rho_grid[it1, ilon1, ilat0, ialt0], ln_rho_grid[it1, ilon1, ilat0, ialt1], walt)
    c111 = lerp(ln_rho_grid[it1, ilon1, ilat1, ialt0], ln_rho_grid[it1, ilon1, ilat1, ialt1], walt)

    # Round 2: Collapse Latitude
    d00 = lerp(c000, c001, wlat)
    d01 = lerp(c010, c011, wlat)
    d10 = lerp(c100, c101, wlat)
    d11 = lerp(c110, c111, wlat)

    # Round 3: Collapse Longitude
    e0 = lerp(d00, d01, wlon)
    e1 = lerp(d10, d11, wlon)

    # Round 4: Collapse Time
    return float(np.exp(lerp(e0, e1, wt)))


# This one is for efficiency
saved_density = 0.0


def atmospheric_drag(r_sat, v_sat, dragCoeff, A, m, date, calculate):
    global saved_density

    # Calculate atmospheric density only once per RK4 step
    if calculate:
        t = date.replace(tzinfo=timezone.utc).timestamp()

        # Convert satellite position from GCRF/J2000 to ITRF
        position_itrf = j2000_to_itrf_pos(r_sat, t)

        # Convert ITRF position to geodetic coordinates
        lat, lon, alt_m = pm.ecef2geodetic(
            position_itrf[0] * 1000.0,
            position_itrf[1] * 1000.0,
            position_itrf[2] * 1000.0,
        )

        alt_km = alt_m / 1000.0

        # Convert date to seconds relative to atmosphere lookup start
        t_query = np.datetime64(date.replace(tzinfo=None), "ns")

        # Interpolate atmospheric density (kg/m^3)
        density = interpolate_density(t_query, lon, lat, alt_km)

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
      r_sat, v_sat, 2.2, 0.055, 12, date, calculate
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


visualizer = OrbitVisualizer(
    states=[
        np.concatenate((r_sat, v_sat))
    ],
    earth_texture_path="earth_texture.jpeg",
    spin_duration=86164.0905,
    satellite_spin=True,
    earth_spin=True,
)

# Open window without blocking the simulation.
visualizer.plotter.show(
    interactive=True,
    auto_close=False,
    interactive_update=True,
)

dt = 1.0
steps = 24 * 60 * 60

print(f"Starting Position (km): {r_sat}")

for step in range(steps):

    r_sat, v_sat = rk4(r_sat, v_sat, date, dt)
    date += timedelta(seconds=dt)

    if step % 100 == 0:
        visualizer.update(
            states=[
                np.concatenate((r_sat, v_sat))
            ],
            elapsed_time=(step + 1) * dt,
            render=False,
            freeze=False,
        )

        visualizer.process_events()

        print(
            f"Step {step}: Pos = {r_sat} km | Alt = "
            f"{np.linalg.norm(r_sat) - radius_earth_equatorial:.2f} km"
        )