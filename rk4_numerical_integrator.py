from datetime import datetime, timedelta, timezone
import logging
import math
import numpy as np
import pymap3d as pm
from vis import OrbitVisualizer

# Silence pymap3d and root logging warnings
logging.getLogger("pymap3d").setLevel(logging.ERROR)
logging.basicConfig(level=logging.ERROR)


# ============================================================
# CONSTANTS
# ============================================================

radius_earth_equatorial = 6378.1366
j2_constant = 1.08262668e-3
earth_grav_param = 398600.435507

omega_earth = np.array([
    0.0,
    0.0,
    7.2921159e-5
])

secs_sidereal_day = 86164.0905


# ============================================================
# KEPLERIAN INITIALIZATION
# ============================================================

def keplerian_to_eci(
    semi_major_axis,
    eccentricity,
    inclination,
    raan,
    argp,
    true_anomaly,
):
    """
    Convert classical Keplerian orbital elements into
    ECI position and velocity vectors.

    Units:
        semi_major_axis: km
        eccentricity: dimensionless
        inclination: degrees
        raan: degrees
        argp: degrees
        true_anomaly: degrees

    Returns:
        r_eci: km
        v_eci: km/s
    """

    if semi_major_axis <= 0:
        raise ValueError("Semi-major axis must be positive.")

    if not 0 <= eccentricity < 1:
        raise ValueError("Eccentricity must be between 0 and 1.")

    # Convert angles to radians
    i = np.radians(inclination)
    Omega = np.radians(raan)
    omega = np.radians(argp)
    nu = np.radians(true_anomaly)

    # Specific angular momentum
    h = np.sqrt(
        earth_grav_param
        * semi_major_axis
        * (1 - eccentricity**2)
    )

    # Orbital radius
    radius = (
        semi_major_axis * (1 - eccentricity**2)
        / (1 + eccentricity * np.cos(nu))
    )

    # Position in perifocal frame (PQW)
    r_pqw = radius * np.array([
        np.cos(nu),
        np.sin(nu),
        0.0
    ])

    # Velocity in perifocal frame (PQW)
    v_pqw = (earth_grav_param / h) * np.array([
        -np.sin(nu),
        eccentricity + np.cos(nu),
        0.0
    ])

    # Rotation matrices
    R3_Omega = np.array([
        [np.cos(Omega), -np.sin(Omega), 0],
        [np.sin(Omega),  np.cos(Omega), 0],
        [0, 0, 1]
    ])

    R1_i = np.array([
        [1, 0, 0],
        [0, np.cos(i), -np.sin(i)],
        [0, np.sin(i),  np.cos(i)]
    ])

    R3_omega = np.array([
        [np.cos(omega), -np.sin(omega), 0],
        [np.sin(omega),  np.cos(omega), 0],
        [0, 0, 1]
    ])

    # PQW -> ECI
    Q = R3_Omega @ R1_i @ R3_omega

    r_eci = Q @ r_pqw
    v_eci = Q @ v_pqw

    return r_eci, v_eci


# ============================================================
# INITIAL ORBIT
# ============================================================

date = datetime(2025, 12, 31, 16, 35, 0, tzinfo=timezone.utc)

r_sat, v_sat = keplerian_to_eci(
    semi_major_axis=12000.0,
    eccentricity=0.2,
    inclination=53.0,
    raan=296.44,
    argp=88.03,
    true_anomaly=272.12,
)


# ============================================================
# TWO BODY GRAVITY
# ============================================================

def twoBody(position):

    accel = (
        -earth_grav_param
        / math.pow(np.linalg.norm(position), 3)
    ) * position

    return accel


# ============================================================
# COORDINATE TRANSFORMATIONS
# ============================================================

def _gcrf_to_itrf_mat(t):

    jd = t / 86400.0 + 2440587.5
    T = (jd - 2451545.0) / 36525.0

    arcsec2rad = np.pi / (180.0 * 3600.0)

    # IAU-76 Precession
    zeta = (
        2306.2181 * T
        + 0.30188 * T**2
        + 0.017998 * T**3
    ) * arcsec2rad

    z = (
        2306.2181 * T
        + 1.09468 * T**2
        + 0.018203 * T**3
    ) * arcsec2rad

    th_p = (
        2004.3109 * T
        - 0.42665 * T**2
        - 0.041833 * T**3
    ) * arcsec2rad

    cz, sz = np.cos(-zeta), np.sin(-zeta)
    ct, st = np.cos(th_p), np.sin(th_p)
    cZ, sZ = np.cos(-z), np.sin(-z)

    P = np.array([
        [
            cZ * ct * cz - sZ * sz,
            -cZ * ct * sz - sZ * cz,
            -cZ * st
        ],
        [
            sZ * ct * cz + cZ * sz,
            -sZ * ct * sz + cZ * cz,
            -sZ * st
        ],
        [
            st * cz,
            -st * sz,
            ct
        ]
    ])

    # Analytical Nutation
    omega = np.deg2rad(
        (125.04452 - 1934.136261 * T) % 360.0
    )

    L_sun = np.deg2rad(
        (280.4665 + 36000.7698 * T) % 360.0
    )

    L_mon = np.deg2rad(
        (218.3165 + 481267.8813 * T) % 360.0
    )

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

    eps0 = (
        84381.448
        - 46.8150 * T
        - 0.00059 * T**2
        + 0.001813 * T**3
    ) * arcsec2rad

    eps = eps0 + deps

    ce0, se0 = np.cos(eps0), np.sin(eps0)
    ce, se = np.cos(-eps), np.sin(-eps)
    cp, sp = np.cos(-dpsi), np.sin(-dpsi)

    Rx_e0 = np.array([
        [1.0, 0.0, 0.0],
        [0.0, ce0, se0],
        [0.0, -se0, ce0]
    ])

    Rz_dp = np.array([
        [cp, sp, 0.0],
        [-sp, cp, 0.0],
        [0.0, 0.0, 1.0]
    ])

    Rx_e = np.array([
        [1.0, 0.0, 0.0],
        [0.0, ce, se],
        [0.0, -se, ce]
    ])

    N = Rx_e @ Rz_dp @ Rx_e0

    # Greenwich Apparent Sidereal Time
    d = jd - 2451545.0

    gmst = np.deg2rad(
        (
            280.46061837
            + 360.98564736629 * d
            + 0.000387933 * T**2
        ) % 360.0
    )

    gast = gmst + dpsi * np.cos(eps)

    cg, sg = np.cos(gast), np.sin(gast)

    Rz_gast = np.array([
        [cg, sg, 0.0],
        [-sg, cg, 0.0],
        [0.0, 0.0, 1.0]
    ])

    return Rz_gast @ N @ P


def j2000_to_itrf_pos(r_sat_j2000, t):

    R = _gcrf_to_itrf_mat(t)

    return r_sat_j2000 @ R.T


def itrf_to_j2000_pos(r_sat_itrf, t):

    R = _gcrf_to_itrf_mat(t)

    return r_sat_itrf @ R


# ============================================================
# J2 PERTURBATION
# ============================================================

def j2(position, date):

    t = date.timestamp()

    position_itrf = j2000_to_itrf_pos(position, t)

    x = position_itrf[0]
    y = position_itrf[1]
    z = position_itrf[2]

    r = np.linalg.norm(position_itrf)

    constant = (
        -3
        * j2_constant
        * earth_grav_param
        * radius_earth_equatorial**2
    ) / (2 * r**5)

    j2x = constant * x * (
        1 - 5 * (z**2 / r**2)
    )

    j2y = constant * y * (
        1 - 5 * (z**2 / r**2)
    )

    j2z = constant * z * (
        3 - 5 * (z**2 / r**2)
    )

    accel = np.array([j2x, j2y, j2z])

    return itrf_to_j2000_pos(accel, t)


# ============================================================
# ATMOSPHERE MODEL LOOKUP TABLE
# ============================================================

def lerp(a, b, t):

    return a + (b - a) * t


t_start = np.datetime64("2025-12-31T16:35:00")

with np.load("lookup_24h_2000km.npz") as archive:

    ln_rho_grid = archive["ln_rho_grid"]
    time_secs = archive["time_secs"]
    lons = archive["lons"]
    lats = archive["lats"]
    alts = archive["alts"]


def interpolate_density(t_query, lon, lat, alt):

    if isinstance(t_query, np.datetime64):

        t_sec = float(
            (t_query - t_start) / np.timedelta64(1, "s")
        )

    else:

        t_sec = float(t_query)

    lon = ((lon + 180.0) % 360.0) - 180.0

    it0 = int(np.clip(
        np.searchsorted(time_secs, t_sec, side="right") - 1,
        0,
        len(time_secs) - 2
    ))

    ilon0 = int(np.clip(
        np.searchsorted(lons, lon, side="right") - 1,
        0,
        len(lons) - 2
    ))

    ilat0 = int(np.clip(
        np.searchsorted(lats, lat, side="right") - 1,
        0,
        len(lats) - 2
    ))

    ialt0 = int(np.clip(
        np.searchsorted(alts, alt, side="right") - 1,
        0,
        len(alts) - 2
    ))

    it1 = it0 + 1
    ilon1 = ilon0 + 1
    ilat1 = ilat0 + 1
    ialt1 = ialt0 + 1

    wt = np.clip(
        (t_sec - time_secs[it0])
        / (time_secs[it1] - time_secs[it0]),
        0.0, 1.0
    )

    wlon = np.clip(
        (lon - lons[ilon0])
        / (lons[ilon1] - lons[ilon0]),
        0.0, 1.0
    )

    wlat = np.clip(
        (lat - lats[ilat0])
        / (lats[ilat1] - lats[ilat0]),
        0.0, 1.0
    )

    walt = np.clip(
        (alt - alts[ialt0])
        / (alts[ialt1] - alts[ialt0]),
        0.0, 1.0
    )

    # Collapse altitude
    c000 = lerp(
        ln_rho_grid[it0, ilon0, ilat0, ialt0],
        ln_rho_grid[it0, ilon0, ilat0, ialt1],
        walt
    )

    c001 = lerp(
        ln_rho_grid[it0, ilon0, ilat1, ialt0],
        ln_rho_grid[it0, ilon0, ilat1, ialt1],
        walt
    )

    c010 = lerp(
        ln_rho_grid[it0, ilon1, ilat0, ialt0],
        ln_rho_grid[it0, ilon1, ilat0, ialt1],
        walt
    )

    c011 = lerp(
        ln_rho_grid[it0, ilon1, ilat1, ialt0],
        ln_rho_grid[it0, ilon1, ilat1, ialt1],
        walt
    )

    c100 = lerp(
        ln_rho_grid[it1, ilon0, ilat0, ialt0],
        ln_rho_grid[it1, ilon0, ilat0, ialt1],
        walt
    )

    c101 = lerp(
        ln_rho_grid[it1, ilon0, ilat1, ialt0],
        ln_rho_grid[it1, ilon0, ilat1, ialt1],
        walt
    )

    c110 = lerp(
        ln_rho_grid[it1, ilon1, ilat0, ialt0],
        ln_rho_grid[it1, ilon1, ilat0, ialt1],
        walt
    )

    c111 = lerp(
        ln_rho_grid[it1, ilon1, ilat1, ialt0],
        ln_rho_grid[it1, ilon1, ilat1, ialt1],
        walt
    )

    # Collapse latitude
    d00 = lerp(c000, c001, wlat)
    d01 = lerp(c010, c011, wlat)
    d10 = lerp(c100, c101, wlat)
    d11 = lerp(c110, c111, wlat)

    # Collapse longitude
    e0 = lerp(d00, d01, wlon)
    e1 = lerp(d10, d11, wlon)

    # Collapse time
    return float(np.exp(lerp(e0, e1, wt)))


# ============================================================
# ATMOSPHERIC DRAG
# ============================================================

saved_density = 0.0


def atmospheric_drag(
    r_sat,
    v_sat,
    dragCoeff,
    A,
    m,
    date,
    calculate
):

    global saved_density

    if calculate:

        t = date.timestamp()

        position_itrf = j2000_to_itrf_pos(r_sat, t)

        lat, lon, alt_m = pm.ecef2geodetic(
            position_itrf[0] * 1000.0,
            position_itrf[1] * 1000.0,
            position_itrf[2] * 1000.0,
        )

        alt_km = alt_m / 1000.0

        t_query = np.datetime64(
            date.replace(tzinfo=None),
            "ns"
        )

        density = interpolate_density(
            t_query,
            lon,
            lat,
            alt_km
        )

        saved_density = density

    else:

        density = saved_density

    v_rel_atm = v_sat - np.cross(
        omega_earth,
        r_sat
    )

    drag = (
        -0.5
        * density
        * dragCoeff
        * (A / m)
        * (np.linalg.norm(v_rel_atm) * 1000)
        * (v_rel_atm * 1000)
    )

    return drag / 1000.0


# ============================================================
# TOTAL ACCELERATION
# ============================================================

def compute_total_acceleration(
    r_sat,
    v_sat,
    date,
    calculate
):

    a_2b = twoBody(r_sat)

    a_j2 = j2(r_sat, date)

    a_drag = atmospheric_drag(
        r_sat,
        v_sat,
        2.2,
        0.055,
        12,
        date,
        calculate
    )

    return a_2b + a_j2 + a_drag


# ============================================================
# RK4 INTEGRATOR
# ============================================================

def rk4(r_sat, v_sat, date, dt):

    # K1
    k1_r = v_sat

    k1_v = compute_total_acceleration(
        r_sat,
        v_sat,
        date,
        True
    )

    # K2
    r2_sat = r_sat + 0.5 * dt * k1_r
    v2_sat = v_sat + 0.5 * dt * k1_v

    k2_r = v2_sat

    k2_v = compute_total_acceleration(
        r2_sat,
        v2_sat,
        date + timedelta(seconds=0.5 * dt),
        False
    )

    # K3
    r3_sat = r_sat + 0.5 * dt * k2_r
    v3_sat = v_sat + 0.5 * dt * k2_v

    k3_r = v3_sat

    k3_v = compute_total_acceleration(
        r3_sat,
        v3_sat,
        date + timedelta(seconds=0.5 * dt),
        False
    )

    # K4
    r4_sat = r_sat + dt * k3_r
    v4_sat = v_sat + dt * k3_v

    k4_r = v4_sat

    k4_v = compute_total_acceleration(
        r4_sat,
        v4_sat,
        date + timedelta(seconds=dt),
        False
    )

    # Combine
    output_r = r_sat + (
        dt / 6.0
    ) * (
        k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r
    )

    output_v = v_sat + (
        dt / 6.0
    ) * (
        k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v
    )

    return output_r, output_v


# ============================================================
# VISUALIZATION
# ============================================================

visualizer = OrbitVisualizer(
    states=[
        np.concatenate((r_sat, v_sat))
    ],
    earth_texture_path="earth_texture.jpeg",
    spin_duration=86164.0905,
    satellite_spin=True,
    earth_spin=True,
)

visualizer.plotter.show(
    interactive=True,
    auto_close=False,
    interactive_update=True,
)


# ============================================================
# PROPAGATION
# ============================================================

dt = 1.0
steps = 24 * 60 * 60 * 30

print(f"Starting Position (km): {r_sat}")
print(f"Starting Velocity (km/s): {v_sat}")

for step in range(steps):

    r_sat, v_sat = rk4(
        r_sat,
        v_sat,
        date,
        dt
    )

    date += timedelta(seconds=dt)

    if step % 30 == 0:

        visualizer.update(
            states=[
                np.concatenate((r_sat, v_sat))
            ],
            elapsed_time=(step + 1) * dt,
            render=False,
            freeze=False,
        )

        visualizer.process_events()

        altitude = (
            np.linalg.norm(r_sat)
            - radius_earth_equatorial
        )

        print(
            f"Step {step}: "
            f"Pos = {r_sat} km | "
            f"Alt = {altitude:.2f} km"
        )
