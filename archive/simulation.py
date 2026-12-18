
from datetime import datetime, timedelta, timezone
import logging
import math

import numpy as np
import pymap3d as pm
import satkit as sk


# ============================================================
# 1. CONSTANTS
# ============================================================

logging.getLogger("pymap3d").setLevel(logging.ERROR)
logging.basicConfig(level=logging.ERROR)

radius_earth_equatorial = 6378.1366  # km
j2_constant = 1.08262668e-3
earth_grav_param = 398600.4418  # km^3/s^2

omega_earth = np.array([
    0.0, 0.0, 7.2921159e-5
])

epoch = datetime(
    2025, 12, 31, 16, 35, 0,
    tzinfo=timezone.utc
)

dt = 30.0
total_hours = 16
steps = int(total_hours * 3600 / dt)


# ============================================================
# 2. INITIAL ORBITAL CONFIGURATIONS
# ============================================================

# CONFIGURATION 1

config1 = sk.kepler(
    18768182.65,
    0.626071,
    math.radians(137.13),
    math.radians(166.29),
    math.radians(339.64),
    math.radians(236.62),
)

# CONFIGURATION 2

config2 = sk.kepler(
    7800.0 * 1000,
    0.01,
    math.radians(97.5),
    math.radians(45.0),
    math.radians(270.0),
    math.radians(0.0),
)


# ============================================================
# 3. KEPLERIAN TO CARTESIAN USING SATKIT ONLY
# ============================================================

# SatKit conversion only.
# No SGP4 and no numerical propagation.

r1_m, v1_ms = config1.to_pv()
r2_m, v2_ms = config2.to_pv()

# Convert metres to km
# Convert metres/second to km/second

r1 = np.asarray(r1_m, dtype=float) / 1000.0
v1 = np.asarray(v1_ms, dtype=float) / 1000.0

r2 = np.asarray(r2_m, dtype=float) / 1000.0
v2 = np.asarray(v2_ms, dtype=float) / 1000.0


print("\n========== INITIAL CONDITIONS ==========")

print("\nCONFIGURATION 1")
print("Position (km):", r1)
print("Velocity (km/s):", v1)

print("\nCONFIGURATION 2")
print("Position (km):", r2)
print("Velocity (km/s):", v2)

initial_distance = np.linalg.norm(r1 - r2)

print(
    f"\nInitial absolute separation: "
    f"{initial_distance:.9f} km"
)

print(
    f"Initial absolute separation: "
    f"{initial_distance * 1000:.3f} m"
)


# ============================================================
# 4. EARTH FRAME TRANSFORMATIONS
# ============================================================

def _gcrf_to_itrf_mat(t):

    jd = t / 86400.0 + 2440587.5
    T = (jd - 2451545.0) / 36525.0

    arcsec2rad = np.pi / (180.0 * 3600.0)

    # Precession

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

    # Nutation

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

    # Greenwich apparent sidereal time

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
# 5. GRAVITY AND J2
# ============================================================

def twoBody(position):

    return (
        -earth_grav_param
        / np.linalg.norm(position)**3
    ) * position


def j2(position, date):

    t = date.timestamp()

    position_itrf = j2000_to_itrf_pos(
        position, t
    )

    x, y, z = position_itrf

    r = np.linalg.norm(position_itrf)

    constant = (
        -3.0
        * j2_constant
        * earth_grav_param
        * radius_earth_equatorial**2
    ) / (2.0 * r**5)

    j2x = constant * x * (
        1.0 - 5.0 * z**2 / r**2
    )

    j2y = constant * y * (
        1.0 - 5.0 * z**2 / r**2
    )

    j2z = constant * z * (
        3.0 - 5.0 * z**2 / r**2
    )

    accel_itrf = np.array([
        j2x, j2y, j2z
    ])

    return itrf_to_j2000_pos(
        accel_itrf, t
    )


# ============================================================
# 6. ATMOSPHERE LOOKUP
# ============================================================

t_start = np.datetime64(
    "2025-12-31T16:35:00"
)

with np.load("lookup_72h.npz") as archive:

    ln_rho_grid = archive["ln_rho_grid"]
    time_secs = archive["time_secs"]
    lons = archive["lons"]
    lats = archive["lats"]
    alts = archive["alts"]


def lerp(a, b, t):

    return a + (b - a) * t


def interpolate_density(t_query, lon, lat, alt):

    if isinstance(t_query, np.datetime64):

        t_sec = float(
            (t_query - t_start)
            / np.timedelta64(1, "s")
        )

    else:

        t_sec = float(t_query)

    lon = ((lon + 180.0) % 360.0) - 180.0

    it0 = int(np.clip(
        np.searchsorted(
            time_secs, t_sec, side="right"
        ) - 1,
        0, len(time_secs) - 2
    ))

    ilon0 = int(np.clip(
        np.searchsorted(
            lons, lon, side="right"
        ) - 1,
        0, len(lons) - 2
    ))

    ilat0 = int(np.clip(
        np.searchsorted(
            lats, lat, side="right"
        ) - 1,
        0, len(lats) - 2
    ))

    ialt0 = int(np.clip(
        np.searchsorted(
            alts, alt, side="right"
        ) - 1,
        0, len(alts) - 2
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

    # Altitude interpolation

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

    # Latitude interpolation

    d00 = lerp(c000, c001, wlat)
    d01 = lerp(c010, c011, wlat)

    d10 = lerp(c100, c101, wlat)
    d11 = lerp(c110, c111, wlat)

    # Longitude interpolation

    e0 = lerp(d00, d01, wlon)
    e1 = lerp(d10, d11, wlon)

    # Time interpolation

    return float(np.exp(lerp(e0, e1, wt)))


# ============================================================
# 7. ATMOSPHERIC DRAG
# ============================================================

def atmospheric_drag(
    r_sat, v_sat,
    dragCoeff, A, m, date
):

    t = date.timestamp()

    position_itrf = j2000_to_itrf_pos(
        r_sat, t
    )

    lat, lon, alt_m = pm.ecef2geodetic(
        position_itrf[0] * 1000.0,
        position_itrf[1] * 1000.0,
        position_itrf[2] * 1000.0
    )

    alt_km = alt_m / 1000.0

    t_query = np.datetime64(
        date.replace(tzinfo=None), "ns"
    )

    density = interpolate_density(
        t_query,
        lon,
        lat,
        alt_km
    )

    v_rel_atm = (
        v_sat - np.cross(omega_earth, r_sat)
    )

    drag = (
        -0.5
        * density
        * dragCoeff
        * (A / m)
        * (np.linalg.norm(v_rel_atm) * 1000.0)
        * (v_rel_atm * 1000.0)
    )

    return drag / 1000.0


# ============================================================
# 8. TOTAL ACCELERATION
# ============================================================

def compute_total_acceleration(
    r_sat, v_sat, date
):

    a_2b = twoBody(r_sat)

    a_j2 = j2(r_sat, date)

    a_drag = atmospheric_drag(
        r_sat,
        v_sat,
        2.2,
        0.055,
        12.0,
        date
    )

    return a_2b + a_j2 + a_drag


# ============================================================
# 9. YOUR RK4 INTEGRATOR
# ============================================================

def rk4(r_sat, v_sat, date, dt):

    # K1

    k1_r = v_sat

    k1_v = compute_total_acceleration(
        r_sat, v_sat, date
    )

    # K2

    r2_sat = r_sat + 0.5 * dt * k1_r

    v2_sat = v_sat + 0.5 * dt * k1_v

    k2_r = v2_sat

    k2_v = compute_total_acceleration(
        r2_sat,
        v2_sat,
        date + timedelta(seconds=0.5 * dt)
    )

    # K3

    r3_sat = r_sat + 0.5 * dt * k2_r

    v3_sat = v_sat + 0.5 * dt * k2_v

    k3_r = v3_sat

    k3_v = compute_total_acceleration(
        r3_sat,
        v3_sat,
        date + timedelta(seconds=0.5 * dt)
    )

    # K4

    r4_sat = r_sat + dt * k3_r

    v4_sat = v_sat + dt * k3_v

    k4_r = v4_sat

    k4_v = compute_total_acceleration(
        r4_sat,
        v4_sat,
        date + timedelta(seconds=dt)
    )

    # Combine

    output_r = r_sat + (dt / 6.0) * (
        k1_r + 2.0 * k2_r
        + 2.0 * k3_r + k4_r
    )

    output_v = v_sat + (dt / 6.0) * (
        k1_v + 2.0 * k2_v
        + 2.0 * k3_v + k4_v
    )

    return output_r, output_v


# ============================================================
# 10. PROPAGATE BOTH SATELLITES
# ============================================================

def propagate():

    r1_current = r1.copy()
    v1_current = v1.copy()

    r2_current = r2.copy()
    v2_current = v2.copy()

    current_date = epoch

    initial_distance = np.linalg.norm(
        r1_current - r2_current
    )

    min_distance = initial_distance
    min_time = epoch

    print("\n========================================")
    print("CUSTOM RK4 ORBIT PROPAGATION")
    print("========================================")

    print(f"Epoch: {epoch}")
    print(f"Timestep: {dt} seconds")
    print(f"Duration: {total_hours} hours")

    print(
        f"Initial absolute distance: "
        f"{initial_distance:.9f} km"
    )

    print(
        f"Initial absolute distance: "
        f"{initial_distance * 1000:.3f} m"
    )

    for step in range(1, steps + 1):

        # Propagate configuration 1

        r1_current, v1_current = rk4(
            r1_current,
            v1_current,
            current_date,
            dt
        )

        # Propagate configuration 2

        r2_current, v2_current = rk4(
            r2_current,
            v2_current,
            current_date,
            dt
        )

        current_date += timedelta(seconds=dt)

        # Absolute 3D separation

        relative_position = (
            r1_current - r2_current
        )

        distance = np.linalg.norm(
            relative_position
        )

        # Track closest sampled approach

        if distance < min_distance:

            min_distance = distance
            min_time = current_date

        # Print every 30 minutes

        if step % int(1800 / dt) == 0:

            elapsed_hours = step * dt / 3600.0

            print(
                f"Hour {elapsed_hours:5.2f} | "
                f"Distance: {distance:.9f} km | "
                f"{distance * 1000:.3f} m"
            )

    # Final results

    print("\n========================================")
    print("FINAL RESULTS")
    print("========================================")

    print(
        f"Final absolute distance: "
        f"{distance:.9f} km"
    )

    print(
        f"Final absolute distance: "
        f"{distance * 1000:.3f} m"
    )

    print(
        f"Minimum absolute distance: "
        f"{min_distance:.9f} km"
    )

    print(
        f"Minimum absolute distance: "
        f"{min_distance * 1000:.3f} m"
    )

    print(
        f"Closest sampled approach time: "
        f"{min_time}"
    )

    print("========================================")


# ============================================================
# 11. RUN
# ============================================================

if __name__ == "__main__":

    propagate()
