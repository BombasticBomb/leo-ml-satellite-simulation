import matplotlib.pyplot as plt
import numpy as np
import pymsis as pm


def lerp(a, b, t):
    return a + (b - a) * t


# ==========================================
# 1. Build 4D Lookup Table
# ==========================================
t_start = np.datetime64("2025-12-31T00:00:00")
duration_hours = 48
t_end = t_start + np.timedelta64(duration_hours, "h")

times = np.arange(t_start, t_end + np.timedelta64(1, "h"), np.timedelta64(1, "h"))
lons = np.arange(-180.0, 181.0, 5.0)   # 73 points
lats = np.arange(-90.0, 91.0, 5.0)     # 37 points
alts = np.arange(0.0, 1001.0, 5.0)     # 241 points (0 to 2000 km)

print("Computing 4D pymsis lookup table...")
data = pm.calculate(times, lons, lats, alts)
rho_grid = data[..., 0]
ln_rho_grid = np.log(rho_grid)
time_secs = (times - t_start) / np.timedelta64(1, "s")
np.savez(
    "lookup_48h_preparation.npz",
    ln_rho_grid=ln_rho_grid,
    time_secs=time_secs,
    lons=lons,
    lats=lats,
    alts=alts,
)
print(f"Table ready: shape={ln_rho_grid.shape}, size={ln_rho_grid.nbytes / 1e6:.2f} MB")
print(f"File saved!")

# ==========================================
# 2. Quadrilinear Interpolation Function
# ==========================================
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
    wt = (t_sec - time_secs[it0]) / (time_secs[it1] - time_secs[it0])
    wlon = (lon - lons[ilon0]) / (lons[ilon1] - lons[ilon0])
    wlat = (lat - lats[ilat0]) / (lats[ilat1] - lats[ilat0])
    walt = (alt - alts[ialt0]) / (alts[ialt1] - alts[ialt0])

    # Round 1: Collapse Altitude (16 -> 8)
    c000 = lerp(ln_rho_grid[it0, ilon0, ilat0, ialt0], ln_rho_grid[it0, ilon0, ilat0, ialt1], walt)
    c001 = lerp(ln_rho_grid[it0, ilon0, ilat1, ialt0], ln_rho_grid[it0, ilon0, ilat1, ialt1], walt)
    c010 = lerp(ln_rho_grid[it0, ilon1, ilat0, ialt0], ln_rho_grid[it0, ilon1, ilat0, ialt1], walt)
    c011 = lerp(ln_rho_grid[it0, ilon1, ilat1, ialt0], ln_rho_grid[it0, ilon1, ilat1, ialt1], walt)
    c100 = lerp(ln_rho_grid[it1, ilon0, ilat0, ialt0], ln_rho_grid[it1, ilon0, ilat0, ialt1], walt)
    c101 = lerp(ln_rho_grid[it1, ilon0, ilat1, ialt0], ln_rho_grid[it1, ilon0, ilat1, ialt1], walt)
    c110 = lerp(ln_rho_grid[it1, ilon1, ilat0, ialt0], ln_rho_grid[it1, ilon1, ilat0, ialt1], walt)
    c111 = lerp(ln_rho_grid[it1, ilon1, ilat1, ialt0], ln_rho_grid[it1, ilon1, ilat1, ialt1], walt)

    # Round 2: Collapse Latitude (8 -> 4)
    d00 = lerp(c000, c001, wlat)
    d01 = lerp(c010, c011, wlat)
    d10 = lerp(c100, c101, wlat)
    d11 = lerp(c110, c111, wlat)

    # Round 3: Collapse Longitude (4 -> 2)
    e0 = lerp(d00, d01, wlon)
    e1 = lerp(d10, d11, wlon)

    # Round 4: Collapse Time (2 -> 1)
    return float(np.exp(lerp(e0, e1, wt)))

print(interpolate_density(5, 90.4, 23.8, 1))