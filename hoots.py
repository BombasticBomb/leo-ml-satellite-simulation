import time
import numpy as np
from scipy.optimize import minimize, minimize_scalar

earth_grav_param = 398600.4418  # km^3 / s^2
R_EARTH = 6371.1                # km

# --- Part 2: Generate Satellite Constellation ---
rng = np.random.default_rng(42)
sats = 500

altitude = rng.uniform(500.0, 600.0, size=sats)
eccen = rng.uniform(0.001, 0.007, size=sats)
mean_an = rng.uniform(0.0, 360.0, size=sats)
aper = rng.uniform(0.0, 360.0, size=sats)
incln = rng.uniform(0, 360, size=sats)
raan = rng.uniform(0, 360, size=sats)
bstar = rng.normal(0.0, 1e-5, size=sats)
mean_motion = np.sqrt(earth_grav_param / (R_EARTH + altitude)**3) * (86400.0 / (2.0 * np.pi))

sma = R_EARTH + altitude
eccen_sq = eccen**2
inc_rad = np.radians(incln)
raan_rad = np.radians(raan)
aper_rad = np.radians(aper)
mean_an_rad = np.radians(mean_an)
n_rad_sec = mean_motion * (2.0 * np.pi / 86400.0)
period_sec = 86400.0 / mean_motion

rp_all = sma * (1.0 - eccen)
ra_all = sma * (1.0 + eccen)


def kepler_to_state(idx, nu):
    a, e = sma[idx], eccen[idx]
    p = a * (1.0 - eccen_sq[idx])
    r = p / (1.0 + e * np.cos(nu))

    r_pqw = np.array([r * np.cos(nu), r * np.sin(nu), 0.0])
    v_pqw = np.sqrt(earth_grav_param / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])

    c_O, s_O = np.cos(raan_rad[idx]), np.sin(raan_rad[idx])
    c_i, s_i = np.cos(inc_rad[idx]), np.sin(inc_rad[idx])
    c_w, s_w = np.cos(aper_rad[idx]), np.sin(aper_rad[idx])

    R = np.array([
        [c_O * c_w - s_O * s_w * c_i, -c_O * s_w - s_O * c_w * c_i,  s_O * s_i],
        [s_O * c_w + c_O * s_w * c_i, -s_O * s_w + c_O * c_w * c_i, -c_O * s_i],
        [s_w * s_i,                    c_w * s_i,                    c_i]
    ])
    return R @ r_pqw, R @ v_pqw


def precompute_orbit_rings(num_pts=120):
    """Vectorized 3D ring points for ALL satellites at once: shape (sats, num_pts, 3)."""
    nu = np.linspace(0, 2 * np.pi, num_pts, endpoint=False)[None, :]  # (1, M)
    p = sma[:, None] * (1.0 - eccen_sq[:, None])                      # (N, 1)
    r = p / (1.0 + eccen[:, None] * np.cos(nu))                       # (N, M)

    x_p = r * np.cos(nu)
    y_p = r * np.sin(nu)

    c_O, s_O = np.cos(raan_rad)[:, None], np.sin(raan_rad)[:, None]
    c_i, s_i = np.cos(inc_rad)[:, None], np.sin(inc_rad)[:, None]
    c_w, s_w = np.cos(aper_rad)[:, None], np.sin(aper_rad)[:, None]

    x = (c_O * c_w - s_O * s_w * c_i) * x_p + (-c_O * s_w - s_O * c_w * c_i) * y_p
    y = (s_O * c_w + c_O * s_w * c_i) * x_p + (-s_O * s_w + c_O * c_w * c_i) * y_p
    z = (s_w * s_i) * x_p + (c_w * s_i) * y_p

    return np.stack([x, y, z], axis=-1)  # (N, M, 3)


def true_to_mean_anomaly(nu, e):
    E = 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(nu / 2.0), np.sqrt(1.0 + e) * np.cos(nu / 2.0))
    return (E - e * np.sin(E)) % (2.0 * np.pi)


def mean_to_true_anomaly(M, e):
    M = M % (2.0 * np.pi)
    E = M if e < 0.8 else np.pi
    for _ in range(12):
        f = E - e * np.sin(E) - M
        E -= f / (1.0 - e * np.cos(E))
        if abs(f) < 1e-12:
            break
    nu = 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(E / 2.0), np.sqrt(1.0 - e) * np.cos(E / 2.0))
    return nu % (2.0 * np.pi)


def state_at_time(idx, t_sec):
    M = mean_an_rad[idx] + n_rad_sec[idx] * t_sec
    nu = mean_to_true_anomaly(M, eccen[idx])
    return kepler_to_state(idx, nu)


def euclidean_distance(idx1, idx2, t_sec):
    r1, _ = state_at_time(idx1, t_sec)
    r2, _ = state_at_time(idx2, t_sec)
    return float(np.linalg.norm(r1 - r2))


# --- RUN FAST VECTORIZED SCREENING ---
if __name__ == "__main__":
    t0 = time.perf_counter()
    duration_days = 7.0
    max_time = duration_days * 86400.0
    sieve_km = 10.0
    target_km = 1.0

    # 1. Vectorized Stage 1 (Apogee/Perigee) for all 124,750 pairs at once
    iu, ju = np.triu_indices(sats, k=1)
    radial_gap = np.maximum(rp_all[iu], rp_all[ju]) - np.minimum(ra_all[iu], ra_all[ju])
    s1_mask = radial_gap <= sieve_km
    cand_i, cand_j = iu[s1_mask], ju[s1_mask]

    # 2. Vectorized Stage 2 (Ring Distance Sieve)
    # 120 points around a ~6900 km orbit = ~360 km spacing -> chord sagitta is ~2.3 km.
    # A 190 km ring-point threshold safely catches every true <10 km track crossing.
    NUM_RING_PTS = 120
    grid = np.linspace(0, 2 * np.pi, NUM_RING_PTS, endpoint=False)
    rings = precompute_orbit_rings(NUM_RING_PTS)  # (500, 120, 3)
    RING_GATE_SQ = 190.0**2

    stage2_pairs = []
    # Process in chunks of 2,000 pairs so RAM stays tiny (~30 MB)
    CHUNK = 2000
    for start in range(0, len(cand_i), CHUNK):
        ci = cand_i[start:start + CHUNK]
        cj = cand_j[start:start + CHUNK]
        # Pairwise squared distance between 120 points on ring i and 120 points on ring j
        diff = rings[ci, :, None, :] - rings[cj, None, :, :]  # (CHUNK, 120, 120, 3)
        min_d2 = np.min(np.sum(diff**2, axis=-1), axis=(1, 2))
        hits_mask = min_d2 <= RING_GATE_SQ
        for idx1, idx2 in zip(ci[hits_mask], cj[hits_mask]):
            stage2_pairs.append((int(idx1), int(idx2)))

    # 3. Exact Geometry + Stage 3 Time Filter + Euclidean Check ONLY on surviving pairs
    stage2_exact_count = 0
    stage3_count = 0
    all_hits = []

    for idx1, idx2 in stage2_pairs:
        # Find closest ring indices to seed BFGS near the crossing(s)
        d2_mat = np.sum((rings[idx1, :, None, :] - rings[idx2, None, :, :])**2, axis=-1)
        flat_top = np.argsort(d2_mat.ravel())[:6]

        def track_dist_sq(angles):
            r1, _ = kepler_to_state(idx1, angles[0])
            r2, _ = kepler_to_state(idx2, angles[1])
            return np.sum((r1 - r2)**2)

        crossings = []
        for k in flat_top:
            u1_0, u2_0 = grid[k // NUM_RING_PTS], grid[k % NUM_RING_PTS]
            res = minimize(track_dist_sq, [u1_0, u2_0], method='BFGS', tol=1e-9)
            if np.sqrt(res.fun) <= sieve_km:
                nu1, nu2 = res.x[0] % (2 * np.pi), res.x[1] % (2 * np.pi)
                if not any(abs(nu1 - c[0]) < 0.05 and abs(nu2 - c[1]) < 0.05 for c in crossings):
                    crossings.append((nu1, nu2))

        if not crossings:
            continue
        stage2_exact_count += 1

        # Stage 3: Time Filter
        n1, n2 = n_rad_sec[idx1], n_rad_sec[idx2]
        T1, T2 = period_sec[idx1], period_sec[idx2]
        v_min = np.sqrt(earth_grav_param * (2.0 / max(ra_all[idx1], ra_all[idx2]) - 1.0 / min(sma[idx1], sma[idx2])))
        dt_gate = (sieve_km / v_min) * 2.5

        windows = []
        for nu1_star, nu2_star in crossings:
            M1_star = true_to_mean_anomaly(nu1_star, eccen[idx1])
            M2_star = true_to_mean_anomaly(nu2_star, eccen[idx2])

            t1_first = ((M1_star - mean_an_rad[idx1]) % (2 * np.pi)) / n1
            t2_first = ((M2_star - mean_an_rad[idx2]) % (2 * np.pi)) / n2

            t1_arr = np.arange(t1_first, max_time, T1)
            t2_arr = np.arange(t2_first, max_time, T2)

            idx_search = np.searchsorted(t2_arr, t1_arr)
            for i, t1 in enumerate(t1_arr):
                for j in (idx_search[i] - 1, idx_search[i]):
                    if 0 <= j < len(t2_arr) and abs(t1 - t2_arr[j]) <= dt_gate:
                        t_mid = 0.5 * (t1 + t2_arr[j])
                        windows.append((max(0.0, t_mid - dt_gate), min(max_time, t_mid + dt_gate)))

        if not windows:
            continue
        stage3_count += 1

        # Exact 1 km Euclidean Verification
        pair_hits = []
        for t_start, t_end in windows:
            res = minimize_scalar(
                lambda t: euclidean_distance(idx1, idx2, t),
                bounds=(t_start, t_end),
                method='bounded',
                options={'xatol': 1e-6}
            )
            if res.fun <= target_km:
                if not any(abs(res.x - h['time_sec']) < 10.0 for h in pair_hits):
                    r1, v1 = state_at_time(idx1, res.x)
                    r2, v2 = state_at_time(idx2, res.x)
                    pair_hits.append({
                        'sat1': idx1,
                        'sat2': idx2,
                        'time_sec': float(res.x),
                        'distance_km': float(res.fun),
                        'rel_vel_kms': float(np.linalg.norm(v1 - v2))
                    })
        all_hits.extend(pair_hits)

    elapsed = time.perf_counter() - t0
    all_hits.sort(key=lambda h: h['time_sec'])

    print(f"Screened {len(iu):,} pairs across {duration_days} days in {elapsed:.2f} s")
    print(f"  Stage 1 (Apogee/Perigee <= 10 km): {len(cand_i):,} pairs survived")
    print(f"  Stage 2 (Geometry/Track <= 10 km): {stage2_exact_count:,} pairs survived")
    print(f"  Stage 3 (Time Filter    <= 10 km): {stage3_count:,} pairs survived")
    print(f"  Exact Euclidean Check  <=  1 km: {len(all_hits)} confirmed close approaches\n")

    for k, h in enumerate(all_hits, 1):
        hrs = h['time_sec'] / 3600.0
        print(
            f"[{k:02d}] Sat #{h['sat1']:03d} & Sat #{h['sat2']:03d} | "
            f"t = {h['time_sec']:9.2f} s ({hrs:5.2f} hrs) | "
            f"Dist = {h['distance_km']:.4f} km | "
            f"V_rel = {h['rel_vel_kms']:.2f} km/s"
        )
