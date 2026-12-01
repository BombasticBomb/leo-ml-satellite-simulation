import numpy as np
import satkit as sk
from datetime import datetime

#Constants
radius_earth_equatorial = 6378.1366
j2_constant = 1.08262668 * pow(10, -3)
earth_grav_param = 398600.435507
omega_earth = np.array(
    [0.0, 0.0, 7.2921159e-5] 
)  # Earth angular velocity (rad/s)

def sgp4(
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

    return (q_teme2gcrf * pos_teme), (q_teme2gcrf * vel_teme)

#Testing SGP4
date = datetime(2026, 8, 29, 8, 5, 41, 296128)
r_sat, v_sat = sgp4(
    eccentricity=0.2,
    inclination=53,
    raan=296.44,
    mean_anomaly=272.12,
    mean_motion=5,
    bstar=0.000112,
    epoch=date.isoformat(),
    argp=88.03,
    )

def numerical_integrator(r_sat, v_sat, time, dt=1.0, num_steps=10000):
    time = sk.time(time) 

    mass = 11.0
    area = 0.055
    cr = 1.4
    cd = 2.2

    satprops = sk.satproperties(
        cdaoverm=(cd * area) / mass,
        craoverm=(cr * area) / mass,
    )

    props = sk.propsettings()
    props.integrator = sk.integrator.rkv98
    props.enable_interp = True
    props.gravity_degree = 2
    props.gravity_order = 0
    props.use_sun_gravity = True
    props.use_moon_gravity = True
    props.use_spaceweather = True
    props.tide_model = sk.tidemodel.none
    props.use_relativistic_correction = False
    props.abs_error = 1e-10
    props.rel_error = 1e-10

    state0 = np.hstack((np.asarray(r_sat, dtype=np.float64),
                        np.asarray(v_sat, dtype=np.float64)))

    res = sk.propagate(
        state0,
        time,
        duration_secs=dt * num_steps,
        propsettings=props,
        satproperties=satprops,
    )

    times = [time + sk.duration(seconds=float(i * dt)) for i in range(num_steps + 1)]
    states = res.interp(times)

    pos, vel = states[:, :3], states[:, 3:]
    return times, pos, vel

timesteps, r_sat, v_sat = numerical_integrator(r_sat, v_sat, date.isoformat(), dt=1.0, num_steps=1000000)
for step in range(len(timesteps)):
    r = r_sat[step]
    q = sk.frametransform.qgcrf2itrf(timesteps[step])
    r_itrf = q * r
    coord = sk.itrfcoord(r_itrf)
    alt_km = coord.altitude / 1000.0
    v = np.linalg.norm(v_sat[step])
    print(f"Step {step} | {alt_km:.2f} km | {v:.2f} m/s")
