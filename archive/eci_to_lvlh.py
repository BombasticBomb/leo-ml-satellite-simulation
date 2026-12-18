import numpy as np

def eci_to_lvlh(r_sat, v_sat, r_deb, v_deb):

    # Relative ECI state
    r_rel = r_deb - r_sat
    v_rel = v_deb - v_sat

    # LVLH basis
    r_hat = r_sat / np.linalg.norm(r_sat)

    h = np.cross(r_sat, v_sat)
    h_hat = h / np.linalg.norm(h)

    s_hat = np.cross(h_hat, r_hat)

    # ECI -> LVLH rotation
    C = np.array([r_hat, s_hat, h_hat])

    # LVLH angular velocity
    omega = h / np.linalg.norm(r_sat)**2

    # Relative velocity in rotating frame
    v_rotating = v_rel - np.cross(omega, r_rel)

    # Transform
    r_lvlh = C @ r_rel
    v_lvlh = C @ v_rotating

    return r_lvlh, v_lvlh