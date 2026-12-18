import math
import os
import numpy as np
import pyvista as pv
from pyvista import examples
import satkit as sk

# ==========================================
# SETTINGS & VISUAL PARAMETERS
# ==========================================
CONJUNCTION_HOUR = 15.0  # Time of conjunction in hours after epoch (t0)
CUBESAT_FILE = "cubesat.stl"  # Path to .stl/.obj/.ply (falls back to built-in 3U model if missing)
CUBESAT_VISUAL_SCALE = 600.0  # Visual size in km so both objects are clearly visible next to Earth
FREEZE_AT_CONJUNCTION = True  # True: pause at conjunction | False: loop continuously

dt = 10.0  # Interpolation timestep (seconds)
fps = 60  # Smooth 60 FPS render target
sim_speed = 10000  # Playback speed: simulated seconds per real second
log_stride = 60  # Terminal print interval (60 = every 10 mins; set to 1 for every 10s step)

# ==========================================
# 1. ORIGINAL & CONJUNCTION ORBIT SETUP
# ==========================================
deb_data = sk.kepler(
    (7800.0)*1000,
    0.01,
    math.radians(97.5),
    math.radians(45.0),
    math.radians(270.0),
    math.radians(0.0),
)

r0, v0 = deb_data.to_pv()
state0 = np.concatenate((r0, v0))

t0 = sk.time(2026, 12, 9, 0, 0, 0)
t_conj = t0 + sk.duration.from_hours(float(CONJUNCTION_HOUR))

# Propagate original orbit to CONJUNCTION_HOUR
original_result = sk.propagate(state0, t0, t_conj)
state_conj_original = original_result.state
r_conj = state_conj_original[:3]
v_conj = state_conj_original[3:]

# Supply new velocity at the conjunction point
v_conj_new = np.array([-5200.0, 4000.0, 4300.0])
state_conj_new = np.concatenate((r_conj.copy(), v_conj_new))

# Back-propagate new orbit to Hour 0
back_result = sk.propagate(state_conj_new, t_conj, t0)
state0_new = back_result.state
r0_new = state0_new[:3]
v0_new = state0_new[3:]

# Convert new initial state to Keplerian & reconstruct
new_kepler = sk.kepler.from_pv(r0_new, v0_new)
print("\nNEW ORBIT KEPLERIAN ELEMENTS")
print("--------------------------------")
print(f"Semi-major axis (m): {new_kepler.a:.2f}")
print(f"Eccentricity:        {new_kepler.eccen:.6f}")
print(f"Inclination (deg):   {math.degrees(new_kepler.inclination):.2f}")
print(f"RAAN (deg):          {math.degrees(new_kepler.raan):.2f}")
print(f"Arg of perigee (deg):{math.degrees(new_kepler.argp):.2f}")
print(f"True anomaly (deg):  {math.degrees(new_kepler.nu):.2f}")

r0_reconstructed, v0_reconstructed = new_kepler.to_pv()
state0_reconstructed = np.concatenate((r0_reconstructed, v0_reconstructed))

# ==========================================
# 2. FORWARD-PROPAGATE WITH INTERPOLATION
# ==========================================
props = sk.propsettings()
props.enable_interp = True

verify_original = sk.propagate(state0, t0, t_conj, propsettings=props)
verify_new = sk.propagate(state0_reconstructed, t0, t_conj, propsettings=props)

# Verify conjunction at t_conj
r_conj_orig_check = verify_original.state[:3]
r_conj_new_check = verify_new.state[:3]
separation_m = np.linalg.norm(r_conj_orig_check - r_conj_new_check)
print(f"\nConjunction Separation at Hour {CONJUNCTION_HOUR:g}: {separation_m:.4f} m")

# Sample full timeline for smooth 3D playback
total_secs = CONJUNCTION_HOUR * 3600.0
num_steps = int(total_secs / dt)
times = [t0 + sk.duration.from_seconds(float(i * dt)) for i in range(num_steps + 1)]
if times[-1] != t_conj:
    times.append(t_conj)

states_orig = verify_original.interp(times)
states_new = verify_new.interp(times)

pts_orig_km = states_orig[:, :3] / 1000.0
vels_orig = states_orig[:, 3:]

pts_new_km = states_new[:, :3] / 1000.0
vels_new = states_new[:, 3:]

# ==========================================
# 3. TERMINAL DISTANCE LOGGING (FULL TIMELINE)
# ==========================================
distances_m = np.linalg.norm(states_orig[:, :3] - states_new[:, :3], axis=1)
distances_km = distances_m / 1000.0
elapsed_secs_arr = np.array([(t - t0).seconds for t in times])

print("\nRELATIVE SEPARATION DISTANCE TIMELINE")
print("--------------------------------------------------------")
for i in range(0, len(times), log_stride):
    hrs = elapsed_secs_arr[i] / 3600.0
    print(
        f"T+{hrs:5.2f} hrs ({elapsed_secs_arr[i]:7.1f} s) | Separation: {distances_km[i]:10.3f} km ({distances_m[i]:12.2f} m)"
    )

if (len(times) - 1) % log_stride != 0:
    last = len(times) - 1
    hrs = elapsed_secs_arr[last] / 3600.0
    print(
        f"T+{hrs:5.2f} hrs ({elapsed_secs_arr[last]:7.1f} s) | Separation: {distances_km[last]:10.3f} km ({distances_m[last]:12.2f} m)"
    )

min_idx = int(np.argmin(distances_m))
print("--------------------------------------------------------")
print(
    f"Closest Approach: {distances_m[min_idx]:.4f} m at T+{elapsed_secs_arr[min_idx] / 3600.0:.2f} hrs\n"
)

# Downsample playback steps according to sim_speed and fps
stride = max(1, int((sim_speed / fps) / dt))
anim_indices = list(range(0, len(pts_orig_km), stride))

# Ensure the exact final conjunction state is always included
if anim_indices[-1] != len(pts_orig_km) - 1:
    anim_indices.append(len(pts_orig_km) - 1)

anim_pts_orig = pts_orig_km[anim_indices]
anim_vels_orig = vels_orig[anim_indices]
anim_pts_new = pts_new_km[anim_indices]
anim_vels_new = vels_new[anim_indices]
anim_elapsed_hrs = elapsed_secs_arr[anim_indices] / 3600.0

# ==========================================
# 4. CUBESAT MESH LOADER
# ==========================================
def load_cubesat_mesh(filepath, target_size_km=550.0):
    if filepath and os.path.exists(filepath):
        mesh = pv.read(filepath)
    else:
        body = pv.Cube(center=(0, 0, 0), x_length=1.0, y_length=1.0, z_length=3.0)
        wing_left = pv.Cube(center=(-2.2, 0, 0), x_length=3.0, y_length=0.08, z_length=2.5)
        wing_right = pv.Cube(center=(2.2, 0, 0), x_length=3.0, y_length=0.08, z_length=2.5)
        mesh = body.merge([wing_left, wing_right])

    mesh.translate(-np.array(mesh.center), inplace=True)
    max_dim = max(
        mesh.bounds[1] - mesh.bounds[0],
        mesh.bounds[3] - mesh.bounds[2],
        mesh.bounds[5] - mesh.bounds[4],
    )
    if max_dim > 0:
        mesh.scale(target_size_km / max_dim, inplace=True)
    return mesh

# ==========================================
# 5. PYVISTA CONJUNCTION 3D SCENE
# ==========================================
plotter = pv.Plotter(window_size=(1280, 800))
plotter.set_background("black")

# Textured Earth Globe
earth = examples.planets.load_earth(radius=6378.1366)
earth_tex = examples.load_globe_texture()
plotter.add_mesh(earth, texture=earth_tex, smooth_shading=True)

# Plot Original Orbit Trail (Cyan)
trail_stride = max(1, len(pts_orig_km) // 2500)
line_orig = pv.lines_from_points(pts_orig_km[::trail_stride])
plotter.add_mesh(line_orig, color="deepskyblue", line_width=2.5, opacity=0.7, label="Original Orbit (Debris)")

# Plot Conjunction Orbit Trail (Coral / Orange)
line_new = pv.lines_from_points(pts_new_km[::trail_stride])
plotter.add_mesh(line_new, color="tomato", line_width=2.5, opacity=0.7, label="Interceptor / Secondary Orbit")

# Highlight the Exact Conjunction Point
conjunction_pt_km = r_conj_orig_check / 1000.0
conj_marker = pv.Sphere(radius=280.0, center=conjunction_pt_km)
plotter.add_mesh(conj_marker, color="yellow", opacity=0.85, label=f"Hour {CONJUNCTION_HOUR:g} Conjunction Point")

# Add Two CubeSat Actors
mesh_1 = load_cubesat_mesh(CUBESAT_FILE, target_size_km=CUBESAT_VISUAL_SCALE)
mesh_2 = load_cubesat_mesh(CUBESAT_FILE, target_size_km=CUBESAT_VISUAL_SCALE)

sat1_actor = plotter.add_mesh(mesh_1, color="cyan", metallic=0.6, roughness=0.3, smooth_shading=True)
sat2_actor = plotter.add_mesh(mesh_2, color="orange", metallic=0.6, roughness=0.3, smooth_shading=True)

sat1_actor.position = anim_pts_orig[0]
sat2_actor.position = anim_pts_new[0]

plotter.add_legend(bcolor=(0.1, 0.1, 0.1), face="circle")
hud = plotter.add_text("Initializing Conjunction Simulation...", position="upper_left", font_size=11, color="white")

# ==========================================
# 6. VTK NATIVE TIMER LOOP
# ==========================================
idx = 0
total_frames = len(anim_pts_orig)
is_frozen = False

def orient_prograde(actor, vel):
    v_hat = vel / np.linalg.norm(vel)
    pitch = np.degrees(np.arcsin(np.clip(-v_hat[1], -1.0, 1.0)))
    yaw = np.degrees(np.arctan2(v_hat[0], v_hat[2]))
    actor.orientation = (pitch, yaw, 0.0)

def update_scene(step):
    global idx, is_frozen
    if is_frozen:
        return

    p1, v1 = anim_pts_orig[idx], anim_vels_orig[idx]
    p2, v2 = anim_pts_new[idx], anim_vels_new[idx]

    sat1_actor.position = p1
    sat2_actor.position = p2

    orient_prograde(sat1_actor, v1)
    orient_prograde(sat2_actor, v2)

    is_last_frame = (idx == total_frames - 1)
    if idx % 10 == 0 or is_last_frame:
        dist_km = np.linalg.norm(p1 - p2)
        elapsed_hrs = anim_elapsed_hrs[idx]
        status = " [FROZEN AT CONJUNCTION]" if (is_last_frame and FREEZE_AT_CONJUNCTION) else ""
        hud.SetText(
            2,
            f"Time: T+{elapsed_hrs:.2f} hrs / {CONJUNCTION_HOUR:.2f} hrs | Relative Distance: {dist_km:,.2f} km{status}",
        )

    plotter.render()

    if is_last_frame and FREEZE_AT_CONJUNCTION:
        is_frozen = True
    else:
        idx = (idx + 1) % total_frames

plotter.add_timer_event(max_steps=10_000_000, duration=int(1000 / fps), callback=update_scene)
plotter.show()
