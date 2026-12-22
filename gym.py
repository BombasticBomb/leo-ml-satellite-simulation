import gymnasium as gym
from gymnasium import spaces
import numpy as np

class SatelliteCollisionEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, integrator_fn, max_neighbors=15, render_mode=None):
        super().__init__()
        self.integrator_fn = integrator_fn
        self.max_neighbors = max_neighbors
        self.render_mode = render_mode

        # Timing parameters
        self.dt_physics = 1.0     # Integrator step (seconds)
        self.substeps = 10        # Agent decision interval = 10s
        self.max_steps = 1000

        # Action space: normalized 3D thrust/delta-v in LVLH or ECI frame [-1, 1]
        self.max_accel = 1e-3     # e.g., 1 mm/s^2 continuous thrust or impulsive scaling
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )

        # Observation space structured for a GAT feature extractor
        # Self features: e.g., [pos(3), vel(3), fuel_remaining(1), radius/mass(1)] = 8
        # Neighbor features: e.g., [rel_pos(3), rel_vel(3), closing_speed(1), object_radius(1)] = 8
        self.self_dim = 8
        self.neighbor_dim = 8

        self.observation_space = spaces.Dict({
            "self_state": spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.self_dim,), dtype=np.float32
            ),
            "neighbors": spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.max_neighbors, self.neighbor_dim), dtype=np.float32
            ),
            "neighbor_mask": spaces.Box(
                low=0.0, high=1.0, shape=(self.max_neighbors,), dtype=np.float32
            ),
        })

        self.sat_state = None     # float64: [x, y, z, vx, vy, vz, fuel, ...]
        self.debris_states = None # float64: (M, 6) catalog of active objects
        self.t = 0.0
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.t = 0.0

        # Initialize primary satellite and background debris states in float64
        self.sat_state, self.debris_states = self._init_orbit_scenario()

        return self._get_obs(), {"sim_time": self.t}

    def step(self, action):
        self.current_step += 1
        action = np.clip(action, self.action_space.low, self.action_space.high)
        thrust_cmd = action.astype(np.float64) * self.max_accel

        # Advance numerical integrator across sub-steps
        for _ in range(self.substeps):
            self.sat_state, self.debris_states = self.integrator_fn(
                self.sat_state, self.debris_states, self.t, self.dt_physics, thrust_cmd
            )
            self.t += self.dt_physics

        obs = self._get_obs()
        reward = self._compute_reward(thrust_cmd)
        terminated = self._check_collision_or_deorbit()
        truncated = self.current_step >= self.max_steps

        return obs, reward, terminated, truncated, {"sim_time": self.t}

    def _get_obs(self):
        # 1. Normalize self state (e.g., scale ECI pos by R_earth, vel by ~7.8 km/s)
        pos_scale = 6378.137e3   # meters
        vel_scale = 7800.0       # m/s
        norm_self = np.array([
            *(self.sat_state[:3] / pos_scale),
            *(self.sat_state[3:6] / vel_scale),
            self.sat_state[6] / 100.0,  # e.g., normalized fuel
            self.sat_state[7] / 10.0,   # e.g., normalized spacecraft radius/mass
        ], dtype=np.float32)

        # 2. Query k-nearest neighbors within your spherical search radius (e.g., 100 km)
        nearby_objs = self._query_nearest_objects(
            self.sat_state, self.debris_states, max_k=self.max_neighbors, radius=100e3
        )

        # 3. Pad neighbors to (15, neighbor_dim) and build validity mask
        padded_neighbors = np.zeros((self.max_neighbors, self.neighbor_dim), dtype=np.float32)
        mask = np.zeros((self.max_neighbors,), dtype=np.float32)

        num_found = len(nearby_objs)
        if num_found > 0:
            # Normalize relative positions/velocities (e.g., by 100 km search radius and 15 km/s)
            rel_pos = nearby_objs[:, :3] / 100e3
            rel_vel = nearby_objs[:, 3:6] / 15000.0
            extra_info = nearby_objs[:, 6:]  # e.g., normalized closing speed, radius

            padded_neighbors[:num_found] = np.hstack([rel_pos, rel_vel, extra_info]).astype(np.float32)
            mask[:num_found] = 1.0

        return {
            "self_state": norm_self,
            "neighbors": padded_neighbors,
            "neighbor_mask": mask,
        }

    def _query_nearest_objects(self, sat_state, debris_states, max_k=15, radius=100e3):
        # Compute relative state (in ECI or rotated into LVLH frame)
        # Filter objects inside `radius`, sort by distance, and slice [:max_k]
        # Return array of shape (k, 8) where k <= 15
        return np.empty((0, self.neighbor_dim), dtype=np.float64)

    def _init_orbit_scenario(self):
        return np.zeros(8, dtype=np.float64), np.zeros((0, 8), dtype=np.float64)

    def _compute_reward(self, thrust_cmd):
        return 0.0

    def _check_collision_or_deorbit(self):
        return False
