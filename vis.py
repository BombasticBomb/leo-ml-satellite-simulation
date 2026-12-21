import numpy as np
import pyvista as pv


# ========================================================
# CONFIGURATION
# ========================================================

SATELLITE_STL_PATH = "satellite.stl"
SATELLITE_SCALE = 10.0


class OrbitVisualizer:

    SIDEREAL_DAY = 86164.0905
    SIDEREAL_RATE = 360.0 / SIDEREAL_DAY

    @staticmethod
    def _create_earth_mesh(radius, longitude_resolution=360,
                           latitude_resolution=180):

        n_lon = longitude_resolution
        n_lat = latitude_resolution

        points = []
        uv = []
        faces = []

        ring_indices = []

        latitudes = np.linspace(
            -np.pi / 2.0,
            np.pi / 2.0,
            n_lat + 1,
        )

        longitudes = np.linspace(
            0.0,
            2.0 * np.pi,
            n_lon + 1,
        )

        for j in range(1, n_lat):

            lat = latitudes[j]
            ring = []

            for i, lon in enumerate(longitudes):

                x = radius * np.cos(lat) * np.cos(lon)
                y = radius * np.cos(lat) * np.sin(lon)
                z = radius * np.sin(lat)

                ring.append(len(points))
                points.append([x, y, z])

                uv.append([
                    i / n_lon,
                    (lat + np.pi / 2.0) / np.pi,
                ])

            ring_indices.append(ring)

        south_indices = []
        north_indices = []

        for i in range(n_lon):

            u_mid = (i + 0.5) / n_lon

            south_indices.append(len(points))
            points.append([0.0, 0.0, -radius])
            uv.append([u_mid, 0.0])

            north_indices.append(len(points))
            points.append([0.0, 0.0, radius])
            uv.append([u_mid, 1.0])

        # Bottom cap
        first_ring = ring_indices[0]

        for i in range(n_lon):

            faces.extend([
                3,
                south_indices[i],
                first_ring[i + 1],
                first_ring[i],
            ])

        # Middle surface
        for j in range(len(ring_indices) - 1):

            lower = ring_indices[j]
            upper = ring_indices[j + 1]

            for i in range(n_lon):

                faces.extend([
                    4,
                    lower[i],
                    lower[i + 1],
                    upper[i + 1],
                    upper[i],
                ])

        # Top cap
        last_ring = ring_indices[-1]

        for i in range(n_lon):

            faces.extend([
                3,
                north_indices[i],
                last_ring[i],
                last_ring[i + 1],
            ])

        points = np.asarray(points, dtype=float)
        uv = np.asarray(uv, dtype=float)
        faces = np.asarray(faces, dtype=np.int64)

        earth = pv.PolyData(points, faces)

        earth.active_texture_coordinates = uv

        normals = points / radius
        earth.point_data["Normals"] = normals

        return earth

    def __init__(
        self,
        states,
        earth_radius_km=6378.137,
        background="black",
        earth_texture_path="earth_texture.jpeg",
        spin_duration=86164.0905,
        satellite_spin=True,
        earth_spin=True,
    ):

        self.num_objects = len(states)
        self.earth_radius = earth_radius_km

        self.spin_duration = float(spin_duration)
        self.satellite_spin = satellite_spin
        self.earth_spin = earth_spin

        if self.num_objects == 0:
            raise ValueError("At least one object is required.")

        if self.spin_duration < 0:
            raise ValueError("Spin duration cannot be negative.")

        if SATELLITE_SCALE <= 0:
            raise ValueError("SATELLITE_SCALE must be positive.")

        self.plotter = pv.Plotter()
        self.plotter.set_background(background)

        # ------------------------------------------------
        # EARTH
        # ------------------------------------------------

        earth = self._create_earth_mesh(
            radius=self.earth_radius,
            longitude_resolution=360,
            latitude_resolution=180,
        )

        earth_texture = pv.read_texture(earth_texture_path)
        earth_texture.repeat = False

        self.earth_actor = self.plotter.add_mesh(
            earth,
            texture=earth_texture,
            smooth_shading=True,
        )

        # ------------------------------------------------
        # SATELLITES
        # ------------------------------------------------

        self.object_actors = []

        self.object_colors = [
            "silver",
            "orange",
            "lime",
            "cyan",
            "magenta",
            "yellow",
            "white",
            "pink",
            "gold",
            "lightgreen",
        ]

        # Load STL once, then create a separate mesh for each object.
        satellite_template = pv.read(SATELLITE_STL_PATH)

        for i, state in enumerate(states):

            state = np.asarray(state, dtype=float)

            if state.shape != (6,):
                raise ValueError(
                    f"Object {i + 1} must have a six-element state."
                )

            if not np.all(np.isfinite(state)):
                raise ValueError(
                    f"Object {i + 1} contains invalid values."
                )

            position = state[:3]

            color = self.object_colors[
                i % len(self.object_colors)
            ]

            # Independent copy for each satellite.
            spacecraft = satellite_template.copy(deep=True)

            # Apply visual scale.
            spacecraft.scale(
                SATELLITE_SCALE,
                inplace=True,
            )

            # Center the model around its local origin.
            spacecraft.translate(
                -np.asarray(spacecraft.center),
                inplace=True,
            )

            actor = self.plotter.add_mesh(
                spacecraft,
                color=color,
                smooth_shading=True,
            )

            actor.SetPosition(*position)

            self.object_actors.append(actor)

        # ------------------------------------------------
        # CAMERA
        # ------------------------------------------------

        self.plotter.camera_position = "iso"
        self.plotter.reset_camera()

        self.last_spin_time = 0.0
        self.last_earth_time = 0.0

    # ====================================================
    # UPDATE
    # ====================================================

    def update(
        self,
        states,
        elapsed_time=None,
        render=True,
        freeze=False,
    ):

        if len(states) != self.num_objects:
            raise ValueError(
                f"Expected {self.num_objects} states, "
                f"received {len(states)}."
            )

        if elapsed_time is not None:

            elapsed_time = float(elapsed_time)

            if not np.isfinite(elapsed_time):
                raise ValueError("elapsed_time must be finite.")

        if not freeze:

            for i, state in enumerate(states):

                state = np.asarray(state, dtype=float)

                if state.shape != (6,):
                    raise ValueError(
                        f"Object {i + 1} must have a six-element state."
                    )

                if not np.all(np.isfinite(state)):
                    raise ValueError(
                        f"Object {i + 1} contains invalid values."
                    )

                position = state[:3]

                self.object_actors[i].SetPosition(*position)

            if elapsed_time is not None:

                # ----------------------------------------
                # SATELLITE SPIN
                # ----------------------------------------

                if self.satellite_spin:

                    spin_time = min(
                        max(elapsed_time, 0.0),
                        self.spin_duration,
                    )

                    delta_time = spin_time - self.last_spin_time

                    if delta_time > 0:

                        rotation = (
                            self.SIDEREAL_RATE * delta_time
                        )

                        for actor in self.object_actors:
                            actor.RotateZ(rotation)

                        self.last_spin_time = spin_time

                # ----------------------------------------
                # EARTH ROTATION
                # ----------------------------------------

                if self.earth_spin:

                    earth_delta = (
                        elapsed_time - self.last_earth_time
                    )

                    if earth_delta > 0:

                        earth_rotation = (
                            self.SIDEREAL_RATE * earth_delta
                        )

                        self.earth_actor.RotateZ(earth_rotation)

                        self.last_earth_time = elapsed_time

        if render:
            self.plotter.render()

    # ====================================================
    # DISPLAY
    # ====================================================

    def show(self):

        self.plotter.show(
            interactive=True,
            interactive_update=True,
            auto_close=False,
        )

    def process_events(self):
        self.plotter.update()

    def close(self):
        self.plotter.close()