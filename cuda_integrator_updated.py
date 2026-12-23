from datetime import datetime, timedelta, timezone

import numpy as np
import torch
import satkit as sk


# ============================================================
# GLOBAL CONSTANTS
# ============================================================

EARTH_RADIUS = 6378.1366       # km
EARTH_MU = 398600.435507        # km^3/s^2
EARTH_J2 = 1.08262668e-3

OMEGA_EARTH = (0.0, 0.0, 7.2921159e-5)

WGS84_A = 6378.137
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

# Largest (half-steps x distinct epochs) held in the lookup tables at once
MAX_TABLE_ENTRIES = 1_000_000


# ============================================================
# DATE UTILITIES
# ============================================================

def normalize_date(date):

    if date.tzinfo is not None:
        return date.astimezone(
            timezone.utc
        ).replace(tzinfo=None)

    return date


def normalize_epochs(epoch, count):

    # One epoch shared by everything, or one epoch per satellite
    if isinstance(epoch, (list, tuple)):

        if len(epoch) != count:
            raise ValueError(
                "epoch must be a single datetime or one per satellite."
            )

        return [normalize_date(date) for date in epoch]

    return [normalize_date(epoch)] * count


# ============================================================
# ATMOSPHERE MODEL
# ============================================================

class AtmosphereModel:

    """
    Four-dimensional atmospheric density lookup model.

    Dimensions:
        time
        longitude
        latitude
        altitude

    Density is stored as natural logarithm of density.

    All interpolation calculations run on the selected
    PyTorch device (CUDA by default).
    """

    def __init__(
        self,
        atmosphere_file="lookup.npz",
        device="cuda",
        dtype=torch.float64,
        t_start="2025-12-31T16:35:00"
    ):

        self.device = torch.device(device)
        self.dtype = dtype

        if (
            self.device.type == "cuda"
            and not torch.cuda.is_available()
        ):
            raise RuntimeError(
                "CUDA requested but unavailable."
            )

        # Normalize epoch to timezone-naive UTC
        if isinstance(t_start, str):
            t_start = datetime.fromisoformat(
                t_start.replace("Z", "+00:00")
            )

        self.t_start = normalize_date(t_start)

        # Load atmospheric lookup table
        with np.load(atmosphere_file) as archive:

            ln_rho = archive["ln_rho_grid"]
            time_secs = archive["time_secs"]
            lons = archive["lons"]
            lats = archive["lats"]
            alts = archive["alts"]

        # Validate lookup dimensions
        expected_shape = (
            len(time_secs),
            len(lons),
            len(lats),
            len(alts)
        )

        if ln_rho.shape != expected_shape:
            raise ValueError(
                f"Atmosphere grid shape {ln_rho.shape} "
                f"does not match expected {expected_shape}."
            )

        # Grid dimensions required by flattened indexing
        self.ntime = len(time_secs)
        self.nlon = len(lons)
        self.nlat = len(lats)
        self.nalt = len(alts)

        # Convert arrays to device tensors
        self.ln_rho_grid = torch.as_tensor(
            ln_rho,
            dtype=dtype,
            device=self.device
        )

        self.time_secs = torch.as_tensor(
            time_secs,
            dtype=dtype,
            device=self.device
        )

        self.lons = torch.as_tensor(
            lons,
            dtype=dtype,
            device=self.device
        )

        self.lats = torch.as_tensor(
            lats,
            dtype=dtype,
            device=self.device
        )

        self.alts = torch.as_tensor(
            alts,
            dtype=dtype,
            device=self.device
        )

        # Flatten density grid for indexed interpolation
        self.ln_rho_flat = self.ln_rho_grid.reshape(-1)

        print(
            "Atmosphere model loaded. "
            f"Grid shape: {tuple(self.ln_rho_grid.shape)} "
            f"Device: {self.device}"
        )

    # --------------------------------------------------------
    # LINEAR INTERPOLATION
    # --------------------------------------------------------

    @staticmethod
    def lerp(a, b, weight):

        return a + (b - a) * weight

    # --------------------------------------------------------
    # FIND GRID INDICES
    # --------------------------------------------------------

    def get_indices(self, grid, values):

        i0 = torch.searchsorted(
            grid,
            values.contiguous(),
            right=True
        ) - 1

        i0 = torch.clamp(
            i0,
            0,
            len(grid) - 2
        )

        i1 = i0 + 1

        denominator = grid[i1] - grid[i0]

        weight = (
            (values - grid[i0]) / denominator
        )

        weight = torch.clamp(
            weight,
            0.0,
            1.0
        )

        return i0, i1, weight

    # --------------------------------------------------------
    # FLAT GRID INDEX
    # --------------------------------------------------------

    def get_value(
        self,
        it,
        ilon,
        ilat,
        ialt
    ):

        index = (
            (
                (
                    it * self.nlon + ilon
                ) * self.nlat + ilat
            ) * self.nalt + ialt
        )

        return self.ln_rho_flat[index]

    # --------------------------------------------------------
    # FOUR-DIMENSIONAL INTERPOLATION
    # --------------------------------------------------------

    def interpolate_density(
        self,
        lon,
        lat,
        alt,
        it0,
        it1,
        wt
    ):

        # Normalize longitude to [-180, 180)

        lon = torch.remainder(
            lon + 180.0,
            360.0
        ) - 180.0

        # Get interpolation indices and weights

        ilon0, ilon1, wlon = self.get_indices(
            self.lons,
            lon
        )

        ilat0, ilat1, wlat = self.get_indices(
            self.lats,
            lat
        )

        ialt0, ialt1, walt = self.get_indices(
            self.alts,
            alt
        )

        # Read all 16 corners of the interpolation cell

        # Time 0, longitude 0

        c0000 = self.get_value(
            it0, ilon0, ilat0, ialt0
        )

        c0001 = self.get_value(
            it0, ilon0, ilat0, ialt1
        )

        c0010 = self.get_value(
            it0, ilon0, ilat1, ialt0
        )

        c0011 = self.get_value(
            it0, ilon0, ilat1, ialt1
        )

        # Time 0, longitude 1

        c0100 = self.get_value(
            it0, ilon1, ilat0, ialt0
        )

        c0101 = self.get_value(
            it0, ilon1, ilat0, ialt1
        )

        c0110 = self.get_value(
            it0, ilon1, ilat1, ialt0
        )

        c0111 = self.get_value(
            it0, ilon1, ilat1, ialt1
        )

        # Time 1, longitude 0

        c1000 = self.get_value(
            it1, ilon0, ilat0, ialt0
        )

        c1001 = self.get_value(
            it1, ilon0, ilat0, ialt1
        )

        c1010 = self.get_value(
            it1, ilon0, ilat1, ialt0
        )

        c1011 = self.get_value(
            it1, ilon0, ilat1, ialt1
        )

        # Time 1, longitude 1

        c1100 = self.get_value(
            it1, ilon1, ilat0, ialt0
        )

        c1101 = self.get_value(
            it1, ilon1, ilat0, ialt1
        )

        c1110 = self.get_value(
            it1, ilon1, ilat1, ialt0
        )

        c1111 = self.get_value(
            it1, ilon1, ilat1, ialt1
        )

        # ----------------------------------------------------
        # Interpolate altitude
        # ----------------------------------------------------

        a000 = self.lerp(c0000, c0001, walt)
        a001 = self.lerp(c0010, c0011, walt)

        a010 = self.lerp(c0100, c0101, walt)
        a011 = self.lerp(c0110, c0111, walt)

        a100 = self.lerp(c1000, c1001, walt)
        a101 = self.lerp(c1010, c1011, walt)

        a110 = self.lerp(c1100, c1101, walt)
        a111 = self.lerp(c1110, c1111, walt)

        # ----------------------------------------------------
        # Interpolate latitude
        # ----------------------------------------------------

        b00 = self.lerp(a000, a001, wlat)
        b01 = self.lerp(a010, a011, wlat)

        b10 = self.lerp(a100, a101, wlat)
        b11 = self.lerp(a110, a111, wlat)

        # ----------------------------------------------------
        # Interpolate longitude
        # ----------------------------------------------------

        c0 = self.lerp(b00, b01, wlon)
        c1 = self.lerp(b10, b11, wlon)

        # ----------------------------------------------------
        # Interpolate time
        # ----------------------------------------------------

        ln_density = self.lerp(
            c0,
            c1,
            wt
        )

        # Convert log density to kg/m^3

        return torch.exp(ln_density)


# ============================================================
# SATELLITE PROPAGATOR
# ============================================================

class SatellitePropagator:

    """
    Batched satellite orbit propagator.

    Position units: km
    Velocity units: km/s
    Acceleration units: km/s^2

    Satellite states and numerical outputs are PyTorch tensors on the selected device.

    Supports:
        - Multiple satellites
        - One shared epoch or one epoch per satellite
        - SGP4 initialization
        - Two-body gravity
        - J2 perturbations
        - Atmospheric drag
        - RK4 integration
    """

    MU = EARTH_MU
    J2 = EARTH_J2
    R_EARTH = EARTH_RADIUS

    def __init__(
        self,
        positions,
        velocities,
        epoch,
        atmosphere,
        device="cuda",
        dtype=torch.float64,
        ball_coeff=2.0,
    ):

        self.device = torch.device(device)
        self.dtype = dtype

        if (
            self.device.type == "cuda"
            and not torch.cuda.is_available()
        ):
            raise RuntimeError("CUDA is unavailable.")

        if self.device != atmosphere.device:
            raise ValueError(
                "Atmosphere and propagator must use the same device."
            )

        self.atmosphere = atmosphere

        # Cartesian state inputs must already be PyTorch tensors.
        if not isinstance(positions, torch.Tensor):
            raise TypeError("positions must be a PyTorch tensor.")
        if not isinstance(velocities, torch.Tensor):
            raise TypeError("velocities must be a PyTorch tensor.")

        self.r_sat = positions.to(
            device=self.device, dtype=dtype
        ).reshape(-1, 3).contiguous()

        self.v_sat = velocities.to(
            device=self.device, dtype=dtype
        ).reshape(-1, 3).contiguous()

        if self.r_sat.shape != self.v_sat.shape:
            raise ValueError(
                "Position and velocity dimensions do not match."
            )

        self.num_satellites = self.r_sat.shape[0]

        # Simulation time

        self.shared_epoch = not isinstance(epoch, (list, tuple))
        self.epochs = normalize_epochs(epoch, self.num_satellites)
        self.time_elapsed = 0.0

        # Satellites with the same epoch share one column of the tables
        unique_epochs = list(dict.fromkeys(self.epochs))
        column = {date: i for i, date in enumerate(unique_epochs)}
        self.num_epochs = len(unique_epochs)

        self.epoch_index = torch.tensor(
            [column[date] for date in self.epochs],
            dtype=torch.long,
            device=self.device
        )

        self.unix_epochs = torch.tensor(
            [
                d.replace(tzinfo=timezone.utc).timestamp()
                for d in unique_epochs
            ],
            dtype=dtype,
            device=self.device
        )

        self.atmosphere_offsets = torch.tensor(
            [
                (d - atmosphere.t_start).total_seconds()
                for d in unique_epochs
            ],
            dtype=dtype,
            device=self.device
        )

        # Spacecraft properties: scalar or one value per satellite.
        self.ball_coeff = torch.as_tensor(
            ball_coeff,
            dtype=dtype,
            device=self.device
        )

        if self.ball_coeff.ndim == 0:
            self.ball_coeff = self.ball_coeff.reshape(1, 1)

        elif self.ball_coeff.ndim == 1:
            self.ball_coeff = self.ball_coeff.reshape(-1, 1)

        elif self.ball_coeff.ndim != 2 or self.ball_coeff.shape[1] != 1:
            raise ValueError(
                "ball_coeff must be scalar or shape (N,) / (N, 1)."
            )

        if self.ball_coeff.shape[0] not in (1, self.num_satellites):
            raise ValueError(
                "ball_coeff must contain one value or one per satellite."
            )

        # GPU constants

        self.mu = torch.tensor(
            self.MU,
            dtype=dtype,
            device=self.device
        )

        self.j2 = torch.tensor(
            self.J2,
            dtype=dtype,
            device=self.device
        )

        self.earth_radius = torch.tensor(
            self.R_EARTH,
            dtype=dtype,
            device=self.device
        )

        self.omega = torch.tensor(
            OMEGA_EARTH,
            dtype=dtype,
            device=self.device
        )

        # Per-block lookup tables
        self._R_table = None
        self._it0 = None
        self._it1 = None
        self._wt = None

        print("--------------------------------")
        print("SATELLITE PROPAGATOR INITIALIZED")
        print("--------------------------------")
        print("Satellites:", self.num_satellites)
        print("Device:", self.device)

        if self.num_epochs == 1:
            print("Epoch:", unique_epochs[0])
        else:
            print(
                f"Epochs: {self.num_epochs} distinct, "
                f"{min(unique_epochs)} to {max(unique_epochs)}"
            )

        print("Data type:", self.dtype)

    # --------------------------------------------------------
    # CURRENT DATE(S)
    # --------------------------------------------------------

    @property
    def date(self):

        elapsed = timedelta(seconds=self.time_elapsed)

        if self.shared_epoch:
            return self.epochs[0] + elapsed

        return [
            epoch + elapsed
            for epoch in self.epochs
        ]

    # --------------------------------------------------------
    # INITIALIZE FROM ORBITAL ELEMENTS USING SGP4
    # --------------------------------------------------------

    @classmethod
    def from_elements(
        cls,
        elements,
        epoch,
        atmosphere,
        initialization="sgp4",
        device="cuda",
        dtype=torch.float64,
        **kwargs
    ):

        elements = list(elements)
        epochs = normalize_epochs(epoch, len(elements))

        positions = []
        velocities = []

        if initialization == "sgp4":

            for element, element_epoch in zip(elements, epochs):

                t_epoch = sk.time(element_epoch.isoformat())

                omm = {
                    "EPOCH": element_epoch.isoformat(),

                    "MEAN_MOTION": float(
                        element["mean_motion"]
                    ),

                    "ECCENTRICITY": float(
                        element["eccentricity"]
                    ),

                    "INCLINATION": float(
                        element["inclination"]
                    ),

                    "RA_OF_ASC_NODE": float(
                        element["raan"]
                    ),

                    "ARG_OF_PERICENTER": float(
                        element.get("argp", 0.0)
                    ),

                    "MEAN_ANOMALY": float(
                        element["mean_anomaly"]
                    ),

                    "BSTAR": float(
                        element["bstar"]
                    )
                }

                # SGP4 state in TEME

                pos_teme, vel_teme = sk.sgp4(
                    omm,
                    t_epoch
                )

                # TEME -> GCRF

                rotation = sk.frametransform.rotation(
                    sk.frame.TEME,
                    sk.frame.GCRF,
                    t_epoch
                )

                pos_gcrf = rotation * pos_teme
                vel_gcrf = rotation * vel_teme

                # Convert meters to kilometers
                # Convert meters/second to kilometers/second

                positions.append(
                    torch.as_tensor(
                        np.asarray(pos_gcrf).copy(),
                        dtype=dtype,
                        device=device
                    ) / 1000.0
                )

                velocities.append(
                    torch.as_tensor(
                        np.asarray(vel_gcrf).copy(),
                        dtype=dtype,
                        device=device
                    ) / 1000.0
                )

        elif initialization == "keplerian":

            for element in elements:

                # SatKit Keplerian elements are osculating.
                # a is in meters; all angles are in radians.

                kep = sk.kepler(
                    float(element["a"]),
                    float(element["eccentricity"]),
                    float(element["inclination"]),
                    float(element["raan"]),
                    float(element["argp"]),
                    float(element["true_anomaly"])
                )

                # Osculating Keplerian elements -> GCRF Cartesian state

                pos_gcrf, vel_gcrf = kep.to_pv()

                # Convert meters to kilometers
                # Convert meters/second to kilometers/second

                positions.append(
                    torch.as_tensor(
                        np.asarray(pos_gcrf).copy(),
                        dtype=dtype,
                        device=device
                    ) / 1000.0
                )

                velocities.append(
                    torch.as_tensor(
                        np.asarray(vel_gcrf).copy(),
                        dtype=dtype,
                        device=device
                    ) / 1000.0
                )

        else:
            raise ValueError(
                "initialization must be 'sgp4' or 'keplerian'."
            )

        positions = torch.stack(
            positions,
            dim=0
        ).to(device=device, dtype=dtype)

        velocities = torch.stack(
            velocities,
            dim=0
        ).to(device=device, dtype=dtype)

        return cls(
            positions=positions,
            velocities=velocities,
            epoch=epoch,
            atmosphere=atmosphere,
            device=device,
            dtype=dtype,
            **kwargs
        )

    # --------------------------------------------------------
    # GCRF TO ITRF ROTATION MATRIX
    # --------------------------------------------------------

    @staticmethod
    def _gcrf_to_itrf_from_jd(jd):

        T = (jd - 2451545.0) / 36525.0

        arcsec2rad = torch.as_tensor(
            torch.pi / (180.0 * 3600.0),
            dtype=jd.dtype,
            device=jd.device
        )

        zeta = (
            2306.2181*T
            + 0.30188*T**2
            + 0.017998*T**3
        ) * arcsec2rad

        z = (
            2306.2181*T
            + 1.09468*T**2
            + 0.018203*T**3
        ) * arcsec2rad

        theta = (
            2004.3109*T
            - 0.42665*T**2
            - 0.041833*T**3
        ) * arcsec2rad

        cz, sz = torch.cos(-zeta), torch.sin(-zeta)
        ct, st = torch.cos(theta), torch.sin(theta)
        cZ, sZ = torch.cos(-z), torch.sin(-z)

        P = torch.stack((
            torch.stack((cZ*ct*cz - sZ*sz, -cZ*ct*sz - sZ*cz, -cZ*st), dim=-1),
            torch.stack((sZ*ct*cz + cZ*sz, -sZ*ct*sz + cZ*cz, -sZ*st), dim=-1),
            torch.stack((st*cz, -st*sz, ct), dim=-1),
        ), dim=-2)

        omega = torch.deg2rad(
            torch.remainder(
                125.04452 - 1934.136261*T,
                360.0
            )
        )

        L_sun = torch.deg2rad(
            torch.remainder(
                280.4665 + 36000.7698*T,
                360.0
            )
        )

        L_mon = torch.deg2rad(
            torch.remainder(
                218.3165 + 481267.8813*T,
                360.0
            )
        )

        dpsi = (
            -17.20*torch.sin(omega)
            - 1.32*torch.sin(2.0*L_sun)
            - 0.23*torch.sin(2.0*L_mon)
            + 0.21*torch.sin(2.0*omega)
        ) * arcsec2rad

        deps = (
            9.20*torch.cos(omega)
            + 0.57*torch.cos(2.0*L_sun)
            + 0.10*torch.cos(2.0*L_mon)
            - 0.09*torch.cos(2.0*omega)
        ) * arcsec2rad

        eps0 = (
            84381.448
            - 46.8150*T
            - 0.00059*T**2
            + 0.001813*T**3
        ) * arcsec2rad

        eps = eps0 + deps

        ce0, se0 = torch.cos(eps0), torch.sin(eps0)
        ce, se = torch.cos(-eps), torch.sin(-eps)
        cp, sp = torch.cos(-dpsi), torch.sin(-dpsi)

        zero = torch.zeros_like(jd)
        one = torch.ones_like(jd)

        Rx_e0 = torch.stack((
            torch.stack((one, zero, zero), dim=-1),
            torch.stack((zero, ce0, se0), dim=-1),
            torch.stack((zero, -se0, ce0), dim=-1),
        ), dim=-2)

        Rz_dp = torch.stack((
            torch.stack((cp, sp, zero), dim=-1),
            torch.stack((-sp, cp, zero), dim=-1),
            torch.stack((zero, zero, one), dim=-1),
        ), dim=-2)

        Rx_e = torch.stack((
            torch.stack((one, zero, zero), dim=-1),
            torch.stack((zero, ce, se), dim=-1),
            torch.stack((zero, -se, ce), dim=-1),
        ), dim=-2)

        N = Rx_e @ Rz_dp @ Rx_e0

        d = jd - 2451545.0

        gmst_deg = torch.remainder(
            280.46061837
            + 360.98564736629*d
            + 0.000387933*T**2,
            360.0
        )

        gmst = torch.deg2rad(gmst_deg)
        gast = gmst + dpsi * torch.cos(eps)

        cg, sg = torch.cos(gast), torch.sin(gast)

        Rz_gast = torch.stack((
            torch.stack((cg, sg, zero), dim=-1),
            torch.stack((-sg, cg, zero), dim=-1),
            torch.stack((zero, zero, one), dim=-1),
        ), dim=-2)

        return Rz_gast @ N @ P

    @staticmethod
    def gcrf_to_itrf_matrix(
        date,
        device="cpu",
        dtype=torch.float64
    ):

        date = normalize_date(date)

        unix_seconds = torch.tensor(
            date.replace(tzinfo=timezone.utc).timestamp(),
            dtype=dtype,
            device=device
        )

        jd = unix_seconds / 86400.0 + 2440587.5

        return SatellitePropagator._gcrf_to_itrf_from_jd(jd)

    # --------------------------------------------------------
    # BUILD TIME-DEPENDENT TABLES
    # --------------------------------------------------------

    def build_tables(self, steps, dt):

        n_half = 2 * steps + 1

        offsets = torch.arange(
            n_half,
            dtype=self.dtype,
            device=self.device
        ) * (0.5 * dt) + self.time_elapsed

        offsets = offsets.unsqueeze(1)

        # Tables have shape (n_half, num_epochs, ...)
        jd = (
            self.unix_epochs + offsets
        ) / 86400.0 + 2440587.5

        self._R_table = self._gcrf_to_itrf_from_jd(jd)

        t_sec = self.atmosphere_offsets + offsets

        self._it0, self._it1, self._wt = self.atmosphere.get_indices(
            self.atmosphere.time_secs,
            t_sec
        )

    def free_tables(self):

        self._R_table = None
        self._it0 = None
        self._it1 = None
        self._wt = None

    # --------------------------------------------------------
    # PICK EACH SATELLITE'S ENTRY FROM A TABLE ROW
    # --------------------------------------------------------

    def per_satellite(self, row):

        if self.num_epochs == 1:
            return row

        return row[self.epoch_index]

    # --------------------------------------------------------
    # TWO-BODY GRAVITY
    # --------------------------------------------------------

    def two_body(self, r):

        radius = torch.linalg.vector_norm(
            r,
            dim=1,
            keepdim=True
        )

        acceleration = (
            -self.mu * r / radius**3
        )

        return acceleration

    # --------------------------------------------------------
    # J2 PERTURBATION
    # --------------------------------------------------------

    def j2_acceleration(self, r, R):

        r_itrf = (R @ r.unsqueeze(2)).squeeze(2)

        x = r_itrf[:, 0]
        y = r_itrf[:, 1]
        z = r_itrf[:, 2]

        radius = torch.linalg.vector_norm(
            r_itrf,
            dim=1
        )

        ratio = z**2 / radius**2

        constant = (
            -3.0
            * self.j2
            * self.mu
            * self.earth_radius**2
        ) / (2.0 * radius**5)

        ax = constant * x * (
            1.0 - 5.0 * ratio
        )

        ay = constant * y * (
            1.0 - 5.0 * ratio
        )

        az = constant * z * (
            3.0 - 5.0 * ratio
        )

        acceleration_itrf = torch.stack(
            [ax, ay, az],
            dim=1
        )

        acceleration_gcrf = (
            acceleration_itrf.unsqueeze(1) @ R
        ).squeeze(1)

        return acceleration_gcrf

    # --------------------------------------------------------
    # ECEF / ITRF TO GEODETIC COORDINATES
    # --------------------------------------------------------

    def ecef_to_geodetic(self, position_itrf):

        x = position_itrf[:, 0]
        y = position_itrf[:, 1]
        z = position_itrf[:, 2]

        lon = torch.atan2(y, x)

        p = torch.sqrt(
            x**2 + y**2
        )

        lat = torch.atan2(
            z,
            p * (1.0 - WGS84_E2)
        )

        # Iterative geodetic latitude solution

        for _ in range(7):

            sin_lat = torch.sin(lat)

            N = WGS84_A / torch.sqrt(
                1.0 - WGS84_E2 * sin_lat**2
            )

            alt = (
                p * torch.cos(lat)
                + z * torch.sin(lat)
                - N * (
                    1.0 - WGS84_E2 * sin_lat**2
                )
            )

            denominator = (
                1.0
                - WGS84_E2 * N / (N + alt)
            )

            lat = torch.atan2(
                z,
                p * denominator
            )

        # Final altitude

        sin_lat = torch.sin(lat)

        N = WGS84_A / torch.sqrt(
            1.0 - WGS84_E2 * sin_lat**2
        )

        alt = (
            p * torch.cos(lat)
            + z * torch.sin(lat)
            - N * (
                1.0 - WGS84_E2 * sin_lat**2
            )
        )

        lat = torch.rad2deg(lat)
        lon = torch.rad2deg(lon)

        return lat, lon, alt

    # --------------------------------------------------------
    # ATMOSPHERIC DRAG
    # --------------------------------------------------------

    def atmospheric_drag(
        self,
        r,
        v,
        k,
        R
    ):

        # Convert satellite position to ITRF

        r_itrf = (R @ r.unsqueeze(2)).squeeze(2)

        # Get geodetic coordinates

        lat, lon, alt = self.ecef_to_geodetic(
            r_itrf
        )

        # Atmospheric density in kg/m^3

        density = self.atmosphere.interpolate_density(
            lon,
            lat,
            alt,
            self.per_satellite(self._it0[k]),
            self.per_satellite(self._it1[k]),
            self.per_satellite(self._wt[k])
        )

        # Set density to zero above 1000 km.
        # Density remains shape (N,) for broadcasting below.

        density = torch.where(
            alt <= 1000.0,
            density,
            torch.zeros_like(density)
        )

        # Atmospheric rotational velocity
        # v_relative = v_satellite - omega x r

        v_rel = v - torch.linalg.cross(
            self.omega.expand_as(r),
            r,
            dim=1
        )

        speed = torch.linalg.vector_norm(
            v_rel,
            dim=1,
            keepdim=True
        )

        # Drag equation
        #
        # Position: km
        # Velocity: km/s
        # Density: kg/m^3
        #
        # Convert velocity to m/s before calculating drag.
        # Convert acceleration back to km/s^2 afterwards.

        drag = (
            -0.5
            * density.unsqueeze(1)
            * self.ball_coeff
            * (speed * 1000.0)
            * (v_rel * 1000.0)
        )

        return drag / 1000.0

    # --------------------------------------------------------
    # TOTAL ACCELERATION
    # --------------------------------------------------------

    def acceleration(
        self,
        r,
        v,
        k
    ):

        R = self.per_satellite(self._R_table[k])

        # Two-body gravity

        a_2body = self.two_body(r)

        # J2 perturbation

        a_j2 = self.j2_acceleration(
            r,
            R
        )

        # Atmospheric drag

        a_drag = self.atmospheric_drag(
            r,
            v,
            k,
            R
        )

        return (
            a_2body
            + a_j2
            + a_drag
        )

    # --------------------------------------------------------
    # RK4 INTEGRATION
    # --------------------------------------------------------

    def rk4(self, dt, j):

        r = self.r_sat
        v = self.v_sat

        # Table indices for this step: t, t + dt/2, t + dt

        k0 = 2 * j
        k_mid = 2 * j + 1
        k1 = 2 * j + 2

        half_dt = 0.5 * dt

        # K1

        k1_r = v

        k1_v = self.acceleration(
            r,
            v,
            k0
        )

        # K2

        r2 = r + half_dt * k1_r
        v2 = v + half_dt * k1_v

        k2_r = v2

        k2_v = self.acceleration(
            r2,
            v2,
            k_mid
        )

        # K3

        r3 = r + half_dt * k2_r
        v3 = v + half_dt * k2_v

        k3_r = v3

        k3_v = self.acceleration(
            r3,
            v3,
            k_mid
        )

        # K4

        r4 = r + dt * k3_r
        v4 = v + dt * k3_v

        k4_r = v4

        k4_v = self.acceleration(
            r4,
            v4,
            k1
        )

        # Combine RK4 slopes

        self.r_sat = r + (dt / 6.0) * (
            k1_r
            + 2.0 * k2_r
            + 2.0 * k3_r
            + k4_r
        )

        self.v_sat = v + (dt / 6.0) * (
            k1_v
            + 2.0 * k2_v
            + 2.0 * k3_v
            + k4_v
        )

        # Update simulation time

        self.time_elapsed += dt

        return self.r_sat, self.v_sat

    # --------------------------------------------------------
    # PROPAGATE MULTIPLE SATELLITES
    # --------------------------------------------------------

    @torch.no_grad()
    def propagate(
        self,
        steps,
        dt=1.0,
        save_every=None,
        print_every=None
    ):

        history = []

        # Tables are built in blocks so many distinct epochs fit in memory

        block = max(
            1,
            (MAX_TABLE_ENTRIES // self.num_epochs - 1) // 2
        )

        try:

            for step in range(steps):

                if step % block == 0:
                    self.build_tables(
                        min(block, steps - step),
                        dt
                    )

                self.rk4(
                    dt,
                    step % block
                )

                # Save satellite states

                if (
                    save_every is not None
                    and save_every > 0
                    and step % save_every == 0
                ):

                    history.append({

                        "time": self.date,

                        "position": self.r_sat.detach().clone(),
                        "velocity": self.v_sat.detach().clone()

                    })

                # Print simulation progress

                if (
                    print_every is not None
                    and print_every > 0
                    and (step + 1) % print_every == 0
                ):

                    altitudes = self.get_altitudes()

                    min_alt = altitudes.min()
                    median_alt = torch.quantile(altitudes, 0.5)
                    mean_alt = altitudes.mean()
                    max_alt = altitudes.max()

                    print(
                        f"Step {step + 1:5d}/{steps} | "
                        f"Min: {min_alt.item():12.2f} km | "
                        f"Median: {median_alt.item():12.2f} km | "
                        f"Mean: {mean_alt.item():12.2f} km | "
                        f"Max: {max_alt.item():14.2f} km"
                    )

        finally:

            self.free_tables()

        return history

    # --------------------------------------------------------
    # GET POSITIONS
    # --------------------------------------------------------

    def get_positions(self, indices=None):

        if indices is None:
            return self.r_sat.detach().clone()

        if isinstance(indices, int):
            return self.r_sat[indices].detach().clone()

        return self.r_sat[indices].detach().clone()

    # --------------------------------------------------------
    # GET VELOCITIES
    # --------------------------------------------------------

    def get_velocities(self, indices=None):

        if indices is None:
            return self.v_sat.detach().clone()

        if isinstance(indices, int):
            return self.v_sat[indices].detach().clone()

        return self.v_sat[indices].detach().clone()

    # --------------------------------------------------------
    # GET ALTITUDES
    # --------------------------------------------------------

    def get_altitudes(self, indices=None):

        altitudes = (
            torch.linalg.vector_norm(
                self.r_sat,
                dim=1
            )
            - self.earth_radius
        )

        if indices is not None:
            altitudes = altitudes[indices]

        return altitudes.detach().clone()

    # --------------------------------------------------------
    # GET COMPLETE STATE
    # --------------------------------------------------------

    def get_state(self, indices=None):

        return {
            "date": self.date,
            "positions": self.get_positions(indices),
            "velocities": self.get_velocities(indices),
            "altitudes": self.get_altitudes(indices)
        }

    # --------------------------------------------------------
    # MOVE SIMULATION TO ANOTHER CUDA DEVICE
    # --------------------------------------------------------

    def get_device(self):

        return str(self.device)

    # --------------------------------------------------------
    # PRINT SATELLITE INFORMATION
    # --------------------------------------------------------

    def print_state(self):

        altitudes = self.get_altitudes()

        print("--------------------------------")
        print("SATELLITE STATE")
        print("--------------------------------")

        print("Date:", self.date)

        print("Satellites:", self.num_satellites)

        print("Device:", self.device)

        print("Mean altitude:", altitudes.mean(), "km")

        print("Minimum altitude:", altitudes.min(), "km")

        print("Maximum altitude:", altitudes.max(), "km")

        print("Positions (km):")

        print(self.get_positions())

        print("Velocities (km/s):")

        print(self.get_velocities())