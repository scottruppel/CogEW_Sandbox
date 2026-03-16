"""
ENU (East-North-Up) coordinate transforms for 3D scene geometry.

All positions in the sandbox are ENU meters relative to the scene origin.
Key function: compute relative bearing, elevation, and range from a platform
to an emitter, accounting for the platform's heading.
"""
import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np

logger = logging.getLogger("cogew_sandbox.coordinate")


@dataclass
class Position3D:
    """Position in ENU coordinates (meters)."""
    east: float
    north: float
    up: float

    def as_array(self) -> np.ndarray:
        return np.array([self.east, self.north, self.up])

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "Position3D":
        return cls(east=float(arr[0]), north=float(arr[1]), up=float(arr[2]))

    def range_to(self, other: "Position3D") -> float:
        return float(np.linalg.norm(self.as_array() - other.as_array()))


def relative_bearing_elevation_range(
    platform_pos: Position3D,
    platform_heading_rad: float,
    target_pos: Position3D,
) -> Tuple[float, float, float]:
    """
    Compute bearing (theta), elevation (phi), and slant range from a platform
    to a target, in the platform's body frame.

    Platform heading is measured clockwise from North (standard navigation).
    Returns:
        theta: azimuth in body frame, radians. 0 = boresight (ahead),
               positive = right, negative = left. Clipped to [-pi, pi].
        phi:   elevation angle, radians. Positive = above horizon.
        range_m: slant range in meters.
    """
    delta = target_pos.as_array() - platform_pos.as_array()
    range_m = float(np.linalg.norm(delta))
    if range_m < 1e-6:
        return 0.0, 0.0, 0.0

    delta_east, delta_north, delta_up = delta

    # Ground-plane azimuth from North (clockwise positive)
    az_world = np.arctan2(delta_east, delta_north)  # atan2(E, N)

    # Body-frame azimuth: subtract platform heading
    theta = az_world - platform_heading_rad
    # Wrap to [-pi, pi]
    theta = (theta + np.pi) % (2 * np.pi) - np.pi

    # Elevation: angle above/below horizontal
    ground_range = np.sqrt(delta_east**2 + delta_north**2)
    phi = np.arctan2(delta_up, ground_range)

    return float(theta), float(phi), range_m


def heading_from_velocity(vel_east: float, vel_north: float) -> float:
    """Compute heading (rad, CW from North) from velocity components."""
    return float(np.arctan2(vel_east, vel_north))


def enu_from_list(coords: list) -> Position3D:
    """Create Position3D from [east, north, up] list (e.g. from YAML config)."""
    return Position3D(east=coords[0], north=coords[1], up=coords[2])


def rotation_matrix_heading(heading_rad: float) -> np.ndarray:
    """
    2D rotation matrix for heading (CW from North).
    Transforms world-frame [E, N] to body-frame [right, forward].
    """
    c = np.cos(heading_rad)
    s = np.sin(heading_rad)
    return np.array([
        [c, -s],
        [s,  c],
    ])
