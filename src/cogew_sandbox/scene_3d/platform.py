"""
Platform kinematics for 3D scene.

Supports fixed-wing aircraft (racetrack/circle orbits), drones (waypoint following),
and fixed ground stations. Each platform updates position/heading every sim tick.
"""
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import numpy as np

from .coordinate import Position3D, heading_from_velocity

logger = logging.getLogger("cogew_sandbox.platform")

KTS_TO_MPS = 0.514444  # knots to meters/second


class OrbitType(Enum):
    RACETRACK = "racetrack"
    CIRCLE = "circle"
    WAYPOINT = "waypoint"
    FIXED = "fixed"


@dataclass
class Platform:
    """
    Simulated platform with 3D position and kinematics.
    All positions in ENU meters, speeds in m/s internally.
    """
    platform_id: str
    position: Position3D
    heading_rad: float
    speed_mps: float
    altitude_m: float
    tier: str = "2"
    alive: bool = True

    # Orbit parameters
    orbit_type: OrbitType = OrbitType.FIXED
    orbit_center: Optional[Position3D] = None
    orbit_radius_m: float = 10000.0
    orbit_leg_length_m: float = 20000.0
    orbit_width_m: float = 5000.0

    # Waypoint parameters
    waypoints: List[Position3D] = field(default_factory=list)
    _waypoint_index: int = field(default=0, repr=False)

    # Racetrack state
    _orbit_phase: float = field(default=0.0, repr=False)
    _time_elapsed: float = field(default=0.0, repr=False)

    def update(self, dt_s: float) -> None:
        """Advance platform position by one time step."""
        if not self.alive:
            return

        self._time_elapsed += dt_s

        if self.orbit_type == OrbitType.FIXED:
            return
        elif self.orbit_type == OrbitType.RACETRACK:
            self._update_racetrack(dt_s)
        elif self.orbit_type == OrbitType.CIRCLE:
            self._update_circle(dt_s)
        elif self.orbit_type == OrbitType.WAYPOINT:
            self._update_waypoint(dt_s)

    def _update_racetrack(self, dt_s: float) -> None:
        """
        Racetrack orbit: two straight legs connected by semicircular turns.
        Pattern oriented along the heading at initialization.
        """
        if self.orbit_center is None:
            return

        distance = self.speed_mps * dt_s
        half_leg = self.orbit_leg_length_m / 2.0
        half_width = self.orbit_width_m / 2.0
        turn_radius = half_width

        # Total perimeter of racetrack
        perimeter = 2 * self.orbit_leg_length_m + 2 * np.pi * turn_radius

        self._orbit_phase += distance
        self._orbit_phase %= perimeter

        cx, cy = self.orbit_center.east, self.orbit_center.north

        phase = self._orbit_phase
        if phase < self.orbit_leg_length_m:
            # Northbound leg (right side)
            frac = phase / self.orbit_leg_length_m
            self.position.east = cx + half_width
            self.position.north = cy - half_leg + frac * self.orbit_leg_length_m
            self.heading_rad = 0.0  # North

        elif phase < self.orbit_leg_length_m + np.pi * turn_radius:
            # Top turn (semicircle from right to left)
            arc = phase - self.orbit_leg_length_m
            angle = arc / turn_radius  # 0 to pi
            self.position.east = cx + half_width * np.cos(angle)
            self.position.north = cy + half_leg + turn_radius * np.sin(angle)
            self.heading_rad = angle + np.pi / 2  # tangent

        elif phase < 2 * self.orbit_leg_length_m + np.pi * turn_radius:
            # Southbound leg (left side)
            frac = (phase - self.orbit_leg_length_m - np.pi * turn_radius) / self.orbit_leg_length_m
            self.position.east = cx - half_width
            self.position.north = cy + half_leg - frac * self.orbit_leg_length_m
            self.heading_rad = np.pi  # South

        else:
            # Bottom turn (semicircle from left to right)
            arc = phase - 2 * self.orbit_leg_length_m - np.pi * turn_radius
            angle = arc / turn_radius
            self.position.east = cx - half_width * np.cos(angle)
            self.position.north = cy - half_leg - turn_radius * np.sin(angle)
            self.heading_rad = angle + 3 * np.pi / 2

        # Normalize heading
        self.heading_rad = (self.heading_rad + np.pi) % (2 * np.pi) - np.pi

    def _update_circle(self, dt_s: float) -> None:
        """Circular orbit around center point."""
        if self.orbit_center is None:
            return

        angular_rate = self.speed_mps / self.orbit_radius_m
        self._orbit_phase += angular_rate * dt_s

        cx = self.orbit_center.east
        cy = self.orbit_center.north
        self.position.east = cx + self.orbit_radius_m * np.cos(self._orbit_phase)
        self.position.north = cy + self.orbit_radius_m * np.sin(self._orbit_phase)
        self.heading_rad = self._orbit_phase + np.pi / 2  # tangent to circle
        self.heading_rad = (self.heading_rad + np.pi) % (2 * np.pi) - np.pi

    def _update_waypoint(self, dt_s: float) -> None:
        """Follow waypoint sequence. Fly straight toward next waypoint."""
        if not self.waypoints or self._waypoint_index >= len(self.waypoints):
            return

        target = self.waypoints[self._waypoint_index]
        delta = target.as_array() - self.position.as_array()
        dist = float(np.linalg.norm(delta))

        if dist < self.speed_mps * dt_s:
            self.position = Position3D.from_array(target.as_array())
            self._waypoint_index += 1
            if self._waypoint_index >= len(self.waypoints):
                logger.info("Platform %s reached final waypoint", self.platform_id)
            return

        direction = delta / dist
        new_pos = self.position.as_array() + direction * self.speed_mps * dt_s
        self.position = Position3D.from_array(new_pos)
        self.heading_rad = heading_from_velocity(direction[0], direction[1])

    def destroy(self) -> None:
        """Mark platform as destroyed (for expendable node simulation)."""
        self.alive = False
        logger.info("Platform %s destroyed", self.platform_id)


def build_platform_from_config(cfg: dict) -> Platform:
    """Factory: build a Platform from scenario YAML platform entry."""
    enu = [float(x) for x in cfg["position_enu"]]
    pos = Position3D(east=enu[0], north=enu[1], up=enu[2])

    speed_mps = float(cfg.get("speed_kts", 0)) * KTS_TO_MPS
    heading_rad = np.radians(float(cfg.get("heading_deg", 0)))
    altitude = enu[2]

    ptype = cfg.get("type", "fixed")
    orbit_cfg = cfg.get("orbit", {})
    waypoints_cfg = cfg.get("waypoints", [])

    orbit_type = OrbitType.FIXED
    orbit_center = None
    waypoints = []

    if orbit_cfg:
        ot = orbit_cfg.get("type", "fixed")
        orbit_type = OrbitType(ot)
        if "center_enu" in orbit_cfg:
            c = [float(x) for x in orbit_cfg["center_enu"]]
            orbit_center = Position3D(east=c[0], north=c[1], up=c[2])
    elif waypoints_cfg:
        orbit_type = OrbitType.WAYPOINT
        waypoints = [
            Position3D(east=float(w[0]), north=float(w[1]), up=float(w[2]))
            for w in waypoints_cfg
        ]

    return Platform(
        platform_id=cfg["id"],
        position=pos,
        heading_rad=heading_rad,
        speed_mps=speed_mps,
        altitude_m=altitude,
        tier=str(cfg.get("tier", ptype)),
        orbit_type=orbit_type,
        orbit_center=orbit_center,
        orbit_leg_length_m=float(orbit_cfg.get("leg_length_m", 20000.0)),
        orbit_width_m=float(orbit_cfg.get("width_m", 5000.0)),
        orbit_radius_m=float(orbit_cfg.get("radius_m", 10000.0)),
        waypoints=waypoints,
    )
