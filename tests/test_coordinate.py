"""Tests for ENU coordinate transforms."""
import numpy as np
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cogew_sandbox.scene_3d.coordinate import (
    Position3D,
    relative_bearing_elevation_range,
    heading_from_velocity,
    enu_from_list,
)


class TestPosition3D:
    def test_as_array(self):
        p = Position3D(100, 200, 300)
        arr = p.as_array()
        np.testing.assert_array_equal(arr, [100, 200, 300])

    def test_from_array(self):
        arr = np.array([1.0, 2.0, 3.0])
        p = Position3D.from_array(arr)
        assert p.east == 1.0
        assert p.north == 2.0
        assert p.up == 3.0

    def test_range_to(self):
        p1 = Position3D(0, 0, 0)
        p2 = Position3D(3000, 4000, 0)
        assert abs(p1.range_to(p2) - 5000.0) < 0.1

    def test_range_to_3d(self):
        p1 = Position3D(0, 0, 0)
        p2 = Position3D(0, 0, 1000)
        assert abs(p1.range_to(p2) - 1000.0) < 0.1


class TestRelativeBearing:
    def test_target_due_north(self):
        """Target due north of platform facing north."""
        platform = Position3D(0, 0, 0)
        target = Position3D(0, 10000, 0)
        theta, phi, r = relative_bearing_elevation_range(platform, 0.0, target)
        assert abs(theta) < 0.01  # boresight
        assert abs(phi) < 0.01  # level
        assert abs(r - 10000) < 1

    def test_target_due_east_facing_north(self):
        """Target due east, platform facing north -> theta = +pi/2."""
        platform = Position3D(0, 0, 0)
        target = Position3D(10000, 0, 0)
        theta, phi, r = relative_bearing_elevation_range(platform, 0.0, target)
        assert abs(theta - np.pi / 2) < 0.01

    def test_target_above(self):
        """Target directly above -> phi = pi/2."""
        platform = Position3D(0, 0, 0)
        target = Position3D(0, 0, 5000)
        theta, phi, r = relative_bearing_elevation_range(platform, 0.0, target)
        assert abs(phi - np.pi / 2) < 0.01

    def test_heading_offset(self):
        """Platform heading east, target due north -> theta ~ -pi/2 (to the left)."""
        platform = Position3D(0, 0, 0)
        target = Position3D(0, 10000, 0)
        heading = np.pi / 2  # facing east
        theta, phi, r = relative_bearing_elevation_range(platform, heading, target)
        assert abs(theta - (-np.pi / 2)) < 0.01

    def test_zero_range(self):
        p = Position3D(0, 0, 0)
        theta, phi, r = relative_bearing_elevation_range(p, 0.0, p)
        assert r == 0.0


class TestHeading:
    def test_heading_north(self):
        h = heading_from_velocity(0.0, 1.0)
        assert abs(h) < 0.01

    def test_heading_east(self):
        h = heading_from_velocity(1.0, 0.0)
        assert abs(h - np.pi / 2) < 0.01


class TestEnuFromList:
    def test_basic(self):
        p = enu_from_list([100, 200, 300])
        assert p.east == 100
        assert p.north == 200
        assert p.up == 300
