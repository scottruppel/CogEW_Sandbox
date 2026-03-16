"""
Test fixtures for CogEW Sandbox test suite.
"""
import sys
from pathlib import Path

import pytest
import numpy as np

# Ensure both packages are importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "EW Experiments"))

from cogew_sandbox.scene_3d.coordinate import Position3D
from cogew_sandbox.scene_3d.emitter_3d import BarrageJammer, PopupJammer, CommEmitter
from cogew_sandbox.scene_3d.platform import Platform, OrbitType
from cogew_sandbox.scene_3d.propagation import AntennaPattern, AntennaPatternType
from cogew_sandbox.scene_3d.scene_server import SceneServer, SensorParams


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def origin():
    return Position3D(0.0, 0.0, 0.0)


@pytest.fixture
def basic_emitters():
    """Two barrage jammers and one comm emitter."""
    return [
        BarrageJammer(
            emitter_id="J1",
            position=Position3D(10000, 5000, 0),
            tx_power_dbm=40,
            freq_hz=2.4e9,
            bandwidth_hz=100e6,
        ),
        BarrageJammer(
            emitter_id="J2",
            position=Position3D(-5000, -10000, 0),
            tx_power_dbm=38,
            freq_hz=2.4e9,
            bandwidth_hz=100e6,
        ),
        CommEmitter(
            emitter_id="C1",
            position=Position3D(20000, 20000, 0),
            tx_power_dbm=20,
            freq_hz=2.42e9,
            bandwidth_hz=5e6,
        ),
    ]


@pytest.fixture
def basic_platform():
    """Single aircraft at 8km AGL."""
    return Platform(
        platform_id="aircraft_1",
        position=Position3D(-15000, 15000, 8000),
        heading_rad=np.radians(135),
        speed_mps=250 * 0.514444,
        altitude_m=8000,
        orbit_type=OrbitType.RACETRACK,
        orbit_center=Position3D(0, 0, 8000),
        orbit_leg_length_m=20000,
        orbit_width_m=5000,
    )


@pytest.fixture
def basic_scene(basic_emitters, basic_platform):
    """Simple scene with 3 emitters and 1 aircraft."""
    sensor_params = {"aircraft_1": SensorParams(M=8)}
    return SceneServer(
        emitters=basic_emitters,
        platforms=[basic_platform],
        sensor_params=sensor_params,
        dt_s=0.1,
        seed=42,
    )
