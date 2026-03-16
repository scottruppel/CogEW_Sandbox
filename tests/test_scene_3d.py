"""Tests for 3D scene server: emitters, platforms, observation generation."""
import numpy as np
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "EW Experiments"))

from cogew_sandbox.scene_3d.coordinate import Position3D
from cogew_sandbox.scene_3d.emitter_3d import (
    BarrageJammer, DirectionalJammer, FreqAgileJammer,
    PopupJammer, CommEmitter, build_emitter_from_config,
)
from cogew_sandbox.scene_3d.platform import Platform, OrbitType, build_platform_from_config
from cogew_sandbox.scene_3d.scene_server import SceneServer, SensorParams


class TestEmitter3D:
    def test_barrage_jammer(self):
        j = BarrageJammer(
            emitter_id="J1", position=Position3D(10000, 0, 0),
            tx_power_dbm=40, freq_hz=2.4e9, bandwidth_hz=100e6,
        )
        assert j.active
        assert j.classification == "jammer"
        assert j.get_freq_at_step(0) == 2.4e9

    def test_popup_jammer_activation(self):
        j = PopupJammer(
            emitter_id="J5", position=Position3D(5000, 0, 0),
            tx_power_dbm=50, freq_hz=2.4e9, bandwidth_hz=50e6,
            activation_step=100,
        )
        assert not j.active
        j.update(99, 0.1)
        assert not j.active
        j.update(100, 0.1)
        assert j.active

    def test_freq_agile_hopping(self):
        j = FreqAgileJammer(
            emitter_id="J4", position=Position3D(0, 0, 0),
            tx_power_dbm=35, freq_hz=2.4e9, bandwidth_hz=50e6,
            freq_bands_hz=[2.35e9, 2.40e9, 2.45e9],
            hop_interval_ms=100,
        )
        f0 = j.get_freq_at_step(0)
        assert f0 == 2.35e9
        # Hop after 100ms
        j.update(1, 0.1)
        f1 = j.get_freq_at_step(1)
        assert f1 == 2.40e9

    def test_directional_sweep(self):
        j = DirectionalJammer(
            emitter_id="J3", position=Position3D(0, 0, 0),
            tx_power_dbm=45, freq_hz=2.4e9, bandwidth_hz=20e6,
            sweep_rate_deg_per_s=10.0, initial_azimuth_deg=0.0,
        )
        initial_az = j.antenna.boresight_az_rad
        j.update(0, 1.0)  # 1 second
        assert j.antenna.boresight_az_rad != initial_az

    def test_build_from_config(self):
        cfg = {
            "id": "J1", "type": "barrage",
            "position_enu": [10000, 5000, 0],
            "power_dbm": 40, "freq_hz": 2.4e9, "bandwidth_hz": 100e6,
        }
        em = build_emitter_from_config(cfg)
        assert em.emitter_id == "J1"
        assert isinstance(em, BarrageJammer)


class TestPlatform:
    def test_fixed_platform(self):
        p = Platform(
            platform_id="cc", position=Position3D(0, 0, 0),
            heading_rad=0.0, speed_mps=0.0, altitude_m=0,
            orbit_type=OrbitType.FIXED,
        )
        pos_before = p.position.as_array().copy()
        p.update(1.0)
        np.testing.assert_array_equal(p.position.as_array(), pos_before)

    def test_racetrack_moves(self):
        p = Platform(
            platform_id="ac1", position=Position3D(0, 0, 8000),
            heading_rad=0.0, speed_mps=100.0, altitude_m=8000,
            orbit_type=OrbitType.RACETRACK,
            orbit_center=Position3D(0, 0, 8000),
            orbit_leg_length_m=10000, orbit_width_m=2000,
        )
        pos_before = p.position.as_array().copy()
        p.update(1.0)
        assert not np.array_equal(p.position.as_array(), pos_before)

    def test_waypoint_following(self):
        p = Platform(
            platform_id="drone", position=Position3D(0, 0, 500),
            heading_rad=0.0, speed_mps=50.0, altitude_m=500,
            orbit_type=OrbitType.WAYPOINT,
            waypoints=[Position3D(1000, 0, 500), Position3D(2000, 0, 500)],
        )
        p.update(10.0)  # move 500m
        assert p.position.east > 0

    def test_build_from_config(self):
        cfg = {
            "id": "ac1", "type": "aircraft_tier2",
            "position_enu": [-15000, 15000, 8000],
            "heading_deg": 135, "speed_kts": 250,
            "orbit": {"type": "racetrack", "center_enu": [0, 0, 8000],
                       "leg_length_m": 20000, "width_m": 5000},
        }
        p = build_platform_from_config(cfg)
        assert p.platform_id == "ac1"
        assert p.orbit_type == OrbitType.RACETRACK

    def test_destroy(self):
        p = Platform(
            platform_id="drone", position=Position3D(0, 0, 500),
            heading_rad=0.0, speed_mps=50.0, altitude_m=500,
        )
        p.destroy()
        assert not p.alive
        pos_before = p.position.as_array().copy()
        p.update(1.0)
        np.testing.assert_array_equal(p.position.as_array(), pos_before)


class TestSceneServer:
    def test_tick_produces_observations(self, basic_scene):
        obs = basic_scene.tick()
        assert "aircraft_1" in obs
        ac_obs = obs["aircraft_1"]
        assert ac_obs.R_true.shape == (8, 8)
        assert len(ac_obs.detections) > 0

    def test_multiple_ticks(self, basic_scene):
        for _ in range(10):
            obs = basic_scene.tick()
        assert basic_scene.step == 10

    def test_detection_fields(self, basic_scene):
        obs = basic_scene.tick()
        for det in obs["aircraft_1"].detections:
            assert hasattr(det, "theta")
            assert hasattr(det, "phi")
            assert hasattr(det, "freq")
            assert hasattr(det, "power_dbm")
            assert hasattr(det, "confidence")
            assert det.node_id == "aircraft_1"

    def test_emitter_bearings_populated(self, basic_scene):
        obs = basic_scene.tick()
        ac_obs = obs["aircraft_1"]
        assert len(ac_obs.emitter_bearings) > 0
        assert len(ac_obs.emitter_ranges) > 0

    def test_destroy_platform(self, basic_scene):
        basic_scene.destroy_platform("aircraft_1")
        obs = basic_scene.tick()
        assert "aircraft_1" not in obs
