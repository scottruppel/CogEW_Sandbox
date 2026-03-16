"""Tests for RF propagation model."""
import numpy as np
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cogew_sandbox.scene_3d.propagation import (
    AntennaPattern,
    AntennaPatternType,
    free_space_path_loss_db,
    received_power_dbm,
    received_power_linear,
    compute_off_axis_angles,
)


class TestFSPL:
    def test_fspl_1km(self):
        """FSPL at 1 km, 2.4 GHz should be ~100 dB."""
        fspl = free_space_path_loss_db(1000, 2.4e9)
        assert 95 < fspl < 105

    def test_fspl_increases_with_range(self):
        f1 = free_space_path_loss_db(1000, 2.4e9)
        f2 = free_space_path_loss_db(2000, 2.4e9)
        assert f2 > f1
        # Double range = +6 dB
        assert abs((f2 - f1) - 6.02) < 0.1

    def test_fspl_increases_with_frequency(self):
        f1 = free_space_path_loss_db(1000, 1.0e9)
        f2 = free_space_path_loss_db(1000, 2.0e9)
        assert f2 > f1

    def test_fspl_minimum_range(self):
        """Range < 1m should be clamped."""
        fspl = free_space_path_loss_db(0.01, 2.4e9)
        assert np.isfinite(fspl)


class TestReceivedPower:
    def test_basic_link_budget(self):
        p_rx = received_power_dbm(30.0, 10.0, 0.0, 1000.0, 2.4e9)
        assert np.isfinite(p_rx)
        assert p_rx < 30.0  # must be less than TX power

    def test_linear_conversion(self):
        p_lin = received_power_linear(30.0, 0.0, 0.0, 1000.0, 2.4e9)
        assert p_lin > 0
        assert p_lin < 1.0  # 30 dBm at 1km = very small in watts


class TestAntennaPattern:
    def test_isotropic(self):
        ant = AntennaPattern(pattern_type=AntennaPatternType.ISOTROPIC, peak_gain_dbi=0.0)
        assert ant.gain_db(0.0, 0.0) == 0.0
        assert ant.gain_db(1.0, 0.5) == 0.0

    def test_directional_main_lobe(self):
        ant = AntennaPattern(
            pattern_type=AntennaPatternType.DIRECTIONAL,
            peak_gain_dbi=20.0,
            beam_width_deg=10.0,
        )
        on_axis = ant.gain_db(0.0, 0.0)
        assert on_axis == 20.0

    def test_directional_sidelobe(self):
        ant = AntennaPattern(
            pattern_type=AntennaPatternType.DIRECTIONAL,
            peak_gain_dbi=20.0,
            beam_width_deg=10.0,
            sidelobe_level_db=-20.0,
        )
        off_axis = ant.gain_db(0.5, 0.0)  # ~28 deg off-axis
        assert off_axis == 0.0  # 20 + (-20)

    def test_directional_back_lobe(self):
        ant = AntennaPattern(
            pattern_type=AntennaPatternType.DIRECTIONAL,
            peak_gain_dbi=20.0,
            beam_width_deg=10.0,
            back_lobe_level_db=-30.0,
        )
        back = ant.gain_db(np.pi, 0.0)
        assert back == -10.0  # 20 + (-30)


class TestOffAxis:
    def test_on_boresight(self):
        off_az, off_el = compute_off_axis_angles(0.0, 0.0, 0.0, 0.0, 0.0)
        assert abs(off_az) < 1e-10
        assert abs(off_el) < 1e-10

    def test_off_boresight(self):
        off_az, off_el = compute_off_axis_angles(0.0, 0.0, 0.0, 0.5, 0.3)
        assert abs(off_az - 0.5) < 1e-10
        assert abs(off_el - 0.3) < 1e-10
