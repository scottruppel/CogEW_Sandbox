"""Tests for measurement framework: metrics collector and report generation."""
import numpy as np
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cogew_sandbox.measurement.metrics import MetricsCollector, SINRRecord
from cogew_sandbox.measurement.report import generate_report, MeasurementReport


def _populate_collector():
    """Create a collector with synthetic measurement data."""
    mc = MetricsCollector()

    # Single-aircraft SINR trace (GMM)
    for step in range(100):
        sinr = 15.0 + np.sin(step / 10) * 3.0
        if 50 <= step <= 60:
            sinr -= 5.0  # popup dip
        mc.record_sinr(SINRRecord(
            step=step, timestamp=step * 0.1,
            platform_id="aircraft_1", sinr_db=sinr, fusion_kind="gmm",
        ))

    # Single-aircraft SINR trace (Track)
    for step in range(100):
        sinr = 14.0 + np.sin(step / 10) * 3.0
        if 50 <= step <= 65:
            sinr -= 8.0  # deeper popup dip for track
        mc.record_sinr(SINRRecord(
            step=step, timestamp=step * 0.1,
            platform_id="aircraft_1", sinr_db=sinr, fusion_kind="track",
        ))

    # Fused SINR
    for step in range(100):
        sinr = 18.0 + np.sin(step / 10) * 2.0
        mc.record_sinr(SINRRecord(
            step=step, timestamp=step * 0.1,
            platform_id="command_center", sinr_db=sinr, fusion_kind="gmm",
        ))

    # Dual-fusion SINR
    for step in range(100):
        sinr = 18.5 + np.sin(step / 10) * 2.0
        mc.record_sinr(SINRRecord(
            step=step, timestamp=step * 0.1,
            platform_id="command_center", sinr_db=sinr, fusion_kind="dual",
        ))
    for step in range(100):
        mc.record_sinr(SINRRecord(
            step=step, timestamp=step * 0.1,
            platform_id="command_center", sinr_db=14.0, fusion_kind="track",
        ))

    # MCP latencies
    for _ in range(50):
        mc.record_mcp_latency(np.random.uniform(0.001, 0.005))
        mc.record_sensing_cycle(0.1)

    mc.record_node_loss(70)

    return mc


class TestMetricsCollector:
    def test_distributed_sensing_gain(self):
        mc = _populate_collector()
        gain = mc.distributed_sensing_gain("aircraft_1_gmm", "command_center_gmm")
        assert gain is not None
        assert gain > 0  # fused should be better

    def test_fusion_gap(self):
        mc = _populate_collector()
        d = mc.fusion_gap_cohens_d("aircraft_1_gmm", "aircraft_1_track")
        assert d is not None

    def test_mcp_latency_budget(self):
        mc = _populate_collector()
        budget = mc.mcp_latency_budget()
        assert budget is not None
        assert 0 < budget < 1  # should be small fraction

    def test_graceful_degradation(self):
        mc = _populate_collector()
        result = mc.graceful_degradation("command_center_gmm")
        assert result is not None
        db_loss, cycles = result
        assert isinstance(db_loss, float)
        assert isinstance(cycles, int)

    def test_dual_fusion_switching_gain(self):
        mc = _populate_collector()
        gain = mc.dual_fusion_switching_gain(
            "command_center_dual", "command_center_gmm", "command_center_track",
        )
        assert gain is not None

    def test_h3_transient(self):
        mc = _populate_collector()
        trough_gmm = mc.h3_transient_depth("aircraft_1_gmm", popup_step=50)
        trough_track = mc.h3_transient_depth("aircraft_1_track", popup_step=50)
        assert trough_gmm is not None
        assert trough_track is not None
        # GMM should have shallower trough
        assert trough_gmm < trough_track

    def test_reset(self):
        mc = _populate_collector()
        mc.reset()
        assert len(mc.sinr_traces) == 0
        assert len(mc.mcp_latencies) == 0


class TestReport:
    def test_generate_report(self):
        mc = _populate_collector()
        report = generate_report(mc, "test_scenario", seed=42, total_steps=100, popup_step=50)
        assert isinstance(report, MeasurementReport)
        assert report.scenario_name == "test_scenario"
        assert report.distributed_sensing_gain_db is not None
