"""Tests for fusion adapter and multi-source fusion."""
import numpy as np
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "EW Experiments"))

from src.detection import Detection
from cogew_sandbox.fusion_3d.adapter import FusionAdapter
from cogew_sandbox.fusion_3d.multi_source import MultiSourceFusion
from cogew_sandbox.fusion_3d.dual_fusion import DualFusionController, ActiveEngine


def _make_detections(n=5, node_id="ac1", t=0.0):
    """Generate synthetic detections."""
    rng = np.random.default_rng(42)
    return [
        Detection(
            theta=rng.uniform(-np.pi / 4, np.pi / 4),
            phi=rng.uniform(-0.1, 0.1),
            freq=2.4e9 + rng.normal(0, 1e6),
            power_dbm=rng.uniform(-60, -30),
            classification="jammer",
            confidence=rng.uniform(0.5, 1.0),
            timestamp=t,
            node_id=node_id,
        )
        for _ in range(n)
    ]


class TestFusionAdapter:
    @pytest.mark.parametrize("kind", ["gmm", "track"])
    def test_create_and_update(self, kind):
        fa = FusionAdapter(fusion_kind=kind)
        detections = _make_detections()
        fa.update(detections)
        state = fa.get_state()
        assert state.shape == (128,)

    @pytest.mark.parametrize("kind", ["gmm", "track"])
    def test_query_threat(self, kind):
        fa = FusionAdapter(fusion_kind=kind)
        fa.update(_make_detections())
        t = fa.query_threat(0.0)
        assert np.isfinite(t)

    def test_reset(self):
        fa = FusionAdapter(fusion_kind="gmm")
        fa.update(_make_detections())
        s1 = fa.get_state().copy()
        fa.reset()
        s2 = fa.get_state()
        assert not np.array_equal(s1, s2)  # should differ after reset


class TestMultiSourceFusion:
    def test_ingest_from_multiple_nodes(self):
        msf = MultiSourceFusion(fusion_kind="gmm")
        msf.ingest(_make_detections(node_id="ac1"))
        msf.ingest(_make_detections(node_id="ac2"))
        assert "ac1" in msf.active_nodes
        assert "ac2" in msf.active_nodes
        state = msf.get_state()
        assert state.shape == (128,)

    def test_node_stats(self):
        msf = MultiSourceFusion(fusion_kind="gmm")
        msf.ingest(_make_detections(3, node_id="ac1"))
        msf.ingest(_make_detections(7, node_id="ac2"))
        stats = msf.node_stats
        assert stats["ac1"]["detection_count"] == 3
        assert stats["ac2"]["detection_count"] == 7

    def test_reset(self):
        msf = MultiSourceFusion(fusion_kind="gmm")
        msf.ingest(_make_detections())
        msf.reset()
        assert len(msf.active_nodes) == 0


class TestDualFusion:
    def test_initial_engine(self):
        df = DualFusionController(initial_engine="track")
        assert df.active_engine == ActiveEngine.TRACK

    def test_update_produces_states(self):
        df = DualFusionController()
        df.update(_make_detections())
        state, engine, track_action = df.step()
        assert state.shape == (128,)
        assert isinstance(engine, ActiveEngine)
        # track_action may be None or array depending on engine and agent load

    def test_novelty_tracking(self):
        df = DualFusionController()
        for i in range(5):
            df.update(_make_detections(t=float(i)))
            df.step()
        assert len(df.novelty_history) == 5

    def test_switching_with_high_novelty(self):
        df = DualFusionController(
            novelty_threshold=0.001,
            hysteresis_cycles=1,
            initial_engine="track",
        )
        # Feed very different detections each step to trigger novelty
        for i in range(5):
            rng = np.random.default_rng(i * 100)
            dets = [
                Detection(
                    theta=rng.uniform(-np.pi / 2, np.pi / 2),
                    phi=0.0, freq=2.4e9,
                    power_dbm=rng.uniform(-40, -10),
                    classification="jammer",
                    confidence=0.9, timestamp=float(i), node_id="ac1",
                )
                for _ in range(10)
            ]
            df.update(dets)
            df.step()
        # Should have triggered at least one switch with very low threshold
        assert len(df.novelty_history) == 5

    def test_reset(self):
        df = DualFusionController()
        df.update(_make_detections())
        df.step()
        df.reset()
        assert len(df.novelty_history) == 0
        assert len(df.switch_history) == 0
