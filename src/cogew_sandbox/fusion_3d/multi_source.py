"""
Multi-source fusion: ingests Detection objects from multiple nodes and
feeds the combined stream into a single fusion engine.

Used by the command center (Tier 1) to build a fused threat picture
from distributed sensors.
"""
import logging
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from src.detection import Detection
from .adapter import FusionAdapter

logger = logging.getLogger("cogew_sandbox.multi_source")


class MultiSourceFusion:
    """
    Aggregates detections from multiple nodes and maintains a unified fusion state.
    Tracks per-node detection history for degradation analysis.
    """

    def __init__(
        self,
        fusion_kind: str = "gmm",
        state_dim: int = 128,
        state_encoding: str = "grid",
        n_grid: int = 32,
        f0_hz: float = 2.4e9,
        threat_scale: float = 1.0,
    ):
        self._adapter = FusionAdapter(
            fusion_kind=fusion_kind,
            state_dim=state_dim,
            state_encoding=state_encoding,
            n_grid=n_grid,
            f0_hz=f0_hz,
            threat_scale=threat_scale,
        )
        self._node_detection_counts: Dict[str, int] = defaultdict(int)
        self._node_last_seen: Dict[str, float] = {}
        self._all_detections_buffer: List[Detection] = []
        self._total_updates = 0

        logger.info("MultiSourceFusion created: kind=%s", fusion_kind)

    def ingest(self, detections: List[Detection]) -> None:
        """
        Ingest detections from any node. Updates fusion with the combined stream.
        """
        for d in detections:
            self._node_detection_counts[d.node_id] += 1
            self._node_last_seen[d.node_id] = d.timestamp

        self._all_detections_buffer.extend(detections)
        self._adapter.update(detections)
        self._total_updates += 1

    def get_state(self) -> np.ndarray:
        return self._adapter.get_state()

    def query_threat(self, theta: float, phi: float = 0.0) -> float:
        return self._adapter.query_threat(theta, phi)

    @property
    def node_stats(self) -> Dict[str, dict]:
        """Per-node detection counts and last-seen timestamps."""
        return {
            node_id: {
                "detection_count": self._node_detection_counts[node_id],
                "last_seen": self._node_last_seen.get(node_id, 0.0),
            }
            for node_id in self._node_detection_counts
        }

    @property
    def active_nodes(self) -> List[str]:
        return list(self._node_detection_counts.keys())

    @property
    def adapter(self) -> FusionAdapter:
        return self._adapter

    def reset(self) -> None:
        self._adapter.reset()
        self._node_detection_counts.clear()
        self._node_last_seen.clear()
        self._all_detections_buffer.clear()
        self._total_updates = 0
