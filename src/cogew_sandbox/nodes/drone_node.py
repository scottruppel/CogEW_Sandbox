"""
Drone Node (Tier 2E): cheap SDR sensor, high P_miss, no beamforming.

Publishes low-confidence detections via MCP. Expendable.
"""
import logging
from typing import Dict, Optional

from ..scene_3d.scene_server import PlatformObservation
from .base_node import BaseNode

logger = logging.getLogger("cogew_sandbox.drone_node")


class DroneNode(BaseNode):
    """
    Tier 2E expendable drone: sensor-only, no local fusion or beamforming.
    Publishes raw detections for command center consumption.
    """

    def __init__(self, node_id: str, **kwargs):
        super().__init__(node_id=node_id, node_type="drone", tier="2E", **kwargs)
        self._total_detections = 0

    def on_initialize(self) -> None:
        pass

    def on_observation(self, obs: PlatformObservation) -> Dict:
        """
        Drone has no fusion or beamforming. Just counts detections.
        MCP publishing is handled by base class process_tick.
        """
        self._total_detections += len(obs.detections)
        return {
            "sinr_db": 0.0,
            "action": [0.0, 0.0],
            "detection_count": len(obs.detections),
            "total_detections": self._total_detections,
        }

    @property
    def total_detections(self) -> int:
        return self._total_detections
