"""
Command Center Node (Tier 1): multi-source fusion, dual-fusion meta-controller, C2.

Subscribes to detection publications from all nodes via MCP.
Runs parallel fusion engines. Publishes fused state back to aircraft nodes.
"""
import logging
from typing import Dict, List, Optional

import numpy as np

from src.detection import Detection

from ..fusion_3d.adapter import FusionAdapter
from ..fusion_3d.multi_source import MultiSourceFusion
from ..fusion_3d.dual_fusion import DualFusionController, ActiveEngine
from ..mcp.messages import dict_to_detection
from ..scene_3d.scene_server import PlatformObservation
from .base_node import BaseNode

logger = logging.getLogger("cogew_sandbox.command_center")


class CommandCenterNode(BaseNode):
    """
    Tier 1 command center: multi-source fusion from all nodes.
    Optionally runs dual-fusion meta-controller.
    """

    def __init__(
        self,
        node_id: str = "command_center",
        fusion_kind: str = "gmm",
        state_dim: int = 128,
        enable_dual_fusion: bool = False,
        novelty_threshold: float = 0.15,
        hysteresis_cycles: int = 3,
        track_agent_path: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(node_id=node_id, node_type="command_center", tier="1", **kwargs)

        self._multi_source = MultiSourceFusion(
            fusion_kind=fusion_kind,
            state_dim=state_dim,
        )

        self._dual_fusion: Optional[DualFusionController] = None
        if enable_dual_fusion:
            self._dual_fusion = DualFusionController(
                state_dim=state_dim,
                novelty_threshold=novelty_threshold,
                hysteresis_cycles=hysteresis_cycles,
                track_agent_path=track_agent_path,
            )

        self._all_detections: List[Detection] = []

    def on_initialize(self) -> None:
        pass

    def ingest_detections(self, detections: List[Detection]) -> None:
        """Ingest detections from any node (called by orchestrator with MCP data)."""
        self._all_detections.extend(detections)
        self._multi_source.ingest(detections)

        if self._dual_fusion:
            self._dual_fusion.update(detections)

    def on_observation(self, obs: PlatformObservation) -> Dict:
        """
        Command center doesn't sense directly in Phase 1.
        This is called with an empty observation; real data comes via ingest_detections.
        """
        result = {
            "sinr_db": 0.0,
            "action": [0.0, 0.0],
            "active_nodes": self._multi_source.active_nodes,
            "node_stats": self._multi_source.node_stats,
        }

        if self._dual_fusion:
            state, active, track_action = self._dual_fusion.step()
            result["active_engine"] = active.value
            result["fusion_state"] = state
            result["track_action"] = track_action
            result["novelty"] = (
                self._dual_fusion.novelty_history[-1]
                if self._dual_fusion.novelty_history
                else 0.0
            )
        else:
            result["fusion_state"] = self._multi_source.get_state()

        return result

    @property
    def multi_source_fusion(self) -> MultiSourceFusion:
        return self._multi_source

    @property
    def dual_fusion(self) -> Optional[DualFusionController]:
        return self._dual_fusion

    @property
    def fused_state(self) -> np.ndarray:
        if self._dual_fusion:
            state, _ = self._dual_fusion.step()
            return state
        return self._multi_source.get_state()

    def reset(self) -> None:
        self._multi_source.reset()
        if self._dual_fusion:
            self._dual_fusion.reset()
        self._all_detections.clear()
