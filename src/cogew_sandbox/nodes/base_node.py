"""
Base node process: abstract sensing loop with MCP client integration.

All node types (aircraft, drone, command center) inherit from BaseNode
and implement their specific sensing/fusion/action logic.
"""
import logging
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from ..mcp.client import MCPClient
from ..mcp.messages import MessageType
from ..scene_3d.scene_server import PlatformObservation

logger = logging.getLogger("cogew_sandbox.base_node")


class BaseNode(ABC):
    """
    Abstract node with sensing loop: sense -> fuse -> act -> publish -> sleep.
    """

    def __init__(
        self,
        node_id: str,
        node_type: str,
        tier: str,
        mcp_client: Optional[MCPClient] = None,
        tick_rate_hz: float = 10.0,
    ):
        self.node_id = node_id
        self.node_type = node_type
        self.tier = tier
        self.mcp = mcp_client
        self.tick_interval = 1.0 / tick_rate_hz
        self.alive = True
        self._step = 0

    def initialize(self) -> None:
        """Register with MCP server and perform setup."""
        if self.mcp:
            self.mcp.register(self.node_type, self.tier)
        self.on_initialize()
        logger.info("Node %s initialized (type=%s, tier=%s)", self.node_id, self.node_type, self.tier)

    @abstractmethod
    def on_initialize(self) -> None:
        """Subclass setup hook."""
        pass

    @abstractmethod
    def on_observation(self, obs: PlatformObservation) -> Dict:
        """
        Process a scene observation. Returns info dict with at minimum:
        - sinr_db: current SINR
        - action: beamformer action taken (if applicable)
        """
        pass

    def process_tick(self, obs: PlatformObservation) -> Dict:
        """
        Execute one full tick: process observation, publish results.
        Called by the orchestrator each simulation step.
        """
        if not self.alive:
            return {"alive": False}

        result = self.on_observation(obs)

        if self.mcp:
            self.mcp.publish_detections(
                obs.detections,
                [obs.platform_id, obs.step, obs.timestamp],
            )
            sinr = result.get("sinr_db", 0.0)
            action = result.get("action", [0.0, 0.0])
            self.mcp.publish_state(
                sinr_db=sinr,
                beam_theta=action[0] if len(action) > 0 else 0.0,
                beam_null=action[1] if len(action) > 1 else 0.0,
            )
            self.mcp.send_heartbeat()

        self._step += 1
        return result

    def destroy(self) -> None:
        """Mark node as destroyed and deregister from MCP."""
        self.alive = False
        if self.mcp:
            self.mcp.publish_state(sinr_db=0.0, health="destroyed")
            self.mcp.deregister()
        logger.info("Node %s destroyed at step %d", self.node_id, self._step)

    def shutdown(self) -> None:
        """Graceful shutdown."""
        if self.mcp:
            self.mcp.deregister()
            self.mcp.close()
        logger.info("Node %s shut down", self.node_id)

    @property
    def step(self) -> int:
        return self._step
