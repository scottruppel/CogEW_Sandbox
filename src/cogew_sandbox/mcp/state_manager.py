"""
MCP State Manager: server-side node registry, health monitoring, and state tracking.
"""
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("cogew_sandbox.state_manager")


@dataclass
class NodeState:
    """State record for a registered node."""
    node_id: str
    node_type: str = ""
    tier: str = ""
    capabilities: List[str] = field(default_factory=list)
    registered_at: float = 0.0
    last_heartbeat: float = 0.0
    last_detection_time: float = 0.0
    detection_count: int = 0
    health: str = "healthy"
    sinr_db: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)


class StateManager:
    """
    Tracks all registered nodes, their health, and latest state.
    Detects node timeouts for graceful degradation scenarios.
    """

    def __init__(self, timeout_s: float = 5.0):
        self._nodes: Dict[str, NodeState] = {}
        self._timeout_s = timeout_s

    def register_node(self, node_id: str, payload: Dict) -> None:
        self._nodes[node_id] = NodeState(
            node_id=node_id,
            node_type=payload.get("node_type", ""),
            tier=payload.get("tier", ""),
            capabilities=payload.get("capabilities", []),
            registered_at=time.time(),
            last_heartbeat=time.time(),
        )

    def deregister_node(self, node_id: str) -> None:
        self._nodes.pop(node_id, None)

    def heartbeat(self, node_id: str, timestamp: float) -> None:
        if node_id in self._nodes:
            self._nodes[node_id].last_heartbeat = timestamp

    def record_detection(self, node_id: str, timestamp: float) -> None:
        if node_id in self._nodes:
            self._nodes[node_id].detection_count += 1
            self._nodes[node_id].last_detection_time = timestamp

    def update_node_state(self, node_id: str, payload: Dict) -> None:
        if node_id in self._nodes:
            state = self._nodes[node_id]
            state.sinr_db = payload.get("sinr_db", state.sinr_db)
            state.health = payload.get("health", state.health)
            state.extra.update(payload)

    def get_node(self, node_id: str) -> Optional[NodeState]:
        return self._nodes.get(node_id)

    def get_active_nodes(self) -> List[NodeState]:
        """Return nodes with recent heartbeats."""
        now = time.time()
        return [
            n for n in self._nodes.values()
            if (now - n.last_heartbeat) < self._timeout_s
        ]

    def get_timed_out_nodes(self) -> List[str]:
        now = time.time()
        return [
            n.node_id for n in self._nodes.values()
            if (now - n.last_heartbeat) >= self._timeout_s
        ]

    @property
    def all_nodes(self) -> Dict[str, NodeState]:
        return dict(self._nodes)

    @property
    def node_count(self) -> int:
        return len(self._nodes)
