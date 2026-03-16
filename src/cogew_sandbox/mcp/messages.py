"""
MCP message protocol: SigMF-cogew aligned message schemas.

All inter-node messages use msgpack serialization with a type discriminator.
Messages carry timestamps for latency measurement.
"""
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional

import msgpack
import numpy as np


class MessageType(Enum):
    DETECTION_PUB = "detection_pub"
    FUSION_QUERY = "fusion_query"
    FUSION_RESPONSE = "fusion_response"
    STATE_UPDATE = "state_update"
    NODE_REGISTER = "node_register"
    NODE_HEARTBEAT = "node_heartbeat"
    NODE_DEREGISTER = "node_deregister"
    SCENE_TICK = "scene_tick"
    COMMAND = "command"


@dataclass
class MCPMessage:
    """Base message for all MCP communications."""
    msg_type: str
    node_id: str
    sequence: int = 0
    timestamp: float = field(default_factory=time.time)
    payload: Dict[str, Any] = field(default_factory=dict)

    def serialize(self) -> bytes:
        data = {
            "msg_type": self.msg_type,
            "node_id": self.node_id,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "payload": self.payload,
        }
        return msgpack.packb(data, use_bin_type=True)

    @classmethod
    def deserialize(cls, raw: bytes) -> "MCPMessage":
        data = msgpack.unpackb(raw, raw=False)
        return cls(
            msg_type=data["msg_type"],
            node_id=data["node_id"],
            sequence=data.get("sequence", 0),
            timestamp=data.get("timestamp", 0.0),
            payload=data.get("payload", {}),
        )


def make_detection_pub(
    node_id: str,
    sequence: int,
    detections: List[Dict],
    platform_position: List[float],
) -> MCPMessage:
    """Create a detection publication message (SigMF-cogew observations)."""
    return MCPMessage(
        msg_type=MessageType.DETECTION_PUB.value,
        node_id=node_id,
        sequence=sequence,
        payload={
            "detections": detections,
            "platform_position": platform_position,
        },
    )


def make_fusion_query(
    node_id: str,
    sequence: int,
    query_type: str = "grid_state",
) -> MCPMessage:
    """Request fused state vector from command center."""
    return MCPMessage(
        msg_type=MessageType.FUSION_QUERY.value,
        node_id=node_id,
        sequence=sequence,
        payload={"query_type": query_type},
    )


def make_fusion_response(
    node_id: str,
    sequence: int,
    state_vector: List[float],
    fusion_kind: str,
) -> MCPMessage:
    """Response to fusion query with fused state vector."""
    return MCPMessage(
        msg_type=MessageType.FUSION_RESPONSE.value,
        node_id=node_id,
        sequence=sequence,
        payload={
            "state_vector": state_vector,
            "fusion_kind": fusion_kind,
        },
    )


def make_state_update(
    node_id: str,
    sequence: int,
    sinr_db: float = 0.0,
    beam_theta: float = 0.0,
    beam_null: float = 0.0,
    health: str = "healthy",
) -> MCPMessage:
    """Publish node state (SINR, beam pattern, health)."""
    return MCPMessage(
        msg_type=MessageType.STATE_UPDATE.value,
        node_id=node_id,
        sequence=sequence,
        payload={
            "sinr_db": sinr_db,
            "beam_theta": beam_theta,
            "beam_null": beam_null,
            "health": health,
        },
    )


def make_node_register(
    node_id: str,
    node_type: str,
    tier: str,
    capabilities: List[str] = None,
) -> MCPMessage:
    """Register a node with the MCP server."""
    return MCPMessage(
        msg_type=MessageType.NODE_REGISTER.value,
        node_id=node_id,
        payload={
            "node_type": node_type,
            "tier": tier,
            "capabilities": capabilities or [],
        },
    )


def make_heartbeat(node_id: str, sequence: int) -> MCPMessage:
    return MCPMessage(
        msg_type=MessageType.NODE_HEARTBEAT.value,
        node_id=node_id,
        sequence=sequence,
    )


def make_node_deregister(node_id: str) -> MCPMessage:
    return MCPMessage(
        msg_type=MessageType.NODE_DEREGISTER.value,
        node_id=node_id,
    )


def detection_to_dict(det) -> Dict:
    """Convert a Detection dataclass to a serializable dict."""
    return {
        "theta": det.theta,
        "phi": det.phi,
        "freq": det.freq,
        "power_dbm": det.power_dbm,
        "classification": det.classification,
        "confidence": det.confidence,
        "timestamp": det.timestamp,
        "node_id": det.node_id,
    }


def dict_to_detection(d: Dict):
    """Convert a dict back to a Detection dataclass."""
    from src.detection import Detection
    return Detection(
        theta=d["theta"],
        phi=d["phi"],
        freq=d["freq"],
        power_dbm=d["power_dbm"],
        classification=d["classification"],
        confidence=d["confidence"],
        timestamp=d["timestamp"],
        node_id=d["node_id"],
    )
