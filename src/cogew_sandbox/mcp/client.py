"""
MCP Client: node-side ZeroMQ client for publishing, subscribing, and querying.

Each node (aircraft, drone, command center) gets one MCPClient instance.
"""
import logging
import time
from typing import Callable, Dict, List, Optional

import zmq

from .messages import (
    MCPMessage,
    MessageType,
    detection_to_dict,
    make_detection_pub,
    make_fusion_query,
    make_heartbeat,
    make_node_deregister,
    make_node_register,
    make_state_update,
)

logger = logging.getLogger("cogew_sandbox.mcp_client")


class MCPClient:
    """
    Node-side MCP client.

    - PUSH socket to send messages to server
    - SUB socket to receive broadcasts
    - REQ socket for fusion queries (req/rep)
    """

    def __init__(
        self,
        node_id: str,
        push_addr: str = "tcp://127.0.0.1:5556",
        sub_addr: str = "tcp://127.0.0.1:5555",
        req_addr: str = "tcp://127.0.0.1:5557",
    ):
        self.node_id = node_id
        self._sequence = 0

        self._ctx = zmq.Context()

        self._push = self._ctx.socket(zmq.PUSH)
        self._push.connect(push_addr)

        self._sub = self._ctx.socket(zmq.SUB)
        self._sub.connect(sub_addr)

        self._req = self._ctx.socket(zmq.REQ)
        self._req.connect(req_addr)

        # Subscribe to all message types by default
        self._sub.setsockopt(zmq.SUBSCRIBE, b"")

        self._recv_callbacks: Dict[str, Callable] = {}

        logger.info("MCPClient %s connected: push=%s, sub=%s, req=%s",
                     node_id, push_addr, sub_addr, req_addr)

    def _next_seq(self) -> int:
        self._sequence += 1
        return self._sequence

    def register(self, node_type: str, tier: str, capabilities: List[str] = None) -> None:
        msg = make_node_register(self.node_id, node_type, tier, capabilities)
        self._push.send(msg.serialize())

    def deregister(self) -> None:
        msg = make_node_deregister(self.node_id)
        self._push.send(msg.serialize())

    def publish_detections(self, detections: list, platform_position: list) -> float:
        """
        Publish detection observations to MCP server.
        Returns the send timestamp for latency measurement.
        """
        det_dicts = [detection_to_dict(d) for d in detections]
        msg = make_detection_pub(self.node_id, self._next_seq(), det_dicts, platform_position)
        send_time = time.time()
        self._push.send(msg.serialize())
        return send_time

    def publish_state(self, sinr_db: float, beam_theta: float = 0.0,
                      beam_null: float = 0.0, health: str = "healthy") -> None:
        msg = make_state_update(self.node_id, self._next_seq(),
                                sinr_db, beam_theta, beam_null, health)
        self._push.send(msg.serialize())

    def send_heartbeat(self) -> None:
        msg = make_heartbeat(self.node_id, self._next_seq())
        self._push.send(msg.serialize())

    def query_fused_state(self, timeout_ms: int = 1000) -> Optional[MCPMessage]:
        """Send fusion query and wait for response."""
        msg = make_fusion_query(self.node_id, self._next_seq())
        self._req.send(msg.serialize())

        if self._req.poll(timeout_ms):
            raw = self._req.recv()
            return MCPMessage.deserialize(raw)
        else:
            logger.warning("Fusion query timeout for %s", self.node_id)
            return None

    def receive(self, timeout_ms: int = 0) -> Optional[MCPMessage]:
        """Non-blocking receive from SUB socket."""
        if self._sub.poll(timeout_ms):
            frames = self._sub.recv_multipart()
            if len(frames) >= 2:
                return MCPMessage.deserialize(frames[1])
        return None

    def subscribe(self, msg_type: MessageType) -> None:
        self._sub.setsockopt(zmq.SUBSCRIBE, msg_type.value.encode())

    def unsubscribe(self, msg_type: MessageType) -> None:
        self._sub.setsockopt(zmq.UNSUBSCRIBE, msg_type.value.encode())

    def close(self) -> None:
        self._push.close()
        self._sub.close()
        self._req.close()
        self._ctx.term()
        logger.info("MCPClient %s closed", self.node_id)
