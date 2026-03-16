"""
MCP Server: ZeroMQ-based message router for multi-node orchestration.

Uses XPUB/XSUB proxy pattern for pub/sub (detection broadcasts, state updates)
and ROUTER for req/rep (fusion queries). All traffic logged for latency analysis.
"""
import logging
import threading
import time
from typing import Callable, Dict, List, Optional

import zmq

from .messages import MCPMessage, MessageType
from .state_manager import StateManager
from .traffic_logger import TrafficLogger

logger = logging.getLogger("cogew_sandbox.mcp_server")


class MCPServer:
    """
    Central MCP message router.

    Sockets:
    - PUB (pub_addr): broadcasts detections, state updates to subscribers
    - PULL (pull_addr): receives messages from nodes
    - ROUTER (router_addr): handles req/rep fusion queries
    """

    def __init__(
        self,
        pub_addr: str = "tcp://127.0.0.1:5555",
        pull_addr: str = "tcp://127.0.0.1:5556",
        router_addr: str = "tcp://127.0.0.1:5557",
        log_traffic: bool = True,
        output_dir: str = "outputs",
    ):
        self._pub_addr = pub_addr
        self._pull_addr = pull_addr
        self._router_addr = router_addr

        self._ctx = zmq.Context()
        self._pub_socket = self._ctx.socket(zmq.PUB)
        self._pull_socket = self._ctx.socket(zmq.PULL)
        self._router_socket = self._ctx.socket(zmq.ROUTER)

        self._state_manager = StateManager()
        self._traffic_logger = TrafficLogger(output_dir) if log_traffic else None

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._handlers: Dict[str, Callable] = {}

        self._register_default_handlers()

    def _register_default_handlers(self) -> None:
        self._handlers[MessageType.DETECTION_PUB.value] = self._handle_detection
        self._handlers[MessageType.STATE_UPDATE.value] = self._handle_state_update
        self._handlers[MessageType.NODE_REGISTER.value] = self._handle_register
        self._handlers[MessageType.NODE_HEARTBEAT.value] = self._handle_heartbeat
        self._handlers[MessageType.NODE_DEREGISTER.value] = self._handle_deregister

    def start(self) -> None:
        """Bind sockets and start the message routing loop."""
        self._pub_socket.bind(self._pub_addr)
        self._pull_socket.bind(self._pull_addr)
        self._router_socket.bind(self._router_addr)

        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

        logger.info(
            "MCPServer started: pub=%s, pull=%s, router=%s",
            self._pub_addr, self._pull_addr, self._router_addr,
        )

    def _run_loop(self) -> None:
        """Main message routing loop."""
        poller = zmq.Poller()
        poller.register(self._pull_socket, zmq.POLLIN)
        poller.register(self._router_socket, zmq.POLLIN)

        while self._running:
            try:
                events = dict(poller.poll(timeout=100))
            except zmq.ZMQError:
                break

            if self._pull_socket in events:
                self._process_pull()

            if self._router_socket in events:
                self._process_router()

    def _process_pull(self) -> None:
        """Process messages from PULL socket (pub/sub messages from nodes)."""
        try:
            raw = self._pull_socket.recv(zmq.NOBLOCK)
            msg = MCPMessage.deserialize(raw)
            recv_time = time.time()

            if self._traffic_logger:
                self._traffic_logger.log(msg, recv_time)

            handler = self._handlers.get(msg.msg_type)
            if handler:
                handler(msg)

            # Re-broadcast to all subscribers
            topic = msg.msg_type.encode()
            self._pub_socket.send_multipart([topic, raw])

        except zmq.Again:
            pass
        except Exception as e:
            logger.error("Error processing PULL message: %s", e)

    def _process_router(self) -> None:
        """Process req/rep messages from ROUTER socket (fusion queries)."""
        try:
            frames = self._router_socket.recv_multipart(zmq.NOBLOCK)
            if len(frames) < 3:
                return

            identity = frames[0]
            raw = frames[-1]
            msg = MCPMessage.deserialize(raw)
            recv_time = time.time()

            if self._traffic_logger:
                self._traffic_logger.log(msg, recv_time)

            if msg.msg_type == MessageType.FUSION_QUERY.value:
                response = self._handle_fusion_query(msg)
                self._router_socket.send_multipart([identity, b"", response.serialize()])

        except zmq.Again:
            pass
        except Exception as e:
            logger.error("Error processing ROUTER message: %s", e)

    def _handle_detection(self, msg: MCPMessage) -> None:
        self._state_manager.record_detection(msg.node_id, msg.timestamp)

    def _handle_state_update(self, msg: MCPMessage) -> None:
        self._state_manager.update_node_state(msg.node_id, msg.payload)

    def _handle_register(self, msg: MCPMessage) -> None:
        self._state_manager.register_node(msg.node_id, msg.payload)
        logger.info("Node registered: %s (%s)", msg.node_id, msg.payload.get("node_type"))

    def _handle_heartbeat(self, msg: MCPMessage) -> None:
        self._state_manager.heartbeat(msg.node_id, msg.timestamp)

    def _handle_deregister(self, msg: MCPMessage) -> None:
        self._state_manager.deregister_node(msg.node_id)
        logger.info("Node deregistered: %s", msg.node_id)

    def _handle_fusion_query(self, msg: MCPMessage) -> MCPMessage:
        """Default handler returns empty state. Override in command center."""
        from .messages import make_fusion_response
        return make_fusion_response(
            node_id="mcp_server",
            sequence=msg.sequence,
            state_vector=[],
            fusion_kind="none",
        )

    def set_fusion_query_handler(self, handler: Callable) -> None:
        """Allow command center to set custom fusion query handler."""
        self._handlers[MessageType.FUSION_QUERY.value] = handler

    def broadcast(self, msg: MCPMessage) -> None:
        """Directly broadcast a message to all subscribers."""
        topic = msg.msg_type.encode()
        self._pub_socket.send_multipart([topic, msg.serialize()])

    @property
    def state_manager(self) -> StateManager:
        return self._state_manager

    @property
    def traffic_logger(self) -> Optional[TrafficLogger]:
        return self._traffic_logger

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        self._pub_socket.close()
        self._pull_socket.close()
        self._router_socket.close()
        self._ctx.term()
        if self._traffic_logger:
            self._traffic_logger.close()
        logger.info("MCPServer stopped")
