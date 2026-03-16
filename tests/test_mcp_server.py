"""Tests for MCP message protocol and state manager."""
import numpy as np
import pytest
import time

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cogew_sandbox.mcp.messages import (
    MCPMessage, MessageType,
    make_detection_pub, make_fusion_query, make_fusion_response,
    make_state_update, make_node_register, make_heartbeat,
    detection_to_dict, dict_to_detection,
)
from cogew_sandbox.mcp.state_manager import StateManager


class TestMCPMessages:
    def test_serialize_deserialize(self):
        msg = MCPMessage(
            msg_type="test", node_id="node_1", sequence=1,
            payload={"key": "value"},
        )
        raw = msg.serialize()
        recovered = MCPMessage.deserialize(raw)
        assert recovered.msg_type == "test"
        assert recovered.node_id == "node_1"
        assert recovered.sequence == 1
        assert recovered.payload["key"] == "value"

    def test_detection_pub(self):
        msg = make_detection_pub(
            node_id="ac1", sequence=5,
            detections=[{"theta": 0.1, "phi": 0.0, "freq": 2.4e9,
                         "power_dbm": -50, "classification": "jammer",
                         "confidence": 0.8, "timestamp": 1.0, "node_id": "ac1"}],
            platform_position=[0, 0, 8000],
        )
        assert msg.msg_type == MessageType.DETECTION_PUB.value
        raw = msg.serialize()
        recovered = MCPMessage.deserialize(raw)
        assert len(recovered.payload["detections"]) == 1

    def test_fusion_query(self):
        msg = make_fusion_query("ac1", 10)
        assert msg.msg_type == MessageType.FUSION_QUERY.value

    def test_fusion_response(self):
        state = list(np.zeros(128))
        msg = make_fusion_response("cc", 10, state, "gmm")
        raw = msg.serialize()
        recovered = MCPMessage.deserialize(raw)
        assert len(recovered.payload["state_vector"]) == 128

    def test_state_update(self):
        msg = make_state_update("ac1", 5, sinr_db=15.3, beam_theta=0.2)
        assert msg.payload["sinr_db"] == 15.3

    def test_node_register(self):
        msg = make_node_register("ac1", "aircraft", "2", ["sensor", "fusion"])
        assert msg.payload["tier"] == "2"

    def test_heartbeat(self):
        msg = make_heartbeat("ac1", 100)
        assert msg.msg_type == MessageType.NODE_HEARTBEAT.value


class TestDetectionConversion:
    def test_roundtrip(self):
        from src.detection import Detection
        det = Detection(
            theta=0.5, phi=0.1, freq=2.4e9, power_dbm=-50,
            classification="jammer", confidence=0.8,
            timestamp=1.23, node_id="ac1",
        )
        d = detection_to_dict(det)
        recovered = dict_to_detection(d)
        assert abs(recovered.theta - 0.5) < 1e-10
        assert recovered.node_id == "ac1"


class TestStateManager:
    def test_register_deregister(self):
        sm = StateManager()
        sm.register_node("ac1", {"node_type": "aircraft", "tier": "2"})
        assert sm.node_count == 1
        sm.deregister_node("ac1")
        assert sm.node_count == 0

    def test_heartbeat(self):
        sm = StateManager(timeout_s=1.0)
        sm.register_node("ac1", {"node_type": "aircraft"})
        sm.heartbeat("ac1", time.time())
        assert len(sm.get_active_nodes()) == 1

    def test_timeout(self):
        sm = StateManager(timeout_s=0.01)
        sm.register_node("ac1", {"node_type": "aircraft"})
        sm.heartbeat("ac1", time.time() - 1.0)  # old heartbeat
        time.sleep(0.02)
        assert "ac1" in sm.get_timed_out_nodes()

    def test_detection_count(self):
        sm = StateManager()
        sm.register_node("ac1", {})
        sm.record_detection("ac1", 1.0)
        sm.record_detection("ac1", 2.0)
        node = sm.get_node("ac1")
        assert node.detection_count == 2

    def test_state_update(self):
        sm = StateManager()
        sm.register_node("ac1", {})
        sm.update_node_state("ac1", {"sinr_db": 15.5, "health": "degraded"})
        node = sm.get_node("ac1")
        assert node.sinr_db == 15.5
        assert node.health == "degraded"
