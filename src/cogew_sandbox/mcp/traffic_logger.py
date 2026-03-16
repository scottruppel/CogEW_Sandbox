"""
MCP Traffic Logger: captures every message with timestamps for latency analysis.
Produces data for MCP latency budget metric (PRD Metric 3).
"""
import csv
import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple

from .messages import MCPMessage

logger = logging.getLogger("cogew_sandbox.traffic_logger")


class TrafficLogger:
    """
    Logs all MCP traffic to CSV for post-hoc latency analysis.
    Each row: send_timestamp, recv_timestamp, latency_ms, msg_type, node_id, sequence, payload_bytes.
    """

    def __init__(self, output_dir: str = "outputs"):
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._path = self._output_dir / "mcp_traffic.csv"
        self._file = open(self._path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow([
            "send_timestamp", "recv_timestamp", "latency_ms",
            "msg_type", "node_id", "sequence", "payload_bytes",
        ])
        self._latencies: List[float] = []
        logger.info("TrafficLogger writing to %s", self._path)

    def log(self, msg: MCPMessage, recv_time: float) -> None:
        send_time = msg.timestamp
        latency_ms = (recv_time - send_time) * 1000.0
        self._latencies.append(latency_ms)

        payload_size = len(msg.serialize())
        self._writer.writerow([
            f"{send_time:.6f}",
            f"{recv_time:.6f}",
            f"{latency_ms:.3f}",
            msg.msg_type,
            msg.node_id,
            msg.sequence,
            payload_size,
        ])
        self._file.flush()

    @property
    def latencies_ms(self) -> List[float]:
        return list(self._latencies)

    @property
    def mean_latency_ms(self) -> float:
        if not self._latencies:
            return 0.0
        return sum(self._latencies) / len(self._latencies)

    @property
    def message_count(self) -> int:
        return len(self._latencies)

    def close(self) -> None:
        if self._file:
            self._file.close()
            self._file = None
