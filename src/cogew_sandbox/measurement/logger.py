"""
Measurement logging: timestamped CSV + structured JSON output.

All measurements logged with timestamps, platform IDs, scenario parameters,
and random seeds for exact reproduction.
"""
import csv
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("cogew_sandbox.measurement_logger")


class MeasurementLogger:
    """
    Logs measurement data to CSV and JSON files.
    Produces output compatible with publication_analysis aggregation.
    """

    def __init__(
        self,
        output_dir: str = "outputs",
        scenario_name: str = "unnamed",
        seed: int = 42,
    ):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._run_id = f"{timestamp}_{scenario_name}_seed{seed}"
        self._output_dir = Path(output_dir) / self._run_id
        self._output_dir.mkdir(parents=True, exist_ok=True)

        self._csv_path = self._output_dir / "metrics.csv"
        self._config_path = self._output_dir / "run_config.yaml"
        self._events_path = self._output_dir / "events.jsonl"

        self._csv_file = None
        self._csv_writer = None
        self._csv_fields = [
            "step", "timestamp", "platform_id", "fusion_kind",
            "sinr_db", "reward", "theta_beam", "theta_null", "event",
        ]
        self._init_csv()

        logger.info("MeasurementLogger: output_dir=%s", self._output_dir)

    def _init_csv(self) -> None:
        self._csv_file = open(self._csv_path, "w", newline="")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._csv_fields)
        self._csv_writer.writeheader()

    def log_step(
        self,
        step: int,
        timestamp: float,
        platform_id: str,
        fusion_kind: str,
        sinr_db: float,
        reward: float = 0.0,
        theta_beam: float = 0.0,
        theta_null: float = 0.0,
        event: str = "",
    ) -> None:
        row = {
            "step": step,
            "timestamp": f"{timestamp:.4f}",
            "platform_id": platform_id,
            "fusion_kind": fusion_kind,
            "sinr_db": f"{sinr_db:.4f}",
            "reward": f"{reward:.4f}",
            "theta_beam": f"{theta_beam:.4f}",
            "theta_null": f"{theta_null:.4f}",
            "event": event,
        }
        self._csv_writer.writerow(row)
        self._csv_file.flush()

    def log_event(self, event_type: str, data: Dict[str, Any]) -> None:
        record = {
            "type": event_type,
            "timestamp": datetime.now().isoformat(),
            **data,
        }
        with open(self._events_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def save_config(self, config: Dict[str, Any]) -> None:
        import yaml
        with open(self._config_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False)

    def close(self) -> None:
        if self._csv_file:
            self._csv_file.close()
            self._csv_file = None

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    @property
    def run_id(self) -> str:
        return self._run_id

    def __del__(self):
        self.close()
