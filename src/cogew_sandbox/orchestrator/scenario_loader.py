"""
Scenario loader: parses Hydra YAML configs into scene geometry, platform configs,
emitter list, and node parameters.
"""
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

from ..scene_3d.coordinate import Position3D
from ..scene_3d.emitter_3d import Emitter3D, build_emitter_from_config
from ..scene_3d.platform import Platform, build_platform_from_config
from ..scene_3d.propagation import AntennaPattern
from ..scene_3d.scene_server import SensorParams

logger = logging.getLogger("cogew_sandbox.scenario_loader")


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_platform_config(platform_cfg_name: str, configs_dir: str) -> Dict:
    path = Path(configs_dir) / "platforms" / platform_cfg_name
    if path.exists():
        return load_yaml(str(path))
    return {}


class ScenarioConfig:
    """Parsed scenario configuration."""

    def __init__(self, scenario_path: str, configs_dir: str = "configs"):
        raw = load_yaml(scenario_path)
        self.raw = raw
        self._configs_dir = configs_dir

        scenario = raw.get("scenario", {})
        self.name = scenario.get("name", "unnamed")
        self.description = scenario.get("description", "")
        self.episode_len = scenario.get("episode_len", 500)
        self.seed = scenario.get("seed", 42)
        self.drone_destruction_step = scenario.get("drone_destruction_step", None)

        # Dual fusion
        df = raw.get("dual_fusion", {})
        self.dual_fusion_enabled = bool(df)
        self.novelty_threshold = df.get("novelty_threshold", 0.15)
        self.hysteresis_cycles = df.get("hysteresis_cycles", 3)
        self.initial_engine = df.get("initial_engine", "track")

        # Agent paths (optional; defaults in nodes/controller)
        agent = raw.get("agent", {})
        self.agent_local_gmm_path = agent.get("local_gmm_path")
        self.agent_cc_gmm_path = agent.get("cc_gmm_path")
        self.agent_track_path = agent.get("track_path")

        self.measurements = raw.get("measurements", [])

        logger.info("Loaded scenario: %s (%s)", self.name, self.description)

    def build_emitters(self) -> List[Emitter3D]:
        emitter_cfgs = self.raw.get("emitters", [])
        emitters = [build_emitter_from_config(cfg) for cfg in emitter_cfgs]
        logger.info("Built %d emitters", len(emitters))
        return emitters

    def build_platforms(self) -> List[Platform]:
        platform_cfgs = self.raw.get("platforms", [])
        platforms = [build_platform_from_config(cfg) for cfg in platform_cfgs]
        logger.info("Built %d platforms", len(platforms))
        return platforms

    def build_sensor_params(self) -> Dict[str, SensorParams]:
        """Load per-platform sensor parameters from platform config files.

        Scenario YAML can override individual sensor fields per platform via
        ``sensor_override`` keys on each platform entry.
        """
        params = {}
        for pcfg in self.raw.get("platforms", []):
            plat_id = pcfg["id"]
            config_file = pcfg.get("config", "")
            if config_file:
                plat_cfg = load_platform_config(config_file, self._configs_dir)
                sensor = plat_cfg.get("sensor", {})
            else:
                sensor = {}

            overrides = pcfg.get("sensor_override", {})
            merged = {**sensor, **overrides}

            params[plat_id] = SensorParams(
                M=int(merged.get("M", 8)),
                sigma_theta_rad=float(merged.get("sigma_theta_rad", 0.04)),
                sigma_phi_rad=float(merged.get("sigma_phi_rad", 0.02)),
                sigma_freq_hz=float(merged.get("sigma_freq_hz", 1e6)),
                p_miss=float(merged.get("p_miss", 0.1)),
                lambda_fa=float(merged.get("lambda_fa", 0.5)),
                noise_power=float(merged.get("noise_power", 0.01)),
                noise_floor_dbm=float(merged.get("noise_floor_dbm", -90.0)),
            )
        return params

    def get_popup_step(self) -> int:
        """Find the pop-up jammer activation step from emitter configs."""
        for ecfg in self.raw.get("emitters", []):
            if ecfg.get("type") == "popup":
                return ecfg.get("activation_step", 250)
        return -1
