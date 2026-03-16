"""
Phase 1: Single Aircraft, Local Cognitive EW

Validates core technology in 3D geometry. One aircraft, local fusion,
adaptive beamforming against 5 jammers + 2 comm emitters.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "EW Experiments"))

from cogew_sandbox.scene_3d.emitter_3d import build_emitter_from_config
from cogew_sandbox.scene_3d.platform import build_platform_from_config
from cogew_sandbox.scene_3d.scene_server import SceneServer, SensorParams
from cogew_sandbox.nodes.aircraft_node import AircraftNode
from cogew_sandbox.orchestrator.scenario_loader import ScenarioConfig
from cogew_sandbox.orchestrator.runner import SandboxRunner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("phase1")


def main():
    configs_dir = str(Path(__file__).resolve().parent.parent / "configs")
    scenario_path = str(Path(configs_dir) / "scenarios" / "demo_phase1.yaml")

    config = ScenarioConfig(scenario_path, configs_dir)
    emitters = config.build_emitters()
    platforms = config.build_platforms()
    sensor_params = config.build_sensor_params()

    scene = SceneServer(
        emitters=emitters,
        platforms=platforms,
        sensor_params=sensor_params,
        dt_s=0.1,
        seed=config.seed,
    )

    # Single aircraft node with GMM fusion
    aircraft = AircraftNode(
        node_id="aircraft_1",
        fusion_kind="gmm",
        episode_len=config.episode_len,
    )
    aircraft.try_load_agent()

    runner = SandboxRunner(
        scenario_config=config,
        scene_server=scene,
        enable_mcp=False,
        output_dir="outputs",
    )
    runner.add_aircraft(aircraft)
    runner.initialize()
    runner.run()
    runner.generate_report()
    runner.shutdown()


if __name__ == "__main__":
    main()
