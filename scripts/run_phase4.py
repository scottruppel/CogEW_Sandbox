"""
Phase 4: Dual-Fusion with Live Switching

Full scenario: all platforms, dual-fusion meta-controller at command center.
Demonstrates switching gain and best-of-both-worlds SINR profile.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "EW Experiments"))

from cogew_sandbox.mcp.server import MCPServer
from cogew_sandbox.mcp.client import MCPClient
from cogew_sandbox.scene_3d.scene_server import SceneServer
from cogew_sandbox.nodes.aircraft_node import AircraftNode
from cogew_sandbox.nodes.drone_node import DroneNode
from cogew_sandbox.nodes.command_center import CommandCenterNode
from cogew_sandbox.orchestrator.scenario_loader import ScenarioConfig
from cogew_sandbox.orchestrator.runner import SandboxRunner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("phase4")


def main():
    configs_dir = str(Path(__file__).resolve().parent.parent / "configs")
    scenario_path = str(Path(configs_dir) / "scenarios" / "demo_phase4.yaml")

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

    mcp_server = MCPServer(output_dir="outputs")

    cc_path = getattr(config, "agent_cc_gmm_path", None)
    local_path = getattr(config, "agent_local_gmm_path", None)
    track_path = getattr(config, "agent_track_path", None)
    ac1 = AircraftNode(
        node_id="aircraft_1",
        fusion_kind="gmm",
        episode_len=config.episode_len,
        cc_agent_path=cc_path,
        mcp_client=MCPClient("aircraft_1"),
    )
    ac2 = AircraftNode(
        node_id="aircraft_2",
        fusion_kind="track",
        episode_len=config.episode_len,
        cc_agent_path=cc_path,
        mcp_client=MCPClient("aircraft_2"),
    )
    ac1.try_load_agent(local_path=local_path, cc_agent_path=cc_path)
    ac2.try_load_agent(local_path=local_path, cc_agent_path=cc_path)

    drone = DroneNode(
        node_id="drone_1",
        mcp_client=MCPClient("drone_1"),
    )
    track_path = getattr(config, "agent_track_path", None)
    cc = CommandCenterNode(
        node_id="command_center",
        fusion_kind="gmm",
        enable_dual_fusion=True,
        novelty_threshold=config.novelty_threshold,
        hysteresis_cycles=config.hysteresis_cycles,
        track_agent_path=track_path,
        mcp_client=MCPClient("command_center"),
    )

    runner = SandboxRunner(
        scenario_config=config,
        scene_server=scene,
        mcp_server=mcp_server,
        enable_mcp=True,
        output_dir="outputs",
    )
    runner.add_aircraft(ac1)
    runner.add_aircraft(ac2)
    runner.add_drone(drone)
    runner.set_command_center(cc)
    runner.initialize()
    runner.run()
    runner.generate_report()
    runner.shutdown()


if __name__ == "__main__":
    main()
