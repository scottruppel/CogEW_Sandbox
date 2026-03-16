"""
Multi-process orchestrator: spawns and manages all sandbox components.

In the current architecture, all nodes run in-process (single-threaded
simulation loop) for simplicity and determinism. The MCP server runs
in a background thread. Future: multiprocessing with shared memory.
"""
import logging
import time
from typing import Dict, List, Optional

import numpy as np

from src.detection import Detection

from ..fusion_3d.adapter import FusionAdapter
from ..mcp.client import MCPClient
from ..mcp.server import MCPServer
from ..measurement.logger import MeasurementLogger
from ..measurement.metrics import MetricsCollector, SINRRecord
from ..measurement.report import generate_report, print_report, save_report
from ..nodes.aircraft_node import AircraftNode
from ..nodes.base_node import BaseNode
from ..nodes.beamforming_env_3d import (
    compute_sinr_from_fusion,
    compute_sinr_multinull,
    compute_sinr_multinull_from_angles,
)
from ..nodes.command_center import CommandCenterNode
from ..nodes.drone_node import DroneNode
from ..scene_3d.coordinate import relative_bearing_elevation_range
from ..scene_3d.scene_server import PlatformObservation, SceneServer
from .scenario_loader import ScenarioConfig

logger = logging.getLogger("cogew_sandbox.runner")


class SandboxRunner:
    """
    Orchestrates the full sandbox simulation.
    Manages scene server, MCP server, nodes, measurements, and lifecycle.
    """

    def __init__(
        self,
        scenario_config: ScenarioConfig,
        scene_server: SceneServer,
        mcp_server: Optional[MCPServer] = None,
        output_dir: str = "outputs",
        enable_mcp: bool = True,
    ):
        self.config = scenario_config
        self.scene = scene_server
        self.mcp_server = mcp_server
        self.output_dir = output_dir
        self._enable_mcp = enable_mcp

        self.nodes: Dict[str, BaseNode] = {}
        self.aircraft_nodes: Dict[str, AircraftNode] = {}
        self.drone_nodes: Dict[str, DroneNode] = {}
        self.command_center: Optional[CommandCenterNode] = None

        self.collector = MetricsCollector()
        self.logger = MeasurementLogger(
            output_dir=output_dir,
            scenario_name=scenario_config.name,
            seed=scenario_config.seed,
        )

        self._step = 0
        self._ref_aircraft_id: Optional[str] = None
        self._last_mcp_latency_idx = 0
        self._cc_per_ac_adapters: Dict[str, FusionAdapter] = {}
        self._cc_fused_states: Dict[str, np.ndarray] = {}
        self._cc_track_action: Optional[np.ndarray] = None  # from dual-fusion when on track path
        # Step-only local adapter for DSG: no accumulation, so metric compares
        # CC (full info) vs local (this step's detections only).
        self._local_step_adapters: Dict[str, FusionAdapter] = {}

    def add_aircraft(self, node: AircraftNode) -> None:
        self.nodes[node.node_id] = node
        self.aircraft_nodes[node.node_id] = node
        if self._ref_aircraft_id is None:
            self._ref_aircraft_id = node.node_id
        self._cc_per_ac_adapters[node.node_id] = FusionAdapter(
            fusion_kind=node._fusion.fusion_kind,
            state_dim=node._env_cfg.state_dim,
            M=node._M,
        )
        self._local_step_adapters[node.node_id] = FusionAdapter(
            fusion_kind=node._fusion.fusion_kind,
            state_dim=node._env_cfg.state_dim,
            M=node._M,
        )

    def add_drone(self, node: DroneNode) -> None:
        self.nodes[node.node_id] = node
        self.drone_nodes[node.node_id] = node

    def set_command_center(self, node: CommandCenterNode) -> None:
        self.command_center = node
        self.nodes[node.node_id] = node

    def _build_cc_state_for_aircraft(self, ac_id: str) -> np.ndarray:
        """
        Build a CC fused state expressed in the target aircraft's body frame.

        Uses scene-server emitter positions to compute body-frame bearings,
        then adds realistic noise (reduced vs local sensor, representing the
        accuracy improvement from multi-platform triangulation).
        """
        ac = self.aircraft_nodes[ac_id]
        platform = self.scene.platforms[ac_id]
        adapter = self._cc_per_ac_adapters[ac_id]
        rng = self.scene._rng

        cc_dets: List[Detection] = []
        for em in self.scene.emitters:
            if not em.active:
                continue
            theta, phi, range_m = relative_bearing_elevation_range(
                platform.position, platform.heading_rad, em.position,
            )
            # Reduced bearing noise: multi-platform fusion improves accuracy
            theta_noisy = theta + rng.normal(0, 0.02)
            phi_noisy = phi + rng.normal(0, 0.01)
            freq = em.get_freq_at_step(self._step)
            tx_pwr = em.get_tx_power_dbm_at_step(self._step)
            p_rough = tx_pwr - 20.0 * np.log10(max(range_m, 1.0)) - 20.0
            cc_dets.append(Detection(
                theta=theta_noisy,
                phi=phi_noisy,
                freq=freq,
                power_dbm=p_rough,
                classification=em.classification,
                confidence=0.95,
                timestamp=self.scene.time,
                node_id="command_center",
            ))

        # Reset so CC state is current-step only (no accumulation across steps).
        # Otherwise CC peaks blend old geometry and local (fresh) can beat CC → negative ceiling.
        adapter.reset()
        adapter.update(cc_dets)
        # DIAGNOSTIC — remove after fixing DSG
        threats = [adapter.query_threat(float(theta)) for theta in np.linspace(-np.pi / 2, np.pi / 2, 32)]
        n_comp = adapter.get_component_count()
        det_classes = [d.classification for d in cc_dets[:3]] if cc_dets else []
        print(
            f"[DSG DIAG] step={self._step} ac={ac_id} "
            f"n_dets={len(cc_dets)} n_components={n_comp} "
            f"max_threat={max(threats):.6e} dets_classes={det_classes}"
        )
        return adapter.get_state()

    def initialize(self) -> None:
        """Start MCP server and initialize all nodes."""
        if self.mcp_server and self._enable_mcp:
            self.mcp_server.start()
            time.sleep(0.1)  # let sockets bind

        for node in self.nodes.values():
            node.initialize()

        logger.info(
            "Runner initialized: %d nodes (%d aircraft, %d drones, cc=%s)",
            len(self.nodes), len(self.aircraft_nodes), len(self.drone_nodes),
            self.command_center is not None,
        )

    def run(self, num_steps: Optional[int] = None) -> None:
        """Run the full simulation loop."""
        steps = num_steps or self.config.episode_len
        logger.info("Starting simulation: %d steps", steps)

        for step in range(steps):
            self._step = step
            cycle_start = time.time()

            if (self.config.drone_destruction_step is not None
                    and step == self.config.drone_destruction_step):
                self._destroy_drones()

            observations = self.scene.tick()

            event = ""
            popup_step = self.config.get_popup_step()
            if popup_step > 0 and step == popup_step:
                event = "popup_activation"

            ref_R_true = None
            ref_ac: Optional[AircraftNode] = None

            # Build per-aircraft CC state (or dual-fusion active state when enabled)
            self._cc_track_action = None
            if self.command_center and self.command_center.alive:
                df = self.command_center.dual_fusion
                if df:
                    # Ingest all detections so dual_fusion.step() uses current step
                    for ac_id in self.aircraft_nodes:
                        if self.aircraft_nodes[ac_id].alive:
                            obs = observations.get(ac_id)
                            if obs is not None:
                                self.command_center.ingest_detections(obs.detections)
                    for dr_id in self.drone_nodes:
                        if self.drone_nodes[dr_id].alive:
                            obs = observations.get(dr_id)
                            if obs is not None:
                                self.command_center.ingest_detections(obs.detections)
                    state, active, track_action = df.step()
                    self._cc_track_action = track_action
                    for ac_id in self.aircraft_nodes:
                        if self.aircraft_nodes[ac_id].alive:
                            self._cc_fused_states[ac_id] = state
                else:
                    for ac_id in self.aircraft_nodes:
                        if self.aircraft_nodes[ac_id].alive:
                            self._cc_fused_states[ac_id] = self._build_cc_state_for_aircraft(ac_id)

            # ----- Local-only multi-null SINR (before any CC state is fed) -----
            # Compute using a dedicated step-only adapter so the metric is not contaminated
            # by CC-overridden state or by the node's accumulating fusion.
            local_multinull_by_ac: Dict[str, float] = {}
            local_null_angles_by_ac: Dict[str, List[float]] = {}
            for ac_id, ac_node in self.aircraft_nodes.items():
                if not ac_node.alive:
                    continue
                obs = observations.get(ac_id)
                if obs is None:
                    continue
                step_adapter = self._local_step_adapters[ac_id]
                assert step_adapter is not self._cc_per_ac_adapters.get(ac_id), (
                    "local step adapter must be a different instance than CC adapter"
                )
                step_adapter.reset()
                step_adapter.update(obs.detections)
                # DIAGNOSTIC — remove after fixing DSG
                threats_local = [step_adapter.query_threat(float(t)) for t in np.linspace(-np.pi / 2, np.pi / 2, 32)]
                n_comp_local = step_adapter.get_component_count()
                print(
                    f"[DSG DIAG LOCAL] step={self._step} ac={ac_id} "
                    f"n_dets={len(obs.detections)} n_components={n_comp_local} "
                    f"max_threat={max(threats_local):.6e}"
                )
                sinr_db, null_angles_rad = compute_sinr_multinull(
                    step_adapter, obs.R_true,
                    M=ac_node._M,
                    theta_desired=ac_node._theta_desired,
                    p_signal=ac_node._p_signal,
                )
                local_multinull_by_ac[ac_id] = sinr_db
                local_null_angles_by_ac[ac_id] = null_angles_rad

            # ----- Feed CC fused state to aircraft (closed-loop) -----
            if self.command_center and self._step > 0:
                for ac_id, ac_node in self.aircraft_nodes.items():
                    if ac_node.alive and ac_id in self._cc_fused_states:
                        cc_action = self._cc_track_action if self._cc_track_action is not None else None
                        ac_node.receive_fused_state(
                            self._cc_fused_states[ac_id],
                            cc_action=cc_action,
                        )

            # ----- Aircraft nodes -----
            for ac_id, ac_node in self.aircraft_nodes.items():
                if not ac_node.alive:
                    continue
                obs = observations.get(ac_id)
                if obs is None:
                    continue

                result = ac_node.process_tick(obs)
                sinr = result.get("sinr_db", 0.0)
                local_sinr = result.get("local_only_sinr_db", sinr)
                shadow_sinr = result.get("shadow_sinr_db", sinr)
                action = result.get("action", [0.0, 0.0])

                if ac_id == self._ref_aircraft_id:
                    ref_R_true = obs.R_true
                    ref_ac = ac_node

                primary_kind = ac_node._fusion.fusion_kind
                shadow_kind = ac_node._shadow_fusion.fusion_kind

                # CC-augmented multi-null SINR (runner's CC adapter, never gets obs.detections)
                local_multinull_sinr = local_multinull_by_ac.get(ac_id, local_sinr)
                cc_null_angles_rad: List[float] = []
                cc_multinull_sinr = sinr
                if ac_id in self._cc_per_ac_adapters:
                    cc_multinull_sinr, cc_null_angles_rad = compute_sinr_multinull(
                        self._cc_per_ac_adapters[ac_id], obs.R_true,
                        M=ac_node._M,
                        theta_desired=ac_node._theta_desired,
                        p_signal=ac_node._p_signal,
                    )
                # Diagnostic: log null angles for ref aircraft on steps 0 and 100 (persisted to run dir)
                if ac_id == self._ref_aircraft_id and step in (0, 100):
                    local_nulls_deg = [float(np.degrees(a)) for a in local_null_angles_by_ac.get(ac_id, [])]
                    cc_nulls_deg = [float(np.degrees(a)) for a in cc_null_angles_rad]
                    msg = (
                        f"step={step} local_null_angles_deg={local_nulls_deg} cc_null_angles_deg={cc_nulls_deg} "
                        f"local_sinr={local_multinull_sinr:.4f} cc_sinr={cc_multinull_sinr:.4f}"
                    )
                    logger.info("multinull_diag %s", msg)
                    diag_path = self.logger.output_dir / "multinull_diag.txt"
                    with open(diag_path, "a", encoding="utf-8") as f:
                        f.write(msg + "\n")

                # Agent's actual SINR (trained policy with CC fusion); used for DSG vs local baseline
                self.collector.record_sinr(SINRRecord(
                    step=step, timestamp=obs.timestamp,
                    platform_id=ac_id, sinr_db=sinr,
                    fusion_kind="agent", event=event,
                ))
                # Perfect LCMV with CC null angles (for reference / fusion gap)
                self.collector.record_sinr(SINRRecord(
                    step=step, timestamp=obs.timestamp,
                    platform_id=ac_id, sinr_db=cc_multinull_sinr,
                    fusion_kind=primary_kind, event=event,
                ))
                # Local-only: perfect LCMV with local null angles (baseline for DSG and ceiling)
                self.collector.record_sinr(SINRRecord(
                    step=step, timestamp=obs.timestamp,
                    platform_id=ac_id, sinr_db=local_multinull_sinr,
                    fusion_kind="local", event=event,
                ))
                # Theoretical ceiling: pure info value (CC nulls vs local nulls, LCMV only; no agent)
                if ac_id == self._ref_aircraft_id:
                    ceiling_delta_db = cc_multinull_sinr - local_multinull_sinr
                    self.collector.record_sinr(SINRRecord(
                        step=step, timestamp=obs.timestamp,
                        platform_id=ac_id, sinr_db=ceiling_delta_db,
                        fusion_kind="dsg_ceiling", event=event,
                    ))
                    self.logger.log_step(
                        step=step, timestamp=obs.timestamp, platform_id=ac_id,
                        fusion_kind="dsg_ceiling", sinr_db=ceiling_delta_db,
                        reward=0.0, theta_beam=0.0, theta_null=0.0, event=event,
                    )
                    # Oracle ceiling: LCMV with true jammer angles vs local (Phase 1 observability)
                    platform = self.scene.platforms[ac_id]
                    true_jammer_thetas: List[float] = []
                    for em in self.scene.emitters:
                        if not em.active:
                            continue
                        if getattr(em, "classification", None) != "jammer":
                            continue
                        theta, _, _ = relative_bearing_elevation_range(
                            platform.position, platform.heading_rad, em.position,
                        )
                        true_jammer_thetas.append(float(theta))
                    oracle_multinull_sinr = compute_sinr_multinull_from_angles(
                        true_jammer_thetas, obs.R_true,
                        M=ac_node._M,
                        theta_desired=ac_node._theta_desired,
                        p_signal=ac_node._p_signal,
                    )
                    ceiling_delta_oracle_db = oracle_multinull_sinr - local_multinull_sinr
                    self.collector.record_sinr(SINRRecord(
                        step=step, timestamp=obs.timestamp,
                        platform_id=ac_id, sinr_db=ceiling_delta_oracle_db,
                        fusion_kind="dsg_ceiling_oracle", event=event,
                    ))
                # Shadow fusion SINR
                self.collector.record_sinr(SINRRecord(
                    step=step, timestamp=obs.timestamp,
                    platform_id=ac_id, sinr_db=shadow_sinr,
                    fusion_kind=shadow_kind, event=event,
                ))

                self.logger.log_step(
                    step=step, timestamp=obs.timestamp, platform_id=ac_id,
                    fusion_kind="agent",
                    sinr_db=sinr, reward=result.get("reward", 0.0),
                    theta_beam=action[0], theta_null=action[1], event=event,
                )
                self.logger.log_step(
                    step=step, timestamp=obs.timestamp, platform_id=ac_id,
                    fusion_kind=primary_kind,
                    sinr_db=cc_multinull_sinr, reward=result.get("reward", 0.0),
                    theta_beam=action[0], theta_null=action[1], event=event,
                )
                self.logger.log_step(
                    step=step, timestamp=obs.timestamp, platform_id=ac_id,
                    fusion_kind="local",
                    sinr_db=local_multinull_sinr, reward=0.0,
                    theta_beam=0.0, theta_null=0.0, event=event,
                )

                if self.command_center and not self.command_center.dual_fusion:
                    self.command_center.ingest_detections(obs.detections)

            # ----- Drone nodes -----
            for dr_id, dr_node in self.drone_nodes.items():
                if not dr_node.alive:
                    continue
                obs = observations.get(dr_id)
                if obs is None:
                    continue
                dr_node.process_tick(obs)
                if self.command_center and not self.command_center.dual_fusion:
                    self.command_center.ingest_detections(obs.detections)

            # ----- Command center -----
            if self.command_center and self.command_center.alive:
                cc_obs = observations.get(self.command_center.node_id)
                if cc_obs is None:
                    cc_obs = PlatformObservation(
                        platform_id=self.command_center.node_id,
                        step=step, timestamp=self.scene.time,
                        R_true=np.zeros((1, 1), dtype=complex),
                        detections=[],
                    )
                cc_result = self.command_center.process_tick(cc_obs)

                # Per-aircraft CC state already built at step start (current-step geometry for ceiling)

                # Compute CC SINR using multi-source fusion + ref aircraft R_true
                if ref_R_true is not None and ref_ac is not None:
                    M = ref_ac._M
                    theta_d = ref_ac._theta_desired
                    p_sig = ref_ac._p_signal

                    cc_sinr, _ = compute_sinr_multinull(
                        self.command_center.multi_source_fusion.adapter,
                        ref_R_true, M=M, theta_desired=theta_d, p_signal=p_sig,
                    )

                    self.collector.record_sinr(SINRRecord(
                        step=step, timestamp=self.scene.time,
                        platform_id="command_center", sinr_db=cc_sinr,
                        fusion_kind="gmm", event=event,
                    ))

                    self.logger.log_step(
                        step=step, timestamp=self.scene.time,
                        platform_id="command_center",
                        fusion_kind="multi_source", sinr_db=cc_sinr,
                        event=event,
                    )

                    # Dual-fusion engine metrics
                    if self.command_center.dual_fusion:
                        df = self.command_center.dual_fusion
                        active = cc_result.get("active_engine", "track")
                        novelty = cc_result.get("novelty", 0.0)

                        gmm_sinr = compute_sinr_from_fusion(
                            df.gmm_adapter, ref_R_true,
                            M=M, theta_desired=theta_d, p_signal=p_sig,
                        )
                        track_sinr = compute_sinr_from_fusion(
                            df.track_adapter, ref_R_true,
                            M=M, theta_desired=theta_d, p_signal=p_sig,
                        )
                        dual_sinr = gmm_sinr if active == "gmm" else track_sinr

                        self.collector.record_sinr(SINRRecord(
                            step=step, timestamp=self.scene.time,
                            platform_id="command_center", sinr_db=gmm_sinr,
                            fusion_kind="dual_gmm", event=event,
                        ))
                        self.collector.record_sinr(SINRRecord(
                            step=step, timestamp=self.scene.time,
                            platform_id="command_center", sinr_db=track_sinr,
                            fusion_kind="dual_track", event=event,
                        ))
                        self.collector.record_sinr(SINRRecord(
                            step=step, timestamp=self.scene.time,
                            platform_id="command_center", sinr_db=dual_sinr,
                            fusion_kind="dual", event=event,
                        ))

                        self.logger.log_step(
                            step=step, timestamp=self.scene.time,
                            platform_id="command_center",
                            fusion_kind=f"dual_{active}", sinr_db=dual_sinr,
                            event=f"novelty={novelty:.4f}",
                        )

            # ----- MCP latency -----
            cycle_time = time.time() - cycle_start
            self.collector.record_sensing_cycle(cycle_time)
            if self.mcp_server and self.mcp_server.traffic_logger:
                all_lats = self.mcp_server.traffic_logger.latencies_ms
                new_lats = all_lats[self._last_mcp_latency_idx:]
                self._last_mcp_latency_idx = len(all_lats)
                for lat_ms in new_lats:
                    self.collector.record_mcp_latency(lat_ms / 1000.0)

            # Progress logging
            if step % 50 == 0:
                ac_sinrs = {
                    aid: an.last_sinr_db
                    for aid, an in self.aircraft_nodes.items()
                    if an.alive
                }
                logger.info("Step %d/%d | SINR: %s", step, steps, ac_sinrs)

        logger.info("Simulation complete: %d steps", steps)

    def _destroy_drones(self) -> None:
        """Destroy all drone nodes (expendable node simulation)."""
        for dr_id, dr_node in self.drone_nodes.items():
            if dr_node.alive:
                dr_node.destroy()
                self.scene.destroy_platform(dr_id)
                self.collector.record_node_loss(self._step)
                self.logger.log_event("node_destruction", {
                    "node_id": dr_id, "step": self._step,
                })

    def generate_report(self):
        """Generate and print the measurement report."""
        report = generate_report(
            collector=self.collector,
            scenario_name=self.config.name,
            seed=self.config.seed,
            total_steps=self._step,
            popup_step=self.config.get_popup_step(),
        )
        print_report(report)
        save_report(report, self.logger.output_dir)
        return report

    def shutdown(self) -> None:
        """Gracefully shut down all components."""
        for node in self.nodes.values():
            node.shutdown()
        if self.mcp_server:
            self.mcp_server.stop()
        self.logger.close()
        logger.info("Runner shutdown complete")
