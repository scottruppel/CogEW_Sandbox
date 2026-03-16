"""
Aircraft Node (Tier 2): full phased array sensor, local fusion, RL beamforming.

Publishes detections via MCP and optionally ingests fused state from command center.
Uses local GMM agent when beamforming on own sensor data; CC GMM agent when
receiving CC-augmented fused state. Optional CC-provided action (from track agent)
is used when dual-fusion controller is on the track path.
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from src import array_model, beamformer

from ..fusion_3d.adapter import FusionAdapter
from ..scene_3d.scene_server import PlatformObservation
from .base_node import BaseNode
from .beamforming_env_3d import BeamformingEnv3D, Env3DConfig, compute_sinr_from_fusion

logger = logging.getLogger("cogew_sandbox.aircraft_node")

DEFAULT_CC_AGENT_PATH = "outputs/training_3d/ppo_cc_gmm.zip"


class AircraftNode(BaseNode):
    """
    Tier 2 aircraft: onboard sensor, local fusion (GMM/track), RL beamforming.
    Runs a shadow second fusion engine for Metric 2 (fusion gap) comparison.
    """

    def __init__(
        self,
        node_id: str,
        fusion_kind: str = "gmm",
        state_dim: int = 128,
        M: int = 8,
        theta_desired: float = 0.0,
        p_signal: float = 1.0,
        episode_len: int = 500,
        cc_agent_path: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(node_id=node_id, node_type="aircraft", tier="2", **kwargs)

        self._fusion = FusionAdapter(
            fusion_kind=fusion_kind,
            state_dim=state_dim,
            M=M,
        )
        shadow_kind = "track" if fusion_kind == "gmm" else "gmm"
        self._shadow_fusion = FusionAdapter(
            fusion_kind=shadow_kind,
            state_dim=state_dim,
            M=M,
        )
        self._env_cfg = Env3DConfig(
            state_dim=state_dim,
            M=M,
            theta_desired=theta_desired,
            p_signal=p_signal,
            episode_len=episode_len,
        )
        self._env = BeamformingEnv3D(fusion=self._fusion, cfg=self._env_cfg)
        self._M = M
        self._theta_desired = theta_desired
        self._p_signal = p_signal
        self._last_action = np.array([0.0, 0.0], dtype=np.float32)
        self._last_shadow_sinr_db = 0.0
        self._last_local_only_sinr_db = 0.0
        self._cc_fused_state: Optional[np.ndarray] = None
        self._cc_action: Optional[np.ndarray] = None  # from dual-fusion track agent when on track path
        self._agent = None  # local GMM agent
        self._cc_agent = None  # CC-quality agent (used when receiving fused state)
        self._cc_agent_path = cc_agent_path or DEFAULT_CC_AGENT_PATH

    def on_initialize(self) -> None:
        self._env.reset()

    def load_agent(self, agent) -> None:
        """Load a trained RL agent (e.g., PPO from Stable Baselines3) as local GMM agent."""
        self._agent = agent
        logger.info("Agent loaded for %s", self.node_id)

    def load_cc_agent_from_path(self, path: Union[str, Path]) -> bool:
        """Load CC-quality PPO agent from path. Returns True if loaded."""
        path = Path(path)
        if not path.exists():
            logger.warning("%s: CC agent path does not exist: %s", self.node_id, path)
            return False
        try:
            from stable_baselines3 import PPO
            self._cc_agent = PPO.load(str(path), device="cpu")
            logger.info("%s: loaded CC agent from %s", self.node_id, path)
            return True
        except Exception as e:
            logger.warning("%s: failed to load CC agent from %s: %s", self.node_id, path, e)
            return False

    def try_load_agent(
        self,
        search_dirs: Optional[List[str]] = None,
        model_name: Optional[str] = None,
        local_path: Optional[str] = None,
        cc_agent_path: Optional[str] = None,
    ) -> bool:
        """
        Search for a trained PPO model and load it if found. Optionally load CC agent from path.
        Returns True if at least the local model was loaded, False if falling back to heuristic.

        Search order for local agent:
          1. explicit local_path if provided
          2. {dir}/ppo_3d_{fusion_kind}.zip  (3D-trained, fusion-specific)
          3. {dir}/ppo_3d_{fusion_kind}      (SB3 no-extension variant)
          4. {dir}/{model_name}.zip          (explicit override)
          5. {dir}/model.zip                 (generic from EW Experiments train.py)
        """
        if search_dirs is None:
            search_dirs = [
                "outputs/training_3d",
                "models",
            ]

        if local_path and Path(local_path).exists():
            local_ok = self._load_from_path(Path(local_path))
        else:
            fusion_kind = self._fusion.fusion_kind
            candidates = [
                f"ppo_3d_{fusion_kind}.zip",
                f"ppo_3d_{fusion_kind}",
            ]
            if model_name:
                candidates.insert(0, f"{model_name}.zip")
                candidates.insert(1, model_name)
            candidates.append("model.zip")
            local_ok = False
            for d in search_dirs:
                for c in candidates:
                    p = Path(d) / c
                    if p.exists():
                        local_ok = self._load_from_path(p)
                        break
                if local_ok:
                    break

        if cc_agent_path:
            self.load_cc_agent_from_path(cc_agent_path)

        if not local_ok:
            logger.info(
                "%s: no trained model found, using heuristic (searched: %s)",
                self.node_id, search_dirs,
            )
        return local_ok

    def _load_from_path(self, path) -> bool:
        """Attempt to load a Stable Baselines3 PPO model from path."""
        try:
            from stable_baselines3 import PPO
            model = PPO.load(str(path), device="cpu")
            self._agent = model
            logger.info("%s: loaded trained agent from %s", self.node_id, path)
            return True
        except Exception as e:
            logger.warning("%s: failed to load model from %s: %s", self.node_id, path, e)
            return False

    def receive_fused_state(
        self,
        state: np.ndarray,
        cc_action: Optional[np.ndarray] = None,
    ) -> None:
        """
        Accept fused state from command center for closed-loop beamforming.
        When dual-fusion is on the track path, CC may pass the track agent's action
        here; if present, the node uses it instead of predicting.
        """
        self._cc_fused_state = state
        self._cc_action = cc_action

    def on_observation(self, obs: PlatformObservation) -> Dict:
        """
        Process observation: update fusion, run RL agent, compute SINR.
        If CC fused state is available, the RL agent sees the richer multi-source
        representation. Local-only SINR is computed in parallel for metric comparison.
        """
        self._env.receive_observation(obs)
        self._shadow_fusion.update(obs.detections)

        # Inject CC fused state so the RL agent sees the multi-source picture
        if self._cc_fused_state is not None:
            self._env.set_override_state(self._cc_fused_state)
        else:
            self._env.set_override_state(None)

        # Get action: CC-provided (track path), CC agent, local agent, or heuristic
        if self._cc_action is not None:
            action = np.asarray(self._cc_action, dtype=np.float32).ravel()
        elif self._cc_fused_state is not None and self._cc_agent is not None:
            gym_obs = self._env._build_obs()
            action, _ = self._cc_agent.predict(gym_obs, deterministic=True)
        elif self._agent is not None:
            gym_obs = self._env._build_obs()
            action, _ = self._agent.predict(gym_obs, deterministic=True)
        else:
            action = self._heuristic_action(obs)

        # Clear override before step() so fusion.update() inside step
        # doesn't conflict; step() will use the obs we already built
        gym_obs, reward, terminated, truncated, info = self._env.step(action)
        self._last_action = np.asarray(action, dtype=np.float32)

        # Local-only SINR baseline: what would this aircraft achieve
        # using only its own fusion? Used for distributed sensing gain.
        local_sinr = compute_sinr_from_fusion(
            self._fusion, obs.R_true,
            M=self._M, theta_desired=self._theta_desired, p_signal=self._p_signal,
        )
        self._last_local_only_sinr_db = local_sinr

        # Shadow SINR: what would the *other* fusion engine achieve?
        shadow_sinr = compute_sinr_from_fusion(
            self._shadow_fusion, obs.R_true,
            M=self._M, theta_desired=self._theta_desired, p_signal=self._p_signal,
        )
        self._last_shadow_sinr_db = shadow_sinr

        return {
            "sinr_db": info.get("sinr_db", 0.0),
            "local_only_sinr_db": local_sinr,
            "shadow_sinr_db": shadow_sinr,
            "reward": reward,
            "action": action.tolist() if hasattr(action, 'tolist') else list(action),
            "fusion_state": self._fusion.get_state(),
        }

    def _heuristic_action(self, obs: PlatformObservation) -> np.ndarray:
        """
        Simple heuristic: steer beam toward desired direction,
        place null toward strongest detected threat.
        """
        theta_beam = self._theta_desired
        theta_null = 0.0

        jammer_dets = [d for d in obs.detections
                       if d.classification in ("jammer", "unknown") and d.confidence > 0.3]
        if jammer_dets:
            strongest = max(jammer_dets, key=lambda d: d.power_dbm)
            theta_null = strongest.theta

        return np.array([theta_beam, theta_null], dtype=np.float32)

    @property
    def fusion_adapter(self) -> FusionAdapter:
        return self._fusion

    @property
    def shadow_fusion_adapter(self) -> FusionAdapter:
        return self._shadow_fusion

    @property
    def last_sinr_db(self) -> float:
        return self._env.last_sinr_db

    @property
    def last_shadow_sinr_db(self) -> float:
        return self._last_shadow_sinr_db
