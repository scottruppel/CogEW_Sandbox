"""
Dual-fusion meta-controller: runs GMM and track catalog fusion in parallel,
switches between them based on grid state vector novelty (L2 distance).

When novelty is high (transient event like pop-up jammer), GMM provides faster
adaptation. When environment is stable, track catalog provides higher steady-state
accuracy. On the track path, the trained track agent is used instead of a heuristic.
"""
import logging
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from src.detection import Detection
from .adapter import FusionAdapter

logger = logging.getLogger("cogew_sandbox.dual_fusion")

DEFAULT_TRACK_AGENT_PATH = "outputs/training_3d/ppo_track.zip"


class ActiveEngine(Enum):
    GMM = "gmm"
    TRACK = "track"


class DualFusionController:
    """
    Runs GMM and track catalog fusion engines in parallel.
    Meta-controller switches based on state vector novelty.
    """

    def __init__(
        self,
        state_dim: int = 128,
        state_encoding: str = "grid",
        n_grid: int = 32,
        f0_hz: float = 2.4e9,
        threat_scale: float = 1.0,
        novelty_threshold: float = 0.15,
        hysteresis_cycles: int = 3,
        initial_engine: str = "track",
        track_agent_path: Optional[Union[str, Path]] = None,
    ):
        self._state_dim = state_dim
        self._gmm = FusionAdapter(
            fusion_kind="gmm",
            state_dim=state_dim,
            state_encoding=state_encoding,
            n_grid=n_grid,
            f0_hz=f0_hz,
            threat_scale=threat_scale,
        )
        self._track = FusionAdapter(
            fusion_kind="track",
            state_dim=state_dim,
            state_encoding=state_encoding,
            n_grid=n_grid,
            f0_hz=f0_hz,
            threat_scale=threat_scale,
        )

        self._novelty_threshold = novelty_threshold
        self._hysteresis_cycles = hysteresis_cycles
        self._active = ActiveEngine(initial_engine)

        # State history for novelty detection
        self._prev_gmm_state: Optional[np.ndarray] = None
        self._prev_track_state: Optional[np.ndarray] = None
        self._high_novelty_count = 0
        self._low_novelty_count = 0

        # Logging
        self._switch_history: List[Dict] = []
        self._novelty_history: List[float] = []

        self._track_agent = None
        path = track_agent_path or DEFAULT_TRACK_AGENT_PATH
        if path and Path(path).exists():
            try:
                from stable_baselines3 import PPO
                self._track_agent = PPO.load(str(path), device="cpu")
                logger.info("DualFusionController: loaded track agent from %s", path)
            except Exception as e:
                logger.warning("DualFusionController: failed to load track agent from %s: %s", path, e)

        logger.info(
            "DualFusionController: threshold=%.3f, hysteresis=%d, initial=%s",
            novelty_threshold, hysteresis_cycles, initial_engine,
        )

    def update(self, detections: List[Detection]) -> None:
        """Feed detections into both engines."""
        self._gmm.update(detections)
        self._track.update(detections)

    def step(self) -> Tuple[np.ndarray, ActiveEngine, Optional[np.ndarray]]:
        """
        Evaluate novelty and decide which engine drives beamforming.
        Returns (active_state_vector, active_engine, track_action_or_none).
        When active is TRACK and the track agent is loaded, track_action is the
        agent's action; otherwise None (aircraft use their own agent on the state).
        """
        gmm_state = self._gmm.get_state()
        track_state = self._track.get_state()

        novelty = self._compute_novelty(gmm_state)
        self._novelty_history.append(novelty)

        self._update_switching_logic(novelty)

        self._prev_gmm_state = gmm_state.copy()
        self._prev_track_state = track_state.copy()

        track_action: Optional[np.ndarray] = None
        if self._active == ActiveEngine.TRACK and self._track_agent is not None:
            obs = self._build_track_obs(track_state)
            track_action, _ = self._track_agent.predict(obs, deterministic=True)
            track_action = np.asarray(track_action, dtype=np.float32).ravel()

        if self._active == ActiveEngine.GMM:
            return gmm_state, self._active, None
        return track_state, self._active, track_action

    def _build_track_obs(self, track_state: np.ndarray) -> np.ndarray:
        """Build (132,) obs from track grid state for the track agent (state + 4 extras)."""
        state = np.asarray(track_state, dtype=np.float32).ravel()
        if len(state) != self._state_dim:
            state = np.resize(state, self._state_dim)
        extras = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.concatenate([state, extras])

    def _compute_novelty(self, current_state: np.ndarray) -> float:
        """L2 distance between consecutive GMM state vectors, normalized."""
        if self._prev_gmm_state is None:
            return 0.0
        diff = current_state - self._prev_gmm_state
        return float(np.linalg.norm(diff) / max(np.linalg.norm(current_state), 1e-8))

    def _update_switching_logic(self, novelty: float) -> None:
        """Hysteresis-based switching between GMM and track catalog."""
        prev_active = self._active

        if novelty > self._novelty_threshold:
            self._high_novelty_count += 1
            self._low_novelty_count = 0
        else:
            self._low_novelty_count += 1
            self._high_novelty_count = 0

        if (self._active == ActiveEngine.TRACK
                and self._high_novelty_count >= self._hysteresis_cycles):
            self._active = ActiveEngine.GMM
            logger.info("Switching to GMM (novelty=%.4f)", novelty)

        elif (self._active == ActiveEngine.GMM
              and self._low_novelty_count >= self._hysteresis_cycles):
            self._active = ActiveEngine.TRACK
            logger.info("Switching to Track (novelty=%.4f)", novelty)

        if self._active != prev_active:
            self._switch_history.append({
                "from": prev_active.value,
                "to": self._active.value,
                "novelty": novelty,
                "step": len(self._novelty_history),
            })

    @property
    def gmm_state(self) -> np.ndarray:
        return self._gmm.get_state()

    @property
    def track_state(self) -> np.ndarray:
        return self._track.get_state()

    @property
    def active_engine(self) -> ActiveEngine:
        return self._active

    @property
    def switch_history(self) -> List[Dict]:
        return self._switch_history

    @property
    def novelty_history(self) -> List[float]:
        return self._novelty_history

    @property
    def gmm_adapter(self) -> FusionAdapter:
        return self._gmm

    @property
    def track_adapter(self) -> FusionAdapter:
        return self._track

    def reset(self) -> None:
        self._gmm.reset()
        self._track.reset()
        self._prev_gmm_state = None
        self._prev_track_state = None
        self._high_novelty_count = 0
        self._low_novelty_count = 0
        self._switch_history.clear()
        self._novelty_history.clear()
