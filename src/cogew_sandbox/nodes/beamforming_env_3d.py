"""
3D Beamforming Environment: wraps the research BeamformingEnv for 3D geometry.

Instead of using the 1D Scene directly, this env takes per-tick observations
from the SceneServer (R_true + detections computed from 3D propagation) and
feeds them through the same fusion -> grid state -> RL action -> SINR pipeline.
"""
import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src import array_model, beamformer
from src.oracle_fusion import OracleFusion

from ..fusion_3d.adapter import FusionAdapter
from ..scene_3d.scene_server import PlatformObservation

logger = logging.getLogger("cogew_sandbox.beamforming_env_3d")

_SCAN_ANGLES = np.linspace(-np.pi / 2, np.pi / 2, 91)


def compute_sinr_from_fusion(
    adapter: FusionAdapter,
    R_true: np.ndarray,
    M: int = 8,
    theta_desired: float = 0.0,
    p_signal: float = 1.0,
) -> float:
    """
    Compute SINR by using a fusion adapter's threat estimate to choose the
    null direction, then running the LCMV beamformer against R_true.

    This enables comparing different fusion engines (GMM vs track) on the
    same observation: better threat estimates → smarter null placement → higher SINR.
    """
    threats = np.array([adapter.query_threat(float(a)) for a in _SCAN_ANGLES])

    # Mask angles too close to the desired signal direction
    mask = np.abs(_SCAN_ANGLES - theta_desired) < 0.1
    threats[mask] = -1e10

    theta_null = float(_SCAN_ANGLES[np.argmax(threats)])

    w = beamformer.mvdr_bridge(theta_desired, theta_null, M, R_true)

    a_sig = array_model.steering_vector(theta_desired, M)
    R_signal = p_signal * np.outer(a_sig, a_sig.conj())
    w = np.asarray(w, dtype=complex).ravel()
    sig_power = float(np.real(w.conj() @ R_signal @ w))
    int_noise = float(np.real(w.conj() @ R_true @ w))
    if int_noise <= 1e-20:
        return 50.0
    return 10.0 * np.log10(sig_power / int_noise + 1e-20)


def compute_sinr_multinull(
    adapter: FusionAdapter,
    R_true: np.ndarray,
    M: int = 8,
    theta_desired: float = 0.0,
    p_signal: float = 1.0,
    threat_threshold: Optional[float] = None,
) -> Tuple[float, List[float]]:
    """
    Multi-null SINR: place nulls at angles where adapter threat is above threshold.

    Null angles are derived from the adapter's grid-encoded state (first n_grid
    elements of get_state()), not from query_threat. The 3D GMM's raw density
    is astronomically small (determinant includes freq variance ~1e12), so
    query_threat is numerically useless for thresholding. The grid state is
    the same representation the RL agent uses and is in a usable range.

    Returns (sinr_db, null_angles_rad).
    """
    n_grid = getattr(adapter, "n_grid", 32)
    state = adapter.get_state()
    threat_profile = np.asarray(state[:n_grid], dtype=np.float64)
    grid_angles = np.linspace(-np.pi / 2, np.pi / 2, n_grid)

    peak_max = float(np.max(threat_profile))
    if threat_threshold is not None:
        threshold = threat_threshold
    elif peak_max > 1e-6:
        threshold = peak_max * 0.1
    else:
        # Grid may still be tiny (3D GMM scale); use relative threshold
        threshold = peak_max * 0.1 if peak_max > 0 else 0.0

    if peak_max <= 0 or threshold <= 0:
        w = beamformer.mvdr_weights(R_true, theta_desired, M)
        null_angles_rad = []
    else:
        mask = threat_profile > threshold
        if not np.any(mask):
            w = beamformer.mvdr_weights(R_true, theta_desired, M)
            null_angles_rad = []
        else:
            values = threat_profile[mask]
            angles_at_peaks = grid_angles[mask]
            order = np.argsort(values)[::-1]
            null_angles_rad = list(angles_at_peaks[order[: max(M - 2, 1)]])
            # Remove angles too close to desired beam
            null_angles_rad = [
                a for a in null_angles_rad
                if abs(a - theta_desired) > 0.1
            ]
            if not null_angles_rad:
                w = beamformer.mvdr_weights(R_true, theta_desired, M)
                null_angles_rad = []
            else:
                w = beamformer.lcmv_multi_null(
                    R_true, theta_desired, null_angles_rad, M
                )

    a_sig = array_model.steering_vector(theta_desired, M)
    R_signal = p_signal * np.outer(a_sig, a_sig.conj())
    w = np.asarray(w, dtype=complex).ravel()
    sig_power = float(np.real(w.conj() @ R_signal @ w))
    int_noise = float(np.real(w.conj() @ R_true @ w))
    if int_noise <= 1e-20:
        sinr_db = 50.0
    else:
        sinr_db = 10.0 * np.log10(sig_power / int_noise + 1e-20)
    return (float(sinr_db), null_angles_rad)


def compute_sinr_multinull_from_angles(
    null_angles_rad: List[float],
    R_true: np.ndarray,
    M: int = 8,
    theta_desired: float = 0.0,
    p_signal: float = 1.0,
) -> float:
    """
    Multi-null SINR using an explicit list of null angles (no adapter).

    Used for oracle ceiling: LCMV with true jammer bearings vs local nulls.
    Filters nulls too close to desired beam and caps at M-2; same SINR formula
    as compute_sinr_multinull.
    """
    nulls = [
        a for a in null_angles_rad
        if abs(a - theta_desired) > 0.1
    ][: max(M - 2, 1)]
    if not nulls:
        w = beamformer.mvdr_weights(R_true, theta_desired, M)
    else:
        w = beamformer.lcmv_multi_null(R_true, theta_desired, nulls, M)
    a_sig = array_model.steering_vector(theta_desired, M)
    R_signal = p_signal * np.outer(a_sig, a_sig.conj())
    w = np.asarray(w, dtype=complex).ravel()
    sig_power = float(np.real(w.conj() @ R_signal @ w))
    int_noise = float(np.real(w.conj() @ R_true @ w))
    if int_noise <= 1e-20:
        return 50.0
    return float(10.0 * np.log10(sig_power / int_noise + 1e-20))


@dataclass
class Env3DConfig:
    state_dim: int = 128
    M: int = 8
    theta_desired: float = 0.0
    p_signal: float = 1.0
    sinr_threshold_db: float = 10.0
    alpha_smooth: float = 0.05
    episode_len: int = 500


class BeamformingEnv3D(gym.Env):
    """
    Gymnasium environment for 3D adaptive beamforming.

    Unlike the research env, this does not own the scene. Instead, it receives
    PlatformObservation objects from the scene server each step. The env handles
    fusion update, state construction, beamformer bridge, and SINR computation.
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        fusion: FusionAdapter,
        cfg: Optional[Env3DConfig] = None,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.fusion = fusion
        self.cfg = cfg or Env3DConfig()

        obs_dim = self.cfg.state_dim + 4
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([-np.pi / 2, -np.pi / 2], dtype=np.float32),
            high=np.array([np.pi / 2, np.pi / 2], dtype=np.float32),
            dtype=np.float32,
        )

        self._t = 0
        self._sinr_prev_db = 0.0
        self._prev_action = np.array([0.0, 0.0], dtype=np.float32)
        self._last_obs: Optional[PlatformObservation] = None
        self._last_sinr_db = 0.0
        self._override_state: Optional[np.ndarray] = None

    def set_override_state(self, state: Optional[np.ndarray]) -> None:
        """Inject an external state (e.g. CC fused) to replace local fusion state."""
        self._override_state = state

    def _build_obs(self) -> np.ndarray:
        if self._override_state is not None:
            state = self._override_state.astype(np.float32, copy=False)
        else:
            state = self.fusion.get_state().astype(np.float32, copy=False)
        extras = np.array([
            float(self.cfg.theta_desired),
            float(self._sinr_prev_db),
            float(self._prev_action[0]),
            float(self._prev_action[1]),
        ], dtype=np.float32)
        return np.concatenate([state, extras])

    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        self._t = 0
        self._sinr_prev_db = 0.0
        self._prev_action[:] = 0.0
        self._last_obs = None
        self.fusion.reset()
        return self._build_obs(), {}

    def receive_observation(self, obs: PlatformObservation) -> None:
        """Receive a new observation from the scene server."""
        self._last_obs = obs

    def step(self, action):
        """
        Execute one step: update fusion with latest observation, compute beamformer
        weights, measure SINR, return reward.
        """
        action = np.asarray(action, dtype=np.float32).ravel()
        theta_beam = float(action[0])
        theta_null = float(action[1])

        if self._last_obs is None:
            return self._build_obs(), 0.0, False, False, {"sinr_db": 0.0}

        obs = self._last_obs
        R_true = obs.R_true

        # Oracle gets ground truth
        self.fusion.set_oracle_truth(R_true)

        # Update fusion with latest detections
        self.fusion.update(obs.detections)

        # Compute beamformer weights via LCMV bridge
        w = beamformer.mvdr_bridge(theta_beam, theta_null, self.cfg.M, R_true)

        # SINR from ground truth.
        # R_true contains only interference + noise (no SOI), so
        # SINR = w^H R_signal w / w^H R_true w  (not R_true - R_signal).
        a_sig = array_model.steering_vector(self.cfg.theta_desired, self.cfg.M)
        R_signal = self.cfg.p_signal * np.outer(a_sig, a_sig.conj())
        w = np.asarray(w, dtype=complex).ravel()
        sig_power = float(np.real(w.conj() @ R_signal @ w))
        int_noise_power = float(np.real(w.conj() @ R_true @ w))
        if int_noise_power <= 1e-20:
            sinr_db = 50.0
        else:
            sinr_db = 10.0 * np.log10(sig_power / int_noise_power + 1e-20)

        # Reward
        smooth_pen = float(np.sum((action - self._prev_action) ** 2))
        reward = float(sinr_db - self.cfg.sinr_threshold_db - self.cfg.alpha_smooth * smooth_pen)

        self._sinr_prev_db = float(sinr_db)
        self._last_sinr_db = float(sinr_db)
        self._prev_action = action.copy()
        self._t += 1

        terminated = False
        truncated = self._t >= self.cfg.episode_len
        info = {"sinr_db": float(sinr_db), "smooth_pen": smooth_pen, "step": self._t}

        return self._build_obs(), reward, terminated, truncated, info

    @property
    def last_sinr_db(self) -> float:
        return self._last_sinr_db
