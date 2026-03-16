"""
Fusion adapter: bridges 3D scene observations into the existing research
FusionLayer interface without modifying the upstream code.

The research fusion layers (TrackCatalogFusion, GMMTopologyFusion, OracleFusion)
operate on Detection objects with 1D bearings. This adapter:
1. Takes 3D-computed detections from scene_server and passes them directly
   (the Detection dataclass already carries theta/phi).
2. Wraps fusion creation and state retrieval.
3. Provides oracle R_true injection for OracleFusion.
"""
import logging
from typing import Dict, List, Optional

import numpy as np

from src.detection import Detection, FusionQuery
from src.fusion_interface import FusionLayer, build_grid_state
from src.track_catalog import TrackCatalogFusion
from src.gmm_topology import GMMTopologyFusion
from src.oracle_fusion import OracleFusion

logger = logging.getLogger("cogew_sandbox.fusion_adapter")


class FusionAdapter:
    """
    Wraps a research FusionLayer for use in the 3D sandbox.
    Handles creation, update, state retrieval, and oracle injection.
    """

    def __init__(
        self,
        fusion_kind: str,
        state_dim: int = 128,
        state_encoding: str = "grid",
        n_grid: int = 32,
        f0_hz: float = 2.4e9,
        threat_scale: float = 1.0,
        M: int = 8,
        noise_power: float = 0.01,
        theta_desired: float = 0.0,
        p_signal: float = 1.0,
    ):
        self.fusion_kind = fusion_kind
        self.state_dim = state_dim
        self.state_encoding = state_encoding
        self.n_grid = n_grid
        self.f0_hz = f0_hz
        self.threat_scale = threat_scale
        self.M = M
        self.noise_power = noise_power
        self.theta_desired = theta_desired
        self.p_signal = p_signal

        self._fusion = self._create_fusion(fusion_kind)
        logger.info("FusionAdapter created: kind=%s, encoding=%s", fusion_kind, state_encoding)

    def _create_fusion(self, kind: str) -> FusionLayer:
        """Instantiate the appropriate research fusion layer."""
        if kind == "track":
            return TrackCatalogFusion(
                state_dim=self.state_dim,
                state_encoding=self.state_encoding,
                n_grid=self.n_grid,
                f0_hz=self.f0_hz,
                threat_scale=self.threat_scale,
            )
        elif kind == "gmm":
            return GMMTopologyFusion(
                state_dim=self.state_dim,
                state_encoding=self.state_encoding,
                n_grid=self.n_grid,
                f0_hz=self.f0_hz,
                threat_scale=self.threat_scale,
            )
        elif kind == "oracle":
            return OracleFusion(
                state_dim=self.state_dim,
                M=self.M,
                noise_power=self.noise_power,
                state_encoding=self.state_encoding,
                n_grid=self.n_grid,
                f0_hz=self.f0_hz,
                threat_scale=self.threat_scale,
            )
        else:
            raise ValueError(f"Unknown fusion kind: {kind}")

    def update(self, detections: List[Detection]) -> None:
        """Feed 3D detections into the fusion layer."""
        self._fusion.update(detections)

    def set_oracle_truth(self, R_true: np.ndarray) -> None:
        """Inject ground-truth R_true for OracleFusion."""
        if isinstance(self._fusion, OracleFusion):
            self._fusion.set_R_true(R_true, self.theta_desired)

    def get_state(self) -> np.ndarray:
        """Get the fusion state vector (shape: (state_dim,))."""
        return self._fusion.get_state()

    def query_threat(self, theta: float, phi: float = 0.0) -> float:
        return self._fusion.query_threat(FusionQuery(theta, phi, self.f0_hz))

    def query_available_snr(self, theta: float, phi: float = 0.0) -> float:
        return self._fusion.query_available_snr(FusionQuery(theta, phi, self.f0_hz))

    def get_null_directions(self, threshold: float = 0.5) -> List[float]:
        return self._fusion.get_null_directions(threshold)

    def get_component_count(self) -> int:
        if hasattr(self._fusion, 'get_component_count'):
            return self._fusion.get_component_count()
        return 0

    @property
    def fusion(self) -> FusionLayer:
        return self._fusion

    def reset(self) -> None:
        """Reset fusion state for new episode."""
        self._fusion = self._create_fusion(self.fusion_kind)
