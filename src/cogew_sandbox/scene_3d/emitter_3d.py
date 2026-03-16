"""
3D emitter models for the sandbox scene.

Extends the 1D research emitters with 3D position, transmit power,
antenna patterns, and dynamic behaviors (sweep, hop, pop-up).
All 7 emitter types from PRD Section 4.2: J1-J5 (jammers), C1-C2 (comm).
"""
import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .coordinate import Position3D
from .propagation import AntennaPattern, AntennaPatternType

logger = logging.getLogger("cogew_sandbox.emitter_3d")


@dataclass
class Emitter3D:
    """Base 3D emitter with position, power, frequency, antenna pattern."""
    emitter_id: str
    position: Position3D
    tx_power_dbm: float
    freq_hz: float
    bandwidth_hz: float
    classification: str = "unknown"
    antenna: AntennaPattern = field(default_factory=AntennaPattern)
    active: bool = True

    def get_freq_at_step(self, step: int) -> float:
        """Override in subclasses for frequency-agile emitters."""
        return self.freq_hz

    def get_tx_power_dbm_at_step(self, step: int) -> float:
        """Override in subclasses for dynamic power (e.g., pop-up)."""
        return self.tx_power_dbm if self.active else -200.0

    def get_antenna_az_at_step(self, step: int, dt_s: float) -> float:
        """Override in subclasses for scanning antennas."""
        return self.antenna.boresight_az_rad

    def update(self, step: int, dt_s: float) -> None:
        """Per-tick update. Override for dynamic behavior."""
        pass


class BarrageJammer(Emitter3D):
    """J1, J2: High power, broad angular coverage, fixed position."""

    def __init__(self, **kwargs):
        kwargs.setdefault("classification", "jammer")
        kwargs.setdefault("antenna", AntennaPattern(
            pattern_type=AntennaPatternType.ISOTROPIC,
            peak_gain_dbi=6.0,
        ))
        super().__init__(**kwargs)


class DirectionalJammer(Emitter3D):
    """J3: Narrow beam, azimuth sweep, fixed position."""

    def __init__(self, beam_width_deg: float = 10.0,
                 sweep_rate_deg_per_s: float = 1.0,
                 initial_azimuth_deg: float = 0.0, **kwargs):
        kwargs.setdefault("classification", "jammer")
        kwargs.setdefault("antenna", AntennaPattern(
            pattern_type=AntennaPatternType.DIRECTIONAL,
            peak_gain_dbi=20.0,
            beam_width_deg=beam_width_deg,
            sidelobe_level_db=-25.0,
        ))
        super().__init__(**kwargs)
        self._sweep_rate_rad_per_s = np.radians(sweep_rate_deg_per_s)
        self._initial_az_rad = np.radians(initial_azimuth_deg)
        self._current_az_rad = self._initial_az_rad

    def update(self, step: int, dt_s: float) -> None:
        self._current_az_rad += self._sweep_rate_rad_per_s * dt_s
        self._current_az_rad = (self._current_az_rad + np.pi) % (2 * np.pi) - np.pi
        self.antenna.boresight_az_rad = self._current_az_rad

    def get_antenna_az_at_step(self, step: int, dt_s: float) -> float:
        return self._current_az_rad


class FreqAgileJammer(Emitter3D):
    """J4: Hops across N bands every hop_interval_ms."""

    def __init__(self, freq_bands_hz: List[float] = None,
                 hop_interval_ms: float = 500.0, **kwargs):
        kwargs.setdefault("classification", "jammer")
        kwargs.setdefault("antenna", AntennaPattern(
            pattern_type=AntennaPatternType.ISOTROPIC,
            peak_gain_dbi=6.0,
        ))
        super().__init__(**kwargs)
        self._freq_bands = freq_bands_hz or [2.35e9, 2.40e9, 2.45e9]
        self._hop_interval_s = hop_interval_ms / 1000.0
        self._time_accumulated = 0.0
        self._band_index = 0

    def update(self, step: int, dt_s: float) -> None:
        self._time_accumulated += dt_s
        if self._time_accumulated >= self._hop_interval_s:
            self._time_accumulated -= self._hop_interval_s
            self._band_index = (self._band_index + 1) % len(self._freq_bands)

    def get_freq_at_step(self, step: int) -> float:
        return self._freq_bands[self._band_index]


class PopupJammer(Emitter3D):
    """J5: Activates mid-scenario, high power burst."""

    def __init__(self, activation_step: int = 250, **kwargs):
        kwargs.setdefault("classification", "jammer")
        kwargs.setdefault("antenna", AntennaPattern(
            pattern_type=AntennaPatternType.ISOTROPIC,
            peak_gain_dbi=10.0,
        ))
        super().__init__(**kwargs)
        self._activation_step = activation_step
        self.active = False

    def update(self, step: int, dt_s: float) -> None:
        if not self.active and step >= self._activation_step:
            self.active = True
            logger.info("Pop-up jammer %s activated at step %d", self.emitter_id, step)


class CommEmitter(Emitter3D):
    """C1, C2: Moderate power comm emitters, must be distinguished from threats."""

    def __init__(self, **kwargs):
        kwargs.setdefault("classification", "comm")
        kwargs.setdefault("antenna", AntennaPattern(
            pattern_type=AntennaPatternType.ISOTROPIC,
            peak_gain_dbi=3.0,
        ))
        super().__init__(**kwargs)


def build_emitter_from_config(cfg: dict) -> Emitter3D:
    """Factory: build an Emitter3D from a scenario YAML emitter entry."""
    enu = [float(x) for x in cfg["position_enu"]]
    pos = Position3D(east=enu[0], north=enu[1], up=enu[2])
    common = dict(
        emitter_id=cfg["id"],
        position=pos,
        tx_power_dbm=float(cfg.get("power_dbm", 30.0)),
        freq_hz=float(cfg.get("freq_hz", 2.4e9)),
        bandwidth_hz=float(cfg.get("bandwidth_hz", 100e6)),
    )

    etype = cfg["type"]
    if etype == "barrage":
        return BarrageJammer(**common)
    elif etype == "directional":
        return DirectionalJammer(
            beam_width_deg=float(cfg.get("beam_width_deg", 10.0)),
            sweep_rate_deg_per_s=float(cfg.get("sweep_rate_deg_per_s", 1.0)),
            initial_azimuth_deg=float(cfg.get("initial_azimuth_deg", 0.0)),
            **common,
        )
    elif etype == "freq_agile":
        raw_bands = cfg.get("freq_bands_hz", [2.35e9, 2.40e9, 2.45e9])
        return FreqAgileJammer(
            freq_bands_hz=[float(f) for f in raw_bands],
            hop_interval_ms=float(cfg.get("hop_interval_ms", 500.0)),
            **common,
        )
    elif etype == "popup":
        return PopupJammer(
            activation_step=int(cfg.get("activation_step", 250)),
            **common,
        )
    elif etype == "comm":
        return CommEmitter(**common)
    else:
        logger.warning("Unknown emitter type '%s', using base Emitter3D", etype)
        return Emitter3D(**common)
