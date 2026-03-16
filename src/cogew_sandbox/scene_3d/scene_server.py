"""
3D Scene Server: manages the full electromagnetic environment.

Each tick: updates platform kinematics, computes received power at each platform
from each emitter via propagation model, generates Detection objects with 3D bearings,
and builds per-platform R_true for SINR computation.
"""
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.detection import Detection
from src.array_model import steering_vector, covariance_from_directions

from .coordinate import Position3D, relative_bearing_elevation_range
from .propagation import (
    AntennaPattern,
    compute_off_axis_angles,
    free_space_path_loss_db,
    received_power_dbm,
    received_power_linear,
)
from .emitter_3d import Emitter3D
from .platform import Platform

logger = logging.getLogger("cogew_sandbox.scene_server")


@dataclass
class PlatformObservation:
    """Per-platform observation for one simulation tick."""
    platform_id: str
    step: int
    timestamp: float
    R_true: np.ndarray
    detections: List[Detection]
    emitter_bearings: Dict[str, float] = field(default_factory=dict)
    emitter_ranges: Dict[str, float] = field(default_factory=dict)
    ground_truth_powers: Dict[str, float] = field(default_factory=dict)


@dataclass
class SensorParams:
    """Per-platform sensor parameters."""
    M: int = 8
    sigma_theta_rad: float = 0.04
    sigma_phi_rad: float = 0.02
    sigma_freq_hz: float = 1.0e6
    p_miss: float = 0.1
    lambda_fa: float = 0.5
    noise_power: float = 0.01
    noise_floor_dbm: float = -90.0
    rx_antenna: AntennaPattern = field(default_factory=AntennaPattern)


class SceneServer:
    """
    3D electromagnetic scene server.
    Manages emitters, platforms, propagation, and per-platform observations.
    """

    def __init__(
        self,
        emitters: List[Emitter3D],
        platforms: List[Platform],
        sensor_params: Dict[str, SensorParams],
        dt_s: float = 0.1,
        seed: int = 42,
    ):
        self.emitters = emitters
        self.platforms = {p.platform_id: p for p in platforms}
        self.sensor_params = sensor_params
        self.dt_s = dt_s
        self._rng = np.random.default_rng(seed)
        self._step = 0
        self._time = 0.0

        logger.info(
            "SceneServer initialized: %d emitters, %d platforms, dt=%.3fs",
            len(self.emitters), len(self.platforms), self.dt_s,
        )

    def tick(self) -> Dict[str, PlatformObservation]:
        """
        Advance one simulation step.
        Returns per-platform observations.
        """
        # Update emitters
        for em in self.emitters:
            em.update(self._step, self.dt_s)

        # Update platform positions
        for plat in self.platforms.values():
            plat.update(self.dt_s)

        # Generate per-platform observations
        observations = {}
        for plat in self.platforms.values():
            if not plat.alive:
                continue
            sensor = self.sensor_params.get(plat.platform_id, SensorParams())
            obs = self._observe(plat, sensor)
            observations[plat.platform_id] = obs

        self._step += 1
        self._time += self.dt_s
        return observations

    def _observe(self, platform: Platform, sensor: SensorParams) -> PlatformObservation:
        """Generate observation for one platform: R_true + noisy detections."""
        bearings = []
        powers_linear = []
        detections = []
        emitter_bearings = {}
        emitter_ranges = {}
        gt_powers = {}

        # Receiver noise floor in linear watts for INR conversion
        noise_floor_w = 10.0 ** ((sensor.noise_floor_dbm - 30.0) / 10.0)

        for em in self.emitters:
            if not em.active:
                continue

            theta, phi, range_m = relative_bearing_elevation_range(
                platform.position, platform.heading_rad, em.position,
            )

            # TX antenna gain (off-axis from emitter's boresight toward platform)
            em_to_plat_theta, em_to_plat_phi, _ = relative_bearing_elevation_range(
                em.position, em.antenna.boresight_az_rad, platform.position,
            )
            tx_off_az, tx_off_el = compute_off_axis_angles(
                0.0, 0.0, 0.0, em_to_plat_theta, em_to_plat_phi,
            )
            tx_gain = em.antenna.gain_db(tx_off_az, tx_off_el)

            # RX antenna gain (off-axis from platform boresight toward emitter)
            rx_off_az, rx_off_el = compute_off_axis_angles(
                platform.heading_rad, sensor.rx_antenna.boresight_az_rad,
                sensor.rx_antenna.boresight_el_rad, theta, phi,
            )
            rx_gain = sensor.rx_antenna.gain_db(rx_off_az, rx_off_el)

            freq = em.get_freq_at_step(self._step)
            tx_power = em.get_tx_power_dbm_at_step(self._step)

            p_rx_linear = received_power_linear(
                tx_power, tx_gain, rx_gain, range_m, freq,
            )

            emitter_bearings[em.emitter_id] = theta
            emitter_ranges[em.emitter_id] = range_m
            gt_powers[em.emitter_id] = p_rx_linear

            if sensor.M > 0:
                bearings.append(theta)
                # Scale received power to INR * noise_power for covariance model.
                # This bridges physical propagation (watts) to the abstract
                # covariance scale used by the research beamformer code.
                inr = p_rx_linear / noise_floor_w
                powers_linear.append(inr * sensor.noise_power)

            # Generate noisy detection (subject to P_miss)
            if self._rng.random() >= sensor.p_miss:
                theta_noisy = theta + self._rng.normal(0, sensor.sigma_theta_rad)
                phi_noisy = phi + self._rng.normal(0, sensor.sigma_phi_rad)
                freq_noisy = freq + self._rng.normal(0, sensor.sigma_freq_hz)
                p_rx_dbm = received_power_dbm(tx_power, tx_gain, rx_gain, range_m, freq)
                power_dbm_noisy = p_rx_dbm + self._rng.normal(0, 2.0)
                conf = float(np.clip(0.5 + 0.4 * self._rng.random(), 0, 1))

                detections.append(Detection(
                    theta=theta_noisy,
                    phi=phi_noisy,
                    freq=freq_noisy,
                    power_dbm=power_dbm_noisy,
                    classification=em.classification,
                    confidence=conf,
                    timestamp=self._time,
                    node_id=platform.platform_id,
                ))

        # False alarms
        n_fa = self._rng.poisson(sensor.lambda_fa)
        for _ in range(n_fa):
            detections.append(Detection(
                theta=self._rng.uniform(-np.pi / 2, np.pi / 2),
                phi=self._rng.uniform(-0.1, 0.1),
                freq=self._rng.uniform(2.3e9, 2.5e9),
                power_dbm=self._rng.uniform(-100, -80),
                classification="false_alarm",
                confidence=0.0,
                timestamp=self._time,
                node_id=platform.platform_id,
            ))

        # Build R_true (interference + noise only; no SOI)
        R_true = np.zeros((sensor.M, sensor.M), dtype=complex) if sensor.M > 0 else np.zeros((1, 1), dtype=complex)
        if sensor.M > 0 and bearings:
            R_true = covariance_from_directions(
                np.array(bearings), np.array(powers_linear),
                sensor.noise_power, sensor.M,
            )

        return PlatformObservation(
            platform_id=platform.platform_id,
            step=self._step,
            timestamp=self._time,
            R_true=R_true,
            detections=detections,
            emitter_bearings=emitter_bearings,
            emitter_ranges=emitter_ranges,
            ground_truth_powers=gt_powers,
        )

    def get_platform(self, platform_id: str) -> Optional[Platform]:
        return self.platforms.get(platform_id)

    def destroy_platform(self, platform_id: str) -> None:
        """Simulate node destruction."""
        plat = self.platforms.get(platform_id)
        if plat:
            plat.destroy()
            logger.info("Platform %s destroyed at step %d", platform_id, self._step)

    def reset(self) -> None:
        """Reset scene to initial state."""
        self._step = 0
        self._time = 0.0
        for em in self.emitters:
            if hasattr(em, '_activation_step'):
                em.active = False
            else:
                em.active = True
        for plat in self.platforms.values():
            plat.alive = True

    @property
    def step(self) -> int:
        return self._step

    @property
    def time(self) -> float:
        return self._time
