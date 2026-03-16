"""
RF propagation model for 3D scene.

Phase 1: Free-space path loss (FSPL) with 3D antenna gain patterns.
Phase 2 (future): terrain masking, atmospheric attenuation, multipath.
"""
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

logger = logging.getLogger("cogew_sandbox.propagation")

C_LIGHT = 2.998e8  # m/s


class AntennaPatternType(Enum):
    ISOTROPIC = "isotropic"
    DIRECTIONAL = "directional"


@dataclass
class AntennaPattern:
    """3D antenna gain pattern."""
    pattern_type: AntennaPatternType = AntennaPatternType.ISOTROPIC
    peak_gain_dbi: float = 0.0
    beam_width_deg: float = 360.0
    sidelobe_level_db: float = -20.0
    back_lobe_level_db: float = -30.0
    boresight_az_rad: float = 0.0  # antenna pointing direction (body frame)
    boresight_el_rad: float = 0.0

    def gain_db(self, off_axis_az_rad: float, off_axis_el_rad: float) -> float:
        """Compute antenna gain (dBi) at given off-axis angles."""
        if self.pattern_type == AntennaPatternType.ISOTROPIC:
            return self.peak_gain_dbi

        half_bw = np.radians(self.beam_width_deg / 2.0)
        off_axis = np.sqrt(off_axis_az_rad**2 + off_axis_el_rad**2)

        if off_axis <= half_bw:
            # Main lobe: cosine taper from peak
            taper = np.cos(np.pi / 2 * off_axis / half_bw) if half_bw > 0 else 1.0
            return self.peak_gain_dbi + 20.0 * np.log10(max(taper, 1e-10))
        elif off_axis <= np.pi / 2:
            # Sidelobe region
            return self.peak_gain_dbi + self.sidelobe_level_db
        else:
            # Back lobe
            return self.peak_gain_dbi + self.back_lobe_level_db


def free_space_path_loss_db(range_m: float, freq_hz: float) -> float:
    """Free-space path loss in dB. FSPL = 20*log10(4*pi*R*f/c)."""
    if range_m < 1.0:
        range_m = 1.0
    wavelength = C_LIGHT / freq_hz
    return 20.0 * np.log10(4.0 * np.pi * range_m / wavelength)


def received_power_dbm(
    tx_power_dbm: float,
    tx_gain_db: float,
    rx_gain_db: float,
    range_m: float,
    freq_hz: float,
) -> float:
    """
    Compute received power using Friis transmission equation.
    P_rx = P_tx + G_tx + G_rx - FSPL
    All values in dB/dBm.
    """
    fspl = free_space_path_loss_db(range_m, freq_hz)
    return tx_power_dbm + tx_gain_db + rx_gain_db - fspl


def received_power_linear(
    tx_power_dbm: float,
    tx_gain_db: float,
    rx_gain_db: float,
    range_m: float,
    freq_hz: float,
) -> float:
    """Received power as linear (watts), for R_true construction."""
    p_rx_dbm = received_power_dbm(tx_power_dbm, tx_gain_db, rx_gain_db, range_m, freq_hz)
    return 10.0 ** ((p_rx_dbm - 30.0) / 10.0)


def compute_off_axis_angles(
    platform_heading_rad: float,
    antenna_boresight_az_rad: float,
    antenna_boresight_el_rad: float,
    target_bearing_rad: float,
    target_elevation_rad: float,
) -> tuple:
    """
    Compute off-axis angles between antenna boresight and target direction.
    All angles in the platform body frame.
    Returns (off_axis_az_rad, off_axis_el_rad).
    """
    off_az = target_bearing_rad - antenna_boresight_az_rad
    off_az = (off_az + np.pi) % (2 * np.pi) - np.pi
    off_el = target_elevation_rad - antenna_boresight_el_rad
    return float(off_az), float(off_el)
