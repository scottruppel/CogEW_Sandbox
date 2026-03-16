"""Smoke test: verify full scene integration with EW Experiments."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "EW Experiments"))

from cogew_sandbox.scene_3d.coordinate import Position3D
from cogew_sandbox.scene_3d.emitter_3d import BarrageJammer, CommEmitter, PopupJammer
from cogew_sandbox.scene_3d.platform import Platform, OrbitType
from cogew_sandbox.scene_3d.scene_server import SceneServer, SensorParams
from cogew_sandbox.fusion_3d.adapter import FusionAdapter
from cogew_sandbox.measurement.metrics import MetricsCollector, SINRRecord

def main():
    emitters = [
        BarrageJammer(
            emitter_id="J1", position=Position3D(10000, 5000, 0),
            tx_power_dbm=40, freq_hz=2.4e9, bandwidth_hz=100e6,
        ),
        BarrageJammer(
            emitter_id="J2", position=Position3D(-5000, -10000, 0),
            tx_power_dbm=38, freq_hz=2.4e9, bandwidth_hz=100e6,
        ),
        CommEmitter(
            emitter_id="C1", position=Position3D(20000, 20000, 0),
            tx_power_dbm=20, freq_hz=2.42e9, bandwidth_hz=5e6,
        ),
    ]
    platforms = [
        Platform(
            platform_id="ac1",
            position=Position3D(-15000, 15000, 8000),
            heading_rad=2.356, speed_mps=128.6, altitude_m=8000,
            orbit_type=OrbitType.RACETRACK,
            orbit_center=Position3D(0, 0, 8000),
            orbit_leg_length_m=20000, orbit_width_m=5000,
        ),
    ]
    scene = SceneServer(
        emitters=emitters, platforms=platforms,
        sensor_params={"ac1": SensorParams(M=8)},
        dt_s=0.1, seed=42,
    )

    # Test scene tick
    obs = scene.tick()
    ac_obs = obs["ac1"]
    assert ac_obs.R_true.shape == (8, 8), f"Expected (8,8), got {ac_obs.R_true.shape}"
    print(f"[OK] R_true shape: {ac_obs.R_true.shape}")
    print(f"[OK] Detections: {len(ac_obs.detections)}")
    print(f"[OK] Emitter bearings: {list(ac_obs.emitter_bearings.keys())}")

    # Test fusion adapter with scene detections
    fusion = FusionAdapter(fusion_kind="gmm")
    fusion.update(ac_obs.detections)
    state = fusion.get_state()
    assert state.shape == (128,), f"Expected (128,), got {state.shape}"
    print(f"[OK] Fusion state shape: {state.shape}")

    # Test multi-step run
    for i in range(20):
        obs = scene.tick()
        ac_obs = obs["ac1"]
        fusion.update(ac_obs.detections)
    print(f"[OK] Ran 20 ticks, platform at {scene.get_platform('ac1').position.as_array()[:2]}")

    # Test metrics
    mc = MetricsCollector()
    mc.record_sinr(SINRRecord(0, 0.0, "ac1", 15.0, "gmm"))
    mc.record_sinr(SINRRecord(0, 0.0, "ac1", 13.0, "track"))
    print(f"[OK] Metrics collector works")

    print("\n=== ALL SMOKE TESTS PASSED ===")


if __name__ == "__main__":
    main()
