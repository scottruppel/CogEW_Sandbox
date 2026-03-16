"""
Train RL agent on 3D geometry.

Uses the same PPO architecture from EW Experiments but with 3D scene
observations via SceneServer + FusionAdapter + BeamformingEnv3D.

Usage:
  python scripts/train_3d_agent.py                   # train GMM (default)
  python scripts/train_3d_agent.py --fusion track     # train track catalog
  python scripts/train_3d_agent.py --timesteps 500000 # longer training
"""
import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "EW Experiments"))

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from cogew_sandbox.fusion_3d.adapter import FusionAdapter
from cogew_sandbox.nodes.beamforming_env_3d import BeamformingEnv3D, Env3DConfig
from cogew_sandbox.scene_3d.scene_server import SceneServer
from cogew_sandbox.orchestrator.scenario_loader import ScenarioConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("train_3d")


class SceneWrappedEnv(BeamformingEnv3D):
    """
    Wraps BeamformingEnv3D to auto-tick the scene server each step.
    For standalone training without the full orchestrator.
    """

    def __init__(self, scene: SceneServer, platform_id: str, **kwargs):
        super().__init__(**kwargs)
        self._scene = scene
        self._platform_id = platform_id

    def step(self, action):
        observations = self._scene.tick()
        obs = observations.get(self._platform_id)
        if obs:
            self.receive_observation(obs)
        return super().step(action)

    def reset(self, **kwargs):
        self._scene.reset()
        return super().reset(**kwargs)


class TrainingProgressCallback(BaseCallback):
    """Log episode stats during training."""

    def __init__(self, log_interval: int = 10):
        super().__init__(verbose=0)
        self._episode_count = 0
        self._log_interval = log_interval
        self._rewards = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            ep = info.get("episode")
            if isinstance(ep, dict):
                self._episode_count += 1
                self._rewards.append(ep.get("r", 0.0))
                if self._episode_count % self._log_interval == 0:
                    recent = self._rewards[-self._log_interval:]
                    logger.info(
                        "Episode %d | timestep %d | avg reward (last %d): %.2f",
                        self._episode_count, self.num_timesteps,
                        len(recent), np.mean(recent),
                    )
        return True


def build_env(fusion_kind: str, config: ScenarioConfig, seed: int):
    """Build a scene-wrapped training environment."""
    emitters = config.build_emitters()
    platforms = config.build_platforms()
    sensor_params = config.build_sensor_params()

    scene = SceneServer(
        emitters=emitters,
        platforms=platforms,
        sensor_params=sensor_params,
        dt_s=0.1,
        seed=seed,
    )

    fusion = FusionAdapter(fusion_kind=fusion_kind)
    env_cfg = Env3DConfig(episode_len=config.episode_len)

    import gymnasium as gym
    return gym.wrappers.RecordEpisodeStatistics(
        SceneWrappedEnv(
            scene=scene,
            platform_id="aircraft_1",
            fusion=fusion,
            cfg=env_cfg,
        )
    )


def main():
    parser = argparse.ArgumentParser(description="Train PPO agent for 3D beamforming")
    parser.add_argument("--fusion", default="gmm", choices=["gmm", "track"],
                        help="Fusion engine to train with (default: gmm)")
    parser.add_argument("--timesteps", type=int, default=200_000,
                        help="Total training timesteps (default: 200000)")
    parser.add_argument("--scenario", default="demo_phase1.yaml",
                        help="Scenario config file (default: demo_phase1.yaml)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    args = parser.parse_args()

    configs_dir = str(Path(__file__).resolve().parent.parent / "configs")
    scenario_path = str(Path(configs_dir) / "scenarios" / args.scenario)

    config = ScenarioConfig(scenario_path, configs_dir)

    logger.info(
        "Training PPO | fusion=%s | timesteps=%d | scenario=%s | seed=%d",
        args.fusion, args.timesteps, args.scenario, args.seed,
    )

    vec_env = DummyVecEnv([lambda: build_env(args.fusion, config, args.seed)])

    output_dir = Path("outputs") / "training_3d"
    output_dir.mkdir(parents=True, exist_ok=True)

    tb_log = None
    try:
        import tensorboard  # noqa: F401
        tb_log = str(output_dir / "tb_logs")
    except ImportError:
        logger.info("Tensorboard not installed, skipping TB logging")

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=args.lr,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=0,
        seed=args.seed,
        tensorboard_log=tb_log,
    )

    use_progress_bar = False
    try:
        import tqdm, rich  # noqa: F401
        use_progress_bar = True
    except ImportError:
        pass

    t0 = time.time()
    model.learn(
        total_timesteps=args.timesteps,
        callback=TrainingProgressCallback(log_interval=10),
        progress_bar=use_progress_bar,
    )
    elapsed = time.time() - t0

    model_name = f"ppo_3d_{args.fusion}"
    model_path = output_dir / model_name
    model.save(str(model_path))

    logger.info(
        "Training complete in %.0fs | Model saved to %s",
        elapsed, model_path,
    )


if __name__ == "__main__":
    main()
