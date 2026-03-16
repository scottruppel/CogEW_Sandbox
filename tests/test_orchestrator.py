"""Tests for scenario loader and orchestrator runner."""
import numpy as np
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "EW Experiments"))

from cogew_sandbox.orchestrator.scenario_loader import ScenarioConfig


class TestScenarioLoader:
    def test_load_phase1(self):
        configs_dir = str(Path(__file__).resolve().parent.parent / "configs")
        path = str(Path(configs_dir) / "scenarios" / "demo_phase1.yaml")
        config = ScenarioConfig(path, configs_dir)
        assert config.name == "phase1_single_aircraft"
        assert config.episode_len == 500

    def test_build_emitters(self):
        configs_dir = str(Path(__file__).resolve().parent.parent / "configs")
        path = str(Path(configs_dir) / "scenarios" / "demo_phase1.yaml")
        config = ScenarioConfig(path, configs_dir)
        emitters = config.build_emitters()
        assert len(emitters) == 7  # J1-J5 + C1 + C2

    def test_build_platforms(self):
        configs_dir = str(Path(__file__).resolve().parent.parent / "configs")
        path = str(Path(configs_dir) / "scenarios" / "demo_phase1.yaml")
        config = ScenarioConfig(path, configs_dir)
        platforms = config.build_platforms()
        assert len(platforms) == 1  # single aircraft

    def test_popup_step(self):
        configs_dir = str(Path(__file__).resolve().parent.parent / "configs")
        path = str(Path(configs_dir) / "scenarios" / "demo_phase1.yaml")
        config = ScenarioConfig(path, configs_dir)
        assert config.get_popup_step() == 250

    def test_phase2_multiple_platforms(self):
        configs_dir = str(Path(__file__).resolve().parent.parent / "configs")
        path = str(Path(configs_dir) / "scenarios" / "demo_phase2.yaml")
        config = ScenarioConfig(path, configs_dir)
        platforms = config.build_platforms()
        assert len(platforms) == 3  # 2 aircraft + command center

    def test_phase3_drone_destruction(self):
        configs_dir = str(Path(__file__).resolve().parent.parent / "configs")
        path = str(Path(configs_dir) / "scenarios" / "demo_phase3.yaml")
        config = ScenarioConfig(path, configs_dir)
        assert config.drone_destruction_step == 350

    def test_phase4_dual_fusion(self):
        configs_dir = str(Path(__file__).resolve().parent.parent / "configs")
        path = str(Path(configs_dir) / "scenarios" / "demo_phase4.yaml")
        config = ScenarioConfig(path, configs_dir)
        assert config.dual_fusion_enabled
        assert config.novelty_threshold == 0.15
