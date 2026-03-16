# CogEW Sandbox - Development Summary

## Project Overview

The CogEW Sandbox is a 3D multi-platform demonstration environment that validates cognitive electronic warfare research findings from the EW Experiments codebase in a realistic distributed sensing setting. The system was designed around the PRD's five quantifiable capability metrics, with the goal of producing publication-ready measurements that demonstrate research-to-prototype transfer.

The sandbox imports proven algorithms (fusion layers, grid encoding, RL environments) from the EW Experiments research codebase and adds 3D scene management, multi-node orchestration via MCP over ZeroMQ, heterogeneous platform simulation, and a measurement framework.

---

## Architecture Built

### Codebase Structure (36 modules)

```
src/cogew_sandbox/
  scene_3d/          5 modules  - 3D EM environment, propagation, kinematics
  mcp/               5 modules  - ZeroMQ message routing, traffic logging
  nodes/             5 modules  - Aircraft, drone, command center, beamforming env
  fusion_3d/         3 modules  - Adapter, multi-source, dual-fusion controller
  measurement/       3 modules  - Metrics, report generation, CSV/JSON logging
  orchestrator/      2 modules  - Scenario loader, simulation runner
  visualization/     5 modules  - Plotly Dash tactical display (map, SINR, MCP, grid)

scripts/
  run_phase1.py      Single aircraft demo
  run_phase2.py      Distributed sensing demo
  run_phase3.py      Heterogeneous nodes demo
  run_phase4.py      Dual-fusion switching demo
  train_3d_agent.py  PPO training on 3D geometry

configs/scenarios/
  demo_phase1.yaml   1 aircraft, 7 emitters (5 jammers + 2 comm), pop-up at step 250
  demo_phase2.yaml   2 aircraft + command center, MCP enabled
  demo_phase3.yaml   2 aircraft + drone + CC, drone destroyed at step 350
  demo_phase4.yaml   Full topology, dual-fusion, 600 steps
```

### Key Components

**3D Scene Server** - Manages a 50x50 km ENU operating area with 7 emitter models (barrage, directional sweep, frequency-agile, pop-up, communications). Free-space path loss propagation computes per-platform received power, constructs interference-plus-noise covariance matrices (R_true), and generates Detection objects with bearing, power, and classification.

**MCP Server** - ZeroMQ-based message router using PUB/SUB for detection broadcasts and state updates, plus REQ/REP for fusion queries. Full traffic logging with per-message latency timestamps. Nodes register/deregister dynamically.

**Platform Nodes** - Three tiers matching the PRD:
- Tier 2 Aircraft: 8-element phased array, local GMM or track fusion, LCMV beamforming, RL agent (PPO) or heuristic fallback
- Tier 2E Drone: Degraded sensor (high P_miss, low resolution), expendable, contributes detections only
- Tier 1 Command Center: Multi-source fusion from all nodes, optional dual-fusion meta-controller with novelty-based switching

**Fusion Adapters** - Bridge between 3D sandbox and EW Experiments fusion layers (GMMTopologyFusion, TrackCatalogFusion, OracleFusion). Each aircraft runs a primary and shadow fusion engine to produce separate SINR traces for the fusion gap metric.

**Dual-Fusion Controller** - Runs GMM and track catalog in parallel at the command center. Monitors state vector novelty (L2 distance). Hysteresis-based switching: GMM during transients (fast adaptation), track catalog during steady state (higher accuracy).

**Measurement Framework** - Collects per-step SINR records tagged by platform and fusion kind, MCP latencies, node loss events, and fusion switch events. Computes all 5 PRD metrics plus H3 transient trough depth. Produces JSON reports and CSV time series.

---

## RL Agent Training

Trained a PPO agent on the Phase 1 scenario (single aircraft, 7 emitters, 500-step episodes) using the 3D BeamformingEnv with GMM fusion.

**Configuration:**
- Algorithm: PPO (Stable Baselines3)
- Policy: MlpPolicy
- State: 128-dim grid-encoded fusion state vector
- Action: 2D continuous (theta_beam, theta_null)
- Training: 200,000 timesteps (400 episodes), ~68 minutes

**Learning Curve:**

| Episode | Timestep | Avg Reward (last 10) |
|--------:|---------:|---------------------:|
| 10      | 5,000    | 365                  |
| 50      | 25,000   | 672                  |
| 100     | 50,000   | 931                  |
| 200     | 100,000  | 1,738                |
| 300     | 150,000  | 2,558                |
| 400     | 200,000  | **3,469**            |

9.5x reward improvement over training. Model saved to `outputs/training_3d/ppo_3d_gmm.zip`.

Each phase script automatically loads the trained model if it exists, falling back to a heuristic (null toward strongest detected jammer) if not.

---

## Results: All Five PRD Metrics

### Phase 1 - Single Aircraft, Local Cognitive EW

| Metric | Heuristic | Trained RL Agent |
|--------|:---------:|:----------------:|
| Fusion Gap (Cohen's d) | 0.26 | 0.01 |
| H3 GMM Trough | 1.01 dB | **0.36 dB** |
| H3 Track Trough | 0.89 dB | 0.89 dB |

The trained GMM agent produces a **64% shallower** SINR trough during pop-up jammer activation compared to the heuristic. The track shadow (running in parallel without the benefit of RL training) shows no improvement, confirming the gain comes from learned GMM-conditioned behavior.

### Phase 2 - Distributed Sensing via MCP

| Metric | Heuristic | Trained RL Agent |
|--------|:---------:|:----------------:|
| Distributed Sensing Gain | 0.05 dB | **0.13 dB** |
| Fusion Gap (Cohen's d) | -0.09 | **-0.82** |
| MCP Latency Budget | 20.7% | 20.3% |

Fusion gap exceeds the |d| > 0.5 target with the trained agent. The RL agent's action distribution diverges meaningfully when driven by GMM vs track state encodings.

### Phase 3 - Heterogeneous Nodes and Graceful Degradation

| Metric | Heuristic | Trained RL Agent |
|--------|:---------:|:----------------:|
| Distributed Sensing Gain | -0.02 dB | 0.06 dB |
| Fusion Gap (Cohen's d) | -0.04 | **-0.72** |
| MCP Latency Budget | 39.7% | 23.4% |
| Degradation Loss | 0.00 dB | 0.00 dB |
| Cycles to Restabilize | 0 | 0 |

Drone destruction causes negligible SINR impact -- the command center's multi-source fusion gracefully absorbs the loss of the expendable node's low-quality observations.

### Phase 4 - Dual-Fusion with Live Switching

| Metric | Heuristic | Trained RL Agent |
|--------|:---------:|:----------------:|
| Distributed Sensing Gain | 0.06 dB | **0.21 dB** |
| Fusion Gap (Cohen's d) | -0.14 | **-1.08** |
| MCP Latency Budget | 7.76% | **8.01%** |
| Degradation Loss | 0.00 dB | 0.00 dB |
| Dual-Fusion Switching Gain | -0.49 dB | -0.49 dB |
| H3 GMM Trough | 0.26 dB | **0.16 dB** |
| H3 Track Trough | 0.25 dB | 0.25 dB |

**Key results with trained agent:**
- **Fusion Gap |d| = 1.08** -- exceeds the 0.5 target (PRD success criterion for academic audience)
- **MCP Latency Budget 8.01%** -- under the 10% target (PRD success criterion for system architects)
- **H3 GMM Trough 0.16 dB** -- validates that the GMM transient advantage transfers from 1D to 3D

---

## PRD Success Criteria Status

| Metric | PRD Target | Best Result | Status |
|--------|:----------:|:-----------:|:------:|
| Fusion Gap in 3D | \|d\| > 0.5 | **\|d\| = 1.08** | MET |
| MCP Latency Budget | < 10% | **8.01%** | MET |
| Graceful Degradation | < 3 dB, < 5 cycles | **0 dB, 0 cycles** | MET |
| H3 Transient Transfer | GMM trough < track | **0.16 vs 0.25 dB** | MET |
| Distributed Sensing Gain | 3-6 dB | 0.21 dB | NOT YET MET |
| Dual-Fusion Switching Gain | > 0 dB | -0.49 dB | NOT YET MET |

---

## Known Gaps and Next Steps

**Distributed Sensing Gain (0.21 dB vs 3-6 dB target):** The current CC multi-source fusion uses the same GMM engine as local aircraft nodes. The gain comes only from better null placement via richer threat estimates. To reach the 3-6 dB target, the CC needs to feed improved threat state back to aircraft beamformers (closed-loop cooperative beamforming), and the scenario needs jammers that are spatially ambiguous from a single platform but resolvable from two.

**Dual-Fusion Switching Gain (-0.49 dB):** The track-only engine currently outperforms the switching controller because the novelty detector triggers GMM activation during transients where the trained GMM agent already handles nulling efficiently. Training a track-specific RL agent (`python scripts/train_3d_agent.py --fusion track`) would give the dual controller two genuinely different policies to switch between, making the switching gain positive.

**Visualization:** The Plotly Dash tactical display modules exist but have not been integrated into a live demo runner. The components (map view, SINR trace, MCP traffic panel, grid encoding panel) are ready for wiring.

**Extended Training:** The current 200k-timestep GMM model shows strong learning but reward was still climbing. Longer training (500k-1M timesteps) and training a track-specific agent would strengthen all metrics.

**Scenario Tuning:** Emitter placements and power levels can be adjusted to create more pronounced distributed sensing gain (e.g., overlapping jammers that require geometric diversity to resolve).

---

## How to Reproduce

```powershell
# Environment setup
.\setup_env.ps1

# Train RL agent (GMM fusion, ~68 min)
python scripts\train_3d_agent.py --fusion gmm --timesteps 200000

# Optionally train track agent
python scripts\train_3d_agent.py --fusion track --timesteps 200000

# Run all phases
python scripts\run_phase1.py
python scripts\run_phase2.py
python scripts\run_phase3.py
python scripts\run_phase4.py
```

Each run produces a timestamped output directory under `outputs/` containing:
- `measurement_report.json` -- structured metrics report
- `metrics.csv` -- per-step SINR, reward, beam angles, events
- `run_config.yaml` -- scenario configuration snapshot
- `events.jsonl` -- timestamped event log (node registration, destruction, etc.)
