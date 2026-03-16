# CC-GMM and Track Agent Integration: Step-by-Step Test Guide

This guide walks through testing the integrated PPO agents (local GMM, CC-GMM, and track) across the CogEW Sandbox phases.

---

## Prerequisites

- **Checkpoints present** in `outputs/training_3d/`:
  - `ppo_3d_gmm.zip` — local GMM (already integrated)
  - `ppo_cc_gmm.zip` — CC-quality agent (fused state)
  - `ppo_track.zip` — track catalog agent (dual-fusion track path)
- Python env with dependencies installed (`pip install -r requirements.txt`).
- Run scripts from repo root: `c:\AI Projects\CogEW_Sandbox` (or your workspace path).

---

## Phase 1: Single Aircraft (Local Only)

**Purpose:** Validate local GMM agent only; no command center, no CC/track agents.

### Script to run

```bash
python scripts/run_phase1.py
```

### Variables to adjust (optional)

- **Scenario:** `configs/scenarios/demo_phase1.yaml`
  - `scenario.episode_len` — default `500`; reduce (e.g. `100`) for a quick run.
  - `scenario.seed` — for reproducibility.
- Phase 1 does **not** use the `agent` block in YAML; it uses `try_load_agent()` with default search dirs (`outputs/training_3d`, `models`).

### Expected results

- Log: **"aircraft_1: loaded trained agent from .../ppo_3d_gmm.zip"** (or equivalent path).
- No "loaded CC agent" (Phase 1 has no CC).
- Simulation runs to `episode_len`; SINR and metrics for the single aircraft.
- Report written under `outputs/<run_dir>/`.

---

## Phase 2: Distributed Sensing (Local + CC Agents)

**Purpose:** Two aircraft with command center; aircraft use **local GMM** when no CC state and **CC-GMM** when receiving fused state from CC.

### Script to run

```bash
python scripts/run_phase2.py
```

### Variables to adjust

- **Scenario:** `configs/scenarios/demo_phase2.yaml`
  - `scenario.episode_len` — default `200`.
  - `scenario.seed` — e.g. `42`.
  - **Agent paths** (used by the run script):
    ```yaml
    agent:
      local_gmm_path: outputs/training_3d/ppo_3d_gmm.zip
      cc_gmm_path: outputs/training_3d/ppo_cc_gmm.zip
      track_path: outputs/training_3d/ppo_track.zip
    ```
  - `platforms[].sensor_override.p_miss` — e.g. `0.50`; higher = more DSG potential (CC sees more than local).

### Expected results

- Logs at startup:
  - **"aircraft_1: loaded trained agent from .../ppo_3d_gmm.zip"**
  - **"aircraft_1: loaded CC agent from .../ppo_cc_gmm.zip"**
  - Same for `aircraft_2`.
- No "loaded track agent" in the runner (track agent is only used in Phase 4 dual-fusion).
- After step 0, aircraft receive CC fused state and use the **CC agent** for `predict()`; DSG metric reflects gain from CC-quality state vs local-only.
- Report includes **Distributed Sensing Gain** and **MCP latency**; DSG values can differ from pre-integration runs because the policy is now the CC-trained agent when CC state is present.

---

## Phase 3: Heterogeneous Nodes (Local + CC, No Dual-Fusion)

**Purpose:** Two aircraft + expendable drone; same agent logic as Phase 2 (local + CC), with graceful degradation when the drone is destroyed.

### Script to run

```bash
python scripts/run_phase3.py
```

### Variables to adjust

- **Scenario:** `configs/scenarios/demo_phase3.yaml`
  - `scenario.episode_len` — default `500`.
  - `scenario.drone_destruction_step` — default `350`; step at which the drone is removed.
  - **Agent paths** (same block as Phase 2):
    ```yaml
    agent:
      local_gmm_path: outputs/training_3d/ppo_3d_gmm.zip
      cc_gmm_path: outputs/training_3d/ppo_cc_gmm.zip
      track_path: outputs/training_3d/ppo_track.zip
    ```

### Expected results

- Same agent load messages as Phase 2 for both aircraft (local + CC agent).
- Simulation runs with three platforms until `drone_destruction_step`; then only two aircraft.
- Report includes **graceful degradation** and **node cost effectiveness**; SINR and DSG behavior similar to Phase 2 for the aircraft.

---

## Phase 4: Dual-Fusion with Track Agent

**Purpose:** Full dual-fusion meta-controller at CC; when the controller is on the **track** path, the **track agent** is used (at CC) and its action is sent to aircraft; when on the **GMM** path, aircraft use the **CC agent** on the GMM state.

### Script to run

```bash
python scripts/run_phase4.py
```

### Variables to adjust

- **Scenario:** `configs/scenarios/demo_phase4.yaml`
  - `scenario.episode_len` — default `600`.
  - `scenario.drone_destruction_step` — default `400`.
  - **Dual-fusion tuning:**
    ```yaml
    dual_fusion:
      novelty_threshold: 0.15   # higher = switch to GMM less often
      hysteresis_cycles: 3     # steps before switching
      initial_engine: "track"  # or "gmm"
    ```
  - **Agent paths:**
    ```yaml
    agent:
      local_gmm_path: outputs/training_3d/ppo_3d_gmm.zip
      cc_gmm_path: outputs/training_3d/ppo_cc_gmm.zip
      track_path: outputs/training_3d/ppo_track.zip
    ```

### Expected results

- Logs at startup:
  - **"aircraft_1/aircraft_2: loaded trained agent"** and **"loaded CC agent"** (same as Phase 2/3).
  - **"DualFusionController: loaded track agent from .../ppo_track.zip"**
- During run: **"Switching to GMM (novelty=...)"** and **"Switching to Track (novelty=...)"** when the meta-controller switches.
- **Dual-Fusion Switching Gain** in the report should improve vs a heuristic track path (trained track agent on track path).
- Report includes **dual_fusion_switching_gain**, **distributed_sensing_gain**, **graceful_degradation**, **mcp_latency**; switching events visible in logs and metrics.

---

## Quick reference: script order and agent usage

| Phase | Script               | Local GMM | CC-GMM | Track agent      |
|-------|----------------------|-----------|--------|------------------|
| 1     | `run_phase1.py`      | ✓         | —      | —                |
| 2     | `run_phase2.py`      | ✓         | ✓      | —                |
| 3     | `run_phase3.py`      | ✓         | ✓      | —                |
| 4     | `run_phase4.py`      | ✓         | ✓      | ✓ (at CC, track path) |

---

## Troubleshooting

- **"no trained model found, using heuristic"** — Ensure the corresponding `.zip` exists under `outputs/training_3d/` and that `agent.*_path` in the scenario YAML (or defaults in code) point to it.
- **Phase 4: no "loaded track agent"** — Check `agent.track_path` in `demo_phase4.yaml` and that `ppo_track.zip` exists; CommandCenterNode must receive `track_agent_path` when `enable_dual_fusion=True`.
- **DSG or switching gain unchanged** — Confirm you see "loaded CC agent" (Phase 2+) and "loaded track agent" (Phase 4); then compare report metrics across runs with the same seed and episode length.

---

## Output locations

- Run-specific: `outputs/YYYYMMDD_HHMMSS_<scenario_name>_seed<N>/`
  - Measurement log, report, and (if enabled) MCP traffic.
- Reports summarize SINR traces, DSG, ceiling, (Phase 4) dual-fusion switching gain, and other configured measurements.
