# CogEW Sandbox

3D multi-platform cognitive electronic warfare demonstration sandbox.

Validates the GMM beamforming research findings from the EW Experiments codebase
in a realistic distributed sensing environment with MCP orchestration, heterogeneous
platforms, and a measurement framework producing 5 quantifiable capability metrics.

## Quick Start

```bash
# Install EW Experiments as editable dependency
pip install -e "../EW Experiments"

# Install sandbox
pip install -e ".[dev]"

# Run Phase 1 demo (single aircraft)
python scripts/run_phase1.py

# Run all tests
pytest tests/ -v
```

## Demonstration Phases

| Phase | Script | Description |
|-------|--------|-------------|
| 1 | `run_phase1.py` | Single aircraft, local fusion, adaptive beamforming |
| 2 | `run_phase2.py` | Two aircraft, distributed sensing via MCP |
| 3 | `run_phase3.py` | Heterogeneous nodes, expendable drone, graceful degradation |
| 4 | `run_phase4.py` | Dual-fusion meta-controller with live switching |

## Five Capability Metrics

1. **Distributed Sensing Gain**: SINR(fused) - SINR(single) — target: 3-6 dB
2. **Fusion Gap in 3D**: Cohen's d between GMM and track catalog — target: |d| > 0.5
3. **MCP Latency Budget**: round-trip / sensing cycle — target: < 10%
4. **Graceful Degradation**: SINR loss on node destruction — target: < 3 dB, < 5 cycles
5. **Dual-Fusion Switching Gain**: SINR(dual) - max(single) — target: > 0 dB

## Architecture

- **Scene Server**: 3D EM environment with free-space propagation, 7 emitter types
- **MCP Server**: ZeroMQ-based message routing (PUB/SUB + REQ/REP)
- **Aircraft Nodes (Tier 2)**: Phased array sensor, local GMM/track fusion, RL beamforming
- **Drone Node (Tier 2E)**: Cheap SDR, high P_miss, expendable
- **Command Center (Tier 1)**: Multi-source fusion, dual-fusion meta-controller
- **Tactical Display**: Plotly Dash with map, SINR trace, MCP traffic, grid encoding panels

## Dependencies

- Python 3.10+
- cogew-research (EW Experiments)
- numpy, scipy, torch, pyzmq, msgpack, plotly, dash, hydra-core, gymnasium, stable-baselines3
