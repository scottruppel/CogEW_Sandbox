"""
Post-run measurement report generation.

Produces a structured summary of all 5 PRD metrics from a completed run.
Compatible with publication_analysis.py aggregation format.
"""
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from .metrics import MetricsCollector

logger = logging.getLogger("cogew_sandbox.report")


@dataclass
class MeasurementReport:
    """Structured output of all 5 PRD metrics."""
    scenario_name: str
    seed: int
    total_steps: int

    # Metric 1
    distributed_sensing_gain_db: Optional[float] = None
    # Metric 1b: Pure information value (CC nulls vs local nulls, perfect LCMV; no agent)
    dsg_theoretical_ceiling_db: Optional[float] = None
    # Phase 1: Oracle ceiling (true jammer angles vs local) and ceiling distribution
    dsg_theoretical_ceiling_oracle_db: Optional[float] = None
    dsg_ceiling_median_db: Optional[float] = None
    dsg_ceiling_p05_db: Optional[float] = None
    dsg_ceiling_p95_db: Optional[float] = None
    # Metric 2
    fusion_gap_cohens_d: Optional[float] = None
    # Metric 3
    mcp_latency_budget_pct: Optional[float] = None
    # Metric 4
    degradation_db_loss: Optional[float] = None
    degradation_cycles_to_restab: Optional[int] = None
    # Metric 5
    dual_fusion_switching_gain_db: Optional[float] = None
    # H3
    h3_gmm_trough_db: Optional[float] = None
    h3_track_trough_db: Optional[float] = None


def generate_report(
    collector: MetricsCollector,
    scenario_name: str,
    seed: int,
    total_steps: int,
    popup_step: Optional[int] = None,
) -> MeasurementReport:
    """Compute all metrics and produce a structured report."""
    report = MeasurementReport(
        scenario_name=scenario_name,
        seed=seed,
        total_steps=total_steps,
    )

    # Metric 1: Distributed sensing gain = agent's gain over local baseline (trained policy with CC)
    # Agent trace = actual SINR from RL policy when it has CC fused state
    # Local = perfect LCMV with local null angles (baseline)
    report.distributed_sensing_gain_db = collector.distributed_sensing_gain(
        "aircraft_1_local", "aircraft_1_agent",
    )

    # Metric 1b: Theoretical ceiling = pure info value (CC vs local null angles, perfect LCMV; no RL)
    report.dsg_theoretical_ceiling_db = collector.mean_trace("aircraft_1_dsg_ceiling")
    # Phase 1: Oracle ceiling and ceiling distribution
    report.dsg_theoretical_ceiling_oracle_db = collector.mean_trace(
        "aircraft_1_dsg_ceiling_oracle",
    )
    ceiling_stats = collector.get_trace_stats("aircraft_1_dsg_ceiling")
    if ceiling_stats is not None:
        _mean, report.dsg_ceiling_median_db, report.dsg_ceiling_p05_db, report.dsg_ceiling_p95_db = ceiling_stats

    # Metric 2: Fusion gap
    report.fusion_gap_cohens_d = collector.fusion_gap_cohens_d(
        "aircraft_1_gmm", "aircraft_1_track",
    )

    # Metric 3: MCP latency budget
    budget = collector.mcp_latency_budget()
    if budget is not None:
        report.mcp_latency_budget_pct = budget * 100.0

    # Metric 4: Graceful degradation
    degrad = collector.graceful_degradation("command_center_gmm")
    if degrad is not None:
        report.degradation_db_loss = degrad[0]
        report.degradation_cycles_to_restab = degrad[1]

    # Metric 5: Dual-fusion switching gain
    report.dual_fusion_switching_gain_db = collector.dual_fusion_switching_gain(
        "command_center_dual", "command_center_dual_gmm", "command_center_dual_track",
    )

    # H3 transient
    if popup_step is not None:
        report.h3_gmm_trough_db = collector.h3_transient_depth(
            "aircraft_1_gmm", popup_step,
        )
        report.h3_track_trough_db = collector.h3_transient_depth(
            "aircraft_1_track", popup_step,
        )

    return report


def save_report(report: MeasurementReport, output_dir: Path) -> Path:
    """Save report as JSON."""
    path = output_dir / "measurement_report.json"
    with open(path, "w") as f:
        json.dump(asdict(report), f, indent=2)
    logger.info("Report saved to %s", path)
    return path


def print_report(report: MeasurementReport) -> None:
    """Print a human-readable summary to console."""
    lines = [
        f"\n{'='*60}",
        f"  CogEW Sandbox Measurement Report",
        f"  Scenario: {report.scenario_name} | Seed: {report.seed}",
        f"  Steps: {report.total_steps}",
        f"{'='*60}",
    ]

    def _fmt(val, unit="", target=""):
        if val is None:
            return "N/A"
        return f"{val:.2f}{unit}" + (f"  (target: {target})" if target else "")

    lines.append(f"\n  1. Distributed Sensing Gain:  {_fmt(report.distributed_sensing_gain_db, ' dB', '3-6 dB')}")
    lines.append(f"  1b. DSG theoretical ceiling:   {_fmt(report.dsg_theoretical_ceiling_db, ' dB', '3-6 dB (pure info)')}")
    if report.dsg_theoretical_ceiling_oracle_db is not None:
        lines.append(f"      DSG ceiling (oracle):      {_fmt(report.dsg_theoretical_ceiling_oracle_db, ' dB', 'true jammer angles vs local')}")
    if (
        report.dsg_ceiling_median_db is not None
        and report.dsg_ceiling_p05_db is not None
        and report.dsg_ceiling_p95_db is not None
    ):
        lines.append(
            f"      Ceiling median / p05–p95:  {report.dsg_ceiling_median_db:.2f} dB / "
            f"[{report.dsg_ceiling_p05_db:.2f}, {report.dsg_ceiling_p95_db:.2f}] dB"
        )
    lines.append(f"  2. Fusion Gap (Cohen's d):    {_fmt(report.fusion_gap_cohens_d, '', '|d| > 0.5')}")
    lines.append(f"  3. MCP Latency Budget:        {_fmt(report.mcp_latency_budget_pct, '%', '< 10%')}")

    if report.degradation_db_loss is not None:
        lines.append(f"  4. Degradation Loss:          {report.degradation_db_loss:.2f} dB  (target: < 3 dB)")
        lines.append(f"     Cycles to Restabilize:     {report.degradation_cycles_to_restab}  (target: < 5)")
    else:
        lines.append(f"  4. Graceful Degradation:      N/A")

    lines.append(f"  5. Dual-Fusion Switching Gain: {_fmt(report.dual_fusion_switching_gain_db, ' dB', '> 0 dB')}")

    if report.h3_gmm_trough_db is not None:
        lines.append(f"\n  H3 GMM Trough:                {report.h3_gmm_trough_db:.2f} dB")
        lines.append(f"  H3 Track Trough:              {_fmt(report.h3_track_trough_db, ' dB')}")

    lines.append(f"{'='*60}\n")
    print("\n".join(lines))
