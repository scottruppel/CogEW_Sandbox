"""
Five quantifiable capability metrics from PRD Section 6.

1. Distributed Sensing Gain: SINR(fused, 2 aircraft) - SINR(single aircraft)
2. Fusion Gap in 3D: Cohen's d between GMM and track catalog final reward
3. MCP Latency Budget: MCP round-trip / sensing cycle time
4. Graceful Degradation: SINR loss on node destruction, cycles to restabilize
5. Dual-Fusion Switching Gain: SINR(dual) - max(SINR(GMM-only), SINR(track-only))
"""
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("cogew_sandbox.metrics")


@dataclass
class SINRRecord:
    """Single SINR measurement with context."""
    step: int
    timestamp: float
    platform_id: str
    sinr_db: float
    fusion_kind: str
    event: str = ""  # e.g., "popup_activation", "node_loss", "fusion_switch"


@dataclass
class MetricsCollector:
    """Collects and computes the 5 PRD metrics."""
    sinr_traces: Dict[str, List[SINRRecord]] = field(default_factory=dict)
    mcp_latencies: List[float] = field(default_factory=list)
    sensing_cycle_times: List[float] = field(default_factory=list)
    node_loss_step: Optional[int] = None
    fusion_switch_events: List[Dict] = field(default_factory=list)

    def record_sinr(self, record: SINRRecord) -> None:
        key = f"{record.platform_id}_{record.fusion_kind}"
        if key not in self.sinr_traces:
            self.sinr_traces[key] = []
        self.sinr_traces[key].append(record)

    def record_mcp_latency(self, latency_s: float) -> None:
        self.mcp_latencies.append(latency_s)

    def record_sensing_cycle(self, cycle_time_s: float) -> None:
        self.sensing_cycle_times.append(cycle_time_s)

    def record_node_loss(self, step: int) -> None:
        self.node_loss_step = step

    def record_fusion_switch(self, event: Dict) -> None:
        self.fusion_switch_events.append(event)

    # --- Metric 1: Distributed Sensing Gain ---
    def distributed_sensing_gain(
        self, single_key: str, fused_key: str
    ) -> Optional[float]:
        """SINR(fused) - SINR(single), averaged over flight path."""
        single = self.sinr_traces.get(single_key)
        fused = self.sinr_traces.get(fused_key)
        if not single or not fused:
            return None
        min_len = min(len(single), len(fused))
        single_arr = np.array([r.sinr_db for r in single[:min_len]])
        fused_arr = np.array([r.sinr_db for r in fused[:min_len]])
        gain = float(np.mean(fused_arr - single_arr))
        logger.info("Distributed sensing gain: %.2f dB (target: 3-6 dB)", gain)
        return gain

    def mean_trace(self, key: str) -> Optional[float]:
        """Mean sinr_db over all records for a trace key (e.g. for per-step gain traces)."""
        trace = self.sinr_traces.get(key)
        if not trace:
            return None
        return float(np.mean([r.sinr_db for r in trace]))

    def get_trace_stats(
        self, key: str
    ) -> Optional[Tuple[float, float, float, float]]:
        """
        (mean, median, p05, p95) in dB for a trace key, or None if missing.
        Used for ceiling distribution (Phase 1).
        """
        trace = self.sinr_traces.get(key)
        if not trace:
            return None
        arr = np.array([r.sinr_db for r in trace])
        mean = float(np.mean(arr))
        median = float(np.median(arr))
        p05 = float(np.percentile(arr, 5))
        p95 = float(np.percentile(arr, 95))
        return (mean, median, p05, p95)

    # --- Metric 2: Fusion Gap in 3D ---
    def fusion_gap_cohens_d(
        self, gmm_key: str, track_key: str
    ) -> Optional[float]:
        """Cohen's d between GMM and track catalog SINR distributions."""
        gmm = self.sinr_traces.get(gmm_key)
        track = self.sinr_traces.get(track_key)
        if not gmm or not track:
            return None
        gmm_arr = np.array([r.sinr_db for r in gmm])
        track_arr = np.array([r.sinr_db for r in track])
        mean_diff = np.mean(gmm_arr) - np.mean(track_arr)
        pooled_std = np.sqrt((np.var(gmm_arr) + np.var(track_arr)) / 2.0)
        if pooled_std < 1e-10:
            return 0.0
        d = float(mean_diff / pooled_std)
        logger.info("Fusion gap Cohen's d: %.3f (target: |d| > 0.5)", d)
        return d

    # --- Metric 3: MCP Latency Budget ---
    def mcp_latency_budget(self) -> Optional[float]:
        """Average MCP round-trip time as fraction of average sensing cycle time."""
        if not self.mcp_latencies or not self.sensing_cycle_times:
            return None
        avg_latency = np.mean(self.mcp_latencies)
        avg_cycle = np.mean(self.sensing_cycle_times)
        if avg_cycle < 1e-10:
            return None
        budget = float(avg_latency / avg_cycle)
        pct = budget * 100
        logger.info(
            "MCP latency budget: %.1f%% (avg MCP=%.3fms, avg cycle=%.1fms, target: <10%%)",
            pct, avg_latency * 1000, avg_cycle * 1000,
        )
        return budget

    # --- Metric 4: Graceful Degradation ---
    def graceful_degradation(
        self, sinr_key: str, window_before: int = 10, window_after: int = 20
    ) -> Optional[Tuple[float, int]]:
        """
        SINR loss upon node destruction and cycles to restabilize.
        Returns (db_loss, cycles_to_restabilize).
        """
        if self.node_loss_step is None:
            return None
        trace = self.sinr_traces.get(sinr_key)
        if not trace:
            return None

        step_idx = None
        for i, r in enumerate(trace):
            if r.step >= self.node_loss_step:
                step_idx = i
                break
        if step_idx is None or step_idx < window_before:
            return None

        pre_sinr = np.mean([r.sinr_db for r in trace[step_idx - window_before:step_idx]])
        post_sinrs = [r.sinr_db for r in trace[step_idx:step_idx + window_after]]

        if not post_sinrs:
            return None

        min_post = np.min(post_sinrs)
        db_loss = float(pre_sinr - min_post)

        # Cycles to restabilize: first step within 1 dB of pre_sinr
        cycles_to_restab = len(post_sinrs)  # default: never restabilized
        threshold = pre_sinr - 1.0
        for i, s in enumerate(post_sinrs):
            if s >= threshold:
                cycles_to_restab = i
                break

        logger.info(
            "Graceful degradation: %.2f dB loss, %d cycles to restabilize "
            "(target: <3 dB, <5 cycles)", db_loss, cycles_to_restab,
        )
        return db_loss, cycles_to_restab

    # --- Metric 5: Dual-Fusion Switching Gain ---
    def dual_fusion_switching_gain(
        self, dual_key: str, gmm_key: str, track_key: str
    ) -> Optional[float]:
        """SINR(dual) - max(SINR(GMM-only), SINR(track-only)) over scenario."""
        dual = self.sinr_traces.get(dual_key)
        gmm = self.sinr_traces.get(gmm_key)
        track = self.sinr_traces.get(track_key)
        if not dual or not gmm or not track:
            return None
        min_len = min(len(dual), len(gmm), len(track))
        dual_arr = np.array([r.sinr_db for r in dual[:min_len]])
        gmm_arr = np.array([r.sinr_db for r in gmm[:min_len]])
        track_arr = np.array([r.sinr_db for r in track[:min_len]])
        best_single = np.maximum(gmm_arr, track_arr)
        gain = float(np.mean(dual_arr - best_single))
        logger.info("Dual-fusion switching gain: %.2f dB (target: >0 dB)", gain)
        return gain

    # --- H3 Transient Analysis ---
    def h3_transient_depth(
        self, sinr_key: str, popup_step: int, window: int = 30
    ) -> Optional[float]:
        """
        Measure SINR trough depth during pop-up jammer activation.
        Shallower trough = better adaptation.
        """
        trace = self.sinr_traces.get(sinr_key)
        if not trace:
            return None

        pre_idx = None
        for i, r in enumerate(trace):
            if r.step >= popup_step:
                pre_idx = i
                break
        if pre_idx is None or pre_idx < 5:
            return None

        pre_sinr = np.mean([r.sinr_db for r in trace[pre_idx - 5:pre_idx]])
        post_sinrs = [r.sinr_db for r in trace[pre_idx:pre_idx + window]]
        if not post_sinrs:
            return None

        trough = float(pre_sinr - np.min(post_sinrs))
        logger.info("H3 transient depth for %s: %.2f dB", sinr_key, trough)
        return trough

    def reset(self) -> None:
        self.sinr_traces.clear()
        self.mcp_latencies.clear()
        self.sensing_cycle_times.clear()
        self.node_loss_step = None
        self.fusion_switch_events.clear()
