"""
SINR Trace Panel: real-time SINR over time with scenario event markers.

Supports overlaying GMM, track catalog, and dual-fusion traces.
"""
import plotly.graph_objects as go
from typing import Dict, List, Optional


def create_sinr_figure() -> go.Figure:
    """Create the SINR trace figure."""
    fig = go.Figure()
    fig.update_layout(
        xaxis=dict(title="Step"),
        yaxis=dict(title="SINR (dB)"),
        showlegend=True,
        margin=dict(l=50, r=20, t=30, b=40),
        plot_bgcolor="#1a1a2e",
        paper_bgcolor="#16213e",
        font=dict(color="#e0e0e0"),
    )
    return fig


def add_sinr_trace(
    fig: go.Figure,
    steps: List[int],
    sinr_values: List[float],
    label: str,
    color: str = "#00ff88",
    dash: Optional[str] = None,
) -> None:
    """Add a SINR trace line."""
    fig.add_trace(go.Scatter(
        x=steps,
        y=sinr_values,
        mode="lines",
        name=label,
        line=dict(color=color, width=2, dash=dash),
    ))


def add_event_markers(
    fig: go.Figure,
    events: List[Dict],
    y_range: tuple = (-10, 40),
) -> None:
    """
    Add vertical event markers (pop-up activation, node loss, fusion switch).
    events: [{step: int, label: str, color: str}]
    """
    for ev in events:
        fig.add_vline(
            x=ev["step"],
            line=dict(color=ev.get("color", "#ffaa00"), width=1, dash="dash"),
            annotation_text=ev.get("label", ""),
            annotation_position="top right",
            annotation_font=dict(size=9, color=ev.get("color", "#ffaa00")),
        )


def build_sinr_panel(
    traces: Dict[str, Dict],
    events: List[Dict] = None,
) -> go.Figure:
    """
    Build a complete SINR panel with multiple traces and events.
    traces: {label: {steps: [...], sinr: [...], color: str, dash: str|None}}
    """
    fig = create_sinr_figure()

    for label, data in traces.items():
        add_sinr_trace(
            fig,
            data["steps"],
            data["sinr"],
            label=label,
            color=data.get("color", "#00ff88"),
            dash=data.get("dash"),
        )

    if events:
        add_event_markers(fig, events)

    return fig
