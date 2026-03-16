"""
Top-down 2D map panel: aircraft positions with heading indicators,
emitter locations with range rings, GMM threat density heatmap,
beam patterns, exploitable corridors, MCP link lines.
"""
import numpy as np
import plotly.graph_objects as go
from typing import Dict, List, Optional


def create_map_figure(
    area_extent_m: float = 50000,
) -> go.Figure:
    """Create the base map figure with proper axis configuration."""
    fig = go.Figure()
    half = area_extent_m / 2
    fig.update_layout(
        xaxis=dict(
            title="East (km)", range=[-half / 1000, half / 1000],
            scaleanchor="y", scaleratio=1,
        ),
        yaxis=dict(title="North (km)", range=[-half / 1000, half / 1000]),
        showlegend=True,
        margin=dict(l=40, r=20, t=30, b=40),
        plot_bgcolor="#1a1a2e",
        paper_bgcolor="#16213e",
        font=dict(color="#e0e0e0"),
    )
    return fig


def add_platforms(
    fig: go.Figure,
    platforms: Dict[str, dict],
) -> None:
    """
    Add platform markers with heading indicators.
    platforms: {id: {position: [e,n,u], heading_rad: float, alive: bool, tier: str}}
    """
    colors = {"2": "#00ff88", "2E": "#ffaa00", "1": "#00aaff"}
    symbols = {"2": "triangle-up", "2E": "diamond", "1": "square"}

    for pid, p in platforms.items():
        if not p.get("alive", True):
            continue
        pos = p["position"]
        tier = p.get("tier", "2")
        fig.add_trace(go.Scatter(
            x=[pos[0] / 1000], y=[pos[1] / 1000],
            mode="markers+text",
            marker=dict(
                size=14, color=colors.get(tier, "#ffffff"),
                symbol=symbols.get(tier, "circle"),
                line=dict(width=1, color="#ffffff"),
            ),
            text=[pid],
            textposition="top center",
            textfont=dict(size=10, color="#ffffff"),
            name=pid,
            showlegend=True,
        ))


def add_emitters(
    fig: go.Figure,
    emitters: List[dict],
) -> None:
    """
    Add emitter markers with classification-based styling.
    emitters: [{id, position: [e,n,u], classification, active}]
    """
    colors = {"jammer": "#ff4444", "comm": "#4488ff", "unknown": "#888888"}

    for em in emitters:
        if not em.get("active", True):
            continue
        pos = em["position"]
        cls = em.get("classification", "unknown")
        fig.add_trace(go.Scatter(
            x=[pos[0] / 1000], y=[pos[1] / 1000],
            mode="markers+text",
            marker=dict(
                size=10, color=colors.get(cls, "#888888"),
                symbol="x" if cls == "jammer" else "circle",
                line=dict(width=1, color="#ffffff"),
            ),
            text=[em["id"]],
            textposition="bottom center",
            textfont=dict(size=9, color=colors.get(cls, "#888888")),
            name=em["id"],
            showlegend=False,
        ))


def add_threat_heatmap(
    fig: go.Figure,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    threat_density: np.ndarray,
) -> None:
    """Add GMM threat density as contour overlay."""
    fig.add_trace(go.Contour(
        x=grid_x / 1000,
        y=grid_y / 1000,
        z=threat_density,
        colorscale=[[0, "rgba(0,0,0,0)"], [0.3, "rgba(255,255,0,0.2)"],
                     [0.6, "rgba(255,128,0,0.4)"], [1, "rgba(255,0,0,0.6)"]],
        showscale=False,
        contours=dict(showlabels=False),
        name="Threat Density",
        showlegend=True,
    ))


def add_mcp_links(
    fig: go.Figure,
    node_positions: Dict[str, List[float]],
    active_links: List[tuple],
) -> None:
    """Draw MCP connection lines between nodes."""
    for src, dst in active_links:
        if src in node_positions and dst in node_positions:
            p1 = node_positions[src]
            p2 = node_positions[dst]
            fig.add_trace(go.Scatter(
                x=[p1[0] / 1000, p2[0] / 1000],
                y=[p1[1] / 1000, p2[1] / 1000],
                mode="lines",
                line=dict(color="rgba(0,170,255,0.3)", width=1, dash="dot"),
                showlegend=False,
            ))
