"""
Grid Encoding Panel: live comparison of GMM and track catalog state vectors.

32-bar chart side-by-side showing threat grid, SNR grid, and summary vector.
Highlights which fusion engine is currently driving beamforming.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional


def build_grid_panel(
    gmm_state: np.ndarray,
    track_state: np.ndarray,
    active_engine: str = "track",
    n_grid: int = 32,
) -> go.Figure:
    """
    Build grid encoding comparison panel.
    State layout: [threat(n_grid), snr(n_grid), summary(state_dim - 2*n_grid)]
    """
    angles = np.linspace(-90, 90, n_grid)

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Threat Grid (GMM)", "Threat Grid (Track)",
            "SNR Grid (GMM)", "SNR Grid (Track)",
        ),
    )

    gmm_threat = gmm_state[:n_grid] if len(gmm_state) >= n_grid else np.zeros(n_grid)
    track_threat = track_state[:n_grid] if len(track_state) >= n_grid else np.zeros(n_grid)
    gmm_snr = gmm_state[n_grid:2 * n_grid] if len(gmm_state) >= 2 * n_grid else np.zeros(n_grid)
    track_snr = track_state[n_grid:2 * n_grid] if len(track_state) >= 2 * n_grid else np.zeros(n_grid)

    active_color = "#00ff88"
    inactive_color = "#555555"

    gmm_color = active_color if active_engine == "gmm" else inactive_color
    track_color = active_color if active_engine == "track" else inactive_color

    fig.add_trace(go.Bar(
        x=angles, y=gmm_threat, marker_color=gmm_color, name="GMM Threat",
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=angles, y=track_threat, marker_color=track_color, name="Track Threat",
    ), row=1, col=2)

    fig.add_trace(go.Bar(
        x=angles, y=gmm_snr, marker_color=gmm_color.replace("ff", "aa"), name="GMM SNR",
    ), row=2, col=1)

    fig.add_trace(go.Bar(
        x=angles, y=track_snr, marker_color=track_color.replace("ff", "aa"), name="Track SNR",
    ), row=2, col=2)

    title_suffix = f" | Active: {active_engine.upper()}"
    fig.update_layout(
        title=f"Grid Encoding Comparison{title_suffix}",
        showlegend=False,
        margin=dict(l=40, r=20, t=50, b=40),
        plot_bgcolor="#1a1a2e",
        paper_bgcolor="#16213e",
        font=dict(color="#e0e0e0"),
    )

    for i in range(1, 3):
        for j in range(1, 3):
            fig.update_xaxes(title_text="Angle (deg)", row=i, col=j)
            fig.update_yaxes(title_text="Normalized", row=i, col=j)

    return fig
