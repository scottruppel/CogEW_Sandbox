"""
MCP Traffic Panel: real-time message flow, latency histogram, node health.
"""
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional


def build_mcp_panel(
    latencies_ms: List[float],
    message_counts: Dict[str, int],
    node_health: Dict[str, str],
) -> go.Figure:
    """
    Build MCP traffic panel with latency histogram and node health.
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Latency Distribution", "Messages by Type",
                        "Node Health", "Latency Over Time"),
        specs=[[{"type": "histogram"}, {"type": "bar"}],
               [{"type": "table"}, {"type": "scatter"}]],
    )

    # Latency histogram
    if latencies_ms:
        fig.add_trace(
            go.Histogram(
                x=latencies_ms, nbinsx=30,
                marker_color="#00aaff", name="Latency",
            ),
            row=1, col=1,
        )

    # Message counts by type
    if message_counts:
        fig.add_trace(
            go.Bar(
                x=list(message_counts.keys()),
                y=list(message_counts.values()),
                marker_color="#00ff88", name="Messages",
            ),
            row=1, col=2,
        )

    # Node health table
    if node_health:
        health_colors = {"healthy": "#00ff88", "degraded": "#ffaa00", "destroyed": "#ff4444"}
        fig.add_trace(
            go.Table(
                header=dict(
                    values=["Node", "Status"],
                    fill_color="#16213e",
                    font=dict(color="#e0e0e0"),
                ),
                cells=dict(
                    values=[
                        list(node_health.keys()),
                        list(node_health.values()),
                    ],
                    fill_color="#1a1a2e",
                    font=dict(
                        color=[
                            [health_colors.get(v, "#e0e0e0") for v in node_health.values()],
                        ] * 2,
                    ),
                ),
            ),
            row=2, col=1,
        )

    # Latency over time
    if latencies_ms:
        fig.add_trace(
            go.Scatter(
                y=latencies_ms, mode="lines",
                line=dict(color="#00aaff", width=1),
                name="Latency (ms)",
            ),
            row=2, col=2,
        )

    fig.update_layout(
        showlegend=False,
        margin=dict(l=40, r=20, t=40, b=40),
        plot_bgcolor="#1a1a2e",
        paper_bgcolor="#16213e",
        font=dict(color="#e0e0e0"),
    )
    return fig
