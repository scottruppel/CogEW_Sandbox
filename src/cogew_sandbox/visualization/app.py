"""
Main Tactical Display: Plotly Dash app with 4 panels.

1. Map View (top-down 2D map)
2. SINR Trace Panel
3. MCP Traffic Panel
4. Grid Encoding Panel

Designed for live demonstration and post-hoc analysis.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("cogew_sandbox.visualization")

try:
    import dash
    from dash import dcc, html
    from dash.dependencies import Input, Output
    DASH_AVAILABLE = True
except ImportError:
    DASH_AVAILABLE = False
    logger.warning("Dash not available; tactical display disabled")

from .map_view import add_emitters, add_mcp_links, add_platforms, create_map_figure
from .sinr_trace import build_sinr_panel
from .mcp_panel import build_mcp_panel
from .grid_panel import build_grid_panel


class TacticalDisplay:
    """
    Four-panel tactical display for live demonstration.
    Reads simulation state and updates all panels.
    """

    def __init__(self, update_interval_ms: int = 500):
        self._update_interval = update_interval_ms
        self._state: Dict[str, Any] = {
            "platforms": {},
            "emitters": [],
            "sinr_traces": {},
            "events": [],
            "mcp_latencies": [],
            "mcp_message_counts": {},
            "node_health": {},
            "gmm_state": np.zeros(128),
            "track_state": np.zeros(128),
            "active_engine": "track",
        }

    def update_state(self, **kwargs) -> None:
        """Update display state from simulation data."""
        self._state.update(kwargs)

    def update_platforms(self, platforms: Dict[str, dict]) -> None:
        self._state["platforms"] = platforms

    def update_emitters(self, emitters: List[dict]) -> None:
        self._state["emitters"] = emitters

    def add_sinr_point(self, label: str, step: int, sinr_db: float,
                       color: str = "#00ff88", dash: str = None) -> None:
        if label not in self._state["sinr_traces"]:
            self._state["sinr_traces"][label] = {
                "steps": [], "sinr": [], "color": color, "dash": dash,
            }
        self._state["sinr_traces"][label]["steps"].append(step)
        self._state["sinr_traces"][label]["sinr"].append(sinr_db)

    def add_event(self, step: int, label: str, color: str = "#ffaa00") -> None:
        self._state["events"].append({"step": step, "label": label, "color": color})

    def update_mcp(self, latencies: List[float], msg_counts: Dict[str, int],
                   health: Dict[str, str]) -> None:
        self._state["mcp_latencies"] = latencies
        self._state["mcp_message_counts"] = msg_counts
        self._state["node_health"] = health

    def update_grid_states(self, gmm: np.ndarray, track: np.ndarray,
                           active: str = "track") -> None:
        self._state["gmm_state"] = gmm
        self._state["track_state"] = track
        self._state["active_engine"] = active

    def build_map(self):
        fig = create_map_figure()
        add_platforms(fig, self._state["platforms"])
        add_emitters(fig, self._state["emitters"])

        # MCP links
        node_positions = {
            pid: p["position"]
            for pid, p in self._state["platforms"].items()
            if p.get("alive", True)
        }
        if len(node_positions) > 1:
            pids = list(node_positions.keys())
            links = [(pids[i], pids[j])
                     for i in range(len(pids))
                     for j in range(i + 1, len(pids))]
            add_mcp_links(fig, node_positions, links)

        return fig

    def build_sinr(self):
        return build_sinr_panel(
            self._state["sinr_traces"],
            self._state["events"],
        )

    def build_mcp(self):
        return build_mcp_panel(
            self._state["mcp_latencies"],
            self._state["mcp_message_counts"],
            self._state["node_health"],
        )

    def build_grid(self):
        return build_grid_panel(
            self._state["gmm_state"],
            self._state["track_state"],
            self._state["active_engine"],
        )

    def create_app(self) -> Optional[Any]:
        """Create the Dash application with all 4 panels."""
        if not DASH_AVAILABLE:
            logger.error("Dash not installed; cannot create tactical display")
            return None

        app = dash.Dash(__name__)

        app.layout = html.Div(
            style={"backgroundColor": "#0a0a1a", "padding": "10px"},
            children=[
                html.H2(
                    "CogEW Sandbox - Tactical Display",
                    style={"color": "#00ff88", "textAlign": "center",
                           "fontFamily": "monospace"},
                ),
                html.Div(
                    style={"display": "grid", "gridTemplateColumns": "1fr 1fr",
                           "gap": "10px"},
                    children=[
                        dcc.Graph(id="map-view", style={"height": "45vh"}),
                        dcc.Graph(id="sinr-trace", style={"height": "45vh"}),
                        dcc.Graph(id="mcp-traffic", style={"height": "45vh"}),
                        dcc.Graph(id="grid-encoding", style={"height": "45vh"}),
                    ],
                ),
                dcc.Interval(
                    id="refresh-interval",
                    interval=self._update_interval,
                    n_intervals=0,
                ),
            ],
        )

        @app.callback(
            [
                Output("map-view", "figure"),
                Output("sinr-trace", "figure"),
                Output("mcp-traffic", "figure"),
                Output("grid-encoding", "figure"),
            ],
            [Input("refresh-interval", "n_intervals")],
        )
        def update_panels(_):
            return (
                self.build_map(),
                self.build_sinr(),
                self.build_mcp(),
                self.build_grid(),
            )

        return app

    def save_snapshot(self, output_dir: str, step: int) -> None:
        """Save static HTML snapshots of all panels."""
        out = Path(output_dir) / "viz_snapshots"
        out.mkdir(parents=True, exist_ok=True)

        self.build_map().write_html(str(out / f"map_step{step}.html"))
        self.build_sinr().write_html(str(out / f"sinr_step{step}.html"))
        self.build_mcp().write_html(str(out / f"mcp_step{step}.html"))
        self.build_grid().write_html(str(out / f"grid_step{step}.html"))
        logger.info("Visualization snapshots saved to %s", out)
