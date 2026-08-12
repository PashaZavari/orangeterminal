from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .models import EngineResult

ORANGE = "#ff8a24"
DARK = "#15120f"


def price_fan(engine: EngineResult) -> go.Figure:
    s = engine.path_summary
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=s.horizon,
            y=s.return_q90,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=s.horizon,
            y=s.return_q10,
            mode="lines",
            fill="tonexty",
            name="10–90% scenario band",
            line=dict(width=0),
            fillcolor="rgba(255,138,36,0.18)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=s.horizon,
            y=s.expected_return,
            mode="lines",
            name="Expected return",
            line=dict(color=ORANGE, width=4),
        )
    )
    fig.update_layout(
        template="plotly_white",
        title="Expected return by horizon",
        xaxis_title="Trading-day horizon",
        yaxis_title="Return",
        yaxis_tickformat=".1%",
    )
    return fig


def regime_probabilities(engine: EngineResult) -> go.Figure:
    table = engine.clustering.table
    fig = go.Figure(
        go.Bar(
            x=table.probability,
            y=table.display_name,
            orientation="h",
            marker_color=ORANGE,
        )
    )
    fig.update_layout(
        template="plotly_white",
        title="Scenario likelihoods",
        xaxis_title="Probability",
        xaxis_tickformat=".0%",
        yaxis_title="",
        yaxis=dict(autorange="reversed"),
    )
    return fig


def state_space_3d(engine: EngineResult, max_paths: int = 60) -> go.Figure:
    ranked = np.argsort(engine.weights)[::-1][:max_paths]
    fig = go.Figure()
    for idx in ranked:
        fig.add_trace(
            go.Scatter3d(
                x=engine.paths.price[idx],
                y=engine.paths.zeta_mobius[idx],
                z=engine.paths.volatility[idx],
                mode="lines",
                line=dict(width=2),
                opacity=0.25,
                showlegend=False,
                hovertemplate=(
                    "Price %{x:.2f}<br>ZM %{y:.6f}<br>Vol %{z:.1%}<extra></extra>"
                ),
            )
        )
    mean_price = np.average(engine.paths.price, axis=0, weights=engine.weights)
    mean_zm = np.average(engine.paths.zeta_mobius, axis=0, weights=engine.weights)
    mean_vol = np.average(engine.paths.volatility, axis=0, weights=engine.weights)
    fig.add_trace(
        go.Scatter3d(
            x=mean_price,
            y=mean_zm,
            z=mean_vol,
            mode="lines",
            name="Probability-weighted mean",
            line=dict(color="black", width=7),
        )
    )
    fig.update_layout(
        title="Current-conditioned RDE state space",
        scene=dict(
            xaxis_title="RDE-implied price",
            yaxis_title="Zeta–Möbius state",
            zaxis_title="Annualized volatility",
        ),
    )
    return fig
