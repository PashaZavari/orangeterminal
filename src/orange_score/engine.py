from __future__ import annotations

import pandas as pd

from .clustering import cluster_trajectories
from .config import EngineConfig, OrangeScoreConfig
from .ensemble import assemble_paths, calculate_candidate_weights, fit_all_current_conditioned_candidates
from .manifold import calculate_manifold_status
from .models import EngineResult
from .score import calculate_orange_score
from .state import build_market_state
from .summary import (
    build_risk_controls,
    select_coherent_state_band,
    summarize_disagreement,
    summarize_probability_paths,
    summarize_zeta_transition,
)


def run_engine(prices: pd.Series, config: EngineConfig | None = None) -> EngineResult:
    config = config or EngineConfig()
    market_state = build_market_state(prices, config)
    candidates = fit_all_current_conditioned_candidates(market_state, config)
    paths = assemble_paths(candidates, config)
    weights, weight_table, effective_count = calculate_candidate_weights(candidates, config)
    import numpy as np

    current = {
        "price": market_state.current_price,
        "zeta_mobius": float(market_state.current_raw_state["zeta_mobius"]),
        "volatility": float(
            np.exp(market_state.current_raw_state["log_volatility"])
            * np.sqrt(config.trading_days_per_year)
        ),
    }
    clustering = cluster_trajectories(paths, weights, current, config)
    weight_table = weight_table.copy()
    weight_table["cluster"] = clustering.cluster + 1
    weight_table["regime"] = [
        clustering.table.iloc[c].display_name for c in clustering.cluster
    ]
    state_band = select_coherent_state_band(paths, weights, clustering, config)
    path_summary = summarize_probability_paths(
        paths, weights, market_state.current_price, config, state_band
    )
    zeta_transition = summarize_zeta_transition(
        paths,
        path_summary,
        weights,
        current["zeta_mobius"],
        market_state,
        config,
    )
    disagreement = summarize_disagreement(
        clustering.table,
        path_summary,
        paths,
        weights,
        effective_count,
        config,
    )
    manifold = calculate_manifold_status(market_state, config)
    risk_controls = build_risk_controls(
        path_summary, disagreement, zeta_transition, config
    )
    return EngineResult(
        market_state=market_state,
        candidates=candidates,
        paths=paths,
        weights=weights,
        weight_table=weight_table,
        effective_candidate_count=effective_count,
        clustering=clustering,
        state_band=state_band,
        path_summary=path_summary,
        zeta_transition=zeta_transition,
        disagreement=disagreement,
        manifold=manifold,
        risk_controls=risk_controls,
    )


def score_prices(
    prices: pd.Series,
    engine_config: EngineConfig | None = None,
    score_config: OrangeScoreConfig | None = None,
):
    engine = run_engine(prices, engine_config)
    score = calculate_orange_score(engine, score_config)
    return score, engine
