import numpy as np
import pandas as pd

from orange_score import EngineConfig, score_prices


def make_prices(drift, final_shock=0.0, seed=42, n=1000):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, 0.010, n)
    if final_shock:
        r[-120:] += final_shock
    p = 150 * np.exp(np.cumsum(r))
    return pd.Series(p, index=pd.date_range("2020-01-01", periods=n, freq="B"))


def test_end_to_end_score_is_bounded():
    config = EngineConfig().fast()
    config.require_terminal_trend_consistency = False
    config.require_initial_trend_consistency = False
    score, engine = score_prices(make_prices(0.0002), config)
    assert 0 <= score.score <= 100
    assert score.label in {"Critical", "Weak", "Mixed", "Healthy", "Strong"}
    assert engine.clustering.table.probability.sum() == pytest.approx(1.0)


def test_strong_decline_does_not_admit_higher_terminal_paths():
    config = EngineConfig().fast()
    config.strong_trend_threshold = 0.01
    config.minimum_probability_candidates = 2
    prices = make_prices(-0.0001, final_shock=-0.0030, seed=7)
    score, engine = score_prices(prices, config)
    if engine.market_state.current_price_trend < -config.strong_trend_threshold:
        assert all(candidate.terminal_log_move <= 0 for candidate in engine.candidates)


import pytest  # noqa: E402
