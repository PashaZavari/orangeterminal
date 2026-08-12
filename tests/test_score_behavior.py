import numpy as np
import pandas as pd

from orange_score import EngineConfig, score_prices


def series_with_recent_regime(recent_drift: float, seed: int):
    rng = np.random.default_rng(seed)
    n = 1100
    r = rng.normal(0.0001, 0.010, n)
    r[-140:] += recent_drift
    price = 100 * np.exp(np.cumsum(r))
    return pd.Series(price, index=pd.date_range("2021-01-01", periods=n, freq="B"))


def test_recent_uptrend_scores_above_recent_downtrend():
    config_up = EngineConfig().fast()
    config_up.strong_trend_threshold = 0.01
    up_score, _ = score_prices(series_with_recent_regime(0.0025, 10), config_up)

    config_down = EngineConfig().fast()
    config_down.strong_trend_threshold = 0.01
    down_score, _ = score_prices(series_with_recent_regime(-0.0025, 11), config_down)

    assert up_score.score > down_score.score
