import numpy as np
import pandas as pd

from orange_score.config import EngineConfig
from orange_score.manifold import calculate_manifold_status
from orange_score.state import build_market_state


def synthetic_prices(n=1100, seed=1):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0002, 0.012, n)
    price = 100 * np.exp(np.cumsum(returns))
    return pd.Series(price, index=pd.date_range("2020-01-01", periods=n, freq="B"))


def test_market_state_and_manifold_are_finite():
    config = EngineConfig().fast()
    state = build_market_state(synthetic_prices(), config)
    assert np.isfinite(state.current_raw_state.to_numpy()).all()
    manifold = calculate_manifold_status(state, config)
    assert manifold.status != "Unavailable"
    assert manifold.feature_count >= config.manifold_minimum_features
    assert manifold.distance is not None and np.isfinite(manifold.distance)
