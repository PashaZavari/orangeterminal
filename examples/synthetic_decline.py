import numpy as np
import pandas as pd

from orange_score import EngineConfig, score_prices

rng = np.random.default_rng(42)
n = 1200
returns = rng.normal(-0.0008, 0.012, n)
returns[-150:] += -0.0025
prices = 200 * np.exp(np.cumsum(returns))
series = pd.Series(prices, index=pd.date_range("2021-01-01", periods=n, freq="B"))

config = EngineConfig().fast()
score, engine = score_prices(series, config)
print(f"Orange Score: {score.score:.1f} — {score.label}")
print(f"Current annualized log-price slope: {engine.market_state.current_price_trend:.2%}")
print(engine.clustering.table[["display_name", "probability", "expected_terminal_return"]])
