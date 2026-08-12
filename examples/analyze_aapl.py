from orange_score import EngineConfig, score_prices
from orange_score.data import fetch_yahoo_prices

prices = fetch_yahoo_prices("AAPL", start="2015-01-01")
score, engine = score_prices(prices, EngineConfig().fast())

print(f"Orange Score: {score.score:.1f}/100 — {score.label}")
print(score.components)
print(engine.clustering.table[["display_name", "probability"]])
