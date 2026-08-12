from orange_score import EngineConfig, score_prices
from orange_score.data import load_csv_prices

prices = load_csv_prices("prices.csv", date_column="date", price_column="price")
score, engine = score_prices(prices, EngineConfig().fast())
print(score.as_dict())
