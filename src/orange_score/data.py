from __future__ import annotations

from datetime import date

import pandas as pd


def fetch_yahoo_prices(
    ticker: str,
    start: str | date = "2010-01-01",
    end: str | date | None = None,
) -> pd.Series:
    """Fetch adjusted daily prices using the optional yfinance dependency."""

    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on optional network package
        raise ImportError(
            "Yahoo fetching requires yfinance. Install with `pip install orange-score`."
        ) from exc
    data = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if data.empty:
        raise ValueError(f"No Yahoo Finance data returned for {ticker!r}.")
    if isinstance(data.columns, pd.MultiIndex):
        fields = data.columns.get_level_values(0)
        if "Adj Close" in fields:
            series = data.xs("Adj Close", axis=1, level=0).iloc[:, 0]
        elif "Close" in fields:
            series = data.xs("Close", axis=1, level=0).iloc[:, 0]
        else:
            raise ValueError("Yahoo response did not contain Close or Adj Close.")
    elif "Adj Close" in data.columns:
        series = data["Adj Close"]
    elif "Close" in data.columns:
        series = data["Close"]
    else:
        raise ValueError("Yahoo response did not contain Close or Adj Close.")
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    series = series.astype(float).dropna()
    series.name = ticker.upper()
    return series


def load_csv_prices(path: str, date_column: str = "date", price_column: str = "price") -> pd.Series:
    frame = pd.read_csv(path)
    if date_column not in frame or price_column not in frame:
        raise ValueError(f"CSV must contain {date_column!r} and {price_column!r} columns.")
    index = pd.to_datetime(frame[date_column])
    series = pd.Series(frame[price_column].to_numpy(float), index=index, name=price_column)
    return series.sort_index().dropna()
