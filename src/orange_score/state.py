from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EngineConfig
from .mathutils import estimate_current_trend, robust_center_scale
from .mobius import rolling_zeta_mobius, zeta_mobius_weights
from .models import MarketState


def validate_prices(prices: pd.Series) -> pd.Series:
    if not isinstance(prices, pd.Series):
        prices = pd.Series(prices)
    prices = prices.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    prices = prices[prices > 0]
    if prices.size < 350:
        raise ValueError("At least 350 valid daily prices are required.")
    if not isinstance(prices.index, pd.DatetimeIndex):
        prices.index = pd.date_range("2000-01-01", periods=prices.size, freq="B")
    return prices.sort_index()


def ewma_volatility(returns, half_life: float = 20.0) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    if half_life <= 0:
        raise ValueError("half_life must be positive.")
    decay = np.exp(np.log(0.5) / half_life)
    var = np.empty(r.size, dtype=float)
    head = r[: min(30, r.size)]
    initial = np.nanvar(head, ddof=1)
    if not np.isfinite(initial) or initial <= 0:
        initial = np.nanmean(head**2) + 1e-10
    var[0] = initial
    for i in range(1, r.size):
        value = r[i] if np.isfinite(r[i]) else 0.0
        var[i] = decay * var[i - 1] + (1 - decay) * value**2
    return np.sqrt(np.maximum(var, 1e-16))


def build_state_transition_envelope(
    normalized: pd.DataFrame,
    future_steps: int,
    probability: float = 0.975,
    recent_window: int = 2500,
) -> pd.DataFrame:
    state = normalized[["zeta_mobius", "log_volatility"]].tail(recent_window)
    values = state.to_numpy(dtype=float)
    horizons = np.arange(future_steps + 1)
    envelope = np.zeros((future_steps + 1, 2), dtype=float)
    probability = float(np.clip(probability, 0.50, 0.999))
    for h in horizons[1:]:
        if values.shape[0] - h < 20:
            envelope[h] = envelope[h - 1]
            continue
        changes = values[h:] - values[:-h]
        envelope[h] = np.nanquantile(np.abs(changes), probability, axis=0, method="median_unbiased")
    envelope = np.maximum.accumulate(envelope, axis=0)
    return pd.DataFrame(envelope, index=horizons, columns=["zeta_mobius", "log_volatility"])


def build_market_state(prices: pd.Series, config: EngineConfig) -> MarketState:
    prices = validate_prices(prices)
    log_price_all = np.log(prices)
    returns = log_price_all.diff().dropna()
    log_price = log_price_all.loc[returns.index]

    zm_weights = zeta_mobius_weights(config.lag_depth, config.exponent_s)
    zm = rolling_zeta_mobius(returns.to_numpy(), zm_weights)
    daily_vol = ewma_volatility(returns.to_numpy(), config.volatility_half_life)

    raw = pd.DataFrame(
        {
            "log_price": log_price.to_numpy(),
            "zeta_mobius": zm,
            "log_volatility": np.log(np.maximum(daily_vol, 1e-12)),
        },
        index=returns.index,
    ).dropna()

    if raw.shape[0] < 250:
        raise ValueError("Too few complete state observations after the Zeta-Mobius transform.")

    normalization = raw.tail(min(raw.shape[0], config.normalization_window))
    scaling_rows = {}
    normalized = raw.copy()
    for column in raw.columns:
        center, scale = robust_center_scale(normalization[column].to_numpy())
        scaling_rows[column] = {"center": center, "scale": scale}
        normalized[column] = (raw[column] - center) / scale
    scaling = pd.DataFrame.from_dict(scaling_rows, orient="index")

    raw_price_trend = estimate_current_trend(
        raw["log_price"].to_numpy(),
        config.trend_windows,
        config.trend_weights,
        config.trading_days_per_year,
    )
    normalized_trends = pd.Series(
        {
            column: estimate_current_trend(
                normalized[column].to_numpy(),
                config.trend_windows,
                config.trend_weights,
                config.trading_days_per_year,
            )
            for column in normalized.columns
        }
    )
    envelope = build_state_transition_envelope(
        normalized,
        config.future_steps,
        config.transition_envelope_quantile,
        config.feature_window,
    )

    return MarketState(
        dates=raw.index,
        raw=raw,
        normalized=normalized,
        scaling=scaling,
        zm_weights=zm_weights,
        current_price=float(prices.iloc[-1]),
        current_raw_state=raw.iloc[-1].copy(),
        current_normalized_state=normalized.iloc[-1].copy(),
        current_price_trend=float(raw_price_trend),
        current_normalized_trends=normalized_trends,
        state_transition_envelope=envelope,
    )
