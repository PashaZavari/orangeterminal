from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform

from .config import EngineConfig
from .mathutils import safe_mad
from .models import ManifoldStatus, MarketState


def _lag(x, lag: int):
    return pd.Series(x).shift(lag).to_numpy()


def build_manifold_features(market_state: MarketState, config: EngineConfig) -> pd.DataFrame:
    raw = market_state.raw
    normalized = market_state.normalized
    price = np.exp(raw.log_price)
    returns = np.r_[np.nan, np.diff(np.log(price))]
    p = pd.Series(price.to_numpy(), index=raw.index)
    r = pd.Series(returns, index=raw.index)
    features = pd.DataFrame(index=raw.index)
    features["log_price_state"] = normalized.log_price
    features["zeta_mobius_state"] = normalized.zeta_mobius
    features["log_volatility_state"] = normalized.log_volatility
    for h in (5, 20, 60):
        features[f"momentum_{h}"] = np.log(p / p.shift(h))
    features["drawdown_63"] = p / p.rolling(63, min_periods=63).max() - 1
    features["drawdown_252"] = p / p.rolling(252, min_periods=252).max() - 1
    features["mean_return_5"] = r.rolling(5, min_periods=5).mean()
    features["mean_return_20"] = r.rolling(20, min_periods=20).mean()
    features["realized_volatility_20"] = (
        np.sqrt(config.trading_days_per_year) * r.rolling(20, min_periods=20).std(ddof=1)
    )
    features["zeta_change_5"] = raw.zeta_mobius - raw.zeta_mobius.shift(5)
    features["zeta_change_20"] = raw.zeta_mobius - raw.zeta_mobius.shift(20)
    features["log_vol_change_5"] = raw.log_volatility - raw.log_volatility.shift(5)
    features["log_vol_change_20"] = raw.log_volatility - raw.log_volatility.shift(20)
    return features


def calculate_manifold_status(market_state: MarketState, config: EngineConfig) -> ManifoldStatus:
    features = build_manifold_features(market_state, config)
    current = features.iloc[-1]
    historical = features.iloc[: max(0, len(features) - config.manifold_exclusion_days)]
    historical = historical.tail(config.feature_window).tail(config.manifold_reference_size)
    if historical.shape[0] < config.manifold_minimum_observations:
        return ManifoldStatus(None, None, "Unavailable", "Too few historical manifold observations", None, pd.DataFrame(), 0, [], list(features.columns))
    coverage = historical.notna().mean()
    usable = current.notna() & (coverage >= config.manifold_feature_coverage)
    features_used = list(features.columns[usable])
    dropped = [c for c in features.columns if c not in features_used]
    if len(features_used) < config.manifold_minimum_features:
        return ManifoldStatus(None, None, "Unavailable", f"Only {len(features_used)} usable manifold features", None, pd.DataFrame(), len(features_used), features_used, dropped)
    reference = historical[features_used].dropna()
    if reference.shape[0] < config.manifold_minimum_observations:
        return ManifoldStatus(None, None, "Unavailable", f"Only {reference.shape[0]} complete historical rows", None, pd.DataFrame(), len(features_used), features_used, dropped)
    current_raw = current[features_used].to_numpy(float)
    center = reference.median().to_numpy(float)
    scale = np.array([safe_mad(reference[c].to_numpy(), 1.0) for c in features_used])
    scale[~np.isfinite(scale) | (scale <= 1e-12)] = 1.0
    X = (reference.to_numpy(float) - center) / scale
    x = (current_raw - center) / scale
    cov = np.cov(X, rowvar=False)
    cov[~np.isfinite(cov)] = 0.0
    diagonal_scale = float(np.mean(np.diag(cov)))
    if not np.isfinite(diagonal_scale) or diagonal_scale <= 0:
        diagonal_scale = 1.0
    cov = cov + config.manifold_covariance_ridge * diagonal_scale * np.eye(cov.shape[0])
    values, vectors = np.linalg.eigh(cov)
    values = np.maximum(values, 1e-8)
    whitening = vectors @ np.diag(1 / np.sqrt(values))
    Xw = X @ whitening
    xw = x @ whitening
    d_current = cdist(Xw, xw[None, :]).ravel()
    k = min(config.manifold_neighbors, Xw.shape[0] - 1)
    if k < 1:
        return ManifoldStatus(None, None, "Unavailable", "Too few observations for nearest-neighbor distance", None, pd.DataFrame(), len(features_used), features_used, dropped)
    current_distance = float(np.mean(np.partition(d_current, k - 1)[:k]))
    pairwise = squareform(pdist(Xw))
    np.fill_diagonal(pairwise, np.inf)
    historical_knn = np.mean(np.partition(pairwise, k - 1, axis=1)[:, :k], axis=1)
    percentile = float(np.mean(historical_knn <= current_distance))
    nearest_idx = np.argsort(d_current)[:5]
    neighbors = pd.DataFrame(
        {"date": reference.index[nearest_idx], "distance": d_current[nearest_idx]}
    )
    if percentile >= 0.95:
        status, warning = "Outside historical manifold", "Regime-change or anomaly warning"
    elif percentile >= 0.80:
        status, warning = "Elevated manifold distance", "Monitor for structural transition"
    else:
        status, warning = "On historical manifold", "No manifold anomaly detected"
    return ManifoldStatus(
        current_distance,
        percentile,
        status,
        warning,
        pd.Timestamp(neighbors.date.iloc[0]),
        neighbors,
        len(features_used),
        features_used,
        dropped,
    )
