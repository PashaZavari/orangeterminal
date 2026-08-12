from __future__ import annotations

import numpy as np


def clamp(x, lower=0.0, upper=1.0):
    return np.minimum(np.maximum(x, lower), upper)


def safe_mad(x, fallback: float = 1.0) -> float:
    values = np.asarray(x, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return fallback
    med = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - med))
    if not np.isfinite(mad) or mad < 1e-12:
        mad = np.std(values, ddof=1)
    if not np.isfinite(mad) or mad < 1e-12:
        mad = fallback
    return float(mad)


def robust_center_scale(x) -> tuple[float, float]:
    values = np.asarray(x, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 10:
        raise ValueError("Too few finite values for robust scaling.")
    center = float(np.median(values))
    scale = safe_mad(values, fallback=np.nan)
    if not np.isfinite(scale) or scale < 1e-10:
        scale = float(np.max(np.abs(values - center)))
    if not np.isfinite(scale) or scale < 1e-10:
        scale = 1.0
    return center, float(scale)


def linear_slope(y, trading_days_per_year: int = 252) -> float:
    values = np.asarray(y, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 3:
        return float("nan")
    x = np.arange(1, values.size + 1, dtype=float)
    A = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(A, values, rcond=None)
    return float(beta[1] * trading_days_per_year)


def estimate_current_trend(series, windows, weights, trading_days_per_year=252) -> float:
    series = np.asarray(series, dtype=float)
    windows = np.asarray(windows, dtype=int)
    weights = np.asarray(weights, dtype=float)
    if windows.size != weights.size or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("trend_windows and trend_weights are inconsistent.")
    slopes = np.array(
        [
            linear_slope(series[-min(int(w), series.size) :], trading_days_per_year)
            for w in windows
        ],
        dtype=float,
    )
    valid = np.isfinite(slopes) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return float("nan")
    return float(np.sum(slopes[valid] * weights[valid]) / np.sum(weights[valid]))


def softmax_log_weights(log_weight, temperature=1.0):
    x = np.asarray(log_weight, dtype=float)
    temperature = max(float(temperature), 1e-8)
    finite = np.isfinite(x)
    if not finite.any():
        return np.ones_like(x) / x.size
    floor_value = np.min(x[finite]) - 50.0
    x = np.where(finite, x, floor_value)
    adjusted = x / temperature
    adjusted -= np.max(adjusted)
    weights = np.exp(adjusted)
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        return np.ones_like(weights) / weights.size
    return weights / total


def weighted_mean(x, weights) -> float:
    x = np.asarray(x, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(x) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return float("nan")
    return float(np.sum(x[valid] * weights[valid]) / np.sum(weights[valid]))


def weighted_variance(x, weights) -> float:
    mean = weighted_mean(x, weights)
    if not np.isfinite(mean):
        return float("nan")
    x = np.asarray(x, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(x) & np.isfinite(weights) & (weights > 0)
    return float(np.sum(weights[valid] * (x[valid] - mean) ** 2) / np.sum(weights[valid]))


def weighted_quantile(x, weights, probabilities):
    x = np.asarray(x, dtype=float)
    weights = np.asarray(weights, dtype=float)
    probabilities = clamp(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    valid = np.isfinite(x) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return np.full(probabilities.shape, np.nan)
    x = x[valid]
    weights = weights[valid]
    order = np.argsort(x)
    x = x[order]
    weights = weights[order]
    cumulative = np.cumsum(weights) / np.sum(weights)
    idx = np.searchsorted(cumulative, probabilities, side="left")
    idx = np.clip(idx, 0, x.size - 1)
    return x[idx]


def weighted_expected_shortfall(x, weights, probability=0.10) -> float:
    threshold = weighted_quantile(x, weights, [probability])[0]
    x = np.asarray(x, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(x) & np.isfinite(weights) & (weights > 0) & (x <= threshold)
    if not valid.any():
        return float(threshold)
    return weighted_mean(x[valid], weights[valid])


def binary_entropy_normalized(probability: float) -> float:
    p = float(clamp(probability, 1e-12, 1 - 1e-12))
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)) / np.log(2.0))
