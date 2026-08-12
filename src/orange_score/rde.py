from __future__ import annotations

import numpy as np

from .config import EngineConfig
from .models import MarketState, ModeFit, ModelFit


def make_even_degrees(polynomial_degree: int) -> list[int]:
    degree = int(polynomial_degree)
    if degree < 2 or degree % 2:
        raise ValueError("polynomial_degree must be an even integer of at least 2.")
    return list(range(2, degree + 1, 2))


def wiener_jq(time, lambda_: float, q: int) -> np.ndarray:
    """Compute J_q(t; λ)=∫₀ᵗ exp[-λ(t-u)]u^q du by stable recursion."""

    t = np.asarray(time, dtype=float)
    if np.any(~np.isfinite(t)) or np.any(t < 0):
        raise ValueError("time must be finite and non-negative.")
    if not np.isfinite(lambda_) or lambda_ <= 0:
        raise ValueError("lambda must be positive.")
    if q < 0:
        raise ValueError("q must be non-negative.")
    result = -np.expm1(-lambda_ * t) / lambda_
    for order in range(1, int(q) + 1):
        result = t**order / lambda_ - order * result / lambda_
    result[np.abs(result) < 1e-14] = 0.0
    return result


def section52_expected_path(time, x0, mu, lambda_, b_even: dict[int, float]) -> np.ndarray:
    t = np.asarray(time, dtype=float)
    decay = np.exp(-lambda_ * t)
    expected = decay * x0 + (1 - decay) * mu
    for degree, coefficient in b_even.items():
        expected = expected + coefficient * wiener_jq(t, lambda_, degree // 2)
    return expected


def section52_conditioned_path(
    future_time,
    conditioning_time: float,
    observed_current: float,
    x0: float,
    mu: float,
    lambda_: float,
    b_even: dict[int, float],
) -> np.ndarray:
    future_time = np.asarray(future_time, dtype=float)
    unconditional_future = section52_expected_path(
        future_time, x0, mu, lambda_, b_even
    )
    unconditional_current = section52_expected_path(
        np.array([conditioning_time]), x0, mu, lambda_, b_even
    )[0]
    return unconditional_future + np.exp(
        -lambda_ * (future_time - conditioning_time)
    ) * (observed_current - unconditional_current)


def section52_conditioned_derivative(
    conditioning_time: float,
    observed_current: float,
    mu: float,
    lambda_: float,
    b_even: dict[int, float],
) -> float:
    forcing_mean = sum(
        coefficient * conditioning_time ** (degree // 2)
        for degree, coefficient in b_even.items()
    )
    return float(-lambda_ * (observed_current - mu) + forcing_mean)


def weighted_ridge(X, y, weights, ridge: float, penalties) -> tuple[np.ndarray, np.ndarray, float] | None:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    penalties = np.asarray(penalties, dtype=float)
    if (
        X.shape[0] != y.size
        or y.size != weights.size
        or X.shape[1] != penalties.size
        or not np.all(np.isfinite(X))
        or not np.all(np.isfinite(y))
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0)
        or np.any(penalties < 0)
    ):
        return None
    sqrt_w = np.sqrt(weights)
    weighted_X = X * sqrt_w[:, None]
    weighted_y = y * sqrt_w
    column_scale = np.sqrt(np.sum(weighted_X**2, axis=0) / np.sum(weights))
    column_scale[~np.isfinite(column_scale) | (column_scale < 1e-12)] = 1.0
    standardized_X = weighted_X / column_scale
    lhs = standardized_X.T @ standardized_X + ridge * np.diag(penalties)
    rhs = standardized_X.T @ weighted_y
    try:
        beta_scaled = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        beta_scaled, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
    if not np.all(np.isfinite(beta_scaled)):
        return None
    beta = beta_scaled / column_scale
    fitted = X @ beta
    penalty = float(ridge * np.sum(penalties * beta_scaled**2))
    return beta, fitted, penalty


def fit_current_mode(
    state_series,
    window_length: int,
    trading_days_per_year: int,
    even_degrees: list[int],
    lambda_grid,
    ridge: float,
    recency_decay: float,
    mu_penalty_multiplier: float,
    higher_order_penalty: float,
) -> ModeFit | None:
    series = np.asarray(state_series, dtype=float)
    n = series.size
    if window_length >= n:
        return None
    start = n - window_length - 1
    if start < 0:
        return None
    x0 = float(series[start])
    observed = series[start + 1 :]
    if observed.size != window_length or not np.isfinite(x0) or not np.all(np.isfinite(observed)):
        return None

    elapsed = np.arange(1, window_length + 1, dtype=float) / trading_days_per_year
    T = window_length / trading_days_per_year
    relative_age = (T - elapsed) / max(T, 1e-12)
    observation_weights = np.exp(-recency_decay * relative_age)

    best: ModeFit | None = None
    for lambda_ in np.asarray(lambda_grid, dtype=float):
        decay = np.exp(-lambda_ * elapsed)
        deterministic = decay * x0
        design = np.empty((window_length, 1 + len(even_degrees)), dtype=float)
        design[:, 0] = 1 - decay
        for j, degree in enumerate(even_degrees, start=1):
            design[:, j] = wiener_jq(elapsed, lambda_, degree // 2)
        penalties = [mu_penalty_multiplier] + [
            higher_order_penalty ** (degree / 2 - 1) for degree in even_degrees
        ]
        fit = weighted_ridge(
            design,
            observed - deterministic,
            observation_weights,
            ridge,
            penalties,
        )
        if fit is None:
            continue
        beta, fitted_part, penalty = fit
        fitted_path = deterministic + fitted_part
        residual = observed - fitted_path
        weighted_sse = float(np.sum(observation_weights * residual**2))
        rmse = float(np.sqrt(weighted_sse / np.sum(observation_weights)))
        objective = weighted_sse + penalty
        if not np.isfinite(rmse) or not np.isfinite(objective):
            continue
        b_even = {degree: float(beta[i + 1]) for i, degree in enumerate(even_degrees)}
        current_state = float(observed[-1])
        derivative = section52_conditioned_derivative(
            T, current_state, float(beta[0]), float(lambda_), b_even
        )
        candidate = ModeFit(
            x0=x0,
            current_state=current_state,
            mu=float(beta[0]),
            lambda_=float(lambda_),
            b_even=b_even,
            rmse=rmse,
            objective=float(objective),
            fitted_path=fitted_path,
            conditioning_time=float(T),
            conditioned_derivative=float(derivative),
        )
        if best is None or candidate.objective < best.objective:
            best = candidate
    return best


def fit_current_model(
    market_state: MarketState,
    window_length: int,
    ridge: float,
    recency_decay: float,
    config: EngineConfig,
    lambda_grid,
) -> ModelFit | None:
    state = market_state.normalized
    even_degrees = make_even_degrees(config.polynomial_degree)
    modes: list[ModeFit] = []
    for column in state.columns:
        mode = fit_current_mode(
            state[column].to_numpy(),
            window_length,
            config.trading_days_per_year,
            even_degrees,
            lambda_grid,
            ridge,
            recency_decay,
            config.mu_penalty_multiplier,
            config.higher_order_penalty,
        )
        if mode is None:
            return None
        modes.append(mode)

    target = market_state.current_normalized_trends.reindex(state.columns).to_numpy(float)
    fitted = np.array([mode.conditioned_derivative for mode in modes], dtype=float)
    derivative_scale = np.maximum(np.abs(target), np.array([0.20, 0.35, 0.20]))
    derivative_error = np.abs(fitted - target) / derivative_scale
    mode_weights = np.array([3.0, 1.5, 1.5])
    trend_mismatch = float(np.average(derivative_error, weights=mode_weights))
    price_derivative_raw = float(
        fitted[0] * market_state.scaling.loc["log_price", "scale"]
    )
    current_trend = float(market_state.current_price_trend)
    strong_trend = bool(np.isfinite(current_trend) and abs(current_trend) >= config.strong_trend_threshold)
    initial_consistent = bool(
        (not strong_trend)
        or (not config.require_initial_trend_consistency)
        or (
            np.isfinite(price_derivative_raw)
            and np.sign(price_derivative_raw) == np.sign(current_trend)
        )
    )
    fit_rmse = float(np.average([m.rmse for m in modes], weights=mode_weights))
    score = float(fit_rmse + config.trend_mismatch_weight * trend_mismatch)
    return ModelFit(
        window_length=int(window_length),
        ridge=float(ridge),
        recency_decay=float(recency_decay),
        modes=modes,
        fit_rmse=fit_rmse,
        trend_mismatch=trend_mismatch,
        score=score,
        current_price_derivative=price_derivative_raw,
        current_trend=current_trend,
        strong_trend=strong_trend,
        initial_trend_consistent=initial_consistent,
    )
