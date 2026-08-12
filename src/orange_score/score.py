from __future__ import annotations

import numpy as np

from .config import OrangeScoreConfig
from .mathutils import clamp
from .models import EngineResult, OrangeScoreResult

_GAUSSIAN_Q10 = -1.2815515655446004
_GAUSSIAN_ES10 = -1.7549833193248683


def _nearest_horizon_row(path_summary, target: int):
    h = path_summary.horizon.to_numpy(int)
    return path_summary.iloc[int(np.argmin(np.abs(h - int(target))))]


def _normalize_weights(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0 or values.sum() <= 0:
        return np.ones(values.size) / max(values.size, 1)
    return values / values.sum()


def direction_component(engine: EngineResult, config: OrangeScoreConfig) -> float:
    signals = []
    weights = []
    for horizon, weight in zip(config.score_horizons, config.score_horizon_weights):
        if horizon > engine.path_summary.horizon.max():
            continue
        row = _nearest_horizon_row(engine.path_summary, horizon)
        expected_move = max(
            float(row.expected_volatility)
            * np.sqrt(max(float(row.horizon), 1.0) / 252.0),
            1e-6,
        )
        return_signal = np.tanh(float(row.expected_return) / expected_move)
        probability_signal = 2.0 * float(row.probability_positive) - 1.0
        signals.append(0.55 * return_signal + 0.45 * probability_signal)
        weights.append(weight)
    if not signals:
        return 50.0
    signal = float(np.average(signals, weights=_normalize_weights(weights)))
    return float(clamp(50.0 + 50.0 * signal, 0.0, 100.0))


def downside_component(engine: EngineResult, config: OrangeScoreConfig) -> float:
    signals = []
    weights = []
    for horizon, weight in zip(config.score_horizons, config.score_horizon_weights):
        if horizon < 5 or horizon > engine.path_summary.horizon.max():
            continue
        row = _nearest_horizon_row(engine.path_summary, horizon)
        expected_move = max(
            float(row.expected_volatility)
            * np.sqrt(max(float(row.horizon), 1.0) / 252.0),
            1e-6,
        )
        q_baseline = _GAUSSIAN_Q10 * expected_move
        es_baseline = _GAUSSIAN_ES10 * expected_move
        q_relative = (float(row.return_q10) - q_baseline) / expected_move
        es_relative = (float(row.expected_shortfall_10) - es_baseline) / expected_move
        signals.append(0.5 * np.tanh(q_relative) + 0.5 * np.tanh(es_relative))
        weights.append(weight)
    if not signals:
        return 50.0
    signal = float(np.average(signals, weights=_normalize_weights(weights)))
    return float(clamp(50.0 + 50.0 * signal, 0.0, 100.0))


def volatility_component(engine: EngineResult, config: OrangeScoreConfig) -> float:
    current_z = float(engine.market_state.current_normalized_state["log_volatility"])
    # Low volatility is not automatically treated as "better"; only excess
    # historical volatility receives a direct stress penalty.
    current_stress = max(current_z, 0.0)
    future_logs = []
    future_weights = []
    current_vol = max(float(engine.paths.volatility[0, 0]), 1e-8)
    for horizon, weight in zip(config.score_horizons, config.score_horizon_weights):
        if horizon > engine.path_summary.horizon.max():
            continue
        row = _nearest_horizon_row(engine.path_summary, horizon)
        future_logs.append(np.log(max(float(row.expected_volatility), 1e-8) / current_vol))
        future_weights.append(weight)
    projected_change = (
        float(np.average(future_logs, weights=_normalize_weights(future_weights)))
        if future_logs
        else 0.0
    )
    signal = -0.65 * np.tanh(current_stress / 2.0) - 0.35 * np.tanh(
        projected_change / 0.25
    )
    return float(clamp(50.0 + 50.0 * signal, 0.0, 100.0))


def estimate_zm_orientation(engine: EngineResult, config: OrangeScoreConfig):
    raw = engine.market_state.raw
    horizon = min(config.zm_orientation_horizon, max(1, len(raw) // 5))
    z = raw.zeta_mobius.to_numpy(float)
    lp = raw.log_price.to_numpy(float)
    if len(z) <= horizon + 50:
        return 1.0, 0.0, 0.0
    future_return = lp[horizon:] - lp[:-horizon]
    z0 = z[:-horizon]
    valid = np.isfinite(z0) & np.isfinite(future_return)
    z0 = z0[valid]
    future_return = future_return[valid]
    if z0.size > config.zm_orientation_reference:
        z0 = z0[-config.zm_orientation_reference :]
        future_return = future_return[-config.zm_orientation_reference :]
    if z0.size < 50 or np.std(z0) < 1e-12 or np.std(future_return) < 1e-12:
        return 1.0, 0.0, 0.0
    # Mild winsorization makes the orientation less dependent on single shocks.
    zl, zu = np.quantile(z0, [0.01, 0.99])
    rl, ru = np.quantile(future_return, [0.01, 0.99])
    z0 = np.clip(z0, zl, zu)
    future_return = np.clip(future_return, rl, ru)
    corr = float(np.corrcoef(z0, future_return)[0, 1])
    if not np.isfinite(corr):
        corr = 0.0
    orientation = 1.0 if corr >= 0 else -1.0
    strength = float(
        clamp(abs(corr) / max(config.zm_orientation_full_strength_correlation, 1e-8))
    )
    return orientation, strength, corr


def structure_component(engine: EngineResult, config: OrangeScoreConfig):
    orientation, orientation_strength, corr = estimate_zm_orientation(engine, config)
    scale = max(float(engine.market_state.scaling.loc["zeta_mobius", "scale"]), 1e-12)
    horizon = min(config.zm_orientation_horizon, int(engine.path_summary.horizon.max()))
    row = _nearest_horizon_row(engine.path_summary, horizon)
    current = float(engine.market_state.current_raw_state["zeta_mobius"])
    future = float(row.expected_zeta_mobius)
    oriented_future = orientation * future / scale
    oriented_change = orientation * (future - current) / scale
    idx = int(row.horizon)
    probability_oriented_positive = float(
        engine.weights[(orientation * engine.paths.zeta_mobius[:, idx]) > 0].sum()
    )
    probability_signal = 2.0 * probability_oriented_positive - 1.0
    raw_signal = (
        0.40 * np.tanh(oriented_future)
        + 0.30 * np.tanh(oriented_change)
        + 0.30 * probability_signal
    )
    signal = orientation_strength * raw_signal
    score = float(clamp(50.0 + 50.0 * signal, 0.0, 100.0))
    return score, {
        "zm_forward_correlation": corr,
        "zm_orientation": orientation,
        "zm_orientation_strength": orientation_strength,
        "probability_oriented_positive": probability_oriented_positive,
    }


def label_for_score(score: float) -> str:
    if score < 20:
        return "Critical"
    if score < 40:
        return "Weak"
    if score < 60:
        return "Mixed"
    if score < 80:
        return "Healthy"
    return "Strong"


def calculate_orange_score(
    engine: EngineResult, config: OrangeScoreConfig | None = None
) -> OrangeScoreResult:
    """Calculate Orange Score Specification v1.

    The four health components produce a raw 0–100 score centered at 50.
    Forecast disagreement then shrinks the score toward 50 rather than being
    interpreted as intrinsically bullish or bearish. An extreme historical
    manifold distance applies a separate anomaly penalty.
    """

    config = config or OrangeScoreConfig()
    direction = direction_component(engine, config)
    downside = downside_component(engine, config)
    volatility = volatility_component(engine, config)
    structure, structure_meta = structure_component(engine, config)

    component_weights = np.array(
        [
            config.direction_weight,
            config.downside_weight,
            config.volatility_weight,
            config.structure_weight,
        ],
        dtype=float,
    )
    component_weights /= component_weights.sum()
    raw_health = float(
        np.dot(component_weights, [direction, downside, volatility, structure])
    )

    confidence = float(clamp(1.0 - engine.disagreement["score"] / 100.0))
    confidence_multiplier = config.confidence_floor + (
        1.0 - config.confidence_floor
    ) * confidence
    confidence_adjusted = 50.0 + (raw_health - 50.0) * confidence_multiplier

    percentile = engine.manifold.percentile
    if percentile is None or not np.isfinite(percentile):
        manifold_penalty = 0.0
    else:
        # No penalty through the 80th historical distance percentile. From
        # 80th to 100th, increase linearly to the configured maximum.
        manifold_penalty = config.manifold_penalty_max * float(
            clamp((percentile - 0.80) / 0.20)
        )
    score = float(clamp(confidence_adjusted - manifold_penalty, 0.0, 100.0))

    components = {
        "direction": direction,
        "downside_resilience": downside,
        "volatility_health": volatility,
        "zeta_mobius_structure": structure,
        "forecast_confidence": 100.0 * confidence,
        "manifold_normality": (
            50.0
            if percentile is None or not np.isfinite(percentile)
            else 100.0 * (1.0 - float(percentile))
        ),
    }
    metadata = {
        **structure_meta,
        "dominant_regime": str(engine.clustering.table.iloc[0].display_name),
        "dominant_regime_probability": float(engine.clustering.table.iloc[0].probability),
        "manifold_percentile": None if percentile is None else float(percentile),
        "disagreement_score": float(engine.disagreement["score"]),
        "current_price_trend_annualized_log_slope": float(
            engine.market_state.current_price_trend
        ),
    }
    return OrangeScoreResult(
        score=score,
        label=label_for_score(score),
        specification_version=config.specification_version,
        components=components,
        raw_health_score=raw_health,
        confidence_multiplier=confidence_multiplier,
        manifold_penalty=manifold_penalty,
        metadata=metadata,
    )
