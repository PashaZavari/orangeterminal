from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from .config import EngineConfig
from .mathutils import safe_mad, softmax_log_weights
from .models import Candidate, MarketState, PathBundle
from .rde import fit_current_model, section52_conditioned_path


def project_current_model(model, market_state: MarketState, config: EngineConfig) -> Candidate | None:
    horizons = np.arange(config.future_steps + 1, dtype=int)
    future_offset = horizons / config.trading_days_per_year
    state_path = np.full((horizons.size, 3), np.nan, dtype=float)
    current_state = market_state.current_normalized_state.to_numpy(float)

    for mode_index, fitted in enumerate(model.modes):
        absolute_future_time = fitted.conditioning_time + future_offset
        state_path[:, mode_index] = section52_conditioned_path(
            future_time=absolute_future_time,
            conditioning_time=fitted.conditioning_time,
            observed_current=float(current_state[mode_index]),
            x0=fitted.x0,
            mu=fitted.mu,
            lambda_=fitted.lambda_,
            b_even=fitted.b_even,
        )
    state_path[0] = current_state

    if not np.all(np.isfinite(state_path)) or np.max(np.abs(state_path)) > config.max_standardized_state:
        return None

    projected_change = np.abs(state_path[:, 1:3] - current_state[1:3])
    envelope = market_state.state_transition_envelope.to_numpy(float)
    floors = np.array(
        [config.transition_envelope_floor_zm, config.transition_envelope_floor_log_vol],
        dtype=float,
    )
    effective_envelope = np.maximum(envelope, floors[None, :])
    ratio = projected_change / effective_envelope
    ratio[0] = 0.0
    maximum_ratio = float(np.nanmax(ratio))
    if (
        not np.isfinite(maximum_ratio)
        or maximum_ratio > config.transition_envelope_hard_multiplier
    ):
        return None

    excess = np.maximum(ratio - config.transition_envelope_soft_multiplier, 0.0)
    horizon_weights = np.sqrt(horizons / max(config.future_steps, 1))
    horizon_weights[0] = 0.0
    if horizon_weights.sum() <= 0:
        horizon_weights[:] = 1.0
    state_transition_penalty = float(
        np.average(np.mean(excess**2, axis=1), weights=horizon_weights)
    )

    scaling = market_state.scaling
    raw_log_price = (
        scaling.loc["log_price", "center"]
        + scaling.loc["log_price", "scale"] * state_path[:, 0]
    )
    raw_zm = (
        scaling.loc["zeta_mobius", "center"]
        + scaling.loc["zeta_mobius", "scale"] * state_path[:, 1]
    )
    raw_log_vol = (
        scaling.loc["log_volatility", "center"]
        + scaling.loc["log_volatility", "scale"] * state_path[:, 2]
    )
    current_log_price = float(market_state.current_raw_state["log_price"])
    log_move = raw_log_price - current_log_price
    if np.max(np.abs(log_move)) > config.max_absolute_log_price_move:
        return None

    price = np.exp(raw_log_price)
    annualized_vol = np.exp(raw_log_vol) * np.sqrt(config.trading_days_per_year)
    if (
        not np.all(np.isfinite(price))
        or np.any(price <= 0)
        or not np.all(np.isfinite(raw_zm))
        or not np.all(np.isfinite(annualized_vol))
        or np.any(annualized_vol <= 0)
    ):
        return None

    price[0] = market_state.current_price
    raw_zm[0] = float(market_state.current_raw_state["zeta_mobius"])
    annualized_vol[0] = float(
        np.exp(market_state.current_raw_state["log_volatility"])
        * np.sqrt(config.trading_days_per_year)
    )
    terminal_log_move = float(log_move[-1])
    if terminal_log_move > config.direction_tolerance:
        terminal_direction = "higher"
    elif terminal_log_move < -config.direction_tolerance:
        terminal_direction = "lower"
    else:
        terminal_direction = "flat"

    return Candidate(
        model=model,
        horizons=horizons,
        state_path=state_path,
        price=price,
        zeta_mobius=raw_zm,
        annualized_volatility=annualized_vol,
        log_price_move=log_move,
        terminal_log_move=terminal_log_move,
        terminal_return=float(np.expm1(terminal_log_move)),
        terminal_direction=terminal_direction,
        state_transition_penalty=state_transition_penalty,
        maximum_transition_ratio=maximum_ratio,
        score=float(
            model.score
            + config.transition_extrapolation_penalty_weight
            * state_transition_penalty
        ),
    )


def fit_all_current_conditioned_candidates(
    market_state: MarketState, config: EngineConfig
) -> list[Candidate]:
    windows = config.window_grid(market_state.normalized.shape[0])
    lambda_grid = config.lambda_grid()
    specifications = list(product(windows, config.ridge_grid, config.recency_decay_grid))

    def fit_one(item):
        specification_id, (window_length, ridge, recency_decay) = item
        model = fit_current_model(
            market_state,
            int(window_length),
            float(ridge),
            float(recency_decay),
            config,
            lambda_grid,
        )
        if model is None or not model.initial_trend_consistent:
            return None
        candidate = project_current_model(model, market_state, config)
        if candidate is None:
            return None
        terminal_consistent = (
            (not config.require_terminal_trend_consistency)
            or (not model.strong_trend)
            or np.sign(candidate.terminal_log_move) == np.sign(model.current_trend)
        )
        if not terminal_consistent:
            return None
        candidate.specification_id = specification_id
        return candidate

    indexed = list(enumerate(specifications, start=1))
    if config.n_jobs and config.n_jobs > 1:
        with ThreadPoolExecutor(max_workers=config.n_jobs) as executor:
            fitted = list(executor.map(fit_one, indexed))
    else:
        fitted = [fit_one(item) for item in indexed]
    candidates = [candidate for candidate in fitted if candidate is not None]
    if len(candidates) < config.minimum_probability_candidates:
        raise RuntimeError(
            f"Only {len(candidates)} stable current-conditioned candidates; "
            f"{config.minimum_probability_candidates} required. Consider lowering "
            "minimum_probability_candidates or relaxing trend consistency."
        )
    return candidates


def assemble_paths(candidates: list[Candidate], config: EngineConfig) -> PathBundle:
    n = len(candidates)
    steps = config.future_steps + 1
    price = np.empty((n, steps))
    zm = np.empty((n, steps))
    volatility = np.empty((n, steps))
    states = np.empty((n, steps, 3))
    for i, candidate in enumerate(candidates):
        price[i] = candidate.price
        zm[i] = candidate.zeta_mobius
        volatility[i] = candidate.annualized_volatility
        states[i] = candidate.state_path
    return PathBundle(
        horizons=np.arange(steps),
        price=price,
        zeta_mobius=zm,
        volatility=volatility,
        normalized_state=states,
    )


def calculate_candidate_weights(candidates: list[Candidate], config: EngineConfig):
    score = np.array([candidate.score for candidate in candidates])
    fit_rmse = np.array([candidate.model.fit_rmse for candidate in candidates])
    trend_mismatch = np.array([candidate.model.trend_mismatch for candidate in candidates])
    window_length = np.array([candidate.model.window_length for candidate in candidates], dtype=float)
    ridge = np.array([candidate.model.ridge for candidate in candidates], dtype=float)
    recency_decay = np.array([candidate.model.recency_decay for candidate in candidates], dtype=float)
    initial_derivative = np.array([candidate.model.current_price_derivative for candidate in candidates])
    terminal_return = np.array([candidate.terminal_return for candidate in candidates])
    terminal_price = np.array([candidate.price[-1] for candidate in candidates])
    transition_penalty = np.array([candidate.state_transition_penalty for candidate in candidates])
    maximum_transition_ratio = np.array([candidate.maximum_transition_ratio for candidate in candidates])

    score_scale = safe_mad(score, fallback=max(float(np.median(score)), 1e-3))
    evidence_loss = np.maximum((score - np.min(score)) / score_scale, 0.0)
    median_window = np.median(window_length)
    median_ridge = np.median(ridge)
    weak_prior_loss = (
        config.weak_window_prior * np.abs(np.log(window_length / median_window))
        + config.weak_ridge_prior * np.abs(np.log(ridge / median_ridge))
    )
    log_weight = -config.score_weight_power * evidence_loss - weak_prior_loss
    weights = softmax_log_weights(log_weight, config.weight_temperature)
    diagnostics = pd.DataFrame(
        {
            "candidate": np.arange(1, len(candidates) + 1),
            "specification_id": [c.specification_id for c in candidates],
            "window_length": window_length.astype(int),
            "ridge": ridge,
            "recency_decay": recency_decay,
            "score": score,
            "fit_rmse": fit_rmse,
            "trend_mismatch": trend_mismatch,
            "state_transition_penalty": transition_penalty,
            "maximum_transition_ratio": maximum_transition_ratio,
            "evidence_loss": evidence_loss,
            "weak_prior_loss": weak_prior_loss,
            "log_weight": log_weight,
            "probability_weight": weights,
            "initial_price_derivative": initial_derivative,
            "terminal_return": terminal_return,
            "terminal_price": terminal_price,
            "terminal_direction": [c.terminal_direction for c in candidates],
        }
    )
    effective_count = float(1.0 / np.sum(weights**2))
    return weights, diagnostics, effective_count
