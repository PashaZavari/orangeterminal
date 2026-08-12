from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EngineConfig
from .mathutils import (
    binary_entropy_normalized,
    clamp,
    weighted_expected_shortfall,
    weighted_mean,
    weighted_quantile,
    weighted_variance,
)
from .models import ClusterResult, MarketState, PathBundle


def _weighted_path_center(path_matrix, weights):
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return w @ np.asarray(path_matrix, dtype=float)


def _weighted_path_scale(path_matrix, weights, floor_value=1e-6):
    X = np.asarray(path_matrix, dtype=float)
    return np.array(
        [
            max(np.sqrt(max(weighted_variance(X[:, j], weights), 0.0)), floor_value)
            for j in range(X.shape[1])
        ]
    )


def select_coherent_state_band(
    paths: PathBundle,
    weights,
    clustering: ClusterResult,
    config: EngineConfig,
):
    if config.state_band_use_dominant_cluster:
        members = np.where(clustering.cluster == 0)[0]
        cluster = 1
    else:
        members = np.arange(weights.size)
        cluster = None
    if members.size == 0:
        members = np.arange(weights.size)
        cluster = None
    member_weights = weights[members]
    member_weights = member_weights / member_weights.sum()

    log_vol_paths = np.log(np.maximum(paths.volatility[members], 1e-12))
    zm_paths = paths.zeta_mobius[members]
    center_lv = _weighted_path_center(log_vol_paths, member_weights)
    center_zm = _weighted_path_center(zm_paths, member_weights)
    scale_lv = _weighted_path_scale(log_vol_paths, member_weights, 1e-4)
    scale_zm = _weighted_path_scale(zm_paths, member_weights, 1e-5)
    z_lv = (log_vol_paths - center_lv) / scale_lv
    z_zm = (zm_paths - center_zm) / scale_zm

    h_weights = np.sqrt(np.linspace(0, 1, log_vol_paths.shape[1]))
    h_weights[0] = 0
    if h_weights.sum() <= 0:
        h_weights[:] = 1
    h_weights = h_weights / h_weights.sum()

    centrality = np.sqrt(
        config.state_band_volatility_weight * np.sum(z_lv**2 * h_weights, axis=1)
        + config.state_band_zeta_weight * np.sum(z_zm**2 * h_weights, axis=1)
    )
    starting_utility = centrality + config.state_band_probability_penalty * (
        -np.log(np.maximum(member_weights, 1e-15))
    )
    selected = [int(np.argmin(starting_utility))]

    def width(sel):
        lv_width = np.ptp(z_lv[sel], axis=0)
        zm_width = np.ptp(z_zm[sel], axis=0)
        return float(
            np.sum(
                h_weights
                * (
                    config.state_band_volatility_weight * lv_width
                    + config.state_band_zeta_weight * zm_width
                )
            )
        )

    current_width = width(selected)
    selected_mass = float(member_weights[selected].sum())
    required_count = min(config.state_band_minimum_candidates, members.size)
    while (
        (selected_mass < config.state_band_mass or len(selected) < required_count)
        and len(selected) < members.size
    ):
        available = [i for i in range(members.size) if i not in selected]
        scores = []
        for candidate in available:
            proposed = selected + [candidate]
            new_width = width(proposed)
            width_increase = max(new_width - current_width, 0.0)
            probability_cost = member_weights[candidate]
            score = width_increase / max(probability_cost, 1e-15) + (
                config.state_band_probability_penalty * centrality[candidate]
            )
            scores.append(score)
        chosen = available[int(np.argmin(scores))]
        selected.append(chosen)
        selected_mass = float(member_weights[selected].sum())
        current_width = width(selected)

    selected_members = members[selected]
    selected_weights = member_weights[selected]
    selected_weights = selected_weights / selected_weights.sum()
    return {
        "members": selected_members,
        "weights": selected_weights,
        "cluster": cluster,
        "target_mass": config.state_band_mass,
        "achieved_mass": selected_mass,
        "candidate_count": len(selected_members),
        "selection_method": "fixed coherent minimum-volume trajectory tube",
    }


def summarize_probability_paths(
    paths: PathBundle,
    weights,
    current_price: float,
    config: EngineConfig,
    state_band,
) -> pd.DataFrame:
    rows = []
    band_members = state_band["members"]
    band_weights = state_band["weights"]
    for idx, horizon in enumerate(paths.horizons):
        scenario_return = paths.price[:, idx] / current_price - 1
        p_positive = float(weights[scenario_return > 0].sum())
        rq = weighted_quantile(
            scenario_return, weights, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        )
        vq = weighted_quantile(paths.volatility[:, idx], weights, [0.10, 0.50, 0.90])
        zq = weighted_quantile(paths.zeta_mobius[:, idx], weights, [0.10, 0.50, 0.90])
        band_vol = paths.volatility[band_members, idx]
        band_zm = paths.zeta_mobius[band_members, idx]
        rows.append(
            {
                "horizon": int(horizon),
                "expected_price": weighted_mean(paths.price[:, idx], weights),
                "expected_return": weighted_mean(scenario_return, weights),
                "probability_positive": p_positive,
                "return_q05": rq[0],
                "return_q10": rq[1],
                "return_q25": rq[2],
                "return_q50": rq[3],
                "return_q75": rq[4],
                "return_q90": rq[5],
                "return_q95": rq[6],
                "expected_shortfall_10": weighted_expected_shortfall(
                    scenario_return, weights, config.downside_probability
                ),
                "expected_volatility": weighted_mean(paths.volatility[:, idx], weights),
                "volatility_q10": vq[0],
                "volatility_q50": vq[1],
                "volatility_q90": vq[2],
                "expected_zeta_mobius": weighted_mean(paths.zeta_mobius[:, idx], weights),
                "zeta_q10": zq[0],
                "zeta_q50": zq[1],
                "zeta_q90": zq[2],
                "dominant_expected_volatility": weighted_mean(band_vol, band_weights),
                "volatility_band_lower": float(np.min(band_vol)),
                "volatility_band_upper": float(np.max(band_vol)),
                "dominant_expected_zeta_mobius": weighted_mean(band_zm, band_weights),
                "zeta_band_lower": float(np.min(band_zm)),
                "zeta_band_upper": float(np.max(band_zm)),
            }
        )
    return pd.DataFrame(rows)


def summarize_zeta_transition(
    paths: PathBundle,
    path_summary: pd.DataFrame,
    weights,
    current_zm: float,
    market_state: MarketState,
    config: EngineConfig,
):
    horizon = min(config.zeta_transition_horizon, config.future_steps)
    row = path_summary.loc[path_summary.horizon == horizon].iloc[0]
    expected_future = float(row.expected_zeta_mobius)
    change = expected_future - current_zm
    scale = float(market_state.scaling.loc["zeta_mobius", "scale"])
    strength = abs(change) / max(scale, 1e-12)
    idx = horizon
    p_positive = float(weights[paths.zeta_mobius[:, idx] > 0].sum())
    p_improving = float(weights[paths.zeta_mobius[:, idx] > current_zm].sum())
    if strength < 0.15:
        label = "Structurally stable"
    elif current_zm <= 0 and change < 0:
        label = "Negative and deteriorating"
    elif current_zm <= 0 and change > 0:
        label = "Negative but improving"
    elif current_zm > 0 and change < 0:
        label = "Positive but weakening"
    else:
        label = "Positive and strengthening"
    expected_path = path_summary.expected_zeta_mobius.to_numpy()
    crossings = np.where(np.sign(expected_path[1:]) != np.sign(current_zm))[0]
    crossing_horizon = int(crossings[0] + 1) if crossings.size else None
    return {
        "horizon": horizon,
        "current": current_zm,
        "expected_future": expected_future,
        "change": change,
        "standardized_strength": strength,
        "probability_positive": p_positive,
        "probability_improving": p_improving,
        "crossing_horizon": crossing_horizon,
        "label": label,
    }


def summarize_disagreement(
    cluster_table: pd.DataFrame,
    path_summary: pd.DataFrame,
    paths: PathBundle,
    weights,
    effective_candidate_count: float,
    config: EngineConfig,
):
    probabilities = cluster_table.probability.to_numpy(float)
    probabilities = probabilities[probabilities > 0]
    entropy = float(-np.sum(probabilities * np.log(probabilities)))
    normalized_entropy = 0.0 if probabilities.size <= 1 else entropy / np.log(probabilities.size)
    terminal_return = paths.price[:, -1] / paths.price[0, 0] - 1
    return_sd = np.sqrt(max(weighted_variance(terminal_return, weights), 0.0))
    dispersion_component = 1 - np.exp(-return_sd / 0.10)
    horizon = min(20, config.future_steps)
    p_positive = float(path_summary.loc[path_summary.horizon == horizon, "probability_positive"].iloc[0])
    direction_component = binary_entropy_normalized(p_positive)
    target_effective = min(30, weights.size)
    effective_count_component = 1 - float(clamp(effective_candidate_count / target_effective))
    score = 100 * float(
        clamp(
            0.40 * normalized_entropy
            + 0.30 * dispersion_component
            + 0.20 * direction_component
            + 0.10 * effective_count_component
        )
    )
    confidence = "High" if score < 30 else "Moderate" if score < 60 else "Low"
    return {
        "score": score,
        "confidence": confidence,
        "cluster_entropy": normalized_entropy,
        "terminal_return_sd": float(return_sd),
        "probability_positive": p_positive,
        "effective_regime_count": float(np.exp(entropy)),
        "effective_candidate_count": float(effective_candidate_count),
    }


def build_risk_controls(path_summary, disagreement, zeta_transition, config: EngineConfig):
    horizon = min(config.position_horizon, config.future_steps)
    row = path_summary.loc[path_summary.horizon == horizon]
    if row.empty:
        row = path_summary.iloc[[-1]]
    row = row.iloc[0]
    confidence_factor = float(clamp(1 - disagreement["score"] / 100))
    directional_conviction = abs(2 * row.probability_positive - 1)
    volatility_multiplier = config.target_annualized_volatility / max(row.expected_volatility, 1e-8)
    gross = min(
        config.maximum_position_multiplier,
        volatility_multiplier * confidence_factor * (0.25 + 0.75 * directional_conviction),
    )
    signed = float(np.sign(row.expected_return) * gross)
    expected_move = float(
        row.expected_volatility * np.sqrt(horizon / config.trading_days_per_year)
    )
    if disagreement["score"] >= 70:
        option_posture = "Defined-risk volatility structures only"
    elif row.probability_positive <= 0.35:
        option_posture = "Put-biased or protective put-spread posture"
    elif row.probability_positive >= 0.65:
        option_posture = "Call-biased or call-spread posture"
    elif row.expected_volatility > path_summary.expected_volatility.iloc[0] * 1.10:
        option_posture = "Direction-neutral long-volatility posture"
    else:
        option_posture = "Neutral or reduced option exposure"
    return {
        "horizon": horizon,
        "target_annualized_volatility": config.target_annualized_volatility,
        "expected_annualized_volatility": float(row.expected_volatility),
        "expected_move": expected_move,
        "directional_conviction": float(directional_conviction),
        "confidence_factor": confidence_factor,
        "gross_position_multiplier": float(gross),
        "signed_position_multiplier": signed,
        "downside_q10": float(row.return_q10),
        "expected_shortfall_10": float(row.expected_shortfall_10),
        "option_posture": option_posture,
        "zeta_signal": zeta_transition["label"],
    }
