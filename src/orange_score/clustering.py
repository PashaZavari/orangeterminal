from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EngineConfig
from .mathutils import weighted_mean, weighted_quantile, weighted_variance
from .models import ClusterResult, PathBundle


def make_cluster_features(
    paths: PathBundle,
    current_price: float,
    current_zm: float,
    current_volatility: float,
    config: EngineConfig,
) -> np.ndarray:
    horizons = sorted(
        set(min(int(h), config.future_steps) for h in config.cluster_horizons if h > 0)
    )
    blocks = []
    for h in horizons:
        idx = h
        blocks.append(
            np.column_stack(
                [
                    np.log(paths.price[:, idx] / current_price),
                    paths.zeta_mobius[:, idx] - current_zm,
                    np.log(paths.volatility[:, idx] / current_volatility),
                ]
            )
        )
    return np.column_stack(blocks)


def weighted_standardize(X, weights):
    X = np.asarray(X, dtype=float)
    weights = np.asarray(weights, dtype=float)
    center = np.array([weighted_mean(X[:, j], weights) for j in range(X.shape[1])])
    scale = np.array(
        [np.sqrt(max(weighted_variance(X[:, j], weights), 1e-12)) for j in range(X.shape[1])]
    )
    return (X - center) / scale, center, scale


def weighted_kmeans_deterministic(X, weights, k: int, max_iterations: int = 100):
    X = np.asarray(X, dtype=float)
    weights = np.asarray(weights, dtype=float)
    n = X.shape[0]
    if k < 1 or k > n:
        raise ValueError("Invalid number of clusters.")
    centers = np.empty((k, X.shape[1]))
    first = int(np.argmax(weights))
    selected = [first]
    centers[0] = X[first]
    for cluster in range(1, k):
        distances = np.array(
            [
                min(np.sum((centers[:cluster] - X[i]) ** 2, axis=1))
                for i in range(n)
            ]
        )
        distances[selected] = -np.inf
        utility = distances * (0.25 + np.sqrt(weights / np.max(weights)))
        idx = int(np.argmax(utility))
        selected.append(idx)
        centers[cluster] = X[idx]

    assignment = np.full(n, -1, dtype=int)
    for _ in range(max_iterations):
        distance_matrix = np.column_stack(
            [np.sum((X - centers[c]) ** 2, axis=1) for c in range(k)]
        )
        new_assignment = np.argmin(distance_matrix, axis=1)
        if np.array_equal(new_assignment, assignment):
            break
        assignment = new_assignment
        for c in range(k):
            members = np.where(assignment == c)[0]
            if members.size == 0:
                nearest_distance = np.min(distance_matrix, axis=1)
                replacement = int(np.argmax(nearest_distance * weights))
                assignment[replacement] = c
                members = np.array([replacement])
            w = weights[members]
            centers[c] = np.sum(X[members] * w[:, None], axis=0) / np.sum(w)

    medoids = np.empty(k, dtype=int)
    for c in range(k):
        members = np.where(assignment == c)[0]
        distance = np.sum((X[members] - centers[c]) ** 2, axis=1)
        medoids[c] = members[int(np.argmin(distance))]
    return assignment, centers, medoids


def classify_cluster_name(terminal_return, volatility_change, zeta_change) -> str:
    if terminal_return <= -0.15:
        direction = "Severe downside"
    elif terminal_return <= -0.05:
        direction = "Bearish continuation"
    elif terminal_return < -0.01:
        direction = "Mild downside"
    elif terminal_return <= 0.01:
        direction = "Range-bound"
    elif terminal_return < 0.05:
        direction = "Mild recovery"
    elif terminal_return < 0.15:
        direction = "Bullish recovery"
    else:
        direction = "Strong upside"
    if volatility_change >= 0.15:
        volatility = "volatility expansion"
    elif volatility_change <= -0.15:
        volatility = "volatility compression"
    else:
        volatility = "stable volatility"
    zeta = "ZM improving" if zeta_change > 0 else "ZM weakening" if zeta_change < 0 else "ZM stable"
    return f"{direction} · {volatility} · {zeta}"


def cluster_trajectories(paths, weights, current_values, config: EngineConfig) -> ClusterResult:
    raw = make_cluster_features(
        paths,
        current_values["price"],
        current_values["zeta_mobius"],
        current_values["volatility"],
        config,
    )
    standardized, center, scale = weighted_standardize(raw, weights)
    maximum_clusters = max(2, raw.shape[0] // 4)
    k = min(config.n_clusters, maximum_clusters, raw.shape[0])
    assignment, centers, medoids = weighted_kmeans_deterministic(
        standardized, weights, k
    )

    rows = []
    terminal_idx = config.future_steps
    for c in range(k):
        members = np.where(assignment == c)[0]
        member_weights = weights[members]
        member_weights = member_weights / member_weights.sum()
        terminal_return = paths.price[members, terminal_idx] / current_values["price"] - 1
        vol_change = paths.volatility[members, terminal_idx] / current_values["volatility"] - 1
        zm_change = paths.zeta_mobius[members, terminal_idx] - current_values["zeta_mobius"]
        er = weighted_mean(terminal_return, member_weights)
        evc = weighted_mean(vol_change, member_weights)
        ezc = weighted_mean(zm_change, member_weights)
        rows.append(
            {
                "old_cluster": c,
                "probability": float(weights[members].sum()),
                "member_count": int(members.size),
                "expected_terminal_return": er,
                "probability_positive": float(member_weights[terminal_return > 0].sum()),
                "downside_q10": float(weighted_quantile(terminal_return, member_weights, [0.10])[0]),
                "expected_terminal_volatility": weighted_mean(paths.volatility[members, terminal_idx], member_weights),
                "expected_volatility_change": evc,
                "expected_zeta_change": ezc,
                "medoid_candidate": int(medoids[c]),
                "regime": classify_cluster_name(er, evc, ezc),
            }
        )
    table = pd.DataFrame(rows).sort_values("probability", ascending=False).reset_index(drop=True)
    old_to_new = {int(row.old_cluster): i for i, row in enumerate(table.itertuples(), start=0)}
    remapped = np.array([old_to_new[int(c)] for c in assignment], dtype=int)
    table["cluster"] = np.arange(1, table.shape[0] + 1)
    table["display_name"] = [f"Regime {c} — {r}" for c, r in zip(table.cluster, table.regime)]
    order = table["old_cluster"].to_numpy(int)
    reordered_centers = centers[order]
    reordered_medoids = table["medoid_candidate"].to_numpy(int)
    table = table.drop(columns=["old_cluster"])
    return ClusterResult(
        cluster=remapped,
        centers=reordered_centers,
        medoids=reordered_medoids,
        table=table,
        raw_features=raw,
        feature_center=center,
        feature_scale=scale,
    )
