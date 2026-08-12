from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(slots=True)
class MarketState:
    dates: pd.DatetimeIndex
    raw: pd.DataFrame
    normalized: pd.DataFrame
    scaling: pd.DataFrame
    zm_weights: np.ndarray
    current_price: float
    current_raw_state: pd.Series
    current_normalized_state: pd.Series
    current_price_trend: float
    current_normalized_trends: pd.Series
    state_transition_envelope: pd.DataFrame


@dataclass(slots=True)
class ModeFit:
    x0: float
    current_state: float
    mu: float
    lambda_: float
    b_even: dict[int, float]
    rmse: float
    objective: float
    fitted_path: np.ndarray
    conditioning_time: float
    conditioned_derivative: float


@dataclass(slots=True)
class ModelFit:
    window_length: int
    ridge: float
    recency_decay: float
    modes: list[ModeFit]
    fit_rmse: float
    trend_mismatch: float
    score: float
    current_price_derivative: float
    current_trend: float
    strong_trend: bool
    initial_trend_consistent: bool


@dataclass(slots=True)
class Candidate:
    model: ModelFit
    horizons: np.ndarray
    state_path: np.ndarray
    price: np.ndarray
    zeta_mobius: np.ndarray
    annualized_volatility: np.ndarray
    log_price_move: np.ndarray
    terminal_log_move: float
    terminal_return: float
    terminal_direction: str
    state_transition_penalty: float
    maximum_transition_ratio: float
    score: float
    specification_id: int = -1


@dataclass(slots=True)
class PathBundle:
    horizons: np.ndarray
    price: np.ndarray
    zeta_mobius: np.ndarray
    volatility: np.ndarray
    normalized_state: np.ndarray


@dataclass(slots=True)
class ClusterResult:
    cluster: np.ndarray
    centers: np.ndarray
    medoids: np.ndarray
    table: pd.DataFrame
    raw_features: np.ndarray
    feature_center: np.ndarray
    feature_scale: np.ndarray


@dataclass(slots=True)
class ManifoldStatus:
    distance: float | None
    percentile: float | None
    status: str
    warning: str
    nearest_date: pd.Timestamp | None
    neighbors: pd.DataFrame
    feature_count: int
    features_used: list[str]
    dropped_features: list[str]


@dataclass(slots=True)
class EngineResult:
    market_state: MarketState
    candidates: list[Candidate]
    paths: PathBundle
    weights: np.ndarray
    weight_table: pd.DataFrame
    effective_candidate_count: float
    clustering: ClusterResult
    state_band: dict[str, Any]
    path_summary: pd.DataFrame
    zeta_transition: dict[str, Any]
    disagreement: dict[str, Any]
    manifold: ManifoldStatus
    risk_controls: dict[str, Any]


@dataclass(slots=True)
class OrangeScoreResult:
    score: float
    label: str
    specification_version: str
    components: dict[str, float]
    raw_health_score: float
    confidence_multiplier: float
    manifold_penalty: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "orange_score": round(float(self.score), 6),
            "label": self.label,
            "specification_version": self.specification_version,
            "components": {
                key: round(float(value), 6) for key, value in self.components.items()
            },
            "raw_health_score": round(float(self.raw_health_score), 6),
            "confidence_multiplier": round(float(self.confidence_multiplier), 6),
            "manifold_penalty": round(float(self.manifold_penalty), 6),
            "metadata": self.metadata,
        }
