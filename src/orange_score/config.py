from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence


@dataclass(slots=True)
class EngineConfig:
    """Configuration for the current-conditioned Orange Score engine.

    The defaults mirror the reference R implementation. For unit tests or
    quick experiments, reduce ``window_grid_size`` and ``lambda_grid_size``.
    """

    # Arithmetic transform
    lag_depth: int = 100
    exponent_s: float = 1.5

    # State construction
    volatility_half_life: float = 20.0
    normalization_window: int = 1000

    # Forecast ensemble
    future_steps: int = 100
    n_display_trajectories: int = 100
    minimum_probability_candidates: int = 15
    trading_days_per_year: int = 252

    # Current-ending calibration windows
    minimum_window: int = 126
    maximum_window: int = 756
    window_grid_size: int = 16

    # Deterministic calibration-grid uncertainty
    ridge_grid: Sequence[float] = (0.03, 0.12, 0.50, 1.50)
    recency_decay_grid: Sequence[float] = (3.0, 6.0)

    # Section 5.2 model
    polynomial_degree: int = 2
    lambda_grid_min: float = 0.15
    lambda_grid_max: float = 35.0
    lambda_grid_size: int = 60
    mu_penalty_multiplier: float = 0.05
    higher_order_penalty: float = 5.0

    # Current-trend conditioning
    trend_windows: Sequence[int] = (20, 60, 120)
    trend_weights: Sequence[float] = (0.50, 0.30, 0.20)
    strong_trend_threshold: float = 0.05
    trend_mismatch_weight: float = 0.35
    direction_tolerance: float = 0.0025
    require_initial_trend_consistency: bool = False
    require_terminal_trend_consistency: bool = False

    # Stability
    max_standardized_state: float = 9.0
    max_absolute_log_price_move: float = 1.00

    # Probability weighting
    score_weight_power: float = 1.00
    weight_temperature: float = 1.10
    weak_window_prior: float = 0.05
    weak_ridge_prior: float = 0.03

    # Regime clustering / summaries
    n_clusters: int = 5
    forecast_horizons: Sequence[int] = (5, 10, 20, 60, 100)
    cluster_horizons: Sequence[int] = (5, 10, 20, 60, 100)
    downside_probability: float = 0.10
    zeta_transition_horizon: int = 20

    # Coherent state bands
    state_band_mass: float = 0.68
    state_band_use_dominant_cluster: bool = True
    state_band_minimum_candidates: int = 5
    state_band_volatility_weight: float = 1.0
    state_band_zeta_weight: float = 1.0
    state_band_probability_penalty: float = 0.15

    # Historical transition envelope
    transition_envelope_quantile: float = 0.975
    transition_envelope_soft_multiplier: float = 1.00
    transition_envelope_hard_multiplier: float = 2.50
    transition_extrapolation_penalty_weight: float = 0.45
    transition_envelope_floor_zm: float = 0.20
    transition_envelope_floor_log_vol: float = 0.15

    # Historical manifold
    feature_window: int = 2500
    manifold_exclusion_days: int = 20
    manifold_reference_size: int = 600
    manifold_neighbors: int = 10
    manifold_covariance_ridge: float = 0.10
    manifold_minimum_features: int = 10
    manifold_minimum_observations: int = 50
    manifold_feature_coverage: float = 0.95

    # Practical risk translation
    position_horizon: int = 20
    target_annualized_volatility: float = 0.15
    maximum_position_multiplier: float = 1.50

    # Runtime
    n_jobs: int = 1

    def lambda_grid(self):
        import numpy as np

        return np.exp(
            np.linspace(
                np.log(self.lambda_grid_min),
                np.log(self.lambda_grid_max),
                self.lambda_grid_size,
            )
        )

    def window_grid(self, n_state: int):
        import numpy as np

        minimum_window = max(self.minimum_window, self.lag_depth + 20)
        maximum_window = min(self.maximum_window, n_state - 2)
        if maximum_window <= minimum_window:
            raise ValueError(
                "Insufficient complete state observations for the configured "
                "current-conditioned windows."
            )
        return np.unique(
            np.rint(
                np.linspace(minimum_window, maximum_window, self.window_grid_size)
            ).astype(int)
        )

    def fast(self) -> "EngineConfig":
        """Return a reduced grid useful for notebooks and smoke tests."""

        return replace(
            self,
            minimum_probability_candidates=2,
            window_grid_size=4,
            ridge_grid=(0.05, 0.30),
            recency_decay_grid=(3.0,),
            lambda_grid_size=16,
            n_clusters=3,
            n_display_trajectories=20,
        )


@dataclass(slots=True)
class OrangeScoreConfig:
    """Versioned component weights for Orange Score Specification v1."""

    specification_version: str = "1.0.0"
    direction_weight: float = 0.35
    downside_weight: float = 0.25
    volatility_weight: float = 0.20
    structure_weight: float = 0.20
    confidence_floor: float = 0.35
    manifold_penalty_max: float = 15.0
    zm_orientation_horizon: int = 20
    zm_orientation_reference: int = 1500
    zm_orientation_full_strength_correlation: float = 0.30
    score_horizons: Sequence[int] = (5, 20, 60, 100)
    score_horizon_weights: Sequence[float] = (0.15, 0.35, 0.30, 0.20)
