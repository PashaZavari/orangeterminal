from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .models import EngineResult, OrangeScoreResult


def compact_engine_summary(engine: EngineResult) -> dict:
    dominant = engine.clustering.table.iloc[0]
    return {
        "current_price": engine.market_state.current_price,
        "current_trend": engine.market_state.current_price_trend,
        "dominant_regime": dominant.display_name,
        "dominant_regime_probability": float(dominant.probability),
        "forecast_confidence": engine.disagreement["confidence"],
        "disagreement_score": engine.disagreement["score"],
        "zeta_transition": engine.zeta_transition,
        "manifold": {
            "distance": engine.manifold.distance,
            "percentile": engine.manifold.percentile,
            "status": engine.manifold.status,
            "warning": engine.manifold.warning,
            "nearest_date": (
                None
                if engine.manifold.nearest_date is None
                else str(engine.manifold.nearest_date.date())
            ),
            "feature_count": engine.manifold.feature_count,
        },
        "risk_controls": engine.risk_controls,
    }


def write_report_bundle(
    output_dir: str | Path,
    ticker: str,
    score: OrangeScoreResult,
    engine: EngineResult,
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prefix = output / ticker.upper().replace("^", "")
    payload = {
        "orange_score": score.as_dict(),
        "engine": compact_engine_summary(engine),
    }
    json_path = Path(str(prefix) + "_orange_score.json")
    json_path.write_text(json.dumps(payload, indent=2, default=str))
    engine.path_summary.to_csv(Path(str(prefix) + "_forecast.csv"), index=False)
    engine.clustering.table.to_csv(Path(str(prefix) + "_regimes.csv"), index=False)
    engine.weight_table.to_csv(Path(str(prefix) + "_candidate_weights.csv"), index=False)
    return json_path
