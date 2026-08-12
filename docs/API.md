# API Guide

## `score_prices`

```python
from orange_score import score_prices

score, engine = score_prices(prices)
```

`prices` is a positive `pandas.Series`, preferably adjusted for splits and distributions according to your data convention.

## `EngineConfig`

```python
from orange_score import EngineConfig

config = EngineConfig(
    future_steps=100,
    lag_depth=100,
    exponent_s=1.5,
    require_terminal_trend_consistency=True,
)
```

Use `EngineConfig().fast()` for a reduced grid in exploratory environments.

## Important engine fields

```python
engine.clustering.table
engine.path_summary
engine.zeta_transition
engine.disagreement
engine.manifold
engine.risk_controls
engine.weight_table
```

## Orange Score result

```python
score.score
score.label
score.components
score.specification_version
score.metadata
score.as_dict()
```
