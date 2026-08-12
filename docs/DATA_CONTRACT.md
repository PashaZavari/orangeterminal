# Data Contract

The core algorithm accepts a single positive daily price series.

## Required

- `pandas.Series`
- chronological `DatetimeIndex`
- one positive finite price per trading day after cleaning
- at least 350 observations; substantially more history is recommended

## Price convention

Use one consistent corporate-action convention. The convenience Yahoo adapter prefers adjusted close when available. If comparing scores across vendors, document whether prices are split-adjusted, dividend-adjusted, or raw close.

## Frequency

Specification 1.0.0 is defined for daily observations. Intraday use changes the meaning of the default horizons, annualization constant, lag depth, volatility half-life, and calibration windows and should therefore be treated as a different configuration/profile.

## Missing dates

The engine does not synthesize missing exchange sessions. It treats supplied observations as consecutive market observations.

## No external fundamentals required

Orange Score 1.0.0 is deliberately price-state based. Volume, options, fundamentals, macro data, and news are not inputs to the standardized score.
