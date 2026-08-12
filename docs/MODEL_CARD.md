# Model Card

## Model name

Orange Score / Current-Conditioned RDE Regime Probability Engine

## Version

Software: 0.1.0  
Score specification: 1.0.0

## Intended use

Research, market-state comparison, regime visualization, risk diagnostics, and experimentation with a standardized 0–100 market-health mapping.

## Not intended for

- autonomous trade execution without independent controls;
- personalized investment advice;
- guaranteed price prediction;
- interpreting model-evidence weights as risk-neutral probabilities;
- using a single score without reviewing component diagnostics.

## Inputs

Daily positive price history. The default convenience adapter uses adjusted Yahoo Finance data through `yfinance`.

## Outputs

- Orange Score 0–100;
- regime cluster probabilities;
- horizon returns and downside tails;
- volatility path;
- Zeta–Möbius structural path;
- forecast disagreement;
- manifold anomaly distance;
- risk-control research outputs.

## Main limitations

1. The scenario ensemble reflects a deterministic calibration grid, not all sources of market uncertainty.
2. Score weights are specification choices and require empirical validation.
3. The Zeta–Möbius orientation is estimated from the same asset’s history and may be unstable.
4. Strong trend-consistency constraints intentionally suppress reversal scenarios unless disabled.
5. Current conditioning guarantees path continuity at the latest observation; it does not guarantee forecast calibration.
6. A historical manifold can fail in genuinely new market structures because its reference support is necessarily backward-looking.

## Monitoring

For production use, track candidate count, effective candidate count, regime entropy, manifold percentile, score turnover, and data-provider changes.
