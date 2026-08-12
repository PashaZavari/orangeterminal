# Validation Protocol

Orange Score is intentionally versioned before claiming predictive validity. A public score becomes useful only if it survives transparent out-of-sample tests.

## Required walk-forward test

For each asset and evaluation date:

1. Truncate all input data at the evaluation date.
2. Rebuild scaling, Zeta–Möbius state, RDE calibration grid, probabilities, manifold, and score using only the truncated history.
3. Record the Orange Score and every component.
4. Observe future realized returns, drawdowns, and volatility only after the score is frozen.

Never precompute full-sample normalization or ZM orientation and reuse it in earlier dates.

## Primary validation questions

- Does a higher score correspond to higher subsequent risk-adjusted return?
- Does a lower score correspond to larger subsequent drawdown probability?
- Are scenario probabilities calibrated?
- Does the score add information beyond momentum and realized volatility?
- Is the relationship monotonic across score deciles?
- Does performance persist across equities, ETFs, indices, and different market eras?

## Baselines

At minimum compare against:

- 20/60/120-day momentum;
- price versus 200-day moving average;
- 20-day realized volatility percentile;
- simple trend + volatility composite;
- equal-weighted logistic model of the same conventional features.

## Metrics

Recommended metrics include:

- Spearman correlation between score and future returns;
- AUROC for positive forward return and severe drawdown events;
- Brier score / reliability diagram for scenario probabilities;
- future maximum drawdown by score quintile or decile;
- realized volatility by volatility-health component bucket;
- score turnover and day-to-day stability;
- bootstrap confidence intervals across assets and dates.

## Specification discipline

If backtesting leads to a change in the published score mapping, create a new score specification. Do not silently alter Specification 1.0.0 after seeing test outcomes.
