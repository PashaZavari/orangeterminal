<p align="center">
  <img src="assets/orange_circle.png" width="112" alt="Orange Score logo" />
</p>

# The Orange Score

**An open, standardized, versioned 0–100 market-health score.**

Orange Score converts a current-conditioned ensemble of Random Differential Equation (RDE) trajectories into one reproducible market-health number, while preserving the underlying regime probabilities, downside risk, expected volatility, Zeta–Möbius structural signal, forecast disagreement, and distance from the historical market manifold.

> **Status:** research alpha. The score is a proposed open standard, not an investment recommendation or a guarantee of future returns.

## Why another score?

Most “market health” indicators are proprietary composites or collections of conventional technical indicators. Orange Score is intended to be different in two ways:

1. **The mathematical state is explicit.** The engine models log price, a causal Zeta–Möbius memory state, and log volatility.
2. **The standard is versioned and inspectable.** A score of 72 under Orange Score Specification v1 means the same formula was applied regardless of ticker, UI, or vendor.

The project does **not** claim that the phrase “market health score” is new. The contribution is the open specification and the RDE + Zeta–Möbius construction behind it.

## Core state

For adjusted price \(P_t\), daily log return \(r_t\), and EWMA volatility \(\hat\sigma_t\), Orange Score uses the state

\[
X_t =
\begin{bmatrix}
\log P_t\\
Z_s[r](t)\\
\log \hat\sigma_t
\end{bmatrix}.
\]

The causal finite Zeta–Möbius transform is

\[
Z_s[r](t)=\sum_{n=1}^{N}\frac{\mu(n)}{n^s}r_{t-n+1},
\]

with \(N=100\) and \(s=1.5\) by default.

Each state coordinate is fitted with the Section 5.2 Wiener polynomial-forcing expectation

\[
m_i(t)=e^{-\lambda_i t}x_i(0)
+\left(1-e^{-\lambda_i t}\right)\mu_i
+\sum_q b_{2q,i}J_q(t;\lambda_i),
\]

where

\[
J_q(t;\lambda)=\int_0^t e^{-\lambda(t-u)}u^q\,du.
\]

Every forecast is then conditioned to pass through the latest observed state:

\[
m_i^{(T)}(t)=m_i(t)+e^{-\lambda_i(t-T)}\left[x_i(T)-m_i(T)\right].
\]

No Monte Carlo paths are required. The scenario ensemble comes from a deterministic grid of current-ending calibration windows, ridge penalties, recency weights, and fitted RDE parameters.

## What the engine reports

| Output | Practical interpretation |
|---|---|
| Most likely trajectory cluster | Current regime classification |
| Cluster probabilities | Scenario likelihoods |
| Expected return by horizon | Directional forecast |
| Downside quantiles / ES | Risk limits |
| Expected volatility path | Position and option sizing input |
| Zeta–Möbius transition | Early structural signal |
| Trajectory disagreement | Forecast confidence |
| Distance from manifold | Anomaly / regime-change warning |
| **Orange Score** | Standardized 0–100 summary |

## Orange Score Specification v1

The v1 score is deliberately transparent. Four directional/risk components are combined into a raw health score:

- **35% Direction** — expected return relative to expected move plus probability of a positive return.
- **25% Downside resilience** — 10% downside quantile and expected shortfall relative to Gaussian volatility-scaled baselines.
- **20% Volatility health** — current volatility stress plus expected volatility expansion/compression.
- **20% Zeta–Möbius structure** — the ZM state is oriented using its historically estimated relationship with forward returns; weak historical orientation shrinks this component toward neutral.

Forecast disagreement does **not** automatically mean an unhealthy market. Instead, it shrinks an extreme score back toward 50. A current state above the 80th historical manifold-distance percentile receives an anomaly penalty.

See [docs/ORANGE_SCORE_STANDARD.md](docs/ORANGE_SCORE_STANDARD.md) for the exact equations.

### Interpretation

| Orange Score | State |
|---:|---|
| 80–100 | Strong |
| 60–79 | Healthy |
| 40–59 | Mixed |
| 20–39 | Weak |
| 0–19 | Critical |

## Install

```bash
python -m pip install -e .
```

For the dashboard:

```bash
python -m pip install -e ".[app]"
```

For development:

```bash
python -m pip install -e ".[dev,app]"
```

## Python API

```python
from orange_score import EngineConfig, score_prices
from orange_score.data import fetch_yahoo_prices

prices = fetch_yahoo_prices("AAPL", start="2015-01-01")
score, engine = score_prices(prices, EngineConfig())

print(score.score, score.label)
print(score.components)
print(engine.clustering.table[["display_name", "probability"]])
```

Use your own licensed data by passing any positive `pandas.Series` indexed by date:

```python
import pandas as pd
from orange_score import score_prices

prices = pd.read_csv("prices.csv", parse_dates=["date"]).set_index("date")["price"]
score, engine = score_prices(prices)
```

## CLI

```bash
orange-score --ticker AAPL
orange-score --ticker MSFT --json
orange-score --ticker NVDA --output-dir reports
orange-score --csv my_prices.csv --date-column date --price-column adjusted_close
```

For a much smaller calibration grid while exploring:

```bash
orange-score --ticker AAPL --fast
```

## Interactive demo

```bash
streamlit run app/streamlit_app.py
```

The app displays the Orange Score, component diagnostics, dominant regime probabilities, expected-return fan, and 3D RDE state-space trajectories.

## Repository map

```text
src/orange_score/
  mobius.py       # Möbius sieve and causal ZM transform
  rde.py          # Section 5.2 kernels, conditioning, calibration
  state.py        # market state construction
  ensemble.py     # deterministic current-conditioned specifications
  clustering.py   # probability-weighted regime clustering
  summary.py      # forecast, downside, volatility, ZM, confidence
  manifold.py     # historical manifold distance
  score.py        # Orange Score Specification v1
  engine.py       # end-to-end API
  data.py         # pluggable data helpers
  plotting.py     # Plotly visualizations
  cli.py          # command line interface

docs/             # mathematical and score specifications
paper/            # LaTeX paper and compiled PDF
reference/        # R reference implementation
app/              # Streamlit demo
tests/            # mathematical and behavioral tests
```

## Reproducibility and standardization

The score specification has its own version independent of the Python package version. Any change to component definitions, weights, scaling constants, confidence shrinkage, or anomaly penalty must increment the score specification version.

The current version is:

```text
Orange Score Specification 1.0.0
```

## Validation philosophy

A market-health score should be evaluated on more than raw return prediction. The included validation plan calls for:

- strict walk-forward estimation;
- no use of future state information in calibration;
- score monotonicity versus future drawdown and realized volatility;
- calibration of scenario probabilities;
- cross-asset robustness;
- stability across parameter perturbations;
- explicit comparison with simple momentum, volatility, and breadth baselines.

See [docs/VALIDATION.md](docs/VALIDATION.md).

## Data-provider note

The optional Yahoo helper uses `yfinance` for convenience. It is not part of the Orange Score standard. Production users should plug in a data source for which they have appropriate rights and ensure corporate-action handling is consistent.

## Research / investment disclaimer

This repository is research software. It does not provide personalized investment advice, and its outputs are not guarantees, price targets, or risk-neutral probabilities. Scenario probabilities are normalized model-evidence weights over deterministic current-conditioned specifications.

## License

MIT. See [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff) and the methodology paper under [`paper/`](paper/).
