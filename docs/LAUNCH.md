# GitHub Launch Guide

## Suggested repository name

`orange-score`

## Suggested GitHub description

> Open, versioned 0–100 market-health score built on current-conditioned RDE regime probabilities and the causal Zeta–Möbius transform.

## Suggested topics

`quantitative-finance`, `market-regime`, `risk`, `python`, `mobius`, `riemann-zeta`, `stochastic-processes`, `financial-markets`, `open-source`, `market-health`

## Recommended launch language

> Meet **The Orange Score**: an open specification for turning market regime, direction, downside risk, volatility, structural memory, forecast disagreement, and historical anomaly into one transparent 0–100 reading. The entire methodology is public, versioned, and implemented in Python.

Avoid claiming that no market-health score has ever existed. Existing commercial and open-source projects already use that phrase. The stronger technical story is that the score definition itself is open and reproducible and is built on this specific RDE + Zeta–Möbius framework.

## Before making the repository public

- Replace `YOUR_GITHUB_USERNAME` in `pyproject.toml` and `CITATION.cff`.
- Confirm the preferred copyright holder in `LICENSE`.
- Add the live Orange Terminal URL if desired.
- Enable GitHub Discussions if you want methodology debate separate from bug reports.
- Enable branch protection on `main`.
- Require CI before merge.
- Create a GitHub release tagged `v0.1.0`.
- Pin `docs/ORANGE_SCORE_STANDARD.md` in the release notes.
- Treat changes to the score mapping as specification changes, not silent implementation tweaks.
