# Mathematical Methodology

The complete derivations and proofs are provided in [`paper/orange_score_methodology.pdf`](../paper/orange_score_methodology.pdf). This file summarizes the implementation contract.

## Causal Zeta–Möbius state

For a signal \(X_t\),

\[
Z_s[X](t)=\sum_{n=1}^{N}\frac{\mu(n)}{n^s}X_{t-n+1}.
\]

The finite transform is causal. Squareful lags vanish because \(\mu(n)=0\), square-free lags alternate by the parity of their number of prime factors, and \(n^{-s}\) controls memory decay.

In the default market state, \(X_t\) is daily log return.

## RDE expectation

For each standardized market-state coordinate, the implementation uses

\[
m(t)=e^{-\lambda t}x_0+(1-e^{-\lambda t})\mu+
\sum_{q=1}^{p/2}b_{2q}J_q(t;\lambda),
\]

with

\[
J_0(t;\lambda)=\frac{1-e^{-\lambda t}}{\lambda},
\qquad
J_q(t;\lambda)=\frac{t^q}{\lambda}-\frac{q}{\lambda}J_{q-1}(t;\lambda).
\]

The default polynomial degree is two.

## Exact current conditioning

A historical current-ending calibration is corrected to the actual observed endpoint by

\[
m^{(T)}(t)=m(t)+e^{-\lambda(t-T)}(x_T-m(T)).
\]

Consequently \(m^{(T)}(T)=x_T\), avoiding the artificial initial jump produced by misaligned forecast states.

## Calibration ensemble

The implementation varies:

- current-ending calibration-window length;
- ridge penalty;
- recency-decay strength;
- fitted \(\lambda\) values.

Recent observations receive the largest regression weights. Each state coordinate is calibrated independently; price receives the largest mode weight when combining fit quality and current-derivative mismatch.

Strong present price trends can require both the initial derivative and terminal displacement to share the current direction.

## Model-evidence probability weights

Accepted deterministic specifications receive softmax-normalized evidence weights based on fit score plus weak complexity priors. They are scenario/model weights, not risk-neutral probabilities.

## Regime clusters

Candidate trajectories are represented by price move, ZM change, and volatility change at multiple horizons. A deterministic probability-weighted k-means procedure forms regime clusters. Cluster probability is the sum of model-evidence weights assigned to the cluster.

## Coherent scenario tubes

The volatility and ZM dashboard ribbons are generated from one fixed set of complete trajectories carrying the target posterior mass inside the dominant regime. This prevents discontinuities caused solely by selecting a different pointwise quantile subset at each horizon.

A genuine vertical jump should only be shown when an explicit discrete regime-transition model includes a state jump.

## Historical market manifold

The current market is compared with a robustly scaled 15-feature historical state including momentum, drawdown, return, volatility, ZM changes, and RDE states. A ridge-regularized covariance whitening transform produces a nearest-neighbor distance. The reported percentile compares the current distance with the historical distribution of local neighbor distances.
