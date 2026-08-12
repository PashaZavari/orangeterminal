# R Reference Implementation

`reference/rde_regime_probability_engine.R` is preserved as the research reference from which the Python package was ported.

The Python implementation intentionally keeps the same major mathematical blocks:

- Möbius sieve and finite causal transform;
- EWMA volatility state;
- robust state normalization;
- Section 5.2 \(J_q\) recursion;
- current-ending weighted ridge calibration;
- exact endpoint conditioning;
- trend-consistency filtering;
- state-transition envelope;
- model-evidence scenario weights;
- probability-weighted regime clustering;
- coherent dominant-regime state tube;
- disagreement score;
- adaptive historical manifold distance.

Orange Score itself is a new versioned layer in `src/orange_score/score.py` and is specified independently in `docs/ORANGE_SCORE_STANDARD.md`.
