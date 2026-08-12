from __future__ import annotations

import numpy as np
import pandas as pd


def mobius_sieve(n_max: int) -> np.ndarray:
    """Return μ(1), …, μ(n_max) using a prime sieve."""

    n_max = int(n_max)
    if n_max < 1:
        raise ValueError("n_max must be positive.")
    mu = np.ones(n_max + 1, dtype=int)
    is_prime = np.ones(n_max + 1, dtype=bool)
    is_prime[:2] = False
    for p in range(2, n_max + 1):
        if is_prime[p]:
            mu[p : n_max + 1 : p] *= -1
            if p * p <= n_max:
                is_prime[p * p : n_max + 1 : p] = False
                mu[p * p : n_max + 1 : p * p] = 0
    mu[1] = 1
    return mu[1:]


def zeta_mobius_weights(lag_depth: int = 100, exponent_s: float = 1.5) -> np.ndarray:
    if lag_depth < 1 or not np.isfinite(exponent_s) or exponent_s <= 0:
        raise ValueError("Invalid lag_depth or exponent_s.")
    lag = np.arange(1, lag_depth + 1, dtype=float)
    return mobius_sieve(lag_depth).astype(float) / np.power(lag, exponent_s)


def rolling_zeta_mobius(signal, weights) -> np.ndarray:
    """Causal transform with weight 1 applied to the newest observation.

    This implements the finite transform on an aligned return series. At index
    ``t`` it uses ``signal[t], signal[t-1], ...``; the first finite value is
    therefore available once ``len(weights)`` observations exist.
    """

    x = np.asarray(signal, dtype=float)
    w = np.asarray(weights, dtype=float)
    out = np.full(x.size, np.nan)
    L = w.size
    if x.size < L:
        return out
    for t in range(L - 1, x.size):
        window = x[t - L + 1 : t + 1][::-1]
        if np.all(np.isfinite(window)):
            out[t] = float(np.dot(w, window))
    return out


def transform_at(signal, t: int, lag_depth: int = 100, exponent_s: float = 1.5) -> float:
    x = np.asarray(signal, dtype=float)
    if t < 0 or t >= x.size:
        raise IndexError("t is outside the signal.")
    w = zeta_mobius_weights(lag_depth, exponent_s)
    L = min(lag_depth, t + 1)
    return float(np.dot(w[:L], x[t - np.arange(L)]))
