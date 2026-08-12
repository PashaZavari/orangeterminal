import numpy as np

from orange_score.mobius import mobius_sieve, rolling_zeta_mobius, zeta_mobius_weights


def test_mobius_first_values():
    expected = np.array([1, -1, -1, 0, -1, 1, -1, 0, 0, 1])
    np.testing.assert_array_equal(mobius_sieve(10), expected)


def test_zm_transform_is_causal():
    weights = zeta_mobius_weights(5, 1.5)
    signal = np.arange(1.0, 11.0)
    baseline = rolling_zeta_mobius(signal, weights)
    changed = signal.copy()
    changed[-1] = 9999.0
    altered = rolling_zeta_mobius(changed, weights)
    np.testing.assert_allclose(baseline[:-1], altered[:-1], equal_nan=True)
