import numpy as np
from scipy.integrate import quad

from orange_score.rde import (
    section52_conditioned_path,
    section52_expected_path,
    wiener_jq,
)


def test_jq_matches_numerical_integral():
    lam = 1.7
    times = np.array([0.1, 0.5, 1.2])
    for q in (0, 1, 2):
        computed = wiener_jq(times, lam, q)
        expected = np.array(
            [quad(lambda u: np.exp(-lam * (t - u)) * u**q, 0, t)[0] for t in times]
        )
        np.testing.assert_allclose(computed, expected, rtol=1e-9, atol=1e-10)


def test_conditioning_passes_exactly_through_endpoint():
    T = 1.25
    observed = -0.7
    b = {2: 0.15}
    value = section52_conditioned_path(
        np.array([T]), T, observed, x0=0.2, mu=-0.1, lambda_=1.4, b_even=b
    )[0]
    assert abs(value - observed) < 1e-12


def test_expected_path_starts_at_x0():
    value = section52_expected_path(
        np.array([0.0]), x0=1.2, mu=0.0, lambda_=2.0, b_even={2: 0.5}
    )[0]
    assert value == 1.2
