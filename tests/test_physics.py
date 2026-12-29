import numpy as np
import pytest

from puckeig.physics import observe, peak_displacement_cm
from puckeig.priors import TWO_PUCKS, ContinuousPrior, in_hole, matched_pairs


def test_reference_distances():
    angles = np.array([0, 1, 5, 10, 15, 20, 30])
    expected = np.array(
        [[45.3, 41.7, 31.6, 24.4, 20, 17.1, 13.5], [45.3, 43.6, 38.1, 33.1, 29.4, 26.7, 22.9]]
    )
    distances = peak_displacement_cm(angles[:, None], *TWO_PUCKS.T)
    assert np.max(abs(distances.T - expected)) < 0.05


def test_noise():
    y = observe(np.random.default_rng(13), 0, 2, np.ones(100000), 0.45)
    assert abs(y.mean() - 45.30524) < 0.025
    assert abs(y.std() - 2) < 0.025


def test_hole():
    m, mu = ContinuousPrior().sample(np.random.default_rng(42), 300000).T
    flat = peak_displacement_cm(0, m, mu)
    assert flat.min() >= 20 and flat.max() <= 90
    hole = in_hole(m, mu)
    assert abs(hole.mean() - 0.106) < 0.003
    assert abs(hole[abs(flat - 62.5) < 1].mean() - 0.21) < 0.025


@pytest.mark.parametrize("held", [True, False])
def test_pairs(held):
    pairs = matched_pairs(np.random.default_rng(7), 500, held)
    a, b = pairs.transpose(1, 2, 0)
    assert (in_hole(*a) == held).all()
    assert ContinuousPrior("train").accepts(*b).all()
    assert (a[0] != b[0]).all()
    np.testing.assert_allclose(
        peak_displacement_cm(0, *a), peak_displacement_cm(0, *b), atol=1e-12, rtol=0
    )
