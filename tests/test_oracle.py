import numpy as np
import pytest
from scipy.special import ndtr

from puckeig.oracle import BayesianOracle
from puckeig.physics import peak_displacement_cm
from puckeig.priors import in_hole


def flat(y):
    return [(0, 1, y)]


def test_two_puck():
    oracle = BayesianOracle("two_puck")
    for angle, sigma, expected in [
        (0, 1, 0),
        (3, 1, 0.926),
        (3, 3, 0.329),
        (3, 5, 0.139),
        (8, 3, 0.657),
        (8, 5, 0.341),
    ]:
        gain = oracle.mutual_information(flat(45.3), (angle, sigma))
        print(angle, sigma, gain)
        assert abs(gain - expected) < 0.005
        assert gain <= oracle.parameter_ig(flat(45.3), (angle, sigma)) + 1e-12 <= 1 + 2e-12
    for sigma in (0.5, 1, 2, 3, 5):
        assert abs(oracle.mutual_information(flat(43), (0, sigma))) < 1e-12


@pytest.mark.parametrize(
    "y,expected",
    [
        (25, [0.116, 0.217, 0.253, 0.259]),
        (35, [0.443, 0.679, 0.728, 0.733]),
        (45.3, [0.872, 1.139, 1.184, 1.186]),
        (55, [1.175, 1.441, 1.482, 1.481]),
        (65, [1.272, 1.520, 1.552, 1.549]),
        (85, [1.389, 1.600, 1.620, 1.611]),
    ],
)
def test_continuous(y, expected):
    def row(grid):
        oracle = BayesianOracle(grid=grid)
        return np.array([oracle.mutual_information(flat(y), (a, 1)) for a in (3, 8, 15, 20)])

    base = row(400)
    drift = abs(base - row(600)).max()
    print(y, base, drift)
    assert abs(base - expected).max() < 0.01
    assert drift < 0.002


def test_crossover():
    oracle = BayesianOracle()
    for y in [35, 45.3, 60, 62, 63, 65, 85]:
        delta = oracle.mutual_information(flat(y), (3, 1)) - oracle.mutual_information(
            flat(y), (20, 2)
        )
        print(y, delta)
        assert (delta > 0) == (y > 62.5)


@pytest.mark.parametrize("bins", [400, 800])
def test_clamping(bins):
    oracle = BayesianOracle("two_puck", mode="discretised", bins=bins)
    p = oracle.predictive([], (0, 5))
    d = peak_displacement_cm(0, 1, 0.45)
    assert p.shape == (bins,)
    np.testing.assert_allclose(
        p[[0, -1]], ndtr([(100 / bins - d) / 5, (d - 100 + 100 / bins) / 5])
    )


@pytest.mark.parametrize("prior", ["continuous_full", "continuous_train", "two_puck"])
def test_binned_joint(prior):
    oracle = BayesianOracle(prior, mode="discretised")
    c, a, t = flat(62), (3, 1), (15, 2)
    if prior == "continuous_train":
        assert not in_hole(*oracle.pucks.T).any()
    joint = oracle.joint(c, a, t)
    pa = oracle.predictive(c, a)
    pt = oracle.predictive(c, t)
    assert abs(joint.sum() - 1) < 1e-12
    np.testing.assert_allclose(joint.sum(0), pt, atol=1e-14)
    np.testing.assert_allclose(joint.sum(1), pa, atol=1e-14)
    np.testing.assert_allclose(
        pa @ oracle.conditional_target_predictives(c, a, t), pt, atol=1e-14
    )
    if prior != "two_puck":
        assert oracle.mutual_information(c, (0, 1)) > 0


def test_prior_changes_binned_ranking_at_63():
    for prior, prefer_shallow in [("continuous_full", True), ("continuous_train", False)]:
        oracle = BayesianOracle(prior, mode="discretised")
        shallow = oracle.mutual_information(flat(63), (3, 1))
        steep = oracle.mutual_information(flat(63), (20, 2))
        assert (shallow > steep) == prefer_shallow


def test_posterior_uses_uphill_evidence():
    oracle = BayesianOracle("two_puck")
    context = flat(45.3) + [(15, 2, 21)]
    distances = peak_displacement_cm(15, *oracle.pucks.T)
    weights = np.exp(-0.5 * ((distances - 21) / 2) ** 2)
    np.testing.assert_allclose(oracle.posterior(context), weights / weights.sum())
    draws = oracle.sample_posterior(np.random.default_rng(4), context, 10000)
    assert (draws[:, 0] == 1.5).mean() > 0.99
