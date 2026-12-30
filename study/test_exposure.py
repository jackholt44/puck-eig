import numpy as np
import pytest
from scipy.special import entr, rel_entr

from evaluate import scores, LOG2, GRID
from train_exposure import paired
from puckeig.physics import peak_displacement_cm
from puckeig.oracle import BayesianOracle


def test_paired_intervention():
    a, b, c, d = paired(918, 1000).values()
    for arm in (b, c, d):
        for k in ("pucks", "mask"):
            np.testing.assert_array_equal(arm[k], a[k])
        np.testing.assert_array_equal(arm["context"][:, 0], a["context"][:, 0])
    for k in ("query", "y"):
        np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_array_equal(c[k], d[k])
    np.testing.assert_array_equal(a["context"], c["context"])
    np.testing.assert_array_equal(b["context"], d["context"])

    def residuals(arm):
        m, mu = arm["pucks"].T
        i, j = np.nonzero(arm["mask"])
        t, s, y = arm["context"][i, j].T
        q, r = arm["query"].T
        return (
            (y - peak_displacement_cm(t, m[i], mu[i])) / s,
            (arm["y"] - peak_displacement_cm(q, m, mu)) / r,
        )

    for x, y in zip(residuals(a), residuals(d)):
        np.testing.assert_allclose(x, y, atol=1e-12)
    assert len(GRID) == 40
    assert (d["query"][:, 1] < 2).any()
    assert (d["context"][:, 1, 1][d["mask"][:, 1]] < 2).any()


@pytest.mark.parametrize("coherent", [True, False])
def test_scores(coherent):
    w = np.array([0.3, 0.7, 0])
    after = np.array([[0.8, 0.2], [0.4, 0.6], [0.0, 1.0]])
    prior = w @ after if coherent else np.array([0.1, 0.9])
    h, e, k, m = scores(prior, w, after, entr(after).sum(1) / LOG2, entr(prior).sum() / LOG2)
    assert k == pytest.approx(w @ rel_entr(after, prior).sum(1) / LOG2)
    assert h - e == pytest.approx((entr(prior).sum() - entr(m).sum()) / LOG2)
    if coherent:
        np.testing.assert_allclose([h, e], k)
    else:
        assert h < 0
        assert not np.isclose(k - e, rel_entr(prior, m).sum() / LOG2)


def test_oracle_and_constant():
    o = BayesianOracle("two_puck", mode="discretised", bins=100)
    c = [(0, 1, 45.3)]
    joint = o.joint(c, (3, 1))
    b, w = joint.sum(0), joint.sum(1)
    for after, expected in [
        (o.conditional_target_predictives(c, (3, 1)), o.mutual_information(c, (3, 1))),
        (np.tile(b, (100, 1)), 0),
    ]:
        got = scores(b, w, after, entr(after).sum(1) / LOG2, entr(b).sum() / LOG2)
        np.testing.assert_allclose(got[:3], expected, atol=1e-10)


def test_forecast_reference():
    from forecast import marginals

    oracle = BayesianOracle("continuous_full", 80, "discretised")
    histories = np.array([[[0, 1, 24]], [[0, 1, 71]]])
    grid = GRID[[0, 9, 26, 39]]
    result = marginals(oracle, histories, grid)
    for i, c in enumerate(histories):
        for j, a in enumerate(grid):
            np.testing.assert_allclose(
                result[i, j], oracle.predictive(c, a), atol=1e-11, rtol=0
            )


def test_crossed_axes():
    from followup import crossed

    pair = np.array([[1.0, 2.0, 6.0], [2.0, 3.0, 7.0], [3.0, 4.0, 8.0]])
    got = crossed(pair)
    assert got["s41"] == 2 and got["d4101"] == 3 and got["positive"] == 9
    assert got["fit_se"] == pytest.approx(np.std([2, 3, 7], ddof=1) / np.sqrt(3))
    assert got["data_se"] == pytest.approx(1 / np.sqrt(3))
