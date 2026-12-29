import numpy as np
import pytest

from puckeig.acquisition import errors, realised
from puckeig.fast import Context, info
from puckeig.oracle import BayesianOracle


@pytest.mark.parametrize("prior", ["continuous_full", "continuous_train"])
@pytest.mark.parametrize("flat,action", [(18, (35, 0.5)), (63, (3, 1)), (92, (0, 5))])
def test_fast_joint(prior, flat, action):
    o = BayesianOracle(prior, 400, "discretised")
    c = [(0, 1, flat)]
    ref = o.joint(c, action)
    s, t, j = Context(o, c).joint(action)
    full = np.zeros_like(ref)
    full[s, t] = j
    assert abs(full - ref).sum() < 1e-11
    assert abs(info(j) - info(ref)) < 1e-10


def test_empty_rows():
    j = np.array([[0.25, 0.75], [0.0, 0.0]])
    b = j[0]
    a = np.array([b, [0.0, 1.0]])
    assert realised(j, b, a) == 0
    assert errors(j, b, a) == (0.0, 0.0)


def test_subnormal_mass():
    joint = np.array([[1.0, 0.0], [5.0e-324, 0.0]])
    p = np.array([0.1, 0.9])
    prior, post = errors(joint, p, np.stack([p, p]))
    assert np.isfinite(post) and abs(prior - post) < 1e-10
