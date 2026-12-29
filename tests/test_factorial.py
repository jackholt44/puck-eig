import numpy as np
import pytest

from puckeig.factorial import CELLS, candidates


def test_matched_ranges():
    actions = np.array([[0, 0.5], [17.5, 2.75], [35, 5]])
    np.testing.assert_array_equal(
        candidates(actions, "familiar"), [[0, 2], [7.5, 3.5], [15, 5]]
    )
    np.testing.assert_array_equal(candidates(actions, "angle"), [[0, 2], [17.5, 3.5], [35, 5]])
    np.testing.assert_array_equal(
        candidates(actions, "precision"), [[0, 0.5], [7.5, 2.75], [15, 5]]
    )
    np.testing.assert_array_equal(candidates(actions, "both"), actions)
    with pytest.raises(ValueError):
        candidates(actions, "other")


def test_only_one_dimension_changes():
    a = np.random.default_rng(3).uniform([0, 0.5], [35, 5], (128, 2))
    familiar, angle, precision, both = [candidates(a, cell) for cell in CELLS]
    np.testing.assert_array_equal(angle[:, 1], familiar[:, 1])
    np.testing.assert_array_equal(precision[:, 0], familiar[:, 0])
    np.testing.assert_array_equal(angle[:, 0], both[:, 0])
    np.testing.assert_array_equal(precision[:, 1], both[:, 1])
    for bank in (angle, precision, familiar):
        np.testing.assert_array_equal(bank.argsort(0), both.argsort(0))
