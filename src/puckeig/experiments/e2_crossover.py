"""Keep precision below training support explicitly labelled as extrapolation."""

import numpy as np

PAIRS = {
    "primary": [(3, 1), (20, 2)],
    "steep": [(3, 1), (30, 2)],
    "noisy": [(3, 3), (30, 5)],
    "extended": [(2, 0.5), (30, 2)],
}
TWO_PUCK = {"precise": [(3, 1), (8, 3)], "equal": [(3, 3), (8, 3)]}


def difference(bank, metric):
    a, b = bank["rows"]
    return a[metric] - b[metric]


def crossings(x, delta):
    """Linear interpolation between sampled readings. Keep all zero grid points."""
    x, y = np.asarray(x), np.asarray(delta)
    zeros = list(x[y == 0])
    for i in np.flatnonzero(y[1:] * y[:-1] < 0):
        zeros.append(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    return sorted(zeros)
