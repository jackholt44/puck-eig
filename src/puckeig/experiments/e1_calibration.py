"""E1 calibration grid and descriptive fits. Candidate rows are dependent."""

from itertools import product

import numpy as np

ACTIONS = np.array(list(product((0, 1, 2, 3, 5, 8, 10, 15, 20), (1, 2, 3, 5))))


def regression(rows, x, y):
    """OLS with intercept. Signed error is vertical minus horizontal."""
    a, b = np.array([(r[x], r[y]) for r in rows]).T
    varying = np.ptp(a) > 0 and np.ptp(b) > 0
    return dict(
        slope=np.polyfit(a, b, 1)[0] if np.ptp(a) else None,
        correlation=np.corrcoef(a, b)[0, 1] if varying else None,
        signed_error=(b - a).mean(),
    )
