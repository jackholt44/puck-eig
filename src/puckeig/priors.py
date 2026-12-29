"""Pucks are arrays with final axis (mass in kg, kinetic friction)."""

from dataclasses import dataclass

import numpy as np

from .physics import peak_displacement_cm

BOUNDS = np.array([[0.8, 0.12], [1.8, 0.6]])
TWO_PUCKS = np.array([[1.5, 0.2], [1.0, 0.45]])


def in_hole(m, mu):
    # The training prior uses an interior rectangle spanning both sides of the crossover.
    # Membership depends on latent parameters, never on a noisy measurement.
    return (1.10 <= m) & (m <= 1.35) & (0.20 <= mu) & (mu <= 0.32)


class TwoPuckPrior:
    def sample(self, rng, n):
        return TWO_PUCKS[rng.integers(2, size=n)]


@dataclass(frozen=True)
class ContinuousPrior:
    region: str = "full"

    def __post_init__(self):
        if self.region not in ("full", "train", "hole"):
            raise ValueError(self.region)

    def accepts(self, m, mu):
        flat = peak_displacement_cm(0, m, mu)
        lower, upper = BOUNDS
        valid = (
            (lower[0] <= m)
            & (m <= upper[0])
            & (lower[1] <= mu)
            & (mu <= upper[1])
            & (20 <= flat)
            & (flat <= 90)
        )
        if self.region == "full":
            return valid
        return valid & (in_hole(m, mu) == (self.region == "hole"))

    def sample(self, rng, n):
        # Uniform in log coordinates gives density proportional to 1/(m*mu).
        # Reject outside the physical window before generating observations.
        result = np.empty((n, 2))
        pos = 0
        while pos < n:
            batch = np.exp(rng.uniform(*np.log(BOUNDS), size=(max(64, n - pos), 2)))
            keep = batch[self.accepts(*batch.T)][: n - pos]
            result[pos : pos + len(keep)] = keep
            pos += len(keep)
        return result


def matched_pairs(rng, n, hole_anchor=False):
    """Keep the anchor's flat distance fixed and draw an ID partner on its ridge."""
    train = ContinuousPrior("train")
    anchors = ContinuousPrior("hole" if hole_anchor else "train").sample(rng, n)
    product = anchors[:, 0] ** 2 * anchors[:, 1]
    # Holding product fixed implies mu = product / m². Invert the two
    # friction bounds to get the allowed mass interval on that ridge.
    low = np.maximum(BOUNDS[0, 0], np.sqrt(product / BOUNDS[1, 1]))
    high = np.minimum(BOUNDS[1, 0], np.sqrt(product / BOUNDS[0, 1]))
    partners = np.empty_like(anchors)
    # Resample partners only. Redrawing anchors as well would favour
    # anchors whose ridges lose little probability to the training hole.
    pending = np.arange(n)
    while pending.size:
        m = np.exp(rng.uniform(np.log(low[pending]), np.log(high[pending])))
        mu = product[pending] / m**2
        partners[pending] = np.column_stack((m, mu))
        pending = pending[~train.accepts(m, mu) | (m == anchors[pending, 0])]
    return np.stack((anchors, partners), axis=1)
