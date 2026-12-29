"""Baselines and nested selections. Every score is maximised."""

import numpy as np
from scipy.special import entr

from .data import SUPPORT


def support_distance(actions, regime):
    """Dimensionless distance outside training support."""
    lo, hi = SUPPORT[regime]
    excess = np.maximum(0, np.maximum(lo - actions, actions - hi))
    return np.linalg.norm(excess / [30.0, 4.0], axis=-1)


def baseline_scores(actions, probes, centres):
    """probes has shape [members, candidates, bins]. No oracle input."""

    def entropy(p):
        return entr(p).sum(axis=-1) / np.log(2)

    angles, noise = actions.T
    average = probes.mean(0)
    mean = average @ centres
    scores = {
        "steepest": angles,
        "most_precise": -noise,
        "pred_entropy": entropy(average),
        "pred_variance": average @ centres**2 - mean**2,
    }
    if len(probes) > 1:
        scores["disagree_mean"] = (probes @ centres).var(0)
        scores["disagree_js"] = entropy(average) - entropy(probes).mean(0)
    return scores


def choices(actions, scores, oracle, budgets, rng):
    """Use one index per method per prefix. Break ordinary ties by first index.

    blind_20 minimises angular distance first, then noise for tied angles.
    Random uses a dedicated stream shared across model runs.
    """
    for n in budgets:
        if not 1 <= n <= len(actions):
            raise ValueError("Budget outside candidate bank")
        angles, noise = actions[:n].T
        selected = {name: int(np.argmax(score[:n])) for name, score in scores.items()}
        selected["blind_20"] = int(np.lexsort((noise, abs(angles - 20)))[0])
        selected["random"] = int(rng.integers(n))
        selected["oracle_eig"] = int(np.argmax(oracle[:n]))
        selected["no_probe"] = None
        yield n, selected
