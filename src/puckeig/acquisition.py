"""Information gain and predictive error. All arrays are NumPy probabilities.

For ONE candidate, before[j] is the initial target predictive, probe[i] the
probe predictive, after[i,j] the updated target predictive. i and j denote
outcome bins. Joint probabilities have probe rows and target columns.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import entr, rel_entr


@dataclass(frozen=True)
class Imagination:
    predicted: float
    consistent: float
    consistency_kl: float
    marginal: np.ndarray  # [K], for diagnosing where the mismatch occurs


def imagine(before, probe, after):
    """Return Imagination using only learned distributions (§§5.2–5.3).

    The caller may already have retained and renormalised the most likely
    probe outcomes. Then probe is [R] and after is [R,K], possibly R != K.
    Use bits. Think about the direction of KL and zero probabilities.
    """
    marginal = probe @ after
    expected = probe @ entr(after).sum(axis=1)
    return Imagination(
        (entr(before).sum() - expected) / np.log(2),
        (entr(marginal).sum() - expected) / np.log(2),
        rel_entr(before, marginal).sum() / np.log(2),
        marginal,
    )


def realised(joint, before, after):
    """Direct expected improvement in log score (§5.4), one scalar in bits.

    Both predictions are already smoothed by the caller. Use all probe rows.
    The oracle reference test disables smoothing. Ignore zero-weight cells
    before taking logs so 0 * log(0) cannot turn the result into NaN.
    """
    i, j = np.nonzero(joint)
    return np.sum(joint[i, j] * (np.log2(after[i, j]) - np.log2(before[j])))


def errors(joint, before, after):
    """Return (KL_before, expected_KL_after) in bits, with supplied smoothing.

    Recover the true target marginal and conditional rows from joint.
    What distribution weights the average? What if a row has zero mass?
    """
    marginal = joint.sum(axis=0)
    mass = joint.sum(axis=1, keepdims=True)
    prior = rel_entr(marginal, before).sum()
    conditional = np.divide(joint, mass, out=np.zeros_like(joint), where=mass > 0)
    posterior = (mass * rel_entr(conditional, after)).sum()
    return prior / np.log(2), posterior / np.log(2)
