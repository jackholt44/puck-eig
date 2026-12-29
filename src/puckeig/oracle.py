"""Grid Bayes for raw context observations and independent noisy future pushes."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import entr, ndtr, softmax

from .physics import peak_displacement_cm
from .priors import BOUNDS, TWO_PUCKS, ContinuousPrior


def entropy(p):
    """Joint entropy in bits, summing all axes. entr(0) is defined as zero."""
    return entr(p).sum() / np.log(2)


class BayesianOracle:
    """Queries are (degrees, sigma_cm), context rows append the observed cm."""

    def __init__(self, prior="continuous_full", grid=400, mode="continuous", bins=400):
        if prior == "two_puck":
            self.pucks = TWO_PUCKS.copy()
        elif prior in ("continuous_full", "continuous_train"):
            lo, hi = np.log(BOUNDS)
            # Equal-volume cells in log space have equal prior mass.
            # Adding an inverse-mass Jacobian here would weight them twice.
            axes = np.exp(lo + (hi - lo) * ((np.arange(grid)[:, None] + 0.5) / grid))
            m, mu = np.meshgrid(*axes.T)
            valid = ContinuousPrior(prior.split("_")[1]).accepts(m, mu)
            self.pucks = np.column_stack((m[valid], mu[valid]))
        else:
            raise ValueError(prior)
        self.mode = mode
        if mode == "continuous":
            self.centres = -20 + (np.arange(1500) + 0.5) * 0.1
        elif mode == "discretised":
            self.centres = (np.arange(bins) + 0.5) * 100 / bins
            self.edges = np.arange(1, bins) * 100 / bins
        else:
            raise ValueError(mode)

    def posterior(self, c):
        """Combine raw observations in log space to avoid likelihood underflow.

        For fixed observed noise the Gaussian normaliser is the same for
        every puck, so it cancels when softmax normalises the weights.
        """
        log_w = np.zeros(len(self.pucks))
        for angle, sigma, y in c:
            if sigma <= 0:
                raise ValueError("Positive noise required")
            log_w -= 0.5 * ((peak_displacement_cm(angle, *self.pucks.T) - y) / sigma) ** 2
        return softmax(log_w)

    def sample_posterior(self, rng, c, n):
        return self.pucks[rng.choice(len(self.pucks), n, p=self.posterior(c))]

    def _components(self, query, pucks):
        """Sparse linear interpolation on a 0.05 cm mesh preserves each mean."""
        angle, sigma = query
        if sigma <= 0:
            raise ValueError("Positive noise required")
        means = peak_displacement_cm(angle, *pucks.T)
        if len(pucks) <= 2:
            return csr_matrix(np.eye(len(pucks))), self.measurement_kernel(means, sigma)
        # A puck between two mesh nodes contributes to both. The sparse
        # matrix has one row per puck and two entries per row, irrespective
        # of outcome resolution. This mesh is separate from observation bins.
        x = means / 0.05
        i = np.floor(x).astype(int)
        frac = x - i
        nodes, cols = np.unique(np.r_[i, i + 1], return_inverse=True)
        rows = np.tile(np.arange(len(i)), 2)
        basis = csr_matrix((np.r_[1 - frac, frac], (rows, cols)), shape=(len(i), len(nodes)))
        return basis, self.measurement_kernel(nodes * 0.05, sigma)

    def measurement_kernel(self, means, sigma):
        """Map noiseless means [P] to noisy observation probabilities [P,K].

        K-1 interior boundaries split the whole real line. Using CDF at
        the first and survival at the last absorbs both tails exactly.
        """
        if self.mode == "discretised":
            z = (self.edges - means[:, None]) / sigma
            # Evaluate positive tails via survival probabilities to avoid cancellation.
            cdf = ndtr(z)
            sf = ndtr(-z)
            middle = np.where(z[:, :-1] >= 0, -np.diff(sf), np.diff(cdf))
            return np.column_stack((cdf[:, 0], middle, sf[:, -1]))
        density = np.exp(-0.5 * ((self.centres - means[:, None]) / sigma) ** 2)
        return density / density.sum(axis=1, keepdims=True)

    def _support(self, c):
        w = self.posterior(c)
        keep = w > 0
        return w[keep], self.pucks[keep]

    def predictive(self, c, query):
        w, pucks = self._support(c)
        basis, kernel = self._components(query, pucks)
        return (basis.T @ w) @ kernel

    def joint(self, c, a, target=(15, 2)):
        """Return P(probe bin i, target bin j | context), shape [K,K].

        Each puck defines independent measurements. First spread its weight
        onto pairs of mean nodes (sparse weights), then blur both axes with
        their noise kernels. Averaging the marginals separately and taking
        their outer product would destroy the shared-puck dependence.
        """
        w, pucks = self._support(c)
        probe, A = self._components(a, pucks)
        outcome, T = self._components(target, pucks)
        weights = probe.T @ outcome.multiply(w[:, None])
        return A.T @ (weights @ T)

    def conditional_target_predictives(self, c, a, target=(15, 2)):
        joint = self.joint(c, a, target)
        mass = joint.sum(axis=1, keepdims=True)
        return np.divide(joint, mass, out=np.zeros_like(joint), where=mass > 0)

    def mutual_information(self, c, a, target=(15, 2)):
        joint = self.joint(c, a, target)

        return entropy(joint.sum(0)) + entropy(joint.sum(1)) - entropy(joint)

    def parameter_ig(self, c, a):
        """Information about the latent puck itself. This has no target query."""
        w, pucks = self._support(c)
        basis, kernel = self._components(a, pucks)
        # Chunk to avoid materialising a grid-points by outcome-bins matrix.
        conditional = 0.0
        for start in range(0, len(w), 1024):
            sl = slice(start, start + 1024)
            conditional += w[sl] @ entr(basis[sl] @ kernel).sum(axis=1)

        return entropy((basis.T @ w) @ kernel) - conditional / np.log(2)
