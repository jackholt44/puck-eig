"""Shared binned oracle for flat contexts. Reference remains oracle.BayesianOracle."""

import numpy as np
from scipy.special import entr, ndtr

from .physics import peak_displacement_cm


def nodes(pucks, angle):
    x = peak_displacement_cm(angle, *pucks.T) / 0.05
    i = x.astype(int)
    return i, x - i


def blur(lo, hi, sigma, k):
    # Mean nodes are exactly 1/20 cm apart. Reuse equal CDF arguments.
    step = 2000 // k
    assert k == 400
    left = max(0, int((lo - 200 * sigma) // step))
    right = min(k, int((hi + 200 * sigma) // step) + 1)
    offsets = np.arange(left * step - hi, right * step - lo + 1)
    vals = ndtr(offsets * (0.05 / sigma))
    mass = vals[step:] - vals[:-step]
    index = np.arange(left, right) * step - lo - offsets[0]
    kernel = mass[index[None, :] - np.arange(hi - lo + 1)[:, None]]
    if left == 0:
        kernel[:, 0] += vals[index[0] - np.arange(hi - lo + 1)]
    if right == k:
        kernel[:, -1] += ndtr(-(right * step - np.arange(lo, hi + 1)) * (0.05 / sigma))
    return slice(left, right), kernel


class Context:
    def __init__(self, oracle, c):
        w = oracle.posterior(c)
        keep = w > 1e-22
        self.w = w[keep] / w[keep].sum()
        self.p = oracle.pucks[keep]
        i, f = nodes(self.p, 15)
        self.m = i.min()
        self.n = i.max() - self.m + 2
        self.i = i - self.m
        self.a = self.w * (1 - f)
        self.b = self.w * f
        self.t, self.T = blur(self.m, self.m + self.n - 1, 2, 400)

    def joint(self, action):
        i, f = nodes(self.p, action[0])
        lo, hi = i.min(), i.max() + 1
        s, A = blur(lo, hi, action[1], 400)
        index = (i - lo) * self.n + self.i
        W = np.zeros((hi - lo + 1, self.n))
        for shift, w in [(0, self.a), (1, self.b)]:
            for delta, coeff in [(0, 1 - f), (self.n, f)]:
                W += np.bincount(index + shift + delta, w * coeff, minlength=W.size).reshape(
                    W.shape
                )
        J = A.T @ (W @ self.T)
        assert abs(J.sum() - 1) < 1e-11
        return s, self.t, J


def info(j):
    return (entr(j.sum(0)).sum() + entr(j.sum(1)).sum() - entr(j).sum()) / np.log(2)
