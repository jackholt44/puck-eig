"""Score probe predictions before conditioning on the probe. Frozen fresh fits only."""

import json
import numpy as np
import torch
from scipy.special import rel_entr
from scipy.sparse import csr_matrix, vstack
from puckeig.evaluation import smooth
from puckeig.oracle import BayesianOracle
from puckeig.inference import predict
from puckeig.train import load
from evaluate import ROOT, GRID, NAMES, read, digest
from report import write


def marginals(oracle, histories, grid):
    # Same posterior cutoff as fast.Context. Share each action kernel across histories.
    def posterior(c):
        w = oracle.posterior(c)
        w[w <= 1e-22] = 0
        return csr_matrix(w / w.sum())

    weights = vstack([posterior(c) for c in histories])
    out = np.empty((len(histories), len(grid), 400))
    for j, a in enumerate(grid):
        basis, kernel = oracle._components(a, oracle.pucks)
        out[:, j] = (weights @ basis) @ kernel
    np.testing.assert_allclose(out.sum(-1), 1, atol=1e-10, rtol=0)
    return out


def main():
    torch.set_num_threads(1)
    data = read("fresh")
    histories = data["context"][: len(data["held"])]
    oracle = BayesianOracle("continuous_full", 400, "discretised")
    truth = marginals(oracle, histories, GRID)
    for i in (0, 499, 500, 699):
        for j in (0, 8, 18, 35, 39):
            np.testing.assert_allclose(
                truth[i, j], oracle.predictive(histories[i], GRID[j]), atol=1e-11, rtol=0
            )
    hashes = json.loads((ROOT / "fresh" / "inputs.json").read_text())
    rows = []
    for name in NAMES:
        path = ROOT / (name + ".pt")
        assert digest(path) == hashes[name]
        model, meta = load(path)
        assert meta["inputs"] == digest(ROOT / "inputs.json")
        q = np.stack([predict(model, c, GRID) for c in histories])
        kl = rel_entr(truth, smooth(q)).sum(-1) / np.log(2)
        assert np.isfinite(kl).all() and kl.min() >= -1e-10
        for split, mask in [("id", ~data["held"]), ("held", data["held"])]:
            for (angle, sigma), value in zip(GRID, kl[mask].mean(0)):
                rows.append(
                    dict(split=split, model=name, angle=angle, sigma=sigma, probe_KL=value)
                )
    write("forecast.csv", rows)


if __name__ == "__main__":
    main()
