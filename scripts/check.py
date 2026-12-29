"""Audit retained-mass approximation on a fixed subset and verify scores."""

import json
from pathlib import Path

import numpy as np
import torch

from puckeig.evaluation import (
    TARGET,
    acquisition,
    assess,
    branches,
    fixed_joint,
    imagined,
    predict,
    sample_check,
    smooth,
)
from puckeig.experiments.e1_calibration import ACTIONS
from puckeig.oracle import BayesianOracle
from puckeig.train import SEEDS, load, read_split

torch.set_num_threads(1)
data = read_split(Path("data/full"), "evaluation")
oracle = BayesianOracle("continuous_full", 400, "discretised")
out = []
for seed in SEEDS:
    m, _ = load(f"checkpoints/main/mono-full-400-{seed}.pt")
    for i in (0, 1, 500, 501, 700):
        c = data["context"][i]
        p = predict(m, c, np.vstack((TARGET, ACTIONS)))
        rows = []
        for k, u in enumerate(branches(m, c, ACTIONS, TARGET, oracle.centres)):
            rows.append([imagined(p[0], p[k + 1], u, tau) for tau in (0.999, 1)])
            if k == 0:
                j = oracle.joint(c, ACTIONS[k])
                r = assess(j, p[0], u)
                r.update(
                    sample_check(
                        np.random.default_rng(927 + i), oracle, c, ACTIONS[k], p[0], u, 50000
                    )
                )
                if i < 700:
                    r["gain_puck"] = acquisition.realised(
                        fixed_joint(oracle, data["pucks"][i], ACTIONS[k]),
                        smooth(p[0]),
                        smooth(u),
                    )
        entry = dict(seed=seed, episode=i, reference=r)
        for key in ["predicted", "consistent", "consistency_kl"]:
            x = np.array([[v[key] for v in row] for row in rows])
            entry[key] = dict(
                max_abs=float(abs(x[:, 1] - x[:, 0]).max()), choices=x.argmax(0).tolist()
            )
        out.append(entry)
Path("results/retention.json").write_text(json.dumps(out, indent=2))
