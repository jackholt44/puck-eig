"""Replay chosen actions through the unaccelerated oracle and the reference scorer."""

import json
from pathlib import Path

import numpy as np
import torch

from puckeig.acquisition import realised
from puckeig.evaluation import TARGET, assess, fixed_joint, imagined, selection, smooth
from puckeig.factorial import CELLS, OUT, ROOT
from puckeig.inference import branches, predict
from puckeig.oracle import BayesianOracle
from puckeig.train import SEEDS, load, read_split

torch.set_num_threads(1)
data = read_split(Path("data/full"), "evaluation")
oracle = BayesianOracle("continuous_full", 400, "discretised")
records = []
for s in SEEDS:
    model, _ = load(ROOT / f"mono-restricted-400-{s}.pt")
    combined = json.loads(Path(f"results/e3-restricted-{s}.json").read_text())["records"]
    for i in [0, 500]:
        c = data["context"][i]
        for cell in CELLS:
            bank = (
                combined[i]
                if cell == "both"
                else json.loads((OUT / f"{cell}-{i}.json").read_text())[0][f"restricted-{s}"]
            )
            for n in [2, 128]:
                r = selection(bank, n, "pred_eig")
                action = (r["angle"], r["sigma"])
                before, probe = predict(model, c, [TARGET, action])
                after = next(branches(model, c, np.array([action]), TARGET, oracle.centres))
                check = assess(oracle.joint(c, action), before, after)
                check.update(imagined(before, probe, after, 0.999))
                check["gain_puck"] = realised(
                    fixed_joint(oracle, data["pucks"][i], action), smooth(before), smooth(after)
                )
                err = {k: abs(r[k] - v) for k, v in check.items()}
                assert max(err.values()) < 1e-4, err
                records.append(dict(episode=i, seed=s, cell=cell, budget=n, absolute_error=err))
Path("results/angle-noise/replay.json").write_text(json.dumps(records, indent=2))
print("Largest replay difference:", max(max(r["absolute_error"].values()) for r in records))
