"""Exploratory sensitivity to continuous probe inputs. Use independent simulator draws."""

import json
from pathlib import Path

import numpy as np
import torch

from puckeig.evaluation import TARGET, selection, smooth
from puckeig.inference import predict, probabilities
from puckeig.oracle import BayesianOracle
from puckeig.physics import peak_displacement_cm
from puckeig.train import SEEDS, bin_index, load

torch.set_num_threads(1)
root = Path("results")
oracle = BayesianOracle("continuous_full", 400, "discretised")
rows = []
N = 2000
with torch.inference_mode():
    for seed in SEEDS:
        model, _ = load(f"checkpoints/main/mono-restricted-400-{seed}.pt")
        doc = json.loads((root / f"e3-restricted-{seed}.json").read_text())
        for b in doc["records"]:
            i = b["episode"]
            if i not in [*range(20), *range(500, 520)]:
                continue
            c = [(0.0, 1.0, b["flat"])]
            rng = np.random.default_rng([625, i])
            pucks = oracle.sample_posterior(rng, c, N)
            noise = rng.normal(size=N)
            labels = bin_index(peak_displacement_cm(15, *pucks.T) + rng.normal(0, 2, N), 400)
            old = np.log2(smooth(predict(model, c, [TARGET])[0])[labels])
            cache = model.pool(torch.Tensor([c]), torch.ones((1, 1), dtype=torch.bool))
            for rule, n in [("pred_eig", 2), ("pred_eig", 128), ("pred_eig_consistent", 128)]:
                r = selection(b, n, rule)
                a, sigma = r["angle"], r["sigma"]
                y = peak_displacement_cm(a, *pucks.T) + sigma * noise

                def score(reading):
                    x = torch.Tensor(
                        np.column_stack([np.full(N, a), np.full(N, sigma), reading])
                    )
                    logits = model.predict_from_pooled(
                        *model.extend(cache, x), torch.Tensor(TARGET).expand(N, 2)
                    )
                    return np.log2(smooth(probabilities(logits))[np.arange(N), labels]) - old

                raw = score(y)
                bins = score(oracle.centres[bin_index(y, 400)])
                diff = raw - bins
                rows.append(
                    dict(
                        seed=seed,
                        episode=i,
                        split=b["split"],
                        method=rule,
                        budget=n,
                        exact=r["gain"],
                        raw=raw.mean(),
                        binned=bins.mean(),
                        draws=N,
                        mc_se=bins.std(ddof=1) / np.sqrt(N),
                        delta=diff.mean(),
                        delta_se=diff.std(ddof=1) / np.sqrt(N),
                    )
                )
(root / "raw_check.json").write_text(json.dumps(rows, indent=2))
