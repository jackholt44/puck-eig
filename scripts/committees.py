"""Use replicated committees to select probes. Same downstream learner for every rule."""

import json
from pathlib import Path

import numpy as np
import torch

from puckeig.inference import predict
from puckeig.report import describe
from puckeig.run import as_json
from puckeig.selection import baseline_scores
from puckeig.train import SEEDS, ensemble_seeds, load

torch.set_num_threads(1)
root = Path("results")
for regime in ("full", "restricted"):
    for stage in ["e1", "e2", "e3"] if regime == "full" else ["e3"]:
        docs = []
        for i, seed in enumerate(SEEDS):
            doc = json.loads((root / f"{stage}-{regime}-{seed}.json").read_text())
            committee = list(ensemble_seeds(i))
            models = []
            for j in committee:
                m, meta = load(f"checkpoints/main/mono-{regime}-400-{j}.pt")
                assert all(meta[k] == v for k, v in doc["meta"].items() if k != "seed")
                models.append(m)
            for bank in doc["records"]:
                actions = np.array([[r["angle"], r["sigma"]] for r in bank["rows"]])
                preds = np.stack([predict(m, [(0, 1, bank["flat"])], actions) for m in models])
                scores = baseline_scores(actions, preds, (np.arange(400) + 0.5) * 0.25)
                truth = np.array([r["oracle"] for r in bank["rows"]])
                for key, choices in bank["selected"].items():
                    n = int(key)
                    blind = choices["blind_20"]
                    choices.clear()
                    choices["blind_20"] = blind
                    for method in ("disagree_mean", "disagree_js"):
                        j = int(scores[method][:n].argmax())
                        choices[method] = dict(index=j, regret=max(truth[:n]) - truth[j])
            docs.append(doc)
        rows, _ = describe(docs)
        folder = root / f"{stage}-{regime}"
        payload = dict(
            summaries=rows,
            replicas=[
                dict(
                    seed=s,
                    committee=list(ensemble_seeds(i)),
                    selections=[
                        (b["condition"], b["split"], b["episode"], b["selected"])
                        for b in doc["records"]
                    ],
                )
                for i, (s, doc) in enumerate(zip(SEEDS, docs))
            ],
        )
        (folder / "committees.json").write_text(
            json.dumps(payload, default=as_json, allow_nan=False)
        )
        lines = [
            "# Disagreement selectors",
            "",
            "Five independently trained members choose the probe. The paired single model makes and updates the target prediction. The three committee and learner pairs are independent across training seeds. All information metrics are in bits.",
            "",
            "|Bank|Split|N|Rule|Metric|Mean|Seed SE|Context SE|",
            "|---|---|---:|---|---|---:|---:|---:|",
        ]
        for r in rows:
            if r["method"].startswith("disagree"):
                lines.append(
                    "|"
                    + "|".join(
                        [
                            str(r[k])
                            for k in ["condition", "split", "budget", "method", "metric"]
                        ]
                        + [
                            "–" if r[k] is None else f"{r[k]:.6f}"
                            for k in ["mean", "seed_se", "episode_se"]
                        ]
                    )
                    + "|"
                )
        (folder / "committees.md").write_text("\n".join(lines) + "\n")
        del docs, doc
