import json
from pathlib import Path

import numpy as np

base = Path("results")
out = []
for seed in [11, 22, 33]:

    def records(tag):
        return {
            (b["split"], b["episode"]): b
            for b in json.loads((base / f"{tag}-{seed}.json").read_text())["records"]
        }

    coarse = records("e1-full")
    fine = records("fine")
    for key, b in fine.items():
        a = coarse[key]
        assert a["flat"] == b["flat"]
        for x, y in zip(a["rows"], b["rows"], strict=True):
            assert (x["angle"], x["sigma"]) == (y["angle"], y["sigma"])
    for metric in ["oracle", "predicted", "consistent", "gain", "consistency_kl"]:
        delta = np.array(
            [
                [y[metric] - x[metric] for x, y in zip(coarse[key]["rows"], b["rows"])]
                for key, b in fine.items()
            ]
        )
        out.append(
            dict(
                seed=seed,
                metric=metric,
                n=delta.size,
                mean=delta.mean(),
                mae=abs(delta).mean(),
                maximum=abs(delta).max(),
            )
        )
(base / "resolution.json").write_text(json.dumps(out, indent=2))
