"""Post-hoc comparison of restricting eligibility versus changing the score."""

import json
from pathlib import Path

import numpy as np

from puckeig.report import summary
from puckeig.train import SEEDS

root = Path("results")
results = []
for regime in ["full", "restricted"]:
    docs = [json.loads((root / f"e3-{regime}-{s}.json").read_text()) for s in SEEDS]
    for split in ["id", "held"]:
        sets = [
            [b for b in doc["records"] if b["condition"] == "extended" and b["split"] == split]
            for doc in docs
        ]
        choices = []
        for banks in zip(*sets, strict=True):
            assert len({b["episode"] for b in banks}) == 1
            rows = [b["rows"] for b in banks]
            keep = [[r for r in bank if r["distance"] == 0] for bank in rows]
            if not keep[0]:
                continue
            choices.append(
                [
                    dict(
                        raw=max(bank, key=lambda r: r["predicted"]),
                        corrected=max(bank, key=lambda r: r["consistent"]),
                        limited=max(valid, key=lambda r: r["predicted"]),
                        limited_corrected=max(valid, key=lambda r: r["consistent"]),
                    )
                    for bank, valid in zip(rows, keep)
                ]
            )
        for metric in [
            "gain",
            "gain_puck",
            "oracle",
            "kl_after",
            "consistency_kl",
            "distance",
            "outside",
        ]:

            def value(r):
                return float(r["distance"] > 0) if metric == "outside" else r[metric]

            arrays = {
                k: np.array([[value(d[k]) for d in b] for b in choices]).T
                for k in choices[0][0]
            }
            arrays["limited_minus_raw"] = arrays["limited"] - arrays["raw"]
            arrays["limited_corrected_minus_limited"] = (
                arrays["limited_corrected"] - arrays["limited"]
            )
            for name, x in arrays.items():
                results.append(
                    dict(regime=regime, split=split, rule=name, metric=metric, **summary(x))
                )
    del docs
(root / "support.json").write_text(json.dumps(results, indent=2))
