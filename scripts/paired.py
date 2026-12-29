"""Matched E3 contrasts. Retain seed effects for inspection."""

import json
from pathlib import Path

import numpy as np

from puckeig.evaluation import selection
from puckeig.report import groups, summary
from puckeig.train import SEEDS

base = Path("results")
rows = []
raw = "pred_eig"
corr = "pred_eig_consistent"
metrics = [
    "gain",
    "gain_puck",
    "predicted",
    "consistent",
    "oracle",
    "regret",
    "kl_before",
    "kl_after",
    "consistency_kl",
    "distance",
    "angle",
    "sigma",
]
for regime in ["full", "restricted"]:
    runs = [groups(json.loads((base / f"e3-{regime}-{s}.json").read_text())) for s in SEEDS]
    for condition, split in runs[0]:
        banks = [run[condition, split] for run in runs]
        n = 500 if split == "id" else 200
        assert all(len(b) == n for b in banks)
        for triplet in zip(*banks):
            assert len({(b["episode"], b["flat"]) for b in triplet}) == 1
            assert all(len(b["rows"]) == 128 for b in triplet)
            for b in triplet:
                for budget, methods in b["selected"].items():
                    assert methods["oracle_eig"]["regret"] == 0
                    assert all(
                        r.get("index", 0) < int(budget) and r["regret"] >= 0
                        for r in methods.values()
                    )
                    assert all(
                        abs(r["gain"] - r["oracle"] - r["kl_before"] + r["kl_after"]) < 1e-8
                        for r in b["rows"]
                    )

        def values(rule, budget, metric):
            return np.array(
                [[selection(b, budget, rule)[metric] for b in bank] for bank in banks]
            )

        tests = [(rule, 128, rule, 2) for rule in [raw, corr, "random", "oracle_eig"]]
        tests.extend((corr, k, raw, k) for k in [2, 4, 8, 16, 32, 64, 128])
        tests.extend(
            (rule, 128, other, 128)
            for rule in [raw, corr]
            for other in ["random", "oracle_eig", "blind_20"]
        )
        for a, x, b, y in tests:
            for metric in metrics:
                left, right = values(a, x, metric), values(b, y, metric)
                change = left - right
                rows.append(
                    dict(
                        regime=regime,
                        condition=condition,
                        split=split,
                        contrast=f"{a}@{x} minus {b}@{y}",
                        metric=metric,
                        left=left.mean(),
                        right=right.mean(),
                        seeds=change.mean(1).tolist(),
                        **summary(change),
                    )
                )
    del runs
(base / "paired.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
lines = [
    "# Paired contrasts",
    "",
    "Values are left minus right. Model seeds are 11, 22 and 33. SEs vary one axis at a time. Angle is in degrees, sigma in cm and support distance is dimensionless. Remaining metrics are in bits.",
    "",
    "|Training|Bank|Split|Contrast|Metric|Left|Right|Change|Seed SE|Context SE|11|22|33|",
    "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for r in rows:
    nums = [r[k] for k in ["left", "right", "mean", "seed_se", "episode_se"]] + r["seeds"]
    lines.append(
        "|"
        + "|".join(
            [r[k] for k in ["regime", "condition", "split", "contrast", "metric"]]
            + [f"{v:.5f}" for v in nums]
        )
        + "|"
    )
(base / "paired.md").write_text("\n".join(lines) + "\n")
