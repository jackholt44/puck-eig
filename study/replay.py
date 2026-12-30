"""Verify replay against archived selections and fixed-grid results."""

import csv
from pathlib import Path

import numpy as np

from report import read_values, OUT
from evaluate import FIELDS
from puckeig.data import BUDGETS


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


x = read_values("original")
old = rows(Path("results/angle-noise/curves.csv"))
worst = {}
for cell, start in [("familiar", 40), ("precision", 168)]:
    for rule, selector in [("pred_eig", 13), ("pred_eig_consistent", 14)]:
        for n in BUDGETS:
            z = x[:, :3, start : start + n]
            idx = z[..., selector].argmax(2)
            selected = np.take_along_axis(z, idx[:, :, None, None], axis=2)[:, :, 0]
            for key, field in [("gain", "G"), ("predicted", "H999"), ("oracle", "I")]:
                ref = [
                    r
                    for r in old
                    if (r["split"], r["rule"], r["metric"], r["cell"], int(r["budget"]))
                    == ("id", rule, key, cell, n)
                ]
                assert len(ref) == 1
                error = abs(selected[..., FIELDS.index(field)].mean() - float(ref[0]["mean"]))
                worst[key] = max(worst.get(key, 0), error)
print("Largest absolute replay differences", worst)
assert max(worst.values()) < 1e-5
for mode in ("original", "fresh"):
    path = OUT / f"{mode}_means.csv"
    if not path.exists():
        continue
    for r in rows(path):
        if r["rule"] == "no_probe":
            assert float(r["G"]) == 0
        if r["rule"] == "best_gain":
            assert abs(float(r["learner_regret"])) < 1e-9
        if r["rule"] == "oracle":
            assert abs(float(r["oracle_regret"])) < 1e-9
        assert (
            abs(float(r["I"]) + float(r["before_KL"]) - float(r["after_KL"]) - float(r["G"]))
            < 1e-8
        )
    print(mode, "summary checks passed")
