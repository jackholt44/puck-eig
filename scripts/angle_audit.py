"""Check recorded decomposition, cross-cell contrasts and the original E3 endpoints."""

import csv
import json
from pathlib import Path

import numpy as np

root = Path("results/angle-noise")


def read(name):
    with (root / name).open() as stream:
        return list(csv.DictReader(stream))


curves = {
    (r["split"], r["rule"], r["cell"], r["metric"], int(r["budget"])): float(r["mean"])
    for r in read("curves.csv")
}
effects = {
    (r["split"], r["rule"], r["contrast"], r["metric"], r["budget"]): float(r["mean"])
    for r in read("contrasts.csv")
}
original = json.loads(Path("results/e3-restricted/summary.json").read_text())["summaries"]
count = 0
for r in original:
    key = (r["split"], r["method"], "both", r["metric"], int(r.get("budget", 0)))
    if key in curves:
        np.testing.assert_allclose(curves[key], r["mean"], atol=1e-10, rtol=0)
        count += 1
assert count == 2 * 9 * 7 * 9
for (split, rule, cell, metric, budget), effect in effects.items():
    if metric == "gain":

        def value(m):
            return effects[split, rule, cell, m, budget]

        assert abs(effect - value("oracle") - value("kl_before") + value("kl_after")) < 1e-8
    if cell == "interaction":

        def change(side):
            return effects[split, rule, side, metric, budget]

        assert (
            abs(
                effect
                - change("precision_at_extended_angle")
                + change("precision_at_familiar_angle")
            )
            < 1e-8
        )
    if budget == "128-2" and cell in ("familiar", "angle", "precision", "both"):
        assert (
            abs(
                effect
                - curves[split, rule, cell, metric, 128]
                + curves[split, rule, cell, metric, 2]
            )
            < 1e-9
        )
for r in read("boundary.csv"):
    if (
        r["cell"] == "precision"
        and r["metric"] == "angle"
        or r["cell"] == "angle"
        and r["metric"] == "sigma"
    ):
        assert abs(float(r["mean"])) < 1e-12
    np.testing.assert_allclose(
        float(r["selected"]),
        curves[r["split"], "pred_eig", r["cell"], r["metric"], 128],
        rtol=0,
        atol=1e-10,
    )
print(
    "Verified",
    count,
    "original E3 means and all recorded decomposition, range and boundary comparisons.",
)
