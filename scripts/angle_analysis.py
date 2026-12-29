"""Paired factorial comparisons on the restricted predictors, with original E3 as cell four."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from puckeig.data import BUDGETS
from puckeig.evaluation import selection
from puckeig.factorial import CELLS, OUT, ROOT, candidates
from puckeig.report import summary
from puckeig.train import SEEDS, read_split

DEST = Path("results/angle-noise")
RULES = (
    "pred_eig",
    "pred_eig_consistent",
    "random",
    "oracle_eig",
    "blind_20",
    "most_precise",
    "steepest",
    "pred_variance",
    "pred_entropy",
)
METRICS = (
    "gain",
    "gain_puck",
    "oracle",
    "predicted",
    "consistent",
    "kl_before",
    "kl_after",
    "consistency_kl",
    "regret",
    "angle",
    "sigma",
    "high_angle",
    "low_noise",
    "outside",
)
SPLITS = {"id": slice(0, 500), "held": slice(500, 700)}
EFFECTS = {
    "angle_at_familiar_noise": [-1, 1, 0, 0],
    "precision_at_familiar_angle": [-1, 0, 1, 0],
    "angle_at_extended_noise": [0, 0, -1, 1],
    "precision_at_extended_angle": [0, -1, 0, 1],
    "both_vs_familiar": [-1, 0, 0, 1],
    "interaction": [1, -1, -1, 1],
}


def check(b, cell, i, data):
    assert b["episode"] == i and b["split"] == ("held" if data["held"][i] else "id")
    assert b["condition"] == ("extended" if cell == "both" else cell)
    assert b["flat"] == data["context"][i, 0, 2]
    assert list(map(int, b["selected"])) == list(BUDGETS)
    actual = np.array([(r["angle"], r["sigma"]) for r in b["rows"]])
    np.testing.assert_array_equal(actual, candidates(data["extended"][i], cell))
    for budget in BUDGETS:
        assert selection(b, budget, "oracle_eig")["regret"] == 0
        assert all(0 <= r.get("index", 0) < budget for r in b["selected"][str(budget)].values())
    assert all(
        abs(r["gain"] - r["oracle"] - r["kl_before"] + r["kl_after"]) < 1e-8 for r in b["rows"]
    )


def load():
    data = read_split(Path("data/full"), "evaluation")
    assert np.array_equal(data["held"], np.arange(700) >= 500)
    # cell x seed x episode x selector x budget x metric
    cube = np.full((4, 3, 700, len(RULES), len(BUDGETS), len(METRICS)), np.nan)
    indices = np.full(cube.shape[:-1], -1, dtype=np.int16)

    def store(c, s, i, b):
        check(b, CELLS[c], i, data)
        for m, method in enumerate(RULES):
            for k, n in enumerate(BUDGETS):
                v = selection(b, n, method)
                high = v["angle"] > 15
                low = v["sigma"] < 2
                cube[c, s, i, m, k] = [v[key] for key in METRICS[:-3]] + [
                    high,
                    low,
                    high or low,
                ]
                indices[c, s, i, m, k] = v["index"]

    for s, seed in enumerate(SEEDS):
        doc = json.loads(Path(f"results/e3-restricted-{seed}.json").read_text())
        assert doc["seeds"] == [seed] and doc["limit"] is None and len(doc["records"]) == 700
        assert doc["meta"]["manifest"] == json.loads(
            Path("data/full/manifest.json").read_text()
        )
        for i, b in enumerate(doc["records"]):
            store(3, s, i, b)
        del doc
    for c, cell in enumerate(CELLS[:-1]):
        for i in range(700):
            (banks,) = json.loads((OUT / f"{cell}-{i}.json").read_text())
            for s, seed in enumerate(SEEDS):
                store(c, s, i, banks[f"restricted-{seed}"])
    assert np.isfinite(cube).all()
    assert (indices >= 0).all()
    for m in ["random", "steepest", "most_precise"]:
        x = indices[:, :, :, RULES.index(m)]
        assert (x == x[0, 0]).all()
    assert np.ptp(cube[..., METRICS.index("kl_before")], axis=(0, 3, 4)).max() < 1e-8
    assert (
        cube[0, ..., -1].max() == 0
        and cube[1, ..., -2].max() == 0
        and cube[2, ..., -3].max() == 0
    )
    return cube, indices


def write_table(name, rows):
    with (DEST / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def row(x, **keys):
    return dict(**keys, **summary(x), **{f"seed_{s}": v for s, v in zip(SEEDS, x.mean(1))})


def report(cube):
    curves = []
    effects = []
    for split, subset in SPLITS.items():
        for m, rule in enumerate(RULES):
            for j, metric in enumerate(METRICS):
                values = cube[:, :, subset, m, :, j]
                keys = dict(split=split, rule=rule, metric=metric)
                for c, cell in enumerate(CELLS):
                    for k, n in enumerate(BUDGETS):
                        curves.append(row(values[c, :, :, k], **keys, cell=cell, budget=n))
                for label, x in [
                    ("128-2", values[:, :, :, -1] - values[:, :, :, 0]),
                    ("128", values[:, :, :, -1]),
                ]:
                    for c, cell in enumerate(CELLS):
                        effects.append(row(x[c], **keys, budget=label, contrast=cell))
                    for name, coeff in EFFECTS.items():
                        estimate = np.einsum("i,ijk->jk", coeff, x)
                        effects.append(row(estimate, **keys, budget=label, contrast=name))
        for c, cell in enumerate(CELLS):
            for j, metric in enumerate(METRICS):
                diff = cube[c, :, subset, 1, -1, j] - cube[c, :, subset, 0, -1, j]
                effects.append(
                    row(
                        diff,
                        split=split,
                        rule="corrected_minus_original",
                        metric=metric,
                        budget="128",
                        contrast=cell,
                    )
                )
    write_table("curves.csv", curves)
    write_table("contrasts.csv", effects)
    return effects


def save_rates(cube):
    records = []
    for split, subset in SPLITS.items():
        for c, cell in enumerate(CELLS):
            for k, n in enumerate(BUDGETS):
                data = cube[c, :, subset, RULES.index("pred_eig"), k]
                negative = data[:, :, METRICS.index("gain")] < 0
                low = data[:, :, METRICS.index("sigma")] < 2
                high = data[:, :, METRICS.index("angle")] > 15
                for metric, indicator in [
                    ("negative_gain", negative),
                    ("low_noise_negative", low & negative),
                    ("outside", low | high),
                    ("low_noise", low),
                ]:
                    records.append(
                        row(indicator, split=split, cell=cell, budget=n, metric=metric)
                    )
    write_table("selection_rates.csv", records)


def main():
    manifest = json.loads(Path("results/manifest.json").read_text())["sha256"]
    for seed in SEEDS:
        weight = ROOT / f"mono-restricted-400-{seed}.pt"
        assert hashlib.sha256(weight.read_bytes()).hexdigest() == manifest[str(weight)]
    cube, indices = load()
    report(cube)
    save_rates(cube)
    print("Four banks verified. All 700 contexts, three fits and seven budgets present.")
    np.save(Path("checkpoints") / "angle-choice-indices.npy", indices)
    np.save(Path("checkpoints") / "angle-metrics.npy", cube)


if __name__ == "__main__":
    main()
