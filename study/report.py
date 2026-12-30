"""Paired estimates. One row per fit before aggregation over initialization and dataset."""

import csv
from pathlib import Path
import sys

import numpy as np
from evaluate import ROOT, NAMES, OLD, GRID, FIELDS, menu, read, read_split
from puckeig.data import BUDGETS
from puckeig.train import load

OUT = Path("results/exposure")
OUT.mkdir(exist_ok=True, parents=True)


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_values(mode):
    return np.stack(
        [np.load(ROOT / mode / f"{i}.npy") for i in range(700 if mode == "fresh" else 500)]
    )


def summary(mode):
    fresh = mode == "fresh"
    x = read_values(mode)
    names = NAMES if fresh else OLD
    data = read("fresh") if fresh else read_split(Path("data/full"), "evaluation")
    actions = np.stack([menu(data, i) for i in range(len(x))])
    assert np.allclose(x[:, :, :, 9], x[:, :, :1, 9], atol=1e-8)
    assert x[..., 2].min() >= -1e-9 and x[..., 1].min() >= -1e-9
    assert np.allclose(x[..., 7], x[..., 6] + x[..., 9] - x[..., 10])
    if fresh:
        history = []
        for name in names:
            _, meta = load(ROOT / (name + ".pt"))
            v = [r["validation"] for r in meta["history"]]
            history.append(
                dict(
                    model=name,
                    epochs=len(v),
                    best_epoch=np.argmin(v) + 1,
                    best_validation=min(v),
                )
            )
        write("training.csv", history)
    # Blind, exact fixed controls chosen by mean oracle MI on original development grid.
    dev = read_values("original")[:, 0, :40, 6].mean(0) if fresh else x[:, 0, :40, 6].mean(0)
    curves, fixed, estimates, paired, aggregate = [], [], [], [], []
    groups = "ABCD" if fresh else ("restricted", "full")
    for split, sl in [("id", slice(0, 500)), ("held", slice(500, 700))][: 2 if fresh else 1]:
        y = x[sl]
        nfit = len(names)
        baselines = {}
        for j, (angle, sigma) in enumerate(GRID):
            for f, name in enumerate(names):
                fixed.append(
                    dict(
                        split=split,
                        model=name,
                        angle=angle,
                        sigma=sigma,
                        **dict(zip(FIELDS, y[:, f, j].mean(0))),
                    )
                )
        for cell, start, minimum in [("familiar", 40, 2), ("precision", 168, 0.5)]:
            allowed = (GRID[:, 1] >= minimum) & (GRID[:, 1] <= 5)
            blind = np.argmax(np.where(allowed, dev, -np.inf))
            for n in BUDGETS:
                z = y[:, :, start : start + n]
                a = actions[sl, start : start + n]
                ok = a[..., 1] >= 2
                empty = ~ok.any(1)
                methods = {k: z[..., j].argmax(2) for j, k in enumerate(FIELDS[:4])}
                methods.update(
                    filtered=np.where(ok[:, None], z[..., 0], -np.inf).argmax(2),
                    nearest20=np.broadcast_to(a[:, None, :, 0].argmax(2), z.shape[:2]),
                    oracle=z[..., 6].argmax(2),
                    best_gain=z[..., 7].argmax(2),
                )
                for j, key in enumerate(FIELDS[-3:]):
                    methods[key] = z[..., 13 + j].argmax(2)
                best = z[..., 7].max(2)
                top = z[..., 6].max(2)
                for rule in [*methods, "uniform", "no_probe", "fixed_control"]:
                    idx = methods.get(rule)
                    if idx is not None:
                        v = np.take_along_axis(z, idx[:, :, None, None], axis=2)[:, :, 0]
                        coords = a[np.arange(len(a))[:, None], idx]
                        low = (coords[..., 1] < 2).astype(float)
                        harmful = (v[..., 7] < 0).astype(float)
                    elif rule == "uniform":
                        v = z.mean(2)
                        low = np.broadcast_to((~ok).mean(1)[:, None], best.shape)
                        harmful = (z[..., 7] < 0).mean(2)
                    elif rule == "fixed_control":
                        v = y[:, :, blind]
                        low = np.full(best.shape, float(GRID[blind, 1] < 2))
                        harmful = (v[..., 7] < 0).astype(float)
                    else:
                        v = np.zeros_like(z[:, :, 0])
                        low = np.zeros_like(best)
                        harmful = low.copy()
                    if rule in ("filtered", "no_probe"):
                        mask = empty if rule == "filtered" else np.ones_like(empty)
                        v[mask] = 0
                        v[mask, :, 9] = v[mask, :, 10] = z[mask, :, 0, 9]
                        v[mask, :, 11] = z[mask, :, 0, 11] + z[mask, :, 0, 7]
                        harmful[mask] = low[mask] = 0
                    baselines[cell, n, rule] = v[..., 7]
                    metrics = dict(zip(FIELDS[:12], v[..., :12].mean(0).T))
                    metrics.update(
                        low_noise=low.mean(0),
                        harmful=harmful.mean(0),
                        empty_fraction=np.full(nfit, empty.mean()),
                        oracle_regret=(top - v[..., 6]).mean(0),
                        learner_regret=(best - v[..., 7]).mean(0),
                    )
                    if rule == "fixed_control":
                        metrics["oracle_regret"][:] = metrics["learner_regret"][:] = np.nan
                    for target, ref in [("vs_H", "H"), ("vs_full", rule.removesuffix("999"))]:
                        metrics[target] = (
                            (idx != methods[ref]).mean(0)
                            if rule in (*FIELDS[:4], *FIELDS[-3:])
                            else np.full(nfit, np.nan)
                        )
                    for f, name in enumerate(names):
                        curves.append(
                            dict(
                                split=split,
                                cell=cell,
                                n=n,
                                rule=rule,
                                model=name,
                                **{k: v[f] for k, v in metrics.items()},
                            )
                        )
                    for g, group in enumerate(groups):
                        take = np.arange(nfit) // 3 % len(groups) == g
                        aggregate.append(
                            dict(
                                split=split,
                                cell=cell,
                                n=n,
                                rule=rule,
                                arm=group,
                                **{k: v[take].mean() for k, v in metrics.items()},
                            )
                        )
        delta = y[:, :, :40:8, 7] - y[:, :, 3:40:8, 7]
        measures = dict(
            update=delta.mean(2),
            shallow_minus_steep=delta[:, :, :2].mean(2) - delta[:, :, 3:].mean(2),
            precise_loss=y[:, :, :40:8, 11].mean(2),
            precise_KL=y[:, :, :40:8, 10].mean(2),
            before_loss=y[:, :, 0, 11] + y[:, :, 0, 7],
        )
        for r in ("H", "EMI", "KL", "oracle_weight_H"):

            def diff(cell):
                return baselines[cell, 128, r] - baselines[cell, 2, r]

            measures["search_" + r] = diff("precision") - diff("familiar")
        for metric, v in measures.items():
            for name, value in zip(names, v.mean(0)):
                estimates.append(dict(split=split, model=name, metric=metric, value=value))
            if fresh:
                a, b, c, d = v.reshape(len(v), 3, 4, 3).transpose(2, 0, 1, 3)
                for label, u in [
                    ("B-A", b - a),
                    ("C-A", c - a),
                    ("D-B", d - b),
                    ("D-A", d - a),
                    ("interaction", d - b - c + a),
                ]:
                    datasets = u.mean((0, 2))
                    paired.append(
                        dict(
                            split=split,
                            metric=metric,
                            contrast=label,
                            mean=u.mean(),
                            data_se=datasets.std(ddof=1) / np.sqrt(3),
                            context_se=u.mean((1, 2)).std(ddof=1) / np.sqrt(len(v)),
                            **dict(zip(["d4101", "d4102", "d4103"], datasets)),
                        )
                    )
    for suffix, table in [
        ("curves", curves),
        ("fixed", fixed),
        ("estimates", estimates),
        ("paired", paired),
        ("means", aggregate),
    ]:
        if table:
            write(f"{mode}_{suffix}.csv", table)


if __name__ == "__main__":
    summary(sys.argv[1])
