"""Diagnostic plots from saved JSON alone. No fitting, inference or simulation."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .evaluation import selection
from .experiments.e2_crossover import difference
from .report import groups, validate_runs

LABELS = {
    "oracle": "Full oracle",
    "oracle_train": "Train oracle",
    "predicted": "Predicted",
    "consistent": "Consistent",
    "gain": "Realised",
    "gain_puck": "Fixed puck",
    "gain_partner": "Partner",
    "consistency_kl": "Consistency KL",
}


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def line(ax, x, values, label):
    """Shade seed SE only when independent replications exist."""
    y = np.array(values)
    mean = y.mean(0)
    (artist,) = ax.plot(x, mean, label=label)
    if len(y) > 1:
        err = y.std(0, ddof=1) / np.sqrt(len(y))
        ax.fill_between(x, mean - err, mean + err, color=artist.get_color(), alpha=0.15)


def overlays(runs, out):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, items in zip(axes.flat, zip(*(r["overlays"] for r in runs), strict=True)):
        first = items[0]
        ax.set_title(first["split"] + (" + probe" if first.get("extra") else ""))
        for name in ("model", "oracle", "oracle_train", "oracle_full"):
            if name in first:
                k = len(first[name])
                line(ax, (np.arange(k) + 0.5) * 100 / k, [v[name] for v in items], name)
        ax.set(xlabel="Distance (cm)", ylabel="Bin probability")
        ax.legend(fontsize=8)
    save(fig, out, "F1")


def calibration(banks, out, name):
    # Show the first fixed episode, keeping the example independent of results.
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, sigma in zip(axes.flat, (1, 2, 3, 5)):
        subset = [[r for r in bank[0]["rows"] if r["sigma"] == sigma] for bank in banks]
        for metric in (
            "oracle",
            "predicted",
            "consistent",
            "gain",
            "gain_puck",
            "gain_partner",
        ):
            if metric in subset[0][0]:
                line(
                    ax,
                    [r["angle"] for r in subset[0]],
                    [[r[metric] for r in rows] for rows in subset],
                    LABELS[metric],
                )
        ax.set(title=f"Noise {sigma} cm", xlabel="Angle (degrees)", ylabel="Bits")
        ax.legend(fontsize=8)
    save(fig, out, "F2-" + name)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    rows = [r for bank in banks for b in bank for r in b["rows"]]
    for ax, (x, y) in zip(axes, [("oracle", "predicted"), ("predicted", "gain")]):
        ax.scatter([r[x] for r in rows], [r[y] for r in rows], alpha=0.1, s=3)
        ax.axline((0, 0), slope=1, color="grey", ls="--")
        ax.set(xlabel=LABELS[x] + " (bits)", ylabel=LABELS[y] + " (bits)")
    save(fig, out, "F2-scatter-" + name)


def crossover(banks, out, name):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = [b["flat"] for b in banks[0]]
    ax.axhline(0, color="grey", lw=0.8)
    if name.startswith("primary"):
        ax.axvspan(62, 63, alpha=0.1, color="grey")
    for metric in ("oracle", "oracle_train", "predicted", "consistent", "gain"):
        line(ax, x, [[difference(b, metric) for b in bank] for bank in banks], LABELS[metric])
    ax.set(xlabel="Flat observation (cm)", ylabel="A minus B (bits)")
    ax.legend(fontsize=8)
    save(fig, out, "F3-" + name)


def search(banks, out, name):
    budgets = list(map(int, banks[0][0]["selected"]))
    for method in ("pred_eig", "pred_eig_consistent"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, metrics in zip(axes, [("oracle", "predicted", "gain"), ("consistency_kl",)]):
            for key in (*metrics, "random"):
                rule = "random" if key == "random" else method
                metric = metrics[-1] if key == "random" else key
                values = [
                    [np.mean([selection(b, n, rule)[metric] for b in bank]) for n in budgets]
                    for bank in banks
                ]
                line(
                    ax,
                    budgets,
                    values,
                    ("Random " if rule == "random" else "") + LABELS[metric],
                )
            ax.set(xlabel="Candidate count", ylabel="Bits")
            ax.set_xscale("log", base=2)
            ax.legend(fontsize=8)
        save(fig, out, f"F4-F5-{name}-{method}")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    all_rows = [r for bank in banks for b in bank for r in b["rows"]]
    chosen = [selection(b, n, "pred_eig") for bank in banks for b in bank for n in budgets]
    for ax, rows, x, label in [
        (axes[0], all_rows, "consistency_kl", "Consistency KL (bits)"),
        (axes[1], chosen, "distance", "Chosen distance outside support"),
    ]:
        ax.scatter(
            [r[x] for r in rows], [r["predicted"] - r["gain"] for r in rows], s=4, alpha=0.15
        )
        ax.set(xlabel=label, ylabel="Predicted minus realised (bits)")
    save(fig, out, "F5-gap-" + name)


def plot(runs, out):
    validate_runs(runs)
    out.mkdir(parents=True, exist_ok=True)
    stage = runs[0]["stage"]
    if stage == "e0":
        return overlays(runs, out)
    replicas = [groups(run) for run in runs]
    for condition, split in replicas[0]:
        banks = [g[condition, split] for g in replicas]
        name = condition + "-" + split
        if stage == "e1":
            calibration(banks, out, name)
        elif stage == "e2" and split == "sweep":
            crossover(banks, out, name)
        elif stage == "e3":
            search(banks, out, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    plot([json.loads(p.read_text()) for p in args.runs], args.output)
