"""Overview of search performance and the accounting identity from summary JSON."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path("results")
navy = "#142c43"
teal = "#057865"
orange = "#b7471d"
grey = "#637589"
blue = "#256ba2"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.edgecolor": "#bac7d1",
        "xtick.color": grey,
        "ytick.color": grey,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "font.family": "DejaVu Sans",
    }
)
N = [2, 4, 8, 16, 32, 64, 128]


def read(regime):
    rows = json.loads((root / f"e3-{regime}" / "summary.json").read_text())["summaries"]
    return {
        (r["condition"], r["split"], r["method"], r["metric"], int(r["budget"])): r
        for r in rows
        if "budget" in r
    }


def curve(ax, records, bank, split, rule, key, color, ls="-"):
    records = [records[bank, split, rule, key, n] for n in N]
    y = np.array([r["mean"] for r in records])
    err = np.array([r["seed_se"] for r in records])
    ax.plot(range(7), y, ls, color=color, linewidth=2, marker="o", ms=3.6)
    ax.fill_between(range(7), y - err, y + err, color=color, alpha=0.11, linewidth=0)


def style(ax):
    ax.axhline(0, color="#8fa5b4", lw=0.9)
    ax.set_xticks(range(7), N)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e6edf1")
    ax.set_facecolor("white")


def legend(fig, items):
    fig.legend(
        [Line2D([0], [0], color=c, ls=ls, lw=2.5) for c, ls, _ in items],
        [t for _, _, t in items],
        loc="upper left",
        bbox_to_anchor=(0.053, 0.90),
        ncol=4,
        frameon=False,
        handlelength=2,
        columnspacing=2.2,
    )


data = {k: read(k) for k in ("full", "restricted")}
fig, axes = plt.subplots(2, 3, figsize=(12, 7.3), sharey=True)
fig.subplots_adjust(left=0.083, right=0.98, top=0.76, bottom=0.15, wspace=0.16, hspace=0.39)
fig.text(
    0.06,
    0.935,
    "How much does a larger search improve target prediction?",
    fontsize=18,
    weight="bold",
)
legend(
    fig,
    [
        (orange, "-", "Original selection"),
        (teal, "-", "Consistency correction"),
        (grey, "--", "Random selection"),
        (blue, ":", "Oracle selection"),
    ],
)
for j, (regime, bank, title) in enumerate(
    [
        ("full", "within", "Full training · within range"),
        ("full", "extended", "Full training · extended range"),
        ("restricted", "extended", "Restricted · extended range"),
    ]
):
    for i, split in enumerate(["id", "held"]):
        ax = axes[i, j]
        style(ax)
        for rule, color, ls in [
            ("random", grey, "--"),
            ("oracle_eig", blue, ":"),
            ("pred_eig", orange, "-"),
            ("pred_eig_consistent", teal, "-"),
        ]:
            curve(ax, data[regime], bank, split, rule, "gain", color, ls)
        if i == 0:
            ax.set_title(title, fontsize=11, fontweight="bold", pad=12, color=navy)
        if j == 0:
            ax.set_ylabel(
                ("In-distribution" if not i else "Held-out") + "\nGain (bits)", labelpad=8
            )
fig.text(0.5, 0.074, "Number of candidate probes", ha="center", weight="bold")
fig.text(
    0.06,
    0.025,
    "Posterior-averaged log-score improvement. Bands show ±1 training-seed SE across three fits. Zero corresponds to taking no probe.",
    fontsize=9,
    color=grey,
)
fig.savefig(root / "search.png", dpi=175)
plt.close(fig)
fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True)
fig.subplots_adjust(left=0.065, right=0.98, top=0.68, bottom=0.22, wspace=0.15)
fig.text(0.055, 0.91, "Where does the available information go?", fontsize=18, weight="bold")
legend(
    fig,
    [
        (blue, "-", "Oracle information"),
        (grey, "--", "Predicted gain"),
        (teal, "-", "Realised gain"),
        (orange, "-", "Post-probe KL"),
    ],
)
for ax, (regime, bank, title) in zip(
    axes,
    [
        ("full", "within", "Full · within"),
        ("full", "extended", "Full · extended"),
        ("restricted", "extended", "Restricted · extended"),
    ],
):
    style(ax)
    ax.set_title(title, weight="bold", fontsize=11, pad=9, color=navy)
    for key, color, ls in [
        ("oracle", blue, "-"),
        ("predicted", grey, "--"),
        ("gain", teal, "-"),
        ("kl_after", orange, "-"),
    ]:
        curve(ax, data[regime], bank, "id", "pred_eig", key, color, ls)
axes[0].set_ylabel("Bits")
fig.text(0.5, 0.10, "Number of candidate probes", ha="center", weight="bold")
fig.text(
    0.055,
    0.025,
    "Original selection rule on 500 in-distribution contexts. Bands show ±1 training-seed SE. Realised gain = oracle information + pre-probe KL − post-probe KL.",
    fontsize=9,
    color=grey,
)
fig.savefig(root / "decomposition.png", dpi=175)
