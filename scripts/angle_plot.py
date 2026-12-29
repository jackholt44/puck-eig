"""Draw the factorial comparison from the recorded tables."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path("results/angle-noise")
with (root / "curves.csv").open() as f:
    curves = {
        (r["split"], r["rule"], r["metric"], r["cell"], int(r["budget"])): r
        for r in csv.DictReader(f)
    }
navy = "#132e47"
grey = "#465e72"
budgets = [2, 4, 8, 16, 32, 64, 128]
styles = [
    ("familiar", "Familiar ranges", "#00745D", "o"),
    ("angle", "Wider angles", "#2467AD", "s"),
    ("precision", "Higher precision", "#BF400B", "^"),
    ("both", "Both extensions", "#7B4C99", "D"),
]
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
for split, desc in [("id", "500 in-distribution contexts"), ("held", "200 held-out contexts")]:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), sharex=True)
    fig.subplots_adjust(
        top=0.785, bottom=0.16, left=0.083, right=0.96, wspace=0.20, hspace=0.34
    )
    fig.text(
        0.055,
        0.936,
        "Which probe options change the value of search?",
        weight="bold",
        fontsize=18,
    )
    fig.text(
        0.055,
        0.897,
        "Restricted training   /   " + desc + "   /   Three independently initialised models",
        color=grey,
        fontsize=11,
    )
    handles = [Line2D([0], [0], marker=m, color=c, lw=2, ms=5) for _, _, c, m in styles]
    fig.legend(
        handles,
        [s[1] for s in styles],
        loc="upper left",
        bbox_to_anchor=(0.045, 0.883),
        ncol=4,
        frameon=False,
        columnspacing=2,
    )
    for ax, (name, rule, metric) in zip(
        axes.flat,
        [
            ("A   Predicted gain", "pred_eig", "predicted"),
            ("B   Realised gain", "pred_eig", "gain"),
            ("C   Error after the probe (KL)", "pred_eig", "kl_after"),
            ("D   Realised gain with corrected selection", "pred_eig_consistent", "gain"),
        ],
    ):
        ax.set_title(name, loc="left", weight="bold", color=navy, fontsize=11, pad=8)
        ax.set_xticks(range(7), budgets)
        ax.tick_params(length=0, pad=5, labelbottom=True)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5ebf0")
        ax.set_ylabel("Bits")
        if metric == "gain":
            ax.axhline(0, color="#8194a3", lw=0.9)
        for cell, _, color, marker in styles:
            data = [curves[split, rule, metric, cell, n] for n in budgets]
            y, e = [np.array([float(r[k]) for r in data]) for k in ["mean", "seed_se"]]
            ax.plot(range(7), y, color=color, lw=2, marker=marker, ms=4.5)
            ax.fill_between(range(7), y - e, y + e, color=color, alpha=0.1, linewidth=0)
    lo = min(ax.get_ylim()[0] for ax in axes[:, 1])
    hi = max(ax.get_ylim()[1] for ax in axes[:, 1])
    for ax in axes[:, 1]:
        ax.set_ylim(lo, hi)
    fig.text(0.5, 0.098, "Number of candidate probes", ha="center", weight="bold")
    fig.text(
        0.055,
        0.05,
        "Training covered 0–15° and 2–5 cm sensor noise. Search could extend angles to 35° or lower noise to 0.5 cm, or both.",
        fontsize=9,
        color=grey,
    )
    fig.text(
        0.055,
        0.027,
        "Bands show ±1 seed SE. Panels A–C use the original selector. Realised gain averages over pucks consistent with the first reading.",
        fontsize=9,
        color=grey,
    )
    fig.savefig(root / f"{split}.png", dpi=170)
    plt.close(fig)
