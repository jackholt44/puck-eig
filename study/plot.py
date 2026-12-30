"""Generate the two study figures from tables only."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("results/exposure")
COLORS = ["#15486b", "#bb4728", "#177662", "#785194"]


def table(name):
    with (OUT / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if r["split"] == "id"]


def style(ax):
    ax.grid(axis="y", color="#e4e9ef")
    ax.set_axisbelow(True)
    ax.axhline(0, color="#6a747d", linewidth=0.9)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=6)


def main():
    angles = [0, 2, 5, 10, 15]
    fixed = table("original_fixed")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained")
    for ax, reg in zip(axes, ["restricted", "full"]):
        style(ax)
        for k, (field, label, sd) in enumerate(
            [
                ("I", "Oracle information", 0.5),
                ("H", "Predicted gain", 0.5),
                ("G", "Actual gain", 0.5),
                ("G", "Actual gain", 2),
            ]
        ):
            values = [
                np.mean(
                    [
                        float(r[field])
                        for r in fixed
                        if reg in r["model"]
                        and float(r["angle"]) == t
                        and float(r["sigma"]) == sd
                    ]
                )
                for t in angles
            ]
            ax.plot(
                angles,
                values,
                "o--" if sd == 2 else "o-",
                color=COLORS[k],
                label=f"{label}, {sd:g} cm",
                ms=5,
                lw=2,
            )
        ax.set(
            xticks=angles, xlabel="Second push angle (degrees)", title=reg.title() + " training"
        )
    axes[0].set_ylabel("Bits per target reading")
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle("Fixed probes after one flat reading", weight="bold", fontsize=16)
    fig.savefig(OUT / "fixed.png", dpi=170)
    plt.close(fig)
    curves = table("fresh_means")
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 7), sharex=True, sharey=True, layout="constrained"
    )
    for ax, arm, label in zip(
        axes.flat,
        "ABCD",
        ["Restricted", "Precise observations", "Precise queries", "Both exposures"],
    ):
        style(ax)
        for k, (rule, name) in enumerate(
            zip(["H", "EMI", "KL", "uniform"], ["Entropy", "EMI", "Expected KL", "Uniform"])
        ):
            rows = [
                r
                for r in curves
                if r["arm"] == arm and r["cell"] == "precision" and r["rule"] == rule
            ]
            ax.plot(
                [int(r["n"]) for r in rows],
                [float(r["G"]) for r in rows],
                ["o-", "s-", "^--", ":"][k],
                color=COLORS[k],
                ms=4,
                label=name,
                lw=2,
            )
        ax.set_xscale("log", base=2)
        ticks = [2, 4, 8, 16, 32, 64, 128]
        ax.set_xticks(ticks, labels=ticks)
        ax.set_title(f"{arm}  ·  {label}", loc="left", weight="bold")
    axes[0, 0].legend(frameon=False, ncol=2, fontsize=9)
    fig.suptitle("Searching probes with 0.5–5 cm sensor noise", fontsize=16, weight="bold")
    fig.supxlabel("Number of candidate probes")
    fig.supylabel("Expected gain (bits)")
    fig.savefig(OUT / "search.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
