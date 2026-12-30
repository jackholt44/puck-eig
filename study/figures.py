"""Two compact figures for the research note, using frozen study tables."""

import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from report import OUT
from train_exposure import DATA, FITS


def rows(name):
    with (OUT / name).open() as f:
        return [r for r in csv.DictReader(f) if r["split"] == "id"]


navy = "#142c43"
teal = "#077460"
clay = "#b34024"


def panels():
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3))
    fig.subplots_adjust(left=0.19, right=0.98, wspace=0.18, top=0.79, bottom=0.18)
    for a in ax:
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6, labelsize=11, colors=navy)
        a.set_axisbelow(True)
        a.grid(axis="x", color="#e0e8e8")
    return fig, ax


def main():
    forecast = rows("forecast.csv")
    fixed = rows("fresh_fixed.csv")
    fig, axes = panels()
    for ax, table, field, title, limits in zip(
        axes,
        [forecast, fixed],
        ["probe_KL", "after_KL"],
        ["Probe forecast error", "Target error after the probe"],
        [(-0.23, 0.15), (-0.8, 1.04)],
    ):
        means = {r["model"]: 0.0 for r in table}
        for r in table:
            if float(r["sigma"]) == 0.5:
                means[r["model"]] += float(r[field]) / 5
        ax.axvline(0, color=navy, lw=1)
        for j, (a, b) in enumerate([("B", "A"), ("C", "A"), ("D", "A"), ("C", "B")]):
            vals = [means[f"{d}-{a}-{s}"] - means[f"{d}-{b}-{s}"] for d in DATA for s in FITS]
            color = teal if np.mean(vals) < 0 else clay
            ax.scatter(vals, j + np.linspace(-0.19, 0.19, 9), s=20, color=color, alpha=0.64)
            ax.scatter(
                np.mean(vals),
                j,
                s=65,
                color=navy,
                marker="D",
                edgecolor="white",
                lw=0.7,
                zorder=4,
            )
        ax.set(ylim=(3.55, -0.55), xlim=limits, xlabel="Difference in KL error (bits)")
        ax.set_yticks(range(4), ["B − A", "C − A", "D − A", "C − B"] if ax is axes[0] else [])
        ax.set_title(title, pad=10, color=navy, weight="bold")
    fig.subplots_adjust(left=0.09, wspace=0.24)
    fig.savefig(OUT / "forecast.png", dpi=220)
    plt.close(fig)
    fig, axes = panels()
    data = rows("fresh_curves.csv")
    fig.subplots_adjust(top=0.71)
    fig.suptitle(
        "Restricted training (A)  ·  128 candidate probes",
        fontsize=14,
        weight="bold",
        color=navy,
        y=0.98,
    )
    for ax, cell, title in zip(
        axes,
        ["familiar", "precision"],
        ["Familiar probes  ·  2–5 cm", "Wider choice  ·  0.5–5 cm"],
    ):
        ax.axvline(0, color=navy, lw=0.9)
        for j, rule in enumerate(["H", "KL", "EMI", "uniform", "nearest20"]):
            vals = [
                float(r["G"])
                for r in data
                if r["n"] == "128"
                and r["cell"] == cell
                and "-A-" in r["model"]
                and r["rule"] == rule
            ]
            assert len(vals) == 9
            avg = np.mean(vals)
            color = clay if avg < 0 else teal if j < 3 else "#638399"
            ax.scatter(vals, j + np.linspace(-0.23, 0.23, 9), s=17, color=color, alpha=0.68)
            ax.scatter(
                avg, j, s=60, marker="D", color=navy, edgecolor="white", lw=0.7, zorder=4
            )
        ax.set(
            xlim=(-1.15, 0.83),
            ylim=(4.6, -0.6),
            xticks=[-1, -0.5, 0, 0.5],
            xlabel="Expected gain (bits)",
        )
        ax.set_title(title, pad=9, color=navy, weight="bold")
        ax.set_yticks(
            range(5),
            ["Entropy drop", "Expected KL", "EMI", "Uniform choice", "Largest angle"]
            if ax is axes[0]
            else [],
        )
        assert ax.dataLim.xmin >= -1.15 and ax.dataLim.xmax <= 0.83, ax.dataLim
    fig.savefig(OUT / "menus.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
