"""Read saved runs only. Supply matched replicas of ONE condition per report."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .evaluation import selection
from .experiments.e1_calibration import regression
from .experiments.e2_crossover import crossings, difference

METRICS = (
    "oracle",
    "oracle_train",
    "predicted",
    "consistent",
    "consistency_kl",
    "gain",
    "gain_puck",
    "gain_partner",
    "kl_before",
    "kl_after",
    "regret",
    "distance",
)


def se(x):
    """One observation provides no estimate of sampling variation."""
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None


def summary(matrix, sweep=False):
    """Rows = independent training seeds, columns = matched episodes.

    Average across episodes before estimating seed SE. Average paired seeds
    per episode before estimating episode SE. Neither axis counts candidates
    or ensemble members as independent samples. A fixed grid has no episode SE.
    """
    x = np.asarray(matrix)
    return dict(
        mean=float(x.mean()),
        seed_se=se(x.mean(1)),
        episode_se=None if sweep else se(x.mean(0)),
        episodes=x.shape[1],
    )


def validate_runs(runs):
    first = runs[0]
    seen = set()
    for run in runs:
        for key in ("stage", "limit"):
            if run[key] != first[key]:
                raise ValueError(f"Mixed {key} in report")
        if any(run["meta"][k] != v for k, v in first["meta"].items() if k != "seed"):
            raise ValueError("Use the same data, architecture, regime and training settings")
        if seen.intersection(run["seeds"]) or len(run["seeds"]) != len(first["seeds"]):
            raise ValueError("Use disjoint replications with equal ensemble sizes")
        seen.update(run["seeds"])


def groups(run):
    result = defaultdict(list)
    for r in run["records"]:
        result[(r["condition"], r["split"])].append(r)
    return result


def describe(runs):
    validate_runs(runs)
    if runs[0]["stage"] == "e0":
        rows = []
        for metrics in zip(*(r["metrics"] for r in runs), strict=True):
            first = metrics[0]
            for key in ("nll", "ece"):
                data = [np.atleast_1d(m[key]) for m in metrics]
                rows.append(
                    dict(
                        condition="after" if first["extra"] else "before",
                        split=first["split"],
                        method=first["predictor"],
                        metric=key,
                        **summary(data),
                    )
                )
        return rows, []

    replicas = [groups(r) for r in runs]
    rows, diagnostics = [], []
    for key in replicas[0]:
        banks = [g[key] for g in replicas]
        condition, split = key
        ids = [[(r["episode"], r["flat"]) for r in bank] for bank in banks]
        if any(order != ids[0] for order in ids):
            raise ValueError("Unpaired episodes")
        for seed, bank in zip((r["seeds"] for r in runs), banks):
            all_rows = [row for b in bank for row in b["rows"]]
            info = dict(condition=condition, split=split, seeds=seed)
            for b in bank:
                for r in b["rows"]:
                    if "mc_gain" in r:
                        diagnostics.append(
                            info
                            | dict(
                                episode=b["episode"],
                                exact=r["gain"],
                                mc=r["mc_gain"],
                                mc_se=r["mc_se"],
                                draws=r["mc_n"],
                            )
                        )
            if condition == "grid":
                diagnostics.append(
                    info
                    | dict(
                        predicted_vs_oracle=regression(all_rows, "oracle", "predicted"),
                        gain_vs_predicted=regression(all_rows, "predicted", "gain"),
                        worst_blind_regret=max(
                            selection(b, 36, "blind_20")["regret"] for b in bank
                        ),
                    )
                )
            if split == "sweep":
                x = [b["flat"] for b in bank]
                zeros = {
                    m: crossings(x, [difference(b, m) for b in bank])
                    for m in ("oracle", "oracle_train", "predicted", "consistent", "gain")
                }
                diagnostics.append(info | dict(crossings=zeros))
        # Average over the correlated candidates within each episode first.
        # This also supports paired comparisons of bin widths or architectures.
        for metric in ("absolute_error", "consistency_kl"):
            matrix = []
            for bank in banks:
                per_episode = []
                for b in bank:
                    scores = [
                        abs(r["predicted"] - r["oracle"])
                        if metric == "absolute_error"
                        else r[metric]
                        for r in b["rows"]
                    ]
                    per_episode.append(np.mean(scores))
                matrix.append(per_episode)
            rows.append(
                dict(
                    condition=condition,
                    split=split,
                    method="all_candidates",
                    metric=metric,
                    **summary(matrix, split == "sweep"),
                )
            )
        for n, methods in banks[0][0]["selected"].items():
            for method in methods:
                values = [[selection(b, n, method) for b in bank] for bank in banks]
                for metric in METRICS:
                    if metric not in values[0][0]:
                        continue
                    matrix = [[v[metric] for v in row] for row in values]
                    rows.append(
                        dict(
                            condition=condition,
                            split=split,
                            budget=n,
                            method=method,
                            metric=metric,
                            **summary(matrix, split == "sweep"),
                        )
                    )
    return rows, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    runs = [json.loads(p.read_text()) for p in args.runs]
    rows, diagnostics = describe(runs)
    args.output.mkdir(parents=True, exist_ok=True)
    doc = dict(inputs=[str(p) for p in args.runs], summaries=rows, diagnostics=diagnostics)
    (args.output / "summary.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
    lines = [
        "# " + runs[0]["stage"].upper(),
        "",
        "SE columns use independent seeds and paired contexts respectively. "
        "A dash means unavailable. Information quantities are in bits.",
        "",
        "|Condition|Split|N|Method|Metric|Mean|Seed SE|Episode SE|",
        "|---|---|---:|---|---|---:|---:|---:|",
    ]
    for row in rows:
        cells = [row.get(k, "–") for k in ("condition", "split", "budget", "method", "metric")]
        cells += [
            "–" if row[k] is None else f"{row[k]:.6f}"
            for k in ("mean", "seed_se", "episode_se")
        ]
        lines.append("|" + "|".join(cells) + "|")
    (args.output / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
