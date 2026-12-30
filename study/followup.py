"""Crossed contrasts and fixed-action precision accounting from stored fit means."""

import csv
import numpy as np
from report import OUT, write
from train_exposure import DATA, FITS, ARMS


def crossed(values):
    assert values.shape == (len(DATA), len(FITS))
    d, s = values.mean(1), values.mean(0)
    return dict(
        mean=values.mean(),
        data_se=d.std(ddof=1) / np.sqrt(len(d)),
        fit_se=s.std(ddof=1) / np.sqrt(len(s)),
        positive=int((values > 0).sum()),
        **{f"d{i}": v for i, v in zip(DATA, d)},
        **{f"s{i}": v for i, v in zip(FITS, s)},
        **{f"d{i}_s{j}": values[k, col] for k, i in enumerate(DATA) for col, j in enumerate(FITS)},
    )


def table(file):
    with (OUT / (file + ".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    fixed = {
        (r["split"], r["model"], float(r["angle"]), float(r["sigma"])): r
        for r in table("fresh_fixed")
    }
    for r in table("forecast"):
        fixed[r["split"], r["model"], float(r["angle"]), float(r["sigma"])]["probe_KL"] = r[
            "probe_KL"
        ]
    estimates = table("fresh_estimates")
    contrasts = []
    residual = []
    for split in ["id", "held"]:

        def record(metric, values):
            a, b, c, d = values
            for label, v in [
                ("B-A", b - a),
                ("C-A", c - a),
                ("D-B", d - b),
                ("D-A", d - a),
                ("interaction", d - b - c + a),
            ]:
                contrasts.append(dict(split=split, metric=metric, contrast=label, **crossed(v)))

        names = [f"{d}-{a}-{s}" for a in ARMS for d in DATA for s in FITS]
        for metric in sorted(set(r["metric"] for r in estimates)):
            by_name = {
                r["model"]: float(r["value"])
                for r in estimates
                if r["split"] == split and r["metric"] == metric
            }
            record(metric, np.array([by_name[name] for name in names]).reshape(4, 3, 3))
        for sigma in [0.5, 1, 1.5, 2, 3, 5, 6.5, 8]:
            forecasts = []
            for angle in [0, 2, 5, 10, 15]:

                def measure(key, noise):
                    return np.array(
                        [float(fixed[split, n, angle, noise][key]) for n in names]
                    ).reshape(4, 3, 3)

                probe = measure("probe_KL", sigma)
                forecasts.append(probe)
                record(f"forecast_{sigma:g}cm_{angle}deg", probe)
                delta = {k: measure(k, sigma) - measure(k, 2) for k in ["G", "I", "after_KL"]}
                np.testing.assert_allclose(
                    delta["G"], delta["I"] - delta["after_KL"], atol=1e-8
                )
                for k, arm in enumerate(ARMS):
                    residual.append(
                        dict(
                            split=split,
                            arm=arm,
                            angle=angle,
                            sigma=sigma,
                            probe_KL=probe[k].mean(),
                            after_KL=measure("after_KL", sigma)[k].mean(),
                            gain=measure("G", sigma)[k].mean(),
                            **{"delta_" + key: v[k].mean() for key, v in delta.items()},
                        )
                    )
            record(f"forecast_{sigma:g}cm", np.mean(forecasts, axis=0))
    for r in table("fresh_paired"):
        v = next(
            t for t in contrasts if all(t[k] == r[k] for k in ("split", "metric", "contrast"))
        )
        for key in ["mean", "data_se", "d4101", "d4102", "d4103"]:
            np.testing.assert_allclose(v[key], float(r[key]), atol=1e-10)
    write("crossed.csv", contrasts)
    write("precision.csv", residual)


if __name__ == "__main__":
    main()
