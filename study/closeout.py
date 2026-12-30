"""Post-hoc checks using only saved predictions, gains and candidate coordinates."""

import numpy as np
from evaluate import ROOT, NAMES, FIELDS, GRID, read, menu
from followup import crossed, table
from report import write


def paired():
    fixed = table("fresh_fixed")
    forecast = table("forecast")
    rows = []
    for split in ("id", "held"):
        for label, angles in [
            ("all", [0, 2, 5, 10, 15]),
            ("uphill", [2, 5, 10, 15]),
            ("steep", [5, 10, 15]),
        ]:

            def grid(source, field, sigma):
                values = {n: [] for n in NAMES}
                for r in source:
                    if (
                        r["split"] == split
                        and float(r["angle"]) in angles
                        and float(r["sigma"]) == sigma
                    ):
                        values[r["model"]].append(float(r[field]))
                return (
                    np.array([values[n] for n in NAMES])
                    .reshape(3, 4, 3, len(angles))
                    .mean(-1)
                    .transpose(1, 0, 2)
                )

            for s in (0.5, 1, 1.5):
                errors = grid(fixed, "after_KL", s)
                for metric, values in [
                    ("forecast", grid(forecast, "probe_KL", s)),
                    ("after", errors),
                    ("change_in_error", errors - grid(fixed, "after_KL", 2)),
                ]:
                    for contrast, diff in [
                        ("C-B", values[2] - values[1]),
                        ("C-A", values[2] - values[0]),
                        ("D-B", values[3] - values[1]),
                    ]:
                        rows.append(
                            dict(
                                split=split,
                                angles=label,
                                sigma=s,
                                metric=metric,
                                contrast=contrast,
                                **crossed(diff),
                            )
                        )
    write("sensitivity.csv", rows)


def blind():
    data = read("fresh")
    assert not data["held"][:500].any()
    a = np.stack([menu(data, i)[168:] for i in range(500)])
    mi, gain, fixed = [], [], []
    for i in range(500):
        x = np.load(ROOT / "fresh" / f"{i}.npy")
        fixed.append(x[0, :40, FIELDS.index("I")])
        mi.append(x[0, 168:, FIELDS.index("I")])
        gain.append(x[:, 168:, FIELDS.index("G")].reshape(3, 4, 3, 128).mean((0, 2)))
    mi, gain = np.array(mi), np.array(gain)
    print(
        "Fixed grid winners",
        np.unique(GRID[np.argmax(fixed, axis=1)], axis=0, return_counts=True),
    )
    weights = np.arange(401) / 2
    idx = np.arange(len(mi))
    winners = np.array([(a[:, :, 0] - w * a[:, :, 1]).argmax(1) for w in weights])
    scores = mi[idx, winners]
    rows = []
    for fold in (0, 1):
        test = idx % 2 == fold
        k = scores[:, ~test].mean(1).argmax()
        for i in idx[test]:
            j = winners[k, i]
            rows.append(
                dict(
                    history=i,
                    fold=fold,
                    weight=weights[k],
                    index=j,
                    information=mi[i, j],
                    regret=mi[i].max() - mi[i, j],
                    **dict(zip("ABCD", gain[i, :, j])),
                )
            )
    write("blind.csv", rows)
    print("Weights", set(r["weight"] for r in rows))
    print(
        {
            k: np.mean([r[k] for r in rows])
            for k in ("regret", "information", "A", "B", "C", "D")
        }
    )


if __name__ == "__main__":
    paired()
    blind()
