"""Post-hoc boundary controls at the selected actions, keeping the other coordinate fixed."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from angle_analysis import DEST, row, write_table
from puckeig.batch import bank, init
from puckeig.evaluation import selection
from puckeig.factorial import OUT, ROOT
from puckeig.run import as_json
from puckeig.train import SEEDS, read_split


def evaluate(case):
    i, split, c, puck, cell = case
    records = json.loads((OUT / f"{cell}-{i}.json").read_text())[0]
    before = [selection(records[f"restricted-{s}"], 128, "pred_eig") for s in SEEDS]
    # Compare each learner's chosen action to its own nearest training boundary.
    # Store unchanged choices as exactly zero differences.
    actions = np.array([[min(r["angle"], 15), max(r["sigma"], 2)] for r in before])
    ref = bank((cell, split, i, c, actions, [3], puck))
    result = []
    for k, (s, b) in enumerate(zip(SEEDS, before)):
        changed = b["angle"] > 15 or b["sigma"] < 2
        control = ref[f"restricted-{s}"]["rows"][k] if changed else b
        keys = [
            "gain",
            "gain_puck",
            "oracle",
            "kl_before",
            "kl_after",
            "predicted",
            "consistency_kl",
            "sigma",
            "angle",
        ]
        assert abs(control["kl_before"] - b["kl_before"]) < 1e-6
        result.append(
            {
                name: {key: r[key] for key in keys}
                for name, r in [("selected", b), ("boundary", control)]
            }
        )
    return result


def main():
    data = read_split(Path("data/full"), "evaluation")
    jobs = [
        (i, "held" if flag else "id", data["context"][i], data["pucks"][i : i + 1], cell)
        for cell in ["precision", "angle"]
        for i, flag in enumerate(data["held"])
    ]
    with ProcessPoolExecutor(
        6, initializer=init, initargs=(ROOT, "e3", ["restricted"], False)
    ) as pool:
        records = list(pool.map(evaluate, jobs, chunksize=5))
    lines = []
    for cell, group in [("precision", records[:700]), ("angle", records[700:])]:
        for split, banks in [("id", group[:500]), ("held", group[500:])]:
            for key in banks[0][0]["selected"]:
                a, b = [
                    np.array([[r[method][key] for r in episode] for episode in banks]).T
                    for method in ("selected", "boundary")
                ]
                lines.append(
                    row(
                        a - b,
                        cell=cell,
                        split=split,
                        metric=key,
                        selected=a.mean(),
                        boundary=b.mean(),
                    )
                )
    write_table("boundary.csv", lines)
    (DEST / "boundary.json").write_text(
        json.dumps(
            dict(seeds=SEEDS, precision=records[:700], angle=records[700:]),
            default=as_json,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
