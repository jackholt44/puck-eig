"""Review exact rerun against a saved candidate, the committee and the paired summaries."""

import json
from pathlib import Path

import numpy as np

from puckeig.batch import bank, init
from puckeig.evaluation import selection
from puckeig.report import summary
from puckeig.run import cases
from puckeig.train import SEEDS, read_split

root = Path("results")
data = read_split(Path("data/full"), "evaluation")
init(Path("checkpoints/main"), "e3", ["full", "restricted"], False)
case = next(x for x in cases("e3", data, "full") if x[2] == 500 and x[0] == "extended")
replay = bank(case)
paired = json.loads((root / "paired.json").read_text())
for regime in ["full", "restricted"]:
    values = []
    for seed in SEEDS:
        name = f"{regime}-{seed}"
        doc = json.loads((root / f"e3-{name}.json").read_text())
        assert len(doc["records"]) == (1400 if regime == "full" else 700)
        banks = [b for b in doc["records"] if b["condition"] == "extended"]
        assert [b["episode"] for b in banks] == list(range(700))
        for b in banks:
            assert np.array_equal(
                data["extended"][b["episode"]], [[r["angle"], r["sigma"]] for r in b["rows"]]
            )
        for r, s in zip(banks[500]["rows"], replay[name]["rows"], strict=True):
            for key in (
                "oracle",
                "gain",
                "predicted",
                "consistent",
                "consistency_kl",
                "gain_puck",
                "kl_after",
            ):
                assert abs(r[key] - s[key]) < 1e-9
        values.append(
            [
                selection(b, 128, "pred_eig")["gain"] - selection(b, 2, "pred_eig")["gain"]
                for b in banks
            ]
        )
        del doc, banks
    for split, subset in [("id", slice(500)), ("held", slice(500, None))]:
        stats = summary(np.array(values)[:, subset])
        record = next(
            r
            for r in paired
            if r["regime"] == regime
            and r["condition"] == "extended"
            and r["split"] == split
            and r["contrast"] == "pred_eig@128 minus pred_eig@2"
            and r["metric"] == "gain"
        )
        for k, v in stats.items():
            assert np.isclose(v, record[k])
print(
    "Checked all extended banks, primary paired effects and one replay of 128 actions across six predictors."
)
