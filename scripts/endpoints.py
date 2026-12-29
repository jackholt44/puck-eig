"""Recheck the measured E2 extremes on the reference oracle."""

import json
from pathlib import Path

from puckeig.oracle import BayesianOracle

root = Path("results")
data = json.loads((root / "e2-full-11.json").read_text())
points = [
    (b["rows"][0]["oracle"] - b["rows"][1]["oracle"], b["flat"])
    for b in data["records"]
    if b["split"] == "sweep" and b["condition"] == "primary"
]
rows = []
for k in [400, 600]:
    for mode in ["continuous", "discretised"]:
        o = BayesianOracle("continuous_full", k, mode)
        for value, flat in [min(points), max(points)]:
            c = [(0, 1, flat)]
            diff = o.mutual_information(c, (3, 1)) - o.mutual_information(c, (20, 2))
            assert abs(diff - value) < 0.002
            rows.append(dict(grid=k, mode=mode, flat=flat, difference=diff))
(root / "endpoint_check.json").write_text(json.dumps(rows, indent=2))
