import json
from pathlib import Path

base = Path("results")
audit = json.loads((base / "retention.json").read_text())
diff = []
for seed in (11, 22, 33):
    data = json.loads((base / f"e1-full-{seed}.json").read_text())
    for x in audit:
        if x["seed"] != seed:
            continue
        fast = data["records"][x["episode"]]["rows"][0]
        diff.extend(
            abs(fast[k] - v)
            for k, v in x["reference"].items()
            if k in ["oracle", "gain", "kl_before", "kl_after", "gain_puck"]
        )
assert max(diff) < 1e-8
print("max vs reference", max(diff))
for k in ["predicted", "consistent", "consistency_kl"]:
    print(
        k,
        max(x[k]["max_abs"] for x in audit),
        sum(len(set(x[k]["choices"])) > 1 for x in audit),
    )
print(
    "max MC z",
    max(abs(r["mc_gain"] - r["gain"]) / r["mc_se"] for r in (x["reference"] for x in audit)),
)
