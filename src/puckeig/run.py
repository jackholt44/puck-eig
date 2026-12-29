"""One stage per invocation so the researcher can review each gate before moving on."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import BUDGETS
from .evaluation import evaluate_bank
from .experiments.e0_validation import two_puck_overlays, validate
from .experiments.e1_calibration import ACTIONS
from .experiments.e2_crossover import PAIRS, TWO_PUCK
from .experiments.e3_search_budget import CONDITIONS
from .oracle import BayesianOracle
from .train import load, read_split


def cases(stage, data, regime, limit=None):
    """Yield (condition, split, id, context, actions, budgets, true pucks).

    Limit is per split for smoke tests. A sweep is a deterministic function
    of y, with no privileged 'true' puck attached to a manually chosen y.
    """
    if stage == "e2b":
        for name, pair in TWO_PUCK.items():
            yield name, "two", 0, [(0, 1, 45.3)], pair, [2], ()
        return
    if stage == "e2":
        for name, pair in PAIRS.items():
            for i, y in enumerate(data["sweep"][:limit]):
                yield name, "sweep", i, [(0, 1, y)], pair, [2], ()
    n = len(data["pucks"])
    for split, indices in [
        ("id", np.flatnonzero(~data["held"])),
        ("held", np.flatnonzero(data["held"])),
        ("pairs", np.arange(n, n + len(data["pairs"]))),
    ]:
        for i in indices[:limit]:
            context = data["context"][i]
            pucks = data["pairs"][i - n] if split == "pairs" else data["pucks"][i : i + 1]
            if stage == "e1":
                yield "grid", split, i, context, ACTIONS, [len(ACTIONS)], pucks
            elif stage == "e2" and split == "held":
                for name, pair in PAIRS.items():
                    yield name, split, i, context, pair, [2], pucks
            elif stage == "e3" and split != "pairs":
                for bank in CONDITIONS[regime]:
                    yield bank, split, i, context, data[bank][i], BUDGETS, pucks


def run(models, data, stage, regime, limit=None, grid=400):
    """Return serialisable records. No automatic tuning or downstream decisions."""
    two = regime == "two_puck"
    if (two and stage not in ("e0", "e2b")) or (not two and stage == "e2b"):
        raise ValueError("Use two_puck only for E0 overlays or E2b")
    bins = models[0].bins
    oracle = BayesianOracle("two_puck" if two else "continuous_full", grid, "discretised", bins)
    train = (
        BayesianOracle("continuous_train", grid, "discretised", bins)
        if stage in ("e0", "e2")
        else None
    )
    if stage == "e0":
        if two:
            return dict(overlays=two_puck_overlays(models, oracle), metrics=[])
        if limit:
            idx = np.r_[
                np.flatnonzero(~data["held"])[:limit], np.flatnonzero(data["held"])[:limit]
            ]
            data = {key: data[key][idx] for key in ("context", "pucks", "held")}
        return validate(models, data, {"oracle_full": oracle, "oracle_train": train})

    records = []
    for condition, split, i, context, actions, budgets, pucks in cases(
        stage, data, regime, limit
    ):
        bank = evaluate_bank(
            models,
            oracle,
            context,
            actions,
            budgets,
            regime="full" if two else regime,
            seed=1729 + int(i),
            pucks=pucks,
            train_oracle=train,
            check=i == 0,
        )
        records.append(
            dict(condition=condition, split=split, episode=int(i), flat=context[0][2], **bank)
        )
    return dict(records=records)


def as_json(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["e0", "e1", "e2", "e2b", "e3"])
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--limit", type=int, help="Only first N contexts per split for testing")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")
    if args.output.exists():
        parser.error("Output already exists. Choose a new run filename.")
    torch.set_num_threads(1)
    models, metadata = zip(*(load(path) for path in args.checkpoints))
    meta = metadata[0]
    seeds = [m["seed"] for m in metadata]
    if len(seeds) not in (1, 5) or len(set(seeds)) != len(seeds):
        parser.error("Supply one single model or five distinct ensemble members")
    for m in metadata:
        if any(m[k] != meta[k] for k in meta if k != "seed"):
            parser.error("Checkpoint configurations differ")
    manifest = json.loads((args.data / "manifest.json").read_text())
    if manifest != meta["manifest"]:
        parser.error("Data differ from the checkpoint manifest")
    data = read_split(args.data, "evaluation")
    result = run(models, data, args.stage, meta["regime"], args.limit)
    doc = dict(stage=args.stage, meta=meta, seeds=seeds, limit=args.limit, **result)
    payload = json.dumps(doc, default=as_json, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        f.write(payload)


if __name__ == "__main__":
    main()
