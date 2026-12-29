"""Shard by episode and reuse oracle joint across predictors."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.special import rel_entr

from .evaluation import (
    TARGET,
    baseline_scores,
    branches,
    imagined,
    predict,
    sample_check,
    select_rows,
    smooth,
    support_distance,
)
from .fast import Context, info
from .oracle import BayesianOracle
from .physics import peak_displacement_cm
from .run import as_json, cases
from .train import SEEDS, load, read_split


def init(root, stage, regimes, ensemble):
    global predictors, oracle, train
    torch.set_num_threads(1)
    oracle = BayesianOracle("continuous_full", 400, "discretised")
    train = BayesianOracle("continuous_train", 400, "discretised") if stage == "e2" else None
    predictors = {}
    for regime in regimes:
        for i, seed in enumerate(SEEDS):
            seeds = list(range(100 + 5 * i, 105 + 5 * i)) if ensemble else [seed]
            models = []
            for j in seeds:
                model, meta = load(root / f"mono-{regime}-400-{j}.pt")
                assert meta["seed"] == j and meta["regime"] == regime
                assert meta["manifest"] == json.loads(
                    Path("data/full/manifest.json").read_text()
                )
                models.append(model)
            predictors[f"{regime}-{seeds[0]}"] = (models, meta, seeds)


def bank(case):
    condition, split, i, c, actions, budgets, pucks = case
    actions = np.asarray(actions, float)
    base = Context(oracle, c)
    alt = Context(train, c) if train else None
    centres = oracle.centres
    q = np.vstack((TARGET, actions))
    streams = {}
    outputs = {}
    for name, (models, meta, seeds) in predictors.items():
        if condition == "within" and meta["regime"] == "restricted":
            continue
        pred = np.stack([predict(m, c, q) for m in models])
        streams[name] = (
            pred,
            pred.mean(0),
            support_distance(actions, meta["regime"]),
            list(branches(m, c, actions, TARGET, centres) for m in models),
        )
        outputs[name] = dict(
            condition=condition, split=split, episode=int(i), flat=c[0][2], rows=[]
        )

    def fixed(action):
        return oracle.measurement_kernel(peak_displacement_cm(action[0], *pucks.T), action[1])

    if len(pucks):
        pt = fixed(TARGET)
    for k, a in enumerate(actions):
        s, t, j = base.joint(a)
        mi = info(j)
        marginal = j.sum(0)
        mass = j.sum(1, keepdims=True)
        shared = dict(oracle=mi, angle=a[0], sigma=a[1])
        if alt:
            shared["oracle_train"] = info(alt.joint(a)[2])
        if len(pucks):
            pa = fixed(a)
        for name, (pred, avg, distance, generators) in streams.items():
            members = [next(g) for g in generators]
            after = members[0] if len(members) == 1 else np.mean(members, axis=0)
            before = avg[0]
            r = imagined(before, avg[k + 1], after, 0.999)
            if len(members) > 1:
                r["members"] = [
                    imagined(p[0], p[k + 1], z, 0.999) for p, z in zip(pred, members)
                ]
            b = smooth(before)
            u = smooth(after)
            logs = np.log2(u)
            old = np.log2(b)
            gain = (j * (logs[s, t] - old[t])).sum()
            prior = rel_entr(marginal, b[t]).sum() / np.log(2)
            post = rel_entr(j, mass * u[s, t]).sum() / np.log(2)
            assert abs(gain - mi - prior + post) < 1e-8
            r.update(shared, gain=gain, kl_before=prior, kl_after=post, distance=distance[k])
            for idx in range(len(pucks)):
                r["gain_partner" if idx else "gain_puck"] = (pa[idx] @ logs - old) @ pt[idx]
            if i == 0 and k == 0:
                r.update(
                    sample_check(
                        np.random.default_rng([1729, 1]), oracle, c, a, before, after, n=20000
                    )
                )
            outputs[name]["rows"].append(r)
    for name, r in outputs.items():
        scores = baseline_scores(actions, streams[name][0][:, 1:], centres)
        r.update(select_rows(actions, scores, r["rows"], budgets, 1729 + int(i)))
    return outputs


def shard(job):
    path, items = job
    if path.exists():
        return
    payload = json.dumps([bank(item) for item in items], default=as_json, allow_nan=False)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(payload)
    tmp.rename(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["e1", "e2", "e3"])
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ensemble", action="store_true")
    args = parser.parse_args()
    root = Path("checkpoints/main")
    stage = args.stage
    regimes = ["full", "restricted"] if stage == "e3" else ["full"]
    config = (root, stage, regimes, args.ensemble)
    init(*config)
    tag = (
        stage
        + ("-ensemble" if args.ensemble else "")
        + (f"-pilot{args.limit}" if args.limit else "")
    )
    folder = Path("checkpoints/shards") / tag
    folder.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256()
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        signature.update(path.read_bytes())
    for _, (_, meta, seeds) in predictors.items():
        for seed in seeds:
            signature.update((root / f"mono-{meta['regime']}-400-{seed}.pt").read_bytes())
    guard = folder / "run.sha256"
    if guard.exists() and guard.read_text() != signature.hexdigest():
        raise ValueError("Run changed. Use a fresh shard directory.")
    guard.write_text(signature.hexdigest())
    data = read_split(Path("data/full"), "evaluation")
    items = list(cases(stage, data, "full", args.limit))
    size = {"e1": 4, "e2": 20, "e3": 2}[stage]
    jobs = [(folder / f"{i}.json", items[i : i + size]) for i in range(0, len(items), size)]
    start = time.time()
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=config) as pool:
        for n, _ in enumerate(pool.map(shard, jobs), 1):
            if n % 10 == 0 or n == len(jobs):
                print(tag, n, len(jobs), round(time.time() - start, 1), flush=True)
    Path("results").mkdir(exist_ok=True)
    for name, (_, meta, seeds) in predictors.items():
        records = [
            x[name] for path, _ in jobs for x in json.loads(path.read_text()) if name in x
        ]
        doc = dict(stage=stage, meta=meta, seeds=seeds, limit=args.limit, records=records)
        (Path("results") / f"{tag}-{name}.json").write_text(json.dumps(doc, allow_nan=False))


if __name__ == "__main__":
    main()
