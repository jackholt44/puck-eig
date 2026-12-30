"""Paired noise-support intervention. Run from project root."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from puckeig.data import episodes, evaluation
from puckeig.physics import peak_displacement_cm
from puckeig.train import MonolithicWorldModel, tensors, fit

ROOT = Path("checkpoints/exposure")
ARMS = "ABCD"
DATA = (4101, 4102, 4103)
FITS = (41, 42, 43)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(seed, n):
    base = episodes(np.random.default_rng(seed), n, "restricted")
    ctx = base["context"].copy()
    mask = base["mask"].copy()
    mask[:, 0] = False
    query = base["query"].copy()
    m, mu = base["pucks"].T

    def widen(actions, y, mass, friction):
        mean = peak_displacement_cm(actions[:, 0], mass, friction)
        eps = (y - mean) / actions[:, 1]
        actions[:, 1] = 0.5 + 1.5 * (actions[:, 1] - 2)
        return mean + actions[:, 1] * eps

    i, j = np.nonzero(mask)
    rows = ctx[i, j]
    rows[:, 2] = widen(rows, rows[:, 2], m[i], mu[i])
    ctx[i, j] = rows
    y = widen(query, base["y"], m, mu)
    assert np.array_equal(ctx[~mask], base["context"][~mask])
    assert np.array_equal(ctx[..., 0], base["context"][..., 0])
    return {
        arm: base
        | dict(
            context=ctx if arm in "BD" else base["context"],
            query=query if arm in "CD" else base["query"],
            y=y if arm in "CD" else base["y"],
        )
        for arm in ARMS
    }


def save(name, arrays):
    path = ROOT / (name + ".npz")
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return digest(path)


def prepare():
    hashes = {}
    for seed in DATA:
        for arm, split in paired(seed, 100000).items():
            hashes[f"{seed}-{arm}"] = save(f"{seed}-{arm}", split)
            print(
                seed,
                arm,
                np.sum((split["context"][:, 1:, 1] < 2) & split["mask"][:, 1:]),
                (split["query"][:, 1] < 2).sum(),
            )
    hashes["validation"] = save("validation", paired(5100, 10000)["A"])
    hashes["fresh"] = save(
        "fresh", evaluation(np.random.default_rng(6100), dict(id=500, held=200, pairs=2))
    )
    (ROOT / "inputs.json").write_text(json.dumps(hashes, indent=2))


def read(name):
    path = ROOT / (name + ".npz")
    assert digest(path) == json.loads((ROOT / "inputs.json").read_text())[name]
    with np.load(path) as f:
        return dict(f)


def job(key):
    data, arm, seed = key
    path = ROOT / f"{data}-{arm}-{seed}.pt"
    if path.exists():
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model, history = fit(
        MonolithicWorldModel(),
        tensors(read(f"{data}-{arm}"), 400),
        tensors(read("validation"), 400),
        seed=seed,
    )
    meta = dict(
        architecture="mono",
        bins=400,
        seed=seed,
        data=data,
        arm=arm,
        history=json.loads(json.dumps(history)),
        inputs=digest(ROOT / "inputs.json"),
    )
    torch.save(dict(weights=model.state_dict(), meta=meta), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    print(path, len(history), min(r["validation"] for r in history), flush=True)


if __name__ == "__main__":
    if not (ROOT / "inputs.json").exists():
        prepare()
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(job, [(d, a, s) for s in FITS for d in DATA for a in ARMS]))
