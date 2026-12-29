"""Create immutable, seeded NPZ splits. Puck parameters are metadata only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from .physics import observe
from .priors import ContinuousPrior, TwoPuckPrior, matched_pairs

SUPPORT = {
    "full": ((0, 1), (30, 5)),
    "restricted": ((0, 2), (15, 5)),
    "extended": ((0, 0.5), (35, 5)),
}
BUDGETS = (2, 4, 8, 16, 32, 64, 128)


def episodes(rng, n, regime):
    """Draw one hidden puck per episode, shared by all pushes in that row.

    An unobserved context slot is padding. Count is recoverable from mask.
    Empty contexts train the prior prediction, while repeated measurements
    teach the model how noise affects the value of more evidence.
    """
    prior = TwoPuckPrior() if regime == "two_puck" else ContinuousPrior("train")
    bounds = SUPPORT["full" if regime == "two_puck" else regime]
    pucks = prior.sample(rng, n)
    count = np.where(rng.random(n) < 0.15, 0, rng.integers(1, 5, n))
    mask = np.arange(4) < count[:, None]
    # Four padded context slots followed by an independently sampled query.
    actions = rng.uniform(*bounds, size=(n, 5, 2))
    actions[:, 0] = (0, 1)
    y = observe(rng, actions[..., 0], actions[..., 1], *pucks.T[..., None])
    context = np.dstack((actions[:, :4], y[:, :4]))
    context[~mask] = 0
    return dict(context=context, mask=mask, query=actions[:, 4], y=y[:, 4], pucks=pucks)


def candidate_sets(rng, n, support):
    """Shuffle once per episode. Every later budget reads a prefix of this bank."""
    candidates = rng.uniform(*SUPPORT[support], size=(n, 128, 2))
    order = rng.permuted(np.broadcast_to(np.arange(128), (n, 128)), axis=1)
    return candidates[np.arange(n)[:, None], order]


def prefixes(candidates):
    """Candidate axis immediately precedes the (angle, noise) axis."""
    if candidates.shape[-2:] != (128, 2):
        raise ValueError("Expected 128 (angle, noise) pairs")
    for budget in BUDGETS:
        yield candidates[..., :budget, :]


def evaluation(rng, config):
    n, h, k = (config[key] for key in ("id", "held", "pairs"))
    pucks = np.vstack(
        (ContinuousPrior("train").sample(rng, n), ContinuousPrior("hole").sample(rng, h))
    )
    pairs = np.vstack((matched_pairs(rng, k // 2), matched_pairs(rng, k - k // 2, True)))
    # Pair members share the same noisy observation and candidate bank.
    anchors = np.vstack((pucks, pairs[:, 0]))
    size = len(anchors)
    flat = np.column_stack((np.zeros(size), np.ones(size), observe(rng, 0, 1, *anchors.T)))
    return dict(
        pucks=pucks,
        held=np.arange(n + h) >= n,
        pairs=pairs,
        context=flat[:, None],
        sweep=np.linspace(20, 90, 141),
        within=candidate_sets(rng, size, "full"),
        extended=candidate_sets(rng, size, "extended"),
    )


def generate(config, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Independent RNG streams prevent the number of rejection draws in one
    # split from shifting all subsequent splits. Persist the stream IDs too.
    streams = iter(np.random.SeedSequence(config["seed"]).spawn(7))
    hashes = {}

    def save(name, arrays, seed):
        path = directory / f"{name}.npz"
        tmp = path.with_suffix(".tmp")
        try:
            with tmp.open("wb") as f:
                np.savez_compressed(f, **arrays, seed=seed.entropy, stream=seed.spawn_key)
            digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
            if path.exists():
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise FileExistsError(f"{path} differs, use a fresh output directory")
            else:
                tmp.replace(path)
            hashes[path.name] = digest
        finally:
            tmp.unlink(missing_ok=True)

    for regime in ("two_puck", "full", "restricted"):
        for split in ("train", "validation"):
            seed = next(streams)
            arrays = episodes(np.random.default_rng(seed), config[split], regime)
            save(f"{regime}_{split}", arrays, seed)
    seed = next(streams)
    save("evaluation", evaluation(np.random.default_rng(seed), config), seed)
    manifest = dict(config=config, sha256=hashes)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    generate(
        yaml.safe_load(args.config.read_text()), args.output or Path("data") / args.config.stem
    )
