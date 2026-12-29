"""CPU training on immutable splits. Evaluation data never enter this module."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .model import MonolithicWorldModel, parameter_count

ARCHITECTURES = {"mono": MonolithicWorldModel}
SEEDS = (11, 22, 33)


def ensemble_seeds(index):
    """Five disjoint initialisations per replication, separate from singles."""
    return range(100 + 5 * index, 105 + 5 * index)


def bin_index(y, bins):
    """Clamp both Gaussian tails into the outer bins, as in the oracle."""
    return np.clip(np.floor(y * bins / 100), 0, bins - 1).astype(np.int64)


def read_split(root, name):
    """Check file integrity before trusting an existing split or evaluation set."""
    path = root / f"{name}.npz"
    digest = json.loads((root / "manifest.json").read_text())["sha256"][path.name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}")
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


class BatchDataset(TensorDataset):
    """Gather whole batches with identical sampling order to the default loader."""

    def __getitems__(self, indices):
        index = torch.as_tensor(indices)
        return tuple(x.index_select(0, index) for x in self.tensors)


def collate(rows):
    if isinstance(rows, tuple):
        return rows
    return torch.utils.data.default_collate(rows)


def tensors(data, bins):
    # Explicit allowlist. Puck identity and noiseless distances never reach forward().
    return BatchDataset(
        torch.Tensor(data["context"]),
        torch.from_numpy(data["mask"]),
        torch.Tensor(data["query"]),
        torch.from_numpy(bin_index(data["y"], bins)),
    )


def fit(model, train, validation, *, seed, epochs=60, patience=6, batch=256, lr=0.001):
    """Return the best validation model and per-epoch mean losses in bits.

    The caller seeds initialisation before constructing the model. A separate
    shuffle generator makes batch order independent of architecture size.
    """
    if min(epochs, patience, batch) < 1:
        raise ValueError("Epochs, patience and batch size must be positive")
    order = torch.Generator().manual_seed(seed)
    loaders = [
        DataLoader(train, batch, shuffle=True, generator=order, collate_fn=collate),
        DataLoader(validation, batch, collate_fn=collate),
    ]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    best = float("inf")
    for epoch in range(epochs):
        row = {}
        for name, loader in zip(("train", "validation"), loaders):
            updating = name == "train"
            model.train(updating)
            total = 0.0
            with torch.set_grad_enabled(updating):
                for context, mask, query, label in loader:
                    loss = F.cross_entropy(model(context, mask, query), label)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite {name} loss at epoch {epoch + 1}")
                    if updating:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                    # The last batch may be shorter. Weight each example equally.
                    total += loss.item() * len(label)
            row[name] = total / len(loader.dataset) / np.log(2)
        history.append(row)
        if row["validation"] < best:
            best, best_epoch = row["validation"], epoch
            # state_dict() alone still shares storage with the next optimiser step.
            weights = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(weights)
    return model.eval(), history


def load(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    meta = checkpoint["meta"]
    model = ARCHITECTURES[meta["architecture"]](meta["bins"])
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--regime", choices=["full", "two_puck", "restricted"], default="full")
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="mono")
    parser.add_argument("--bins", type=int, choices=[400, 800], default=400)
    parser.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--ensembles", action="store_true", help="Add 3 x 5 separate members")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    settings = {k: getattr(args, k) for k in ("epochs", "patience", "batch", "lr")}
    splits = [
        tensors(read_split(args.data, f"{args.regime}_{split}"), args.bins)
        for split in ("train", "validation")
    ]
    seeds = list(args.seed)
    if args.ensembles:
        for i in range(3):
            seeds.extend(ensemble_seeds(i))
    if len(seeds) != len(set(seeds)):
        parser.error("Repeated seed, check overlap with ensemble seeds 100–114")
    for seed in seeds:
        torch.manual_seed(seed)
        model = ARCHITECTURES[args.architecture](args.bins)
        model, history = fit(model, *splits, seed=seed, **settings)
        meta = dict(
            architecture=args.architecture,
            regime=args.regime,
            bins=args.bins,
            seed=seed,
            parameters=parameter_count(model),
            settings=settings,
            manifest=json.loads((args.data / "manifest.json").read_text()),
        )
        base = args.output / f"{args.architecture}-{args.regime}-{args.bins}-{seed}"
        base.parent.mkdir(parents=True, exist_ok=True)
        with base.with_suffix(".pt").open("xb") as out:
            torch.save({"weights": model.state_dict(), "meta": meta}, out)
        base.with_suffix(".json").write_text(
            json.dumps(dict(meta=meta, history=history), indent=2)
        )
        print(base, "best validation bits", min(r["validation"] for r in history))


if __name__ == "__main__":
    main()
