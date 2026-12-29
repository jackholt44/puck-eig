"""Matched 2 x 2 search-range follow-up to E3. Run from repository root."""

import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


from .batch import init, shard
from .data import BUDGETS
from .train import SEEDS, read_split

ROOT = Path("checkpoints/main")
OUT = Path("checkpoints/shards/angle-noise")
CELLS = ("familiar", "angle", "precision", "both")


def candidates(extended, cell):
    """Use the same two uniform quantiles for each candidate in all four cells."""
    if cell not in CELLS:
        raise ValueError(cell)
    actions = extended.astype(float, copy=True)
    if cell in ("familiar", "precision"):
        actions[:, 0] *= 15 / 35
    if cell in ("familiar", "angle"):
        actions[:, 1] = 2 + (actions[:, 1] - 0.5) * (3 / 4.5)
    return actions


def jobs(data):
    for i, held in enumerate(data["held"]):
        for cell in CELLS[:-1]:
            case = (
                cell,
                "held" if held else "id",
                i,
                data["context"][i],
                candidates(data["extended"][i], cell),
                BUDGETS,
                data["pucks"][i : i + 1],
            )
            yield OUT / f"{cell}-{i}.json", [case]


def run():
    data = read_split(Path("data/full"), "evaluation")
    OUT.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256()
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        signature.update(path.read_bytes())
    for seed in SEEDS:
        signature.update((ROOT / f"mono-restricted-400-{seed}.pt").read_bytes())
    signature.update(Path("data/full/manifest.json").read_bytes())
    guard = OUT / "run.sha256"
    if guard.exists() and guard.read_text() != signature.hexdigest():
        raise ValueError("Inputs changed. Use a new shard directory.")
    guard.write_text(signature.hexdigest())
    todo = list(jobs(data))
    start = time.time()
    with ProcessPoolExecutor(
        9, initializer=init, initargs=(ROOT, "e3", ["restricted"], False)
    ) as pool:
        for n, _ in enumerate(pool.map(shard, todo), 1):
            if n % 50 == 0:
                print(n, len(todo), round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    run()
