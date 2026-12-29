import hashlib
import json

import numpy as np

from puckeig.data import BUDGETS, SUPPORT, episodes, generate, prefixes
from puckeig.priors import TWO_PUCKS, ContinuousPrior, in_hole


def test_generation(tmp_path):
    config = dict(seed=701, train=2000, validation=500, id=50, held=20, pairs=10)
    manifest = generate(config, tmp_path)
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest
    assert manifest == generate(config, tmp_path / "replica")
    assert len(manifest["sha256"]) == 7
    for file, digest in manifest["sha256"].items():
        path = tmp_path / file
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        with np.load(path) as data:
            if file == "evaluation.npz":
                check_evaluation(data)
                continue
            regime, split = path.stem.rsplit("_", 1)
            n = config[split]
            seed = np.random.SeedSequence(int(data["seed"]), spawn_key=tuple(data["stream"]))
            replica = episodes(np.random.default_rng(seed), n, regime)
            for key, value in replica.items():
                np.testing.assert_array_equal(data[key], value)
            pucks = data["pucks"]
            if regime == "two_puck":
                assert (pucks[:, None] == TWO_PUCKS).all(axis=2).any(axis=1).all()
            else:
                assert ContinuousPrior("train").accepts(*pucks.T).all()
            context, mask = data["context"], data["mask"]
            assert context.shape == (n, 4, 3)
            assert (context[~mask] == 0).all()
            assert 0.09 < (~mask[:, 0]).mean() < 0.21
            assert (context[mask[:, 0], 0, :2] == (0, 1)).all()
            lo, hi = SUPPORT["restricted" if regime == "restricted" else "full"]
            for queries in (context[:, 1:, :2][mask[:, 1:]], data["query"]):
                assert (queries >= lo).all() and (queries <= hi).all()


def check_evaluation(data):
    np.testing.assert_array_equal(data["held"], in_hole(*data["pucks"].T))
    assert data["held"].sum() == 20
    assert data["pairs"].shape == (10, 2, 2)
    assert data["context"].shape == (80, 1, 3)
    assert (data["context"][:, 0, :2] == (0, 1)).all()
    assert data["sweep"][[0, -1]].tolist() == [20, 90]
    for name, support in [("within", "full"), ("extended", "extended")]:
        candidates = data[name]
        lo, hi = SUPPORT[support]
        assert candidates.shape == (80, 128, 2)
        assert (candidates >= lo).all() and (candidates <= hi).all()
        previous = candidates[:, :0]
        for n, batch in zip(BUDGETS, prefixes(candidates), strict=True):
            assert batch.shape == (80, n, 2)
            np.testing.assert_array_equal(previous, batch[:, : previous.shape[1]])
            previous = batch
