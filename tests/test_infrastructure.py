"""Plumbing tests only. Toy predictions are deliberately unrelated to puck physics."""

import json

import numpy as np
import pytest
import torch
from torch import nn

from puckeig import acquisition
from puckeig.data import episodes, evaluation
from puckeig.evaluation import retained
from puckeig.experiments.e2_crossover import crossings
from puckeig.inference import branches, predict
from puckeig.model import MonolithicWorldModel
from puckeig.plotting import plot
from puckeig.report import describe, summary
from puckeig.run import as_json, run
from puckeig.selection import baseline_scores, choices, support_distance
from puckeig.train import bin_index, fit, tensors


class Dummy(MonolithicWorldModel):
    """Only a bias and an angle dependence. No real model implementation."""

    def __init__(self, bins=12):
        nn.Module.__init__(self)
        self.bins = bins
        self.bias = nn.Parameter(torch.zeros(self.bins))

    def encode(self, observations):
        return observations[..., :1]

    def pool(self, context, mask):
        return context[:, :, :1].sum(1), mask.sum(1, keepdim=True)

    def predict_from_pooled(self, sum_h, count, query):
        return self.bias + (sum_h + query[:, :1]) * torch.arange(self.bins) / 1000


def test_training_and_cache():
    assert bin_index(np.array([-1.0, 0.249, 0.25, 99.9, 101.0]), 400).tolist() == [
        0,
        0,
        1,
        399,
        399,
    ]
    rng = np.random.default_rng(2)
    train, val = [tensors(episodes(rng, n, "full"), 12) for n in (31, 11)]
    model, log = fit(Dummy(), train, val, seed=5, epochs=3, batch=10)
    assert len(log) == 3
    x, mask, q, label = val.tensors
    best = torch.nn.functional.cross_entropy(model(x, mask, q), label).item() / np.log(2)
    assert best == pytest.approx(min(row["validation"] for row in log))
    after = next(branches(model, [], np.array([[8, 3]]), (15, 2), np.arange(12)))
    np.testing.assert_allclose(after[0], predict(model, [[8, 3, 0]], [(15, 2)])[0])


def test_baselines_and_stats():
    actions = np.array([[3.0, 1.0], [20.0, 2.0], [20.0, 1.0]])
    probes = np.array(
        [[[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], [[0.0, 1.0], [0.5, 0.5], [0.0, 1.0]]]
    )
    scores = baseline_scores(actions, probes, np.arange(2))
    assert np.allclose(scores["disagree_js"], [1, 0, 0])
    assert np.allclose(support_distance(actions, "full"), 0)
    assert support_distance(actions, "restricted")[0] == 0.25
    (_, first), (_, second) = choices(
        actions, scores, [1, 0, 0], [2, 3], np.random.default_rng(1)
    )
    assert first["blind_20"] == 1 and second["blind_20"] == 2
    assert first["oracle_eig"] == 0
    assert retained(np.array([0.0001, 0.7, 0.2999]), 0.999).tolist() == [1, 2]
    assert crossings([0, 1, 2, 3], [-1, 1, -1, 0]) == [0.5, 1.5, 3]
    stats = summary([[1, 3], [5, 7]])
    assert stats["seed_se"] == pytest.approx(2)
    assert stats["episode_se"] == pytest.approx(1)


@pytest.mark.parametrize("stage", ["e0", "e1", "e2", "e2b", "e3"])
def test_temporary_pipeline(stage, tmp_path, monkeypatch):
    # Force deliberately constant sentinel scores. A point-mass joint makes
    # MI zero so the bookkeeping check can run with the stub predictor.
    from puckeig.oracle import BayesianOracle

    point = np.zeros((12, 12))
    point[0, 0] = 1
    monkeypatch.setattr(BayesianOracle, "joint", lambda *args: point)
    monkeypatch.setattr(
        acquisition, "imagine", lambda b, p, a: acquisition.Imagination(0.0, 0.0, 0.0, b)
    )
    monkeypatch.setattr(acquisition, "errors", lambda *args: (0.0, 0.0))
    monkeypatch.setattr(acquisition, "realised", lambda *args: 0.0)
    data = evaluation(np.random.default_rng(1), dict(id=1, held=1, pairs=2))
    regime = "two_puck" if stage == "e2b" else "full"
    result = run([Dummy()], data, stage, regime, limit=1, grid=20)
    doc = dict(stage=stage, meta={}, seeds=[1], limit=1, **result)
    replica = json.loads(json.dumps(doc, default=as_json, allow_nan=False))
    rows, diagnostics = describe([replica])
    assert rows
    json.dumps([rows, diagnostics], allow_nan=False)
    if stage != "e2b":
        # One group suffices for the render smoke test.
        if "records" in replica:
            replica["records"] = replica["records"][:1]
        plot([replica], tmp_path)
        assert any(tmp_path.glob("*.png"))


def test_checkpoint_cli(tmp_path, monkeypatch):
    """Exercise the real file boundary, including safe CPU checkpoint loading."""
    import sys

    from puckeig import report, train
    from puckeig import run as runner
    from puckeig.data import generate

    root = tmp_path / "data"
    generate(dict(seed=10, train=20, validation=10, id=3, held=2, pairs=2), root)
    monkeypatch.setitem(train.ARCHITECTURES, "toy", Dummy)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            str(root),
            str(tmp_path),
            "--architecture",
            "toy",
            "--seed",
            "11",
            "--epochs",
            "1",
        ],
    )
    train.main()
    checkpoint = next(tmp_path.glob("*.pt"))
    output = tmp_path / "evaluation.json"
    monkeypatch.setattr(sys, "argv", ["run", "e0", str(root), str(output), str(checkpoint)])
    runner.main()
    monkeypatch.setattr(sys, "argv", ["report", str(tmp_path), str(output)])
    report.main()
    assert "oracle_train" in (tmp_path / "RESULTS.md").read_text()
