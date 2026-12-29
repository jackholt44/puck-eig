"""Test model behaviour, information estimates and log-score accounting."""

import numpy as np
import torch

from puckeig import acquisition
from puckeig.evaluation import assess, imagined, sample_check
from puckeig.inference import branches, predict
from puckeig.model import MonolithicWorldModel
from puckeig.oracle import BayesianOracle


def test_model_contract():
    torch.manual_seed(11)
    model = MonolithicWorldModel(40).eval()
    c = np.array([[0, 1, 45.3], [3, 2, 40.0]])
    target = (15, 2)
    for context in [[], c[:1], c]:
        p = predict(model, context, [target])
        assert p.shape == (1, 40)
        np.testing.assert_allclose(p, predict(model, context[::-1].copy(), [target]), atol=1e-6)
        centres = np.arange(40) * 2.5 + 1.25
        after = next(branches(model, context, np.array([[8, 3]]), target, centres))
        for i in [0, 14, 39]:
            extended = [*context, [8, 3, centres[i]]]
            np.testing.assert_allclose(
                after[i], predict(model, extended, [target])[0], atol=1e-6
            )
    x = torch.Tensor(c)[None]
    total, count = model.pool(x, torch.tensor([[True, False]]))
    assert count.item() == 1 and total.shape == (1, 64)
    torch.testing.assert_close(total, model.encode(x[:, :1])[:, 0])
    repeated = x[:, :1].expand(1, 2, 3)
    twice, n = model.pool(repeated, torch.tensor([[True, True]]))
    assert n.item() == 2
    torch.testing.assert_close(twice, 2 * total)


def test_imagination():
    # Two equally likely, perfectly distinguishable outcomes among three target bins.
    before = np.array([0.5, 0.0, 0.5])
    probe = np.array([0.5, 0.5])
    after = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    result = acquisition.imagine(before, probe, after)
    np.testing.assert_allclose(result.marginal, before)
    np.testing.assert_allclose(
        [result.predicted, result.consistent, result.consistency_kl],
        [1.0, 1.0, 0.0],
        atol=1e-10,
    )


def test_identity_and_sampling():
    oracle = BayesianOracle("two_puck", mode="discretised")
    c, action = [(0, 1, 45.3)], (8, 3)
    joint = oracle.joint(c, action)
    before, probe = joint.sum(0), joint.sum(1)
    after = oracle.conditional_target_predictives(c, action)
    values = imagined(before, probe, after, 1)
    reference = assess(joint, before, after, eps=0)
    for key in ("predicted", "consistent"):
        assert abs(values[key] - reference["oracle"]) < 1e-9
    assert abs(values["consistency_kl"]) < 1e-9
    assert abs(reference["gain"] - reference["oracle"]) < 1e-9
    rng = np.random.default_rng(12)
    for initial, updated in [
        (before, after),
        (rng.dirichlet(np.ones(400)), rng.dirichlet(np.ones(400), 400)),
    ]:
        metrics = assess(joint, initial, updated)
        estimates = imagined(initial, probe, updated, 0.999)
        assert estimates["consistent"] >= -1e-9
        assert estimates["consistency_kl"] >= -1e-9
        check = sample_check(rng, oracle, c, action, initial, updated)
        assert abs(check["mc_gain"] - metrics["gain"]) < 5 * check["mc_se"]


def test_inconsistent_predictions():
    """A probe can make the model less certain even if its outcome is irrelevant."""
    before = np.array([1.0, 0.0])
    probe = np.array([0.25, 0.75])
    after = np.full((2, 2), 0.5)
    result = acquisition.imagine(before, probe, after)
    np.testing.assert_allclose(
        [result.predicted, result.consistent, result.consistency_kl],
        [-1.0, 0.0, 1.0],
        atol=1e-10,
    )
    joint = np.array([[0.25, 0.0], [0.75, 0.0]])
    metrics = assess(joint, before, after, eps=0)
    np.testing.assert_allclose(
        [metrics["gain"], metrics["kl_before"], metrics["kl_after"]],
        [-1.0, 0.0, 1.0],
        atol=1e-10,
    )
