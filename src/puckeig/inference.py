"""Shared model adapters. The only source of probabilities here is the model."""

import numpy as np
import torch


def probabilities(logits):
    # Use double precision for entropy calculations and low probability tails.
    p = logits.double().softmax(-1).numpy()
    if not np.isfinite(p).all() or not np.allclose(p.sum(-1), 1):
        raise ValueError("Invalid categorical distribution")
    return p


@torch.inference_mode()
def predict(model, context, queries):
    """One unpadded context and any number of queries -> [Q,K]."""
    c = torch.Tensor(np.asarray(context).reshape(1, -1, 3))
    q = torch.Tensor(np.asarray(queries).reshape(-1, 2))
    cache = model.pool(c, torch.ones(c.shape[:2], dtype=torch.bool))
    return probabilities(model.predict_from_pooled(*(v.expand(len(q), -1) for v in cache), q))


@torch.inference_mode()
def branches(model, context, actions, target, centres, chunk=8):
    """Yield [K,K] target predictions per candidate, preserving every row.

    Vectorise over a few actions at a time. Holding the full 128 x 800 x 800
    double tensor per ensemble member would require several GB per context.
    """
    c = torch.Tensor(np.asarray(context).reshape(1, -1, 3))
    cache = model.pool(c, torch.ones(c.shape[:2], dtype=torch.bool))
    k = len(centres)
    for start in range(0, len(actions), chunk):
        batch = actions[start : start + chunk]
        rows = np.column_stack((np.repeat(batch, k, axis=0), np.tile(centres, len(batch))))
        extended = model.extend(cache, torch.Tensor(rows))
        queries = torch.as_tensor(target, dtype=torch.float32).expand(len(rows), -1)
        yield from probabilities(model.predict_from_pooled(*extended, queries)).reshape(
            -1, k, k
        )
