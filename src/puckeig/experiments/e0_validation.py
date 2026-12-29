"""Fixed noisy target evaluation and Figure 1 overlays before any EIG work."""

import numpy as np

from ..evaluation import TARGET
from ..inference import predict
from ..physics import observe
from ..train import bin_index


def reliability(probabilities, labels, groups=15):
    """Top-label ECE. Store counts because fine bins can leave most groups empty."""
    confidence = probabilities.max(1)
    correct = probabilities.argmax(1) == labels
    indices = np.minimum((confidence * groups).astype(int), groups - 1)
    cells = []
    for i in np.unique(indices):
        mask = indices == i
        cells.append(
            dict(
                count=int(mask.sum()),
                confidence=confidence[mask].mean(),
                accuracy=correct[mask].mean(),
            )
        )
    ece = sum(c["count"] * abs(c["confidence"] - c["accuracy"]) for c in cells) / len(labels)
    return ece, cells


def validate(models, data, oracles, seed=2026):
    """Use one shared target outcome before and after a fixed 8°/3 cm probe.

    This probe is supported by both regimes. Raw y values enter the context.
    Report unsmoothed NLL here. The epsilon mixture belongs only to §5.4.
    """
    rng = np.random.default_rng(seed)
    pucks = data["pucks"]
    probe = observe(rng, 8, 3, *pucks.T)
    labels = bin_index(observe(rng, *TARGET, *pucks.T), models[0].bins)
    results = []
    overlays = []
    for held in (False, True):
        indices = np.flatnonzero(data["held"] == held)
        if not len(indices):
            continue
        for extra in (False, True):
            forecasts = {"model": [], **{name: [] for name in oracles}}
            for i in indices:
                context = data["context"][i]
                if extra:
                    context = np.vstack((context, (8, 3, probe[i])))
                forecasts["model"].append(
                    np.mean([predict(m, context, [TARGET])[0] for m in models], 0)
                )
                for name, oracle in oracles.items():
                    forecasts[name].append(oracle.predictive(context, TARGET))
            info = dict(split="held" if held else "id", extra=extra)
            overlays.append(info | {name: values[0] for name, values in forecasts.items()})
            for name, values in forecasts.items():
                p = np.array(values)
                nll = -np.log2(p[np.arange(len(p)), labels[indices]])
                ece, cells = reliability(p, labels[indices])
                results.append(
                    dict(**info, predictor=name, nll=nll, ece=ece, reliability=cells)
                )
    return dict(metrics=results, overlays=overlays)


def two_puck_overlays(models, oracle):
    """Controlled examples use rounded outcomes for both modes."""
    flat = [(0, 1, 45.3)]
    examples = {
        "flat": flat,
        "twice": flat * 2,
        "uphill A": flat + [(15, 1, 20.0)],
        "uphill B": flat + [(15, 1, 29.4)],
    }
    return [
        dict(
            split=name,
            model=np.mean([predict(m, c, [TARGET])[0] for m in models], 0),
            oracle=oracle.predictive(c, TARGET),
        )
        for name, c in examples.items()
    ]
