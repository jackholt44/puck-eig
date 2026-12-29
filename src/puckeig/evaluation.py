"""Counterfactual evaluation of candidate probes."""

import numpy as np

from . import acquisition
from .inference import branches, predict
from .oracle import entropy
from .physics import observe, peak_displacement_cm
from .selection import baseline_scores, choices, support_distance
from .train import bin_index

TARGET = (15, 2)


def retained(probe, threshold):
    """Shortest descending-mass prefix. Full enumeration also keeps zero rows."""
    if not 0 < threshold <= 1:
        raise ValueError("Threshold must lie in (0,1]")
    if threshold == 1:
        return np.arange(len(probe))
    order = np.argsort(-probe, kind="stable")
    return order[: np.searchsorted(probe[order].cumsum(), threshold) + 1]


def imagined(before, probe, after, threshold):
    idx = retained(probe, threshold)
    weights = probe[idx] / probe[idx].sum()
    result = acquisition.imagine(before, weights, after[idx])
    if result.consistent < -1e-9 or result.consistency_kl < -1e-9:
        raise ValueError("Negative MI or KL. Check acquisition.imagine")
    return dict(
        predicted=result.predicted,
        consistent=result.consistent,
        consistency_kl=result.consistency_kl,
    )


def smooth(p, eps=1e-4):
    """Mix only evaluation predictions with a uniform distribution (§5.4)."""
    return (1 - eps) * p + eps / p.shape[-1]


def assess(joint, before, after, eps=1e-4):
    """Call independent implementations, then enforce the accounting identity."""
    before, after = smooth(before, eps), smooth(after, eps)
    information = entropy(joint.sum(0)) + entropy(joint.sum(1)) - entropy(joint)
    gain = acquisition.realised(joint, before, after)
    prior, posterior = acquisition.errors(joint, before, after)
    if not np.isclose(gain, information + prior - posterior, atol=1e-8, rtol=0):
        raise ValueError("Decomposition failed. Check log base, smoothing and row weights")
    return dict(oracle=information, gain=gain, kl_before=prior, kl_after=posterior)


def sample_check(rng, oracle, context, action, before, after, n=500, eps=1e-4):
    """Independent simulator check. Each draw shares a puck across two pushes.

    The matrix row lookup implements the same bin-centre convention as exact G.
    Measurement noise is independent, even for equal probe and target actions.
    """
    pucks = oracle.sample_posterior(rng, context, n)
    i = bin_index(observe(rng, *action, *pucks.T), len(before))
    j = bin_index(observe(rng, *TARGET, *pucks.T), len(before))
    scores = np.log2(smooth(after, eps)[i, j]) - np.log2(smooth(before, eps)[j])
    return dict(mc_gain=scores.mean(), mc_se=scores.std(ddof=1) / np.sqrt(n), mc_n=n)


def fixed_joint(oracle, puck, action):
    """Conditional independence makes a fixed puck's exact joint an outer product."""

    def distribution(query):
        angle, sigma = query
        mean = peak_displacement_cm(angle, *puck)
        return oracle.measurement_kernel(np.array([mean]), sigma)[0]

    return np.outer(distribution(action), distribution(TARGET))


def evaluate_bank(
    models,
    oracle,
    context,
    actions,
    budgets,
    *,
    regime,
    seed,
    pucks=(),
    train_oracle=None,
    threshold=0.999,
    check=False,
):
    """Evaluate one bank once, then reuse its rows for every nested budget.

    Neither puck metadata nor the oracle joint enters the learned scores.
    An ensemble is one predictor for evaluation. Keep its member estimates
    for diagnostics without counting them as independent replications.
    """
    actions = np.array(actions, dtype=float)
    centres = oracle.centres
    queries = np.vstack((TARGET, actions))
    predictions = np.stack([predict(m, context, queries) for m in models])
    before = predictions[:, 0].mean(0)
    probes = predictions[:, 1:]
    scores = baseline_scores(actions, probes, centres)
    distances = support_distance(actions, regime)
    streams = [branches(m, context, actions, TARGET, centres) for m in models]
    rows = []
    for i, updates in enumerate(zip(*streams, strict=True)):
        action = actions[i]
        after = np.mean(updates, axis=0)
        row = imagined(before, probes[:, i].mean(0), after, threshold)
        if len(models) > 1:
            row["members"] = [
                imagined(p[0], p[i + 1], update, threshold)
                for p, update in zip(predictions, updates)
            ]
        # Only now compute ground-truth quantities for this candidate.
        row.update(assess(oracle.joint(context, action), before, after))
        row.update(angle=action[0], sigma=action[1], distance=distances[i])
        for j, puck in enumerate(pucks):
            key = "gain_puck" if j == 0 else "gain_partner"
            row[key] = acquisition.realised(
                fixed_joint(oracle, puck, action), smooth(before), smooth(after)
            )
        if train_oracle is not None:
            row["oracle_train"] = train_oracle.mutual_information(context, action)
        if check and i == 0:
            row.update(
                sample_check(
                    np.random.default_rng([seed, 1]), oracle, context, action, before, after
                )
            )
        rows.append(row)

    return select_rows(actions, scores, rows, budgets, seed)


def select_rows(actions, scores, rows, budgets, seed):
    scores["pred_eig"] = [r["predicted"] for r in rows]
    scores["pred_eig_consistent"] = [r["consistent"] for r in rows]
    truth = [r["oracle"] for r in rows]
    selected = {}
    for n, indices in choices(actions, scores, truth, budgets, np.random.default_rng(seed)):
        best = max(truth[:n])
        table = {}
        for name, index in indices.items():
            if index is None:
                # No action has no probe angle. Posterior stays unchanged.
                table[name] = dict(
                    gain=0.0,
                    oracle=0.0,
                    predicted=0.0,
                    consistent=0.0,
                    consistency_kl=0.0,
                    regret=best,
                    kl_before=rows[0]["kl_before"],
                    kl_after=rows[0]["kl_before"],
                )
                for key in ("gain_puck", "gain_partner", "oracle_train"):
                    if key in rows[0]:
                        table[name][key] = 0.0
            else:
                table[name] = dict(index=index, regret=best - truth[index])
        selected[str(n)] = table
    return {"rows": rows, "selected": selected}


def selection(bank, n, method):
    """Dereference a compact selection record for plotting and summary tables."""
    record = bank["selected"][str(n)][method]
    if "index" not in record:
        return record
    return bank["rows"][record["index"]] | record
