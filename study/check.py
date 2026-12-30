"""Reference replay for a stratified sample of fixed and search rows."""

import sys
import numpy as np
from scipy.special import rel_entr, entr
import evaluate as ev
from puckeig.evaluation import TARGET, imagined, assess, smooth, fixed_joint
from puckeig.acquisition import realised
from puckeig.inference import branches, predict

mode = sys.argv[1]
ev.setup(mode)
errors = []
for i in map(int, sys.argv[2:]):
    c = ev.data["context"][i]
    actions = ev.menu(ev.data, i)
    rows = np.load(ev.directory / f"{i}.npy")
    for f, model in enumerate(ev.models):
        for j in (0, 11, 39, 52, 171, 295):
            a = actions[j]
            b, w = predict(model, c, [TARGET, a])
            after = next(branches(model, c, [a], TARGET, ev.oracle.centres))
            joint = ev.oracle.joint(c, a)
            r = assess(joint, b, after)
            full = imagined(b, w, after, 1)
            short = imagined(b, w, after, 0.999)
            kl = w @ rel_entr(after, b).sum(1) / np.log(2)
            fixed = realised(
                fixed_joint(ev.oracle, ev.data["pucks"][i], a), smooth(b), smooth(after)
            )
            weights = joint.sum(1)
            weighted = imagined(b, weights, after, 1)
            idx = {0: 3, 11: 8}.get(j, j)
            cross = realised(ev.oracle.joint(c, actions[idx]), smooth(b), smooth(after))
            ref = [
                full["predicted"],
                full["consistent"],
                kl,
                weighted["predicted"],
                full["predicted"] - full["consistent"],
                full["consistency_kl"],
                r["oracle"],
                r["gain"],
                fixed,
                r["kl_before"],
                r["kl_after"],
                entr(joint.sum(0)).sum() / np.log(2) + r["kl_before"] - r["gain"],
                cross,
                short["predicted"],
                short["consistent"],
            ]
            errors.append(np.abs(rows[f, j, :15] - ref))
print(len(errors), np.max(errors, axis=0))
assert np.max(errors) < 1e-5
