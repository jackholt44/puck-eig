# Higher precision exposed the largest search failure

With slope angles kept within training range, allowing more precise sensors was enough to turn a benefit into a loss. The effect appeared in all three restricted models. Wider angles alone produced a less consistent result.

This exploratory extension reuses the original checkpoints, episodes and candidate quantiles. It compares **options available to the selector**. The learner still takes only one observation. Training covered 0–15° and 2–5 cm noise SD for additional probes. The initial flat reading always has 1 cm noise. [Design and estimands](design.md)

## What changed as search grew?

Realised gain measures expected target log-score improvement in bits, averaged over the full posterior for each initial reading. The 500 in-distribution contexts are paired at every budget. Change is 128 minus 2, calculated before rounding. SEs vary one axis at a time.

| Available probes | Gain at 2 | Gain at 128 | Change | Seed SE | Context SE | Changes for seeds 11, 22, 33 |
|---|---:|---:|---:|---:|---:|---|
| Familiar | +0.386 | +0.431 | +0.046 | 0.022 | 0.007 | +0.007, +0.048, +0.082 |
| Angles up to 35° | +0.307 | +0.021 | −0.286 | 0.267 | 0.016 | −0.817, +0.035, −0.076 |
| Noise as low as 0.5 cm | +0.324 | −0.643 | −0.967 | 0.047 | 0.032 | −0.906, −1.060, −0.935 |
| Both | +0.277 | −0.439 | −0.717 | 0.061 | 0.028 | −0.734, −0.813, −0.603 |

![Four search conditions on in-distribution contexts](id.png)

Relative to the familiar condition, lowering the minimum noise changed the budget effect by −1.013 bits (seed SE 0.056, context SE 0.035). Extending only the angle range changed it by −0.332 bits (0.250, 0.020). The effects did not add. The interaction was +0.582 bits (0.217, 0.026). With precision already extended, adding larger angles reduced the decline by 0.250 bits. All three fits showed that attenuation. Extending the angle range also changes the frequency of shallow probes in a uniform candidate set.

## Which probes won the search?

Across all 1,500 context–fit pairs, the proportion of choices with negative expected gain rose from 13.0% at two options to 95.1% at 128 in the precision-only condition. With both extensions, choices outside either training range rose from 66.6% to 94.1%, while negative-gain choices rose from 17.3% to 82.4%. These are rates of negative posterior-averaged gain, not counts of individual noisy readings.

At 128, adding wider angles to the precision-only condition increased mean chosen angle from 1.53° to 5.14° and reduced the proportion below 2 cm noise from 97.3% to 86.5%. The smaller decline is consistent with a shift away from probes the model uses poorly. This comparison also changes how often shallow candidates occur. [Selection rates at all seven budgets](selection_rates.csv)

## Why the precision result matters

In the precision-only condition, the mean chosen angle shifted from 8.17° to 1.53° and mean noise SD from 2.44 to 0.73 cm. At 128 candidates, 97.3% of choices used less than 2 cm noise. The selector expected gain to rise from 0.174 to 0.455 bits. Instead the selected probes carried 0.141 fewer bits of oracle information and expected post-probe error rose by 0.826 bits. Together these account for the 0.967-bit loss. The consistency correction recovered positive gain at 128 (+0.287 bits), below its own two-option result (+0.389).

**At the same angle, could the more precise measurement still be worse for this learner?** After seeing the early results, I kept each original 128-option choice fixed and replaced noise SD below 2 cm with 2 cm. Other choices stayed unchanged. I recomputed both the observation distribution and the model update with the corresponding noise setting. No second search took place.

| Quantity at the chosen angle | With 2 cm minimum | Original precision | Original minus minimum |
|---|---:|---:|---:|
| Oracle information | 0.2534 | 0.4889 | +0.235 |
| Post-probe KL | 0.289 | 1.297 | +1.008 |
| Realised gain | +0.1298 | −0.6426 | −0.772 |
| Fixed-puck gain | +0.134 | −0.554 | −0.688 |

The more precise reading carried more useful evidence at those angles. The model's increased error after observing it outweighed that benefit (gain difference seed SE 0.066, context SE 0.023). This comparison is conditional on angles selected by this model. It does not imply that improving sensor precision generally hurts prediction. It also explains why the oracle difference here has the opposite sign to the budget comparison, where the chosen angles changed.

## Held-out check

For 200 readings from excluded pucks, the posterior-averaged changes were +0.123, −0.475, −1.326 and −0.899 bits in the same condition order. Under precision alone, the actual held-out pucks scored +0.067 at two and −1.093 at 128, averaging only over fresh noise. Keeping the 128-choice angles and applying the 2 cm minimum raised fixed-puck gain to +0.213. [Held-out figure](held.png)

## Reproduction and evidence

Run `bash scripts/angle_noise.sh` from the repository root with the original restricted checkpoints and uncompressed E3 JSONs present. The three new banks use the shared oracle and three single predictors. The fourth bank reuses the exact original E3 results. The analysis verified 1,134 overlapping means and the accounting identity for every candidate. Replaying 48 selections with the reference oracle and separate inference calls gave a maximum discrepancy below 0.000001 bits. The production suite has 43 passing tests.

- [All seven budgets and nine selectors](curves.csv) and [paired contrasts with individual seeds](contrasts.csv)
- [Fixed-coordinate comparisons](boundary.csv) and [individual observations](boundary.json)
- [Reference replay errors](replay.json)

The study uses one simulator, architecture and shared training dataset. The boundary comparison was added after partial inspection. Additional seeds would be especially informative for the angle-only effect.
