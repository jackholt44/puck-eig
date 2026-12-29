# When searching for information hurts prediction

The restricted model predicted a larger benefit as it searched more probes, yet using the selected observation made its predictions worse on average. At 128 candidates a consistency correction recovered positive gain. A simple restriction to familiar probes did better still in an exploratory comparison.

[Notebooks](notebooks/) · [Reproduction](scripts/README.md) · [Detailed paired comparisons](results/paired.md)

## E3 · Does search improve prediction?

We measured improvement in target log score, in bits, after one probe. A positive number means the target received higher probability after the update. Zero is the no-probe baseline. For each context we integrated over the full oracle posterior, probe noise and target noise. The split identifies the source of the initial reading. The posterior never sees the split label.

Each row averages three training seeds on the same 500 in-distribution (ID) or 200 held-out contexts. The two SEs measure the paired change across fits and across contexts separately. The original rule selects the greatest predicted entropy drop. The corrected rule changes that selection score while using the same predictor.

| Training / candidate range | Split | Original 2 | Original 128 | Change | Seed SE | Context SE | Corrected 128 |
|---|---|---:|---:|---:|---:|---:|---:|
| Full / within | ID | 0.522 | 0.566 | +0.044 | 0.026 | 0.010 | 0.619 |
| Full / extended | ID | 0.531 | 0.435 | −0.096 | 0.024 | 0.014 | 0.602 |
| Restricted / extended | ID | 0.277 | −0.439 | −0.717 | 0.061 | 0.028 | 0.313 |
| Full / within | Held | 0.709 | 0.858 | +0.149 | 0.004 | 0.012 | 0.841 |
| Full / extended | Held | 0.721 | 0.762 | +0.042 | 0.014 | 0.024 | 0.840 |
| Restricted / extended | Held | 0.314 | −0.585 | −0.899 | 0.062 | 0.050 | 0.583 |

![Search budgets and selection methods](results/search.png)

**Check against the simulated puck.** Averaging only over fresh measurement noise for each true puck, restricted-model gain changed from +0.347 to −0.333 bits on ID pucks and from −0.100 to −0.842 on held-out pucks. This matters because the full posterior includes pucks outside the held-out region. At 128 the corrected rule scored +0.406 and +0.145 respectively. The within-range correction slightly reduced posterior-averaged gain for held-out contexts (−0.017 bits). Its benefit depends on the setting.

## Why the loss occurs

For the restricted model on ID contexts, predicted gain rose from 0.148 to 0.398 bits. Oracle information fell from 0.653 to 0.569, while expected post-probe KL rose from 0.541 to 1.174. The same contexts give the same pre-probe error, 0.165 bits. Using unrounded values, the change in oracle information minus the change in post-probe error gives the measured −0.717 bits. These are two measurements on the probes selected at each budget. Selection determines both the available information and which updates the model has to make, so this identity cannot assign independent causal contributions. The original rule’s seed changes were −0.734, −0.813 and −0.603.

![Accounting for available information and model error](results/decomposition.png)

The correction replaces the entropy of the model's current forecast with the entropy of its forecast averaged across imagined updates. It leaves the fitted weights unchanged. At 128, consistency KL for the selected probe fell from 0.805 to 0.163 bits and gain improved by 0.753 bits (seed SE 0.084, context SE 0.034). Random selection gained 0.242 and oracle selection 0.238. The oracle maximises available information. A misspecified learner can use a less informative probe more successfully.

**Exploratory safeguard.** At 128, 94.1% of original choices and 63.1% of corrected choices fell outside restricted training support. Filtering the same bank to eligible actions before selecting retained all 500 ID contexts. The original score then achieved 0.451 bits and the corrected score 0.493. Choosing closest to 20° without seeing the history achieved 0.428. The correction helps in this comparison, but the experiment does not isolate a unique cause. The [matched angle and noise follow-up](results/angle-noise/README.md) found a 0.967-bit decline when only higher precision became available, versus 0.286 bits with wider angles alone. The angle-only effect varied in sign across seeds. [Support diagnostics](results/support.json)

## E0–E2 · What simpler checks reveal

- **E0.** With the same 8° probe and 3 cm noise, ID negative log likelihood dropped from 6.354 to 5.921 bits under full training and 6.432 to 5.960 under restricted training. This check alone missed the search failure. The two-puck models kept roughly equal mass on either side of 24.75 cm after one or two flat readings. Their uphill updates were less decisive than the oracle. [Two-puck overlays](results/two/F1.png)
- **E1.** On the 36-action ID grid, predicted versus oracle gain had slopes 0.201, 0.176 and 0.174. The original and corrected choices achieved 0.291 and 0.631 bits of realised gain. The blind 20°/1 cm probe achieved 0.685. Its worst oracle regret across ID, held-out and paired contexts was below 0.010 bits. This grid primarily diagnoses calibration. [Matched pairs](results/e1-full/F2-grid-pairs.png) · [Fits](results/e1-full/summary.json)
- **E2.** The binned oracle switched from 20°/2 cm to 3°/1 cm at 62.77 cm under the full prior and 65.31 cm under the training prior. Seed 11 crossed at 23.83 cm, seed 22 at 23.79 and 84.71 cm, and seed 33 at 25.68 and 82.13 cm. None tracked the oracle switch. Mean sweep regret was only 0.0135 bits, with an observed signed oracle difference ranging from −0.0744 at 36 cm to +0.1173 bits at 90 cm. The upper value exceeds the +0.073 anticipated in SPEC §6.3. The reference oracle at 600 × 600 gives +0.1167 bits at 90 cm. [Independent endpoint checks](results/endpoint_check.json) The 0.5 cm secondary comparison extrapolates beyond training. [Primary curve](results/e2-full/F3-primary-sweep.png) · [All crossings](results/e2-full/summary.json)
- **E2b.** All three learned variance selectors picked 8°/3 cm in both comparisons. That loses 0.268 bits of oracle information against 3°/1 cm but wins against 3°/3 cm. [Two-puck results](results/e2b/RESULTS.md)

## Numerical checks and limits

- The full run used a 400 × 400 latent grid, 400 distance bins of width 0.25 cm and a uniform mixture weight of 0.0001 for log scores. Full binned expectations use the probe bin centre as the new observation. The 99.9% retained-mass shortcut applies only to imagined outcomes. No original or corrected choice changed across 15 grid checks with complete enumeration. The largest gain discrepancy versus the independent sampling check was 1.25 Monte Carlo SEs. [Audit](results/retention.json)
- In a post-hoc check on 20 ID and 20 held-out contexts with 2,000 simulator draws each, switching between raw and binned probe readings changed the six group means by less than 0.00012 bits. [Raw sensor check](results/raw_check.json)
- On two ID, two held-out and two paired contexts, doubling resolution to 800 bins and retraining changed oracle, predicted and realised gains by 0.00035, 0.082 and 0.066 bits on average in absolute value. The learned differences include refitting and output-layer changes. This is a limited sensitivity check. [Per-seed comparisons](results/resolution.json)
- All seeds share training episodes. Three fits quantify initialisation and minibatch variation on this dataset. The context SEs reflect variation across the sampled evaluation contexts. No independence is assumed between candidates or nested budgets. The sweep is deterministic. We make no general claim across architectures. E5 and E4 are deferred to keep the present comparison focused on support and scoring.

## Full tables

The disagreement columns in the companion tables come from three independent five-member committees per regime. Each committee chooses a probe for its paired single learner. This keeps the learner fixed across methods. The broader question of ensemble prediction is open.

| Experiment | Primary tables | Disagreement selectors |
|---|---|---|
| E0 | [Full](results/e0-full/RESULTS.md) · [Restricted](results/e0-restricted/RESULTS.md) | — |
| E1 | [Grid and pairs](results/e1-full/RESULTS.md) · [Fine bins](results/fine/RESULTS.md) | [Grid](results/e1-full/committees.md) |
| E2 | [All four pairs](results/e2-full/RESULTS.md) | [Pairs](results/e2-full/committees.md) |
| E3 | [Full](results/e3-full/RESULTS.md) · [Restricted](results/e3-restricted/RESULTS.md) | [Full](results/e3-full/committees.md) · [Restricted](results/e3-restricted/committees.md) |

[Run manifest](results/manifest.json) · [Paired estimates in JSON](results/paired.json)
