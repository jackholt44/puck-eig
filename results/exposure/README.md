# Better probe forecasts did not guarantee better updates

**The model trained to forecast precise readings (C) had 0.121 bits less probe error than the model trained to use them as evidence (B). B had 0.453 bits less target error after seeing the probe.** Both directions held in all nine matched comparisons. This exploratory comparison uses the same five angles at 0.5 cm noise on the fresh ID histories. C never practised using a precise second observation.

The original primary contrast, B versus A, changes only the additional observations. The later C versus B comparison changes both training roles. The network receives noise through different inputs when forecasting and updating, so an explanation consistent with these results is that each pathway improved on the inputs it encountered.

[Methods and reproduction](../../study/README.md) · [Paired comparisons](fresh_paired.csv) · [Acquisition tables](fresh_means.csv) · [Training records](training.csv)

## Follow-up · Predicting the probe before seeing it

Each fitted model predicted the peak uphill displacement reading of the second push from just the initial flat reading and the probe settings. I compared that forecast with the numerical Bayesian marginal, then examined error on the **different** target reading after observing the probe. Both errors are KL divergences in bits, averaged equally across five angles at 0.5 cm noise on 500 ID histories. Lower is better within each column. The two columns refer to different prediction tasks.

![Paired training arms, nine fits each](forecast.png)

| Training arm | Probe forecast error | Target error after observation |
|---|---:|---:|
| A · Restricted | 0.809 | 1.087 |
| B · Precise observations | 0.838 | 0.739 |
| C · Precise queries | 0.716 | 1.193 |
| D · Both | 0.727 | 0.684 |

Each dot is a paired difference from the second condition named. Diamonds are means. These errors have a joint interpretation. For a given history and action, form a model joint by multiplying the predicted probe probabilities by the model's conditional target probabilities. The KL chain rule splits error on that joint into probe KL plus expected conditional target KL, using the same smoothed probabilities throughout. Compare models within each column. The second term also reflects differences in baseline target prediction.

### How sensitive is the crossover?

| Probes | C minus B forecast error | C minus B target error | Target gap relative to 2 cm |
|---|---:|---:|---:|
| All five angles, 0.5 cm | −0.121 | +0.453 | +0.467 |
| Excluding flat, 0.5 cm | −0.121 | +0.274 | +0.297 |
| 5°, 10°, 15°, 0.5 cm | −0.105 | +0.107 | +0.133 |
| 5°, 10°, 15°, 1 cm | −0.088 | +0.020 | +0.045 |
| 5°, 10°, 15°, 1.5 cm | −0.064 | −0.016 | +0.009 |

The last column subtracts the same target-error gap at 2 cm. At the steepest three angles and 0.5 cm, eight pairs favour B on target error and all nine favour B on the change relative to 2 cm. For all five angles the crossover also holds in all pairs at 1 cm and on the 200 held-out histories at 0.5 cm. D lowers mean target error relative to B by 0.055 bits at 0.5 cm, but 0.043 bits of this advantage is already present at 2 cm. [Sensitivity checks by dataset and fit seed](sensitivity.csv)

Compared with A, C reduced probe error by 0.093 bits in the mean and improved it in all nine matched cells. The effect averaged −0.071, −0.110 and −0.097 by dataset and −0.090, −0.075 and −0.114 by fit seed. Error on the subsequent target rose in six of nine cells, by 0.106 bits on average across all nine. For 5–15° alone, C actually reduces average target error relative to A by 0.023 bits. The overall mean therefore gives weak grounds for claiming that query training harms updating. By contrast, B reduced target error by 0.348 bits on average and helped in every cell. On the 200 held-out histories C also reduced probe error, by 0.046 bits on average, while target error rose by 0.135 bits. These follow-up comparisons measure relative improvement. Substantial probe error remains, especially at 0°.

[Probe forecasts by fit](forecast.csv) · [Crossed contrasts and nine cells](crossed.csv) · [Fixed-angle comparisons](precision.csv)

## 1. What happened to the same evidence?

In the fresh A fits, a 2° probe with 0.5 cm noise gained −0.450 bits when labelled correctly and +0.179 when the very same readings were labelled 2 cm. All nine fits improved. Misreporting the label is a diagnostic intervention only.

On the original restricted checkpoints, I fixed the second angle at 2°. Each entry below is expected improvement in target log score, averaged across three fits and the original 500 ID histories. Rows set the distribution of physical readings. Columns set the noise label passed to the model with each reading.

| Actual sensor noise | Label 0.5 cm | Label 2 cm |
|---|---:|---:|
| 0.5 cm | −0.656 | +0.184 |
| 2 cm | −0.665 | +0.175 |

With precise readings held fixed, changing the label improved gain by 0.840 bits. With the label fixed, changing the readings' distribution moved gain by about 0.009 bits. The off-diagonal cases deliberately give false sensor metadata to isolate its influence. They are diagnostic only. This establishes sensitivity to the noise input and leaves the responsible internal computation unresolved.

![Fixed-probe measurements on the original fits](fixed.png)

Replacing learned probe probabilities with oracle probabilities in the entropy score improved the original 128-option precision-bank result only from −0.643 to −0.611 bits. Errors in forecasting which readings will occur cannot fully explain the failure. [Fixed grid by original fit](original_fixed.csv) · [Original bank means](original_means.csv)

## 2. Which training exposure helped?

The new study used three independently generated datasets, three paired initialisations per dataset, and four versions of each dataset. All 36 fits shared one restricted validation set. A fresh 500 ID and 200 held-out histories were paired across all fits. Each training episode had the same puck, angles, context length and standardised noise across arms. Initial observations remained flat with 1 cm noise. Later observations and queries each ranged from either 2–5 cm or 0.5–5 cm noise SD.

| Arm | Added precision in training | Gain at 2°, 0.5 cm | Mean precision effect | Post-probe loss at 0.5 cm | Search effect |
|---|---|---:|---:|---:|---:|
| A | Neither | −0.450 | −0.372 | 6.487 | −0.605 |
| B | Additional observations | +0.124 | −0.020 | 6.140 | −0.083 |
| C | Queries | −0.662 | −0.487 | 6.593 | −0.777 |
| D | Both | +0.129 | −0.009 | 6.085 | −0.112 |

All entries are means in bits on the fresh ID histories. Precision effect is gain at 0.5 cm minus gain at 2 cm, averaged equally over 0°, 2°, 5°, 10° and 15°. Lower loss is better. Search effect compares the change in gain from 2 to 128 choices in the precision bank with that change in the familiar bank, using the entropy rule. A negative value indicates a relative penalty.

| Primary B minus A contrast | Dataset 4101 | Dataset 4102 | Dataset 4103 | Mean | Dataset SE | Context SE |
|---|---:|---:|---:|---:|---:|---:|
| Precision effect | +0.332 | +0.307 | +0.416 | +0.352 | 0.033 | 0.013 |
| Search effect | +0.556 | +0.443 | +0.569 | +0.522 | 0.040 | 0.033 |

### Variation across the shared fit seeds

The same seeds 41, 42 and 43 control initial weights and shuffle order in all three datasets. The dataset SE above holds this set of seeds fixed. The fit SE below holds the three datasets fixed. Each uses the sample SD of its three means divided by √3. These are separate conditional summaries, with no combined confidence interval. The nine cells share factors.

| Contrast | Seed 41 | Seed 42 | Seed 43 | Fit SE | Dataset SE |
|---|---:|---:|---:|---:|---:|
| B − A, precision effect | +0.505 | +0.213 | +0.338 | 0.084 | 0.033 |
| B − A, search effect | +0.880 | +0.345 | +0.342 | 0.179 | 0.040 |
| C − A, precision effect | −0.144 | +0.010 | −0.210 | 0.065 | 0.046 |
| C − A, probe forecast error | −0.090 | −0.075 | −0.114 | 0.011 | 0.012 |

Both primary B − A contrasts were positive in all nine cells. The magnitude of the search effect depended strongly on fit seed. The sign of the C − A precision effect varied.

The initial loss in B was 0.016 bits higher than in A, but absolute post-probe loss at 0.5 cm fell by 0.348 bits. Better updating therefore accounts for a real improvement in the final forecast. It remains imperfect. At 0° and 0.5 cm, B still lost 0.136 bits on average. The experiment changed the distribution of training evidence while holding the anchor and architecture constant. It cannot establish that the initial flat anchor or sum pooling caused the failure.

### The value of additional precision

For each angle, subtract the 2 cm result from the result at the given sensor noise. The initial target error cancels. The change in gain equals extra oracle information minus the increase in expected target error after observing the probe. The table shows D, with both types of exposure. Values are rounded independently.

| Angle | Noise | Extra information | Increase in target error | Extra gain |
|---|---:|---:|---:|---:|
| 0° | 0.5 cm | 0.007 | 0.108 | −0.101 |
| 2° | 0.5 cm | 0.433 | 0.479 | −0.047 |
| 5° | 0.5 cm | 0.409 | 0.401 | +0.008 |
| 10° | 0.5 cm | 0.348 | 0.298 | +0.051 |
| 15° | 0.5 cm | 0.330 | 0.284 | +0.045 |
| 5° | 1 cm | 0.272 | 0.246 | +0.026 |

The last row uses two noise settings strictly inside the additional-observation range. Even there, most of the potential gain was offset by increased target error. The [full table](precision.csv) covers every arm, split, angle and sensor setting. These data cannot isolate a particular pooling mechanism.

[Fixed results by fit](fresh_fixed.csv) · [Contrasts by fit](fresh_estimates.csv) · [All paired differences](fresh_paired.csv)

## 3. Which acquisition rule helped?

The table gives expected gain on the fresh ID histories at 128 candidates with 0–15° angles and 0.5–5 cm noise. All learned rules use the same predictor and menus within each arm. The no-probe baseline is zero.

| Selection rule | A | B | C | D |
|---|---:|---:|---:|---:|
| Predicted entropy reduction | −0.212 | +0.353 | −0.493 | +0.387 |
| EMI, using the average imagined forecast | +0.409 | +0.581 | +0.383 | +0.646 |
| Expected KL to the current forecast | −0.397 | +0.550 | −0.634 | +0.578 |
| Uniform draw | +0.339 | +0.371 | +0.361 | +0.406 |
| Entropy reduction restricted to ≥2 cm | +0.421 | +0.416 | +0.331 | +0.463 |
| Largest angle in the bank | +0.481 | +0.505 | +0.524 | +0.565 |
| Forced 15° at 0.5 cm, outside bank constraint | +0.474 | +0.593 | +0.539 | +0.690 |

![Gain over nested search budgets on fresh ID histories](search.png)

![Menu comparison for restricted training](menus.png)

The dots show each fit and diamonds show means. With two options in the wider menu, expected KL beat entropy drop in eight of nine A fits. From 16 options onwards it lost in all nine. At 128, the discrepancy added to EMI on expected-KL winners averaged 0.084 bits on the familiar menu and 0.610 on the wider menu. Entropy-drop gain on the wider menu ranged from −0.627 to +0.316.

In A, expected KL beat the entropy rule by 0.095 bits on familiar probes and lost by 0.185 on the wider menu. Both orderings held in all nine cells. In B and D, expected KL also beat entropy on the wider menu. This ranking depends on training and candidate support.

The three scores follow [Reason et al., equations 3–4](https://arxiv.org/html/2611.20325v1). EMI was strongest among the three learned scores at this budget in every arm. In A it still lost to choosing the largest angle. In D it beat the largest angle in the bank by 0.081 bits. A forced fixed action chosen by development-grid oracle information did even better, with access to an exact action absent from almost every random bank. The 15° probe at 0.5 cm maximised oracle information on the fixed grid for every one of the 500 fresh ID histories.

**Same-menu check.** A post-hoc rule that ranks candidates by angle minus a weight times noise used no initial reading. On the wider 128-action menus it fell 0.00201 bits short of the best available oracle information on average. In D it gained 0.672 bits versus 0.646 for EMI and 0.702 for the best learner gain in hindsight. This leaves little room for history dependence under the oracle information objective in this setting. The rule used the oracle to tune its weight on other histories. [Per-history choices](blind.csv)

The original entropy rule still lost ground as search grew in B, from +0.414 at 2 choices to +0.353 at 128. EMI rose from +0.452 to +0.581. Wider training coverage and a change in scoring helped in different ways. Full enumeration changed EMI's winner relative to 99.9% retention in 1.4–2.1% of fresh ID cases across arms at 128. Mean gains changed by less than 0.002 bits.

**Held-out check.** For A versus B at 128, the entropy rule went from −0.670 to +0.720 bits on the full-prior posterior average. Conditioning on the actual held-out puck instead gave −0.874 to +0.329. The latter comparison matters because the posterior never sees the holdout label. The held-out region is an interior hole in parameter space.

**Limits.** The original −0.643-bit result is specific to the earlier fits and histories. The fresh A estimate was −0.212. The direction replicated, the magnitude varied. Three training datasets give limited evidence about variation across datasets. The SEs vary one axis at a time. These findings concern one simulator and one architecture. No pooling, architecture or post-training experiments were run.

**Checks.** All 49 tests passed, including reference checks on the probe marginal and a crossed-seed example. The historical 99.9%-retention replay agreed with archived mean gain, predicted gain and information to within 1e−12 bits for both original selectors, both banks and all seven budgets. Separate reference checks on 72 original and 432 fresh model–probe cases agreed within 0.000002 bits across the checked metrics. The numerical oracle uses the same production discretisation throughout.

[Full fresh curves per fit](fresh_curves.csv) · [Original curves per fit](original_curves.csv)
