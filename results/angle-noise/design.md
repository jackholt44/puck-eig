# Angle and noise follow-up

This is an exploratory follow-up prompted by the original E3 results. I specified the following comparisons during computation, before inspecting the three new conditions. The combined extension was already known.

**Question.** Does searching more candidates harm prediction when only the angle range expands, when only higher precision becomes available, or when both change?

Use the existing three restricted learners (seeds 11, 22, 33). For each of the original 500 ID and 200 held-out contexts, reuse its saved 128 extended actions. Recover the original uniform quantiles u = angle/35 and v = (noise − 0.5)/4.5, with angle in degrees and noise SD in cm. Use the same u and v in all four conditions. The original extended bank is unchanged.

| Condition | Angle | Noise SD |
|---|---|---|
| Familiar | 15u | 2 + 3v |
| Angle only | 35u | 2 + 3v |
| Precision only | 15u | 0.5 + 4.5v |
| Both | 35u | 0.5 + 4.5v |

Each bank is uniform on its full rectangle. Extending a range changes the distribution of options. It does not force the chosen action to lie outside the training range. The number of candidates remains the same in each cell. Within a cell, budgets are nested prefixes of length 2, 4, 8, 16, 32, 64 and 128. This design differs from filtering the original bank and losing candidates.

**Primary comparison.** For original predicted-gain selection on ID contexts, calculate D = G(128) − G(2) in bits, paired by context and fit. Report D for all four conditions. Estimate the angle effect as D(angle) − D(familiar), and the precision effect as D(precision) − D(familiar). Also estimate the interaction D(both) − D(angle) − D(precision) + D(familiar). A nonzero interaction means the effect of extending one range depends on the other. Report each seed, seed SE and paired context SE. Three fits on the same data do not support broad population claims.

**Diagnostics.** Report absolute gain and changes in oracle information and post-probe error, predicted gain, consistency, choice frequencies outside support, corrected selection and baselines. Distinguish gains averaged over the full posterior from those for the actual pucks. Inspect the held-out split separately. No training, tuning or changes to the original selector.
