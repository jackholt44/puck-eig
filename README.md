# When does searching for information hurt prediction?

A simulated puck moves across a flat surface. A predictor sees its stopping distance and chooses one more push. Which slope and sensor precision should it choose to improve its forecast of a future push at 15°?

The simulator gives an independent Bayesian reference. That makes it possible to compare the information available in a probe, how much the model expects to learn and how much its prediction improves.

**At the angles selected by the restricted model, more precise readings offered 0.235 additional bits of information, yet the model gained 0.772 fewer bits.** This exploratory comparison holds the chosen angles fixed. It uses three fits of one architecture and 500 in-distribution contexts.

## Walk through the results

The notebooks include executed outputs. Start with the first for the physics or go straight to the fourth for the precision comparison. Each runs independently using the files in this repository, with no training or external data downloads.

| Walkthrough | What you can reproduce |
|---|---|
| [01 · The puck and the oracle](notebooks/01_puck_and_oracle.ipynb) | Derive the flat ambiguity, calculate information from a joint distribution and inspect validation predictions. |
| [02 · Calibration and choice](notebooks/02_calibration_and_choice.ipynb) | Compare probe rankings, find where the oracle changes its choice and measure the cost of missing that switch. |
| [03 · Search budgets](notebooks/03_search_budgets.ipynb) | Reconstruct selections from the original candidate banks, calculate paired uncertainties and check the gain identity. |
| [04 · Angle and precision](notebooks/04_angle_and_precision.ipynb) | Separate the two search ranges and recompute the same-angle comparison from paired records. |

![Angle and precision comparisons on 500 contexts](results/angle-noise/id.png)

## Run locally

Install uv and run these commands from the repository root. The environment uses Python 3.13. Launch JupyterLab and select the Python 3 kernel.

```sh
uv sync --locked --extra models
uv run --locked --extra models --with jupyterlab --with ipykernel jupyter lab notebooks
```

To run all production tests or regenerate the original figures and tables from the saved records, use the following commands.

```sh
bash scripts/reproduce.sh test
bash scripts/reproduce.sh report
```

[Full results](RESULTS.md) · [Angle and precision analysis](results/angle-noise/README.md) · [Implementation and training](scripts/README.md)

The source is in [src/puckeig](src/puckeig). The saved results include the per-candidate records, compressed for the largest runs. Training data can be regenerated from the configurations. Fitted weights are excluded. The standard errors across fits and contexts are reported separately. All fits share training episodes.
