# Which model learnt more from one push?

A simulated puck receives a flat push. A model forecasts its peak uphill displacement on a second push, then uses that measurement to predict a fresh reading at 15°. A numerical Bayesian reference lets us score the forecast and the update separately.

**In nine matched comparisons, the model trained to predict precise readings forecast the second push better. The model trained to use precise readings as evidence predicted the later push better.** At 0.5 cm noise, their respective advantages averaged 0.121 and 0.453 bits of KL error. Shallow angles accounted for much of the difference. This follow-up compares two training distributions in one small DeepSets architecture.

[Read the study](results/exposure/README.md) · [Methods and reproduction](study/README.md) · [Paired comparisons](results/exposure/sensitivity.csv)

![Paired error differences by training condition](results/exposure/forecast.png)

A used the restricted range for both roles. B added precise observations, C added precise prediction queries and D added both. Each dot compares fits with the same dataset and fit seed. Negative differences favour the first arm named. Diamonds show means.

## Does a larger search help?

For the restricted model, expected KL beat entropy drop on familiar probes but lost when more precise sensors were available at a budget of 128. That reversal disappeared after training with precise additional observations. A rule using only angle and sensor noise came within about 0.002 bits of the best available oracle information on the wider menus. This pilot offers little room to demonstrate adaptive choice.

## Earlier experiments

The notebooks cover the original experiments and include executed outputs. Start with the first for the physics or go straight to the fourth for the precision comparison. Each runs independently using the files in this repository, with no training or external data downloads.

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

The source is in [src/puckeig](src/puckeig). The original study includes compressed per-candidate records. The follow-up includes summary tables and scripts to regenerate local per-candidate records. Training data can be regenerated from the configurations. Fitted weights are excluded. The standard errors across fits and contexts are reported separately. The follow-up crosses three datasets with three fit seeds. The original fits within each regime share training episodes.
