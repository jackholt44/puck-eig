# Running the research copy

This directory contains the implementation used for the experiments. Run commands from the repository root. The root lockfile pins the environment.

```sh
uv sync --locked --extra models
bash scripts/reproduce.sh test
bash scripts/reproduce.sh small
bash scripts/reproduce.sh report
```

The small command fits one full-support model on the small split and checks E0–E3 on one context per available split. It writes to checkpoints/small. The report command regenerates plots and tables from saved records. It expands the compressed E3 records on first use. The plots use one training-seed standard error for shading. The detailed tables also give context uncertainty. A fixed sweep has no context sampling error.

For fresh training, use a separate clean copy of the sources, root lockfile, configurations and input manifests with no prior outputs. Run `uv sync --locked --extra models` there, followed by `bash scripts/reproduce.sh full`. The command regenerates the full data, trains and evaluates the models, runs numerical checks and stores output locally. It can take substantial CPU time. Keep the raw results and checkpoints with the run. The full evaluation can resume a stage with `PYTHONPATH=src .venv/bin/python -m puckeig.batch e3` when the same weights, data and code are present. Shards are local to a run.

## Reading the implementation

- [Model](../src/puckeig/model.py) encodes each observation, sums embeddings, appends log count and compresses to eight features. Selection sees observations and a query only.
- [Gain functions](../src/puckeig/acquisition.py) implement expected entropy change, the alternate score, consistency KL, direct expected log improvement and the error terms. [Reference evaluation](../src/puckeig/evaluation.py) evaluates every bin for realised scores. The imagined scores retain 99.9% of predicted mass.
- [Fast oracle](../src/puckeig/fast.py) keeps posterior cells above 1e−22, renormalises, and uses Gaussian windows extending ten standard deviations. It reuses equal CDF arguments and the target kernel. [Batch evaluation](../src/puckeig/batch.py) shares the joint between predictors on the same context and candidate and checks the identity to 1e−8 bits. [Tests](../tests/test_batch.py) compare to the unmodified reference.
- [Paired contrasts](paired.py) report within-context changes across budgets and methods. [Committees](committees.py) use three disjoint sets of five separately trained models for disagreement selection. Each committee is paired with a single downstream learner for scoring, so changing the selector leaves the learner fixed. This does not measure the performance of a five-model downstream predictor.
- [Retention checks](check.py), [bin comparison](compare_bins.py), [raw sensor sensitivity](raw_check.py) and [support restriction](support.py) document numerical and exploratory analyses. The last two were added after looking at partial E3 results.
- [Archive](archive.py) records environment, final code, inputs and outputs with SHA-256 hashes. The manifest includes local model weights and training histories. Those files are excluded from Git.

The original model was fit with ordinary PyTorch collation. Later committee fits use batched indexing with the same sampler. A two-epoch replay of seed 11 reproduced both training and validation loss exactly. The evaluation code is shared.

## Angle and precision follow-up

After the restricted E3 run, use `bash scripts/angle_noise.sh` from the repository root. This reuses the three restricted checkpoints, evaluation data and original combined condition. It writes independent summaries to [results/angle-noise](../results/angle-noise/README.md) and intermediate records to checkpoints/shards/angle-noise. The original run manifest predates this exploratory extension.
