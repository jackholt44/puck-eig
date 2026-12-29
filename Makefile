export PYTHONPATH := src
export MPLCONFIGDIR := $(CURDIR)/.mpl-cache
export UV_CACHE_DIR ?= $(CURDIR)/.uv-cache
RUN := uv run --locked --extra models

.PHONY: test check-all data-small data-full small full report angle-noise

test check-all:
	$(RUN) python -m pytest -q

data-small data-full:
	$(RUN) python -m puckeig.data configs/$(@:data-%=%).yaml

small full report:
	bash scripts/reproduce.sh $@

angle-noise:
	bash scripts/angle_noise.sh

-include exercises/local.mk
