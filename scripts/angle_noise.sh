#!/bin/bash
# Run at the repository root with the restricted E3 weights and records present.
set -euo pipefail
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH="$PWD/src"
export MPLCONFIGDIR="$PWD/.mpl-cache"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p results/angle-noise
python -m puckeig.factorial
python scripts/angle_analysis.py
python scripts/angle_control.py
python scripts/angle_verify.py
python scripts/angle_plot.py
python scripts/angle_audit.py
