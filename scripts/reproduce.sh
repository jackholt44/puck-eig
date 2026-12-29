#!/bin/bash
# Start in a fresh checkout at the repository root.
set -euo pipefail
export PYTHONPATH="$PWD/src" MPLCONFIGDIR="$PWD/.mpl-cache"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PATH="$PWD/.venv/bin:$PATH"
case "${1:-test}" in
test) python -m pytest -q ;;
small) python -m puckeig.data configs/small.yaml; bash scripts/small.sh ;;
report) bash scripts/report.sh ;;
full)
  if test -f results/e0-full-11.json || test -d checkpoints/main; then
    echo "Use a clean run directory to preserve previous results."
    exit 1
  fi
  python -m puckeig.data configs/small.yaml
  python -m puckeig.data configs/full.yaml
  two=checkpoints/pilot-e0-01/full
  python -m puckeig.train data/full "$two" --regime two_puck
  for s in 11 22 33; do
    python -m puckeig.run e0 data/full "$two/e0-$s.json" "$two/mono-two_puck-400-$s.pt"
    python -m puckeig.run e2b data/full "results/e2b-$s.json" "$two/mono-two_puck-400-$s.pt"
  done
  bash scripts/train.sh
  for stage in e2 e1 e3; do python -m puckeig.batch "$stage"; done
  bash scripts/resolution.sh
  python scripts/check.py
  bash scripts/report.sh
  python scripts/raw_check.py
  python scripts/verify.py
  python scripts/endpoints.py
  bash scripts/ensemble.sh
  python scripts/committees.py
  python scripts/archive.py
  ;;
*) echo 'Use test, small, full or report'; exit 2 ;;
esac
