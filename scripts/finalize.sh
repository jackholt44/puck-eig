set -euo pipefail
for regime in full restricted; do
  python -m puckeig.report "results/e3-$regime" results/e3-"$regime"-*.json
  python -m puckeig.plotting "results/e3-$regime" results/e3-"$regime"-*.json
done
python scripts/paired.py
python scripts/overview.py
python scripts/support.py
python scripts/raw_check.py
