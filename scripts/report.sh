set -eu
python scripts/unpack.py
two=results/two
if test -f checkpoints/pilot-e0-01/full/e0-11.json; then two=checkpoints/pilot-e0-01/full; fi
python -m puckeig.plotting results/two "$two"/e0-*.json
python -m puckeig.report results/e2b results/e2b-*.json
for name in e0-full e0-restricted e1-full e2-full e3-full e3-restricted; do
  python -m puckeig.report "results/$name" results/"$name"-*.json
  python -m puckeig.plotting "results/$name" results/"$name"-*.json
done
python scripts/paired.py
python scripts/support.py
python scripts/overview.py
python scripts/audit.py
python scripts/compare_bins.py
