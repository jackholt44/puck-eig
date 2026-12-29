set -eu
for seed in 11 22 33; do
  file="checkpoints/main/mono-full-800-$seed.pt"
  if ! test -f "$file"; then
    python -m puckeig.train data/full checkpoints/main --bins 800 --seed "$seed"
  fi
  python -m puckeig.run e1 data/full "results/fine-$seed.json" "$file" --limit 2
done
python -m puckeig.report results/fine results/fine-*.json
