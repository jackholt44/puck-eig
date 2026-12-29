set -eu
base=checkpoints/small
python -m puckeig.train data/small "$base" --seed 11
for stage in e0 e1 e2 e3; do
  python -m puckeig.run "$stage" data/small "$base/$stage.json" "$base/mono-full-400-11.pt" --limit 1
  python -m puckeig.report "$base/$stage" "$base/$stage.json"
  python -m puckeig.plotting "$base/$stage" "$base/$stage.json"
done
