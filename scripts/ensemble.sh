set -eu
for regime in full restricted; do
  for start in 100 103 106 109 112; do
    for seed in $start $((start+1)) $((start+2)); do
      if ! test -f "checkpoints/main/mono-$regime-400-$seed.pt"; then
        python -m puckeig.train data/full checkpoints/main --regime "$regime" --seed "$seed" &
      fi
    done
    wait
  done
done
