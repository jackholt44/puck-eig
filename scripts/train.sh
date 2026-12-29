set -e
for regime in full restricted; do
 for seed in 11 22 33; do
   (python -m puckeig.train data/full checkpoints/main --regime $regime --seed $seed &&
    python -m puckeig.run e0 data/full results/e0-$regime-$seed.json checkpoints/main/mono-$regime-400-$seed.pt) &
 done
 wait
done
