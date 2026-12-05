#!/bin/sh
# Trains every checkpoint used in the paper's world-model experiments.
# runs/default (seed 0, 8000 maps) must already exist or is trained first.
set -e
PY=${PY:-.venv/bin/python}
[ -f runs/default/wm.pt ] || $PY -m worldmodel.train --out runs/default --seed 0
for s in 1 2; do
  [ -f runs/seed$s/wm.pt ] || $PY -m worldmodel.train --out runs/seed$s --seed $s
done
for n in 1000 2000 4000; do
  [ -f runs/n$n/wm.pt ] || $PY -m worldmodel.train --out runs/n$n --seed 0 --n-train $n
done
for s in 0 1 2; do
  [ -f runs/zone_seed$s/wm.pt ] || $PY -m worldmodel.train --zone --out runs/zone_seed$s --seed $s
done
for e in 0 1 2; do
  [ -f runs/zone_e${e}_seed0/wm.pt ] || $PY -m worldmodel.train --zone --zone-e $e --out runs/zone_e${e}_seed0 --seed 0
done
echo ALL_DONE
