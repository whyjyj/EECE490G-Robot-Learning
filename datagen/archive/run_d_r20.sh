#!/bin/bash
# Coordinator 12-03 04:50: single-task model D (t9only_rule300) at replan 20, no snap, task 9, four seeds (diagnose_policy.py).
cd /path/to/EECE490G-Robot-Learning/datagen; NAME=t9only_rule300; GPU=${1:-5}
for S in 42 101 202 303; do
  O=results/diag_${NAME}_seed${S}_replan20_nosnap.json
  [ -f $O ] || ../.venv/bin/python diagnose_policy.py --ckpt /path/to/data/checkpoints/$NAME --seed $S --tasks 9 --out $O --gpu $GPU --procs 4 \
      --replan-every 20 --no-model-snap > logs/diagcol_${NAME}_seed${S}_replan20_nosnap.log 2>&1
done
