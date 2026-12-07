#!/bin/bash
# Inference sweep of replan_every without the snap for one ACTPlus checkpoint, seeds 42 and 101 (diagnose_policy.py).
# Usage: sweep_replan.sh RUN GPU "K1 K2 ..." [PROCS 10]     Results: results/diag_RUN_seedS_replanK_nosnap.json
RUN=$1; GPU=$2; KS=$3; PROCS=${4:-10}
cd /path/to/EECE490G-Robot-Learning/datagen
for K in $KS; do for S in 42 101; do
  O=results/diag_${RUN}_seed${S}_replan${K}_nosnap.json
  [ -f $O ] || ../.venv/bin/python diagnose_policy.py --ckpt /path/to/data/checkpoints/$RUN --seed $S --out $O --gpu $GPU --procs $PROCS \
      --replan-every $K --no-model-snap > logs/diagcol_${RUN}_seed${S}_replan${K}_nosnap.log 2>&1
done; done
