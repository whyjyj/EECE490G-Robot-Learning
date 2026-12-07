#!/bin/bash
# Failure classes at replan K without the snap on a given seed list (diagnose_policy.py). Existing result files are kept.
# Usage: diag_seeds.sh RUN GPU "SEEDS" [K 20] [PROCS 5]
RUN=$1; GPU=$2; SEEDS=$3; K=${4:-20}; PROCS=${5:-5}
cd /path/to/EECE490G-Robot-Learning/datagen
for S in $SEEDS; do
  O=results/diag_${RUN}_seed${S}_replan${K}_nosnap.json
  [ -f $O ] || ../.venv/bin/python diagnose_policy.py --ckpt /path/to/data/checkpoints/$RUN --seed $S --out $O --gpu $GPU --procs $PROCS \
      --replan-every $K --no-model-snap > logs/diagcol_${RUN}_seed${S}_replan${K}_nosnap.log 2>&1
done
