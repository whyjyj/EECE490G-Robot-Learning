#!/bin/bash
# Submission-setting evaluation (replan 10, no snap) of one ACTPlus run on the four selection seeds 42, 101, 202, 303.
# diagnose_policy.py gives the totals per task and the failure classes. Existing result files are kept.
# Usage: eval4.sh RUN GPU [PROCS 5] [SEEDS "42 101 202 303"]     Then: python eval4_table.py RUN
RUN=$1; GPU=$2; PROCS=${3:-5}; SEEDS=${4:-"42 101 202 303"}
cd /path/to/EECE490G-Robot-Learning/datagen
for S in $SEEDS; do
  O=results/diag_${RUN}_seed${S}_replan10_nosnap.json
  [ -f $O ] || ../.venv/bin/python diagnose_policy.py --ckpt /path/to/data/checkpoints/$RUN --seed $S --out $O --gpu $GPU --procs $PROCS \
      --replan-every 10 --no-model-snap > logs/diagcol_${RUN}_seed${S}_replan10_nosnap.log 2>&1
done
