#!/bin/bash
# Replan sweep without the snap on the four selection seeds (diagnose_policy.py), then a report with the near-scene lines.
# Usage: bash sweep_replan4.sh RUN GPU "K1 K2 ..." [PROCS 4]    Report: logs/report_replan_RUN.txt
RUN=$1; GPU=$2; KS=$3; PROCS=${4:-4}
cd /path/to/EECE490G-Robot-Learning/datagen
for K in $KS; do for S in 42 101 202 303; do
  O=results/diag_${RUN}_seed${S}_replan${K}_nosnap.json
  [ -f $O ] || ../.venv/bin/python diagnose_policy.py --ckpt /path/to/data/checkpoints/$RUN --seed $S --out $O --gpu $GPU --procs $PROCS \
      --replan-every $K --no-model-snap > logs/diagcol_${RUN}_seed${S}_replan${K}_nosnap.log 2>&1
done; done
for K in 10 $KS; do echo "== replan $K"; for S in 42 101 202 303; do tail -n 2 logs/diagcol_${RUN}_seed${S}_replan${K}_nosnap.log; done; REPLAN=$K ../.venv/bin/python near_report.py $RUN; done > logs/report_replan_$RUN.txt 2>&1
