#!/bin/bash
# Extra evaluation columns for one finished round-2 run (ACTPlus: the official evaluation uses replan_every 10 and the in-model snap).
# Through diagnose_policy.py: replan_every 10 without the snap, and default inference (replan_every 1, no snap), on seeds 42 and 101.
# Usage: eval_columns2.sh RUN GPU [TMUX_SESSION_TO_WAIT_FOR] [PROCS 10]
# Results: results/diag_RUN_seedS_{replan10_nosnap,replan1_nosnap}.json ; logs: logs/diagcol_RUN_seedS_*.log
RUN=$1; GPU=$2; WAIT=${3:-}; PROCS=${4:-10}
cd /path/to/EECE490G-Robot-Learning/datagen
if [ -n "$WAIT" ]; then while tmux has-session -t "$WAIT" 2>/dev/null; do sleep 20; done; fi
C=/path/to/data/checkpoints/$RUN
[ -f $C/weights.safetensors ] || { echo "no checkpoint for $RUN" > logs/diagcol_${RUN}_error.log; exit 1; }
for K in 10 1; do
  for S in 42 101; do
    ../.venv/bin/python diagnose_policy.py --ckpt $C --seed $S --out results/diag_${RUN}_seed${S}_replan${K}_nosnap.json --gpu $GPU --procs $PROCS \
        --replan-every $K --no-model-snap > logs/diagcol_${RUN}_seed${S}_replan${K}_nosnap.log 2>&1
  done
done
