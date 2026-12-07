#!/bin/bash
# Extra evaluation columns for one finished run, through diagnose_policy.py (official loop, inference options overridden):
# replan_every 10 with the per-chunk gripper snap (--chunk-snap 50) and without it, on seeds 42 and 101.
# Usage: eval_columns.sh RUN GPU [TMUX_SESSION_TO_WAIT_FOR]
# Results: results/diag_RUN_seedS_replan10[_chunksnap50].json ; logs: logs/diagcol_RUN_seedS_replan10[_chunksnap50].log
RUN=$1; GPU=$2; WAIT=${3:-}
cd /path/to/EECE490G-Robot-Learning/datagen
if [ -n "$WAIT" ]; then while tmux has-session -t "$WAIT" 2>/dev/null; do sleep 20; done; fi
C=/path/to/data/checkpoints/$RUN
[ -f $C/weights.safetensors ] || { echo "no checkpoint for $RUN" > logs/diagcol_${RUN}_error.log; exit 1; }
for S in 42 101; do
  ../.venv/bin/python diagnose_policy.py --ckpt $C --seed $S --out results/diag_${RUN}_seed${S}_replan10_chunksnap50.json --gpu $GPU --procs 10 \
      --replan-every 10 --chunk-snap 50 > logs/diagcol_${RUN}_seed${S}_replan10_chunksnap50.log 2>&1
done
for S in 42 101; do
  ../.venv/bin/python diagnose_policy.py --ckpt $C --seed $S --out results/diag_${RUN}_seed${S}_replan10.json --gpu $GPU --procs 10 \
      --replan-every 10 > logs/diagcol_${RUN}_seed${S}_replan10.log 2>&1
done
