#!/bin/bash
# t9 screen: train act_plus_d256 on a t9-only view (40 epochs, seed 0), then evaluate task 9 at the submission setting
# (replan 10, no snap) on seeds 42, 101, 202, 303 with diagnose_policy.py (50 episodes each).
# Usage: run_t9screen.sh NAME GPU [WAIT_CMD]     NAME = view name under /path/to/data/piper_gen; WAIT_CMD is polled until it fails
NAME=$1; GPU=$2; WAITC=${3:-}
ROOT=/path/to/EECE490G-Robot-Learning; LOGS=$ROOT/datagen/logs; OUT=/path/to/data/checkpoints/$NAME
if [ -n "$WAITC" ]; then while eval "$WAITC"; do sleep 30; done; fi
cd $ROOT/RL_project
echo "start $(date '+%F %T') gpu=$GPU" > $LOGS/train_$NAME.log
CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 ../.venv/bin/python train.py --model act_plus_d256 --data /path/to/data/piper_gen/$NAME \
    --epochs 40 --seed 0 --out $OUT >> $LOGS/train_$NAME.log 2> $LOGS/train_$NAME.err
echo "end $(date '+%F %T')" >> $LOGS/train_$NAME.log
cd $ROOT/datagen
for S in 42 101 202 303; do
  ../.venv/bin/python diagnose_policy.py --ckpt $OUT --seed $S --tasks 9 --out results/diag_${NAME}_seed${S}_replan10_nosnap.json --gpu $GPU --procs 5 \
      --replan-every 10 --no-model-snap > logs/diagcol_${NAME}_seed${S}_replan10_nosnap.log 2>&1
done
