#!/bin/bash
# One part of recovery batch 4 (raw data on /path/to/data_disk2). No random-step mode: 70 % missed-grasp mode, 30 % stall mode.
# Usage: gen_rec_v4.sh NAME CKPT_RUN PROCS "SEEDS" "TASKS" [EXPERT_KWARGS]
NAME=$1; RUN=$2; PROCS=$3; SEEDS=$4; TASKS=$5; EK=${6:-'{"rot_weight": 0.03}'}
cd /path/to/EECE490G-Robot-Learning/datagen
../.venv/bin/python gen_recovery.py --out /path/to/data2/piper_gen/$NAME --ckpt /path/to/data/checkpoints/$RUN --seeds $SEEDS --tasks $TASKS \
    --per-seed 100 --max-attempts 300 --p-missed 0.7 --p-stall 0.3 --stall-window 20 --replan-every 10 --no-model-snap \
    --procs $PROCS --gpu 6 --tag $NAME --expert-kwargs "$EK" > logs/gen_$NAME.log 2>&1
