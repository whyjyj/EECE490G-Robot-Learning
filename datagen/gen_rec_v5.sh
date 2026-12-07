#!/bin/bash
# Recovery batch 5 (raw data on /path/to/data_disk2): failure-triggered segments from the policy act_plus_d256_200 at the submission setting
# (replan 10, no snap). RecoveryExpert with move_open (no arm hold while the gripper opens). 70 % missed-grasp mode, 30 % stall mode.
# Part rec_v5: tasks 0-3 and 5-9. Part rec_v5_t4: task 4 with the pose yaw rule.
# Usage: gen_rec_v5.sh GPU [PROCS 8] [TMUX_SESSION_TO_WAIT_FOR]
GPU=$1; PROCS=${2:-8}; WAIT=${3:-}
cd /path/to/EECE490G-Robot-Learning/datagen
if [ -n "$WAIT" ]; then while tmux has-session -t "$WAIT" 2>/dev/null; do sleep 30; done; fi
gen() {  # NAME TASKS EXPERT_KWARGS
  ../.venv/bin/python gen_recovery.py --out /path/to/data2/piper_gen/$1 --ckpt /path/to/data/checkpoints/act_plus_d256_200 \
    --seeds 5021 5022 5023 5024 5025 5026 5027 5028 5029 5030 --tasks $2 \
    --per-seed 100 --max-attempts 300 --p-missed 0.7 --p-stall 0.3 --stall-window 20 --replan-every 10 --no-model-snap \
    --procs $PROCS --gpu $GPU --tag $1 --expert-kwargs "$3" > logs/gen_$1.log 2>&1
}
gen rec_v5 "9 0 1 2 3 5 6 7 8" '{"rot_weight": 0.03, "move_open": true}'
gen rec_v5_t4 "4" '{"rot_weight": 0.03, "move_open": true, "yaw_rule": "pose"}'
