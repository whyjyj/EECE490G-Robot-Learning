#!/bin/bash
# Recovery batch 6 (coordinator 12-03 12:35; raw data on /path/to/data_disk2; generation only).
# Part rec_v6_t9 / rec_v6_t9_r0: task 9, failure-triggered segments, RecoveryExpert with stack_turn and move_open, rollout at replan 20 without snap.
#   Policies: R0 seed 1 (seeds 5035-5044) and R0 seed 0 (seeds 5045-5050). The pilot rec_v6_t9_pilot (seeds 5031-5034, R0 seed 1) has the same settings.
# Part rec_v6 / rec_v6_t4: tasks 1, 3 and task 4 (pose rule) with the rec5 policy at replan 20 (seeds 5051-5060).
# Usage: gen_rec_v6.sh GPU [PROCS 8]
GPU=$1; PROCS=${2:-8}; C=/path/to/data/checkpoints
cd /path/to/EECE490G-Robot-Learning/datagen
gen() {  # NAME CKPT TASKS SEEDS MAX_ATTEMPTS EXPERT_KWARGS
  ../.venv/bin/python gen_recovery.py --out /path/to/data2/piper_gen/$1 --ckpt $C/$2 --seeds $4 --tasks $3 \
    --per-seed 100 --max-attempts $5 --p-missed 0.7 --p-stall 0.3 --stall-window 20 --replan-every 20 --no-model-snap \
    --procs $PROCS --gpu $GPU --tag $1 --expert-kwargs "$6" > logs/gen_$1.log 2>&1
}
T9='{"rot_weight": 0.03, "move_open": true, "stack_turn": true}'
gen rec_v6_t9 act_plus_d256_200_t4pose_t9rule300_ep27_s1 "9" "5035 5036 5037 5038 5039 5040 5041 5042 5043 5044" 60 "$T9"
gen rec_v6_t9_r0 act_plus_d256_200_t4pose_t9rule300_ep27 "9" "5045 5046 5047 5048 5049 5050" 100 "$T9"
S="5051 5052 5053 5054 5055 5056 5057 5058 5059 5060"
gen rec_v6 act_plus_d256_200_t4pose_t9rule300_rec5_ep27 "1 3" "$S" 150 '{"rot_weight": 0.03, "move_open": true}'
gen rec_v6_t4 act_plus_d256_200_t4pose_t9rule300_rec5_ep27 "4" "$S" 150 '{"rot_weight": 0.03, "move_open": true, "yaw_rule": "pose"}'
df -h /path/to/data_disk2 | tail -1 > logs/gen_rec_v6_done.log
