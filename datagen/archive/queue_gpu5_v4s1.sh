#!/bin/bash
# GPU 5 follow-up (coordinator, 12-02): after the 200_t4pose evaluations (official + eval_sel.sh) start training seed 1 of the v4 view.
# It also waits for the cache of the v4 view (the first v4 run builds it; two builders at once would collide).
cd /path/to/EECE490G-Robot-Learning/datagen
while tmux has-session -t =r9-bd200t4 2>/dev/null; do sleep 30; done
R=results/diag_act_plus_d256_200_t4pose_seed303_replan10_nosnap.json
sleep 5
if [ ! -f $R ] && ! pgrep -f "eval_sel.sh act_plus_d256_200_t4pose 5" > /dev/null; then bash eval_sel.sh act_plus_d256_200_t4pose 5; fi
until [ -f $R ]; do sleep 30; done
until grep -q '^frames:' logs/train_act_plus_d256_v4_ep27.log; do sleep 60; done
bash run_train_eval3.sh act_plus_d256 5 act_plus_d256_v4_ep27_s1 /path/to/data/piper_gen/v4 1000 '42 101' 27 1
bash eval_sel.sh act_plus_d256_v4_ep27_s1 5
