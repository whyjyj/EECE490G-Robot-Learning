#!/bin/bash
# GPU 5 (coordinator, 12-02 13:55): after eval_sel.sh of 200_t4pose (it runs inside the old waiter q-gpu5) stop q-gpu5
# before its seed-1 run goes on, then train the rec5 Option A run. Exact tmux matches only.
cd /path/to/EECE490G-Robot-Learning/datagen
R=results/diag_act_plus_d256_200_t4pose_seed303_replan10_nosnap.json
until [ -f $R ]; do sleep 2; done
sleep 3; tmux kill-session -t =q-gpu5; sleep 5; pkill -f "v4_ep27_s[1]"; sleep 5
rm -f logs/train_act_plus_d256_v4_ep27_s1.log logs/train_act_plus_d256_v4_ep27_s1.err
bash run_train_eval4.sh act_plus_d256 5 act_plus_d256_200_t4pose_t9rule300_rec5_ep27 /path/to/data/piper_gen/v2_train_200t4pose_t9rule300_rec5A 1000 '42 101' 27 0
