#!/bin/bash
# GPU 0 (coordinator, 12-03 04:50): when the s1 training writes its end line, ResNet run with t9 = 600 rule episodes, 27 epochs, seed 0.
# It waits for the cache build (tmux build-t9r600) and starts only if /path/to/data_disk has 100 GiB free or more.
cd /path/to/EECE490G-Robot-Learning/datagen; P=/path/to/data/piper_gen; L=logs/queue_gpu0_t9r600.log
until grep -q "^end " logs/train_act_plus_d256_200_t4pose_t9rule300_ep27_s1.log; do sleep 60; done
while tmux has-session -t =build-t9r600 2>/dev/null; do sleep 30; done
F=$(df --output=avail -BG /path/to/data_disk | tail -1 | tr -dc 0-9)
echo "$(date) s1 training ended; cache build ended; free ${F}G" >> $L
if [ "$F" -lt 100 ]; then echo "free space below 100 GiB; no start" >> $L; exit 1; fi
bash run_train_eval4.sh act_plus_d256 0 act_plus_d256_200_t4pose_t9rule600_ep27 $P/v2_train_200t4pose_t9rule600 1000 '42 101' 27 0
