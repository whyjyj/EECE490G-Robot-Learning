#!/bin/bash
# GPU 3 (coordinator, 12-03 15:36): when the rec5 s1 training writes its end line (changed 15:39; the evaluations share the GPU), train on the rec6all view.
# train.py builds the cache of the 164 new segments at its start (16 GiB to /path/to/data_disk, raw read from /path/to/data_disk2): start only with 116 GiB free.
cd /path/to/EECE490G-Robot-Learning/datagen; P=/path/to/data/piper_gen; L=logs/queue_gpu3_rec6all.log
until grep -q "^end " logs/train_act_plus_d256_200_t4pose_t9rule300_rec5_ep27_s1.log; do sleep 60; done
F=$(df --output=avail -BG /path/to/data_disk | tail -1 | tr -dc 0-9)
echo "$(date) rec5 s1 training ended; free ${F}G" >> $L
[ "$F" -ge 116 ] || { echo "free space below 116 GiB (16 GiB of new cache, floor 100); no start" >> $L; exit 1; }
bash run_train_eval4.sh act_plus_d256 3 act_plus_d256_200_t4pose_t9rule300_near_rec5_rec6all_ep27 $P/v2_train_200t4pose_t9rule300_near_rec5_rec6all 1000 '42 101' 27 0
