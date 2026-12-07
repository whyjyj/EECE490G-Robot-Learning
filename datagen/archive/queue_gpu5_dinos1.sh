#!/bin/bash
# GPU 5 (coordinator, 12-03 04:50): when the rec5 training writes its end line, DINOv2 on the R0 view with training seed 1, 20 epochs.
cd /path/to/EECE490G-Robot-Learning/datagen; P=/path/to/data/piper_gen
until grep -q "^end " logs/train_act_plus_d256_200_t4pose_t9rule300_rec5_ep27.log; do sleep 60; done
echo "$(date) rec5 training ended; start dino R0 s1 on GPU 5; free $(df -h /path/to/data_disk | awk 'END{print $4}')" >> logs/queue_gpu5_dinos1.log
bash run_train_eval4.sh act_plus_d256_dino 5 act_plus_d256_dino_200_t4pose_t9rule300_ep20_s1 $P/v2_train_200t4pose_t9rule300 1000 '42 101' 20 1
