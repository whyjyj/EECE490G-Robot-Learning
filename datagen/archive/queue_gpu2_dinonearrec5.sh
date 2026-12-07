#!/bin/bash
# GPU 2 (coordinator, 12-03 06:28): when the near training writes its end line, DINOv2 on the near + rec5 view, 20 epochs, seed 0.
cd /path/to/EECE490G-Robot-Learning/datagen; P=/path/to/data/piper_gen
until grep -q "^end " logs/train_act_plus_d256_200_t4pose_t9rule300_near_ep27.log; do sleep 60; done
echo "$(date) near training ended; start dino near+rec5 on GPU 2; free $(df -h /path/to/data_disk | awk 'END{print $4}')" >> logs/queue_gpu2_dinonearrec5.log
bash run_train_eval4.sh act_plus_d256_dino 2 act_plus_d256_dino_200_t4pose_t9rule300_near_rec5_ep20 $P/v2_train_200t4pose_t9rule300_near_rec5 1000 '42 101' 20 0
