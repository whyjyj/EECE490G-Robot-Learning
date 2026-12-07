#!/bin/bash
# GPU 3 since 19:10 on 12-02 (GPU 4 has the DINOv2 run; the R0 evaluation shares GPU 3). Before: GPU 4 (coordinator, 12-02 18:05): start the g15 model on the near view when the R0 training (r11-t9r300) ends; it replaces a reader, no guard.
# It also waits for dino_100 and the cleanup waiter q-dino (GPU 4 must be free). Log: logs/queue_gpu4_g15near.log
cd /path/to/EECE490G-Robot-Learning/datagen; P=/path/to/data/piper_gen; L=logs/queue_gpu4_g15near.log
until grep -q "^end " logs/train_act_plus_d256_200_t4pose_t9rule300_ep27.log; do sleep 60; done
echo "$(date) R0 training ended; start g15 on the near view on GPU 3; free $(df -BG --output=avail /path/to/data_disk | tail -1)" >> $L
bash run_train_eval4.sh act_plus_d256_g15 3 act_plus_d256_g15_200_t4pose_t9rule300_near_ep27 $P/v2_train_200t4pose_t9rule300_near 1000 '42 101' 27 0
