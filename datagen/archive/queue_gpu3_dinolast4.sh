#!/bin/bash
# GPU 3 (coordinator, 12-02 22:45): when the R0 training (r11-t9r300) writes its end line, start the cost variant of DINOv2
# (act_plus_d256_dino_last4, last four encoder blocks trained) on the R0 view, 20 epochs. It replaces g15-near (cancelled until the g15 result).
# The R0 evaluation (qe-t9r300) shares GPU 3. Log: logs/queue_gpu3_dinolast4.log
cd /path/to/EECE490G-Robot-Learning/datagen; P=/path/to/data/piper_gen; L=logs/queue_gpu3_dinolast4.log
until grep -q "^end " logs/train_act_plus_d256_200_t4pose_t9rule300_ep27.log; do sleep 60; done
echo "$(date) R0 training ended; start dino_last4 on GPU 3; free $(df -BG --output=avail /path/to/data_disk | tail -1)" >> $L
bash run_train_eval4.sh act_plus_d256_dino_last4 3 act_plus_d256_dino_last4_200_t4pose_t9rule300_ep20 $P/v2_train_200t4pose_t9rule300 1000 '42 101' 20 0
