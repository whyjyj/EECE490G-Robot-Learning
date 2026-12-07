#!/bin/bash
# GPU 0 (coordinator, 12-03 15:36): when the cos seed 0 training writes its end line (changed 15:39; the evaluations share the GPU), cosine decay on the rec6t9 view.
# ACT_SCHED_STEPS = 27 epochs * 16,432 steps. A later message of the coordinator can replace this waiter.
cd /path/to/EECE490G-Robot-Learning/datagen; P=/path/to/data/piper_gen; L=logs/queue_gpu0_cosrec6t9.log
until grep -q "^end " logs/train_act_plus_d256_cos_200_t4pose_t9rule300_rec5_ep27.log; do sleep 60; done
echo "$(date) cos seed 0 training ended; free $(df -h /path/to/data_disk | awk 'END{print $4}')" >> $L
ACT_SCHED_STEPS=443664 bash run_train_eval4.sh act_plus_d256_cos 0 act_plus_d256_cos_200_t4pose_t9rule300_near_rec5_rec6t9_ep27 $P/v2_train_200t4pose_t9rule300_near_rec5_rec6t9 1000 '42 101' 27 0
