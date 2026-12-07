#!/bin/bash
# GPU 6 (coordinator, 12-02 14:45): the fine-grid class on the view of r11-t9r300 when the training of screen run E has ended.
cd /path/to/EECE490G-Robot-Learning/datagen
until grep -q '^end' logs/train_t9only_rule450.log 2>/dev/null; do sleep 30; done
bash run_train_eval4.sh act_plus_d256_g15 6 act_plus_d256_g15_200_t4pose_t9rule300_ep27 /path/to/data/piper_gen/v2_train_200t4pose_t9rule300 1000 '42 101' 27 0
