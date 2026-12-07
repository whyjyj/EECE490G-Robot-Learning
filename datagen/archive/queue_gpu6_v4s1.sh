#!/bin/bash
# GPU 6 (coordinator, 12-02 13:55): seed 1 of the v4 view when the training of screen run E has ended.
cd /path/to/EECE490G-Robot-Learning/datagen
until grep -q '^end' logs/train_t9only_rule450.log 2>/dev/null; do sleep 30; done
bash run_train_eval4.sh act_plus_d256 6 act_plus_d256_v4_ep27_s1 /path/to/data/piper_gen/v4 1000 '42 101' 27 1
