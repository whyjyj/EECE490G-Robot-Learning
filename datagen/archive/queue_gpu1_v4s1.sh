#!/bin/bash
# GPU 1 (coordinator, 12-02 14:45): seed 1 of the v4 view behind r9-bd200t4t9rule (training and official evaluation).
cd /path/to/EECE490G-Robot-Learning/datagen
while tmux has-session -t =r9-bd200t4t9rule 2>/dev/null; do sleep 30; done
bash run_train_eval4.sh act_plus_d256 1 act_plus_d256_v4_ep27_s1 /path/to/data/piper_gen/v4 1000 '42 101' 27 1
