#!/bin/bash
# GPU 1 (coordinator, 12-02 15:15): training seed 1 of R0 (view of r11-t9r300) when r9-bd200t4t9rule has ended.
cd /path/to/EECE490G-Robot-Learning/datagen
while tmux has-session -t =r9-bd200t4t9rule 2>/dev/null; do sleep 30; done
bash run_train_eval4.sh act_plus_d256 1 act_plus_d256_200_t4pose_t9rule300_ep27_s1 /path/to/data/piper_gen/v2_train_200t4pose_t9rule300 1000 '42 101' 27 1
