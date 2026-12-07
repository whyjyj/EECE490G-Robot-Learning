#!/bin/bash
# Guard of the coordinator (12-02 17:20): exit 0 if the last finished epoch of the R0 run (r11-t9r300) took less than 1,850 s. It prints the time.
T=$(grep -a "^epoch" /path/to/EECE490G-Robot-Learning/datagen/logs/train_act_plus_d256_200_t4pose_t9rule300_ep27.log | tail -1 | sed -E 's/.*\(([0-9]+)\.[0-9]+s\).*/\1/')
echo "last R0 epoch: ${T} s"; [ -n "$T" ] && [ "$T" -lt 1850 ]
