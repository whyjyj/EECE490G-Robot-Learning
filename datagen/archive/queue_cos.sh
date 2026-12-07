#!/bin/bash
# Coordinator 12-03 07:45: cosine-decay run on the rec5A view when the training of a GPU writes its end line.
# Usage: queue_cos.sh GPU WAIT_RUN TRAIN_SEED NEW_RUN
GPU=$1; WAITR=$2; TS=$3; RUN=$4
cd /path/to/EECE490G-Robot-Learning/datagen; P=/path/to/data/piper_gen
until grep -q "^end " logs/train_$WAITR.log; do sleep 60; done
echo "$(date) $WAITR training ended; start $RUN on GPU $GPU; free $(df -h /path/to/data_disk | awk 'END{print $4}')" >> logs/queue_cos.log
bash run_train_eval4.sh act_plus_d256_cos $GPU $RUN $P/v2_train_200t4pose_t9rule300_rec5A 1000 '42 101' 27 $TS
