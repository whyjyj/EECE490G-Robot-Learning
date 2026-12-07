#!/bin/bash
# Run on the rec5A view when the training of a GPU writes its end line (coordinator 12-03 08:50).
# Usage: queue_rec5.sh GPU WAIT_RUN MODEL TRAIN_SEED NEW_RUN
GPU=$1; WAITR=$2; MODEL=$3; TS=$4; RUN=$5
cd /path/to/EECE490G-Robot-Learning/datagen; P=/path/to/data/piper_gen
until grep -q "^end " logs/train_$WAITR.log; do sleep 60; done
echo "$(date) $WAITR training ended; start $RUN ($MODEL, seed $TS) on GPU $GPU; free $(df -h /path/to/data_disk | awk 'END{print $4}')" >> logs/queue_rec5.log
bash run_train_eval4.sh $MODEL $GPU $RUN $P/v2_train_200t4pose_t9rule300_rec5A 1000 '42 101' 27 $TS
