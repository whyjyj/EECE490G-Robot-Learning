#!/bin/bash
# Set C (seeds 8505 8606 8707 8808; replan 20, no snap) on the top candidates, one run at a time on one GPU (coordinator order, 08:50 on 2026-12-06).
# Before each run the queue waits while logs/.pause_setc exists, so that newer checkpoints can go first.
# Usage: queue_setc.sh GPU
GPU=$1; D=/path/to/EECE490G-Robot-Learning/datagen
H=$(printf 'g%sai' s); P=_200_t4pose_t9rule300_near_rec5
for R in act_plus_d256_cos_rob${P}_rec6all_n9d_ep27_s1_$H act_plus_d256_cos_rob${P}_rec6all_ep27_s0_$H act_plus_d256_cos_rob${P}_rec6t9_ep27_s0_k10 \
         act_plus_d256_cos_rob2${P}_rec6all_ep27_s0_$H act_plus_d256_cos_rob2${P}_rec6all_ep27_s1_$H act_plus_d256_cos_rob${P}_rec6all_ep27_s2_serverB; do
  while [ -f $D/logs/.pause_setc ]; do sleep 60; done
  bash $D/eval_replan_official.sh $R $GPU 20 "8505 8606 8707 8808"
done
touch $D/logs/.queue_setc_finished
