#!/bin/bash
# Waits for the first of: snap test end, near_rec5 report, g15 report. Marker files in logs/.done_*
cd /path/to/EECE490G-Robot-Learning/datagen
while :; do
  [ -f logs/.done_snap ] || { tmux has-session -t =q-snap 2>/dev/null || { touch logs/.done_snap; echo "ended q-snap"; date; exit; }; }
  for r in act_plus_d256_200_t4pose_t9rule300_near_rec5_ep27 act_plus_d256_g15_200_t4pose_t9rule300_ep27 act_plus_d256_dino_200_t4pose_t9rule300_ep20 act_plus_d256_200_t4pose_t9rule300_rec5_ep27_s1 act_plus_d256_cos_200_t4pose_t9rule300_rec5_ep27; do
    [ -f logs/.done_$r ] || { [ -f logs/report_$r.txt ] && [ -f logs/report_replan_$r.txt ] && { touch logs/.done_$r; echo "report $r"; date; exit; }; }; done
  sleep 60
done
