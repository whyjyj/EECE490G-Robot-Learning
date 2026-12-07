#!/bin/bash
# Waits for the first of: D r20 evaluation end, R0 evaluation end, rec5 report, s1 report. Prints which one.
cd /path/to/EECE490G-Robot-Learning/datagen
while :; do
  for c in "ev-d-r20" "qe-t9r300"; do [ -f /tmp/done_$c ] || { tmux has-session -t =$c 2>/dev/null || { touch /tmp/done_$c; echo "ended $c"; date; exit; }; }; done
  for r in act_plus_d256_200_t4pose_t9rule300_rec5_ep27 act_plus_d256_200_t4pose_t9rule300_ep27_s1 act_plus_d256_200_t4pose_t9rule300_near_ep27; do
    [ -f /tmp/done_$r ] || { [ -f logs/report_$r.txt ] && [ -f logs/report_replan_$r.txt ] && { touch /tmp/done_$r; echo "report $r"; date; exit; }; }; done
  [ "$(date +%H%M)" -ge 0745 ] && [ ! -f /tmp/done_0745 ] && { touch /tmp/done_0745; echo "time 07:45"; exit; }
  sleep 60
done
