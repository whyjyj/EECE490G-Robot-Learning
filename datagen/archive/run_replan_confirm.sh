#!/bin/bash
# Replan confirmation (coordinator, 12-02 18:47): official script, no snap, replan 15 and 20, four seeds, three models in order, on one GPU (4 processes).
# Then (extra, after all official passes): diagnose classes at replan 20. Table: logs/report_replan_confirm.txt
GPU=${1:-1}; cd /path/to/EECE490G-Robot-Learning/datagen
M="act_plus_d256_200_t4pose_t9rule_snap_e23 act_plus_d256_200 act_plus_d256_200_ep27"
for R in $M; do for K in 15 20; do bash eval_replan_official.sh $R $GPU $K; done
  { date; ../.venv/bin/python replan_official_table.py $M; } > logs/report_replan_confirm.txt 2>&1; done
for R in $M; do bash sweep_replan4.sh $R $GPU "20" 4; done
