#!/bin/bash
# Equal-data comparison at the submission setting (coordinator, 12-02 19:10): act_plus_d256_dino_100 against B + D 100 (checkpoint act_hires_d256_aug_100).
# It waits for ev-rconf. dino_100: official no snap at replan 10 and 20 (four seeds) + diagnose at 10 and 20.
# B + D 100: diagnose only (class act_hires_d256_aug has no replan_every argument and its weights have no grip_lo / grip_hi, so the official
# script cannot run it at replan 10; diagnose_policy.py overrides replan_every). Report: logs/report_eq100.txt
GPU=${1:-1}; cd /path/to/EECE490G-Robot-Learning/datagen
while tmux has-session -t =ev-rconf 2>/dev/null; do sleep 60; done
D=act_plus_d256_dino_100; B=act_hires_d256_aug_100
for S in 42 101 202 303; do bash eval_nosnap_official.sh $D $GPU $S & done; wait
bash eval_replan_official.sh $D $GPU 20
for R in $D $B; do bash eval4.sh $R $GPU 4; bash sweep_replan4.sh $R $GPU "20" 4; done
{ date; ../.venv/bin/python replan_official_table.py $D; for R in $D $B; do cat logs/report_replan_$R.txt; ../.venv/bin/python t9_by_dist.py $R; done; } > logs/report_eq100.txt 2>&1
