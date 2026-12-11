#!/bin/bash
# Round 4 launcher: run_train_eval3.sh (training + official evaluation with snap on 42 and 101), then eval_sel.sh
# (official script without snap on 42, 101, 202, 303 + failure classes). Same arguments as run_train_eval3.sh; EPT 1000 = all episodes.
cd /path/to/EECE490G-Robot-Learning/datagen
bash run_train_eval3.sh "$@"
G=$2; case $G in 5) G=3;; 7) G=1;; esac  # since 15:55 on 12-08: GPUs 5 and 7 belong to another project
bash eval_sel.sh $3 $G
{ ../.venv/bin/python eval_sel_table.py $3; ../.venv/bin/python near_report.py $3; ../.venv/bin/python t9_by_dist.py $3; ../.venv/bin/python check_submission.py /path/to/data/checkpoints/$3; } > logs/report_$3.txt 2>&1
