#!/bin/bash
# Selection evaluation of one ACTPlus run at the submission setting (replan 10, no snap) on seeds 42, 101, 202, 303.
# Totals: official evaluate_multitask.py (four seeds in parallel, one process each). Failure classes: eval4.sh (diagnose_policy.py).
# Since 18:50 on 12-02 (coordinator): a second pass at replan 20 (official on four seeds, then diagnose classes); report logs/report_r20_RUN.txt.
# Usage: eval_sel.sh RUN GPU      Then: python eval_sel_table.py RUN ; python replan_official_table.py RUN
RUN=$1; GPU=$2
cd /path/to/EECE490G-Robot-Learning/datagen
for S in 42 101 202 303; do bash eval_nosnap_official.sh $RUN $GPU $S & done; wait
bash eval4.sh $RUN $GPU 5
bash eval_replan_official.sh $RUN $GPU 20
../.venv/bin/python replan_official_table.py $RUN > logs/report_r20_$RUN.txt 2>&1
bash sweep_replan4.sh $RUN $GPU "20" 5
cat logs/report_replan_$RUN.txt >> logs/report_r20_$RUN.txt
