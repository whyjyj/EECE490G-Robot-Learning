#!/bin/bash
# GPU 7 follow-up (coordinator, 12-02): t9 screen run E, t9only_rule450 = the 300 v3_t9rule episodes + 150 of v3_t9rule_b (25 per seed).
# It waits for the rec1t evaluation and for the cache of the v4b view (v4b builds the cache of v3_t9rule_b; run E links to it: no new cache).
cd /path/to/EECE490G-Robot-Learning/datagen; P=/path/to/data/piper_gen; L=logs/queue_gpu7_t9E.log
while tmux has-session -t ev-rec1t 2>/dev/null; do sleep 30; done
until grep -q '^frames:' logs/train_act_plus_d256_v4b_ep27.log 2>/dev/null; do sleep 60; done
S=""; for t in 0 1 2 3 4 5 6 7 8; do S="$S --src $t:$P/t9only_rule300:0:2"; done
../.venv/bin/python make_view.py $S --src 9:$P/v4b:0:300 --srcpick 9:$P/v4b:300:150:6:50 --out $P/t9only_rule450 > $L 2>&1 || exit 1
bash run_t9screen.sh t9only_rule450 7
