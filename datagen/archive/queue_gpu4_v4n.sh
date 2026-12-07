#!/bin/bash
# GPU 4 (coordinator, 12-02 14:45): after dino_100 (tmux r6-dino100) ends:
# 1. remove base cache files that no view needs: v2_train_cache/task04 episodes 2-99 and task09 episodes 2-199
#    (episodes 0 and 1 of each task stay: the t9only views use them as filler). It stops if a link or a running training needs them.
# 2. choose the largest v3_near selection that leaves 100 GiB free (select_near.py), build the view v4n = v4 + selection,
# 3. train act_plus_d256_v4n_ep27 (27 epochs, seed 0) with eval_sel.sh at the end. Log: logs/queue_gpu4_v4n.log
cd /path/to/EECE490G-Robot-Learning/datagen; P=/path/to/data/piper_gen; L=logs/queue_gpu4_v4n.log
while tmux has-session -t =r6-dino100 2>/dev/null; do sleep 60; done
echo "$(date) dino_100 ended; free $(df -BG --output=avail /path/to/data_disk | tail -1)" > $L
if pgrep -f "train.py.*piper_gen/v2_train " > /dev/null; then echo "a training still reads v2_train; stop" >> $L; exit 1; fi
for T in 04 09; do
  N=$(find $P/*_cache/task$T -type l -lname "*/v2_train_cache/task$T/*" 2>/dev/null | grep -v "/t9only_base200" | xargs -r readlink | grep -v "episode_000[01]_" | wc -l)
  if [ "$N" -gt 0 ]; then echo "task$T: $N links to base episodes other than 0 and 1 (outside the finished t9only_base200 views); nothing removed" >> $L; continue; fi
  find $P/v2_train_cache/task$T -type f -name "episode_*.npy" ! -name "episode_0000_*" ! -name "episode_0001_*" -delete
  echo "task$T: removed; files left $(ls $P/v2_train_cache/task$T | wc -l)" >> $L
done
echo "free after the removal $(df -BG --output=avail /path/to/data_disk | tail -1)" >> $L
../.venv/bin/python select_near.py 100 2 >> $L 2>&1 || exit 1
S=""; for t in 0 1 2 3; do S="$S --src $t:$P/v4:0:250 --files $t:selections/near_task0$t.txt"; done
for t in 5 6 7 8; do S="$S --src $t:$P/v4:0:250"; done
../.venv/bin/python make_view.py $S --src 4:$P/v4:0:300 --files 4:selections/near_task04.txt --src 9:$P/v4:0:300 --out $P/v4n >> $L 2>&1 || exit 1
cp selections/near_task0*.txt $P/v4n/
bash run_train_eval4.sh act_plus_d256 4 act_plus_d256_v4n_ep27 $P/v4n 1000 '42 101' 27 0
