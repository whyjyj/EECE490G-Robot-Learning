#!/bin/bash
# Cleanup only (coordinator, 12-02 15:15): after dino_100 (tmux r6-dino100) ends, remove base cache files that no view needs:
# v2_train_cache/task04 episodes 2-99 and task09 episodes 2-199 (episodes 0 and 1 stay as filler of the t9only views).
# It skips a task if a view outside the finished t9only_base200 views links to these files. Log: logs/queue_dino_cleanup.log
cd /path/to/EECE490G-Robot-Learning/datagen; P=/path/to/data/piper_gen; L=logs/queue_dino_cleanup.log
while tmux has-session -t =r6-dino100 2>/dev/null; do sleep 60; done
echo "$(date) dino_100 ended; free $(df -BG --output=avail /path/to/data_disk | tail -1)" >> $L
if ps -eo comm,cmd | awk '$1 ~ /^(python|pt_data)/' | grep -q "train.py.*piper_gen/v2_train "; then echo "a training still reads v2_train; stop" >> $L; exit 1; fi
for T in 04 09; do
  N=$(find $P/*_cache/task$T -type l -lname "*/v2_train_cache/task$T/*" 2>/dev/null | grep -v "/t9only_base200" | xargs -r readlink | grep -v "episode_000[01]_" | wc -l)
  if [ "$N" -gt 0 ]; then echo "task$T: $N links to base episodes other than 0 and 1; nothing removed" >> $L; continue; fi
  find $P/v2_train_cache/task$T -type f -name "episode_*.npy" ! -name "episode_0000_*" ! -name "episode_0001_*" -delete
  echo "task$T: removed; files left $(ls $P/v2_train_cache/task$T | wc -l)" >> $L
done
echo "$(date) free after the removal $(df -BG --output=avail /path/to/data_disk | tail -1)" >> $L
