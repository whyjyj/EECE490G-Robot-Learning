#!/bin/bash
# Queue for GPU 6: when the training of act_plus_d256_200 has ended and the sweeps are done, remove the image cache of episodes 150-199
# of v2_train (45 GiB, rebuildable by train.py; only an --episodes-per-task 200 run on v2_train reads it), then start the all-in run.
cd /path/to/EECE490G-Robot-Learning/datagen; L=logs/queue_rec3.log; P=/path/to/data/piper_gen
while ! grep -q '^end' logs/train_act_plus_d256_200.log; do sleep 60; done
while tmux has-session -t sweep-a 2>/dev/null || tmux has-session -t sweep-b 2>/dev/null; do sleep 30; done
if pgrep -af "train.py" | grep -- "--data $P/v2_train " | grep -qE -- "--episodes-per-task (1[6-9][0-9]|[2-9][0-9][0-9])"; then
  echo "$(date '+%F %T') a training still reads episodes above 150 of v2_train; cache not removed, all-in not started" >> $L; exit 1
fi
echo "$(date '+%F %T') free before: $(df -BG --output=avail /path/to/data_disk | tail -1)" >> $L
rm -f $P/v2_train_cache/task*/episode_01[5-9]?_front.npy $P/v2_train_cache/task*/episode_01[5-9]?_wrist.npy
echo "$(date '+%F %T') removed the cache of episodes 150-199; free: $(df -BG --output=avail /path/to/data_disk | tail -1)" >> $L
bash run_train_eval3.sh act_plus_d256 6 act_plus_d256_150_t4pose_rec3 $P/v2_train_150t4pose_rec3 300
