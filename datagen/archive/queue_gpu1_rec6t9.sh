#!/bin/bash
# GPU 1 (coordinator, 12-03 13:35): when the cache of the near_rec5 + rec6 t9 view is ready, stop the DINOv2 near run and train on the new view.
cd /path/to/EECE490G-Robot-Learning/datagen; P=/path/to/data/piper_gen; L=logs/queue_gpu1_rec6t9.log
OLD=act_plus_d256_dino_200_t4pose_t9rule300_near_ep20; V=$P/v2_train_200t4pose_t9rule300_near_rec5_rec6t9
while tmux has-session -t =build-rec6t9 2>/dev/null; do sleep 30; done
F=$(df --output=avail -BG /path/to/data_disk | tail -1 | tr -dc 0-9)
echo "$(date) cache build ended: $(grep episodes logs/build_rec6t9_cache.log); free ${F}G" >> $L
grep -q "^episodes 2825 " logs/build_rec6t9_cache.log || { echo "cache build not complete; no stop, no start" >> $L; exit 1; }
[ "$F" -ge 100 ] || { echo "free space below 100 GiB; no stop, no start" >> $L; exit 1; }
# stop the old run: launcher shells first, then the train processes (bash and python processes of that run only)
for C in bash python; do
  ps -eo pid,comm,cmd | awk -v c=$C -v r="$OLD( |$)" '$2 ~ "^"c && $0 ~ r {print $1}' | xargs -r kill
  sleep 2
done
sleep 10; tmux kill-session -t =r16-dinonear 2>/dev/null
echo "stopped $(date '+%F %T') by decision of the coordinator ($(grep -c '^epoch' logs/train_$OLD.log) of 20 epochs done)" >> logs/train_$OLD.log
echo "$(date) stopped $OLD; left: $(ps -eo cmd | grep -c "[t]rain.py.*$OLD ")" >> $L
bash run_train_eval4.sh act_plus_d256 1 act_plus_d256_200_t4pose_t9rule300_near_rec5_rec6t9_ep27 $V 1000 '42 101' 27 0
