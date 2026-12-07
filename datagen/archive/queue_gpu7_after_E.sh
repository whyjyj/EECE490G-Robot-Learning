#!/bin/bash
# GPU 7 after screen run E (coordinator, 12-02 17:20, guard changed 18:05). E >= 196 of 200 (diagnose, four seeds): R0 with t9 = 450 rule episodes.
# Otherwise: R0 + near selection + 209 rec5 segments. Guard loop: start when the last R0 epoch is below 1,750 s; give up at 23:00 on 12-02.
# Log: logs/queue_gpu7_after_E.log
cd /path/to/EECE490G-Robot-Learning/datagen; P=/path/to/data/piper_gen; L=logs/queue_gpu7_after_E.log
R0=logs/train_act_plus_d256_200_t4pose_t9rule300_ep27.log
while tmux has-session -t =q-gpu7 2>/dev/null; do sleep 30; done
E=$(../.venv/bin/python -c "
import json
n=0
for s in (42,101,202,303):
    n+=sum(bool(r['success']) for r in json.load(open(f'results/diag_t9only_rule450_seed{s}_replan10_nosnap.json'))['rows'])
print(n)" 2>>$L)
echo "$(date) E = $E of 200" >> $L
if [ -z "$E" ]; then echo "no E result; nothing started" >> $L; exit 1; fi
if [ "$E" -ge 196 ]; then RUN=act_plus_d256_200_t4pose_t9rule450_ep27; V=v2_train_200t4pose_t9rule450
else RUN=act_plus_d256_200_t4pose_t9rule300_near_rec5_ep27; V=v2_train_200t4pose_t9rule300_near_rec5; fi
LAST=""
while true; do
  if [ "$(date +%s)" -ge "$(date -d '2026-12-02 23:00' +%s)" ]; then echo "$(date) 23:00 reached, guard never passed; GPU 7 stays free" >> $L; exit 1; fi
  N=$(grep -ac "^epoch" $R0); T=$(grep -a "^epoch" $R0 | tail -1 | sed -E 's/.*\(([0-9]+)\.[0-9]+s\).*/\1/')
  if [ "$N" != "$LAST" ]; then echo "$(date) R0 epoch $N: $T s" >> $L; LAST=$N; fi
  if [ -n "$T" ] && [ "$T" -lt 1750 ]; then break; fi
  sleep 60
done
echo "$(date) start $RUN" >> $L
bash run_train_eval4.sh act_plus_d256 7 $RUN $P/$V 1000 '42 101' 27 0
