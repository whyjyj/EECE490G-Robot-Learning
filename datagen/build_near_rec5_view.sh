#!/bin/bash
# View v2_train_200t4pose_t9rule300_near_rec5 (coordinator, 12-02 17:20): the near view (R0 + near-scene episodes) plus the 209 rec5 segments of the rec5A view. Links only, all caches exist.
P=/path/to/data/piper_gen; cd /path/to/EECE490G-Robot-Learning/datagen
N=(260 260 260 260 230 200 200 200 200 300); E=(230 230 230 230 240 204 209 230 206 300); S=""
for t in 0 1 2 3 4 5 6 7 8 9; do
  S="$S --src $t:$P/v2_train_200t4pose_t9rule300_near:0:${N[$t]}"
  if [ $t -ne 9 ] && [ ${E[$t]} -gt 200 ]; then S="$S --src $t:$P/v2_train_200t4pose_t9rule300_rec5A:200:${E[$t]}"; fi
done
../.venv/bin/python make_view.py $S --out $P/v2_train_200t4pose_t9rule300_near_rec5
