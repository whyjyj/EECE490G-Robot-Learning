#!/bin/bash
# Batch v3_near9dir (coordinator, 12-04 19:00): tasks 0-4, block distance below 9 cm and the other block at 30-90 degrees
# from the grasp x axis of the source block; 10 per seed and task, seeds 7061-7066; t4 with the pose rule. Raw data on the hard disk.
cd "$(dirname "$0")"; O=/path/to/data2/piper_gen; S="7061 7062 7063 7064 7065 7066"
MUJOCO_GL=egl ../.venv/bin/python gen_data.py --out $O/v3_near9dir --seeds $S --tasks 0 1 2 3 --per-seed 10 --max-attempts 40 \
  --max-block-dist 0.09 --other-dir-min 30 --procs 24 --gpus 1 2 3 --tag v3_near9dir --expert-kwargs '{"rot_weight": 0.03}' > logs/gen_v3_near9dir.log 2>&1
MUJOCO_GL=egl ../.venv/bin/python gen_data.py --out $O/v3_near9dir_t4 --seeds $S --tasks 4 --per-seed 10 --max-attempts 40 \
  --max-block-dist 0.09 --other-dir-min 30 --procs 6 --gpus 1 2 3 --tag v3_near9dir_t4 --expert-kwargs '{"rot_weight": 0.03, "yaw_rule": "pose"}' > logs/gen_v3_near9dir_t4.log 2>&1
date > logs/.done_gen_near9dir
